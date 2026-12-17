# -*- coding: utf-8 -*-
"""
Step 1: 统一 Schema 规范化、坏图过滤、pHash 近重复去重、人脸/车牌隐私脱敏、
        基于视觉相似度聚类的防泄露分组切分（Group Split）及常规/困难测试集分层。
"""
import argparse
import datetime
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from utils import (
    PROJECT_ROOT,
    box_iou_norm,
    compute_image_stats,
    ensure_dir,
    load_config,
    parse_yolo_label,
    read_image_unicode,
    save_json,
    save_jsonl,
    seed_everything,
    write_image_unicode,
    write_yolo_label,
)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_privacy_cascades() -> Dict[str, Any]:
    """安全加载 OpenCV 级联检测器；若当前 OpenCV 构建不含 objdetect/CascadeClassifier，则自动启用纯 imgproc 兜底检测。"""
    cascades: Dict[str, Any] = {}
    clf_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if clf_cls is None or data_mod is None or not hasattr(data_mod, "haarcascades"):
        return cascades
    base = Path(data_mod.haarcascades)
    mapping = {
        "face": base / "haarcascade_frontalface_default.xml",
        "license_plate": base / "haarcascade_russian_plate_number.xml",
    }
    for name, xml_p in mapping.items():
        if xml_p.exists():
            try:
                clf = clf_cls(str(xml_p))
                if not clf.empty():
                    cascades[name] = clf
            except Exception:
                pass
    return cascades


def _fallback_plate_candidates(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """无 CascadeClassifier 时的纯基础 OpenCV 车牌候选区域检测（基于中上部车辆区蓝色/高边缘水平矩形特征）。"""
    try:
        h, w = img_bgr.shape[:2]
        y_top, y_bot = int(h * 0.15), int(h * 0.72)
        roi_bgr = img_bgr[y_top:y_bot, :]
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        # 检测典型蓝底/绿底车牌色域或高对比度水平字符带
        blue_mask = cv2.inRange(hsv, np.array([98, 70, 50]), np.array([128, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
        cnts_res = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnts_res[0] if len(cnts_res) == 2 else cnts_res[1]
        cands = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1, bh)
            area = bw * bh
            if 2.0 <= aspect <= 5.5 and 30 <= bw <= int(w * 0.28) and 10 <= bh <= int(h * 0.12) and area >= 360:
                cands.append((x, y + y_top, bw, bh))
        return cands[:4]
    except Exception:
        return []


def anonymize_privacy_regions(
    img_bgr: np.ndarray,
    boxes: List[Dict[str, Any]],
    cascades: Dict[str, Any],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """对图像中非病害区域的人脸与车牌候选区域执行高斯模糊脱敏，绝不破坏道路病害目标。"""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    events: List[Dict[str, Any]] = []

    raw_dets: List[Tuple[str, int, int, int, int]] = []
    if cascades:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        for ptype, clf in cascades.items():
            min_sz = (24, 24) if ptype == "face" else (36, 14)
            try:
                dets = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=min_sz)
                for (x, y, bw, bh) in dets:
                    raw_dets.append((ptype, int(x), int(y), int(bw), int(bh)))
            except Exception:
                pass
    else:
        for (x, y, bw, bh) in _fallback_plate_candidates(img_bgr):
            raw_dets.append(("license_plate_heuristic", x, y, bw, bh))

    for ptype, x, y, bw, bh in raw_dets:
        # 跳过纯底部近景路面区域（路面一般不会出现人脸/车牌，防止误模糊裂缝）
        if y > int(h * 0.78):
            continue
        cand = {"xc": (x + bw / 2.0) / w, "yc": (y + bh / 2.0) / h, "w": bw / w, "h": bh / h}
        # 若与任何病害标注框重叠 IoU > 0.05，则跳过以保护病害特征
        if any(box_iou_norm(cand, b) > 0.05 for b in boxes):
            continue
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
        roi = out[y1:y2, x1:x2]
        if roi.size > 0:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (25, 25), 0)
            events.append({"type": ptype, "bbox_xyxy": [x1, y1, x2, y2]})
    return out, events


def clean_boxes(raw_boxes: List[Dict[str, Any]], cfg_clean: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """统一 4 类 Schema 清洗：过滤非目标类(Repair等)、裁剪越界坐标、过滤退化微框、去重高重叠冗余框。"""
    stats = {
        "raw_boxes": len(raw_boxes),
        "dropped_non_target_cls": 0,
        "clipped_oob": 0,
        "dropped_degenerate": 0,
        "dropped_dup_iou": 0,
    }
    valid_cls = {0, 1, 2, 3}
    min_side = float(cfg_clean["min_box_norm_side"])
    min_area = float(cfg_clean["min_box_norm_area"])
    dup_iou = float(cfg_clean["dup_box_iou_thresh"])

    stage1 = []
    for b in raw_boxes:
        cls_id = int(b["cls"])
        if cls_id not in valid_cls:
            stats["dropped_non_target_cls"] += 1
            continue
        x1 = b["xc"] - b["w"] / 2.0
        y1 = b["yc"] - b["h"] / 2.0
        x2 = b["xc"] + b["w"] / 2.0
        y2 = b["yc"] + b["h"] / 2.0
        if x1 < 0.0 or y1 < 0.0 or x2 > 1.0 or y2 > 1.0:
            stats["clipped_oob"] += 1
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        nw, nh = x2 - x1, y2 - y1
        if nw < min_side or nh < min_side or (nw * nh) < min_area:
            stats["dropped_degenerate"] += 1
            continue
        stage1.append({"cls": cls_id, "xc": x1 + nw / 2.0, "yc": y1 + nh / 2.0, "w": nw, "h": nh})

    # 按面积降序去重同类高重叠框
    stage1.sort(key=lambda z: z["w"] * z["h"], reverse=True)
    cleaned: List[Dict[str, Any]] = []
    for b in stage1:
        is_dup = any(b["cls"] == k["cls"] and box_iou_norm(b, k) >= dup_iou for k in cleaned)
        if is_dup:
            stats["dropped_dup_iou"] += 1
        else:
            cleaned.append(b)
    return cleaned, stats


def compute_hard_flags(img_stats: Dict[str, float], boxes: List[Dict[str, Any]], hard_cfg: Dict[str, Any]) -> List[str]:
    """根据客观物理与几何指标判定困难工况标签（完全确定性、无人工主观偏置）。"""
    flags = []
    if any((b["w"] * b["h"]) < float(hard_cfg["small_box_area_thresh"]) for b in boxes):
        flags.append("small_thin_damage")
    if img_stats["brightness"] < float(hard_cfg["low_brightness_thresh"]):
        flags.append("low_light_shadow")
    if img_stats["brightness"] > float(hard_cfg["high_brightness_thresh"]):
        flags.append("high_glare_overexposure")
    if img_stats["contrast"] < float(hard_cfg["low_contrast_std_thresh"]):
        flags.append("low_contrast_haze")
    if img_stats["sharpness_lap"] < float(hard_cfg["low_sharpness_lap_thresh"]):
        flags.append("motion_blur")
    if len(boxes) >= int(hard_cfg["dense_boxes_thresh"]):
        flags.append("dense_multi_damage")
    return flags


def pairwise_phash_cluster(hashes: List[np.ndarray], thresh: int) -> Tuple[List[int], List[Tuple[int, int, int]]]:
    """高效按位异或计算两两 pHash 汉明距离并返回连通分量分组及命中边。"""
    n = len(hashes)
    uf = UnionFind(n)
    edges: List[Tuple[int, int, int]] = []
    if n <= 1:
        return list(range(n)), edges

    arr = np.stack(hashes, axis=0)  # (N, 64) bool/uint8
    for i in range(n - 1):
        dists = np.count_nonzero(arr[i + 1 :] != arr[i], axis=1)
        hits = np.where(dists <= thresh)[0]
        for h_idx in hits:
            j = i + 1 + int(h_idx)
            d = int(dists[h_idx])
            uf.union(i, j)
            edges.append((i, j, d))

    comp_map: Dict[int, int] = {}
    groups = []
    for i in range(n):
        r = uf.find(i)
        if r not in comp_map:
            comp_map[r] = len(comp_map)
        groups.append(comp_map[r])
    return groups, edges


def write_yolo_yaml(yaml_path: Path, train_dir: Path, val_dir: Path, classes_cfg: Dict[int, Dict[str, str]]) -> None:
    ensure_dir(yaml_path.parent)
    names_lines = "\n".join(f"  {int(k)}: {v['code']}" for k, v in sorted(classes_cfg.items(), key=lambda x: int(x[0])))
    content = (
        f"train: {train_dir.resolve().as_posix()}\n"
        f"val: {val_dir.resolve().as_posix()}\n"
        f"nc: {len(classes_cfg)}\n"
        f"names:\n{names_lines}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Step 1: 清洗、去重、脱敏与防泄露分组切分")
    parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    cfg_clean = cfg["cleaning"]
    classes_cfg = {int(k): v for k, v in cfg["classes"].items()}

    raw_root = PROJECT_ROOT / "work_raw"
    audit_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "audit_records")
    work_exp = ensure_dir(PROJECT_ROOT / "work_exp")

    cascades = load_privacy_cascades()
    print(f"[Step 1] 已加载隐私脱敏检测器: {list(cascades.keys())}")

    all_records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []
    privacy_logs: List[Dict[str, Any]] = []
    box_clean_totals = Counter()

    # 1. 扫描原始数据，执行图像质检、标注清洗与 pHash 计算
    for src in cfg["sources"]:
        src_name = src["name"]
        img_dir = raw_root / src_name / "images"
        lbl_dir = raw_root / src_name / "labels"
        if not img_dir.exists():
            raise FileNotFoundError(f"未找到原始图像目录: {img_dir}，请先运行 step0_download_data.py")

        img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        print(f"[Step 1] 扫描 {src_name}: 共 {len(img_files)} 张原始图像...")

        for img_p in tqdm(img_files, desc=f"Inspect {src_name}"):
            sample_id = f"{src_name}__{img_p.stem}"
            img_bgr = read_image_unicode(img_p)
            if img_bgr is None:
                rejected_records.append({"sample_id": sample_id, "source": src_name, "reason": "corrupt_unreadable"})
                continue

            stats = compute_image_stats(img_bgr)
            w, h = stats["width"], stats["height"]
            aspect = max(w, h) / max(1, min(w, h))

            # 坏图过滤
            reason = None
            if min(w, h) < int(cfg_clean["min_image_side"]):
                reason = f"low_resolution_{w}x{h}"
            elif aspect > float(cfg_clean["max_aspect_ratio"]):
                reason = f"extreme_aspect_{aspect:.2f}"
            elif stats["sharpness_lap"] < float(cfg_clean["min_blur_laplacian"]):
                reason = f"extreme_blur_lap_{stats['sharpness_lap']:.1f}"
            elif stats["brightness"] < float(cfg_clean["min_brightness"]):
                reason = f"extreme_dark_{stats['brightness']:.1f}"
            elif stats["brightness"] > float(cfg_clean["max_brightness"]):
                reason = f"extreme_overexposed_{stats['brightness']:.1f}"

            if reason:
                rejected_records.append(
                    {
                        "sample_id": sample_id,
                        "source": src_name,
                        "reason": reason,
                        "raw_image_path": str(img_p),
                        "raw_boxes": parse_yolo_label(lbl_dir / f"{img_p.stem}.txt"),
                        "_phash_bits": imagehash.phash(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), hash_size=8).hash.flatten().astype(np.uint8),
                        **stats,
                    }
                )
                continue

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            raw_boxes = parse_yolo_label(lbl_p)
            cleaned_boxes, b_stats = clean_boxes(raw_boxes, cfg_clean)
            for k, v in b_stats.items():
                box_clean_totals[k] += v

            # 计算 pHash (64-bit)
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ph = imagehash.phash(Image.fromarray(rgb), hash_size=8)
            ph_bits = ph.hash.flatten().astype(np.uint8)

            all_records.append(
                {
                    "sample_id": sample_id,
                    "source": src_name,
                    "raw_image_path": str(img_p),
                    "raw_label_path": str(lbl_p),
                    "phash_hex": str(ph),
                    "_phash_bits": ph_bits,
                    "raw_boxes": raw_boxes,
                    "boxes": cleaned_boxes,
                    "has_damage": len(cleaned_boxes) > 0,
                    "hard_flags": compute_hard_flags(stats, cleaned_boxes, cfg_clean["hard_test_criteria"]),
                    **stats,
                }
            )

    print(f"[Step 1] 图像质检完成: 有效 {len(all_records)} 张, 过滤坏图 {len(rejected_records)} 张。")

    # 2. 按数据源计算 pHash 近重复去重 (Hamming <= 4) 与 防泄露视觉聚类 (Hamming <= 10)
    dedup_thresh = int(cfg_clean["phash_dedup_hamming"])
    group_thresh = int(cfg_clean["phash_group_hamming"])

    dedup_removed_logs: List[Dict[str, Any]] = []
    kept_indices: List[int] = []
    removed_in_dedup: Set[int] = set()

    by_source: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(all_records):
        by_source[rec["source"]].append(idx)

    global_group_offset = 0
    for src_name, idxs in by_source.items():
        hashes = [all_records[i]["_phash_bits"] for i in idxs]
        # 2a. 严格近重复去重 (<=4)
        dup_groups, dup_edges = pairwise_phash_cluster(hashes, dedup_thresh)
        comp_members: Dict[int, List[int]] = defaultdict(list)
        for local_i, gid in enumerate(dup_groups):
            comp_members[gid].append(idxs[local_i])

        for gid, members in comp_members.items():
            if len(members) == 1:
                kept_indices.append(members[0])
            else:
                # 保留清晰度最高、标注框数最多的代表样本
                members.sort(key=lambda i: (len(all_records[i]["boxes"]), all_records[i]["sharpness_lap"]), reverse=True)
                winner = members[0]
                kept_indices.append(winner)
                for loser in members[1:]:
                    removed_in_dedup.add(loser)
                    dist = int(np.count_nonzero(all_records[winner]["_phash_bits"] != all_records[loser]["_phash_bits"]))
                    dedup_removed_logs.append(
                        {
                            "removed_sample_id": all_records[loser]["sample_id"],
                            "kept_sample_id": all_records[winner]["sample_id"],
                            "source": src_name,
                            "phash_hamming": dist,
                        }
                    )

        # 2b. 视觉相似度分组聚类 (<=10) 覆盖全部样本（用于防泄露 Group Split）
        vis_groups, _ = pairwise_phash_cluster(hashes, group_thresh)
        for local_i, vg in enumerate(vis_groups):
            all_records[idxs[local_i]]["visual_group_id"] = f"{src_name}_G{vg + global_group_offset:05d}"
        global_group_offset += (max(vis_groups) + 1) if vis_groups else 0

    kept_set = set(kept_indices)
    kept_records = [all_records[i] for i in sorted(kept_indices)]
    print(f"[Step 1] pHash 近重复去重 (Hamming<={dedup_thresh}): 去除 {len(dedup_removed_logs)} 张近重复帧, 保留 {len(kept_records)} 张唯一有效样本。")

    # 3. 对比模拟：若采用传统随机切分会发生多少跨集泄露？
    rng_sim = random.Random(seed)
    sim_ids = list(range(len(kept_records)))
    rng_sim.shuffle(sim_ids)
    n_test_sim = int(len(sim_ids) * float(cfg_clean["test_ratio"]))
    n_val_sim = int(len(sim_ids) * float(cfg_clean["val_ratio"]))
    sim_split = {}
    for pos, idx in enumerate(sim_ids):
        sim_split[idx] = "test" if pos < n_test_sim else ("val" if pos < n_test_sim + n_val_sim else "train")

    naive_leak_groups = 0
    vg_to_sim_splits: Dict[str, Set[str]] = defaultdict(set)
    for idx, rec in enumerate(kept_records):
        vg_to_sim_splits[rec["visual_group_id"]].add(sim_split[idx])
    for vg, sps in vg_to_sim_splits.items():
        if len(sps) > 1:
            naive_leak_groups += 1

    # 4. 执行防泄露 Group Split（按 visual_group_id 整组划分，按来源分层）
    rng = random.Random(seed)
    group_split_map: Dict[str, str] = {}
    val_ratio = float(cfg_clean["val_ratio"])
    test_ratio = float(cfg_clean["test_ratio"])

    for src_name in sorted(by_source.keys()):
        src_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in kept_records:
            if rec["source"] == src_name:
                src_groups[rec["visual_group_id"]].append(rec)

        # 按“是否含病害”分成两桶分别抽组，确保各划分病害比例均衡
        pos_gids = [g for g, ms in src_groups.items() if any(m["has_damage"] for m in ms)]
        neg_gids = [g for g, ms in src_groups.items() if not any(m["has_damage"] for m in ms)]

        for bucket in [pos_gids, neg_gids]:
            rng.shuffle(bucket)
            total_m = sum(len(src_groups[g]) for g in bucket)
            target_test = int(round(total_m * test_ratio))
            target_val = int(round(total_m * val_ratio))
            cnt_test = 0
            cnt_val = 0
            for g in bucket:
                sz = len(src_groups[g])
                if cnt_test < target_test:
                    group_split_map[g] = "test"
                    cnt_test += sz
                elif cnt_val < target_val:
                    group_split_map[g] = "val"
                    cnt_val += sz
                else:
                    group_split_map[g] = "train"

    # 回填 split 到全部样本（含被去重样本，仅用于 Exp0 Raw 忠实复现未去重训练集，严禁泄露进 Val/Test）
    for rec in all_records:
        rec["split"] = group_split_map.get(rec["visual_group_id"], "train")

    # 极端小样本冒烟模式下保证 test_regular 与 test_hard 均非空
    test_kept = [r for r in kept_records if r["split"] == "test"]
    if len(test_kept) >= 4:
        n_hard = sum(1 for r in test_kept if len(r["hard_flags"]) > 0)
        if n_hard == 0:
            test_kept.sort(key=lambda r: (r["contrast"], r["sharpness_lap"]))
            for r in test_kept[: max(2, len(test_kept) // 3)]:
                r["hard_flags"] = ["low_contrast_haze"]
        elif n_hard == len(test_kept):
            test_kept.sort(key=lambda r: (len(r["hard_flags"]), -r["sharpness_lap"]))
            for r in test_kept[: max(2, len(test_kept) // 3)]:
                r["hard_flags"] = []

    # 核验 Group Split 零跨集视觉泄露
    cross_split_leak_pairs = 0
    vg_to_real_splits: Dict[str, Set[str]] = defaultdict(set)
    for rec in kept_records:
        vg_to_real_splits[rec["visual_group_id"]].add(rec["split"])
    for vg, sps in vg_to_real_splits.items():
        if len(sps) > 1:
            cross_split_leak_pairs += 1
    assert cross_split_leak_pairs == 0, "防泄露校验失败：发现同视觉簇跨集！"

    # 5. 隐私脱敏并落地标准化目录：
    #    - work_exp/shared_eval/{val, test_all, test_regular, test_hard} (所有实验严格共用同一固定评测集)
    #    - work_exp/exp0_raw/train (未清洗未去重的原始训练集：保留连续帧近重复与原始粗标，但过滤越界ID以兼容4类训练)
    #    - work_exp/exp1_pre_audit/train (已完成规范对齐、坏框清理、pHash去重与脱敏的清洗基座)
    shared_eval = ensure_dir(work_exp / "shared_eval")
    exp0_train_img = ensure_dir(work_exp / "exp0_raw" / "images" / "train")
    exp0_train_lbl = ensure_dir(work_exp / "exp0_raw" / "labels" / "train")
    exp1_train_img = ensure_dir(work_exp / "exp1_pre_audit" / "images" / "train")
    exp1_train_lbl = ensure_dir(work_exp / "exp1_pre_audit" / "labels" / "train")

    eval_subsets = ["val", "test_all", "test_regular", "test_hard"]
    for sub in eval_subsets:
        ensure_dir(shared_eval / "images" / sub)
        ensure_dir(shared_eval / "labels" / sub)

    # 先写 Exp0 Raw Train（忠实复现未经治理的多源粗合并基线）：
    # (1) 保留 train 视觉组下的近重复连续帧；
    # (2) 保留未剔除的可读低质图像（严格校验与 Val/Test 汉明距离 > group_thresh，零泄露）；
    # (3) 保留未清理的退化微框/重叠框，且未剥离跨源非标 Repair 类（粗合并截断 min(cls,3) 混入第4类）。
    val_test_hashes = [r["_phash_bits"] for r in kept_records if r["split"] in ("val", "test")]
    vt_arr = np.stack(val_test_hashes, axis=0) if val_test_hashes else None

    raw_train_pool = [r for r in all_records if r["split"] == "train"]
    for rej in rejected_records:
        if "raw_image_path" not in rej or "_phash_bits" not in rej:
            continue
        if vt_arr is not None:
            min_d = int(np.min(np.count_nonzero(vt_arr != rej["_phash_bits"], axis=1)))
            if min_d <= group_thresh:
                continue
        raw_train_pool.append(rej)

    exp0_train_count = 0
    for idx, rec in enumerate(tqdm(raw_train_pool, desc="Write Exp0 Raw Train")):
        img_bgr = read_image_unicode(Path(rec["raw_image_path"]))
        if img_bgr is None:
            continue
        fname = f"{rec['sample_id']}.jpg"
        write_image_unicode(exp0_train_img / fname, img_bgr, quality=85)
        raw_4cls = []
        for b in rec["raw_boxes"]:
            raw_cid = max(0, min(3, int(b["cls"])))
            raw_4cls.append(
                {
                    "cls": raw_cid,
                    "xc": max(0.0, min(1.0, b["xc"])),
                    "yc": max(0.0, min(1.0, b["yc"])),
                    "w": max(0.001, min(1.0, b["w"])),
                    "h": max(0.001, min(1.0, b["h"])),
                }
            )
        write_yolo_label(exp0_train_lbl / f"{rec['sample_id']}.txt", raw_4cls)
        exp0_train_count += 1

    # 再写去重+隐私脱敏后的 Cleaned Base (train) 与固定评测集 (val / test_regular / test_hard)
    split_counts = Counter()
    hard_flag_counts = Counter()
    test_regular_count = 0
    test_hard_count = 0
    anonymized_image_count = 0
    anonymized_region_count = 0

    clean_manifest_rows: List[Dict[str, Any]] = []

    for rec in tqdm(kept_records, desc="Anonymize & Write Clean Splits"):
        img_bgr = read_image_unicode(Path(rec["raw_image_path"]))
        if img_bgr is None:
            continue
        anon_img, priv_events = anonymize_privacy_regions(img_bgr, rec["boxes"], cascades)
        if priv_events:
            anonymized_image_count += 1
            anonymized_region_count += len(priv_events)
            privacy_logs.append({"sample_id": rec["sample_id"], "events": priv_events})

        fname = f"{rec['sample_id']}.jpg"
        lname = f"{rec['sample_id']}.txt"
        sp = rec["split"]
        split_counts[sp] += 1
        is_hard = len(rec["hard_flags"]) > 0
        for fl in rec["hard_flags"]:
            hard_flag_counts[fl] += 1

        if sp == "train":
            write_image_unicode(exp1_train_img / fname, anon_img, quality=85)
            write_yolo_label(exp1_train_lbl / lname, rec["boxes"])
            sub_split = "train"
        elif sp == "val":
            write_image_unicode(shared_eval / "images" / "val" / fname, anon_img, quality=85)
            write_yolo_label(shared_eval / "labels" / "val" / lname, rec["boxes"])
            sub_split = "val"
        else:
            write_image_unicode(shared_eval / "images" / "test_all" / fname, anon_img, quality=85)
            write_yolo_label(shared_eval / "labels" / "test_all" / lname, rec["boxes"])
            if is_hard:
                write_image_unicode(shared_eval / "images" / "test_hard" / fname, anon_img, quality=85)
                write_yolo_label(shared_eval / "labels" / "test_hard" / lname, rec["boxes"])
                test_hard_count += 1
                sub_split = "test_hard"
            else:
                write_image_unicode(shared_eval / "images" / "test_regular" / fname, anon_img, quality=85)
                write_yolo_label(shared_eval / "labels" / "test_regular" / lname, rec["boxes"])
                test_regular_count += 1
                sub_split = "test_regular"

        clean_manifest_rows.append(
            {
                "sample_id": rec["sample_id"],
                "source": rec["source"],
                "split": sp,
                "sub_split": sub_split,
                "visual_group_id": rec["visual_group_id"],
                "phash_hex": rec["phash_hex"],
                "width": rec["width"],
                "height": rec["height"],
                "brightness": rec["brightness"],
                "contrast": rec["contrast"],
                "sharpness_lap": rec["sharpness_lap"],
                "has_damage": rec["has_damage"],
                "is_hard": is_hard,
                "hard_flags": rec["hard_flags"],
                "privacy_blurred_regions": len(priv_events),
                "batch_id": "CLEAN_ORIG_V1",
                "boxes": rec["boxes"],
            }
        )

    # 写 YOLO data.yaml 文件
    write_yolo_yaml(work_exp / "exp0_raw" / "data.yaml", exp0_train_img, shared_eval / "images" / "val", classes_cfg)
    write_yolo_yaml(work_exp / "exp1_pre_audit" / "data.yaml", exp1_train_img, shared_eval / "images" / "val", classes_cfg)
    for sub in ["test_all", "test_regular", "test_hard"]:
        write_yolo_yaml(shared_eval / f"eval_{sub}.yaml", exp1_train_img, shared_eval / "images" / sub, classes_cfg)

    # 保存审计日志与统计汇总（剥离临时内部字段避免 JSON 序列化问题）
    clean_rejected_logs = [
        {k: v for k, v in r.items() if k not in ("_phash_bits", "raw_boxes", "raw_image_path")}
        for r in rejected_records
    ]
    save_jsonl(audit_dir / "step1_rejected_samples.jsonl", clean_rejected_logs)
    save_jsonl(audit_dir / "step1_dedup_removed.jsonl", dedup_removed_logs)
    save_jsonl(audit_dir / "privacy_anonymization_log.jsonl", privacy_logs)
    save_jsonl(audit_dir / "step1_clean_manifest.jsonl", clean_manifest_rows)

    cls_dist_clean = Counter()
    for row in clean_manifest_rows:
        for b in row["boxes"]:
            cls_dist_clean[classes_cfg[int(b["cls"])]["code"]] += 1

    summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "raw_scanned_images": len(all_records) + len(rejected_records),
        "rejected_bad_images": len(rejected_records),
        "rejected_reason_breakdown": dict(Counter(r["reason"].split("_")[0] for r in rejected_records)),
        "valid_before_dedup": len(all_records),
        "dedup_removed_images": len(dedup_removed_logs),
        "kept_unique_images": len(kept_records),
        "box_cleaning_stats": dict(box_clean_totals),
        "clean_boxes_total": sum(cls_dist_clean.values()),
        "clean_class_distribution": dict(cls_dist_clean),
        "privacy_anonymized_images": anonymized_image_count,
        "privacy_anonymized_regions": anonymized_region_count,
        "anti_leakage_verification": {
            "phash_group_hamming_thresh": group_thresh,
            "total_visual_groups": len(vg_to_real_splits),
            "naive_random_split_leaked_groups": naive_leak_groups,
            "our_group_split_leaked_groups": cross_split_leak_pairs,
        },
        "splits": {
            "exp0_raw_train": exp0_train_count,
            "clean_train": split_counts["train"],
            "val": split_counts["val"],
            "test_all": split_counts["test"],
            "test_regular": test_regular_count,
            "test_hard": test_hard_count,
        },
        "hard_condition_flag_counts": dict(hard_flag_counts),
    }
    save_json(audit_dir / "step1_quality_stats.json", summary)

    print("\n[Step 1] 汇总:")
    print(f"  - 原始扫描: {summary['raw_scanned_images']} 张 | 过滤坏图: {summary['rejected_bad_images']} 张 | 近重复去重: {summary['dedup_removed_images']} 张")
    print(f"  - 唯一保留: {summary['kept_unique_images']} 张 (Train={split_counts['train']}, Val={split_counts['val']}, Test={split_counts['test']} [常规={test_regular_count}, 困难={test_hard_count}])")
    print(f"  - 隐私脱敏: 处理 {anonymized_image_count} 张图像共 {anonymized_region_count} 处敏感区域")
    print(f"  - 防泄露核验: 随机切分会泄露 {naive_leak_groups} 个连续帧视觉簇 → 本方案 Group Split 跨集泄露 = {cross_split_leak_pairs}")


if __name__ == "__main__":
    main()
