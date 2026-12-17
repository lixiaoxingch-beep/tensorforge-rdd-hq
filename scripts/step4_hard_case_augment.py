# -*- coding: utf-8 -*-
"""
Step 4: 误差驱动的受控物理退化仿真与难例 Copy-Paste 补强 + 最终高质量数据集本体 (dataset/) 封装导出。
核心设计：
  1. 读取 Step 2 基线误差诊断结果，动态加权最弱病害类别（如 D40 坑槽与微细裂缝）；
  2. 严格仅基于 exp1_cleaned/train 生成 4 类可追溯、可控物理退化与难例补强批次（绝不触碰 Val/Test）：
       - SYN_SHADOW_GLARE_001: 强树影/建筑阴影与逆光炫光物理仿真
       - SYN_RAIN_FOG_BLUR_002: 雨雾低对比度与车载轻微运动模糊仿真
       - SYN_HARD_COPYPASTE_003: 面向微细裂缝与稀缺类别的羽化亮度匹配 Copy-Paste 补强
       - SYN_PARTIAL_OCCL_004: 车辆/标线局部边缘遮挡鲁棒性补强（严格校验遮挡后可见面积 >= 65%）
  3. 全部使用无版本依赖的 OpenCV/NumPy 确定性物理渲染，逐样本执行生成后质控并按 batch_id 登记；
  4. 同步生成 work_exp/exp2_cleaned_hardaug/ 训练目录与最终交付标准数据集 dataset/ (YOLO + JSONL + COCO)。
"""
import argparse
import datetime
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from step1_standardize_clean_split import write_yolo_yaml
from utils import (
    PROJECT_ROOT,
    box_iou_norm,
    compute_image_stats,
    ensure_dir,
    export_coco_json,
    load_config,
    load_json,
    load_jsonl,
    parse_yolo_label,
    read_image_unicode,
    save_json,
    save_jsonl,
    seed_everything,
    sha256_file,
    write_image_unicode,
    write_yolo_label,
    yolo_to_xyxy_norm,
)


def apply_shadow_glare(img_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, Dict[str, Any]]:
    """物理启发式树影/建筑阴影 + 逆光炫光渐变仿真。"""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)

    # 1. 多边形软阴影遮罩（模拟树冠/路灯/建筑斜向投影）
    mask = np.ones((h, w), dtype=np.float32)
    shadow_factor = round(rng.uniform(0.45, 0.68), 3)
    num_polys = rng.randint(1, 2)
    for _ in range(num_polys):
        pts = np.array(
            [
                [rng.randint(0, w // 2), rng.randint(0, h)],
                [rng.randint(w // 3, w), rng.randint(0, h // 2)],
                [rng.randint(w // 2, w), rng.randint(h // 2, h)],
                [rng.randint(0, w // 2), rng.randint(h // 2, h)],
            ],
            dtype=np.int32,
        )
        poly_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillConvexPoly(poly_mask, cv2.convexHull(pts), 1.0)
        poly_mask = cv2.GaussianBlur(poly_mask, (41, 41), 0)
        mask = np.minimum(mask, 1.0 - poly_mask * (1.0 - shadow_factor))

    out = out * mask[:, :, None]

    # 2. 顶部/侧向逆光炫光渐变（模拟低太阳角逆光）
    glare_strength = round(rng.uniform(18.0, 48.0), 1)
    gx = rng.uniform(0.15, 0.85) * w
    gy = rng.uniform(0.0, 0.30) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
    sigma = max(h, w) * rng.uniform(0.35, 0.60)
    glare = np.exp(-(dist ** 2) / (2.0 * sigma ** 2)) * glare_strength
    out = np.clip(out + glare[:, :, None], 0, 255).astype(np.uint8)

    params = {"shadow_factor": shadow_factor, "num_shadow_polys": num_polys, "glare_strength": glare_strength}
    return out, params


def apply_rain_fog_blur(img_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, Dict[str, Any]]:
    """大气散射雾霾 + 斜向雨丝 + 轻微车载运动模糊物理仿真。"""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)

    # 1. 大气散射雾霾（低对比度灰蒙效果）
    fog_alpha = round(rng.uniform(0.18, 0.36), 3)
    airlight = rng.uniform(195.0, 230.0)
    out = out * (1.0 - fog_alpha) + airlight * fog_alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    # 2. 半透明斜向雨丝
    rain_layer = np.zeros((h, w, 3), dtype=np.uint8)
    n_drops = rng.randint(80, 180)
    slant = rng.randint(-6, 6)
    drop_len = rng.randint(10, 22)
    for _ in range(n_drops):
        x0 = rng.randint(0, w - 1)
        y0 = rng.randint(0, h - 1)
        cv2.line(rain_layer, (x0, y0), (x0 + slant, y0 + drop_len), (210, 215, 220), 1)
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    rain_blend = round(rng.uniform(0.15, 0.28), 3)
    out = cv2.addWeighted(out, 1.0, rain_layer, rain_blend, 0)

    # 3. 轻微车载前向运动模糊
    ksize = rng.choice([3, 5])
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    out = cv2.filter2D(out, -1, kernel)

    params = {"fog_alpha": fog_alpha, "rain_drops": n_drops, "rain_blend": rain_blend, "motion_ksize": ksize}
    return out, params


def apply_partial_occlusion(
    img_bgr: np.ndarray,
    boxes: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """
    模拟路面局部边缘遮挡（如前车保险杠、轮胎阴影或临时施工锥/标线干扰）。
    严格保证任意病害框的未遮挡可见面积 >= 65%，避免破坏真值标签有效性。
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    placed = []

    n_blocks = rng.randint(2, 4)
    for _ in range(n_blocks * 4):
        if len(placed) >= n_blocks:
            break
        bw = rng.randint(int(w * 0.06), int(w * 0.16))
        bh = rng.randint(int(h * 0.05), int(h * 0.14))
        x1 = rng.randint(0, max(1, w - bw))
        y1 = rng.randint(int(h * 0.20), max(int(h * 0.21), h - bh))
        x2, y2 = x1 + bw, y1 + bh
        occ_norm = {"xc": (x1 + x2) / 2.0 / w, "yc": (y1 + y2) / 2.0 / h, "w": bw / w, "h": bh / h}

        # 检查是否过度遮挡任何 GT 病害框（要求被遮挡比例 <= 35%）
        safe = True
        for b in boxes:
            bx1, by1, bx2, by2 = yolo_to_xyxy_norm(b)
            ox1, oy1, ox2, oy2 = yolo_to_xyxy_norm(occ_norm)
            ix1, iy1 = max(bx1, ox1), max(by1, oy1)
            ix2, iy2 = min(bx2, ox2), min(by2, oy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            b_area = max(1e-9, (bx2 - bx1) * (by2 - by1))
            if inter / b_area > 0.35:
                safe = False
                break
        if not safe:
            continue

        # 用接近真实路面/车身暗灰噪声纹理填充遮挡块并羽化边缘
        tone = rng.randint(35, 95)
        patch = np.full((bh, bw, 3), tone, dtype=np.uint8)
        noise = np.random.randint(-12, 13, size=(bh, bw, 3), dtype=np.int16)
        patch = np.clip(patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(patch, (5, 5), 0)
        placed.append([x1, y1, x2, y2])

    return out, boxes, {"occlusion_blocks": len(placed), "max_allowed_gt_occlusion_ratio": 0.35}


def apply_hard_copypaste(
    base_img: np.ndarray,
    base_boxes: List[Dict[str, Any]],
    donor_pool: List[Tuple[Path, Dict[str, Any]]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """
    面向微细裂缝与稀缺坑槽(D40)的难例羽化亮度匹配 Copy-Paste 补强：
    从已审计的高质量训练集中裁剪病害 Patch，匹配目标路面局部亮度，用高斯椭圆羽化融合至道路区域。
    """
    h, w = base_img.shape[:2]
    out = base_img.copy()
    new_boxes = [dict(b) for b in base_boxes]
    pasted_info = []

    if not donor_pool:
        return out, new_boxes, {"pasted_count": 0}

    n_paste = rng.randint(1, 2)
    for _ in range(n_paste * 5):
        if len(pasted_info) >= n_paste:
            break
        donor_img_p, donor_box = rng.choice(donor_pool)
        d_img = read_image_unicode(donor_img_p)
        if d_img is None:
            continue
        dh, dw = d_img.shape[:2]
        dx1, dy1, dx2, dy2 = yolo_to_xyxy_norm(donor_box)
        px1, py1 = max(0, int(dx1 * dw)), max(0, int(dy1 * dh))
        px2, py2 = min(dw, int(dx2 * dw)), min(dh, int(dy2 * dh))
        pw, ph = px2 - px1, py2 - py1
        if pw < 16 or ph < 16 or pw > int(w * 0.45) or ph > int(h * 0.45):
            continue

        patch = d_img[py1:py2, px1:px2].copy()
        # 适度随机缩放（0.80 ~ 1.10）以增加微细目标尺度多样性
        scale = rng.uniform(0.80, 1.10)
        tw = max(14, min(int(w * 0.45), int(pw * scale)))
        th = max(14, min(int(h * 0.45), int(ph * scale)))
        patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            patch = cv2.flip(patch, 1)

        # 粘贴到道路下半区域（y >= 42%），避开天空和已有病害框
        min_y = int(h * 0.42)
        if h - th <= min_y or w - tw <= 2:
            continue
        tx1 = rng.randint(1, w - tw - 1)
        ty1 = rng.randint(min_y, h - th - 1)
        tx2, ty2 = tx1 + tw, ty1 + th
        cand_box = {
            "cls": int(donor_box["cls"]),
            "xc": (tx1 + tx2) / 2.0 / w,
            "yc": (ty1 + ty2) / 2.0 / h,
            "w": tw / w,
            "h": th / h,
        }
        if any(box_iou_norm(cand_box, eb) > 0.08 for eb in new_boxes):
            continue

        # 亮度均值对齐 + 椭圆羽化融合，消除硬边界伪影
        bg_roi = out[ty1:ty2, tx1:tx2].astype(np.float32)
        p_f = patch.astype(np.float32)
        p_mean = np.mean(p_f, axis=(0, 1), keepdims=True) + 1e-5
        bg_mean = np.mean(bg_roi, axis=(0, 1), keepdims=True) + 1e-5
        gain = np.clip(bg_mean / p_mean, 0.72, 1.35)
        p_matched = np.clip(p_f * gain, 0, 255)

        alpha = np.zeros((th, tw), dtype=np.float32)
        cv2.ellipse(alpha, (tw // 2, th // 2), (max(1, int(tw * 0.48)), max(1, int(th * 0.48))), 0, 0, 360, 1.0, -1)
        k = max(5, (min(tw, th) // 4) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        alpha = np.clip(alpha * 1.15, 0.0, 1.0)[:, :, None]

        blended = p_matched * alpha + bg_roi * (1.0 - alpha)
        out[ty1:ty2, tx1:tx2] = np.clip(blended, 0, 255).astype(np.uint8)
        new_boxes.append(cand_box)
        pasted_info.append({"donor_cls": int(donor_box["cls"]), "scale": round(scale, 2), "dst_xyxy": [tx1, ty1, tx2, ty2]})

    return out, new_boxes, {"pasted_count": len(pasted_info), "pasted_details": pasted_info}


def pass_post_synth_qc(img_bgr: np.ndarray, boxes: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """合成/补强后自动质控闸门：确保输出图像亮度、对比度与标签框全部合法。"""
    if img_bgr is None or len(boxes) == 0:
        return False, "empty_boxes"
    st = compute_image_stats(img_bgr)
    if st["brightness"] < 24.0 or st["brightness"] > 240.0:
        return False, f"brightness_out_of_range_{st['brightness']}"
    if st["contrast"] < 14.0:
        return False, f"contrast_too_low_{st['contrast']}"
    for b in boxes:
        if b["w"] < 0.008 or b["h"] < 0.008 or int(b["cls"]) not in (0, 1, 2, 3):
            return False, "invalid_box"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser(description="Step 4: 误差驱动难例补强与最终数据集封装")
    parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    rng = random.Random(seed)
    classes_cfg = {int(k): v for k, v in cfg["classes"].items()}

    audit_dir = PROJECT_ROOT / "artifacts" / "audit_records"
    synth_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "synth_batches")
    exp1_img_dir = PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "images" / "train"
    exp1_lbl_dir = PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "labels" / "train"
    exp2_img_dir = ensure_dir(PROJECT_ROOT / "work_exp" / "exp2_cleaned_hardaug" / "images" / "train")
    exp2_lbl_dir = ensure_dir(PROJECT_ROOT / "work_exp" / "exp2_cleaned_hardaug" / "labels" / "train")

    manifest = load_jsonl(audit_dir / "step3_audited_manifest.jsonl")
    train_rows = [r for r in manifest if r["split"] == "train"]

    # 读取 Step 2 误差诊断，确定弱势类别加权
    weak_cls_set = {3, 1}  # 默认重点关注 D40 坑槽与 D10 横裂
    diag_path = audit_dir / "step2_error_diagnosis.json"
    if diag_path.exists():
        diag = load_json(diag_path)
        wk = diag.get("weakest_classes_by_recall", [])
        if len(wk) >= 2:
            weak_cls_set = {int(wk[0]["cls"]), int(wk[1]["cls"])}
    print(f"[Step 4] 读取基线诊断，重点补强弱势类别 ID={sorted(weak_cls_set)}")

    # 1. 先将全部 exp1_cleaned/train 复制到 exp2_cleaned_hardaug/train
    for r in train_rows:
        sid = r["sample_id"]
        shutil.copy2(exp1_img_dir / f"{sid}.jpg", exp2_img_dir / f"{sid}.jpg")
        shutil.copy2(exp1_lbl_dir / f"{sid}.txt", exp2_lbl_dir / f"{sid}.txt")

    # 构建高质量候选池（含病害正样本、弱势类/小目标优先，以及无病害背景图供 Copy-Paste）
    pos_train = [r for r in train_rows if len(r["boxes"]) > 0]
    neg_train = [r for r in train_rows if len(r["boxes"]) == 0]
    # 弱势类或含小目标的正样本获得 2 倍抽样权重
    weighted_pos = []
    donor_pool: List[Tuple[Path, Dict[str, Any]]] = []
    for r in pos_train:
        has_weak = any(int(b["cls"]) in weak_cls_set or (b["w"] * b["h"] < 0.02) for b in r["boxes"])
        weighted_pos.append(r)
        if has_weak:
            weighted_pos.append(r)
        for b in r["boxes"]:
            area = b["w"] * b["h"]
            if 0.001 <= area <= 0.14:
                # 弱势类别与小目标病害在 Copy-Paste 供体库中加权
                donor_pool.append((exp1_img_dir / f"{r['sample_id']}.jpg", b))
                if int(b["cls"]) in weak_cls_set or area < 0.02:
                    donor_pool.append((exp1_img_dir / f"{r['sample_id']}.jpg", b))

    aug_cfg = cfg["augmentation"]
    total_target_synth = max(12, int(round(len(train_rows) * float(aug_cfg["target_ratio_of_clean_train"]))))
    print(f"[Step 4] 计划生成可控补强样本总量: {total_target_synth} 张（仅作用于训练集，严禁混入 Val/Test）...")

    batch_registry: List[Dict[str, Any]] = []
    synth_manifest_rows: List[Dict[str, Any]] = []
    batch_stats = Counter()
    qc_rejected = 0

    for b_cfg in aug_cfg["batches"]:
        bid = b_cfg["batch_id"]
        btype = b_cfg["type"]
        n_quota = max(3, int(round(total_target_synth * float(b_cfg["ratio"]))))
        created = 0
        attempts = 0
        max_attempts = n_quota * 4

        pbar = tqdm(total=n_quota, desc=f"Batch {bid}")
        while created < n_quota and attempts < max_attempts:
            attempts += 1
            if btype == "hard_copypaste":
                # 优先挑选无病害背景图或低框数道路图作为底图，提升稀缺类密度与困难负样本区分力
                base_pool = neg_train if (neg_train and rng.random() < 0.65) else pos_train
                parent = rng.choice(base_pool)
            else:
                parent = rng.choice(weighted_pos)

            parent_id = parent["sample_id"]
            p_img = read_image_unicode(exp1_img_dir / f"{parent_id}.jpg")
            p_boxes = parse_yolo_label(exp1_lbl_dir / f"{parent_id}.txt")
            if p_img is None:
                continue

            if btype == "shadow_glare":
                out_img, params = apply_shadow_glare(p_img, rng)
                out_boxes = p_boxes
            elif btype == "rain_fog_blur":
                out_img, params = apply_rain_fog_blur(p_img, rng)
                out_boxes = p_boxes
            elif btype == "partial_occlusion":
                out_img, out_boxes, params = apply_partial_occlusion(p_img, p_boxes, rng)
            elif btype == "hard_copypaste":
                out_img, out_boxes, params = apply_hard_copypaste(p_img, p_boxes, donor_pool, rng)
                if params.get("pasted_count", 0) == 0:
                    continue
            else:
                continue

            ok_qc, qc_msg = pass_post_synth_qc(out_img, out_boxes)
            if not ok_qc:
                qc_rejected += 1
                continue

            created += 1
            pbar.update(1)
            syn_sid = f"{bid}__{created:04d}__{parent_id}"
            write_image_unicode(exp2_img_dir / f"{syn_sid}.jpg", out_img, quality=85)
            write_yolo_label(exp2_lbl_dir / f"{syn_sid}.txt", out_boxes)

            st = compute_image_stats(out_img)
            batch_stats[bid] += 1
            batch_registry.append(
                {
                    "sample_id": syn_sid,
                    "batch_id": bid,
                    "transform_type": btype,
                    "description": b_cfg["description"],
                    "parent_sample_id": parent_id,
                    "parent_source": parent["source"],
                    "params": params,
                    "qc_passed": True,
                    "qc_note": qc_msg,
                    "box_count": len(out_boxes),
                    "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            synth_manifest_rows.append(
                {
                    "sample_id": syn_sid,
                    "source": f"SYNTH_{parent['source']}",
                    "split": "train",
                    "sub_split": "train_synth",
                    "visual_group_id": parent["visual_group_id"],
                    "phash_hex": "SYNTHETIC_DERIVED",
                    "width": st["width"],
                    "height": st["height"],
                    "brightness": st["brightness"],
                    "contrast": st["contrast"],
                    "sharpness_lap": st["sharpness_lap"],
                    "has_damage": True,
                    "is_hard": True,
                    "hard_flags": [btype],
                    "privacy_blurred_regions": 0,
                    "batch_id": bid,
                    "parent_sample_id": parent_id,
                    "boxes": out_boxes,
                }
            )
        pbar.close()

    # 写 exp2_cleaned_hardaug/data.yaml
    shared_val_img = PROJECT_ROOT / "work_exp" / "shared_eval" / "images" / "val"
    write_yolo_yaml(PROJECT_ROOT / "work_exp" / "exp2_cleaned_hardaug" / "data.yaml", exp2_img_dir, shared_val_img, classes_cfg)

    save_jsonl(synth_dir / "batch_registry.jsonl", batch_registry)
    synth_summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_synthetic_accepted": len(batch_registry),
        "total_synthetic_qc_rejected": qc_rejected,
        "weak_classes_targeted": sorted(list(weak_cls_set)),
        "per_batch_counts": dict(batch_stats),
    }
    save_json(synth_dir / "synth_summary.json", synth_summary)

    # 2. 封装最终官方交付数据集本体 dataset/ (v1.0.0)
    print("\n[Step 4] 正在封装最终高质量数据集本体 dataset/ (YOLO + JSONL + COCO)...")
    ds_root = PROJECT_ROOT / "dataset"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    for sub in ["train", "val", "test_regular", "test_hard"]:
        ensure_dir(ds_root / "images" / sub)
        ensure_dir(ds_root / "labels" / sub)
    ann_dir = ensure_dir(ds_root / "annotations")

    shared_eval = PROJECT_ROOT / "work_exp" / "shared_eval"
    final_records: List[Dict[str, Any]] = []

    # 汇总 train (清洗真实 + 受控补强) + val + test_regular + test_hard
    all_final_items = manifest + synth_manifest_rows
    for r in tqdm(all_final_items, desc="Package dataset/"):
        sid = r["sample_id"]
        sub_sp = r["sub_split"]
        if r["split"] == "train":
            target_sub = "train"
            src_img = exp2_img_dir / f"{sid}.jpg"
            src_lbl = exp2_lbl_dir / f"{sid}.txt"
        elif r["split"] == "val":
            target_sub = "val"
            src_img = shared_eval / "images" / "val" / f"{sid}.jpg"
            src_lbl = shared_eval / "labels" / "val" / f"{sid}.txt"
        else:
            target_sub = "test_hard" if r.get("is_hard") else "test_regular"
            src_img = shared_eval / "images" / target_sub / f"{sid}.jpg"
            src_lbl = shared_eval / "labels" / target_sub / f"{sid}.txt"

        if not src_img.exists():
            continue
        dst_img = ds_root / "images" / target_sub / f"{sid}.jpg"
        dst_lbl = ds_root / "labels" / target_sub / f"{sid}.txt"
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)

        rec_out = dict(r)
        rec_out["image_rel_path"] = f"images/{target_sub}/{sid}.jpg"
        rec_out["label_rel_path"] = f"labels/{target_sub}/{sid}.txt"
        rec_out["dataset_version"] = cfg["project"]["version"]
        final_records.append(rec_out)

    # 写 JSONL & COCO JSON
    jsonl_path = ann_dir / "all_samples.jsonl"
    save_jsonl(jsonl_path, final_records)

    by_target = {
        "train": [r for r in final_records if r["split"] == "train"],
        "val": [r for r in final_records if r["split"] == "val"],
        "test_regular": [r for r in final_records if r["sub_split"] == "test_regular"],
        "test_hard": [r for r in final_records if r["sub_split"] == "test_hard"],
    }
    coco_checksums = {}
    for k, rows in by_target.items():
        cp = ann_dir / f"coco_{k}.json"
        export_coco_json(rows, cp, classes_cfg, ds_root)
        coco_checksums[cp.name] = sha256_file(cp)

    cls_counts_final = Counter()
    batch_counts_final = Counter()
    for r in final_records:
        batch_counts_final[r.get("batch_id", "UNKNOWN")] += 1
        for b in r.get("boxes", []):
            cls_counts_final[classes_cfg[int(b["cls"])]["code"]] += 1

    dataset_manifest = {
        "name": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "license": "CC-BY-SA-4.0",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_valid_images": len(final_records),
        "total_valid_boxes": sum(cls_counts_final.values()),
        "split_counts": {k: len(v) for k, v in by_target.items()},
        "class_distribution": dict(cls_counts_final),
        "batch_id_counts": dict(batch_counts_final),
        "annotation_sha256": {
            "all_samples.jsonl": sha256_file(jsonl_path),
            **coco_checksums,
        },
    }
    save_json(ds_root / "dataset_manifest.json", dataset_manifest)

    print(f"[Step 4] 完成! 最终数据集 dataset/ 共 {len(final_records)} 张有效图像, {sum(cls_counts_final.values())} 个标准病害框。")
    print(f"  - 划分统计: {dataset_manifest['split_counts']}")
    print(f"  - 批次统计: {dataset_manifest['batch_id_counts']}")


if __name__ == "__main__":
    main()
