# -*- coding: utf-8 -*-
"""
Step 2: Exp0 原始基线模型训练（固定轻量检测模型 YOLOv8n）+ 误差分桶诊断。
目的：
  1. 建立“未经治理的原始公开数据”基线成绩（Exp0 Raw）；
  2. 按目标尺度、病害类别、亮度/阴影、对比度、清晰度与来源域对基线预测做误差分桶诊断，
     用硬数据证明原始数据在微细裂缝、暗光阴影、低对比度及跨源场景下的真实短板。
"""
import argparse
import datetime
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from ultralytics import YOLO

from utils import (
    PROJECT_ROOT,
    box_iou_norm,
    detect_device_and_profile,
    ensure_dir,
    load_config,
    load_jsonl,
    parse_yolo_label,
    save_json,
    save_jsonl,
    seed_everything,
    setup_proxy,
)


def load_yolo_model_safe(model_name: str) -> YOLO:
    """优先加载仓库内置的官方预训练权重 (weights_pretrained/)，消除代理 CDN 重定向 403 风险；若缺失再尝试在线下载或架构初始化。"""
    bundled = PROJECT_ROOT / "weights_pretrained" / Path(model_name).name
    if bundled.exists() and bundled.stat().st_size > 1_000_000:
        return YOLO(str(bundled))
    try:
        return YOLO(model_name)
    except Exception as e:
        yaml_name = Path(model_name).name.replace(".pt", ".yaml")
        print(f"  [Warn] 加载预训练权重 {model_name} 失败 ({e})，自动改用 {yaml_name} 架构初始化。")
        return YOLO(yaml_name)


def train_fixed_yolo(
    data_yaml: Path,
    run_name: str,
    save_root: Path,
    model_name: str,
    device: str,
    imgsz: int,
    epochs: int,
    batch: int,
    workers: int,
    seed: int,
) -> Path:
    """严格控制变量的固定模型训练入口（Exp0 / Exp1 / Exp2 全部复用同一超参、种子与增强策略）。"""
    best_pt = save_root / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"  [Skip] 检测到已有训练权重 {best_pt}，跳过重复训练。")
        return best_pt

    model = load_yolo_model_safe(model_name)
    use_amp = device != "cpu"
    import os as _os
    safe_workers = 0 if _os.name == "nt" else workers
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=safe_workers,
        cache="ram",
        seed=seed,
        deterministic=True,
        amp=use_amp,
        project=str(save_root),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        patience=max(8, epochs // 2),
        verbose=False,
        plots=True,
    )
    if not best_pt.exists():
        last_pt = save_root / run_name / "weights" / "last.pt"
        if last_pt.exists():
            shutil.copy2(last_pt, best_pt)
    return best_pt


def evaluate_per_sample(
    weights_path: Path,
    manifest_rows: List[Dict[str, Any]],
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int,
    device: str,
    conf_thresh: float = 0.25,
    iou_match_thresh: float = 0.50,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """逐样本推理并统计精确的 TP/FP/FN、逐类别与分桶召回诊断。"""
    model = YOLO(str(weights_path))
    per_sample_records: List[Dict[str, Any]] = []

    bucket_stats = defaultdict(lambda: {"gt": 0, "tp": 0, "fp": 0, "fn": 0})
    class_stats = defaultdict(lambda: {"gt": 0, "tp": 0, "fp": 0})

    img_paths = [img_dir / f"{r['sample_id']}.jpg" for r in manifest_rows]
    # 分批推理，兼容大测试集低内存占用
    bs = 16
    for start in range(0, len(manifest_rows), bs):
        batch_rows = manifest_rows[start : start + bs]
        batch_paths = [str(p) for p in img_paths[start : start + bs] if p.exists()]
        if not batch_paths:
            continue
        results = model.predict(
            source=batch_paths,
            imgsz=imgsz,
            conf=conf_thresh,
            iou=0.50,
            device=device,
            verbose=False,
        )
        res_by_stem = {Path(res.path).stem: res for res in results}

        for row in batch_rows:
            sid = row["sample_id"]
            gt_boxes = parse_yolo_label(lbl_dir / f"{sid}.txt")
            preds: List[Dict[str, Any]] = []
            res = res_by_stem.get(sid)
            if res is not None and res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy()
                for b, cf, cl in zip(xywhn, confs, clss):
                    preds.append(
                        {
                            "cls": int(cl),
                            "conf": round(float(cf), 4),
                            "xc": round(float(b[0]), 6),
                            "yc": round(float(b[1]), 6),
                            "w": round(float(b[2]), 6),
                            "h": round(float(b[3]), 6),
                        }
                    )
            preds.sort(key=lambda x: x["conf"], reverse=True)

            # 贪婪 IoU 匹配 (按类别)
            matched_gt = set()
            tp_cnt = 0
            fp_cnt = 0
            matched_gt_flags = [False] * len(gt_boxes)

            for p in preds:
                best_iou = 0.0
                best_gi = -1
                for gi, g in enumerate(gt_boxes):
                    if gi in matched_gt or int(g["cls"]) != int(p["cls"]):
                        continue
                    iou = box_iou_norm(p, g)
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if best_iou >= iou_match_thresh and best_gi >= 0:
                    matched_gt.add(best_gi)
                    matched_gt_flags[best_gi] = True
                    tp_cnt += 1
                    class_stats[int(p["cls"])]["tp"] += 1
                else:
                    fp_cnt += 1
                    class_stats[int(p["cls"])]["fp"] += 1

            fn_cnt = len(gt_boxes) - tp_cnt
            for gi, g in enumerate(gt_boxes):
                class_stats[int(g["cls"])]["gt"] += 1
                # 目标尺度分桶
                area = g["w"] * g["h"]
                scale_b = "scale_small(<1.5%)" if area < 0.015 else ("scale_medium(1.5%-6%)" if area < 0.06 else "scale_large(>=6%)")
                bucket_stats[scale_b]["gt"] += 1
                if matched_gt_flags[gi]:
                    bucket_stats[scale_b]["tp"] += 1
                else:
                    bucket_stats[scale_b]["fn"] += 1

            # 图像级物理条件分桶
            img_buckets = [f"source_{row['source']}"]
            img_buckets.append("light_dark(<78)" if row["brightness"] < 78 else ("light_bright(>185)" if row["brightness"] > 185 else "light_normal"))
            img_buckets.append("contrast_low(<34)" if row["contrast"] < 34 else "contrast_normal")
            img_buckets.append("sharpness_blur(<85)" if row["sharpness_lap"] < 85 else "sharpness_clear")
            img_buckets.append("subset_hard" if row.get("is_hard") else "subset_regular")

            for bk in img_buckets:
                bucket_stats[bk]["gt"] += len(gt_boxes)
                bucket_stats[bk]["tp"] += tp_cnt
                bucket_stats[bk]["fp"] += fp_cnt
                bucket_stats[bk]["fn"] += fn_cnt

            prec = tp_cnt / (tp_cnt + fp_cnt) if (tp_cnt + fp_cnt) > 0 else (1.0 if len(gt_boxes) == 0 else 0.0)
            rec = tp_cnt / len(gt_boxes) if len(gt_boxes) > 0 else (1.0 if fp_cnt == 0 else 0.0)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            per_sample_records.append(
                {
                    "sample_id": sid,
                    "source": row["source"],
                    "sub_split": row.get("sub_split", "test"),
                    "is_hard": row.get("is_hard", False),
                    "hard_flags": row.get("hard_flags", []),
                    "brightness": row["brightness"],
                    "contrast": row["contrast"],
                    "sharpness_lap": row["sharpness_lap"],
                    "gt_count": len(gt_boxes),
                    "pred_count": len(preds),
                    "tp": tp_cnt,
                    "fp": fp_cnt,
                    "fn": fn_cnt,
                    "sample_precision": round(prec, 4),
                    "sample_recall": round(rec, 4),
                    "sample_f1": round(f1, 4),
                    "gt_boxes": gt_boxes,
                    "pred_boxes": preds,
                }
            )

    # 汇总分桶召回与 F1
    bucket_summary = {}
    for bk, st in sorted(bucket_stats.items()):
        r = st["tp"] / st["gt"] if st["gt"] > 0 else 0.0
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) > 0 else 0.0
        bucket_summary[bk] = {
            **st,
            "recall": round(r, 4),
            "precision": round(p, 4),
        }

    class_summary = {}
    for cid in range(4):
        st = class_stats[cid]
        r = st["tp"] / st["gt"] if st["gt"] > 0 else 0.0
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        class_summary[str(cid)] = {
            **st,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    return per_sample_records, {"buckets": bucket_summary, "per_class": class_summary}


def main():
    parser = argparse.ArgumentParser(description="Step 2: Exp0 原始基线训练与误差分桶诊断")
    parser.add_argument("--profile", type=str, default=None, help="smoke_test / cpu_standard / gpu_full")
    parser.add_argument("--no-proxy", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    setup_proxy(cfg, disable_proxy=args.no_proxy)
    device, prof_name, prof = detect_device_and_profile(cfg, args.profile)

    print(f"[Step 2] 设备={device}, 配置档位={prof_name} (imgsz={prof['imgsz']}, epochs={prof['epochs']}, batch={prof['batch']})")

    exp_root = ensure_dir(PROJECT_ROOT / "artifacts" / "experiments")
    audit_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "audit_records")
    data_yaml = PROJECT_ROOT / "work_exp" / "exp0_raw" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到 {data_yaml}，请先运行 step1_standardize_clean_split.py")

    # 1. 训练 Exp0 Raw Baseline
    print("[Step 2] 开始训练 Exp0 (原始未治理基线 YOLOv8n)...")
    best_pt = train_fixed_yolo(
        data_yaml=data_yaml,
        run_name="exp0_raw",
        save_root=exp_root,
        model_name=cfg["training"]["fixed_eval_model"],
        device=device,
        imgsz=int(prof["imgsz"]),
        epochs=int(prof["epochs"]),
        batch=int(prof["batch"]),
        workers=int(prof["workers"]),
        seed=seed,
    )

    # 2. 在独立测试集上做逐样本误差分桶诊断（驱动 Step 4 定向补强）
    manifest = load_jsonl(audit_dir / "step1_clean_manifest.jsonl")
    test_rows = [r for r in manifest if r["split"] == "test"]
    shared_eval = PROJECT_ROOT / "work_exp" / "shared_eval"

    print(f"[Step 2] 对 {len(test_rows)} 张独立测试样本执行基线误差分桶诊断...")
    per_sample, diag = evaluate_per_sample(
        weights_path=best_pt,
        manifest_rows=test_rows,
        img_dir=shared_eval / "images" / "test_all",
        lbl_dir=shared_eval / "labels" / "test_all",
        imgsz=int(prof["imgsz"]),
        device=device,
    )

    # 找出最弱的病害类别与工况桶，供 Step 4 读取使用
    classes_cfg = {int(k): v for k, v in cfg["classes"].items()}
    weakest_classes = sorted(
        [(int(k), classes_cfg[int(k)]["code"], v["recall"], v["gt"]) for k, v in diag["per_class"].items()],
        key=lambda x: x[2],
    )
    diagnosis_report = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "profile": prof_name,
        "device": device,
        "exp0_weights": str(best_pt),
        "test_sample_count": len(test_rows),
        "buckets": diag["buckets"],
        "per_class": diag["per_class"],
        "weakest_classes_by_recall": [
            {"cls": c, "code": code, "recall": rec, "gt_count": gt} for c, code, rec, gt in weakest_classes
        ],
    }
    save_json(audit_dir / "step2_error_diagnosis.json", diagnosis_report)
    save_jsonl(exp_root / "exp0_raw_test_predictions.jsonl", per_sample)

    print("\n[Step 2] 基线误差诊断完成:")
    for c, code, rec, gt in weakest_classes:
        print(f"  - 类别 {code}: GT={gt}, Baseline Recall={rec:.3f}")
    for bk in ["scale_small(<1.5%)", "scale_large(>=6%)", "subset_regular", "subset_hard", "light_dark(<78)", "contrast_low(<34)"]:
        if bk in diag["buckets"]:
            st = diag["buckets"][bk]
            print(f"  - 分桶 {bk}: GT={st['gt']}, Recall={st['recall']:.3f}")


if __name__ == "__main__":
    main()
