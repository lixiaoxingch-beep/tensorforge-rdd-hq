# -*- coding: utf-8 -*-
"""
Step 5: 严控变量三组阶梯消融实验 (Exp0 Raw -> Exp1 Cleaned -> Exp2 Cleaned+HardAug)、
        常规/困难分层评测、逐样本预测导出、失败案例边界剖析与出版级可视化出图。
"""
import argparse
import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from step2_baseline_and_diagnose import evaluate_per_sample, train_fixed_yolo
from utils import (
    PROJECT_ROOT,
    detect_device_and_profile,
    ensure_dir,
    load_config,
    load_json,
    load_jsonl,
    read_image_unicode,
    save_json,
    save_jsonl,
    seed_everything,
    setup_matplotlib_cn,
    setup_proxy,
    yolo_to_xyxy_norm,
)


CLS_COLORS = {
    0: (46, 204, 113),   # D00 绿
    1: (52, 152, 219),   # D10 蓝
    2: (241, 196, 15),   # D20 黄
    3: (231, 76, 60),    # D40 红
}


def run_yolo_val_metrics(weights: Path, eval_yaml: Path, imgsz: int, device: str, batch: int) -> Dict[str, Any]:
    """调用 Ultralytics 官方 val 接口计算标准 COCO/VOC mAP50、mAP50-95、P、R 及各类 AP50。"""
    import os as _os
    safe_workers = 0 if _os.name == "nt" else 2
    model = YOLO(str(weights))
    try:
        metrics = model.val(
            data=str(eval_yaml),
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=safe_workers,
            conf=0.001,
            iou=0.50,
            verbose=False,
            plots=False,
        )
    except Exception as e:
        print(f"  [Warn] YOLO val ({eval_yaml.name}) 返回异常: {e}")
        return {"mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "per_class_ap50": {}}
    box = metrics.box
    map50 = float(getattr(box, "map50", 0.0) or 0.0)
    map50_95 = float(getattr(box, "map", 0.0) or 0.0)
    mp = float(getattr(box, "mp", 0.0) or 0.0)
    mr = float(getattr(box, "mr", 0.0) or 0.0)
    f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0

    per_cls_ap50 = {}
    ap50_arr = getattr(box, "ap50", None)
    ap_cls_idx = getattr(box, "ap_class_index", None)
    if ap50_arr is not None and ap_cls_idx is not None:
        for cid, val in zip(ap_cls_idx, ap50_arr):
            per_cls_ap50[str(int(cid))] = round(float(val), 4)

    return {
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1": round(f1, 4),
        "per_class_ap50": per_cls_ap50,
    }


def draw_boxes_bgr(img_bgr: np.ndarray, boxes: List[Dict[str, Any]], classes_cfg: Dict[int, Dict[str, str]], is_pred: bool = False) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    for b in boxes:
        cid = int(b["cls"])
        x1, y1, x2, y2 = yolo_to_xyxy_norm(b)
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        color = CLS_COLORS.get(cid, (255, 255, 255))
        cv2.rectangle(canvas, p1, p2, color, 2)
        code = classes_cfg[cid]["code"]
        txt = f"{code} {b['conf']:.2f}" if is_pred and "conf" in b else code
        cv2.putText(canvas, txt, (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return canvas


def generate_figures(
    ablation_summary: Dict[str, Any],
    exp0_preds: List[Dict[str, Any]],
    exp2_preds: List[Dict[str, Any]],
    classes_cfg: Dict[int, Dict[str, str]],
) -> List[str]:
    setup_matplotlib_cn()
    fig_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "figures")
    saved = []

    step1_stats = load_json(PROJECT_ROOT / "artifacts" / "audit_records" / "step1_quality_stats.json")
    ds_manifest = load_json(PROJECT_ROOT / "dataset" / "dataset_manifest.json")

    # --- 图 1：数据治理漏斗 + 类别分布 + 防泄露对比 ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=180)
    # 1a: 数据治理演化量
    stages = ["原始扫描", "坏图过滤后", "pHash去重后", "最终数据集\n(含可控补强)"]
    vals = [
        step1_stats["raw_scanned_images"],
        step1_stats["valid_before_dedup"],
        step1_stats["kept_unique_images"],
        ds_manifest["total_valid_images"],
    ]
    bars = axes[0].bar(stages, vals, color=["#95a5a6", "#5dade2", "#2e86c1", "#1e8449"], width=0.55)
    axes[0].set_title("数据治理全链路样本量演化", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("图像数量 (张)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, f"{int(b.get_height())}", ha="center", fontsize=9)

    # 1b: 最终数据集 4 类病害分布
    cls_codes = [classes_cfg[i]["code"] for i in range(4)]
    cls_zh = [f"{classes_cfg[i]['code']}\n{classes_cfg[i]['name_zh']}" for i in range(4)]
    cls_vals = [ds_manifest["class_distribution"].get(c, 0) for c in cls_codes]
    bars2 = axes[1].bar(cls_zh, cls_vals, color=["#27ae60", "#2980b9", "#f39c12", "#c0392b"], width=0.55)
    axes[1].set_title("最终数据集 4 类病害标注框分布", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("标注框数量 (个)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(1, max(cls_vals)) * 0.02, f"{int(b.get_height())}", ha="center", fontsize=9)

    # 1c: 防泄露切分对比
    leak_info = step1_stats["anti_leakage_verification"]
    l_labels = ["传统随机切分\n(跨集泄露视觉簇)", "本方案 Group Split\n(跨集泄露视觉簇)"]
    l_vals = [leak_info["naive_random_split_leaked_groups"], leak_info["our_group_split_leaked_groups"]]
    bars3 = axes[2].bar(l_labels, l_vals, color=["#e74c3c", "#27ae60"], width=0.45)
    axes[2].set_title("防数据泄露切分核验对比", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("跨集泄露的连续帧簇数")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars3:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + max(1, max(l_vals)) * 0.03, f"{int(b.get_height())}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    p1 = fig_dir / "fig1_data_pipeline_overview.png"
    plt.savefig(p1, bbox_inches="tight")
    plt.close()
    saved.append(p1.name)

    # --- 图 2：三组阶梯消融指标对比 (Test-All / Test-Regular / Test-Hard) ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=180)
    exp_keys = ["exp0_raw", "exp1_cleaned", "exp2_cleaned_hardaug"]
    exp_labels = ["Exp0: 原始基线", "Exp1: 清洗+双模型检错", "Exp2: 清洗+难例补强"]
    colors = ["#7f8c8d", "#3498db", "#e67e22"]
    subsets = [("test_all", "全量独立测试集 (Test-All)"), ("test_regular", "常规工况子集 (Test-Regular)"), ("test_hard", "困难工况子集 (Test-Hard)")]
    metric_keys = ["mAP50", "mAP50_95", "recall", "f1"]
    metric_names = ["mAP@0.5", "mAP@0.5:0.95", "Recall", "F1"]

    x = np.arange(len(metric_keys))
    width = 0.25
    for ax, (sub_k, title) in zip(axes, subsets):
        for ei, (ek, elab, col) in enumerate(zip(exp_keys, exp_labels, colors)):
            ys = [ablation_summary["experiments"][ek]["yolo_val"][sub_k][mk] * 100.0 for mk in metric_keys]
            bars = ax.bar(x + (ei - 1) * width, ys, width, label=elab, color=col)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names)
        ax.set_ylabel("指标 (%)")
        ax.set_ylim(0, min(105, max(50, ax.get_ylim()[1] + 10)))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    p2 = fig_dir / "fig2_ablation_metrics.png"
    plt.savefig(p2, bbox_inches="tight")
    plt.close()
    saved.append(p2.name)

    # --- 图 3：困难工况分桶 Recall 演进对比 ---
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=180)
    cand_buckets = [
        ("scale_small(<1.5%)", "微细/小目标\n(<1.5%面积)"),
        ("light_dark(<78)", "暗光/强阴影\n(亮度<78)"),
        ("contrast_low(<34)", "低对比度/雨雾\n(标准差<34)"),
        ("sharpness_blur(<85)", "轻微运动模糊\n(Lap<85)"),
        ("subset_hard", "困难工况汇总\n(Test-Hard)"),
        ("subset_regular", "常规工况汇总\n(Test-Regular)"),
    ]
    active_buckets = [(k, lbl) for k, lbl in cand_buckets if k in ablation_summary["experiments"]["exp0_raw"]["buckets"]]
    if active_buckets:
        bx = np.arange(len(active_buckets))
        bw = 0.25
        for ei, (ek, elab, col) in enumerate(zip(exp_keys, exp_labels, colors)):
            ys = [ablation_summary["experiments"][ek]["buckets"][k]["recall"] * 100.0 for k, _ in active_buckets]
            bars = ax.bar(bx + (ei - 1) * bw, ys, bw, label=elab, color=col)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=8)
        ax.set_xticks(bx)
        ax.set_xticklabels([lbl for _, lbl in active_buckets])
        ax.set_ylabel("Recall (%)")
        ax.set_title("按困难工况分桶的召回率阶梯演进（Exp0 → Exp1 → Exp2）", fontsize=12, fontweight="bold")
        ax.set_ylim(0, min(105, max(50, ax.get_ylim()[1] + 10)))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)
    plt.tight_layout()
    p3 = fig_dir / "fig3_error_bucket_gain.png"
    plt.savefig(p3, bbox_inches="tight")
    plt.close()
    saved.append(p3.name)

    # --- 图 4：典型改善案例（Bad Case 修复）+ 诚实失败边界案例可视化 ---
    e0_map = {r["sample_id"]: r for r in exp0_preds}
    e2_map = {r["sample_id"]: r for r in exp2_preds}
    improved_cands = []
    failure_cands = []
    for sid, r2 in e2_map.items():
        r0 = e0_map.get(sid)
        if not r0 or r2["gt_count"] == 0:
            continue
        gain = r2["sample_f1"] - r0["sample_f1"]
        if gain > 0.05:
            improved_cands.append((gain, r2["is_hard"], sid))
        if r2["fn"] > 0 and r2["sample_recall"] < 0.5:
            failure_cands.append((r2["fn"], r2["is_hard"], sid))

    improved_cands.sort(reverse=True)
    failure_cands.sort(reverse=True)

    pick_imp = [x[2] for x in improved_cands[:2]]
    pick_fail = [x[2] for x in failure_cands[:2]]
    # 若不足则从有 GT 的测试图补齐展示
    fallback = [r["sample_id"] for r in exp2_preds if r["gt_count"] > 0]
    while len(pick_imp) < 2 and fallback:
        c = fallback.pop(0)
        if c not in pick_imp:
            pick_imp.append(c)
    while len(pick_fail) < 1 and fallback:
        c = fallback.pop(-1)
        if c not in pick_imp and c not in pick_fail:
            pick_fail.append(c)

    show_list = [(sid, "典型改善案例 (Bad Case 修复)") for sid in pick_imp] + [(sid, "诚实失败边界案例 (仍存在漏检/难例)") for sid in pick_fail[:1]]
    test_img_dir = PROJECT_ROOT / "work_exp" / "shared_eval" / "images" / "test_all"

    if show_list:
        nrows = len(show_list)
        fig, axes = plt.subplots(nrows, 3, figsize=(13.5, 4.1 * nrows), dpi=160)
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        for ri, (sid, tag) in enumerate(show_list):
            img_bgr = read_image_unicode(test_img_dir / f"{sid}.jpg")
            if img_bgr is None:
                continue
            r0 = e0_map[sid]
            r2 = e2_map[sid]
            vis_gt = cv2.cvtColor(draw_boxes_bgr(img_bgr, r2["gt_boxes"], classes_cfg, is_pred=False), cv2.COLOR_BGR2RGB)
            vis_e0 = cv2.cvtColor(draw_boxes_bgr(img_bgr, r0["pred_boxes"], classes_cfg, is_pred=True), cv2.COLOR_BGR2RGB)
            vis_e2 = cv2.cvtColor(draw_boxes_bgr(img_bgr, r2["pred_boxes"], classes_cfg, is_pred=True), cv2.COLOR_BGR2RGB)

            axes[ri, 0].imshow(vis_gt)
            axes[ri, 0].set_title(f"{tag}\n真值标注 GT ({sid[:24]})", fontsize=9)
            axes[ri, 1].imshow(vis_e0)
            axes[ri, 1].set_title(f"Exp0 原始基线预测\nTP={r0['tp']} FP={r0['fp']} FN={r0['fn']} F1={r0['sample_f1']:.2f}", fontsize=9)
            axes[ri, 2].imshow(vis_e2)
            axes[ri, 2].set_title(f"Exp2 本数据集预测\nTP={r2['tp']} FP={r2['fp']} FN={r2['fn']} F1={r2['sample_f1']:.2f}", fontsize=9)
            for ci in range(3):
                axes[ri, ci].axis("off")

        plt.tight_layout()
        p4 = fig_dir / "fig4_visual_cases_and_failures.png"
        plt.savefig(p4, bbox_inches="tight")
        plt.close()
        saved.append(p4.name)

    return saved


def main():
    parser = argparse.ArgumentParser(description="Step 5: 三组严控变量消融训练、分层评测与可视化")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--no-proxy", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    setup_proxy(cfg, disable_proxy=args.no_proxy)
    device, prof_name, prof = detect_device_and_profile(cfg, args.profile)

    classes_cfg = {int(k): v for k, v in cfg["classes"].items()}
    exp_root = ensure_dir(PROJECT_ROOT / "artifacts" / "experiments")
    audit_dir = PROJECT_ROOT / "artifacts" / "audit_records"
    shared_eval = PROJECT_ROOT / "work_exp" / "shared_eval"

    imgsz = int(prof["imgsz"])
    epochs = int(prof["epochs"])
    batch = int(prof["batch"])
    workers = int(prof["workers"])
    fixed_model = cfg["training"]["fixed_eval_model"]

    # 1. 训练 Exp1 (清洗+双模型检错) 与 Exp2 (清洗+难例补强)，Exp0 已在 Step 2 训练完成
    exp_configs = [
        ("exp0_raw", PROJECT_ROOT / "work_exp" / "exp0_raw" / "data.yaml", "原始未治理基线"),
        ("exp1_cleaned", PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "data.yaml", "规范清洗 + pHash去重 + 异构双模型检错"),
        ("exp2_cleaned_hardaug", PROJECT_ROOT / "work_exp" / "exp2_cleaned_hardaug" / "data.yaml", "清洗去噪 + 误差驱动可控难例补强（最终版）"),
    ]

    weights_map: Dict[str, Path] = {}
    for ek, dyaml, desc in exp_configs:
        print(f"\n[Step 5] 准备/训练 {ek} ({desc}) ...")
        w_pt = train_fixed_yolo(
            data_yaml=dyaml,
            run_name=ek,
            save_root=exp_root,
            model_name=fixed_model,
            device=device,
            imgsz=imgsz,
            epochs=epochs,
            batch=batch,
            workers=workers,
            seed=seed,
        )
        weights_map[ek] = w_pt

    # 2. 在完全固定的独立测试集 (test_all / test_regular / test_hard) 上统一评测三组模型
    manifest = load_jsonl(audit_dir / "step1_clean_manifest.jsonl")
    test_rows = [r for r in manifest if r["split"] == "test"]

    ablation_results: Dict[str, Any] = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "controlled_variables": {
            "fixed_model": fixed_model,
            "profile": prof_name,
            "device": device,
            "imgsz": imgsz,
            "epochs": epochs,
            "batch": batch,
            "seed": seed,
            "shared_val_images": len([r for r in manifest if r["split"] == "val"]),
            "shared_test_all_images": len(test_rows),
            "shared_test_regular_images": len([r for r in test_rows if not r.get("is_hard")]),
            "shared_test_hard_images": len([r for r in test_rows if r.get("is_hard")]),
        },
        "experiments": {},
    }

    per_sample_cache: Dict[str, List[Dict[str, Any]]] = {}
    for ek, _, desc in exp_configs:
        print(f"[Step 5] 评测 {ek} ...")
        w_pt = weights_map[ek]
        yolo_val_dict = {}
        for sub in ["test_all", "test_regular", "test_hard"]:
            eval_yaml = shared_eval / f"eval_{sub}.yaml"
            yolo_val_dict[sub] = run_yolo_val_metrics(w_pt, eval_yaml, imgsz=imgsz, device=device, batch=batch)

        per_sample, diag = evaluate_per_sample(
            weights_path=w_pt,
            manifest_rows=test_rows,
            img_dir=shared_eval / "images" / "test_all",
            lbl_dir=shared_eval / "labels" / "test_all",
            imgsz=imgsz,
            device=device,
        )
        per_sample_cache[ek] = per_sample
        pred_jsonl = exp_root / f"{ek}_test_predictions.jsonl"
        save_jsonl(pred_jsonl, per_sample)

        ablation_results["experiments"][ek] = {
            "description": desc,
            "weights_rel_path": str(w_pt.relative_to(PROJECT_ROOT).as_posix()),
            "predictions_jsonl": str(pred_jsonl.relative_to(PROJECT_ROOT).as_posix()),
            "yolo_val": yolo_val_dict,
            "buckets": diag["buckets"],
            "per_class_sample_eval": diag["per_class"],
        }

    # 计算相对 Exp0 的净增益
    def _delta(e_new: str, sub: str, key: str) -> float:
        return round(
            ablation_results["experiments"][e_new]["yolo_val"][sub][key]
            - ablation_results["experiments"]["exp0_raw"]["yolo_val"][sub][key],
            4,
        )

    ablation_results["gains_vs_exp0"] = {
        "exp1_cleaned": {
            sub: {k: _delta("exp1_cleaned", sub, k) for k in ["mAP50", "mAP50_95", "recall", "f1"]}
            for sub in ["test_all", "test_regular", "test_hard"]
        },
        "exp2_cleaned_hardaug": {
            sub: {k: _delta("exp2_cleaned_hardaug", sub, k) for k in ["mAP50", "mAP50_95", "recall", "f1"]}
            for sub in ["test_all", "test_regular", "test_hard"]
        },
    }

    # 3. 诚实剖析失败案例与适用边界（从 Exp2 预测中自动挑出 Top-15 漏检/误检案例）
    exp2_failures = [r for r in per_sample_cache["exp2_cleaned_hardaug"] if (r["fn"] > 0 or r["fp"] >= 2)]
    exp2_failures.sort(key=lambda x: (x["fn"], x["fp"]), reverse=True)
    failure_summary = {
        "total_test_samples": len(test_rows),
        "exp2_samples_with_fn": sum(1 for r in per_sample_cache["exp2_cleaned_hardaug"] if r["fn"] > 0),
        "exp2_samples_with_fp": sum(1 for r in per_sample_cache["exp2_cleaned_hardaug"] if r["fp"] > 0),
        "top_failure_cases": [
            {
                "sample_id": r["sample_id"],
                "source": r["source"],
                "is_hard": r["is_hard"],
                "hard_flags": r["hard_flags"],
                "brightness": r["brightness"],
                "contrast": r["contrast"],
                "sharpness_lap": r["sharpness_lap"],
                "gt_count": r["gt_count"],
                "pred_count": r["pred_count"],
                "tp": r["tp"],
                "fp": r["fp"],
                "fn": r["fn"],
                "likely_root_cause": (
                    "极微细远景裂缝或低光照阴影遮挡导致纹理对比度不足"
                    if ("small_thin_damage" in r["hard_flags"] or "low_light_shadow" in r["hard_flags"])
                    else ("跨地区路面材质差异或轻微运动模糊导致特征响应偏弱" if r["fn"] > 0 else "路面阴影/修补痕/标线边缘触发误检")
                ),
            }
            for r in exp2_failures[:15]
        ],
    }
    save_json(exp_root / "failure_cases_boundary.json", failure_summary)

    # 4. 生成 4 张高清可视化图表
    figs = generate_figures(ablation_results, per_sample_cache["exp0_raw"], per_sample_cache["exp2_cleaned_hardaug"], classes_cfg)
    ablation_results["generated_figures"] = figs
    save_json(exp_root / "ablation_summary.json", ablation_results)

    print("\n================ 三组阶梯消融核心结果 ================")
    for ek, _, _ in exp_configs:
        ta = ablation_results["experiments"][ek]["yolo_val"]["test_all"]
        th = ablation_results["experiments"][ek]["yolo_val"]["test_hard"]
        print(
            f"  {ek:22s} | Test-All mAP50={ta['mAP50']:.4f} mAP50-95={ta['mAP50_95']:.4f} R={ta['recall']:.4f} "
            f"| Test-Hard mAP50={th['mAP50']:.4f} R={th['recall']:.4f}"
        )
    print(f"  已生成图表: {figs}")


if __name__ == "__main__":
    main()
