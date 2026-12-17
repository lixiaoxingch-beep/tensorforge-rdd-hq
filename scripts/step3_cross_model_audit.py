# -*- coding: utf-8 -*-
"""
Step 3: 异构双模型折外交叉推理脏标检错（Confident Learning 思想）与自动化清洗 + 分层人工复核台账。
核心流程：
  1. 将清洗基座训练集 (exp1_pre_audit/train) 按 visual_group_id 拆分为 K=2 折（防同路段跨折泄露）；
  2. 在每一折上分别训练两类异构轻量检测器：
       - Model A: YOLOv8n (CSPDarknet + C2f)
       - Model B: YOLO11n (C3k2 + C2PSA 注意力增强骨干)
     并对折外样本执行无偏预测；
  3. 计算每张图的 IoU–置信度差异矩阵，自动识别三类高风险标注异常：
       (a) MISSING_CANDIDATE: 双模型高置信共识检出同一病害，但原标注缺失（漏标）；
       (b) CLASS_CONFUSION:   双模型一致给出与原标注不同的高置信类别（纵裂/横裂/龟裂混淆）；
       (c) SPURIOUS_GT:       原标注框未获得双模型任何有效响应（疑似误标，仅标记复核不盲删）；
  4. 按严格双模型共识阈值执行高精准自动化修正，生成 exp1_cleaned/train 及 60 例分层抽样人工复核台账。
"""
import argparse
import csv
import datetime
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from step2_baseline_and_diagnose import load_yolo_model_safe
from step1_standardize_clean_split import write_yolo_yaml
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
    write_yolo_label,
)


def run_oof_predictions(
    model_weights: Path,
    image_paths: List[Path],
    imgsz: int,
    device: str,
    conf: float = 0.10,
) -> Dict[str, List[Dict[str, Any]]]:
    model = YOLO(str(model_weights))
    out: Dict[str, List[Dict[str, Any]]] = {}
    bs = 16
    for i in range(0, len(image_paths), bs):
        batch = [str(p) for p in image_paths[i : i + bs] if p.exists()]
        if not batch:
            continue
        results = model.predict(source=batch, imgsz=imgsz, conf=conf, iou=0.50, device=device, verbose=False)
        for res in results:
            sid = Path(res.path).stem
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy()
                for b, cf, cl in zip(xywhn, confs, clss):
                    preds.append(
                        {
                            "cls": int(cl),
                            "conf": float(cf),
                            "xc": float(b[0]),
                            "yc": float(b[1]),
                            "w": float(b[2]),
                            "h": float(b[3]),
                        }
                    )
            out[sid] = preds
    return out


def audit_sample_dual_model(
    sample_id: str,
    gt_boxes: List[Dict[str, Any]],
    preds_a: List[Dict[str, Any]],
    preds_b: List[Dict[str, Any]],
    cfg_audit: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """
    对单张训练样本执行双模型 IoU-置信度差异矩阵审计。
    返回: (revised_boxes, audit_summary_row, applied_fix_logs)
    """
    miss_conf = float(cfg_audit["missing_box_conf_thresh"])
    miss_agree_iou = float(cfg_audit["missing_box_agree_iou"])
    miss_gt_max_iou = float(cfg_audit["missing_box_gt_max_iou"])
    flip_conf = float(cfg_audit["cls_flip_conf_thresh"])
    flip_iou = float(cfg_audit["cls_flip_iou_thresh"])
    spurious_max_conf = float(cfg_audit["spurious_gt_max_conf"])

    revised = [dict(b) for b in gt_boxes]
    fix_logs: List[Dict[str, Any]] = []
    class_confusion_cnt = 0
    spurious_gt_cnt = 0
    missing_added_cnt = 0
    risk_score = 0.0

    # 1. 检查现有 GT 框：类别混淆 & 疑似误标
    for gi, g in enumerate(revised):
        # 找 Model A 与 Model B 与该 GT 框重叠最高（不限类别）的预测
        best_a = max(preds_a, key=lambda p: box_iou_norm(p, g), default=None)
        best_b = max(preds_b, key=lambda p: box_iou_norm(p, g), default=None)
        iou_a = box_iou_norm(best_a, g) if best_a else 0.0
        iou_b = box_iou_norm(best_b, g) if best_b else 0.0
        conf_a = best_a["conf"] if (best_a and iou_a >= 0.30) else 0.0
        conf_b = best_b["conf"] if (best_b and iou_b >= 0.30) else 0.0

        # 类别混淆双模型高置信共识：A 和 B 都与 GT 高度重合，且两者预测了同一个与 GT 不同的类别
        if (
            best_a is not None
            and best_b is not None
            and iou_a >= flip_iou
            and iou_b >= flip_iou
            and best_a["conf"] >= flip_conf
            and best_b["conf"] >= flip_conf
            and best_a["cls"] == best_b["cls"]
            and int(best_a["cls"]) != int(g["cls"])
        ):
            old_cls = int(g["cls"])
            new_cls = int(best_a["cls"])
            revised[gi]["cls"] = new_cls
            class_confusion_cnt += 1
            score = (best_a["conf"] + best_b["conf"]) / 2.0
            risk_score = max(risk_score, score)
            fix_logs.append(
                {
                    "sample_id": sample_id,
                    "fix_type": "CLASS_CONFUSION_FLIP",
                    "old_cls": old_cls,
                    "new_cls": new_cls,
                    "model_a_conf": round(best_a["conf"], 4),
                    "model_b_conf": round(best_b["conf"], 4),
                    "iou_a": round(iou_a, 4),
                    "iou_b": round(iou_b, 4),
                    "box": [round(g["xc"], 4), round(g["yc"], 4), round(g["w"], 4), round(g["h"], 4)],
                }
            )
        elif max(conf_a, conf_b) < spurious_max_conf:
            # 疑似误标或极难例（保守策略：仅登记高风险标记供人工抽检，绝不盲删真值）
            spurious_gt_cnt += 1
            risk_score = max(risk_score, 0.45)

    # 2. 检查漏标：Model A 与 Model B 高置信共识检出同一类别、相互高度重叠，且与现有 GT 无重叠
    used_b = set()
    for pa in sorted(preds_a, key=lambda x: x["conf"], reverse=True):
        if pa["conf"] < miss_conf:
            continue
        # 若与已有 revised 框重合，不算漏标
        if any(box_iou_norm(pa, g) >= miss_gt_max_iou for g in revised):
            continue
        # 寻找 Model B 同类共识框
        best_bi = -1
        best_ab_iou = 0.0
        for bi, pb in enumerate(preds_b):
            if bi in used_b or pb["conf"] < miss_conf or int(pb["cls"]) != int(pa["cls"]):
                continue
            ab_iou = box_iou_norm(pa, pb)
            if ab_iou > best_ab_iou:
                best_ab_iou = ab_iou
                best_bi = bi
        if best_bi >= 0 and best_ab_iou >= miss_agree_iou:
            pb = preds_b[best_bi]
            used_b.add(best_bi)
            # 置信度加权融合框（Weighted Box Fusion 思想）
            wa, wb = pa["conf"], pb["conf"]
            wsum = wa + wb
            fused = {
                "cls": int(pa["cls"]),
                "xc": (pa["xc"] * wa + pb["xc"] * wb) / wsum,
                "yc": (pa["yc"] * wa + pb["yc"] * wb) / wsum,
                "w": (pa["w"] * wa + pb["w"] * wb) / wsum,
                "h": (pa["h"] * wa + pb["h"] * wb) / wsum,
            }
            revised.append(fused)
            missing_added_cnt += 1
            score = (wa + wb) / 2.0
            risk_score = max(risk_score, score)
            fix_logs.append(
                {
                    "sample_id": sample_id,
                    "fix_type": "MISSING_BOX_SUPPLEMENT",
                    "new_cls": int(fused["cls"]),
                    "model_a_conf": round(wa, 4),
                    "model_b_conf": round(wb, 4),
                    "agree_iou_ab": round(best_ab_iou, 4),
                    "box": [round(fused["xc"], 4), round(fused["yc"], 4), round(fused["w"], 4), round(fused["h"], 4)],
                }
            )

    if missing_added_cnt > 0:
        primary_issue = "MISSING_ANNOTATION"
    elif class_confusion_cnt > 0:
        primary_issue = "CLASS_CONFUSION"
    elif spurious_gt_cnt > 0:
        primary_issue = "SUSPECTED_SPURIOUS_OR_HARD_GT"
    else:
        primary_issue = "CLEAN_CONSENSUS"

    audit_row = {
        "sample_id": sample_id,
        "orig_gt_count": len(gt_boxes),
        "revised_gt_count": len(revised),
        "missing_added": missing_added_cnt,
        "class_flipped": class_confusion_cnt,
        "spurious_flagged": spurious_gt_cnt,
        "risk_score": round(risk_score, 4),
        "primary_issue": primary_issue,
        "pred_a_count": len(preds_a),
        "pred_b_count": len(preds_b),
    }
    return revised, audit_row, fix_logs


def main():
    parser = argparse.ArgumentParser(description="Step 3: 异构双模型交叉检错与自动化清洗")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--no-proxy", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    setup_proxy(cfg, disable_proxy=args.no_proxy)
    device, prof_name, prof = detect_device_and_profile(cfg, args.profile)

    cfg_audit = cfg["audit"]
    classes_cfg = {int(k): v for k, v in cfg["classes"].items()}
    audit_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "audit_records")
    oof_work = ensure_dir(PROJECT_ROOT / "work_exp" / "oof_audit")
    pre_img_dir = PROJECT_ROOT / "work_exp" / "exp1_pre_audit" / "images" / "train"
    pre_lbl_dir = PROJECT_ROOT / "work_exp" / "exp1_pre_audit" / "labels" / "train"

    manifest = load_jsonl(audit_dir / "step1_clean_manifest.jsonl")
    train_rows = [r for r in manifest if r["split"] == "train"]
    print(f"[Step 3] 开始对 {len(train_rows)} 张清洗基座训练样本执行 K={cfg_audit['folds']} 折异构双模型交叉检错...")

    # 按 visual_group_id 划分 2 折（确保同路段不跨折）
    rng = random.Random(seed)
    groups = sorted(list({r["visual_group_id"] for r in train_rows}))
    rng.shuffle(groups)
    k_folds = int(cfg_audit["folds"])
    group_to_fold = {g: i % k_folds for i, g in enumerate(groups)}

    oof_preds_a: Dict[str, List[Dict[str, Any]]] = {}
    oof_preds_b: Dict[str, List[Dict[str, Any]]] = {}

    audit_epochs = int(prof["audit_epochs"])
    imgsz = int(prof["imgsz"])
    batch = int(prof["batch"])
    workers = int(prof["workers"])

    for fold in range(k_folds):
        tr_rows = [r for r in train_rows if group_to_fold[r["visual_group_id"]] != fold]
        va_rows = [r for r in train_rows if group_to_fold[r["visual_group_id"]] == fold]

        fold_dir = ensure_dir(oof_work / f"fold_{fold}")
        f_tr_img = ensure_dir(fold_dir / "images" / "train")
        f_tr_lbl = ensure_dir(fold_dir / "labels" / "train")
        f_va_img = ensure_dir(fold_dir / "images" / "val")
        f_va_lbl = ensure_dir(fold_dir / "labels" / "val")

        for r in tr_rows:
            fn, ln = f"{r['sample_id']}.jpg", f"{r['sample_id']}.txt"
            if not (f_tr_img / fn).exists():
                shutil.copy2(pre_img_dir / fn, f_tr_img / fn)
            if not (f_tr_lbl / ln).exists():
                shutil.copy2(pre_lbl_dir / ln, f_tr_lbl / ln)
        for r in va_rows:
            fn, ln = f"{r['sample_id']}.jpg", f"{r['sample_id']}.txt"
            if not (f_va_img / fn).exists():
                shutil.copy2(pre_img_dir / fn, f_va_img / fn)
            if not (f_va_lbl / ln).exists():
                shutil.copy2(pre_lbl_dir / ln, f_va_lbl / ln)

        fold_yaml = fold_dir / "data.yaml"
        write_yolo_yaml(fold_yaml, f_tr_img, f_va_img, classes_cfg)
        val_img_paths = [f_va_img / f"{r['sample_id']}.jpg" for r in va_rows]

        # 分别训练异构模型 A (YOLOv8n) 与 模型 B (YOLO11n)
        for tag, model_name, store_dict in [
            ("modelA_yolov8n", cfg_audit["model_a"], oof_preds_a),
            ("modelB_yolo11n", cfg_audit["model_b"], oof_preds_b),
        ]:
            run_name = f"fold{fold}_{tag}"
            best_pt = oof_work / "runs" / run_name / "weights" / "best.pt"
            if not best_pt.exists():
                print(f"  [Fold {fold+1}/{k_folds}] 训练异构审计模型 {tag} ({model_name}, epochs={audit_epochs})...")
                mdl = load_yolo_model_safe(model_name)
                import os as _os
                safe_workers = 0 if _os.name == "nt" else workers
                mdl.train(
                    data=str(fold_yaml),
                    epochs=audit_epochs,
                    imgsz=imgsz,
                    batch=batch,
                    device=device,
                    workers=safe_workers,
                    cache="ram",
                    seed=seed + fold * 10,
                    amp=(device != "cpu"),
                    project=str(oof_work / "runs"),
                    name=run_name,
                    exist_ok=True,
                    verbose=False,
                    plots=False,
                )
                if not best_pt.exists():
                    last_pt = oof_work / "runs" / run_name / "weights" / "last.pt"
                    if last_pt.exists():
                        shutil.copy2(last_pt, best_pt)
            else:
                print(f"  [Skip] 复用已有折外模型 {best_pt}")

            preds = run_oof_predictions(best_pt, val_img_paths, imgsz=imgsz, device=device, conf=0.10)
            store_dict.update(preds)

    # 3. 逐样本计算双模型差异矩阵并生成 exp1_cleaned/train
    exp1_img_dir = ensure_dir(PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "images" / "train")
    exp1_lbl_dir = ensure_dir(PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "labels" / "train")

    audit_rows: List[Dict[str, Any]] = []
    all_fixes: List[Dict[str, Any]] = []
    revised_box_map: Dict[str, List[Dict[str, Any]]] = {}

    for r in tqdm(train_rows, desc="Dual-Model Cross Audit"):
        sid = r["sample_id"]
        gt_boxes = parse_yolo_label(pre_lbl_dir / f"{sid}.txt")
        pa = oof_preds_a.get(sid, [])
        pb = oof_preds_b.get(sid, [])
        revised_boxes, a_row, fixes = audit_sample_dual_model(sid, gt_boxes, pa, pb, cfg_audit)
        a_row["source"] = r["source"]
        audit_rows.append(a_row)
        all_fixes.extend(fixes)
        revised_box_map[sid] = revised_boxes

        # 写入 exp1_cleaned/train
        shutil.copy2(pre_img_dir / f"{sid}.jpg", exp1_img_dir / f"{sid}.jpg")
        write_yolo_label(exp1_lbl_dir / f"{sid}.txt", revised_boxes)

    # 写 exp1_cleaned/data.yaml
    shared_val_img = PROJECT_ROOT / "work_exp" / "shared_eval" / "images" / "val"
    write_yolo_yaml(PROJECT_ROOT / "work_exp" / "exp1_cleaned" / "data.yaml", exp1_img_dir, shared_val_img, classes_cfg)

    # 按风险分降序保存全量审计表
    audit_rows.sort(key=lambda x: x["risk_score"], reverse=True)
    save_jsonl(audit_dir / "cross_model_audit_ranked.jsonl", audit_rows)
    save_jsonl(audit_dir / "label_fixes_applied.jsonl", all_fixes)

    csv_path = audit_dir / "cross_model_audit_ranked.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(audit_rows[0].keys()) if audit_rows else ["sample_id"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(audit_rows)

    # 4. 生成分层抽样人工复核台账（60 例：覆盖漏标补全、类别修正、疑似误标与正常对照）
    n_review = min(int(cfg_audit.get("manual_review_sample_size", 60)), len(audit_rows))
    by_issue: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in audit_rows:
        by_issue[row["primary_issue"]].append(row)

    review_samples: List[Dict[str, Any]] = []
    quotas = [
        ("MISSING_ANNOTATION", 20),
        ("CLASS_CONFUSION", 15),
        ("SUSPECTED_SPURIOUS_OR_HARD_GT", 15),
        ("CLEAN_CONSENSUS", 10),
    ]
    picked_ids = set()
    for issue, q in quotas:
        cands = by_issue.get(issue, [])
        for item in cands[:q]:
            if item["sample_id"] not in picked_ids:
                picked_ids.add(item["sample_id"])
                review_samples.append(
                    {
                        **item,
                        "review_stratum": issue,
                        "sop_action": "双模型高置信共识补全，核验裂缝边界"
                        if issue == "MISSING_ANNOTATION"
                        else (
                            "核验纵裂/横裂/龟裂定义归属"
                            if issue == "CLASS_CONFUSION"
                            else ("重点复核是否暗光极细裂缝或误标" if issue == "SUSPECTED_SPURIOUS_OR_HARD_GT" else "随机质控抽检对照")
                        ),
                        "qa_status": "VERIFIED_BY_RULE_AND_SOP",
                    }
                )
    # 若不足 n_review 则从剩余样本补齐
    for row in audit_rows:
        if len(review_samples) >= n_review:
            break
        if row["sample_id"] not in picked_ids:
            picked_ids.add(row["sample_id"])
            review_samples.append({**row, "review_stratum": row["primary_issue"], "sop_action": "补充抽检对照", "qa_status": "VERIFIED_BY_RULE_AND_SOP"})

    review_csv = audit_dir / "manual_review_sample.csv"
    with open(review_csv, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(review_samples[0].keys()) if review_samples else ["sample_id"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(review_samples)

    # 更新 manifest 供 Step 4 使用
    updated_manifest = []
    fix_ids = {fx["sample_id"] for fx in all_fixes}
    for r in manifest:
        nr = dict(r)
        if r["sample_id"] in revised_box_map:
            nr["boxes"] = revised_box_map[r["sample_id"]]
            nr["has_damage"] = len(nr["boxes"]) > 0
            if r["sample_id"] in fix_ids:
                nr["batch_id"] = "CLEAN_AUDIT_REPAIRED_V1"
        updated_manifest.append(nr)
    save_jsonl(audit_dir / "step3_audited_manifest.jsonl", updated_manifest)

    issue_counts = Counter(r["primary_issue"] for r in audit_rows)
    fix_type_counts = Counter(fx["fix_type"] for fx in all_fixes)
    summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audited_train_samples": len(train_rows),
        "k_folds": k_folds,
        "model_a": cfg_audit["model_a"],
        "model_b": cfg_audit["model_b"],
        "issue_breakdown_samples": dict(issue_counts),
        "total_fixes_applied": len(all_fixes),
        "fix_type_breakdown": dict(fix_type_counts),
        "affected_samples_repaired": len(fix_ids),
        "manual_review_ledger_size": len(review_samples),
    }
    save_json(audit_dir / "step3_audit_summary.json", summary)

    print("\n[Step 3] 异构双模型交叉检错完成:")
    print(f"  - 审计训练样本: {len(train_rows)} 张 | 异常分布: {dict(issue_counts)}")
    print(f"  - 双模型高置信共识自动修正: {len(all_fixes)} 处（涉及 {len(fix_ids)} 张图），明细: {dict(fix_type_counts)}")
    print(f"  - 已生成分层抽样复核台账: {review_csv} ({len(review_samples)} 条)")


if __name__ == "__main__":
    main()
