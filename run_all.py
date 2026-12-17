# -*- coding: utf-8 -*-
"""
TensorForge 一键端到端总控脚本 (run_all.py)
顺序执行 Step 0 ~ Step 6 及 quick_verify.py，自动检测 CPU/GPU 档位、自动配置官方代理并记录各阶段耗时。
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list) -> None:
    print(f"\n{'=' * 72}\n>>> {title}\n>>> CMD: {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"[ERROR] {title} 执行失败 (exit={proc.returncode}, 耗时 {dt:.1f}s)")
    print(f"[DONE] {title} 完成，耗时 {dt:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="TensorForge 高质量道路病害数据集一键端到端构建与验证")
    parser.add_argument("--profile", type=str, default=None, choices=["smoke_test", "cpu_standard", "gpu_full"], help="运行档位（默认自动检测 GPU/CPU）")
    parser.add_argument("--max-per-source", type=int, default=None, help="可选：覆盖每个数据源最大采样图像数")
    parser.add_argument("--local-rdd-dir", type=str, default=None, help="可选：使用本地开源 RDD2022 目录（本地离线自测）")
    parser.add_argument("--skip-download", action="store_true", help="跳过 Step 0 下载（已存在 work_raw 时使用）")
    parser.add_argument("--clean", action="store_true", help="运行前彻底清理上一次冒烟/旧实验产物，确保全新干净运行")
    parser.add_argument("--no-proxy", action="store_true", help="禁用官方代理（本地环境测试用）")
    args = parser.parse_args()

    if args.clean:
        print("[Clean] 正在清理旧运行产物 (work_raw, work_exp, artifacts, dataset, docs)...")
        for dname in ["work_raw", "work_exp", "artifacts", "dataset", "docs"]:
            shutil.rmtree(ROOT / dname, ignore_errors=True)

    py = sys.executable
    common_flags = []
    if args.profile:
        common_flags += ["--profile", args.profile]
    if args.no_proxy:
        common_flags += ["--no-proxy"]

    # 确保 python-docx 可用（用于生成精美 Word 设计报告）
    try:
        import docx  # noqa: F401
    except ImportError:
        print("[Init] 检测到未安装 python-docx，尝试自动安装...")
        subprocess.run([py, "-m", "pip", "install", "-q", "python-docx"], check=False)

    t_all = time.time()

    if not args.skip_download:
        s0_cmd = [py, "scripts/step0_download_data.py"] + common_flags
        if args.max_per_source is not None:
            s0_cmd += ["--max-per-source", str(args.max_per_source)]
        if args.local_rdd_dir:
            s0_cmd += ["--local-rdd-dir", args.local_rdd_dir]
        run_step("Step 0: 合规公开数据获取与来源清单登记", s0_cmd)

    run_step("Step 1: 统一 Schema 清洗、去重、脱敏与防泄露 Group Split", [py, "scripts/step1_standardize_clean_split.py"])
    run_step("Step 2: Exp0 原始基线训练与误差分桶诊断", [py, "scripts/step2_baseline_and_diagnose.py"] + common_flags)
    run_step("Step 3: 异构双模型折外交叉检错与自动化清洗", [py, "scripts/step3_cross_model_audit.py"] + common_flags)
    run_step("Step 4: 误差驱动可控物理补强与最终数据集封装", [py, "scripts/step4_hard_case_augment.py"])
    run_step("Step 5: 严控变量三组消融实验、分层评测与可视化", [py, "scripts/step5_ablation_and_eval.py"] + common_flags)
    run_step("Step 6: 自动生成全部文档交付物与 Word 设计说明", [py, "scripts/step6_generate_deliverables.py"])
    run_step("Verify: 最小复核入口端到端核验", [py, "quick_verify.py", "--run-inference"])

    print(f"\n{'#' * 72}")
    print(f"全部构建、实验与 8 项验收交付物生成完毕！总耗时: {(time.time() - t_all)/60:.1f} 分钟")
    print("核心交付位置:")
    print("  - 数据集本体: dataset/")
    print("  - 文档报告集: docs/ (含 06_Design_Report.docx)")
    print("  - 实验与图表: artifacts/experiments/ & artifacts/figures/")
    print(f"{'#' * 72}")


if __name__ == "__main__":
    main()
