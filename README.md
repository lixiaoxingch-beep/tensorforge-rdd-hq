# TensorForge — 面向城市道路基础设施智能巡检的高质量视觉数据集构建

> **竞赛活动**：国家数据集团 · 数智竞技·开发者挑战赛（2026）  
> **榜单名称**：赛题 1 — 场景驱动的高质量数据集构建  
> **参赛团队**：TensorForge（个人参赛：李小星）  
> **数据版本**：`v1.0.0` ｜ **开源许可**：`CC-BY-SA-4.0`

---

## 一、项目简介与核心亮点

本仓库面向**公共服务—城市道路基础设施智能巡检（道路病害视觉检测）**场景，针对公开道路病害数据（IEEE BigData RDD2022）普遍存在的跨源词典割裂、连续行驶帧跨集泄露、漏标/类别混淆以及长尾困难工况覆盖不足等痛点，落地了完整的 **Data-Centric AI 五层闭环构建与验证工程**：

1. **合规来源与零泄露防线**：拉取 `CC-BY-SA-4.0` 开源双源子集（`China_MotorBike` + `Czech`），全量登记 DOI/许可清单，执行非病害区人脸/车牌脱敏与 **pHash 相似度聚类 Group Split**（跨集泄露严格为 0）。
2. **异构双模型交叉审计清洗**：基于 `YOLOv8n` + `YOLO11n` 2 折折外交叉推理，计算 IoU–置信度差异矩阵，以保守双模型高共识规则自动修复漏标与类别混淆，并输出分层抽样人工复核台账与 SOP。
3. **误差驱动的可控物理退化与难例补强**：依据基线误差分桶诊断，仅在训练集执行强阴影/逆光、雨雾模糊、亮度匹配羽化 Copy-Paste 与可控边缘遮挡四批次补强，全量 `batch_id` 登记溯源，绝不混入验证/测试集。
4. **严控变量阶梯消融与 30 秒最小复核入口**：固定轻量化检测模型与超参，在常规/困难分层独立测试集上对比 `Exp0 (原始) → Exp1 (清洗检错) → Exp2 (清洗+补强)`，公开逐样本预测 JSONL、可视化图与失败案例边界剖析。

---

## 二、8 项验收交付物全景目录导航

```text
.
├── README.md                                  # [交付物7] 运行说明与依赖指南（本文件）
├── requirements.txt                           # Python 依赖清单
├── config.yaml                                # 全局超参、类别词典、切分与补强参数
├── run_all.py                                 # 一键端到端复现入口（Step 0 ~ Step 6 + Verify）
├── quick_verify.py                            # [交付物5] 评审 30 秒最小复核入口
├── data_seed/                                 # 官方开源 RDD2022 (CC-BY-SA-4.0) 原始图像与 XML 分卷种子包
├── weights_pretrained/                        # 官方开源预训练基座权重 (yolov8n.pt / yolo11n.pt)
├── dataset/                                   # [交付物1] 高质量道路病害数据集本体 (v1.0.0)
│   ├── dataset_manifest.json                  # 版本号、有效样本数、划分与 SHA256 指纹
│   ├── annotations/
│   │   ├── all_samples.jsonl                  # 全量标准样本元数据与标注 JSONL
│   │   └── coco_{train,val,test_regular,test_hard}.json
│   ├── images/{train,val,test_regular,test_hard}/
│   └── labels/{train,val,test_regular,test_hard}/
├── scripts/                                   # [交付物3] 全链路关键构建与评测脚本
│   ├── utils.py
│   ├── step0_download_data.py
│   ├── step1_standardize_clean_split.py
│   ├── step2_baseline_and_diagnose.py
│   ├── step3_cross_model_audit.py
│   ├── step4_hard_case_augment.py
│   ├── step5_ablation_and_eval.py
│   └── step6_generate_deliverables.py
├── artifacts/                                 # 中间审计记录、仿真批次台账、实验权重与高清图表
│   ├── source_registry.json                   # 合规数据来源清单
│   ├── audit_records/                         # 质检统计、去重/脱敏日志、双模型排序表、人工复核台账
│   ├── synth_batches/                         # 可控补强批次登记表 (batch_registry.jsonl)
│   ├── experiments/                           # Exp0/Exp1/Exp2 权重、逐样本预测 JSONL、消融汇总、失败边界
│   └── figures/                               # fig1~fig4 出版级统计图与案例对比图
└── docs/                                      # [交付物2, 3, 4, 5, 6, 8] 正式文档交付集 (纯 ASCII 文件名防 URL 编码问题)
    ├── 01_Data_Card.md                        # [交付物2] 数据说明文档
    ├── 02_Processing_Spec.md                  # [交付物3] 构建与复核规范
    ├── 03_Quality_Report.md                   # [交付物4] 数据质量检查报告
    ├── 04_Validation_Report.md                # [交付物5] 数据价值验证报告
    ├── 05_Contribution_List.md                # [交付物6] 数据贡献清单
    ├── 06_Design_Report.md                    # [交付物8] ≤10页总体设计说明 (Markdown)
    └── 06_Design_Report.docx                  # [交付物8] ≤10页总体设计说明 (Word排版版)
```

---

## 三、环境依赖与运行指南

### 1. 安装依赖（Python 3.10 ~ 3.12）
```bash
pip install -r requirements.txt
```

### 2. 评审专家 30 秒最小复核入口（推荐）
直接核验最终数据集 SHA256 完整性、零跨集泄露、逐样本预测 JSONL 指标重算及 8 项交付物齐套情况：
```bash
python quick_verify.py
# 如需现场加载 Exp2 权重对困难测试图即时推理复核：
python quick_verify.py --run-inference
```

### 3. 全链路端到端一键复现
```bash
# 自动识别 GPU / CPU 选择最优档位一键运行全流程
python run_all.py

# 或显式指定档位（--clean 自动清理旧冒烟产物）：
python run_all.py --profile smoke_test --clean     # 快速冒烟测试（约 3~5 分钟）
python run_all.py --profile cpu_standard --clean   # 16核 CPU 标准完整运行（约 1~1.5 小时）
python run_all.py --profile gpu_full --clean       # GPU 完整高精度运行（约 15~25 分钟）
```

---

## 四、资源需求与预计耗时参考

| 运行档位 | 硬件参考 | 样本规模 | 预计总耗时 | 磁盘占用 |
| :--- | :--- | :--- | :---: | :---: |
| `smoke_test` | 8C+ CPU / 8GB RAM | 120 张原始样本 | 3 ~ 5 分钟 | < 100 MB |
| `cpu_standard` | 16C CPU / 32GB RAM（本云主机） | 1,800 张原始 → ~2,000+ 最终资产 | 1.5 ~ 2 小时 | ~ 600 MB（含临时目录） |
| `gpu_full` | 1~4 × V100 / 32GB+ VRAM | 3,000 张原始 → ~3,500+ 最终资产 | 15 ~ 25 分钟 | ~ 1.2 GB |
