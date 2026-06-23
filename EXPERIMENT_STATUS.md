# 实验实现状态

## 当前状态

新项目目录：

```text
/Library/projects/work_ML/fraud_r1_call_experiment/
```

旧项目目录：

```text
/Library/projects/work_ML/fraud_r1_call_detection_project/
```

旧项目仅作为历史参考，不再作为后续开发依据。

## 已完成

### 数据

- 已整理标准化监督学习数据：
  - `data/experiment/supervised/train.csv`
  - `data/experiment/supervised/valid.csv`
  - `data/experiment/supervised/test_original.csv`
- 已整理 Fraud-R1 风格鲁棒性测试集：
  - `data/experiment/robustness/test_original.csv`
  - `data/experiment/robustness/test_textfooler_attack.csv`
  - `data/experiment/robustness/test_trust_building.csv`
  - `data/experiment/robustness/test_urgency_pressure.csv`
  - `data/experiment/robustness/test_emotional_manipulation.csv`
  - `data/experiment/robustness/test_multi_round_escalation.csv`
  - `data/experiment/robustness/test_semantic_paraphrase.csv`
- 已生成数据清单：
  - `data/experiment/manifest.csv`
  - `data/experiment/manifest.json`
  - `data/experiment/label_map.json`
  - `data/experiment/auxiliary_label_map.json`
- 已生成可选增强训练集：
  - `data/experiment/supervised/train_augmented_balanced.csv`
  - `data/experiment/augmentation_manifest.json`

### 可训练模型代码

已实现三条可训练模型路线：

1. MacBERT / Transformer 微调
   - `configs/macbert_base.json`
   - `scripts/train_transformer.py`
   - `scripts/evaluate_transformer.py`
   - `scripts/evaluate_transformer_robustness.py`
   - `scripts/predict_transformer.py`

2. MacBERT + ELCF-inspired 多任务扩展
   - `configs/macbert_multitask_elcf.json`
   - `scripts/train_multitask_transformer.py`
   - `scripts/evaluate_multitask_transformer.py`
   - `scripts/evaluate_multitask_transformer_robustness.py`
   - `scripts/predict_multitask_transformer.py`

3. 字符级 TextCNN
   - `configs/textcnn_char.json`
   - `scripts/train_textcnn.py`
   - `scripts/evaluate_model.py`
   - `scripts/evaluate_robustness.py`
   - `scripts/predict.py`

### 工具脚本

- `scripts/check_environment.py`：检查服务器依赖、关键数据文件和 GPU/CUDA 状态。
- `scripts/run_experiment_suite.py`：按顺序运行数据准备、训练、评估、结果汇总和错误分析。
- `scripts/prepare_dataset.py`：从原始 Excel 生成监督学习训练/验证/测试集。
- `scripts/generate_robustness_sets.py`：生成 Fraud-R1 风格改写测试集。
- `scripts/build_model_datasets.py`：生成标准化 `data/experiment/` 数据。
- `scripts/auxiliary_labels.py`：为 ELCF-inspired 多任务扩展生成弱辅助标签。
- `scripts/build_augmented_training_data.py`：生成可选 Fraud-R1-Call 增强训练集。
- `scripts/build_smoke_datasets.py`：生成服务器 smoke test 小数据集。
- `scripts/run_smoke_test.py`：运行轻量 smoke test，快速验证服务器训练和评估链路。
- `scripts/inspect_datasets.py`：检查数据字段、标签分布和空文本。
- `scripts/metrics.py`：二分类指标。
- `scripts/data_utils.py`：数据、词表和随机种子工具。
- `scripts/summarize_results.py`：汇总 MacBERT、TextCNN 和 TF-IDF baseline 的实验结果。
- `scripts/analyze_errors.py`：汇总漏检、误报和高置信错误样本。
- `scripts/generate_experiment_report.py`：从服务器输出生成 Markdown 实验报告草稿和对比表。
- `scripts/run_seed_sweep.py`：运行或聚合多随机种子实验。
- `scripts/validate_experiment_outputs.py`：服务器实验完成后验收关键输出文件。

### Baseline

- `scripts/train_tfidf_baseline.py`：训练 TF-IDF + LogisticRegression baseline。
- `scripts/evaluate_tfidf_robustness.py`：评估 TF-IDF baseline 的鲁棒性。
- `scripts/predict_tfidf.py`：TF-IDF baseline 推理。

### 文档

- `README.md`：服务器运行命令。
- `PROJECT_GOAL.md`：项目目标。
- `DATASET_README.md`：数据说明。
- `MODEL_SELECTION.md`：模型选择依据。
- `EXPERIMENT_STATUS.md`：当前实现状态。
- `SERVER_RUNBOOK.md`：服务器完整实验运行手册。

## 本地已验证

本地已完成：

```bash
python scripts/inspect_datasets.py
python -m py_compile scripts/*.py
```

验证结果：

- 所有标准化数据 CSV 可读取。
- 训练/验证/测试集标签分布正确。
- Fraud-R1 改写测试集标签分布正确。
- 没有空文本。
- 所有脚本语法检查通过。
- `validate_experiment_outputs.py --strict` 已扩展为检查模型文件、指标文件和预测 CSV；预测 CSV 必须包含 `sample_id`、`label`、`prediction`、`fraud_probability`。
- 项目目录无 `.DS_Store`、`__pycache__`、`.venv`、`tmp` 等临时文件。

## 本地未完成

本地环境缺少：

- `scikit-learn`
- `joblib`
- `torch`
- `transformers`
- `tqdm`
- `tabulate`

当前可用的本地运行时可以完成数据读取和结构检查，但尚未安装训练、模型推理和 Markdown 表格报告所需的完整依赖。因此本地尚未实际训练 TF-IDF baseline、MacBERT、TextCNN 或多任务模型。训练和完整评估需要在服务器上执行。

## 服务器下一步命令

### 1. 安装依赖

```bash
cd /Library/projects/work_ML/fraud_r1_call_experiment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果服务器使用 GPU，请根据 CUDA 版本安装对应 PyTorch。

### 2. 检查数据

如需从原始 Excel 重建全部数据：

```bash
python scripts/prepare_dataset.py
python scripts/generate_robustness_sets.py
python scripts/build_model_datasets.py
python scripts/build_augmented_training_data.py
```

检查数据：

```bash
python scripts/inspect_datasets.py
```

也可以先检查服务器环境：

```bash
python scripts/check_environment.py --strict
```

### 2.5 服务器 smoke test

```bash
python scripts/build_smoke_datasets.py
python scripts/run_smoke_test.py --device cuda
```

默认 smoke test 只跑 TF-IDF 和 TextCNN；需要验证 MacBERT 时再加 `--include-transformer`。

### 3. 一键运行完整实验

服务器资源足够时，推荐运行：

```bash
python scripts/run_experiment_suite.py --strict-env --device cuda
```

该命令会按顺序完成数据准备、增强训练集生成、TF-IDF baseline、TextCNN、MacBERT、原始测试集评估、Fraud-R1 改写测试集评估、结果汇总、错误样本分析、实验报告草稿生成和输出验收。

### 4. 训练 MacBERT 主模型

```bash
python scripts/train_transformer.py --config configs/macbert_base.json
```

### 5. 评估原始测试集

```bash
python scripts/evaluate_transformer.py \
  --config configs/macbert_base.json \
  --model-dir outputs/macbert_base/best_model \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/macbert_base/eval_original
```

### 6. 评估 Fraud-R1 改写测试集

```bash
python scripts/evaluate_transformer_robustness.py \
  --config configs/macbert_base.json \
  --model-dir outputs/macbert_base/best_model \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/macbert_base/robustness
```

### 7. 训练 TextCNN 对照模型

```bash
python scripts/train_textcnn.py --config configs/textcnn_char.json
python scripts/evaluate_model.py
python scripts/evaluate_robustness.py
```

### 8. 训练 TF-IDF baseline

```bash
python scripts/train_tfidf_baseline.py --config configs/tfidf_baseline.json
python scripts/evaluate_tfidf_robustness.py --config configs/tfidf_baseline.json
```

### 9. 汇总结果和错误分析

```bash
python scripts/summarize_results.py
python scripts/analyze_errors.py
python scripts/generate_experiment_report.py
python scripts/validate_experiment_outputs.py --strict
```

### 10. 可选：训练 ELCF-inspired 多任务扩展

```bash
python scripts/run_experiment_suite.py \
  --skip-data \
  --skip-tfidf \
  --skip-textcnn \
  --skip-transformer \
  --include-multitask \
  --device cuda
```

该模型使用弱规则生成的 `fraud_type` 和 `risk_action` 辅助标签，属于 ELCF 思想的项目化扩展，不是 ELCF 原论文的严格复现。

多任务扩展跑完后验收：

```bash
python scripts/validate_experiment_outputs.py --include-multitask
```

### 11. 可选：增强训练实验

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-enhanced-training
```

该实验训练 `macbert_augmented` 和 `textcnn_augmented`，用于比较加入 Fraud-R1-Call 增强训练样本后鲁棒性是否提升；它不能替代主实验中的不重新训练评测。

### 12. 可选：多随机种子实验

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --device cuda
```

该实验输出 `outputs/seed_sweep/summary/original_mean_std.csv` 和 `outputs/seed_sweep/summary/robustness_mean_std.csv`，用于报告均值和标准差。

## 尚未完成

- 服务器真实训练结果。
- MacBERT 与 TextCNN 的原始测试集指标对比。
- MacBERT 与 TextCNN 的 Fraud-R1 改写鲁棒性指标对比。
- ELCF-inspired 多任务模型和增强训练实验的服务器真实结果。
- 最终论文和报告。
