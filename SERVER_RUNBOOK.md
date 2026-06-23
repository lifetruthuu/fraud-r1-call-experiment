# 服务器实验运行手册

## 1. 只使用新项目目录

服务器上请进入新项目目录运行实验：

```bash
cd /Library/projects/work_ML/fraud_r1_call_experiment
```

`/Library/projects/work_ML/fraud_r1_call_detection_project/` 是旧项目目录，仅作为历史参考，不再作为训练、评估和报告的数据或代码来源。

## 2. 安装环境

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果服务器有 CUDA GPU，请根据服务器 CUDA 版本安装对应 PyTorch，然后再安装其余依赖。

## 3. 检查依赖和数据

```bash
python scripts/check_environment.py --strict
python scripts/inspect_datasets.py
```

`check_environment.py` 会检查 Python、pandas、scikit-learn、PyTorch、Transformers、GPU/CUDA 状态以及关键数据文件。

## 4. 首次完整实验

服务器资源足够时，直接运行完整链路：

```bash
python scripts/run_experiment_suite.py --strict-env --device cuda
```

该命令会依次执行：

1. 环境检查。
2. 从原始 Excel 重建训练/验证/测试集。
3. 生成 Fraud-R1-Call 改写测试集。
4. 生成可选增强训练集。
5. 检查标准化数据。
6. 训练 TF-IDF baseline。
7. 训练 TextCNN。
8. 微调 MacBERT。
9. 在原始测试集和改写测试集上评估。
10. 汇总结果表格。
11. 生成错误样本分析。
12. 生成 Markdown 实验报告草稿。
13. 验收关键输出文件。

如果服务器没有 GPU，可将 `--device cuda` 改为 `--device cpu`，但 MacBERT 训练会很慢。

## 5. 快速 smoke test

第一次上服务器建议先跑 smoke test，确认依赖、训练、评估和保存路径都正常：

```bash
python scripts/build_smoke_datasets.py
python scripts/run_smoke_test.py --device cuda
```

默认 smoke test 只跑 TF-IDF 和 TextCNN。若服务器 GPU 和网络都正常，再加入 MacBERT：

```bash
python scripts/run_smoke_test.py \
  --device cuda \
  --include-transformer
```

smoke 输出在 `outputs/smoke/`，只用于验证环境和代码链路，不用于最终实验报告。

## 6. ELCF-inspired 多任务扩展

如果服务器资源允许，可在完整实验中加入多任务扩展：

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-multitask
```

也可以只跑多任务模型：

```bash
python scripts/run_experiment_suite.py \
  --skip-data \
  --skip-tfidf \
  --skip-textcnn \
  --skip-transformer \
  --include-multitask \
  --device cuda
```

该扩展使用弱规则生成的 `fraud_type` 和 `risk_action` 作为辅助任务，目的是测试 ELCF 式标签相关/多任务反馈是否能改善二分类和改写鲁棒性。它不是 ELCF 原论文的严格复现，报告中需要说明这一限制。

多任务扩展跑完后可单独验收：

```bash
python scripts/validate_experiment_outputs.py --include-multitask
```

## 7. 可选增强训练实验

增强训练实验用于回答：把 Fraud-R1-Call 改写样本加入训练集后，模型在改写测试集上的鲁棒性是否提升。

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-enhanced-training
```

同时跑 ELCF-inspired 和增强训练：

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-multitask \
  --include-enhanced-training
```

增强训练集为：

```text
data/experiment/supervised/train_augmented_balanced.csv
```

它只由训练 split 生成，不能替代主实验中的“不重新训练”鲁棒性测试。

## 8. 多随机种子实验

多随机种子实验用于确认模型结果是否稳定。建议先对 TF-IDF、TextCNN 和 MacBERT 主模型跑 3 个 seed：

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --device cuda
```

如果只需要重新汇总已完成的 seed：

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --aggregate-only
```

多种子结果会写入：

```text
outputs/seed_sweep/summary/original_mean_std.csv
outputs/seed_sweep/summary/robustness_mean_std.csv
```

也可以让完整实验脚本顺带跑多种子实验：

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-seed-sweep
```

## 9. 主要输出

MacBERT 主模型：

```text
outputs/macbert_base/best_model/
outputs/macbert_base/training_history.csv
outputs/macbert_base/training_summary.json
outputs/macbert_base/eval_original/metrics.csv
outputs/macbert_base/robustness/robustness_metrics.csv
```

MacBERT + ELCF-inspired 多任务扩展：

```text
outputs/macbert_multitask_elcf/best_model/
outputs/macbert_multitask_elcf/training_history.csv
outputs/macbert_multitask_elcf/training_summary.json
outputs/macbert_multitask_elcf/eval_original/metrics.csv
outputs/macbert_multitask_elcf/robustness/robustness_metrics.csv
```

增强训练模型：

```text
outputs/macbert_augmented/eval_original/metrics.csv
outputs/macbert_augmented/robustness/robustness_metrics.csv
outputs/textcnn_augmented/eval_original/metrics.csv
outputs/textcnn_augmented/robustness/robustness_metrics.csv
```

TextCNN 对照模型：

```text
outputs/textcnn_char/model.pt
outputs/textcnn_char/training_history.csv
outputs/textcnn_char/eval_original/metrics.csv
outputs/textcnn_char/robustness/robustness_metrics.csv
```

TF-IDF baseline：

```text
outputs/tfidf_baseline/model.joblib
outputs/tfidf_baseline/metrics.csv
outputs/tfidf_baseline/robustness/robustness_metrics.csv
```

汇总结果和错误分析：

```text
outputs/summary/original_test_summary.csv
outputs/summary/robustness_summary.csv
outputs/error_analysis/error_summary.csv
outputs/error_analysis/false_negative_samples.csv
outputs/error_analysis/false_positive_samples.csv
outputs/error_analysis/high_confidence_errors.csv
outputs/report/experiment_report.md
outputs/report/robustness_drop_summary.csv
outputs/report/enhanced_training_comparison.csv
outputs/macbert_base/eval_original/predictions.csv
outputs/macbert_base/robustness/predictions_*.csv
outputs/textcnn_char/eval_original/predictions.csv
outputs/textcnn_char/robustness/predictions_*.csv
outputs/tfidf_baseline/predictions_test_original.csv
outputs/tfidf_baseline/robustness/predictions_*.csv
outputs/seed_sweep/summary/original_mean_std.csv
outputs/seed_sweep/summary/robustness_mean_std.csv
outputs/validation_report.json
```

`python scripts/validate_experiment_outputs.py --strict` 会检查模型、指标和预测 CSV；预测文件必须包含 `sample_id`、`label`、`prediction`、`fraud_probability`，用于支撑推理功能和错误样本分析。

## 10. 单独运行错误分析

训练和评估完成后，可单独重新生成错误分析：

```bash
python scripts/analyze_errors.py --top-k 50
python scripts/generate_experiment_report.py
```

重点看：

- `false_negative_samples.csv`：诈骗样本被模型判为正常，是课程报告中最重要的漏检案例。
- `false_positive_samples.csv`：正常样本被误判为诈骗。
- `high_confidence_errors.csv`：模型高置信但预测错误的样本。
- `outputs/report/experiment_report.md`：服务器实验结果的 Markdown 报告草稿。

## 11. 写报告前需要确认

服务器跑完完整实验后，先执行：

```bash
python scripts/validate_experiment_outputs.py --strict
```

该命令通过后，再整理实验结果和论文报告。
如果同时跑了多任务扩展，则使用：

```bash
python scripts/validate_experiment_outputs.py --strict --include-multitask
```

如果同时跑了增强训练，则使用：

```bash
python scripts/validate_experiment_outputs.py --strict --include-enhanced
```

如果同时跑了多随机种子实验，则使用：

```bash
python scripts/validate_experiment_outputs.py --strict --include-seed-sweep
```

写论文或最终报告之前，至少应确认：

- MacBERT、TextCNN、TF-IDF baseline 都有原始测试集指标。
- MacBERT 和 TextCNN 都有 Fraud-R1-Call 改写测试集指标。
- `outputs/summary/robustness_summary.csv` 中有各改写策略相对 `original` 的 `delta_f1_fraud`。
- `outputs/error_analysis/false_negative_samples.csv` 中有可用于分析的漏检样本。
- `outputs/report/experiment_report.md` 已包含原始测试、鲁棒性、增强训练和错误分析表格。
- 多随机种子实验完成时，`outputs/seed_sweep/summary/original_mean_std.csv` 和 `outputs/seed_sweep/summary/robustness_mean_std.csv` 已生成。
