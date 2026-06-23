# Fraud-R1 Call Experiment

## 项目状态

当前项目目录：

```text
/Library/projects/work_ML/fraud_r1_call_experiment/
```

旧目录：

```text
/Library/projects/work_ML/fraud_r1_call_detection_project/
```

旧目录只作为历史参考或旧结果备份，不再作为后续开发、训练、测试和论文撰写依据。

## 当前目标

本项目先实现实验，不先写论文。当前阶段目标是：

1. 整理监督学习训练/验证/测试数据。
2. 构建一个真正可训练的虚假通话分类模型。
3. 保存模型权重，并支持推理。
4. 在原始测试集上评估检测效果。
5. 固定已训练模型，在 Fraud-R1 风格改写测试集上评估鲁棒性。

第一版可训练模型包含三条路线：

- MacBERT / Transformer 微调：服务器主实验模型。
- 字符级 TextCNN：轻量可训练对照模型。
- MacBERT + ELCF-inspired 多任务头：可选扩展实验，使用弱辅助标签预测诈骗场景和风险动作。

TF-IDF 只作为后续 baseline，不作为主模型。模型选择说明见 `MODEL_SELECTION.md`。

## 数据

后续训练和评估优先读取：

```text
data/experiment/supervised/train.csv
data/experiment/supervised/valid.csv
data/experiment/supervised/test_original.csv
data/experiment/robustness/test_*.csv
```

数据说明见：

```text
DATASET_README.md
data/experiment/README.md
```

当前实现状态和服务器下一步命令见：

```text
EXPERIMENT_STATUS.md
SERVER_RUNBOOK.md
```

## 环境

建议在服务器上安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

需要 PyTorch 和 Transformers。若服务器有 GPU，请按服务器 CUDA 版本安装对应 PyTorch。

安装后先检查环境：

```bash
python scripts/check_environment.py --strict
```

## 服务器一键实验

服务器资源足够时，推荐直接运行完整实验链路：

```bash
python scripts/run_experiment_suite.py --strict-env --device cuda
```

该命令会自动完成数据重建、数据检查、TF-IDF baseline、TextCNN、MacBERT、原始测试集评估、Fraud-R1 改写鲁棒性评估、结果汇总、错误分析和实验报告草稿生成。
完整实验结束后还会运行输出验收，检查关键指标、汇总表和错误分析文件是否齐全。

如果只是快速检查代码流程，可先跳过 MacBERT：

```bash
python scripts/run_smoke_test.py --device cuda
```

如果想把 MacBERT 也纳入 smoke test：

```bash
python scripts/run_smoke_test.py \
  --device cuda \
  --include-transformer
```

如果服务器资源允许，并且想测试 ELCF-inspired 多任务扩展：

```bash
python scripts/run_experiment_suite.py \
  --strict-env \
  --device cuda \
  --include-multitask
```

如果还想测试“加入 Fraud-R1-Call 增强训练数据是否提升鲁棒性”的可选扩展：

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

如果需要多随机种子实验：

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --device cuda
```

## 检查数据

如需从原始 Excel 重新生成全部数据：

```bash
python scripts/prepare_dataset.py
python scripts/generate_robustness_sets.py
python scripts/build_model_datasets.py
python scripts/build_augmented_training_data.py
```

生成完成后检查数据：

```bash
python scripts/inspect_datasets.py
```

该命令会检查 `data/experiment/` 下的训练集、验证集、原始测试集和改写测试集，确认字段、行数、标签分布和空文本数量。

## 服务器 smoke test

第一次上服务器建议先跑 smoke test，确认依赖、训练、评估和保存路径都正常：

```bash
python scripts/build_smoke_datasets.py
python scripts/run_smoke_test.py --device cuda
```

默认 smoke test 只跑 TF-IDF 和 TextCNN。若服务器 GPU 和网络都正常，再加入 MacBERT：

```bash
python scripts/run_smoke_test.py --device cuda --include-transformer
```

smoke 输出在 `outputs/smoke/`，只用于验证环境和代码链路，不用于最终实验报告。

## 训练 MacBERT / Transformer 主模型

```bash
python scripts/train_transformer.py --config configs/macbert_base.json
```

主要输出：

```text
outputs/macbert_base/best_model/
outputs/macbert_base/training_history.csv
outputs/macbert_base/training_summary.json
outputs/macbert_base/valid_predictions.csv
```

## 评估 MacBERT 原始测试集

```bash
python scripts/evaluate_transformer.py \
  --config configs/macbert_base.json \
  --model-dir outputs/macbert_base/best_model \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/macbert_base/eval_original
```

## 评估 MacBERT 鲁棒性

```bash
python scripts/evaluate_transformer_robustness.py \
  --config configs/macbert_base.json \
  --model-dir outputs/macbert_base/best_model \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/macbert_base/robustness
```

## MacBERT 推理

```bash
python scripts/predict_transformer.py \
  --config configs/macbert_base.json \
  --model-dir outputs/macbert_base/best_model \
  --text "left: 您好，这里是客服，请点击办理入口完成退款。 right: 需要提供什么信息？"
```

## ELCF-inspired 多任务扩展

该扩展不是 ELCF 原论文的原样复现，而是在本项目缺少真实多标签标注时的保守改造：

- 共享 MacBERT 编码器。
- 主任务预测 `fraud` / `benign`。
- 辅助任务预测弱规则生成的 `fraud_type` 和 `risk_action`。
- 用于比较多任务辅助信号是否改善原始测试集和 Fraud-R1-Call 改写测试集上的表现。

训练：

```bash
python scripts/train_multitask_transformer.py --config configs/macbert_multitask_elcf.json
```

评估：

```bash
python scripts/evaluate_multitask_transformer.py \
  --model-dir outputs/macbert_multitask_elcf/best_model \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/macbert_multitask_elcf/eval_original

python scripts/evaluate_multitask_transformer_robustness.py \
  --model-dir outputs/macbert_multitask_elcf/best_model \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/macbert_multitask_elcf/robustness

python scripts/validate_experiment_outputs.py --include-multitask
```

## 可选增强训练实验

该实验用于回答：把 Fraud-R1-Call 改写样本加入训练集后，模型在改写测试集上的鲁棒性是否提升。

注意：课程主实验仍然是“原始训练集训练，固定模型，在改写测试集上直接测试”。增强训练只是额外对比实验。

增强训练数据：

```text
data/experiment/supervised/train_augmented_balanced.csv
```

训练增强版 MacBERT 和 TextCNN：

```bash
python scripts/train_transformer.py --config configs/macbert_augmented.json
python scripts/evaluate_transformer.py \
  --config configs/macbert_augmented.json \
  --model-dir outputs/macbert_augmented/best_model \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/macbert_augmented/eval_original
python scripts/evaluate_transformer_robustness.py \
  --config configs/macbert_augmented.json \
  --model-dir outputs/macbert_augmented/best_model \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/macbert_augmented/robustness

python scripts/train_textcnn.py --config configs/textcnn_char_augmented.json
python scripts/evaluate_model.py \
  --checkpoint outputs/textcnn_augmented/model.pt \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/textcnn_augmented/eval_original
python scripts/evaluate_robustness.py \
  --checkpoint outputs/textcnn_augmented/model.pt \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/textcnn_augmented/robustness
```

## 多随机种子实验

多随机种子实验用于检查结果是否稳定。默认建议先跑：

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --device cuda
```

如果只想重新汇总已经跑完的 seed：

```bash
python scripts/run_seed_sweep.py \
  --models tfidf_baseline,textcnn_char,macbert_base \
  --seeds 42,43,44 \
  --aggregate-only
```

输出：

```text
outputs/seed_sweep/summary/original_by_seed.csv
outputs/seed_sweep/summary/original_mean_std.csv
outputs/seed_sweep/summary/robustness_by_seed.csv
outputs/seed_sweep/summary/robustness_mean_std.csv
```

## 训练 TextCNN 对照模型

```bash
python scripts/train_textcnn.py --config configs/textcnn_char.json
```

主要输出：

```text
outputs/textcnn_char/model.pt
outputs/textcnn_char/vocab.json
outputs/textcnn_char/training_history.csv
outputs/textcnn_char/training_summary.json
outputs/textcnn_char/valid_predictions.csv
```

## TextCNN 原始测试集评估

```bash
python scripts/evaluate_model.py \
  --checkpoint outputs/textcnn_char/model.pt \
  --data data/experiment/supervised/test_original.csv \
  --out-dir outputs/textcnn_char/eval_original
```

输出：

```text
outputs/textcnn_char/eval_original/metrics.csv
outputs/textcnn_char/eval_original/metrics.json
outputs/textcnn_char/eval_original/predictions.csv
```

## TextCNN Fraud-R1 改写鲁棒性测试

```bash
python scripts/evaluate_robustness.py \
  --checkpoint outputs/textcnn_char/model.pt \
  --robustness-dir data/experiment/robustness \
  --out-dir outputs/textcnn_char/robustness
```

输出：

```text
outputs/textcnn_char/robustness/robustness_metrics.csv
outputs/textcnn_char/robustness/robustness_summary.json
outputs/textcnn_char/robustness/predictions_*.csv
```

## 单条文本推理

```bash
python scripts/predict.py \
  --checkpoint outputs/textcnn_char/model.pt \
  --text "left: 您好，这里是客服，请点击办理入口完成退款。 right: 需要提供什么信息？"
```

## 批量推理

```bash
python scripts/predict.py \
  --checkpoint outputs/textcnn_char/model.pt \
  --input-csv data/experiment/supervised/test_original.csv \
  --output-csv outputs/textcnn_char/batch_predictions.csv
```

## TF-IDF baseline

TF-IDF 只作为传统 baseline，不作为主模型：

```bash
python scripts/train_tfidf_baseline.py --config configs/tfidf_baseline.json
python scripts/evaluate_tfidf_robustness.py --config configs/tfidf_baseline.json
```

## 汇总实验结果

服务器训练并评估完 MacBERT、TextCNN 和 TF-IDF baseline 后运行：

```bash
python scripts/summarize_results.py
python scripts/analyze_errors.py
python scripts/generate_experiment_report.py
python scripts/validate_experiment_outputs.py --strict
```

`--strict` 会同时检查模型文件、原始测试指标、Fraud-R1 改写测试指标、原始测试预测 CSV、每个改写策略的预测 CSV，以及预测文件中的 `prediction` 和 `fraud_probability` 字段。

输出：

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

## 重要说明

- Fraud-R1 风格改写测试集只用于测试，不用于主实验训练。
- 主实验要求固定已训练模型，在改写测试集上直接评估。
- ELCF 当前不作为第一版主模型，因为原始数据没有真实多标签标注；后续可作为多任务扩展。
- 当前 MacBERT 路线来自 Findings of EMNLP 2020 的中文预训练模型工作；后续仍可从 ACL / EMNLP / AAAI 2020-2025 或对应 GitHub 中继续寻找更贴近诈骗/对话分类的论文模型。
