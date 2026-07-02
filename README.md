# Fraud-R1 Call Experiment

This repository contains a reproducible course experiment for fraudulent call detection and TextFooler robustness evaluation. The project charter is maintained in `PROJECT_GOAL.md`.

The formal first-stage experiment uses the course-provided train/test boundary. Validation data is split only from the official training CSV, and TextFooler attack text is used only for robustness evaluation.

## Repository Layout

- `scripts/`: data preparation, training, evaluation, prediction, and report generation.
- `configs/`: reproducible experiment configurations for TF-IDF, MacBERT binary classification, and the ELCF-inspired multi-task extension.
- `dataset/`: course-provided source data required by the default scripts.
- `data/experiment/`: generated standardized data and data audit files.
- `outputs/`: generated model outputs, predictions, and metrics.
- `reports/`: generated experiment summaries, robustness summaries, and error analysis.
- `paper/`: course assignment requirements and reference papers.
- `models/`: local pretrained model checkpoints, such as `chinese-macbert-base`.

## Data Requirements

Place these files under `dataset/` before running the default pipeline:

- `dataset/训练集结果.csv`
- `dataset/测试集结果.csv`
- `dataset/TextFooler攻击后新的欺诈通话数据.xlsx`
- `dataset/说明.txt`

Reference papers and assignment materials live under `paper/` and are not read by the training scripts.

The course dataset may have redistribution limits. Confirm the data license or course policy before publishing the raw files publicly.

## Environment

The commands below assume an existing Conda environment named `wd-ppo`.

```bash
conda run -n wd-ppo pip install -r requirements.txt
```

MacBERT experiments expect a local pretrained checkpoint at `models/chinese-macbert-base`. The TF-IDF baseline does not require this model directory.

## Quick Start

```bash
conda run -n wd-ppo python scripts/prepare_experiment_data.py
conda run -n wd-ppo python scripts/train_tfidf_baseline.py --config configs/tfidf_baseline.json
conda run -n wd-ppo python scripts/validate_experiment_outputs.py --require-output tfidf_baseline
conda run -n wd-ppo python scripts/generate_experiment_report.py
```

Optional MacBERT training:

```bash
conda run -n wd-ppo python scripts/train_transformer.py --config configs/macbert_binary.json --device auto
conda run -n wd-ppo python scripts/train_multitask_transformer.py --config configs/macbert_multitask_elcf.json --device auto
```

## Outputs

- Standardized data: `data/experiment/`
- TF-IDF baseline: `outputs/tfidf_baseline/`
- MacBERT binary model: `outputs/macbert_binary/`
- ELCF-inspired multi-task model: `outputs/macbert_multitask_elcf/`
- Main report: `reports/experiment_report.md`

Generated data, checkpoints, and predictions can be rebuilt from the source data and configs, so they are ignored by default for public repository hygiene.

## Inference

```bash
conda run -n wd-ppo python scripts/predict_tfidf.py --text "left: 你好，请点击链接填写银行卡信息。"
conda run -n wd-ppo python scripts/predict_transformer.py --model-dir outputs/macbert_binary/best_model --text "left: 你好，请点击链接填写银行卡信息。"
```

## License

TBD. Add a license before publishing this repository as open source.
