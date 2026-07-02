# Dataset Processing Notes

`scripts/prepare_experiment_data.py` is the authoritative data preparation entry point for the first-stage experiment.

It reads these formal source files from `dataset/`:

- `dataset/训练集结果.csv`
- `dataset/测试集结果.csv`
- `dataset/TextFooler攻击后新的欺诈通话数据.xlsx`
- `dataset/说明.txt`

Reference papers and assignment requirements are stored in `paper/` and are not runtime inputs.

The preparation script applies these rules:

- Read formal source data only from `dataset/`.
- Preserve the official train/test split.
- Split validation data only from `dataset/训练集结果.csv`.
- Filter rows with missing or unparsable `is_fraud`.
- Filter rows whose `specific_dialogue_content` is empty after cleaning.
- Align TextFooler attack rows to the official test set by original row index.
- Keep `call_type`, `fraud_type`, and `interaction_strategy` as metadata and auxiliary labels, not as the main target.

Generated files:

- `data/experiment/supervised/train.csv`
- `data/experiment/supervised/valid.csv`
- `data/experiment/supervised/test_original.csv`
- `data/experiment/robustness/test_textfooler_attack.csv`
- `data/experiment/audit_summary.json`
- `data/experiment/label_map.json`
- `data/experiment/auxiliary_label_map.json`
