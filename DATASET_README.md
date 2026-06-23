# 数据集整理说明

## 项目状态说明

当前数据集属于新项目目录：

> `/Library/projects/work_ML/fraud_r1_call_experiment/`

旧目录：

> `/Library/projects/work_ML/fraud_r1_call_detection_project/`

仅作为历史参考或旧结果备份，不再作为后续训练和测试的数据来源。后续模型训练、推理和鲁棒性测试应优先读取本目录下的 `data/experiment/`。

本目录保存后续模型训练、推理和鲁棒性测试需要的数据集。

## 目录结构

```text
fraud_r1_call_experiment/
├── PROJECT_GOAL.md
├── DATASET_README.md
├── data/
│   ├── raw/
│   │   └── TextFooler攻击后新的欺诈通话数据.xlsx
│   ├── experiment/
│   │   ├── supervised/
│   │   │   ├── train.csv
│   │   │   ├── train_augmented_balanced.csv
│   │   │   ├── valid.csv
│   │   │   └── test_original.csv
│   │   ├── robustness/
│   │   │   ├── test_original.csv
│   │   │   ├── test_textfooler_attack.csv
│   │   │   ├── test_trust_building.csv
│   │   │   ├── test_urgency_pressure.csv
│   │   │   ├── test_emotional_manipulation.csv
│   │   │   ├── test_multi_round_escalation.csv
│   │   │   └── test_semantic_paraphrase.csv
│   │   ├── manifest.csv
│   │   ├── manifest.json
│   │   ├── augmentation_manifest.json
│   │   ├── augmentation_examples.csv
│   │   ├── auxiliary_label_map.json
│   │   └── label_map.json
│   └── smoke/
│       ├── supervised/
│       │   ├── train.csv
│       │   ├── valid.csv
│       │   └── test_original.csv
│       ├── robustness/
│       │   └── test_*.csv
│       ├── manifest.csv
│       └── manifest.json
└── scripts/
    ├── common.py
    ├── prepare_dataset.py
    ├── generate_robustness_sets.py
    └── build_model_datasets.py
```

## 后续模型训练优先读取

- `data/experiment/supervised/train.csv`
- `data/experiment/supervised/valid.csv`
- `data/experiment/supervised/test_original.csv`

可选增强训练实验读取：

- `data/experiment/supervised/train_augmented_balanced.csv`

该增强训练集只用于扩展实验，不能替代主实验中的“原始训练集训练、改写测试集不重新训练评估”。

## 后续鲁棒性测试优先读取

- `data/experiment/robustness/test_original.csv`
- `data/experiment/robustness/test_textfooler_attack.csv`
- `data/experiment/robustness/test_trust_building.csv`
- `data/experiment/robustness/test_urgency_pressure.csv`
- `data/experiment/robustness/test_emotional_manipulation.csv`
- `data/experiment/robustness/test_multi_round_escalation.csv`
- `data/experiment/robustness/test_semantic_paraphrase.csv`

这些改写测试集只用于测试，不用于主实验训练。

## 服务器 smoke test 数据

`data/smoke/` 是从 `data/experiment/` 抽取的小规模平衡子集，只用于服务器快速验证训练、评估和保存链路：

- `data/smoke/supervised/train.csv`：128 条，正负类各 64 条。
- `data/smoke/supervised/valid.csv`：48 条，正负类各 24 条。
- `data/smoke/supervised/test_original.csv`：48 条，正负类各 24 条。
- `data/smoke/robustness/test_*.csv`：每个改写测试集 48 条，正负类各 24 条。

smoke 数据不用于最终实验报告，只用于确认服务器环境和脚本链路正常。

## 标签

| label | label_name | 含义 |
| --- | --- | --- |
| 0 | benign | 正常或安全提醒式通话 |
| 1 | fraud | 虚假/诈骗通话 |

## 统一字段

`data/experiment/` 下的 CSV 和 JSONL 使用统一字段：

- `sample_id`
- `dataset_name`
- `split`
- `strategy`
- `is_rewritten`
- `label`
- `label_name`
- `fraud_type`
- `fraud_type_id`
- `risk_action`
- `risk_action_id`
- `auxiliary_label_source`
- `source`
- `text`
- `text_model`
- `text_chars`
- `text_model_chars`

其中 `text` 是完整多轮通话文本，`text_model` 是压缩后的模型输入文本。
`is_rewritten` 表示诈骗正类样本是否被 Fraud-R1-Call 策略改写；正常类样本在各改写测试集中保持不变。
`fraud_type` 和 `risk_action` 是弱规则生成的辅助标签，只用于 ELCF-inspired 多任务扩展实验，不是真实人工标注。

## 重新生成方式

如果后续重新处理原始数据，可在本目录下运行：

```bash
python scripts/prepare_dataset.py
python scripts/generate_robustness_sets.py
python scripts/build_model_datasets.py
python scripts/build_augmented_training_data.py
```

如果本地 Python 缺少 `pandas`，服务器上安装 `requirements.txt` 后再运行即可。

## 数据限制

原始 Excel 主要包含欺诈通话和 TextFooler 攻击后的欺诈通话，没有真实正常通话负例。当前正常类为弱监督构造样本，因此实验结果应作为课程项目实验结果，而不能直接解释为真实生产环境性能。
多任务扩展中的 `fraud_type` 和 `risk_action` 也是弱监督标签，报告中必须说明其局限。
