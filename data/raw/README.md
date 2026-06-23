# Raw Data

该目录保存原始课程数据文件：

- `TextFooler攻击后新的欺诈通话数据.xlsx`

默认处理命令：

```bash
.venv/bin/python scripts/prepare_dataset.py
```

如果替换或新增原始数据，请同步更新 `DATASET_README.md`，并重新运行：

```bash
python scripts/prepare_dataset.py
python scripts/generate_robustness_sets.py
python scripts/build_model_datasets.py
```
