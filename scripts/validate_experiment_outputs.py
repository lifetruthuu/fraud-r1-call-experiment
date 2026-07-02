from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import load_json


REQUIRED_DATA_FILES = [
    "audit_summary.json",
    "label_map.json",
    "auxiliary_label_map.json",
    "manifest.csv",
    "supervised/train.csv",
    "supervised/valid.csv",
    "supervised/test_original.csv",
    "robustness/test_textfooler_attack.csv",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_split(path: Path) -> pd.DataFrame:
    require(path.exists(), f"missing data file: {path}")
    df = pd.read_csv(path)
    required = {"sample_id", "source_row_id", "text_model", "label", "label_name"}
    missing = sorted(required - set(df.columns))
    require(not missing, f"{path} missing columns: {missing}")
    require(df["sample_id"].is_unique, f"{path} sample_id is not unique")
    require(df["label"].isin([0, 1]).all(), f"{path} has labels outside 0/1")
    require(df["text_model"].fillna("").astype(str).str.len().min() > 0, f"{path} has empty text_model")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate formal experiment data and optional model outputs.")
    parser.add_argument("--data-dir", default="data/experiment")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--require-output", action="append", default=[], help="Model output dir that must contain metrics.csv")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for relative in REQUIRED_DATA_FILES:
        require((data_dir / relative).exists(), f"missing required file: {data_dir / relative}")
    audit = load_json(data_dir / "audit_summary.json")
    require(audit["source_files"]["train"].endswith("训练集结果.csv"), "audit train source is not the formal training CSV")
    require(audit["source_files"]["test"].endswith("测试集结果.csv"), "audit test source is not the formal test CSV")
    require("TextFooler攻击后新的欺诈通话数据.xlsx" in audit["source_files"]["textfooler_attack"], "audit attack source is not TextFooler Excel")

    train = validate_split(data_dir / "supervised/train.csv")
    valid = validate_split(data_dir / "supervised/valid.csv")
    test = validate_split(data_dir / "supervised/test_original.csv")
    attack = validate_split(data_dir / "robustness/test_textfooler_attack.csv")
    require(set(train["sample_id"]).isdisjoint(set(valid["sample_id"])), "train and valid overlap")
    require(set(train["sample_id"]).isdisjoint(set(test["sample_id"])), "train and test overlap")
    require(list(test["sample_id"]) == list(attack["sample_id"]), "original test and TextFooler attack are not row-aligned by sample_id")

    outputs_dir = Path(args.outputs_dir)
    for model_dir in args.require_output:
        metrics_path = outputs_dir / model_dir / "metrics.csv"
        require(metrics_path.exists(), f"missing required metrics: {metrics_path}")
        metrics = pd.read_csv(metrics_path)
        require("test_original" in set(metrics["split"]), f"{metrics_path} lacks test_original metrics")
        require("test_textfooler_attack" in set(metrics["split"]), f"{metrics_path} lacks attack metrics")
    print("Experiment outputs validated.")


if __name__ == "__main__":
    main()

