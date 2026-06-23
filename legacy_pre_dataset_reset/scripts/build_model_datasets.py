from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from auxiliary_labels import auxiliary_label_maps, infer_fraud_type, infer_risk_action
from common import compact_for_model, ensure_dir, write_json


STANDARD_COLUMNS = [
    "sample_id",
    "dataset_name",
    "split",
    "strategy",
    "is_rewritten",
    "label",
    "label_name",
    "fraud_type",
    "fraud_type_id",
    "risk_action",
    "risk_action_id",
    "auxiliary_label_source",
    "source",
    "text",
    "text_model",
    "text_chars",
    "text_model_chars",
]


def standardize(df: pd.DataFrame, dataset_name: str, split: str, strategy: str) -> pd.DataFrame:
    out = df.copy()
    out["dataset_name"] = dataset_name
    out["split"] = split
    out["strategy"] = out["strategy"] if "strategy" in out.columns else strategy
    out["strategy"] = out["strategy"].fillna(strategy)
    out["label"] = out["label"].astype(int)
    out["is_rewritten"] = (~out["strategy"].isin(["clean", "original"])) & (out["label"] == 1)
    out["label_name"] = out["label"].map({0: "benign", 1: "fraud"}).fillna(out.get("label_name", ""))
    out["text"] = out["text"].astype(str)
    out["text_model"] = out["text_model"] if "text_model" in out.columns else out["text"].map(compact_for_model)
    out["text_model"] = out["text_model"].astype(str)
    maps = auxiliary_label_maps()
    out["fraud_type"] = [infer_fraud_type(text, label) for text, label in zip(out["text_model"], out["label"])]
    out["fraud_type_id"] = out["fraud_type"].map(maps["fraud_type"]).astype(int)
    out["risk_action"] = [infer_risk_action(text, label) for text, label in zip(out["text_model"], out["label"])]
    out["risk_action_id"] = out["risk_action"].map(maps["risk_action"]).astype(int)
    out["auxiliary_label_source"] = "weak_keyword_rules_v1"
    out["text_chars"] = out["text"].map(len)
    out["text_model_chars"] = out["text_model"].map(len)
    if "source" not in out.columns:
        out["source"] = ""
    return out[STANDARD_COLUMNS]


def write_jsonl(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def label_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df["label_name"].value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def dataset_summary(path: Path, df: pd.DataFrame, role: str) -> dict[str, Any]:
    return {
        "path": path.as_posix(),
        "role": role,
        "rows": int(len(df)),
        "label_counts": label_counts(df),
        "strategies": sorted(str(x) for x in df["strategy"].dropna().unique()),
        "columns": list(df.columns),
    }


def write_readme(out_dir: Path, manifest: list[dict[str, Any]]) -> None:
    rows = "\n".join(
        f"| `{item['path']}` | {item['role']} | {item['rows']} | {item['label_counts']} | {', '.join(item['strategies'])} |"
        for item in manifest
        if item["path"].endswith(".csv")
    )
    content = f"""# Model Dataset

This directory contains the standardized datasets used by the training, inference, and robustness-evaluation code.

## Files

| Path | Role | Rows | Label Counts | Strategy |
| --- | --- | ---: | --- | --- |
{rows}

## Standard Columns

- `sample_id`: stable sample identifier.
- `dataset_name`: logical dataset name, such as `train`, `valid`, `test_original`, or `test_trust_building`.
- `split`: `train`, `valid`, or `test`.
- `strategy`: clean/original or the Fraud-R1-style rewrite strategy.
- `is_rewritten`: whether a fraud-positive sample was rewritten for robustness testing; benign samples stay unchanged.
- `label`: `1` for fraud and `0` for benign.
- `label_name`: label name.
- `fraud_type`: weak rule-based auxiliary fraud-scenario label.
- `fraud_type_id`: integer ID for `fraud_type`.
- `risk_action`: weak rule-based auxiliary risk-action label.
- `risk_action_id`: integer ID for `risk_action`.
- `auxiliary_label_source`: source of auxiliary labels.
- `source`: sample source.
- `text`: full dialogue text.
- `text_model`: compact text used by model code.
- `text_chars`: character length of `text`.
- `text_model_chars`: character length of `text_model`.

## Intended Use

- `supervised/train.csv` and `supervised/valid.csv` are for model training and validation.
- `supervised/test_original.csv` is the clean/original test set.
- `robustness/test_*.csv` files are fixed test-only datasets for Fraud-R1-style evaluation.
- JSONL files mirror the CSV files for server-side training code that prefers line-delimited records.

## Important Limitation

The original workbook contains fraud dialogues and TextFooler-attacked fraud dialogues, but no real benign call data.
The benign class is generated with deterministic weak-supervision templates. Auxiliary `fraud_type` and `risk_action` labels are generated by weak keyword rules.
Results must be interpreted as course-project experiments rather than production fraud-detection performance.
"""
    (out_dir / "README.md").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standardized datasets for model training and robustness tests.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--robustness-dir", default="data/robustness")
    parser.add_argument("--out-dir", default="data/experiment")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    robustness_dir = Path(args.robustness_dir)
    out_dir = ensure_dir(args.out_dir)
    supervised_dir = ensure_dir(out_dir / "supervised")
    robustness_out_dir = ensure_dir(out_dir / "robustness")

    manifest: list[dict[str, Any]] = []

    supervised_specs = [
        ("train", processed_dir / "train.csv", supervised_dir / "train"),
        ("valid", processed_dir / "valid.csv", supervised_dir / "valid"),
        ("test_original", processed_dir / "test.csv", supervised_dir / "test_original"),
    ]
    for dataset_name, src, dst_base in supervised_specs:
        split = "test" if dataset_name == "test_original" else dataset_name
        strategy = "original" if split == "test" else "clean"
        df = standardize(pd.read_csv(src), dataset_name=dataset_name, split=split, strategy=strategy)
        csv_path = dst_base.with_suffix(".csv")
        jsonl_path = dst_base.with_suffix(".jsonl")
        df.to_csv(csv_path, index=False)
        write_jsonl(jsonl_path, df)
        manifest.append(dataset_summary(csv_path, df, role="supervised"))
        manifest.append(dataset_summary(jsonl_path, df, role="supervised"))

    for src in sorted(robustness_dir.glob("test_*.csv")):
        raw = pd.read_csv(src)
        strategy = str(raw["strategy"].iloc[0]) if "strategy" in raw.columns else src.stem.replace("test_", "")
        dataset_name = f"test_{strategy}"
        df = standardize(raw, dataset_name=dataset_name, split="test", strategy=strategy)
        dst_base = robustness_out_dir / dataset_name
        csv_path = dst_base.with_suffix(".csv")
        jsonl_path = dst_base.with_suffix(".jsonl")
        df.to_csv(csv_path, index=False)
        write_jsonl(jsonl_path, df)
        manifest.append(dataset_summary(csv_path, df, role="robustness_test"))
        manifest.append(dataset_summary(jsonl_path, df, role="robustness_test"))

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)
    write_json(out_dir / "manifest.json", {"datasets": manifest})
    write_json(
        out_dir / "label_map.json",
        {
            "0": "benign",
            "1": "fraud",
            "task": "binary fraud-call classification",
            "positive_label": 1,
        },
    )
    write_json(
        out_dir / "auxiliary_label_map.json",
        {
            "fraud_type": auxiliary_label_maps()["fraud_type"],
            "risk_action": auxiliary_label_maps()["risk_action"],
            "source": "weak_keyword_rules_v1",
            "intended_use": "Optional ELCF-inspired multi-task learning; not real human annotation.",
        },
    )
    write_readme(out_dir, manifest)
    print(f"Saved standardized model datasets to {out_dir}")
    print(manifest_df[manifest_df["path"].str.endswith(".csv")][["path", "role", "rows", "label_counts"]].to_string(index=False))


if __name__ == "__main__":
    main()
