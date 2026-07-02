from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def load_predictions(outputs_dir: Path) -> list[tuple[str, str, pd.DataFrame]]:
    items: list[tuple[str, str, pd.DataFrame]] = []
    for model_dir in sorted(outputs_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for path in sorted(model_dir.glob("predictions_*.csv")):
            split = path.stem.replace("predictions_", "")
            if split not in {"test_original", "test_textfooler_attack"}:
                continue
            df = pd.read_csv(path)
            if {"label", "prediction"}.issubset(df.columns):
                items.append((model_dir.name, split, df))
    return items


def top_counts(df: pd.DataFrame, column: str, limit: int = 8) -> dict[str, int]:
    if column not in df.columns or df.empty:
        return {}
    return {str(k): int(v) for k, v in df[column].fillna("__missing__").value_counts().head(limit).items()}


def error_examples(df: pd.DataFrame, limit: int = 3) -> list[dict[str, Any]]:
    if df.empty:
        return []
    cols = [
        c
        for c in [
            "sample_id",
            "label",
            "prediction",
            "fraud_probability",
            "call_type",
            "fraud_type",
            "interaction_strategy",
            "text_model",
        ]
        if c in df.columns
    ]
    examples = []
    for row in df.sort_values("sample_id").head(limit)[cols].to_dict(orient="records"):
        if "text_model" in row:
            row["text_model"] = str(row["text_model"])[:180]
        examples.append(row)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate compact error analysis from prediction files.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    example_lines = ["# Error Analysis", ""]
    for model, split, df in load_predictions(outputs_dir):
        errors = df[df["label"].astype(int) != df["prediction"].astype(int)].copy()
        false_negatives = errors[(errors["label"].astype(int) == 1) & (errors["prediction"].astype(int) == 0)]
        false_positives = errors[(errors["label"].astype(int) == 0) & (errors["prediction"].astype(int) == 1)]
        rows.append(
            {
                "model": model,
                "split": split,
                "n_samples": int(len(df)),
                "n_errors": int(len(errors)),
                "false_negatives": int(len(false_negatives)),
                "false_positives": int(len(false_positives)),
                "error_rate": round(float(len(errors) / max(1, len(df))), 6),
                "error_call_type_top": top_counts(errors, "call_type"),
                "error_fraud_type_top": top_counts(errors, "fraud_type"),
                "error_interaction_strategy_top": top_counts(errors, "interaction_strategy"),
            }
        )
        example_lines.extend(
            [
                f"## {model} / {split}",
                "",
                f"Errors: {len(errors)}; FN: {len(false_negatives)}; FP: {len(false_positives)}",
                "",
            ]
        )
        for ex in error_examples(errors):
            example_lines.append(
                f"- `{ex.get('sample_id')}` label={ex.get('label')} pred={ex.get('prediction')} "
                f"prob={ex.get('fraud_probability', '')}: {ex.get('text_model', '')}"
            )
        example_lines.append("")

    pd.DataFrame(rows).to_csv(out_dir / "error_analysis.csv", index=False, encoding="utf-8")
    (out_dir / "error_analysis.md").write_text("\n".join(example_lines), encoding="utf-8")
    print(f"Saved error analysis to {out_dir / 'error_analysis.csv'}")


if __name__ == "__main__":
    main()

