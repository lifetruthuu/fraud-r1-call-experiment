from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from data_utils import load_json


def load_optional_json(path: Path) -> dict[str, Any] | None:
    return load_json(path) if path.exists() else None


def metric_rows(outputs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(outputs_dir.glob("*/metrics.csv")):
        model_name = metrics_path.parent.name
        df = pd.read_csv(metrics_path)
        for row in df.to_dict(orient="records"):
            row["model"] = model_name
            rows.append(row)
    return rows


def robustness_rows(outputs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(outputs_dir.glob("*/robustness_textfooler.json")):
        row = load_json(path)
        row["model"] = path.parent.name
        rows.append(row)
    return rows


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "No results found.\n"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a compact experiment report from audit and output metrics.")
    parser.add_argument("--data-dir", default="data/experiment")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--out", default="reports/experiment_report.md")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit = load_optional_json(data_dir / "audit_summary.json")
    metrics = metric_rows(outputs_dir)
    robustness = robustness_rows(outputs_dir)

    metrics_columns = ["model", "split", "n_samples", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "tn", "fp", "fn", "tp"]
    robustness_columns = [
        "model",
        "n_aligned_samples",
        "original_accuracy",
        "attack_accuracy",
        "accuracy_delta",
        "original_recall_fraud",
        "attack_recall_fraud",
        "recall_fraud_delta",
        "new_false_negatives_after_attack",
        "new_false_positives_after_attack",
    ]

    lines = [
        "# Fraud Call Detection Experiment Report",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Data Audit",
        "",
    ]
    if audit:
        lines.extend(
            [
                f"- Dataset directory: `{audit['dataset_dir']}`",
                f"- Output directory: `{audit['output_dir']}`",
                f"- Train source rows: {audit['train_source_audit']['raw_rows']}, kept: {audit['train_source_audit']['kept_rows']}, filtered: {audit['train_source_audit']['filtered_rows']}",
                f"- Test source rows: {audit['test_source_audit']['raw_rows']}, kept: {audit['test_source_audit']['kept_rows']}, filtered: {audit['test_source_audit']['filtered_rows']}",
                f"- Split rows: {audit['split_rows']}",
                f"- TextFooler exact row-alignment matches after cleaning: {audit['textfooler_alignment']['exact_original_text_matches_after_cleaning']} / {audit['textfooler_alignment']['labeled_test_rows']} labeled test rows",
                f"- TextFooler labeled original-text mismatches after cleaning: {audit['textfooler_alignment']['labeled_original_text_mismatches_after_cleaning']}",
                f"- Unlabeled official test rows excluded from attack metrics: {audit['textfooler_alignment']['unlabeled_test_rows_not_used_for_attack_metrics']}",
                "",
                "Filtering rules:",
            ]
        )
        lines.extend(f"- {rule}" for rule in audit["filter_rules"])
    else:
        lines.append("No audit file found.")

    error_path = out_path.parent / "error_analysis.csv"
    error_rows = pd.read_csv(error_path).to_dict(orient="records") if error_path.exists() else []
    error_columns = ["model", "split", "n_samples", "n_errors", "false_negatives", "false_positives", "error_rate"]
    lines.extend(
        [
            "",
            "## Main Metrics",
            "",
            markdown_table(metrics, metrics_columns),
            "## TextFooler Robustness",
            "",
            markdown_table(robustness, robustness_columns),
            "## Error Analysis",
            "",
            markdown_table(error_rows, error_columns),
            "Detailed examples are saved in reports/error_analysis.md.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    if metrics:
        pd.DataFrame(metrics).to_csv(out_path.parent / "metrics_summary.csv", index=False, encoding="utf-8")
    if robustness:
        pd.DataFrame(robustness).to_csv(out_path.parent / "robustness_summary.csv", index=False, encoding="utf-8")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()

