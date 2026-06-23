from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRIC_COLUMNS = {"n_samples", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "tn", "fp", "fn", "tp"}
PREDICTION_COLUMNS = {"sample_id", "label", "prediction", "fraud_probability"}


def check_file(path: Path, required_columns: set[str] | None = None, allow_empty: bool = False) -> dict[str, Any]:
    try:
        display_path = path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_path = path.as_posix()
    row: dict[str, Any] = {
        "path": display_path,
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "ok": False,
        "rows": None,
        "missing_columns": [],
        "error": "",
    }
    if not path.exists():
        row["error"] = "missing"
        return row
    if path.suffix.lower() != ".csv":
        row["ok"] = path.stat().st_size > 0
        return row
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row["rows"] = int(len(df))
    missing = sorted((required_columns or set()) - set(df.columns))
    row["missing_columns"] = missing
    row["ok"] = (allow_empty or len(df) > 0) and not missing
    if len(df) == 0 and not allow_empty:
        row["error"] = "empty_csv"
    elif missing:
        row["error"] = "missing_columns"
    return row


def robustness_prediction_specs(model_name: str, output_dir: str) -> list[tuple[str, Path, set[str] | None, bool]]:
    specs: list[tuple[str, Path, set[str] | None, bool]] = []
    robustness_dir = PROJECT_ROOT / "data/experiment/robustness"
    for data_path in sorted(robustness_dir.glob("test_*.csv")):
        strategy = data_path.stem.replace("test_", "")
        specs.append(
            (
                f"{model_name}_robustness_predictions_{strategy}",
                PROJECT_ROOT / output_dir / f"predictions_{strategy}.csv",
                PREDICTION_COLUMNS,
                False,
            )
        )
    return specs


def required_specs(strict: bool, include_multitask: bool, include_enhanced: bool, include_seed_sweep: bool) -> list[tuple[str, Path, set[str] | None, bool]]:
    specs: list[tuple[str, Path, set[str] | None, bool]] = [
        ("summary_original", PROJECT_ROOT / "outputs/summary/original_test_summary.csv", {"model_name", "f1_fraud"}, False),
        (
            "summary_robustness",
            PROJECT_ROOT / "outputs/summary/robustness_summary.csv",
            {"model_name", "strategy", "f1_fraud"},
            False,
        ),
        ("error_summary", PROJECT_ROOT / "outputs/error_analysis/error_summary.csv", {"model_name", "strategy", "n_errors"}, False),
        ("false_negative_samples", PROJECT_ROOT / "outputs/error_analysis/false_negative_samples.csv", None, True),
        ("false_positive_samples", PROJECT_ROOT / "outputs/error_analysis/false_positive_samples.csv", None, True),
        ("high_confidence_errors", PROJECT_ROOT / "outputs/error_analysis/high_confidence_errors.csv", None, True),
        ("experiment_report", PROJECT_ROOT / "outputs/report/experiment_report.md", None, False),
    ]
    if strict:
        specs.extend(
            [
                ("macbert_model", PROJECT_ROOT / "outputs/macbert_base/best_model/config.json", None, False),
                ("macbert_original_metrics", PROJECT_ROOT / "outputs/macbert_base/eval_original/metrics.csv", METRIC_COLUMNS, False),
                (
                    "macbert_original_predictions",
                    PROJECT_ROOT / "outputs/macbert_base/eval_original/predictions.csv",
                    PREDICTION_COLUMNS,
                    False,
                ),
                (
                    "macbert_robustness_metrics",
                    PROJECT_ROOT / "outputs/macbert_base/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
                ("textcnn_model", PROJECT_ROOT / "outputs/textcnn_char/model.pt", None, False),
                ("textcnn_original_metrics", PROJECT_ROOT / "outputs/textcnn_char/eval_original/metrics.csv", METRIC_COLUMNS, False),
                (
                    "textcnn_original_predictions",
                    PROJECT_ROOT / "outputs/textcnn_char/eval_original/predictions.csv",
                    PREDICTION_COLUMNS,
                    False,
                ),
                (
                    "textcnn_robustness_metrics",
                    PROJECT_ROOT / "outputs/textcnn_char/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
                ("tfidf_model", PROJECT_ROOT / "outputs/tfidf_baseline/model.joblib", None, False),
                ("tfidf_metrics", PROJECT_ROOT / "outputs/tfidf_baseline/metrics.csv", {"split", "f1_fraud"}, False),
                (
                    "tfidf_original_predictions",
                    PROJECT_ROOT / "outputs/tfidf_baseline/predictions_test_original.csv",
                    PREDICTION_COLUMNS,
                    False,
                ),
                (
                    "tfidf_robustness_metrics",
                    PROJECT_ROOT / "outputs/tfidf_baseline/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
            ]
        )
        specs.extend(robustness_prediction_specs("macbert", "outputs/macbert_base/robustness"))
        specs.extend(robustness_prediction_specs("textcnn", "outputs/textcnn_char/robustness"))
        specs.extend(robustness_prediction_specs("tfidf", "outputs/tfidf_baseline/robustness"))
    if include_multitask:
        specs.extend(
            [
                ("multitask_model", PROJECT_ROOT / "outputs/macbert_multitask_elcf/best_model/multitask_state.pt", None, False),
                (
                    "multitask_original_metrics",
                    PROJECT_ROOT / "outputs/macbert_multitask_elcf/eval_original/metrics.csv",
                    METRIC_COLUMNS | {"fraud_type_aux_accuracy", "risk_action_aux_accuracy"},
                    False,
                ),
                (
                    "multitask_original_predictions",
                    PROJECT_ROOT / "outputs/macbert_multitask_elcf/eval_original/predictions.csv",
                    PREDICTION_COLUMNS | {"fraud_type_prediction_id", "risk_action_prediction_id"},
                    False,
                ),
                (
                    "multitask_robustness_metrics",
                    PROJECT_ROOT / "outputs/macbert_multitask_elcf/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
            ]
        )
        specs.extend(robustness_prediction_specs("multitask", "outputs/macbert_multitask_elcf/robustness"))
    if include_enhanced:
        specs.extend(
            [
                ("augmented_train", PROJECT_ROOT / "data/experiment/supervised/train_augmented_balanced.csv", {"label", "strategy"}, False),
                ("macbert_augmented_model", PROJECT_ROOT / "outputs/macbert_augmented/best_model/config.json", None, False),
                ("macbert_augmented_original_metrics", PROJECT_ROOT / "outputs/macbert_augmented/eval_original/metrics.csv", METRIC_COLUMNS, False),
                (
                    "macbert_augmented_original_predictions",
                    PROJECT_ROOT / "outputs/macbert_augmented/eval_original/predictions.csv",
                    PREDICTION_COLUMNS,
                    False,
                ),
                (
                    "macbert_augmented_robustness_metrics",
                    PROJECT_ROOT / "outputs/macbert_augmented/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
                ("textcnn_augmented_model", PROJECT_ROOT / "outputs/textcnn_augmented/model.pt", None, False),
                ("textcnn_augmented_original_metrics", PROJECT_ROOT / "outputs/textcnn_augmented/eval_original/metrics.csv", METRIC_COLUMNS, False),
                (
                    "textcnn_augmented_original_predictions",
                    PROJECT_ROOT / "outputs/textcnn_augmented/eval_original/predictions.csv",
                    PREDICTION_COLUMNS,
                    False,
                ),
                (
                    "textcnn_augmented_robustness_metrics",
                    PROJECT_ROOT / "outputs/textcnn_augmented/robustness/robustness_metrics.csv",
                    METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                    False,
                ),
            ]
        )
        specs.extend(robustness_prediction_specs("macbert_augmented", "outputs/macbert_augmented/robustness"))
        specs.extend(robustness_prediction_specs("textcnn_augmented", "outputs/textcnn_augmented/robustness"))
        if include_multitask:
            specs.extend(
                [
                    (
                        "multitask_augmented_model",
                        PROJECT_ROOT / "outputs/macbert_multitask_elcf_augmented/best_model/multitask_state.pt",
                        None,
                        False,
                    ),
                    (
                        "multitask_augmented_original_metrics",
                        PROJECT_ROOT / "outputs/macbert_multitask_elcf_augmented/eval_original/metrics.csv",
                        METRIC_COLUMNS | {"fraud_type_aux_accuracy", "risk_action_aux_accuracy"},
                        False,
                    ),
                    (
                        "multitask_augmented_original_predictions",
                        PROJECT_ROOT / "outputs/macbert_multitask_elcf_augmented/eval_original/predictions.csv",
                        PREDICTION_COLUMNS | {"fraud_type_prediction_id", "risk_action_prediction_id"},
                        False,
                    ),
                    (
                        "multitask_augmented_robustness_metrics",
                        PROJECT_ROOT / "outputs/macbert_multitask_elcf_augmented/robustness/robustness_metrics.csv",
                        METRIC_COLUMNS | {"strategy", "delta_f1_fraud"},
                        False,
                    ),
                ]
            )
            specs.extend(
                robustness_prediction_specs(
                    "multitask_augmented",
                    "outputs/macbert_multitask_elcf_augmented/robustness",
                )
            )
    if include_seed_sweep:
        specs.extend(
            [
                ("seed_sweep_original", PROJECT_ROOT / "outputs/seed_sweep/summary/original_mean_std.csv", {"model_name", "n_seeds"}, False),
                ("seed_sweep_robustness", PROJECT_ROOT / "outputs/seed_sweep/summary/robustness_mean_std.csv", {"model_name", "strategy", "n_seeds"}, False),
            ]
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate expected experiment artifacts after server runs.")
    parser.add_argument("--strict", action="store_true", help="Require all model, metric, summary, and error-analysis outputs.")
    parser.add_argument("--include-multitask", action="store_true", help="Also require ELCF-inspired multi-task model outputs.")
    parser.add_argument("--include-enhanced", action="store_true", help="Also require enhanced-training outputs.")
    parser.add_argument("--include-seed-sweep", action="store_true", help="Also require multi-seed aggregate outputs.")
    parser.add_argument("--out", default="outputs/validation_report.json")
    args = parser.parse_args()

    rows = []
    for name, path, columns, allow_empty in required_specs(args.strict, args.include_multitask, args.include_enhanced, args.include_seed_sweep):
        row = check_file(path, columns, allow_empty)
        row["name"] = name
        rows.append(row)

    report = {
        "project_root": PROJECT_ROOT.as_posix(),
        "strict": args.strict,
        "include_multitask": args.include_multitask,
        "include_enhanced": args.include_enhanced,
        "include_seed_sweep": args.include_seed_sweep,
        "ok": all(row["ok"] for row in rows),
        "checks": rows,
    }

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    table = pd.DataFrame(rows)
    keep = ["name", "ok", "exists", "rows", "size_bytes", "error", "missing_columns", "path"]
    print(table[keep].to_string(index=False))
    print(f"\nSaved validation report to {out_path}")

    if args.strict and not report["ok"]:
        raise SystemExit("Experiment output validation failed.")


if __name__ == "__main__":
    main()
