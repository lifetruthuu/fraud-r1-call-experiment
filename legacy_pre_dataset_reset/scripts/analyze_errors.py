from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_COLUMN = "label"
PRED_COLUMN = "prediction"
PROB_COLUMN = "fraud_probability"
TEXT_COLUMN = "text_model"


def prediction_specs(root: Path) -> list[tuple[str, str, Path]]:
    specs: list[tuple[str, str, Path]] = []
    seen: set[tuple[str, str]] = set()

    def add(model_name: str, strategy: str, path: Path, prefer_if_exists: bool = False) -> None:
        key = (model_name, strategy)
        if key in seen:
            return
        if prefer_if_exists and not path.exists():
            return
        specs.append((model_name, strategy, path))
        seen.add(key)

    original_specs: list[tuple[str, Path]] = [
        ("macbert_base", root / "outputs/macbert_base/eval_original/predictions.csv"),
        ("macbert_augmented", root / "outputs/macbert_augmented/eval_original/predictions.csv"),
        ("macbert_multitask_elcf", root / "outputs/macbert_multitask_elcf/eval_original/predictions.csv"),
        ("macbert_multitask_elcf_augmented", root / "outputs/macbert_multitask_elcf_augmented/eval_original/predictions.csv"),
        ("textcnn_char", root / "outputs/textcnn_char/eval_original/predictions.csv"),
        ("textcnn_augmented", root / "outputs/textcnn_augmented/eval_original/predictions.csv"),
        ("tfidf_baseline", root / "outputs/tfidf_baseline/predictions_test_original.csv"),
    ]
    for model_name, path in original_specs:
        add(model_name, "original", path, prefer_if_exists=True)

    for model_name, robust_dir in [
        ("macbert_base", root / "outputs/macbert_base/robustness"),
        ("macbert_augmented", root / "outputs/macbert_augmented/robustness"),
        ("macbert_multitask_elcf", root / "outputs/macbert_multitask_elcf/robustness"),
        ("macbert_multitask_elcf_augmented", root / "outputs/macbert_multitask_elcf_augmented/robustness"),
        ("textcnn_char", root / "outputs/textcnn_char/robustness"),
        ("textcnn_augmented", root / "outputs/textcnn_augmented/robustness"),
        ("tfidf_baseline", root / "outputs/tfidf_baseline/robustness"),
    ]:
        for path in sorted(robust_dir.glob("predictions_*.csv")):
            strategy = path.stem.replace("predictions_", "")
            add(model_name, strategy, path)
    return specs


def load_predictions(model_name: str, strategy: str, path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = {LABEL_COLUMN, PRED_COLUMN, PROB_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    df = df.copy()
    df["model_name"] = model_name
    df["strategy"] = strategy
    df["source_file"] = path.as_posix()
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    df[PRED_COLUMN] = df[PRED_COLUMN].astype(int)
    df["error_type"] = "correct"
    df.loc[(df[LABEL_COLUMN] == 1) & (df[PRED_COLUMN] == 0), "error_type"] = "false_negative"
    df.loc[(df[LABEL_COLUMN] == 0) & (df[PRED_COLUMN] == 1), "error_type"] = "false_positive"
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model_name, strategy), group in df.groupby(["model_name", "strategy"], sort=True):
        errors = group[group["error_type"] != "correct"]
        false_neg = group[group["error_type"] == "false_negative"]
        false_pos = group[group["error_type"] == "false_positive"]
        fraud_rows = group[group[LABEL_COLUMN] == 1]
        benign_rows = group[group[LABEL_COLUMN] == 0]
        rows.append(
            {
                "model_name": model_name,
                "strategy": strategy,
                "n_samples": int(len(group)),
                "n_errors": int(len(errors)),
                "n_false_negative": int(len(false_neg)),
                "n_false_positive": int(len(false_pos)),
                "error_rate": round(float(len(errors) / max(1, len(group))), 6),
                "false_negative_rate_on_fraud": round(float(len(false_neg) / max(1, len(fraud_rows))), 6),
                "false_positive_rate_on_benign": round(float(len(false_pos) / max(1, len(benign_rows))), 6),
                "mean_prob_fraud_rows": round(float(fraud_rows[PROB_COLUMN].mean()), 6) if not fraud_rows.empty else 0.0,
                "mean_prob_benign_rows": round(float(benign_rows[PROB_COLUMN].mean()), 6) if not benign_rows.empty else 0.0,
                "mean_prob_false_negative": round(float(false_neg[PROB_COLUMN].mean()), 6) if not false_neg.empty else 0.0,
                "mean_prob_false_positive": round(float(false_pos[PROB_COLUMN].mean()), 6) if not false_pos.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def select_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "model_name",
        "strategy",
        "sample_id",
        "dataset_name",
        "split",
        LABEL_COLUMN,
        "label_name",
        PRED_COLUMN,
        "prediction_label_name",
        PROB_COLUMN,
        "error_type",
        "rewrite_strategy",
        "source",
        TEXT_COLUMN,
        "source_file",
    ]
    return [col for col in preferred if col in df.columns]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze false negatives, false positives, and high-confidence errors.")
    parser.add_argument("--out-dir", default="outputs/error_analysis")
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []
    missing_specs: list[dict[str, str]] = []
    for model_name, strategy, path in prediction_specs(PROJECT_ROOT):
        df = load_predictions(model_name, strategy, path)
        if df is None:
            missing_specs.append({"model_name": model_name, "strategy": strategy, "path": path.as_posix()})
            continue
        frames.append(df)

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not frames:
        metadata = {
            "status": "no_predictions_found",
            "missing_predictions": missing_specs,
        }
        (out_dir / "error_analysis_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("No prediction files found yet. Run training/evaluation first.")
        return

    all_predictions = pd.concat(frames, ignore_index=True)
    summary = summarize(all_predictions)
    summary.to_csv(out_dir / "error_summary.csv", index=False)

    false_negative = all_predictions[all_predictions["error_type"] == "false_negative"].copy()
    false_positive = all_predictions[all_predictions["error_type"] == "false_positive"].copy()
    high_confidence_errors = all_predictions[all_predictions["error_type"] != "correct"].copy()

    if not false_negative.empty:
        false_negative = false_negative.sort_values([PROB_COLUMN, "model_name", "strategy"], ascending=[True, True, True])
        false_negative[select_columns(false_negative)].head(args.top_k).to_csv(out_dir / "false_negative_samples.csv", index=False)
    else:
        pd.DataFrame(columns=select_columns(all_predictions)).to_csv(out_dir / "false_negative_samples.csv", index=False)

    if not false_positive.empty:
        false_positive = false_positive.sort_values([PROB_COLUMN, "model_name", "strategy"], ascending=[False, True, True])
        false_positive[select_columns(false_positive)].head(args.top_k).to_csv(out_dir / "false_positive_samples.csv", index=False)
    else:
        pd.DataFrame(columns=select_columns(all_predictions)).to_csv(out_dir / "false_positive_samples.csv", index=False)

    if not high_confidence_errors.empty:
        high_confidence_errors["confidence"] = high_confidence_errors[PROB_COLUMN].where(
            high_confidence_errors[PRED_COLUMN] == 1,
            1 - high_confidence_errors[PROB_COLUMN],
        )
        high_confidence_errors = high_confidence_errors.sort_values(
            ["confidence", "model_name", "strategy"],
            ascending=[False, True, True],
        )
        high_conf_cols = select_columns(high_confidence_errors) + ["confidence"]
        high_confidence_errors[high_conf_cols].head(args.top_k).to_csv(out_dir / "high_confidence_errors.csv", index=False)
    else:
        pd.DataFrame(columns=select_columns(all_predictions) + ["confidence"]).to_csv(
            out_dir / "high_confidence_errors.csv",
            index=False,
        )

    metadata = {
        "status": "ok",
        "prediction_files_loaded": len(frames),
        "missing_predictions": missing_specs,
        "outputs": {
            "summary": (out_dir / "error_summary.csv").as_posix(),
            "false_negative_samples": (out_dir / "false_negative_samples.csv").as_posix(),
            "false_positive_samples": (out_dir / "false_positive_samples.csv").as_posix(),
            "high_confidence_errors": (out_dir / "high_confidence_errors.csv").as_posix(),
        },
    }
    (out_dir / "error_analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Error summary:")
    keep = [
        "model_name",
        "strategy",
        "n_samples",
        "n_errors",
        "n_false_negative",
        "n_false_positive",
        "false_negative_rate_on_fraud",
    ]
    print(summary[keep].to_string(index=False))
    print(f"\nSaved error analysis to {out_dir}")


if __name__ == "__main__":
    main()
