from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PREDICTION_SPECS = [
    ("tfidf_baseline", "original", Path("outputs/tfidf_baseline/predictions_test_original.csv")),
    ("textcnn_char", "original", Path("outputs/textcnn_char/eval_original/predictions.csv")),
]

ROBUSTNESS_SPECS = [
    ("tfidf_baseline", Path("outputs/tfidf_baseline/robustness")),
    ("textcnn_char", Path("outputs/textcnn_char/robustness")),
    ("macbert_base", Path("outputs/macbert_base/robustness")),
    ("macbert_augmented", Path("outputs/macbert_augmented/robustness")),
    ("macbert_multitask_elcf", Path("outputs/macbert_multitask_elcf/robustness")),
]


def summarize_predictions(model_name: str, strategy: str, path: Path) -> dict | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    required = {"label", "prediction", "fraud_probability"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    fraud = df[df["label"].astype(int) == 1].copy()
    if fraud.empty:
        return {
            "model_name": model_name,
            "strategy": strategy,
            "n_fraud": 0,
            "detected_fraud": 0,
            "missed_fraud": 0,
            "fraud_recall": 0.0,
            "fraud_miss_rate": 0.0,
            "mean_fraud_probability_on_fraud": 0.0,
            "source_file": path.as_posix(),
        }

    detected = int((fraud["prediction"].astype(int) == 1).sum())
    missed = int((fraud["prediction"].astype(int) == 0).sum())
    n_fraud = int(len(fraud))
    return {
        "model_name": model_name,
        "strategy": strategy,
        "n_fraud": n_fraud,
        "detected_fraud": detected,
        "missed_fraud": missed,
        "fraud_recall": round(detected / n_fraud, 6),
        "fraud_miss_rate": round(missed / n_fraud, 6),
        "mean_fraud_probability_on_fraud": round(float(fraud["fraud_probability"].mean()), 6),
        "source_file": path.as_posix(),
    }


def collect_rows() -> pd.DataFrame:
    rows = []
    for model_name, strategy, path in PREDICTION_SPECS:
        row = summarize_predictions(model_name, strategy, path)
        if row:
            rows.append(row)

    for model_name, directory in ROBUSTNESS_SPECS:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("predictions_*.csv")):
            strategy = path.stem.removeprefix("predictions_")
            row = summarize_predictions(model_name, strategy, path)
            if row:
                rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows).drop_duplicates(["model_name", "strategy"], keep="last")
    original_by_model = {
        row["model_name"]: row
        for row in out[out["strategy"] == "original"].to_dict(orient="records")
    }
    deltas = []
    for row in out.to_dict(orient="records"):
        base = original_by_model.get(row["model_name"])
        if base:
            row["delta_fraud_recall"] = round(float(row["fraud_recall"]) - float(base["fraud_recall"]), 6)
            row["delta_missed_fraud"] = int(row["missed_fraud"]) - int(base["missed_fraud"])
            row["delta_mean_fraud_probability_on_fraud"] = round(
                float(row["mean_fraud_probability_on_fraud"]) - float(base["mean_fraud_probability_on_fraud"]),
                6,
            )
        else:
            row["delta_fraud_recall"] = 0.0
            row["delta_missed_fraud"] = 0
            row["delta_mean_fraud_probability_on_fraud"] = 0.0
        deltas.append(row)
    return pd.DataFrame(deltas).sort_values(["model_name", "strategy"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize fraud-only recall and missed-fraud changes.")
    parser.add_argument("--out", default="outputs/summary/fraud_recall_focus.csv")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = collect_rows()
    df.to_csv(out_path, index=False)
    if df.empty:
        print("No prediction files found.")
    else:
        keep = [
            "model_name",
            "strategy",
            "n_fraud",
            "detected_fraud",
            "missed_fraud",
            "fraud_recall",
            "delta_fraud_recall",
            "delta_missed_fraud",
            "mean_fraud_probability_on_fraud",
            "delta_mean_fraud_probability_on_fraud",
        ]
        print(df[keep].to_string(index=False))
    print(f"Saved fraud-recall summary to {out_path}")


if __name__ == "__main__":
    main()
