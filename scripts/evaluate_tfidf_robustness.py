from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_utils import load_json, read_dataset, save_json
from metrics import binary_metrics


def evaluate(model, df: pd.DataFrame, text_column: str, label_column: str) -> tuple[pd.DataFrame, dict]:
    pred = model.predict(df[text_column])
    proba = model.predict_proba(df[text_column])[:, 1]
    out = df.copy()
    out["prediction"] = pred
    out["fraud_probability"] = proba
    out["prediction_label_name"] = out["prediction"].map({0: "benign", 1: "fraud"})
    metrics = binary_metrics(out[label_column], out["prediction"])
    metrics.update(
        {
            "mean_fraud_probability": round(float(out["fraud_probability"].mean()), 6),
            "mean_fraud_probability_positive": round(float(out.loc[out[label_column] == 1, "fraud_probability"].mean()), 6),
            "mean_fraud_probability_negative": round(float(out.loc[out[label_column] == 0, "fraud_probability"].mean()), 6),
        }
    )
    return out, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the TF-IDF baseline on robustness datasets.")
    parser.add_argument("--config", default="configs/tfidf_baseline.json")
    parser.add_argument("--model", default="outputs/tfidf_baseline/model.joblib")
    parser.add_argument("--out-dir", default="outputs/tfidf_baseline/robustness")
    args = parser.parse_args()

    config = load_json(args.config)
    model = joblib.load(args.model)
    text_column = config["text_column"]
    label_column = config["label_column"]
    robust_dir = Path(config["robustness_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(robust_dir.glob("test_*.csv")):
        strategy = path.stem.replace("test_", "")
        df = read_dataset(path, text_column, label_column)
        pred_df, metrics = evaluate(model, df, text_column, label_column)
        pred_df.to_csv(out_dir / f"predictions_{strategy}.csv", index=False)
        metrics["strategy"] = strategy
        rows.append(metrics)

    metrics_df = pd.DataFrame(rows).sort_values("strategy")
    original = metrics_df[metrics_df["strategy"] == "original"]
    if not original.empty:
        base = original.iloc[0]
        for col in [
            "accuracy",
            "precision_fraud",
            "recall_fraud",
            "f1_fraud",
            "macro_f1",
            "mean_fraud_probability_positive",
            "mean_fraud_probability_negative",
        ]:
            metrics_df[f"delta_{col}"] = (metrics_df[col] - float(base[col])).round(6)
    metrics_df.to_csv(out_dir / "robustness_metrics.csv", index=False)
    save_json(out_dir / "robustness_summary.json", {"model": args.model, "rows": rows})
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
