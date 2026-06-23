from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_utils import load_json, read_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the TF-IDF baseline.")
    parser.add_argument("--config", default="configs/tfidf_baseline.json")
    parser.add_argument("--model", default="outputs/tfidf_baseline/model.joblib")
    parser.add_argument("--text")
    parser.add_argument("--input-csv")
    parser.add_argument("--output-csv", default="outputs/tfidf_baseline/predictions.csv")
    args = parser.parse_args()

    if not args.text and not args.input_csv:
        raise SystemExit("Provide --text or --input-csv")

    config = load_json(args.config)
    text_column = config["text_column"]
    if args.text:
        df = pd.DataFrame([{"sample_id": "manual_0001", text_column: args.text, "label": 0}])
    else:
        df = read_dataset(args.input_csv, text_column, config["label_column"])
    model = joblib.load(args.model)
    df = df.copy()
    df["prediction"] = model.predict(df[text_column])
    df["fraud_probability"] = model.predict_proba(df[text_column])[:, 1]
    df["prediction_label_name"] = df["prediction"].map({0: "benign", 1: "fraud"})
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(df[["sample_id", "prediction", "prediction_label_name", "fraud_probability"]].to_string(index=False))
    print(f"Saved predictions to {output}")


if __name__ == "__main__":
    main()
