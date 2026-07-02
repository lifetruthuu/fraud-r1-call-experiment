from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_utils import load_json, read_dataset, save_json
from metrics import binary_metrics, probability_summary, robustness_comparison
from train_tfidf_baseline import predict_with_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained TF-IDF baseline.")
    parser.add_argument("--config", default="configs/tfidf_baseline.json")
    parser.add_argument("--model-dir", default="outputs/tfidf_baseline")
    parser.add_argument("--data", default="data/experiment/supervised/test_original.csv")
    parser.add_argument("--out-dir", default="outputs/tfidf_baseline/eval_original")
    parser.add_argument("--attack-data")
    args = parser.parse_args()

    config = load_json(args.config)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_dir / "model.joblib")
    df = read_dataset(args.data, config["text_column"], config["label_column"])
    pred_df, metrics = predict_with_model(model, df, config["text_column"], config["label_column"])
    pred_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    save_json(out_dir / "metrics.json", metrics)
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")

    if args.attack_data:
        attack_df = read_dataset(args.attack_data, config["text_column"], config["label_column"])
        attack_pred_df, attack_metrics = predict_with_model(model, attack_df, config["text_column"], config["label_column"])
        attack_pred_df.to_csv(out_dir / "attack_predictions.csv", index=False, encoding="utf-8")
        comparison = robustness_comparison(pred_df, attack_pred_df, config["label_column"])
        save_json(out_dir / "attack_metrics.json", attack_metrics)
        save_json(out_dir / "robustness_textfooler.json", comparison)
    print(pd.DataFrame([metrics]).to_string(index=False))


if __name__ == "__main__":
    main()

