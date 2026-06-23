from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_utils import load_json, read_dataset, save_json, set_seed
from metrics import binary_metrics


def predict_with_model(model: Pipeline, df: pd.DataFrame, text_column: str, label_column: str) -> tuple[pd.DataFrame, dict]:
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
    parser = argparse.ArgumentParser(description="Train a TF-IDF + LogisticRegression baseline.")
    parser.add_argument("--config", default="configs/tfidf_baseline.json")
    args = parser.parse_args()

    config = load_json(args.config)
    set_seed(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    text_column = config["text_column"]
    label_column = config["label_column"]

    train_df = read_dataset(config["train_path"], text_column, label_column)
    valid_df = read_dataset(config["valid_path"], text_column, label_column)
    test_df = read_dataset(config["test_path"], text_column, label_column)

    tfidf_cfg = config["tfidf"]
    clf_cfg = config["classifier"]
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer=tfidf_cfg["analyzer"],
                    ngram_range=tuple(tfidf_cfg["ngram_range"]),
                    min_df=int(tfidf_cfg["min_df"]),
                    max_features=int(tfidf_cfg["max_features"]),
                    sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
                    lowercase=bool(tfidf_cfg["lowercase"]),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver=clf_cfg["solver"],
                    C=float(clf_cfg["C"]),
                    class_weight=clf_cfg["class_weight"],
                    max_iter=int(clf_cfg["max_iter"]),
                    random_state=int(config["seed"]),
                ),
            ),
        ]
    )
    model.fit(train_df[text_column], train_df[label_column].astype(int))
    joblib.dump(model, output_dir / "model.joblib")
    save_json(output_dir / "run_config.json", config)

    rows = []
    for split, df in [("train", train_df), ("valid", valid_df), ("test_original", test_df)]:
        pred_df, metrics = predict_with_model(model, df, text_column, label_column)
        pred_df.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        metrics["split"] = split
        rows.append(metrics)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
