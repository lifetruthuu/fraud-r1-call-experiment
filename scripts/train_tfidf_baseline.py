from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_utils import add_prediction_columns, load_json, read_dataset, save_json, set_seed
from metrics import binary_metrics, probability_summary, robustness_comparison


def predict_with_model(model: Pipeline, df: pd.DataFrame, text_column: str, label_column: str) -> tuple[pd.DataFrame, dict]:
    pred = [int(x) for x in model.predict(df[text_column])]
    proba = [float(x) for x in model.predict_proba(df[text_column])[:, 1]]
    out = add_prediction_columns(df, pred, proba)
    metrics = binary_metrics(out[label_column], out["prediction"])
    metrics.update(probability_summary(out, label_column))
    return out, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a char TF-IDF + LogisticRegression fraud-call baseline.")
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
    attack_df = read_dataset(config["attack_path"], text_column, label_column) if config.get("attack_path") else None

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
                    n_jobs=int(clf_cfg.get("n_jobs", 1)),
                ),
            ),
        ]
    )
    model.fit(train_df[text_column], train_df[label_column].astype(int))
    joblib.dump(model, output_dir / "model.joblib")
    save_json(output_dir / "run_config.json", config)

    rows = []
    predictions_by_split: dict[str, pd.DataFrame] = {}
    splits = [("train", train_df), ("valid", valid_df), ("test_original", test_df)]
    if attack_df is not None:
        splits.append(("test_textfooler_attack", attack_df))
    for split, df in splits:
        pred_df, metrics = predict_with_model(model, df, text_column, label_column)
        pred_df.to_csv(output_dir / f"predictions_{split}.csv", index=False, encoding="utf-8")
        metrics["split"] = split
        rows.append(metrics)
        predictions_by_split[split] = pred_df

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8")
    save_json(output_dir / "metrics.json", {"rows": rows})
    if "test_textfooler_attack" in predictions_by_split:
        robustness = robustness_comparison(predictions_by_split["test_original"], predictions_by_split["test_textfooler_attack"], label_column)
        save_json(output_dir / "robustness_textfooler.json", robustness)
        pd.DataFrame([robustness]).to_csv(output_dir / "robustness_textfooler.csv", index=False, encoding="utf-8")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()

