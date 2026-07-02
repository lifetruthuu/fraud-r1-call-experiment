from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from data_utils import LABEL_NAME, load_json
from prepare_experiment_data import clean_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fraud probability with a trained TF-IDF baseline.")
    parser.add_argument("--config", default="configs/tfidf_baseline.json")
    parser.add_argument("--model-dir", default="outputs/tfidf_baseline")
    parser.add_argument("--text")
    parser.add_argument("--text-file")
    args = parser.parse_args()

    if not args.text and not args.text_file:
        raise SystemExit("Provide --text or --text-file")
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    config = load_json(args.config)
    model = joblib.load(Path(args.model_dir) / "model.joblib")
    text_model = clean_text(text)
    probability = float(model.predict_proba([text_model])[:, 1][0])
    prediction = int(probability >= 0.5)
    print(
        json.dumps(
            {
                "prediction": prediction,
                "prediction_label_name": LABEL_NAME[prediction],
                "fraud_probability": round(probability, 6),
                "model_dir": args.model_dir,
                "text_column": config["text_column"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

