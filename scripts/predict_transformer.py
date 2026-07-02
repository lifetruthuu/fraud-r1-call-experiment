from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data_utils import LABEL_NAME, load_json
from prepare_experiment_data import clean_text
from transformer_runtime import load_transformer, predict_dataframe, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fraud probability with a fine-tuned Transformer.")
    parser.add_argument("--config", default="configs/macbert_binary.json")
    parser.add_argument("--model-dir", default="outputs/macbert_binary/best_model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text")
    parser.add_argument("--text-file")
    args = parser.parse_args()

    if not args.text and not args.text_file:
        raise SystemExit("Provide --text or --text-file")
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    config = load_json(args.config)
    device = resolve_device(args.device)
    model, tokenizer = load_transformer(args.model_dir, device)
    df = pd.DataFrame([{"sample_id": "input_000000", "text_model": clean_text(text), "label": 0}])
    pred_df = predict_dataframe(model, tokenizer, df, config, device, batch_size=1)
    probability = float(pred_df.loc[0, "fraud_probability"])
    prediction = int(pred_df.loc[0, "prediction"])
    print(
        json.dumps(
            {
                "prediction": prediction,
                "prediction_label_name": LABEL_NAME[prediction],
                "fraud_probability": round(probability, 6),
                "model_dir": args.model_dir,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

