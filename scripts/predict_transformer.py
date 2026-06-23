from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import load_json, read_dataset
from transformer_runtime import load_transformer, predict_dataframe, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a fine-tuned Transformer fraud-call classifier.")
    parser.add_argument("--config", default="configs/macbert_base.json")
    parser.add_argument("--model-dir", default="outputs/macbert_base/best_model")
    parser.add_argument("--text", help="Single dialogue text to classify.")
    parser.add_argument("--input-csv", help="CSV with sample_id and text/text_model columns.")
    parser.add_argument("--output-csv", default="outputs/macbert_base/predictions.csv")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not args.text and not args.input_csv:
        raise SystemExit("Provide --text or --input-csv")

    config = load_json(args.config)
    device = resolve_device(args.device)
    model, tokenizer = load_transformer(args.model_dir, device)
    text_column = config.get("text_column", "text_model")
    if args.text:
        df = pd.DataFrame(
            [
                {
                    "sample_id": "manual_0001",
                    text_column: args.text,
                    "label": 0,
                    "label_name": "unknown",
                    "source": "manual_input",
                }
            ]
        )
    else:
        df = read_dataset(args.input_csv, text_column=text_column, label_column=config.get("label_column", "label"))

    pred_df = predict_dataframe(model, tokenizer, df, config, device)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output, index=False)
    cols = [c for c in ["sample_id", "prediction", "prediction_label_name", "fraud_probability"] if c in pred_df.columns]
    print(pred_df[cols].to_string(index=False))
    print(f"Saved predictions to {output}")


if __name__ == "__main__":
    main()
