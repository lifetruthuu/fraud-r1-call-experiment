from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import read_dataset
from multitask_transformer_runtime import load_multitask_transformer, predict_dataframe
from transformer_runtime import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the ELCF-inspired multi-task Transformer.")
    parser.add_argument("--model-dir", default="outputs/macbert_multitask_elcf/best_model")
    parser.add_argument("--text", help="Single dialogue text to classify.")
    parser.add_argument("--input-csv", help="CSV with sample_id and text/text_model columns.")
    parser.add_argument("--output-csv", default="outputs/macbert_multitask_elcf/predictions.csv")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not args.text and not args.input_csv:
        raise SystemExit("Provide --text or --input-csv")

    device = resolve_device(args.device)
    model, tokenizer, config, label_maps = load_multitask_transformer(args.model_dir, device)
    text_column = config.get("text_column", "text_model")
    if args.text:
        df = pd.DataFrame(
            [
                {
                    "sample_id": "manual_0001",
                    text_column: args.text,
                    "label": 0,
                    "label_name": "unknown",
                    "fraud_type_id": 0,
                    "risk_action_id": 0,
                    "source": "manual_input",
                }
            ]
        )
    else:
        df = read_dataset(args.input_csv, text_column=text_column, label_column=config.get("label_column", "label"))

    pred_df = predict_dataframe(model, tokenizer, df, config, label_maps, device)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output, index=False)
    cols = [
        c
        for c in [
            "sample_id",
            "prediction",
            "prediction_label_name",
            "fraud_probability",
            "fraud_type_prediction",
            "risk_action_prediction",
        ]
        if c in pred_df.columns
    ]
    print(pred_df[cols].to_string(index=False))
    print(f"Saved predictions to {output}")


if __name__ == "__main__":
    main()
