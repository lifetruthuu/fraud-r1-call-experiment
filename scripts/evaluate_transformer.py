from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import load_json, save_json
from metrics import robustness_comparison
from transformer_runtime import evaluate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Transformer on fraud-call data.")
    parser.add_argument("--config", default="configs/macbert_binary.json")
    parser.add_argument("--model-dir", default="outputs/macbert_binary/best_model")
    parser.add_argument("--data", default="data/experiment/supervised/test_original.csv")
    parser.add_argument("--out-dir", default="outputs/macbert_binary/eval_original")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--attack-data")
    args = parser.parse_args()

    config = load_json(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_dataset(
        model_dir=args.model_dir,
        data_path=args.data,
        out_predictions=out_dir / "predictions.csv",
        config=config,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    save_json(out_dir / "metrics.json", result)
    pd.DataFrame([result]).to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")
    if args.attack_data:
        attack_result = evaluate_dataset(
            model_dir=args.model_dir,
            data_path=args.attack_data,
            out_predictions=out_dir / "attack_predictions.csv",
            config=config,
            device_name=args.device,
            batch_size=args.batch_size,
        )
        original_predictions = pd.read_csv(out_dir / "predictions.csv")
        attack_predictions = pd.read_csv(out_dir / "attack_predictions.csv")
        comparison = robustness_comparison(original_predictions, attack_predictions, config.get("label_column", "label"))
        save_json(out_dir / "attack_metrics.json", attack_result)
        save_json(out_dir / "robustness_textfooler.json", comparison)
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    main()

