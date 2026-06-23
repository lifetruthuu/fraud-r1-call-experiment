from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import load_json, save_json
from transformer_runtime import evaluate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Transformer on all robustness datasets.")
    parser.add_argument("--config", default="configs/macbert_base.json")
    parser.add_argument("--model-dir", default="outputs/macbert_base/best_model")
    parser.add_argument("--robustness-dir", default="data/experiment/robustness")
    parser.add_argument("--out-dir", default="outputs/macbert_base/robustness")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    config = load_json(args.config)
    robust_dir = Path(args.robustness_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for data_path in sorted(robust_dir.glob("test_*.csv")):
        strategy = data_path.stem.replace("test_", "")
        result = evaluate_dataset(
            model_dir=args.model_dir,
            data_path=data_path,
            out_predictions=out_dir / f"predictions_{strategy}.csv",
            config=config,
            device_name=args.device,
            batch_size=args.batch_size,
        )
        result["strategy"] = strategy
        rows.append(result)

    metrics = pd.DataFrame(rows).sort_values("strategy")
    original = metrics[metrics["strategy"] == "original"]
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
            metrics[f"delta_{col}"] = (metrics[col] - float(base[col])).round(6)
    metrics.to_csv(out_dir / "robustness_metrics.csv", index=False)
    save_json(out_dir / "robustness_summary.json", {"model_dir": args.model_dir, "rows": rows})
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
