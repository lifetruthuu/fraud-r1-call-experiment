from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import save_json
from multitask_transformer_runtime import evaluate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an ELCF-inspired multi-task Transformer on one dataset.")
    parser.add_argument("--model-dir", default="outputs/macbert_multitask_elcf/best_model")
    parser.add_argument("--data", default="data/experiment/supervised/test_original.csv")
    parser.add_argument("--out-dir", default="outputs/macbert_multitask_elcf/eval_original")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_dataset(
        model_dir=args.model_dir,
        data_path=args.data,
        out_predictions=out_dir / "predictions.csv",
        device_name=args.device,
        batch_size=args.batch_size,
    )
    save_json(out_dir / "metrics.json", result)
    pd.DataFrame([result]).to_csv(out_dir / "metrics.csv", index=False)
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    main()
