from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_utils import save_json
from metrics import robustness_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare original-test and attack-test prediction files.")
    parser.add_argument("--original-predictions", required=True)
    parser.add_argument("--attack-predictions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args()

    original = pd.read_csv(args.original_predictions)
    attack = pd.read_csv(args.attack_predictions)
    comparison = robustness_comparison(original, attack, args.label_column)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "robustness_textfooler.json", comparison)
    pd.DataFrame([comparison]).to_csv(out_dir / "robustness_textfooler.csv", index=False, encoding="utf-8")
    print(pd.DataFrame([comparison]).to_string(index=False))


if __name__ == "__main__":
    main()

