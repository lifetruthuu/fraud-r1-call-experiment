from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def balanced_sample(df: pd.DataFrame, per_label: int, seed: int) -> pd.DataFrame:
    pieces = []
    for label, group in df.groupby("label", sort=True):
        n = min(per_label, len(group))
        pieces.append(group.sample(n=n, random_state=seed + int(label)))
    return pd.concat(pieces, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_jsonl(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_split(src: Path, dst: Path, per_label: int, seed: int) -> dict[str, Any]:
    df = pd.read_csv(src)
    sampled = balanced_sample(df, per_label, seed)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(dst, index=False)
    write_jsonl(dst.with_suffix(".jsonl"), sampled)
    return {
        "source": src.as_posix(),
        "path": dst.as_posix(),
        "rows": int(len(sampled)),
        "label_counts": sampled["label_name"].value_counts().sort_index().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tiny balanced smoke-test datasets from data/experiment.")
    parser.add_argument("--data-dir", default="data/experiment")
    parser.add_argument("--out-dir", default="data/smoke")
    parser.add_argument("--train-per-label", type=int, default=64)
    parser.add_argument("--valid-per-label", type=int, default=24)
    parser.add_argument("--test-per-label", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    out_dir = PROJECT_ROOT / args.out_dir
    supervised_out = out_dir / "supervised"
    robustness_out = out_dir / "robustness"

    manifest: list[dict[str, Any]] = []
    manifest.append(write_split(data_dir / "supervised/train.csv", supervised_out / "train.csv", args.train_per_label, args.seed))
    manifest.append(write_split(data_dir / "supervised/valid.csv", supervised_out / "valid.csv", args.valid_per_label, args.seed + 10))
    manifest.append(write_split(data_dir / "supervised/test_original.csv", supervised_out / "test_original.csv", args.test_per_label, args.seed + 20))

    for src in sorted((data_dir / "robustness").glob("test_*.csv")):
        manifest.append(write_split(src, robustness_out / src.name, args.test_per_label, args.seed + 30))

    metadata = {
        "purpose": "Tiny smoke-test data for server environment and pipeline checks. Not for final reporting.",
        "data_dir": data_dir.as_posix(),
        "out_dir": out_dir.as_posix(),
        "train_per_label": args.train_per_label,
        "valid_per_label": args.valid_per_label,
        "test_per_label": args.test_per_label,
        "seed": args.seed,
        "datasets": manifest,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(manifest).to_csv(out_dir / "manifest.csv", index=False)
    print(f"Saved smoke datasets to {out_dir}")
    print(pd.DataFrame(manifest)[["path", "rows", "label_counts"]].to_string(index=False))


if __name__ == "__main__":
    main()
