from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import pandas as pd

from build_model_datasets import dataset_summary, standardize, write_jsonl
from common import compact_for_model, ensure_dir, normalize_dialogue, write_json
from generate_robustness_sets import STRATEGIES


TEXTFOOLER_STRATEGY = "textfooler_attack"
BENIGN_REPLAY_STRATEGY = "benign_replay"


def textfooler_lookup(processed_dir: Path) -> dict[str, str]:
    path = processed_dir / "positive_source_map.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {
        str(row["sample_id"]): normalize_dialogue(str(row["textfooler_text"]))
        for _, row in df.iterrows()
        if pd.notna(row.get("textfooler_text"))
    }


def rewrite_positive(row: pd.Series, strategy: str, source_map: dict[str, str]) -> str:
    if strategy == TEXTFOOLER_STRATEGY and str(row["sample_id"]) in source_map:
        return source_map[str(row["sample_id"])]
    fn: Callable[[str], str] = STRATEGIES.get(strategy, STRATEGIES["semantic_paraphrase"])
    return fn(str(row["text"]))


def build_balanced_augmented_train(train_df: pd.DataFrame, source_map: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    strategy_names = list(STRATEGIES.keys()) + [TEXTFOOLER_STRATEGY]
    fraud_df = train_df[train_df["label"].astype(int) == 1].reset_index(drop=True)
    benign_df = train_df[train_df["label"].astype(int) == 0].reset_index(drop=True)

    augmented_positive_rows = []
    examples = []
    for idx, row in fraud_df.iterrows():
        strategy = strategy_names[idx % len(strategy_names)]
        rewritten = rewrite_positive(row, strategy, source_map)
        sample_id = f"{row['sample_id']}__aug_{strategy}"
        augmented_positive_rows.append(
            {
                "sample_id": sample_id,
                "label": 1,
                "label_name": "fraud",
                "source": f"{row.get('source', '')}|train_augmentation",
                "strategy": strategy,
                "text": rewritten,
                "text_model": compact_for_model(rewritten),
            }
        )
        if len(examples) < 30:
            examples.append(
                {
                    "original_sample_id": row["sample_id"],
                    "augmented_sample_id": sample_id,
                    "strategy": strategy,
                    "original_text": row["text"],
                    "augmented_text": rewritten,
                }
            )

    benign_replay_rows = []
    for _, row in benign_df.iterrows():
        benign_replay_rows.append(
            {
                "sample_id": f"{row['sample_id']}__aug_{BENIGN_REPLAY_STRATEGY}",
                "label": 0,
                "label_name": "benign",
                "source": f"{row.get('source', '')}|benign_replay_balance",
                "strategy": BENIGN_REPLAY_STRATEGY,
                "text": row["text"],
                "text_model": row["text_model"],
            }
        )

    combined = pd.concat(
        [
            train_df[["sample_id", "label", "label_name", "source", "strategy", "text", "text_model"]],
            pd.DataFrame(augmented_positive_rows),
            pd.DataFrame(benign_replay_rows),
        ],
        ignore_index=True,
    )
    combined = combined.sort_values(["label", "sample_id"]).reset_index(drop=True)
    return combined, pd.DataFrame(examples)


def update_dataset_readme(data_dir: Path) -> None:
    readme = data_dir / "README.md"
    if not readme.exists():
        return
    content = readme.read_text(encoding="utf-8")
    marker = "\n## Optional Enhanced Training\n"
    content = content.split(marker)[0].rstrip()
    section = """## Optional Enhanced Training

- `supervised/train_augmented_balanced.csv` is for optional enhanced-training experiments only.
- It contains the original training split plus one deterministic Fraud-R1-Call rewrite for every fraud-positive training sample.
- Benign training samples are replayed once to keep the augmented training set balanced.
- It must not replace the main no-retraining robustness evaluation.
- `augmentation_manifest.json` records the generation policy and leakage guard.
"""
    readme.write_text(content + "\n\n" + section, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build optional Fraud-R1-Call augmented training data.")
    parser.add_argument("--data-dir", default="data/experiment")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    processed_dir = Path(args.processed_dir)
    supervised_dir = ensure_dir(data_dir / "supervised")
    train_path = supervised_dir / "train.csv"
    train_df = pd.read_csv(train_path)
    source_map = textfooler_lookup(processed_dir)

    raw_augmented, examples = build_balanced_augmented_train(train_df, source_map)
    augmented = standardize(
        raw_augmented,
        dataset_name="train_augmented_balanced",
        split="train",
        strategy="clean",
    )

    csv_path = supervised_dir / "train_augmented_balanced.csv"
    jsonl_path = supervised_dir / "train_augmented_balanced.jsonl"
    augmented.to_csv(csv_path, index=False)
    write_jsonl(jsonl_path, augmented)

    examples_path = data_dir / "augmentation_examples.csv"
    examples.to_csv(examples_path, index=False)

    manifest = {
        "purpose": "Optional enhanced-training experiment. Main robustness evaluation still uses fixed models without retraining.",
        "source_train": train_path.as_posix(),
        "output_csv": csv_path.as_posix(),
        "output_jsonl": jsonl_path.as_posix(),
        "examples": examples_path.as_posix(),
        "policy": {
            "positive_samples": "Each fraud training sample receives one deterministic Fraud-R1-Call rewrite, cycling through strategies.",
            "benign_samples": "Benign training samples are replayed once to keep the augmented training set balanced.",
            "test_leakage_guard": "Only the training split is used. Validation and test splits are not rewritten for augmented training.",
        },
        "strategies": list(STRATEGIES.keys()) + [TEXTFOOLER_STRATEGY, BENIGN_REPLAY_STRATEGY],
        "summary": dataset_summary(csv_path, augmented, role="augmented_train"),
    }
    write_json(data_dir / "augmentation_manifest.json", manifest)
    update_dataset_readme(data_dir)

    print(f"Saved augmented training data to {csv_path}")
    print(augmented.groupby(["label_name", "strategy"]).size().reset_index(name="count").to_string(index=False))


if __name__ == "__main__":
    main()
