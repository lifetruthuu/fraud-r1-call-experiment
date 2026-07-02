from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from data_utils import LABEL_NAME, save_json, set_seed, write_jsonl


TEXT_COLUMN = "specific_dialogue_content"
LABEL_COLUMN = "is_fraud"
ATTACK_ORIGINAL_COLUMN = "原始的通话记录"
ATTACK_TEXT_COLUMN = "textfooler攻击后的通话记录"
SPECIAL_MISSING = "__missing__"
SPECIAL_UNKNOWN = "__unknown__"
SPECIAL_NON_FRAUD = "__non_fraud__"


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^\s*音频内容：\s*", "", text)
    text = re.sub(r"\s*\*+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_binary_label(value: Any) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "是", "诈骗", "fraud"}:
        return 1
    if text in {"false", "0", "no", "n", "否", "非诈骗", "benign"}:
        return 0
    return None


def standardize_source(raw: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_label = 0
    invalid_label = 0
    empty_text = 0
    for idx, row in raw.iterrows():
        label = parse_binary_label(row.get(LABEL_COLUMN))
        if label is None:
            if pd.isna(row.get(LABEL_COLUMN)):
                missing_label += 1
            else:
                invalid_label += 1
            continue
        text_original = "" if pd.isna(row.get(TEXT_COLUMN)) else str(row.get(TEXT_COLUMN))
        text_model = clean_text(text_original)
        if not text_model:
            empty_text += 1
            continue
        source_row_id = int(idx)
        rows.append(
            {
                "sample_id": f"{split_name}_{source_row_id:06d}",
                "source_split": split_name,
                "source_row_id": source_row_id,
                "text_original": text_original,
                "text_model": text_model,
                "label": label,
                "label_name": LABEL_NAME[label],
                "interaction_strategy": clean_metadata(row.get("interaction_strategy")),
                "call_type": clean_metadata(row.get("call_type")),
                "fraud_type": clean_metadata(row.get("fraud_type")),
            }
        )
    out = pd.DataFrame(rows)
    audit = {
        "raw_rows": int(len(raw)),
        "kept_rows": int(len(out)),
        "filtered_rows": int(len(raw) - len(out)),
        "missing_label_rows": int(missing_label),
        "invalid_label_rows": int(invalid_label),
        "empty_text_rows": int(empty_text),
        "label_distribution": label_distribution(out),
    }
    return out, audit


def clean_metadata(value: Any) -> str:
    if pd.isna(value):
        return SPECIAL_MISSING
    text = str(value).strip()
    return text if text else SPECIAL_MISSING


def normalize_for_alignment(value: Any) -> str:
    return re.sub(r"\s+", "", clean_text(value))


def label_distribution(df: pd.DataFrame) -> dict[str, int]:
    if df.empty or "label" not in df.columns:
        return {}
    counts = df["label"].astype(int).value_counts().to_dict()
    return {LABEL_NAME[int(k)]: int(v) for k, v in sorted(counts.items())}


def build_category_map(values: pd.Series) -> dict[str, int]:
    categories = sorted(str(v) for v in values.dropna().unique())
    ordered = [SPECIAL_MISSING, SPECIAL_UNKNOWN]
    for value in categories:
        if value not in ordered:
            ordered.append(value)
    return {value: idx for idx, value in enumerate(ordered)}


def prepare_auxiliary_maps(train_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    fraud_aux = train_df.apply(fraud_type_aux_value, axis=1)
    return {
        "fraud_type": build_category_map(fraud_aux),
        "interaction_strategy": build_category_map(train_df["interaction_strategy"]),
        "call_type": build_category_map(train_df["call_type"]),
    }


def fraud_type_aux_value(row: pd.Series) -> str:
    if int(row["label"]) == 0:
        return SPECIAL_NON_FRAUD
    value = clean_metadata(row.get("fraud_type"))
    return value if value != SPECIAL_MISSING else SPECIAL_MISSING


def apply_auxiliary_ids(df: pd.DataFrame, label_maps: dict[str, dict[str, int]]) -> pd.DataFrame:
    out = df.copy()
    out["fraud_type_aux"] = out.apply(fraud_type_aux_value, axis=1)
    out["interaction_strategy_aux"] = out["interaction_strategy"].map(lambda x: x if x else SPECIAL_MISSING)
    out["call_type_aux"] = out["call_type"].map(lambda x: x if x else SPECIAL_MISSING)
    for task, source_col in [
        ("fraud_type", "fraud_type_aux"),
        ("interaction_strategy", "interaction_strategy_aux"),
        ("call_type", "call_type_aux"),
    ]:
        mapping = label_maps[task]
        out[f"{task}_id"] = out[source_col].map(lambda x: mapping.get(str(x), mapping[SPECIAL_UNKNOWN])).astype(int)
    return out


def write_frame(df: pd.DataFrame, csv_path: Path, jsonl_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    write_jsonl(jsonl_path, df.to_dict(orient="records"))


def load_attack_frame(path: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    if not xls.sheet_names:
        raise ValueError(f"{path} has no sheets")
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0])
    missing = sorted({ATTACK_ORIGINAL_COLUMN, ATTACK_TEXT_COLUMN} - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build formal experiment data from course-provided dataset/.")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="data/experiment")
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    train_path = dataset_dir / "训练集结果.csv"
    test_path = dataset_dir / "测试集结果.csv"
    attack_path = dataset_dir / "TextFooler攻击后新的欺诈通话数据.xlsx"

    raw_train = pd.read_csv(train_path)
    raw_test = pd.read_csv(test_path)
    raw_attack = load_attack_frame(attack_path)
    if len(raw_attack) != len(raw_test):
        raise ValueError(f"TextFooler rows ({len(raw_attack)}) do not match test rows ({len(raw_test)})")

    train_all, train_audit = standardize_source(raw_train, "train")
    test_all, test_audit = standardize_source(raw_test, "test")
    label_maps = prepare_auxiliary_maps(train_all)
    train_all = apply_auxiliary_ids(train_all, label_maps)
    test_all = apply_auxiliary_ids(test_all, label_maps)

    train_df, valid_df = train_test_split(
        train_all,
        test_size=args.valid_ratio,
        random_state=args.seed,
        stratify=train_all["label"],
    )
    train_df = train_df.sort_values("source_row_id").reset_index(drop=True)
    valid_df = valid_df.sort_values("source_row_id").reset_index(drop=True)
    test_df = test_all.sort_values("source_row_id").reset_index(drop=True)

    attack_rows = []
    alignment_mismatches: list[dict[str, Any]] = []
    exact_alignment = 0
    for _, row in test_df.iterrows():
        source_row_id = int(row["source_row_id"])
        attack_row = raw_attack.iloc[source_row_id]
        normalized_attack_original = normalize_for_alignment(attack_row[ATTACK_ORIGINAL_COLUMN])
        normalized_test_original = normalize_for_alignment(raw_test.iloc[source_row_id][TEXT_COLUMN])
        if normalized_attack_original == normalized_test_original:
            exact_alignment += 1
        else:
            alignment_mismatches.append(
                {
                    "sample_id": row["sample_id"],
                    "source_row_id": source_row_id,
                    "test_text_prefix": clean_text(raw_test.iloc[source_row_id][TEXT_COLUMN])[:200],
                    "attack_original_text_prefix": clean_text(attack_row[ATTACK_ORIGINAL_COLUMN])[:200],
                }
            )
        attack_item = row.to_dict()
        attack_item["source_split"] = "textfooler_attack"
        attack_item["text_original"] = str(attack_row[ATTACK_TEXT_COLUMN])
        attack_item["text_model"] = clean_text(attack_row[ATTACK_TEXT_COLUMN])
        attack_item["attack_source_sample_id"] = row["sample_id"]
        attack_rows.append(attack_item)
    attack_df = pd.DataFrame(attack_rows)
    attack_empty = int((attack_df["text_model"].str.len() == 0).sum())
    if attack_empty:
        attack_df = attack_df.loc[attack_df["text_model"].str.len() > 0].reset_index(drop=True)

    supervised_dir = output_dir / "supervised"
    robustness_dir = output_dir / "robustness"
    write_frame(train_df, supervised_dir / "train.csv", supervised_dir / "train.jsonl")
    write_frame(valid_df, supervised_dir / "valid.csv", supervised_dir / "valid.jsonl")
    write_frame(test_df, supervised_dir / "test_original.csv", supervised_dir / "test_original.jsonl")
    write_frame(attack_df, robustness_dir / "test_textfooler_attack.csv", robustness_dir / "test_textfooler_attack.jsonl")
    if alignment_mismatches:
        pd.DataFrame(alignment_mismatches).to_csv(output_dir / "textfooler_alignment_mismatches.csv", index=False, encoding="utf-8")

    save_json(output_dir / "label_map.json", {"benign": 0, "fraud": 1})
    save_json(output_dir / "auxiliary_label_map.json", label_maps)
    audit = {
        "dataset_dir": dataset_dir.as_posix(),
        "output_dir": output_dir.as_posix(),
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "filter_rules": [
            "Rows with missing or unparsable is_fraud are excluded from supervised training and metrics.",
            "Rows with empty specific_dialogue_content after cleaning are excluded.",
            "TextFooler attack rows are aligned to the official test set by original row index.",
        ],
        "source_files": {
            "train": train_path.as_posix(),
            "test": test_path.as_posix(),
            "textfooler_attack": attack_path.as_posix(),
        },
        "train_source_audit": train_audit,
        "test_source_audit": test_audit,
        "split_rows": {
            "train": int(len(train_df)),
            "valid": int(len(valid_df)),
            "test_original": int(len(test_df)),
            "test_textfooler_attack": int(len(attack_df)),
        },
        "split_label_distribution": {
            "train": label_distribution(train_df),
            "valid": label_distribution(valid_df),
            "test_original": label_distribution(test_df),
            "test_textfooler_attack": label_distribution(attack_df),
        },
        "textfooler_alignment": {
            "attack_rows": int(len(raw_attack)),
            "official_test_rows": int(len(raw_test)),
            "labeled_test_rows": int(len(test_df)),
            "exact_original_text_matches_after_cleaning": int(exact_alignment),
            "labeled_original_text_mismatches_after_cleaning": int(len(alignment_mismatches)),
            "unlabeled_test_rows_not_used_for_attack_metrics": int(len(raw_test) - len(test_df)),
            "attack_rows_filtered_empty_text": attack_empty,
        },
        "auxiliary_label_maps": label_maps,
    }
    save_json(output_dir / "audit_summary.json", audit)

    manifest_rows = [
        {"split": "train", "path": (supervised_dir / "train.csv").as_posix(), "rows": len(train_df), "role": "supervised_train"},
        {"split": "valid", "path": (supervised_dir / "valid.csv").as_posix(), "rows": len(valid_df), "role": "supervised_validation"},
        {
            "split": "test_original",
            "path": (supervised_dir / "test_original.csv").as_posix(),
            "rows": len(test_df),
            "role": "formal_test",
        },
        {
            "split": "test_textfooler_attack",
            "path": (robustness_dir / "test_textfooler_attack.csv").as_posix(),
            "rows": len(attack_df),
            "role": "formal_robustness_test",
        },
    ]
    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False, encoding="utf-8")
    save_json(output_dir / "manifest.json", {"files": manifest_rows})
    print(pd.DataFrame(manifest_rows).to_string(index=False))
    print(f"Saved audit to {output_dir / 'audit_summary.json'}")


if __name__ == "__main__":
    main()

