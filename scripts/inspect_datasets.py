from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "sample_id",
    "dataset_name",
    "split",
    "strategy",
    "is_rewritten",
    "label",
    "label_name",
    "fraud_type",
    "fraud_type_id",
    "risk_action",
    "risk_action_id",
    "auxiliary_label_source",
    "source",
    "text",
    "text_model",
    "text_chars",
    "text_model_chars",
]


def inspect_file(path: Path) -> dict[str, object]:
    df = pd.read_csv(path)
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return {
        "path": path.as_posix(),
        "rows": len(df),
        "label_counts": df["label_name"].value_counts().sort_index().to_dict(),
        "fraud_type_counts": df["fraud_type"].value_counts().sort_index().to_dict(),
        "risk_action_counts": df["risk_action"].value_counts().sort_index().to_dict(),
        "strategies": sorted(str(x) for x in df["strategy"].dropna().unique()),
        "empty_text": int((df["text_model"].fillna("").astype(str).str.len() == 0).sum()),
        "mean_text_chars": round(float(df["text_chars"].mean()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect standardized fraud-call datasets.")
    parser.add_argument("--data-dir", default="data/experiment")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    files = sorted((data_dir / "supervised").glob("*.csv")) + sorted((data_dir / "robustness").glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found under {data_dir}")
    rows = [inspect_file(path) for path in files]
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
