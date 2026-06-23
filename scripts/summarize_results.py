from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def collect_original_metrics(root: Path) -> pd.DataFrame:
    specs = [
        ("macbert_base", root / "outputs/macbert_base/eval_original/metrics.csv"),
        ("macbert_augmented", root / "outputs/macbert_augmented/eval_original/metrics.csv"),
        ("macbert_multitask_elcf", root / "outputs/macbert_multitask_elcf/eval_original/metrics.csv"),
        ("macbert_multitask_elcf_augmented", root / "outputs/macbert_multitask_elcf_augmented/eval_original/metrics.csv"),
        ("textcnn_char", root / "outputs/textcnn_char/eval_original/metrics.csv"),
        ("textcnn_augmented", root / "outputs/textcnn_augmented/eval_original/metrics.csv"),
        ("tfidf_baseline", root / "outputs/tfidf_baseline/metrics.csv"),
    ]
    rows = []
    for model_name, path in specs:
        df = read_optional_csv(path)
        if df is None:
            continue
        if model_name == "tfidf_baseline" and "split" in df.columns:
            df = df[df["split"] == "test_original"]
        for row in df.to_dict(orient="records"):
            row["model_name"] = model_name
            row["source_file"] = path.as_posix()
            rows.append(row)
    return pd.DataFrame(rows)


def collect_robustness_metrics(root: Path) -> pd.DataFrame:
    specs = [
        ("macbert_base", root / "outputs/macbert_base/robustness/robustness_metrics.csv"),
        ("macbert_augmented", root / "outputs/macbert_augmented/robustness/robustness_metrics.csv"),
        ("macbert_multitask_elcf", root / "outputs/macbert_multitask_elcf/robustness/robustness_metrics.csv"),
        ("macbert_multitask_elcf_augmented", root / "outputs/macbert_multitask_elcf_augmented/robustness/robustness_metrics.csv"),
        ("textcnn_char", root / "outputs/textcnn_char/robustness/robustness_metrics.csv"),
        ("textcnn_augmented", root / "outputs/textcnn_augmented/robustness/robustness_metrics.csv"),
        ("tfidf_baseline", root / "outputs/tfidf_baseline/robustness/robustness_metrics.csv"),
    ]
    rows = []
    for model_name, path in specs:
        df = read_optional_csv(path)
        if df is None:
            continue
        df = df.copy()
        df["model_name"] = model_name
        df["source_file"] = path.as_posix()
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize model comparison results after server experiments.")
    parser.add_argument("--out-dir", default="outputs/summary")
    args = parser.parse_args()

    root = Path(".")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    original = collect_original_metrics(root)
    robustness = collect_robustness_metrics(root)
    if not original.empty:
        original.to_csv(out_dir / "original_test_summary.csv", index=False)
        print("Original test summary:")
        keep = [c for c in ["model_name", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "fp", "fn"] if c in original.columns]
        print(original[keep].to_string(index=False))
    else:
        print("No original-test metrics found yet.")

    if not robustness.empty:
        robustness.to_csv(out_dir / "robustness_summary.csv", index=False)
        print("\nRobustness summary:")
        keep = [
            c
            for c in [
                "model_name",
                "strategy",
                "accuracy",
                "precision_fraud",
                "recall_fraud",
                "f1_fraud",
                "delta_f1_fraud",
                "fn",
                "fp",
            ]
            if c in robustness.columns
        ]
        print(robustness[keep].to_string(index=False))
    else:
        print("No robustness metrics found yet.")


if __name__ == "__main__":
    main()
