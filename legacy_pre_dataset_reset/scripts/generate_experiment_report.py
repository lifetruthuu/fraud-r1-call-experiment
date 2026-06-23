from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FAMILIES = {
    "macbert_base": ("MacBERT", "base"),
    "macbert_augmented": ("MacBERT", "augmented"),
    "macbert_multitask_elcf": ("MacBERT+ELCF-inspired", "base"),
    "macbert_multitask_elcf_augmented": ("MacBERT+ELCF-inspired", "augmented"),
    "textcnn_char": ("TextCNN", "base"),
    "textcnn_augmented": ("TextCNN", "augmented"),
    "tfidf_baseline": ("TF-IDF", "baseline"),
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 30) -> str:
    if df.empty:
        return "_No data available yet._"
    keep = [col for col in columns if col in df.columns]
    if not keep:
        return "_No matching columns available._"
    view = df[keep].head(max_rows).copy()
    return view.to_markdown(index=False)


def add_model_family(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "model_name" not in df.columns:
        return df
    out = df.copy()
    out["model_family"] = out["model_name"].map(lambda x: MODEL_FAMILIES.get(str(x), (str(x), ""))[0])
    out["training_variant"] = out["model_name"].map(lambda x: MODEL_FAMILIES.get(str(x), ("", ""))[1])
    return out


def build_enhanced_comparison(original: pd.DataFrame, robustness: pd.DataFrame) -> pd.DataFrame:
    if original.empty and robustness.empty:
        return pd.DataFrame()
    if not original.empty and "model_name" not in original.columns:
        return pd.DataFrame()
    if not robustness.empty and "model_name" not in robustness.columns:
        return pd.DataFrame()
    pairs = [
        ("macbert_base", "macbert_augmented"),
        ("textcnn_char", "textcnn_augmented"),
        ("macbert_multitask_elcf", "macbert_multitask_elcf_augmented"),
    ]
    rows: list[dict[str, Any]] = []
    for base_name, aug_name in pairs:
        base_orig = original[original["model_name"] == base_name]
        aug_orig = original[original["model_name"] == aug_name]
        if not base_orig.empty and not aug_orig.empty:
            rows.append(
                {
                    "comparison": f"{aug_name} vs {base_name}",
                    "metric_scope": "original_test",
                    "base_f1_fraud": float(base_orig.iloc[0].get("f1_fraud", 0.0)),
                    "augmented_f1_fraud": float(aug_orig.iloc[0].get("f1_fraud", 0.0)),
                    "delta_f1_fraud": round(float(aug_orig.iloc[0].get("f1_fraud", 0.0)) - float(base_orig.iloc[0].get("f1_fraud", 0.0)), 6),
                    "base_recall_fraud": float(base_orig.iloc[0].get("recall_fraud", 0.0)),
                    "augmented_recall_fraud": float(aug_orig.iloc[0].get("recall_fraud", 0.0)),
                    "delta_recall_fraud": round(
                        float(aug_orig.iloc[0].get("recall_fraud", 0.0)) - float(base_orig.iloc[0].get("recall_fraud", 0.0)),
                        6,
                    ),
                }
            )

        if robustness.empty or "strategy" not in robustness.columns:
            continue
        for strategy in sorted(set(robustness["strategy"])):
            base_row = robustness[(robustness["model_name"] == base_name) & (robustness["strategy"] == strategy)]
            aug_row = robustness[(robustness["model_name"] == aug_name) & (robustness["strategy"] == strategy)]
            if base_row.empty or aug_row.empty:
                continue
            base = base_row.iloc[0]
            aug = aug_row.iloc[0]
            rows.append(
                {
                    "comparison": f"{aug_name} vs {base_name}",
                    "metric_scope": f"robustness:{strategy}",
                    "base_f1_fraud": float(base.get("f1_fraud", 0.0)),
                    "augmented_f1_fraud": float(aug.get("f1_fraud", 0.0)),
                    "delta_f1_fraud": round(float(aug.get("f1_fraud", 0.0)) - float(base.get("f1_fraud", 0.0)), 6),
                    "base_recall_fraud": float(base.get("recall_fraud", 0.0)),
                    "augmented_recall_fraud": float(aug.get("recall_fraud", 0.0)),
                    "delta_recall_fraud": round(float(aug.get("recall_fraud", 0.0)) - float(base.get("recall_fraud", 0.0)), 6),
                }
            )
    return pd.DataFrame(rows)


def build_robustness_drop_summary(robustness: pd.DataFrame) -> pd.DataFrame:
    if robustness.empty or "model_name" not in robustness.columns or "strategy" not in robustness.columns:
        return pd.DataFrame()
    rows = []
    for model_name, group in robustness.groupby("model_name", sort=True):
        original = group[group["strategy"] == "original"]
        if original.empty:
            continue
        candidates = group[group["strategy"] != "original"].copy()
        if candidates.empty:
            continue
        if "delta_f1_fraud" not in candidates.columns:
            base_f1 = float(original.iloc[0].get("f1_fraud", 0.0))
            candidates["delta_f1_fraud"] = candidates["f1_fraud"].astype(float) - base_f1
        worst = candidates.sort_values("delta_f1_fraud").iloc[0]
        rows.append(
            {
                "model_name": model_name,
                "original_f1_fraud": float(original.iloc[0].get("f1_fraud", 0.0)),
                "worst_strategy": worst.get("strategy", ""),
                "worst_strategy_f1_fraud": float(worst.get("f1_fraud", 0.0)),
                "worst_delta_f1_fraud": float(worst.get("delta_f1_fraud", 0.0)),
                "worst_fn": int(worst.get("fn", 0)),
            }
        )
    return pd.DataFrame(rows)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def render_report(
    original: pd.DataFrame,
    robustness: pd.DataFrame,
    fraud_focus: pd.DataFrame,
    error_summary: pd.DataFrame,
    enhanced: pd.DataFrame,
    drops: pd.DataFrame,
    seed_original: pd.DataFrame,
    seed_robustness: pd.DataFrame,
    out_dir: Path,
) -> str:
    original = add_model_family(original)
    robustness = add_model_family(robustness)
    augmentation = load_json(PROJECT_ROOT / "data/experiment/augmentation_manifest.json")

    lines = [
        "# Fraud-R1-Call Experiment Report",
        "",
        "## Scope",
        "",
        "This report is generated from server experiment artifacts. The main robustness setting trains on the original training split, then evaluates fixed models on original and Fraud-R1-Call rewritten test sets without retraining.",
        "",
        "Because the provided raw workbook contains fraud calls but no real benign-call negatives, benign samples in this repository are weakly generated counterfactual/template samples. Therefore, the main experimental focus should be fraud-call recall, missed-fraud count, and fraud-probability change on rewritten fraud samples. Full binary metrics are retained as auxiliary sanity-check results, not as production-level classification evidence.",
        "",
        "Optional enhanced-training and ELCF-inspired multi-task results are auxiliary comparisons and must not replace the main no-retraining robustness test.",
        "",
        "## Data",
        "",
        f"- Supervised train: `data/experiment/supervised/train.csv`",
        f"- Original test: `data/experiment/supervised/test_original.csv`",
        f"- Robustness tests: `data/experiment/robustness/test_*.csv`",
        f"- Optional enhanced train: `{augmentation.get('output_csv', 'data/experiment/supervised/train_augmented_balanced.csv')}`",
        "",
        "## Fraud-Recall Focus",
        "",
        markdown_table(
            fraud_focus.sort_values(["model_name", "strategy"]) if not fraud_focus.empty else fraud_focus,
            [
                "model_name",
                "strategy",
                "n_fraud",
                "detected_fraud",
                "missed_fraud",
                "fraud_recall",
                "delta_fraud_recall",
                "delta_missed_fraud",
                "mean_fraud_probability_on_fraud",
                "delta_mean_fraud_probability_on_fraud",
            ],
            max_rows=80,
        ),
        "",
        "## Original Test Metrics",
        "",
        markdown_table(
            original.sort_values("f1_fraud", ascending=False) if "f1_fraud" in original.columns else original,
            ["model_name", "model_family", "training_variant", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "fp", "fn"],
        ),
        "",
        "## Robustness Metrics",
        "",
        markdown_table(
            robustness.sort_values(["model_name", "strategy"]) if not robustness.empty else robustness,
            ["model_name", "strategy", "accuracy", "precision_fraud", "recall_fraud", "f1_fraud", "delta_f1_fraud", "fn", "fp"],
            max_rows=80,
        ),
        "",
        "## Worst Robustness Drops",
        "",
        markdown_table(drops.sort_values("worst_delta_f1_fraud") if not drops.empty else drops, ["model_name", "original_f1_fraud", "worst_strategy", "worst_strategy_f1_fraud", "worst_delta_f1_fraud", "worst_fn"]),
        "",
        "## Enhanced Training Comparison",
        "",
        markdown_table(
            enhanced.sort_values(["comparison", "metric_scope"]) if not enhanced.empty else enhanced,
            ["comparison", "metric_scope", "base_f1_fraud", "augmented_f1_fraud", "delta_f1_fraud", "base_recall_fraud", "augmented_recall_fraud", "delta_recall_fraud"],
            max_rows=80,
        ),
        "",
        "## Multi-Seed Summary",
        "",
        "Original-test mean/std:",
        "",
        markdown_table(
            seed_original.sort_values("f1_fraud_mean", ascending=False) if not seed_original.empty and "f1_fraud_mean" in seed_original.columns else seed_original,
            ["model_name", "n_seeds", "accuracy_mean", "accuracy_std", "recall_fraud_mean", "recall_fraud_std", "f1_fraud_mean", "f1_fraud_std"],
            max_rows=40,
        ),
        "",
        "Robustness mean/std:",
        "",
        markdown_table(
            seed_robustness.sort_values(["model_name", "strategy"]) if not seed_robustness.empty else seed_robustness,
            ["model_name", "strategy", "n_seeds", "f1_fraud_mean", "f1_fraud_std", "delta_f1_fraud_mean", "delta_f1_fraud_std", "fn_mean", "fn_std"],
            max_rows=100,
        ),
        "",
        "## Error Analysis Summary",
        "",
        markdown_table(
            error_summary.sort_values(["model_name", "strategy"]) if not error_summary.empty else error_summary,
            ["model_name", "strategy", "n_samples", "n_errors", "n_false_negative", "n_false_positive", "false_negative_rate_on_fraud"],
            max_rows=80,
        ),
        "",
        "## Interpretation Checklist",
        "",
        "- Treat fraud recall, missed-fraud count, and fraud-probability change as the primary evidence because real benign negatives are unavailable.",
        "- Check whether Fraud-R1-Call strategies reduce fraud recall, lower fraud probability, or increase false negatives.",
        "- Treat `false_negative_samples.csv` as the primary source for missed-fraud case analysis.",
        "- If enhanced-training results exist, compare them against the corresponding base model, not against TF-IDF only.",
        "- State explicitly that ELCF-inspired auxiliary labels are weak keyword labels, not human multi-label annotations.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Markdown experiment report from completed server outputs.")
    parser.add_argument("--summary-dir", default="outputs/summary")
    parser.add_argument("--error-dir", default="outputs/error_analysis")
    parser.add_argument("--out-dir", default="outputs/report")
    args = parser.parse_args()

    summary_dir = PROJECT_ROOT / args.summary_dir
    error_dir = PROJECT_ROOT / args.error_dir
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    original = read_csv(summary_dir / "original_test_summary.csv")
    robustness = read_csv(summary_dir / "robustness_summary.csv")
    fraud_focus = read_csv(summary_dir / "fraud_recall_focus.csv")
    error_summary = read_csv(error_dir / "error_summary.csv")
    seed_original = read_csv(PROJECT_ROOT / "outputs/seed_sweep/summary/original_mean_std.csv")
    seed_robustness = read_csv(PROJECT_ROOT / "outputs/seed_sweep/summary/robustness_mean_std.csv")
    enhanced = build_enhanced_comparison(original, robustness)
    drops = build_robustness_drop_summary(robustness)

    if not enhanced.empty:
        enhanced.to_csv(out_dir / "enhanced_training_comparison.csv", index=False)
    if not drops.empty:
        drops.to_csv(out_dir / "robustness_drop_summary.csv", index=False)

    report = render_report(original, robustness, fraud_focus, error_summary, enhanced, drops, seed_original, seed_robustness, out_dir)
    report_path = out_dir / "experiment_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved experiment report to {report_path}")
    if original.empty or robustness.empty:
        print("Report generated with missing metrics. Run training/evaluation first for complete tables.")


if __name__ == "__main__":
    main()
