from __future__ import annotations

from typing import Iterable

import pandas as pd


def binary_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, float | int]:
    true = [int(x) for x in y_true]
    pred = [int(x) for x in y_pred]
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not true:
        raise ValueError("empty labels")

    tp = sum(1 for t, p in zip(true, pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(true, pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(true, pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(true, pred) if t == 1 and p == 0)

    accuracy = (tp + tn) / len(true)
    precision_1 = tp / (tp + fp) if (tp + fp) else 0.0
    recall_1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) else 0.0

    precision_0 = tn / (tn + fn) if (tn + fn) else 0.0
    recall_0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0) if (precision_0 + recall_0) else 0.0

    return {
        "n_samples": len(true),
        "accuracy": round(accuracy, 6),
        "precision_fraud": round(precision_1, 6),
        "recall_fraud": round(recall_1, 6),
        "f1_fraud": round(f1_1, 6),
        "precision_benign": round(precision_0, 6),
        "recall_benign": round(recall_0, 6),
        "f1_benign": round(f1_0, 6),
        "macro_precision": round((precision_1 + precision_0) / 2, 6),
        "macro_recall": round((recall_1 + recall_0) / 2, 6),
        "macro_f1": round((f1_1 + f1_0) / 2, 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def probability_summary(df: pd.DataFrame, label_column: str = "label") -> dict[str, float]:
    if "fraud_probability" not in df.columns:
        return {}
    result = {"mean_fraud_probability": round(float(df["fraud_probability"].mean()), 6)}
    pos = df.loc[df[label_column] == 1, "fraud_probability"]
    neg = df.loc[df[label_column] == 0, "fraud_probability"]
    result["mean_fraud_probability_positive"] = round(float(pos.mean()), 6) if len(pos) else 0.0
    result["mean_fraud_probability_negative"] = round(float(neg.mean()), 6) if len(neg) else 0.0
    return result


def robustness_comparison(
    original_predictions: pd.DataFrame,
    attack_predictions: pd.DataFrame,
    label_column: str = "label",
) -> dict[str, float | int]:
    required = {"sample_id", label_column, "prediction"}
    for name, df in [("original", original_predictions), ("attack", attack_predictions)]:
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{name} predictions missing columns: {missing}")

    original = original_predictions[["sample_id", label_column, "prediction"]].rename(
        columns={label_column: "label_original", "prediction": "prediction_original"}
    )
    attack = attack_predictions[["sample_id", label_column, "prediction"]].rename(
        columns={label_column: "label_attack", "prediction": "prediction_attack"}
    )
    merged = original.merge(attack, on="sample_id", how="inner")
    if len(merged) != len(original_predictions) or len(merged) != len(attack_predictions):
        raise ValueError("original and attack predictions are not aligned by sample_id")
    if not (merged["label_original"].astype(int) == merged["label_attack"].astype(int)).all():
        raise ValueError("original and attack labels differ for at least one sample_id")
    merged["label"] = merged["label_original"].astype(int)

    original_metrics = binary_metrics(merged["label"], merged["prediction_original"])
    attack_metrics = binary_metrics(merged["label"], merged["prediction_attack"])
    newly_wrong = (merged["prediction_original"] == merged["label"]) & (merged["prediction_attack"] != merged["label"])
    newly_right = (merged["prediction_original"] != merged["label"]) & (merged["prediction_attack"] == merged["label"])
    new_false_negatives = (merged["label"] == 1) & (merged["prediction_original"] == 1) & (merged["prediction_attack"] == 0)
    new_false_positives = (merged["label"] == 0) & (merged["prediction_original"] == 0) & (merged["prediction_attack"] == 1)

    return {
        "n_aligned_samples": int(len(merged)),
        "original_accuracy": original_metrics["accuracy"],
        "attack_accuracy": attack_metrics["accuracy"],
        "accuracy_delta": round(float(attack_metrics["accuracy"]) - float(original_metrics["accuracy"]), 6),
        "original_recall_fraud": original_metrics["recall_fraud"],
        "attack_recall_fraud": attack_metrics["recall_fraud"],
        "recall_fraud_delta": round(float(attack_metrics["recall_fraud"]) - float(original_metrics["recall_fraud"]), 6),
        "original_f1_fraud": original_metrics["f1_fraud"],
        "attack_f1_fraud": attack_metrics["f1_fraud"],
        "f1_fraud_delta": round(float(attack_metrics["f1_fraud"]) - float(original_metrics["f1_fraud"]), 6),
        "original_fp": original_metrics["fp"],
        "attack_fp": attack_metrics["fp"],
        "fp_delta": int(attack_metrics["fp"]) - int(original_metrics["fp"]),
        "original_fn": original_metrics["fn"],
        "attack_fn": attack_metrics["fn"],
        "fn_delta": int(attack_metrics["fn"]) - int(original_metrics["fn"]),
        "newly_wrong_after_attack": int(newly_wrong.sum()),
        "newly_correct_after_attack": int(newly_right.sum()),
        "new_false_negatives_after_attack": int(new_false_negatives.sum()),
        "new_false_positives_after_attack": int(new_false_positives.sum()),
    }

