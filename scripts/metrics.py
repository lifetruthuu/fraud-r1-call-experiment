from __future__ import annotations

from typing import Iterable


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
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    precision_0 = tn / (tn + fn) if (tn + fn) else 0.0
    recall_0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0) if (precision_0 + recall_0) else 0.0

    return {
        "n_samples": len(true),
        "accuracy": round(accuracy, 6),
        "precision_fraud": round(precision, 6),
        "recall_fraud": round(recall, 6),
        "f1_fraud": round(f1, 6),
        "macro_precision": round((precision + precision_0) / 2, 6),
        "macro_recall": round((recall + recall_0) / 2, 6),
        "macro_f1": round((f1 + f1_0) / 2, 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
