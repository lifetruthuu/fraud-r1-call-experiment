from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_utils import read_dataset
from metrics import binary_metrics
from transformer_data import TransformerTextDataset


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_transformer(model_dir: str | Path, device: torch.device):
    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict_dataframe(
    model,
    tokenizer,
    df: pd.DataFrame,
    config: dict[str, Any],
    device: torch.device,
    batch_size: int | None = None,
) -> pd.DataFrame:
    dataset = TransformerTextDataset(
        df,
        tokenizer=tokenizer,
        max_length=int(config["max_length"]),
        text_column=config.get("text_column", "text_model"),
        label_column=config.get("label_column", "label"),
    )
    loader = DataLoader(dataset, batch_size=batch_size or int(config["batch_size"]), shuffle=False)
    probabilities: list[float] = []
    predictions: list[int] = []
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        probabilities.extend(float(p) for p in probs)
        predictions.extend(1 if p >= 0.5 else 0 for p in probs)

    out = df.copy()
    out["prediction"] = predictions
    out["fraud_probability"] = probabilities
    out["prediction_label_name"] = out["prediction"].map({0: "benign", 1: "fraud"})
    return out


def evaluate_dataset(
    model_dir: str | Path,
    data_path: str | Path,
    out_predictions: str | Path,
    config: dict[str, Any],
    device_name: str = "auto",
    batch_size: int | None = None,
) -> dict[str, Any]:
    device = resolve_device(device_name)
    model, tokenizer = load_transformer(model_dir, device)
    df = read_dataset(data_path, config.get("text_column", "text_model"), config.get("label_column", "label"))
    pred_df = predict_dataframe(model, tokenizer, df, config, device, batch_size=batch_size)
    out_predictions = Path(out_predictions)
    out_predictions.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_predictions, index=False)

    label_column = config.get("label_column", "label")
    result = binary_metrics(pred_df[label_column], pred_df["prediction"])
    result.update(
        {
            "data_path": str(data_path),
            "predictions_path": out_predictions.as_posix(),
            "mean_fraud_probability": round(float(pred_df["fraud_probability"].mean()), 6),
            "mean_fraud_probability_positive": round(
                float(pred_df.loc[pred_df[label_column] == 1, "fraud_probability"].mean()), 6
            ),
            "mean_fraud_probability_negative": round(
                float(pred_df.loc[pred_df[label_column] == 0, "fraud_probability"].mean()), 6
            ),
        }
    )
    return result
