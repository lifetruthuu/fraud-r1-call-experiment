from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_utils import read_dataset
from metrics import binary_metrics
from modeling_textcnn import CharTextCNN
from torch_data import FraudCallDataset


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_model(config: dict[str, Any], vocab_size: int) -> CharTextCNN:
    return CharTextCNN(
        vocab_size=vocab_size,
        embedding_dim=int(config["embedding_dim"]),
        num_filters=int(config["num_filters"]),
        kernel_sizes=list(config["kernel_sizes"]),
        dropout=float(config["dropout"]),
        num_classes=2,
    )


def load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[CharTextCNN, dict[str, Any], dict[str, int]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    model = build_model(config, vocab_size=len(vocab))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config, vocab


@torch.no_grad()
def predict_dataframe(
    model: CharTextCNN,
    df: pd.DataFrame,
    vocab: dict[str, int],
    config: dict[str, Any],
    device: torch.device,
    batch_size: int | None = None,
) -> pd.DataFrame:
    text_column = config.get("text_column", "text_model")
    label_column = config.get("label_column", "label")
    dataset = FraudCallDataset(
        df,
        vocab=vocab,
        max_length=int(config["max_length"]),
        text_column=text_column,
        label_column=label_column,
    )
    loader = DataLoader(dataset, batch_size=batch_size or int(config["batch_size"]), shuffle=False)
    probabilities: list[float] = []
    predictions: list[int] = []
    for batch in loader:
        logits = model(batch["input_ids"].to(device))
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        preds = [1 if p >= 0.5 else 0 for p in probs]
        probabilities.extend(float(p) for p in probs)
        predictions.extend(preds)

    out = df.copy()
    out["prediction"] = predictions
    out["fraud_probability"] = probabilities
    out["prediction_label_name"] = out["prediction"].map({0: "benign", 1: "fraud"})
    return out


def evaluate_dataset(
    checkpoint_path: str | Path,
    data_path: str | Path,
    out_predictions: str | Path,
    device_name: str = "auto",
    batch_size: int | None = None,
) -> dict[str, Any]:
    device = resolve_device(device_name)
    model, config, vocab = load_checkpoint(checkpoint_path, device)
    df = read_dataset(data_path, config.get("text_column", "text_model"), config.get("label_column", "label"))
    pred_df = predict_dataframe(model, df, vocab, config, device, batch_size=batch_size)
    out_predictions = Path(out_predictions)
    out_predictions.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_predictions, index=False)
    result = binary_metrics(pred_df[config.get("label_column", "label")], pred_df["prediction"])
    result.update(
        {
            "data_path": str(data_path),
            "predictions_path": out_predictions.as_posix(),
            "mean_fraud_probability": round(float(pred_df["fraud_probability"].mean()), 6),
            "mean_fraud_probability_positive": round(
                float(pred_df.loc[pred_df[config.get("label_column", "label")] == 1, "fraud_probability"].mean()), 6
            ),
            "mean_fraud_probability_negative": round(
                float(pred_df.loc[pred_df[config.get("label_column", "label")] == 0, "fraud_probability"].mean()), 6
            ),
        }
    )
    return result
