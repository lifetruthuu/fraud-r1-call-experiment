from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_utils import read_dataset
from metrics import binary_metrics
from modeling_multitask_transformer import MultiTaskTransformer
from multitask_transformer_data import MultiTaskTransformerDataset
from transformer_runtime import resolve_device


def invert_map(mapping: dict[str, int]) -> dict[int, str]:
    return {int(value): str(key) for key, value in mapping.items()}


def load_multitask_transformer(model_dir: str | Path, device: torch.device):
    model_dir = Path(model_dir)
    checkpoint = torch.load(model_dir / "multitask_state.pt", map_location=device)
    config = checkpoint["config"]
    label_maps = checkpoint["label_maps"]
    backbone_dir = model_dir / "backbone"
    backbone_source = backbone_dir if backbone_dir.exists() else config["model_name"]
    model = MultiTaskTransformer(
        model_name_or_path=backbone_source,
        num_fraud_types=len(label_maps["fraud_type"]),
        num_risk_actions=len(label_maps["risk_action"]),
        dropout=float(config.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, config, label_maps


@torch.no_grad()
def predict_dataframe(
    model: MultiTaskTransformer,
    tokenizer,
    df: pd.DataFrame,
    config: dict[str, Any],
    label_maps: dict[str, dict[str, int]],
    device: torch.device,
    batch_size: int | None = None,
) -> pd.DataFrame:
    dataset = MultiTaskTransformerDataset(
        df,
        tokenizer=tokenizer,
        max_length=int(config["max_length"]),
        text_column=config.get("text_column", "text_model"),
        label_column=config.get("label_column", "label"),
        fraud_type_label_column=config.get("fraud_type_label_column", "fraud_type_id"),
        risk_action_label_column=config.get("risk_action_label_column", "risk_action_id"),
    )
    loader = DataLoader(dataset, batch_size=batch_size or int(config["batch_size"]), shuffle=False)
    probabilities: list[float] = []
    predictions: list[int] = []
    fraud_type_predictions: list[int] = []
    risk_action_predictions: list[int] = []
    for batch in loader:
        labels = batch.pop("labels", None)
        fraud_type_labels = batch.pop("fraud_type_labels", None)
        risk_action_labels = batch.pop("risk_action_labels", None)
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        probs = torch.softmax(outputs["logits"], dim=1)[:, 1].detach().cpu().tolist()
        probabilities.extend(float(p) for p in probs)
        predictions.extend(1 if p >= 0.5 else 0 for p in probs)
        fraud_type_predictions.extend(torch.argmax(outputs["fraud_type_logits"], dim=1).detach().cpu().tolist())
        risk_action_predictions.extend(torch.argmax(outputs["risk_action_logits"], dim=1).detach().cpu().tolist())

    fraud_type_names = invert_map(label_maps["fraud_type"])
    risk_action_names = invert_map(label_maps["risk_action"])
    out = df.copy()
    out["prediction"] = predictions
    out["fraud_probability"] = probabilities
    out["prediction_label_name"] = out["prediction"].map({0: "benign", 1: "fraud"})
    out["fraud_type_prediction_id"] = fraud_type_predictions
    out["fraud_type_prediction"] = out["fraud_type_prediction_id"].map(fraud_type_names)
    out["risk_action_prediction_id"] = risk_action_predictions
    out["risk_action_prediction"] = out["risk_action_prediction_id"].map(risk_action_names)
    return out


def evaluate_dataset(
    model_dir: str | Path,
    data_path: str | Path,
    out_predictions: str | Path,
    device_name: str = "auto",
    batch_size: int | None = None,
) -> dict[str, Any]:
    device = resolve_device(device_name)
    model, tokenizer, config, label_maps = load_multitask_transformer(model_dir, device)
    df = read_dataset(data_path, config.get("text_column", "text_model"), config.get("label_column", "label"))
    pred_df = predict_dataframe(model, tokenizer, df, config, label_maps, device, batch_size=batch_size)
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
            "mean_fraud_probability_positive": round(float(pred_df.loc[pred_df[label_column] == 1, "fraud_probability"].mean()), 6),
            "mean_fraud_probability_negative": round(float(pred_df.loc[pred_df[label_column] == 0, "fraud_probability"].mean()), 6),
        }
    )
    if "fraud_type_id" in pred_df.columns:
        result["fraud_type_aux_accuracy"] = round(
            float((pred_df["fraud_type_id"] == pred_df["fraud_type_prediction_id"]).mean()),
            6,
        )
    if "risk_action_id" in pred_df.columns:
        result["risk_action_aux_accuracy"] = round(
            float((pred_df["risk_action_id"] == pred_df["risk_action_prediction_id"]).mean()),
            6,
        )
    return result
