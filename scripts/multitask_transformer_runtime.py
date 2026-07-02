from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_utils import add_prediction_columns, read_dataset
from metrics import binary_metrics, probability_summary
from modeling_multitask_transformer import MultiTaskTransformer
from multitask_transformer_data import MultiTaskTransformerDataset, build_label_context
from transformer_runtime import resolve_device


def invert_map(mapping: dict[str, int]) -> dict[int, str]:
    return {int(value): str(key) for key, value in mapping.items()}


def call_type_enabled(config: dict[str, Any], label_maps: dict[str, dict[str, int]]) -> bool:
    return bool(config.get("call_type_auxiliary_enabled", "call_type" in label_maps)) and "call_type" in label_maps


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
        num_interaction_strategies=len(label_maps["interaction_strategy"]),
        num_call_types=len(label_maps["call_type"]) if call_type_enabled(config, label_maps) else None,
        dropout=float(config.get("dropout", 0.1)),
        local_focus_enabled=bool(config.get("local_focus_enabled", False)),
        feedback_fusion_enabled=bool(config.get("feedback_fusion_enabled", False)),
        uncertainty_weighting_enabled=bool(config.get("uncertainty_weighting_enabled", False)),
        auxiliary_temperature=float(config.get("auxiliary_temperature", 1.0)),
        label_cross_attention_enabled=bool(config.get("label_cross_attention_enabled", False)),
        label_attention_window=int(config.get("label_attention_window", 5)),
        residual_fusion_enabled=bool(config.get("residual_fusion_enabled", False)),
        representation_residual_scale=float(config.get("representation_residual_scale", 0.35)),
        feedback_residual_enabled=bool(config.get("feedback_residual_enabled", False)),
        feedback_detach_enabled=bool(config.get("feedback_detach_enabled", False)),
        feedback_residual_scale=float(config.get("feedback_residual_scale", 0.25)),
        direct_main_head_enabled=bool(config.get("direct_main_head_enabled", False)),
        direct_main_head_weight=float(config.get("direct_main_head_weight", 0.35)),
        main_loss_type=str(config.get("main_loss_type", "cross_entropy")),
        focal_gamma=float(config.get("focal_gamma", 1.5)),
        focal_alpha=config.get("focal_alpha"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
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
        interaction_strategy_label_column=config.get("interaction_strategy_label_column", "interaction_strategy_id"),
        call_type_label_column=config.get("call_type_label_column", "call_type_id") if call_type_enabled(config, label_maps) else None,
        label_context=build_label_context(label_maps, config),
        pretokenize=bool(config.get("pretokenize_enabled", True)),
    )
    loader = DataLoader(dataset, batch_size=batch_size or int(config["batch_size"]), shuffle=False)
    decision_threshold = float(config.get("decision_threshold", 0.5))
    probabilities: list[float] = []
    predictions: list[int] = []
    fraud_type_predictions: list[int] = []
    interaction_strategy_predictions: list[int] = []
    call_type_predictions: list[int] = []
    for batch in loader:
        batch.pop("labels", None)
        batch.pop("fraud_type_labels", None)
        batch.pop("interaction_strategy_labels", None)
        batch.pop("call_type_labels", None)
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        probs = torch.softmax(outputs["logits"], dim=1)[:, 1].detach().cpu().tolist()
        probabilities.extend(float(p) for p in probs)
        predictions.extend(1 if p >= decision_threshold else 0 for p in probs)
        fraud_type_predictions.extend(torch.argmax(outputs["fraud_type_logits"], dim=1).detach().cpu().tolist())
        interaction_strategy_predictions.extend(torch.argmax(outputs["interaction_strategy_logits"], dim=1).detach().cpu().tolist())
        if outputs.get("call_type_logits") is not None:
            call_type_predictions.extend(torch.argmax(outputs["call_type_logits"], dim=1).detach().cpu().tolist())

    fraud_type_names = invert_map(label_maps["fraud_type"])
    interaction_strategy_names = invert_map(label_maps["interaction_strategy"])
    out = add_prediction_columns(df, predictions, probabilities)
    out["decision_threshold"] = decision_threshold
    out["fraud_type_prediction_id"] = fraud_type_predictions
    out["fraud_type_prediction"] = out["fraud_type_prediction_id"].map(fraud_type_names)
    out["interaction_strategy_prediction_id"] = interaction_strategy_predictions
    out["interaction_strategy_prediction"] = out["interaction_strategy_prediction_id"].map(interaction_strategy_names)
    if call_type_predictions and "call_type" in label_maps:
        call_type_names = invert_map(label_maps["call_type"])
        out["call_type_prediction_id"] = call_type_predictions
        out["call_type_prediction"] = out["call_type_prediction_id"].map(call_type_names)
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
    pred_df.to_csv(out_predictions, index=False, encoding="utf-8")

    label_column = config.get("label_column", "label")
    result = binary_metrics(pred_df[label_column], pred_df["prediction"])
    result.update(probability_summary(pred_df, label_column))
    result.update(
        {
            "data_path": str(data_path),
            "predictions_path": out_predictions.as_posix(),
            "decision_threshold": round(float(config.get("decision_threshold", 0.5)), 6),
        }
    )
    if "fraud_type_id" in pred_df.columns:
        result["fraud_type_aux_accuracy"] = round(float((pred_df["fraud_type_id"] == pred_df["fraud_type_prediction_id"]).mean()), 6)
    if "interaction_strategy_id" in pred_df.columns:
        result["interaction_strategy_aux_accuracy"] = round(
            float((pred_df["interaction_strategy_id"] == pred_df["interaction_strategy_prediction_id"]).mean()), 6
        )
    if "call_type_id" in pred_df.columns and "call_type_prediction_id" in pred_df.columns:
        result["call_type_aux_accuracy"] = round(float((pred_df["call_type_id"] == pred_df["call_type_prediction_id"]).mean()), 6)
    return result
