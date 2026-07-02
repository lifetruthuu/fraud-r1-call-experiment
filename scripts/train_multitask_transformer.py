from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_utils import load_json, read_dataset, save_json, set_seed
from metrics import binary_metrics, probability_summary, robustness_comparison
from modeling_multitask_transformer import MultiTaskTransformer
from multitask_transformer_data import MultiTaskTransformerDataset, build_label_context
from multitask_transformer_runtime import predict_dataframe
from transformer_runtime import resolve_device


def call_type_enabled(config: dict[str, Any], label_maps: dict[str, dict[str, int]]) -> bool:
    return bool(config.get("call_type_auxiliary_enabled", "call_type" in label_maps)) and "call_type" in label_maps


def ensure_auxiliary_columns(df: pd.DataFrame, config: dict[str, Any], data_path: str | Path, label_maps: dict[str, dict[str, int]]) -> None:
    required = [
        config.get("fraud_type_label_column", "fraud_type_id"),
        config.get("interaction_strategy_label_column", "interaction_strategy_id"),
    ]
    if call_type_enabled(config, label_maps):
        required.append(config.get("call_type_label_column", "call_type_id"))
    missing = sorted(col for col in required if col not in df.columns)
    if missing:
        raise ValueError(f"{data_path} missing auxiliary columns {missing}. Run scripts/prepare_experiment_data.py first.")


def auxiliary_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    return round(sum(1 for t, p in zip(y_true, y_pred) if int(t) == int(p)) / len(y_true), 6)


def metrics_at_threshold(y_true: list[int], probabilities: list[float], threshold: float) -> dict[str, float | int]:
    predictions = [1 if p >= threshold else 0 for p in probabilities]
    return binary_metrics(y_true, predictions)


def find_best_decision_threshold(y_true: list[int], probabilities: list[float]) -> tuple[float, dict[str, float | int]]:
    unique_probs = sorted(set(float(p) for p in probabilities))
    candidates = {0.5, 0.0, 1.0}
    if unique_probs:
        candidates.add(max(0.0, unique_probs[0] - 1e-6))
        candidates.add(min(1.0, unique_probs[-1] + 1e-6))
    for left, right in zip(unique_probs, unique_probs[1:]):
        candidates.add((left + right) / 2.0)

    best_threshold = 0.5
    best_metrics = metrics_at_threshold(y_true, probabilities, best_threshold)
    best_key = (
        float(best_metrics["f1_fraud"]),
        float(best_metrics["recall_fraud"]),
        float(best_metrics["accuracy"]),
        -abs(best_threshold - 0.5),
    )
    for threshold in sorted(candidates):
        metrics = metrics_at_threshold(y_true, probabilities, threshold)
        key = (
            float(metrics["f1_fraud"]),
            float(metrics["recall_fraud"]),
            float(metrics["accuracy"]),
            -abs(threshold - 0.5),
        )
        if key > best_key:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_key = key
    return round(best_threshold, 6), best_metrics


def symmetric_kl_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    log_prob_a = F.log_softmax(logits_a, dim=-1)
    log_prob_b = F.log_softmax(logits_b, dim=-1)
    prob_a = torch.softmax(logits_a, dim=-1)
    prob_b = torch.softmax(logits_b, dim=-1)
    return 0.5 * (F.kl_div(log_prob_a, prob_b, reduction="batchmean") + F.kl_div(log_prob_b, prob_a, reduction="batchmean"))


def build_dataset(df: pd.DataFrame, tokenizer, config: dict[str, Any], label_maps: dict[str, dict[str, int]]) -> MultiTaskTransformerDataset:
    return MultiTaskTransformerDataset(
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


def model_from_config(config: dict[str, Any], label_maps: dict[str, dict[str, int]]) -> MultiTaskTransformer:
    return MultiTaskTransformer(
        config["model_name"],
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


def run_epoch(model: MultiTaskTransformer, loader: DataLoader, device: torch.device, config: dict[str, Any], optimizer=None, scheduler=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true: list[int] = []
    probabilities: list[float] = []
    fraud_type_true: list[int] = []
    fraud_type_pred: list[int] = []
    interaction_true: list[int] = []
    interaction_pred: list[int] = []
    call_type_true: list[int] = []
    call_type_pred: list[int] = []
    local_focus_entropy_sum = 0.0
    local_focus_batches = 0
    label_cross_entropy_sum = 0.0
    label_cross_batches = 0
    uncertainty_sums: dict[str, float] = {}
    uncertainty_counts: dict[str, int] = {}
    rdrop_alpha = float(config.get("rdrop_alpha", 0.0)) if is_train else 0.0

    iterator = tqdm(loader, leave=False, desc="train" if is_train else "eval", disable=True)
    for batch in iterator:
        labels = batch.pop("labels").to(device)
        fraud_type_labels = batch.pop("fraud_type_labels").to(device)
        interaction_strategy_labels = batch.pop("interaction_strategy_labels").to(device)
        call_type_labels = batch.pop("call_type_labels", None)
        if call_type_labels is not None:
            call_type_labels = call_type_labels.to(device)
        inputs = {key: value.to(device) for key, value in batch.items()}
        output_kwargs = {
            "labels": labels,
            "fraud_type_labels": fraud_type_labels,
            "interaction_strategy_labels": interaction_strategy_labels,
            "call_type_labels": call_type_labels,
            "main_loss_weight": float(config["main_loss_weight"]),
            "fraud_type_loss_weight": float(config["fraud_type_loss_weight"]),
            "interaction_strategy_loss_weight": float(config["interaction_strategy_loss_weight"]),
            "call_type_loss_weight": float(config.get("call_type_loss_weight", 0.0)),
            "main_loss_type": str(config.get("main_loss_type", "cross_entropy")),
        }
        outputs = model(**inputs, **output_kwargs)
        logits_for_metrics = outputs["logits"]
        loss = outputs["loss"]
        if rdrop_alpha > 0.0:
            outputs_2 = model(**inputs, **output_kwargs)
            loss = 0.5 * (loss + outputs_2["loss"]) + rdrop_alpha * symmetric_kl_loss(outputs["logits"], outputs_2["logits"])
            logits_for_metrics = 0.5 * (outputs["logits"] + outputs_2["logits"])

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            gradient_clip = float(config.get("gradient_clip", 0.0))
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits_for_metrics.detach(), dim=1)[:, 1].cpu().tolist()
        probabilities.extend(float(p) for p in probs)
        y_true.extend(int(x) for x in labels.cpu().tolist())
        fraud_type_pred.extend(torch.argmax(outputs["fraud_type_logits"].detach(), dim=1).cpu().tolist())
        fraud_type_true.extend(int(x) for x in fraud_type_labels.cpu().tolist())
        interaction_pred.extend(torch.argmax(outputs["interaction_strategy_logits"].detach(), dim=1).cpu().tolist())
        interaction_true.extend(int(x) for x in interaction_strategy_labels.cpu().tolist())
        if outputs.get("call_type_logits") is not None and call_type_labels is not None:
            call_type_pred.extend(torch.argmax(outputs["call_type_logits"].detach(), dim=1).cpu().tolist())
            call_type_true.extend(int(x) for x in call_type_labels.cpu().tolist())

        if outputs.get("local_focus_entropy") is not None:
            local_focus_entropy_sum += float(outputs["local_focus_entropy"].detach().cpu().item())
            local_focus_batches += 1
        if outputs.get("label_cross_attention_entropy") is not None:
            label_cross_entropy_sum += float(outputs["label_cross_attention_entropy"].detach().cpu().item())
            label_cross_batches += 1
        for name, value in outputs.get("uncertainty", {}).items():
            uncertainty_sums[name] = uncertainty_sums.get(name, 0.0) + float(value)
            uncertainty_counts[name] = uncertainty_counts.get(name, 0) + 1

    decision_threshold = float(config.get("decision_threshold", 0.5))
    metrics = metrics_at_threshold(y_true, probabilities, decision_threshold)
    metrics["decision_threshold"] = round(decision_threshold, 6)
    metrics["fraud_type_aux_accuracy"] = auxiliary_accuracy(fraud_type_true, fraud_type_pred)
    metrics["interaction_strategy_aux_accuracy"] = auxiliary_accuracy(interaction_true, interaction_pred)
    if call_type_true:
        metrics["call_type_aux_accuracy"] = auxiliary_accuracy(call_type_true, call_type_pred)
    if local_focus_batches:
        metrics["local_focus_entropy"] = round(local_focus_entropy_sum / local_focus_batches, 6)
    if label_cross_batches:
        metrics["label_cross_attention_entropy"] = round(label_cross_entropy_sum / label_cross_batches, 6)
    for name, total in uncertainty_sums.items():
        metrics[f"{name}_uncertainty"] = round(total / max(1, uncertainty_counts[name]), 6)
    if (not is_train) and bool(config.get("optimize_decision_threshold_enabled", False)):
        best_threshold, best_metrics = find_best_decision_threshold(y_true, probabilities)
        metrics["best_decision_threshold"] = best_threshold
        for key, value in best_metrics.items():
            metrics[f"best_threshold_{key}"] = value
    return total_loss / max(1, len(y_true)), metrics


def save_best_model(
    best_dir: Path,
    model: MultiTaskTransformer,
    tokenizer,
    config: dict[str, Any],
    label_maps: dict[str, dict[str, int]],
    best_epoch: int,
    best_valid_f1: float,
) -> None:
    best_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(best_dir)
    model.backbone.save_pretrained(best_dir / "backbone")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "label_maps": label_maps,
            "best_epoch": best_epoch,
            "best_valid_f1_fraud": best_valid_f1,
        },
        best_dir / "multitask_state.pt",
    )
    save_json(best_dir / "multitask_config.json", {"config": config, "label_maps": label_maps})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an ELCF/LACO-inspired multi-task MacBERT classifier.")
    parser.add_argument("--config", default="configs/macbert_multitask_elcf.json")
    parser.add_argument("--model-name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--max-train-samples", type=int, help="Optional debug subset; do not use for formal results.")
    args = parser.parse_args()

    config = load_json(args.config)
    if args.model_name:
        config["model_name"] = args.model_name
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.device is not None:
        config["device"] = args.device

    set_seed(int(config["seed"]))
    raw_label_maps = load_json(config["auxiliary_label_map_path"])
    label_maps = {
        "fraud_type": raw_label_maps["fraud_type"],
        "interaction_strategy": raw_label_maps["interaction_strategy"],
    }
    if bool(config.get("call_type_auxiliary_enabled", True)) and "call_type" in raw_label_maps:
        label_maps["call_type"] = raw_label_maps["call_type"]
    device = resolve_device(config.get("device", "auto"))
    output_dir = Path(config["output_dir"])
    best_dir = output_dir / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_dataset(config["train_path"], config["text_column"], config["label_column"])
    valid_df = read_dataset(config["valid_path"], config["text_column"], config["label_column"])
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=int(config["seed"]))
        output_dir = output_dir / f"debug_{len(train_df)}"
        best_dir = output_dir / "best_model"
        output_dir.mkdir(parents=True, exist_ok=True)
        config["debug_max_train_samples"] = int(args.max_train_samples)
    ensure_auxiliary_columns(train_df, config, config["train_path"], label_maps)
    ensure_auxiliary_columns(valid_df, config, config["valid_path"], label_maps)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], local_files_only=True)
    model = model_from_config(config, label_maps).to(device)

    train_loader = DataLoader(
        build_dataset(train_df, tokenizer, config, label_maps),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )
    valid_loader = DataLoader(
        build_dataset(valid_df, tokenizer, config, label_maps),
        batch_size=int(config["batch_size"]),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    total_steps = max(1, int(config["epochs"]) * len(train_loader))
    warmup_steps = math.floor(float(config["warmup_ratio"]) * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_valid_loss = float("inf")
    best_decision_threshold = float(config.get("decision_threshold", 0.5))
    stale_epochs = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, device, config, optimizer=optimizer, scheduler=scheduler)
        valid_loss, valid_metrics = run_epoch(model, valid_loader, device, config)
        current_f1 = float(valid_metrics.get("best_threshold_f1_fraud", valid_metrics["f1_fraud"]))
        current_threshold = float(valid_metrics.get("best_decision_threshold", config.get("decision_threshold", 0.5)))
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "valid_loss": round(valid_loss, 6),
            "train_f1_fraud": train_metrics["f1_fraud"],
            "valid_f1_fraud": valid_metrics["f1_fraud"],
            "valid_recall_fraud": valid_metrics["recall_fraud"],
            "valid_precision_fraud": valid_metrics["precision_fraud"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_decision_threshold": valid_metrics["decision_threshold"],
            "valid_selected_f1_fraud": round(current_f1, 6),
            "valid_selected_decision_threshold": round(current_threshold, 6),
            "valid_fraud_type_aux_accuracy": valid_metrics["fraud_type_aux_accuracy"],
            "valid_interaction_strategy_aux_accuracy": valid_metrics["interaction_strategy_aux_accuracy"],
        }
        if "call_type_aux_accuracy" in valid_metrics:
            row["valid_call_type_aux_accuracy"] = valid_metrics["call_type_aux_accuracy"]
        if "best_threshold_recall_fraud" in valid_metrics:
            row["valid_selected_recall_fraud"] = valid_metrics["best_threshold_recall_fraud"]
            row["valid_selected_precision_fraud"] = valid_metrics["best_threshold_precision_fraud"]
            row["valid_selected_accuracy"] = valid_metrics["best_threshold_accuracy"]
        if "local_focus_entropy" in valid_metrics:
            row["valid_local_focus_entropy"] = valid_metrics["local_focus_entropy"]
        if "label_cross_attention_entropy" in valid_metrics:
            row["valid_label_cross_attention_entropy"] = valid_metrics["label_cross_attention_entropy"]
        for name in [
            "main_loss_uncertainty",
            "fraud_type_loss_uncertainty",
            "interaction_strategy_loss_uncertainty",
            "call_type_loss_uncertainty",
        ]:
            if name in valid_metrics:
                row[f"valid_{name}"] = valid_metrics[name]
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        current_tie_break = (
            -abs(current_threshold - 0.5),
            -float(valid_loss),
            float(valid_metrics.get("best_threshold_accuracy", valid_metrics["accuracy"])),
        )
        best_tie_break = (
            -abs(best_decision_threshold - 0.5),
            -float(best_valid_loss),
            -1.0,
        )
        improved = current_f1 > best_f1 or (math.isclose(current_f1, best_f1, rel_tol=0.0, abs_tol=1e-12) and current_tie_break > best_tie_break)
        if improved:
            best_f1 = current_f1
            best_epoch = epoch
            best_valid_loss = float(valid_loss)
            best_decision_threshold = current_threshold
            stale_epochs = 0
            checkpoint_config = dict(config)
            checkpoint_config["decision_threshold"] = best_decision_threshold
            checkpoint_config["best_decision_threshold"] = best_decision_threshold
            checkpoint_config["selected_by_valid_metric"] = "f1_fraud_then_threshold_stability"
            save_best_model(best_dir, model, tokenizer, checkpoint_config, label_maps, best_epoch, best_f1)
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["early_stop_patience"]):
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8")
    summary_config = dict(config)
    summary_config["best_decision_threshold"] = best_decision_threshold
    save_json(
        output_dir / "training_summary.json",
        {
            "best_epoch": best_epoch,
            "best_valid_f1_fraud": best_f1,
            "best_decision_threshold": best_decision_threshold,
            "best_valid_loss": round(best_valid_loss, 6),
            "device": str(device),
            "config": summary_config,
            "label_maps": label_maps,
            "best_model_dir": best_dir.as_posix(),
            "note": "ELCF/LACO-inspired multi-task model with joint label context, label-document cross attention, residual auxiliary feedback, optional R-Drop, and validation-selected threshold.",
        },
    )
    save_json(output_dir / "run_config.json", summary_config)

    from multitask_transformer_runtime import load_multitask_transformer

    model, tokenizer, loaded_config, label_maps = load_multitask_transformer(best_dir, device)
    rows = []
    predictions_by_split: dict[str, pd.DataFrame] = {}
    split_paths = [("valid", loaded_config["valid_path"]), ("test_original", loaded_config["test_path"])]
    if loaded_config.get("attack_path"):
        split_paths.append(("test_textfooler_attack", loaded_config["attack_path"]))
    for split, path in split_paths:
        df = read_dataset(path, loaded_config["text_column"], loaded_config["label_column"])
        pred_df = predict_dataframe(model, tokenizer, df, loaded_config, label_maps, device)
        pred_df.to_csv(output_dir / f"predictions_{split}.csv", index=False, encoding="utf-8")
        metrics = binary_metrics(pred_df[loaded_config["label_column"]], pred_df["prediction"])
        metrics.update(probability_summary(pred_df, loaded_config["label_column"]))
        metrics["decision_threshold"] = round(float(loaded_config.get("decision_threshold", 0.5)), 6)
        if "fraud_type_id" in pred_df.columns:
            metrics["fraud_type_aux_accuracy"] = round(float((pred_df["fraud_type_id"] == pred_df["fraud_type_prediction_id"]).mean()), 6)
        if "interaction_strategy_id" in pred_df.columns:
            metrics["interaction_strategy_aux_accuracy"] = round(float((pred_df["interaction_strategy_id"] == pred_df["interaction_strategy_prediction_id"]).mean()), 6)
        if "call_type_id" in pred_df.columns and "call_type_prediction_id" in pred_df.columns:
            metrics["call_type_aux_accuracy"] = round(float((pred_df["call_type_id"] == pred_df["call_type_prediction_id"]).mean()), 6)
        metrics["split"] = split
        rows.append(metrics)
        predictions_by_split[split] = pred_df
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8")
    save_json(output_dir / "metrics.json", {"rows": rows})
    if "test_textfooler_attack" in predictions_by_split:
        robustness = robustness_comparison(predictions_by_split["test_original"], predictions_by_split["test_textfooler_attack"], loaded_config["label_column"])
        save_json(output_dir / "robustness_textfooler.json", robustness)
        pd.DataFrame([robustness]).to_csv(output_dir / "robustness_textfooler.csv", index=False, encoding="utf-8")
    print(f"Saved best multi-task model to {best_dir}")


if __name__ == "__main__":
    main()
