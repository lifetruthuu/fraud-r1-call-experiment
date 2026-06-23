from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_utils import load_json, read_dataset, save_json, set_seed
from metrics import binary_metrics
from modeling_multitask_transformer import MultiTaskTransformer
from multitask_transformer_data import MultiTaskTransformerDataset
from multitask_transformer_runtime import predict_dataframe
from transformer_runtime import resolve_device


def ensure_auxiliary_columns(df: pd.DataFrame, config: dict[str, Any], data_path: str | Path) -> None:
    required = [
        config.get("fraud_type_label_column", "fraud_type_id"),
        config.get("risk_action_label_column", "risk_action_id"),
    ]
    missing = sorted(col for col in required if col not in df.columns)
    if missing:
        raise ValueError(
            f"{data_path} missing auxiliary columns {missing}. "
            "Run scripts/build_model_datasets.py to regenerate data/experiment first."
        )


def auxiliary_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    return round(sum(1 for t, p in zip(y_true, y_pred) if int(t) == int(p)) / len(y_true), 6)


def run_epoch(
    model: MultiTaskTransformer,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    optimizer=None,
    scheduler=None,
) -> tuple[float, dict[str, float | int]]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    fraud_type_true: list[int] = []
    fraud_type_pred: list[int] = []
    risk_action_true: list[int] = []
    risk_action_pred: list[int] = []

    iterator = tqdm(loader, leave=False, desc="train" if is_train else "eval")
    for batch in iterator:
        labels = batch.pop("labels").to(device)
        fraud_type_labels = batch.pop("fraud_type_labels").to(device)
        risk_action_labels = batch.pop("risk_action_labels").to(device)
        inputs = {key: value.to(device) for key, value in batch.items()}
        outputs = model(
            **inputs,
            labels=labels,
            fraud_type_labels=fraud_type_labels,
            risk_action_labels=risk_action_labels,
            main_loss_weight=float(config["main_loss_weight"]),
            fraud_type_loss_weight=float(config["fraud_type_loss_weight"]),
            risk_action_loss_weight=float(config["risk_action_loss_weight"]),
        )
        loss = outputs["loss"]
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
        probs = torch.softmax(outputs["logits"].detach(), dim=1)[:, 1].cpu().tolist()
        y_pred.extend(1 if p >= 0.5 else 0 for p in probs)
        y_true.extend(int(x) for x in labels.cpu().tolist())
        fraud_type_pred.extend(torch.argmax(outputs["fraud_type_logits"].detach(), dim=1).cpu().tolist())
        fraud_type_true.extend(int(x) for x in fraud_type_labels.cpu().tolist())
        risk_action_pred.extend(torch.argmax(outputs["risk_action_logits"].detach(), dim=1).cpu().tolist())
        risk_action_true.extend(int(x) for x in risk_action_labels.cpu().tolist())

    metrics = binary_metrics(y_true, y_pred)
    metrics["fraud_type_aux_accuracy"] = auxiliary_accuracy(fraud_type_true, fraud_type_pred)
    metrics["risk_action_aux_accuracy"] = auxiliary_accuracy(risk_action_true, risk_action_pred)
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
    parser = argparse.ArgumentParser(description="Train an ELCF-inspired multi-task MacBERT classifier.")
    parser.add_argument("--config", default="configs/macbert_multitask_elcf.json")
    parser.add_argument("--model-name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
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
    label_maps = load_json(config["auxiliary_label_map_path"])
    label_maps = {"fraud_type": label_maps["fraud_type"], "risk_action": label_maps["risk_action"]}
    device = resolve_device(config.get("device", "auto"))
    output_dir = Path(config["output_dir"])
    best_dir = output_dir / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_dataset(config["train_path"], config["text_column"], config["label_column"])
    valid_df = read_dataset(config["valid_path"], config["text_column"], config["label_column"])
    ensure_auxiliary_columns(train_df, config, config["train_path"])
    ensure_auxiliary_columns(valid_df, config, config["valid_path"])

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = MultiTaskTransformer(
        config["model_name"],
        num_fraud_types=len(label_maps["fraud_type"]),
        num_risk_actions=len(label_maps["risk_action"]),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)

    train_loader = DataLoader(
        MultiTaskTransformerDataset(
            train_df,
            tokenizer=tokenizer,
            max_length=int(config["max_length"]),
            text_column=config["text_column"],
            label_column=config["label_column"],
            fraud_type_label_column=config["fraud_type_label_column"],
            risk_action_label_column=config["risk_action_label_column"],
        ),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )
    valid_loader = DataLoader(
        MultiTaskTransformerDataset(
            valid_df,
            tokenizer=tokenizer,
            max_length=int(config["max_length"]),
            text_column=config["text_column"],
            label_column=config["label_column"],
            fraud_type_label_column=config["fraud_type_label_column"],
            risk_action_label_column=config["risk_action_label_column"],
        ),
        batch_size=int(config["batch_size"]),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    total_steps = int(config["epochs"]) * len(train_loader)
    warmup_steps = math.floor(float(config["warmup_ratio"]) * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    history = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, device, config, optimizer=optimizer, scheduler=scheduler)
        valid_loss, valid_metrics = run_epoch(model, valid_loader, device, config)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "valid_loss": round(valid_loss, 6),
            "train_f1_fraud": train_metrics["f1_fraud"],
            "valid_f1_fraud": valid_metrics["f1_fraud"],
            "valid_recall_fraud": valid_metrics["recall_fraud"],
            "valid_precision_fraud": valid_metrics["precision_fraud"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_fraud_type_aux_accuracy": valid_metrics["fraud_type_aux_accuracy"],
            "valid_risk_action_aux_accuracy": valid_metrics["risk_action_aux_accuracy"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        current_f1 = float(valid_metrics["f1_fraud"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch
            stale_epochs = 0
            save_best_model(best_dir, model, tokenizer, config, label_maps, best_epoch, best_f1)
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["early_stop_patience"]):
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    save_json(
        output_dir / "training_summary.json",
        {
            "best_epoch": best_epoch,
            "best_valid_f1_fraud": best_f1,
            "device": str(device),
            "config": config,
            "label_maps": label_maps,
            "best_model_dir": best_dir.as_posix(),
            "note": "ELCF-inspired multi-task model with weak rule-based auxiliary labels.",
        },
    )
    save_json(output_dir / "run_config.json", config)

    from multitask_transformer_runtime import load_multitask_transformer

    model, tokenizer, config, label_maps = load_multitask_transformer(best_dir, device)
    valid_pred_df = predict_dataframe(model, tokenizer, valid_df, config, label_maps, device)
    valid_pred_df.to_csv(output_dir / "valid_predictions.csv", index=False)
    print(f"Saved best multi-task model to {best_dir}")


if __name__ == "__main__":
    main()
