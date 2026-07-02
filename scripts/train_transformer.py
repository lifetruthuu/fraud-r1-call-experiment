from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data_utils import load_json, read_dataset, save_json, set_seed
from metrics import binary_metrics, robustness_comparison
from transformer_data import TransformerTextDataset
from transformer_runtime import evaluate_dataframe, resolve_device


def run_epoch(model, loader, device, optimizer=None, scheduler=None, gradient_clip: float | None = None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    iterator = tqdm(loader, leave=False, desc="train" if is_train else "eval", disable=True)
    for batch in iterator:
        labels = batch["labels"].to(device)
        inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            if gradient_clip is not None and gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(outputs.logits.detach(), dim=1)[:, 1].cpu().tolist()
        y_pred.extend(1 if p >= 0.5 else 0 for p in probs)
        y_true.extend(int(x) for x in labels.cpu().tolist())
    return total_loss / max(1, len(y_true)), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MacBERT for binary fraud-call classification.")
    parser.add_argument("--config", default="configs/macbert_binary.json")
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

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=2,
        id2label={0: "benign", 1: "fraud"},
        label2id={"benign": 0, "fraud": 1},
        local_files_only=True,
    )
    model.to(device)

    train_loader = DataLoader(
        TransformerTextDataset(train_df, tokenizer, int(config["max_length"]), config["text_column"], config["label_column"]),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )
    valid_loader = DataLoader(
        TransformerTextDataset(valid_df, tokenizer, int(config["max_length"]), config["text_column"], config["label_column"]),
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
    stale_epochs = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_true, train_pred = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            gradient_clip=float(config.get("gradient_clip", 0.0)),
        )
        valid_loss, valid_true, valid_pred = run_epoch(model, valid_loader, device)
        train_metrics = binary_metrics(train_true, train_pred)
        valid_metrics = binary_metrics(valid_true, valid_pred)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "valid_loss": round(valid_loss, 6),
            "train_f1_fraud": train_metrics["f1_fraud"],
            "valid_f1_fraud": valid_metrics["f1_fraud"],
            "valid_recall_fraud": valid_metrics["recall_fraud"],
            "valid_precision_fraud": valid_metrics["precision_fraud"],
            "valid_accuracy": valid_metrics["accuracy"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        current_f1 = float(valid_metrics["f1_fraud"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch
            stale_epochs = 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["early_stop_patience"]):
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8")
    save_json(
        output_dir / "training_summary.json",
        {
            "best_epoch": best_epoch,
            "best_valid_f1_fraud": best_f1,
            "device": str(device),
            "config": config,
            "best_model_dir": best_dir.as_posix(),
        },
    )
    save_json(output_dir / "run_config.json", config)

    model = AutoModelForSequenceClassification.from_pretrained(best_dir, local_files_only=True).to(device)
    model.eval()
    rows = []
    predictions_by_split: dict[str, pd.DataFrame] = {}
    split_paths = [
        ("valid", config["valid_path"]),
        ("test_original", config["test_path"]),
    ]
    if config.get("attack_path"):
        split_paths.append(("test_textfooler_attack", config["attack_path"]))
    for split, path in split_paths:
        df = read_dataset(path, config["text_column"], config["label_column"])
        pred_df, metrics = evaluate_dataframe(model, tokenizer, df, config, device)
        pred_df.to_csv(output_dir / f"predictions_{split}.csv", index=False, encoding="utf-8")
        metrics["split"] = split
        rows.append(metrics)
        predictions_by_split[split] = pred_df
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8")
    save_json(output_dir / "metrics.json", {"rows": rows})
    if "test_textfooler_attack" in predictions_by_split:
        robustness = robustness_comparison(predictions_by_split["test_original"], predictions_by_split["test_textfooler_attack"], config["label_column"])
        save_json(output_dir / "robustness_textfooler.json", robustness)
        pd.DataFrame([robustness]).to_csv(output_dir / "robustness_textfooler.csv", index=False, encoding="utf-8")
    print(f"Saved best model to {best_dir}")


if __name__ == "__main__":
    main()

