from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_utils import build_char_vocab, load_json, read_dataset, save_json, save_vocab, set_seed
from metrics import binary_metrics
from model_runtime import build_model, predict_dataframe, resolve_device
from torch_data import FraudCallDataset


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["label"].to(device)
        logits = model(input_ids)
        loss = criterion(logits, labels)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits.detach(), dim=1)[:, 1].cpu().tolist()
        y_pred.extend(1 if p >= 0.5 else 0 for p in probs)
        y_true.extend(int(x) for x in labels.cpu().tolist())
    return total_loss / max(1, len(y_true)), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a character-level TextCNN fraud-call classifier.")
    parser.add_argument("--config", default="configs/textcnn_char.json")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    config = load_json(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.device is not None:
        config["device"] = args.device

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_dataset(config["train_path"], config["text_column"], config["label_column"])
    valid_df = read_dataset(config["valid_path"], config["text_column"], config["label_column"])
    vocab = build_char_vocab(
        train_df[config["text_column"]].astype(str).tolist(),
        min_freq=int(config["min_freq"]),
        max_vocab_size=int(config["max_vocab_size"]),
    )
    save_vocab(output_dir / "vocab.json", vocab)

    train_loader = DataLoader(
        FraudCallDataset(train_df, vocab, int(config["max_length"]), config["text_column"], config["label_column"]),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )
    valid_loader = DataLoader(
        FraudCallDataset(valid_df, vocab, int(config["max_length"]), config["text_column"], config["label_column"]),
        batch_size=int(config["batch_size"]),
        shuffle=False,
    )

    model = build_model(config, vocab_size=len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    history: list[dict[str, float | int]] = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_true, train_pred = run_epoch(model, train_loader, criterion, device, optimizer)
        valid_loss, valid_true, valid_pred = run_epoch(model, valid_loader, criterion, device)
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
        print(json.dumps(row, ensure_ascii=False))

        current_f1 = float(valid_metrics["f1_fraud"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "vocab": vocab,
                    "best_epoch": best_epoch,
                    "best_valid_f1_fraud": best_f1,
                },
                output_dir / "model.pt",
            )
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
            "vocab_size": len(vocab),
            "config": config,
        },
    )

    # Save validation predictions for immediate inspection.
    checkpoint = torch.load(output_dir / "model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    valid_pred_df = predict_dataframe(model, valid_df, vocab, config, device)
    valid_pred_df.to_csv(output_dir / "valid_predictions.csv", index=False)
    print(f"Saved model to {output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
