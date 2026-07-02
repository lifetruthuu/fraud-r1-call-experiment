from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset


def _clean_label_name(name: str) -> str:
    cleaned = str(name).strip().strip("_").replace("_", " ")
    return cleaned or str(name)


def build_label_context(label_maps: dict[str, dict[str, int]], config: dict | None = None) -> str | None:
    config = config or {}
    if config.get("label_context"):
        return str(config["label_context"]).strip()
    if not config.get("label_context_enabled", False):
        return None

    sections = ["binary labels: benign, fraud"]
    for section_name in ["fraud_type", "interaction_strategy", "call_type"]:
        mapping = label_maps.get(section_name)
        if not mapping:
            continue
        names = []
        for raw_name, _ in sorted(mapping.items(), key=lambda item: int(item[1])):
            if raw_name in {"__missing__", "__unknown__"}:
                continue
            names.append(_clean_label_name(raw_name))
        if names:
            sections.append(f"{section_name} labels: " + ", ".join(names))
    return ". ".join(sections) + "."


class MultiTaskTransformerDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        text_column: str = "text_model",
        label_column: str = "label",
        fraud_type_label_column: str = "fraud_type_id",
        interaction_strategy_label_column: str = "interaction_strategy_id",
        call_type_label_column: str | None = None,
        label_context: str | None = None,
        pretokenize: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column
        self.fraud_type_label_column = fraud_type_label_column
        self.interaction_strategy_label_column = interaction_strategy_label_column
        self.call_type_label_column = call_type_label_column
        self.label_context = label_context.strip() if label_context else None
        self.encodings = self._pretokenize() if pretokenize else None


    def _pretokenize(self) -> dict[str, torch.Tensor]:
        texts = self.df[self.text_column].fillna("").astype(str).tolist()
        if self.label_context:
            encoded = self.tokenizer(
                texts,
                text_pair=[self.label_context] * len(texts),
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
        else:
            encoded = self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
        return {key: value for key, value in encoded.items()}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        if self.encodings is not None:
            item = {key: value[idx] for key, value in self.encodings.items()}
        else:
            text = str(row[self.text_column])
            if self.label_context:
                encoded = self.tokenizer(
                    text,
                    text_pair=self.label_context,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            else:
                encoded = self.tokenizer(
                    text,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            item = {key: value.squeeze(0) for key, value in encoded.items()}
        token_type_ids = item.get("token_type_ids")
        if self.label_context and token_type_ids is not None:
            label_token_mask = (token_type_ids == 1) & (item["attention_mask"] > 0)
            sep_token_id = getattr(self.tokenizer, "sep_token_id", None)
            if sep_token_id is not None:
                label_token_mask = label_token_mask & (item["input_ids"] != int(sep_token_id))
            item["label_token_mask"] = label_token_mask.to(torch.long)
        item["labels"] = torch.tensor(int(row[self.label_column]), dtype=torch.long)
        item["fraud_type_labels"] = torch.tensor(int(row[self.fraud_type_label_column]), dtype=torch.long)
        item["interaction_strategy_labels"] = torch.tensor(int(row[self.interaction_strategy_label_column]), dtype=torch.long)
        if self.call_type_label_column and self.call_type_label_column in row.index:
            item["call_type_labels"] = torch.tensor(int(row[self.call_type_label_column]), dtype=torch.long)
        return item

