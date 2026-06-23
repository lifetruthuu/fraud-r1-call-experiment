from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset


class MultiTaskTransformerDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        text_column: str = "text_model",
        label_column: str = "label",
        fraud_type_label_column: str = "fraud_type_id",
        risk_action_label_column: str = "risk_action_id",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column
        self.fraud_type_label_column = fraud_type_label_column
        self.risk_action_label_column = risk_action_label_column

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        encoded = self.tokenizer(
            str(row[self.text_column]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(int(row[self.label_column]), dtype=torch.long)
        item["fraud_type_labels"] = torch.tensor(int(row[self.fraud_type_label_column]), dtype=torch.long)
        item["risk_action_labels"] = torch.tensor(int(row[self.risk_action_label_column]), dtype=torch.long)
        return item
