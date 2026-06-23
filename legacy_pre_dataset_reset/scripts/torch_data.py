from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from data_utils import encode_text


class FraudCallDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        vocab: dict[str, int],
        max_length: int,
        text_column: str = "text_model",
        label_column: str = "label",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        input_ids = encode_text(str(row[self.text_column]), self.vocab, self.max_length)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "label": torch.tensor(int(row[self.label_column]), dtype=torch.long),
        }
