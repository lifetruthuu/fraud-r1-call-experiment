from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def read_dataset(path: str | Path, text_column: str = "text_model", label_column: str = "label") -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {text_column, label_column, "sample_id"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    df[text_column] = df[text_column].fillna("").astype(str)
    df[label_column] = df[label_column].astype(int)
    return df


def build_char_vocab(
    texts: list[str],
    min_freq: int = 1,
    max_vocab_size: int | None = None,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(str(text))
    items = [(ch, freq) for ch, freq in counter.items() if freq >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_vocab_size is not None:
        items = items[: max(0, max_vocab_size - 2)]

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for ch, _ in items:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_length: int) -> list[int]:
    unk = vocab[UNK_TOKEN]
    pad = vocab[PAD_TOKEN]
    ids = [vocab.get(ch, unk) for ch in str(text)[:max_length]]
    if len(ids) < max_length:
        ids.extend([pad] * (max_length - len(ids)))
    return ids


def save_vocab(path: str | Path, vocab: dict[str, int]) -> None:
    save_json(path, {"token_to_id": vocab, "pad_token": PAD_TOKEN, "unk_token": UNK_TOKEN})


def load_vocab(path: str | Path) -> dict[str, int]:
    return load_json(path)["token_to_id"]
