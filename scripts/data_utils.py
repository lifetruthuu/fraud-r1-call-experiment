from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


LABEL_NAME = {0: "benign", 1: "fraud"}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def add_prediction_columns(df: pd.DataFrame, predictions: list[int], probabilities: list[float]) -> pd.DataFrame:
    out = df.copy()
    out["prediction"] = [int(x) for x in predictions]
    out["fraud_probability"] = [float(x) for x in probabilities]
    out["prediction_label_name"] = out["prediction"].map(LABEL_NAME)
    return out

