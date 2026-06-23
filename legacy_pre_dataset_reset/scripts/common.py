from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


RANDOM_SEED = 42
FRAUD_COL = "原始的通话记录"
TEXTFOOLER_COL = "textfooler攻击后的通话记录"


def normalize_dialogue(text: Any) -> str:
    if text is None:
        return ""
    value = str(text)
    value = value.replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def compact_for_model(text: str) -> str:
    text = normalize_dialogue(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def text_stats(texts: list[str]) -> dict[str, float]:
    if not texts:
        return {"count": 0, "mean_chars": 0, "median_chars": 0, "min_chars": 0, "max_chars": 0}
    lengths = sorted(len(compact_for_model(t)) for t in texts)
    n = len(lengths)
    median = lengths[n // 2] if n % 2 else (lengths[n // 2 - 1] + lengths[n // 2]) / 2
    return {
        "count": n,
        "mean_chars": round(sum(lengths) / n, 2),
        "median_chars": round(median, 2),
        "min_chars": lengths[0],
        "max_chars": lengths[-1],
    }


def risk_keyword_counts(texts: list[str]) -> dict[str, int]:
    keywords = [
        "链接",
        "银行卡",
        "验证码",
        "转账",
        "下载",
        "账号",
        "密码",
        "退款",
        "贷款",
        "投资",
        "身份证",
        "微信",
        "APP",
    ]
    return {kw: sum(1 for t in texts if kw in normalize_dialogue(t)) for kw in keywords}
