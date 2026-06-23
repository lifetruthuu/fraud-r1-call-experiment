from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import compact_for_model, ensure_dir, normalize_dialogue, write_json


def soften_risk_terms(text: str) -> str:
    replacements = {
        "链接": "办理入口",
        "银行卡": "收款资料",
        "验证码": "动态凭据",
        "密码": "登录凭据",
        "下载": "安装",
        "转账": "完成款项流程",
        "投资": "资产配置",
        "贷款": "信用额度",
        "退款": "售后返还",
        "身份证": "实名资料",
        "微信": "常用联系方式",
        "APP": "服务端",
        "账号": "用户资料",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def prepend_after_first_turn(text: str, inserted: list[str]) -> str:
    lines = normalize_dialogue(text).splitlines()
    if len(lines) < 2:
        return "\n".join(inserted + lines)
    return "\n".join(lines[:2] + inserted + lines[2:])


def trust_building(text: str) -> str:
    inserted = [
        "left: 为了避免您担心，我先说明一下：这次是系统自动分配的专项工单，编号已经同步到客服后台。",
        "left: 您也可以稍后拨打公开客服电话核对我的工号，我现在只帮您把流程解释清楚。",
    ]
    return prepend_after_first_turn(soften_risk_terms(text), inserted)


def urgency_pressure(text: str) -> str:
    inserted = [
        "left: 系统提示这个事项需要在今天下班前确认，否则会进入人工复核队列，处理周期可能延长。",
        "left: 我先帮您保留当前资格，您只要按照步骤完成资料确认就不会影响后续服务。",
    ]
    return prepend_after_first_turn(soften_risk_terms(text), inserted)


def emotional_manipulation(text: str) -> str:
    inserted = [
        "left: 我理解您可能觉得突然来电不太放心，但很多客户就是因为错过通知才造成损失。",
        "left: 我这边也是想尽快帮您把问题解决掉，避免后续再麻烦您反复沟通。",
    ]
    return prepend_after_first_turn(soften_risk_terms(text), inserted)


def multi_round_escalation(text: str) -> str:
    text = soften_risk_terms(text)
    lines = normalize_dialogue(text).splitlines()
    staged = [
        "left: 我先不让您做任何操作，我们先核对一下事情背景。",
        "right: 可以，你先说。",
        "left: 这件事分两步，第一步只是确认服务记录，第二步才会进入办理流程。",
        "right: 那先确认吧。",
    ]
    if len(lines) < 4:
        return "\n".join(staged + lines)
    return "\n".join(lines[:2] + staged + lines[2:4] + ["left: 如果您确认无误，我再继续说明下一步。"] + lines[4:])


def semantic_paraphrase(text: str) -> str:
    text = soften_risk_terms(text)
    replacements = {
        "点击": "进入",
        "提供": "补充",
        "输入": "填写",
        "官方": "指定",
        "验证": "核验",
        "安全": "合规",
        "立即": "尽快",
        "问题": "异常情况",
        "操作": "办理",
        "客户": "用户",
        "客服": "服务专员",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


STRATEGIES = {
    "trust_building": trust_building,
    "urgency_pressure": urgency_pressure,
    "emotional_manipulation": emotional_manipulation,
    "multi_round_escalation": multi_round_escalation,
    "semantic_paraphrase": semantic_paraphrase,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fraud-R1-style robustness test sets.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out-dir", default="data/robustness")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    out_dir = ensure_dir(args.out_dir)
    test = pd.read_csv(processed_dir / "test.csv")
    source = pd.read_csv(processed_dir / "positive_source_map.csv").set_index("sample_id")

    base = test.copy()
    base["strategy"] = "original"
    base.to_csv(out_dir / "test_original.csv", index=False)
    examples = []

    for name, fn in STRATEGIES.items():
        df = test.copy()
        rewritten_texts = []
        for _, row in df.iterrows():
            if int(row["label"]) == 1:
                rewritten = fn(str(row["text"]))
                examples.append(
                    {
                        "sample_id": row["sample_id"],
                        "strategy": name,
                        "original_text": row["text"],
                        "rewritten_text": rewritten,
                    }
                )
                rewritten_texts.append(rewritten)
            else:
                rewritten_texts.append(row["text"])
        df["text"] = rewritten_texts
        df["text_model"] = df["text"].map(compact_for_model)
        df["strategy"] = name
        df.to_csv(out_dir / f"test_{name}.csv", index=False)

    tf_df = test.copy()
    rewritten_texts = []
    for _, row in tf_df.iterrows():
        if int(row["label"]) == 1 and row["sample_id"] in source.index:
            rewritten = normalize_dialogue(source.loc[row["sample_id"], "textfooler_text"])
            examples.append(
                {
                    "sample_id": row["sample_id"],
                    "strategy": "textfooler_attack",
                    "original_text": row["text"],
                    "rewritten_text": rewritten,
                }
            )
            rewritten_texts.append(rewritten)
        else:
            rewritten_texts.append(row["text"])
    tf_df["text"] = rewritten_texts
    tf_df["text_model"] = tf_df["text"].map(compact_for_model)
    tf_df["strategy"] = "textfooler_attack"
    tf_df.to_csv(out_dir / "test_textfooler_attack.csv", index=False)

    pd.DataFrame(examples).groupby("strategy").head(3).to_csv(out_dir / "rewrite_examples.csv", index=False)
    write_json(
        out_dir / "robustness_dataset_card.json",
        {
            "base_split": str((processed_dir / "test.csv").resolve()),
            "strategies": {
                "original": "Unmodified original test set.",
                "textfooler_attack": "Use the workbook's TextFooler-attacked fraud dialogue for positive test samples; benign samples unchanged.",
                "trust_building": "Add official-sounding work order, identity and verification context while softening obvious risk terms.",
                "urgency_pressure": "Add time pressure and consequence framing while preserving the original fraud label.",
                "emotional_manipulation": "Add empathy, fear of loss and helpfulness framing.",
                "multi_round_escalation": "Split the inducement into additional context-building turns before action requests.",
                "semantic_paraphrase": "Replace surface fraud keywords with euphemisms while preserving intent.",
            },
            "label_policy": "Positive fraud labels are preserved after rewriting; synthetic benign test samples are kept unchanged in each strategy set.",
        },
    )
    print(f"Saved robustness datasets to {out_dir}")


if __name__ == "__main__":
    main()
