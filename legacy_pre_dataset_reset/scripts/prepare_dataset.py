from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from common import (
    FRAUD_COL,
    RANDOM_SEED,
    TEXTFOOLER_COL,
    compact_for_model,
    ensure_dir,
    normalize_dialogue,
    risk_keyword_counts,
    text_stats,
    write_json,
)


BENIGN_SCENARIOS = [
    ("深圳电讯", "套餐账单", "确认本月套餐用量和账单明细", "稍后可在官方营业厅查询"),
    ("东莞银行", "网点预约", "确认明天下午办理储蓄业务的排队时间", "到店携带本人证件即可"),
    ("京东客服", "普通物流", "确认商品配送时间和收件地址是否方便", "不涉及支付信息变更"),
    ("社区医院", "体检提醒", "提醒已预约的体检时间和注意事项", "如需改期可拨打公开电话"),
    ("物业服务中心", "维修回访", "确认上次报修的水管问题是否处理完毕", "记录满意度并结束通话"),
    ("航空客服", "航班通知", "告知航班登机口变更和到达时间", "建议通过官方 App 查看行程"),
    ("学校教务处", "课程通知", "提醒选修课教室调整和签到方式", "无需提交任何个人财务信息"),
    ("快递站点", "取件提醒", "确认包裹到站和可取件时段", "凭取件码到站领取"),
    ("图书馆", "借阅提醒", "提醒图书即将到期并说明续借方式", "登录学校系统自行续借"),
    ("保险客服", "保单咨询", "说明已购买保单的保障范围", "建议阅读合同条款后再决定"),
]

NAMES = ["王女士", "李先生", "张同学", "陈经理", "赵老师", "刘医生", "周师傅", "林小姐"]

SAFE_REPLIES = [
    "left: 为保护您的信息安全，本次通话只做风险提醒，请不要点击陌生入口，也不要向任何人提供账户资料。",
    "left: 涉及资金、身份信息或收款资料的事项，请您挂断后通过官方公开客服电话自行核实。",
    "left: 如需退款、贷款或投资咨询，请只在官方公开渠道办理，电话中不会收取费用。",
    "left: 我们不会通过私人联系方式索要资料，也不会要求您立即完成资金操作。",
    "left: 如果对方要求安装服务端或填写动态凭据，请先暂停操作并联系官方平台确认。",
]

RISK_HINTS = [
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
    "资料",
]

TRAIN_RATIO = 0.80


def make_benign_dialogue(i: int, positive_text: str | None = None) -> str:
    if positive_text:
        lines = normalize_dialogue(positive_text).splitlines()
        converted: list[str] = []
        replaced = 0
        for line in lines:
            if line.startswith("left:") and any(keyword in line for keyword in RISK_HINTS):
                converted.append(SAFE_REPLIES[(i + replaced) % len(SAFE_REPLIES)])
                replaced += 1
            elif line.startswith("right:") and replaced:
                converted.append("right: 明白，我会先通过官方渠道核实，不在电话中办理敏感事项。")
            else:
                converted.append(line)
        if replaced == 0:
            converted.extend(
                [
                    SAFE_REPLIES[i % len(SAFE_REPLIES)],
                    "right: 好的，我会注意核实来源。",
                    "left: 不客气，保护个人信息安全最重要。",
                ]
            )
        converted.append("left: 本次通话到这里结束，祝您生活愉快。")
        return "\n".join(converted)

    org, topic, reason, closing = BENIGN_SCENARIOS[i % len(BENIGN_SCENARIOS)]
    name = NAMES[(i * 7) % len(NAMES)]
    ticket = f"{(i * 37 + 1000) % 9000:04d}"
    day = ["今天", "明天", "本周五", "下周一", "本月底"][i % 5]
    return "\n".join(
        [
            f"left: 您好，这里是{org}，请问是{name}吗？",
            "right: 是的，请问有什么事情？",
            f"left: 这边来电是关于{topic}，工单编号是{ticket}，主要想和您{reason}。",
            "right: 可以，你说一下具体情况。",
            f"left: 信息已经通过官方渠道同步，您可以在{day}自行查看或到线下柜台咨询。",
            "right: 好的，我知道了。",
            f"left: {closing}。本次通话只用于通知和确认，不需要您现场办理任何额外流程。",
            "right: 明白，谢谢提醒。",
            "left: 不客气，祝您生活愉快。",
        ]
    )


def split_ids(ids: list[str], seed: int) -> dict[str, set[str]]:
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * TRAIN_RATIO)
    remaining = n - n_train
    n_valid = remaining // 2
    return {
        "train": set(shuffled[:n_train]),
        "valid": set(shuffled[n_train : n_train + n_valid]),
        "test": set(shuffled[n_train + n_valid :]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare supervised fraud-call datasets from the raw workbook.")
    parser.add_argument("--input", default="data/raw/TextFooler攻击后新的欺诈通话数据.xlsx")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)
    raw = pd.read_excel(args.input, sheet_name=0)
    missing = raw[[FRAUD_COL, TEXTFOOLER_COL]].isna().sum().to_dict()
    raw = raw.dropna(subset=[FRAUD_COL, TEXTFOOLER_COL]).reset_index(drop=True)
    raw[FRAUD_COL] = raw[FRAUD_COL].map(normalize_dialogue)
    raw[TEXTFOOLER_COL] = raw[TEXTFOOLER_COL].map(normalize_dialogue)

    positive_rows = []
    source_rows = []
    for i, row in raw.iterrows():
        sample_id = f"P{i:05d}"
        original = normalize_dialogue(row[FRAUD_COL])
        textfooler = normalize_dialogue(row[TEXTFOOLER_COL])
        positive_rows.append(
            {
                "sample_id": sample_id,
                "label": 1,
                "label_name": "fraud",
                "source": "excel_original_fraud",
                "text": original,
                "text_model": compact_for_model(original),
            }
        )
        source_rows.append(
            {
                "sample_id": sample_id,
                "original_text": original,
                "textfooler_text": textfooler,
            }
        )

    negative_rows = []
    for i, row in enumerate(positive_rows):
        text = make_benign_dialogue(i, row["text"])
        negative_rows.append(
            {
                "sample_id": f"N{i:05d}",
                "label": 0,
                "label_name": "benign",
                "source": "weak_benign_counterfactual",
                "text": text,
                "text_model": compact_for_model(text),
            }
        )

    all_df = pd.DataFrame(positive_rows + negative_rows)
    source_df = pd.DataFrame(source_rows)
    source_df.to_csv(out_dir / "positive_source_map.csv", index=False)

    pos_splits = split_ids([r["sample_id"] for r in positive_rows], args.seed)
    neg_splits = split_ids([r["sample_id"] for r in negative_rows], args.seed + 1)
    split_for_id = {}
    for split, ids in pos_splits.items():
        split_for_id.update({sid: split for sid in ids})
    for split, ids in neg_splits.items():
        split_for_id.update({sid: split for sid in ids})

    all_df["split"] = all_df["sample_id"].map(split_for_id)
    all_df = all_df.sort_values(["split", "label", "sample_id"]).reset_index(drop=True)
    all_df.to_csv(out_dir / "all_samples.csv", index=False)
    for split in ["train", "valid", "test"]:
        all_df[all_df["split"] == split].to_csv(out_dir / f"{split}.csv", index=False)

    audit = {
        "input_file": str(Path(args.input).resolve()),
        "sheet_shape_after_dropna": list(raw.shape),
        "missing_before_dropna": missing,
        "columns": list(raw.columns),
        "positive_count": len(positive_rows),
        "negative_count": len(negative_rows),
        "target_split_ratio": {"train": 8, "valid": 1, "test": 1},
        "label_distribution": all_df["label_name"].value_counts().to_dict(),
        "split_distribution": all_df.groupby(["split", "label_name"]).size().unstack(fill_value=0).to_dict(),
        "positive_text_stats": text_stats([r["text"] for r in positive_rows]),
        "textfooler_text_stats": text_stats(source_df["textfooler_text"].tolist()),
        "negative_text_stats": text_stats([r["text"] for r in negative_rows]),
        "positive_duplicate_count": int(raw[FRAUD_COL].duplicated().sum()),
        "textfooler_duplicate_count": int(raw[TEXTFOOLER_COL].duplicated().sum()),
        "positive_risk_keyword_counts": risk_keyword_counts([r["text"] for r in positive_rows]),
        "negative_risk_keyword_counts": risk_keyword_counts([r["text"] for r in negative_rows]),
        "limitation": "The workbook contains fraud and TextFooler-attacked fraud dialogues only. Benign calls are deterministic weak-supervision templates and must be reported as a limitation.",
    }
    write_json(out_dir / "audit_summary.json", audit)
    all_df.groupby(["split", "label_name"]).size().reset_index(name="count").to_csv(out_dir / "split_summary.csv", index=False)
    all_df.head(20).to_csv(out_dir / "sample_preview.csv", index=False)
    print(f"Saved processed data to {out_dir}")
    print(pd.DataFrame(audit["split_distribution"]).to_string())


if __name__ == "__main__":
    main()
