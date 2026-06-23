from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelRule:
    name: str
    keywords: tuple[str, ...]


FRAUD_TYPE_LABELS = [
    "benign",
    "loan_credit",
    "refund_after_sale",
    "investment_finance",
    "bank_account",
    "prize_lottery",
    "ecommerce_logistics",
    "identity_official",
    "housing_rental",
    "other_fraud",
]

RISK_ACTION_LABELS = [
    "benign",
    "credential_request",
    "link_install",
    "payment_transfer",
    "personal_info_request",
    "urgency_pressure",
    "trust_building",
    "other_risk",
]

FRAUD_TYPE_RULES = [
    LabelRule("loan_credit", ("贷款", "额度", "放款", "信用", "借款")),
    LabelRule("refund_after_sale", ("退款", "售后", "退费", "赔付", "理赔", "商品", "订单")),
    LabelRule("investment_finance", ("投资", "理财", "基金", "股票", "数字货币", "收益", "资产配置")),
    LabelRule("bank_account", ("银行", "账户", "交易", "银行卡", "冻结", "资金", "收款资料")),
    LabelRule("prize_lottery", ("中奖", "奖金", "彩票", "领奖", "奖品")),
    LabelRule("ecommerce_logistics", ("快递", "物流", "包裹", "京东", "淘宝", "配送")),
    LabelRule("identity_official", ("公安", "法院", "社保", "医保", "税务", "政府", "官方", "客服中心")),
    LabelRule("housing_rental", ("租房", "房源", "小区", "看房", "房产")),
]

RISK_ACTION_RULES = [
    LabelRule("credential_request", ("验证码", "动态凭据", "密码", "登录凭据", "口令")),
    LabelRule("link_install", ("链接", "下载", "APP", "安装", "办理入口", "服务端")),
    LabelRule("payment_transfer", ("转账", "汇款", "付款", "手续费", "保证金", "完成款项流程")),
    LabelRule("personal_info_request", ("身份证", "银行卡", "账号", "账户资料", "实名资料", "姓名", "联系电话")),
    LabelRule("urgency_pressure", ("立即", "尽快", "马上", "限时", "今天", "下班前", "过期", "资格失效")),
    LabelRule("trust_building", ("工号", "客服", "官方", "银行", "经理", "专员", "工单", "后台")),
]


def build_label_map(labels: list[str]) -> dict[str, int]:
    return {label: idx for idx, label in enumerate(labels)}


def infer_by_rules(text: str, rules: list[LabelRule], default_label: str) -> str:
    normalized = str(text)
    scores = []
    for rule in rules:
        count = sum(normalized.count(keyword) for keyword in rule.keywords)
        if count:
            scores.append((count, -rules.index(rule), rule.name))
    if not scores:
        return default_label
    scores.sort(reverse=True)
    return scores[0][2]


def infer_fraud_type(text: str, label: int) -> str:
    if int(label) == 0:
        return "benign"
    return infer_by_rules(text, FRAUD_TYPE_RULES, "other_fraud")


def infer_risk_action(text: str, label: int) -> str:
    if int(label) == 0:
        return "benign"
    return infer_by_rules(text, RISK_ACTION_RULES, "other_risk")


def auxiliary_label_maps() -> dict[str, dict[str, int]]:
    return {
        "fraud_type": build_label_map(FRAUD_TYPE_LABELS),
        "risk_action": build_label_map(RISK_ACTION_LABELS),
    }
