# 模型选择记录

## 当前结论

第一版实验采用两条可训练模型路线：

1. **MacBERT / Transformer 微调**：作为服务器主实验模型。
2. **字符级 TextCNN**：作为轻量可训练模型和本地/服务器对照模型。

TF-IDF 只作为后续传统 baseline，不作为主模型。

## 为什么选择 MacBERT

课程要求分类模型应来自相关论文或公开 GitHub 实现。当前默认 Transformer 配置使用：

```text
hfl/chinese-macbert-base
```

对应论文和实现：

- Paper: *Revisiting Pre-Trained Models for Chinese Natural Language Processing*
- Venue: Findings of EMNLP 2020
- GitHub: https://github.com/ymcui/MacBERT
- HuggingFace: https://huggingface.co/hfl/chinese-macbert-base

选择理由：

- 论文与中文 NLP 直接相关，属于课程允许的 2020-2025 EMNLP 范围。
- MacBERT 是中文预训练 Transformer，可通过监督微调构造二分类模型。
- HuggingFace 上已有公开模型权重，服务器可直接加载并微调。
- 本任务是中文虚假通话二分类，MacBERT 比 TF-IDF 更适合学习上下文语义和多轮话术表达。

## 为什么 ELCF 暂不作为第一版主模型

ELCF 面向多标签文本分类，依赖标签相关性和多标签监督信号。当前数据没有真实多标签字段，也没有明确诈骗类型标签，因此直接套用 ELCF 会引入较强伪标签假设。

因此本项目处理方式是：

- 第一版不强行实现 ELCF。
- 先完成 MacBERT / TextCNN 的监督二分类和 Fraud-R1 改写评测。
- 后续如果能构造诈骗类型、风险行为、诱导策略等辅助标签，再实现 ELCF-inspired 多任务模型。

## 当前实验分工

| 模型 | 作用 | 是否主实验 |
| --- | --- | --- |
| MacBERT Transformer 微调 | 服务器主模型，论文依据明确 | 是 |
| MacBERT + ELCF-inspired 多任务头 | 使用弱辅助标签预测诈骗场景和风险动作，测试多任务反馈是否改善二分类与鲁棒性 | 可选扩展 |
| TextCNN | 轻量可训练模型，对照实验 | 是 |
| TF-IDF + LR/SVM | 传统 baseline，流程 sanity check | 否 |
| ELCF-inspired 多任务模型 | 后续扩展，需要辅助标签 | 否 |

## ELCF-inspired 扩展如何落地

原始 ELCF 是多标签文本分类方法，本项目没有真实多标签标注，因此不能声称原样复现 ELCF。当前实现采用一个保守的扩展实验：

- 主任务：`fraud` / `benign` 二分类。
- 辅助任务 1：弱规则生成的 `fraud_type`，例如贷款、退款售后、投资理财、银行账户等。
- 辅助任务 2：弱规则生成的 `risk_action`，例如索要凭证、链接安装、转账付款、个人信息索取等。
- 模型结构：MacBERT 共享编码器 + 三个分类头。
- 损失函数：主任务交叉熵 + 两个辅助任务交叉熵的加权和。

这个扩展对应 ELCF 中“利用标签相关信息辅助分类”的思想，但由于辅助标签不是人工标注，它只能作为可选实验和消融分析，不能替代 MacBERT 主实验。

## 后续仍需调研

后续应继续从以下范围寻找更贴近任务的模型：

- ACL 2025 Main Papers
- ACL 2024 Main Conference Papers
- AAAI 2025 / AAAI 2024 Proceedings
- 2020-2025 年 ACL / EMNLP / AAAI 中的文本分类、对话分类、诈骗/钓鱼检测、鲁棒性检测、多任务学习论文

筛选标准：

- 是否有监督学习分类目标。
- 是否有公开 GitHub 实现。
- 是否适合中文或可迁移到中文。
- 是否适合二分类虚假通话检测。
- 是否需要额外标注或外部知识。
