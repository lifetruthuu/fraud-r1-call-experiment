from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class MultiTaskTransformer(nn.Module):
    def __init__(
        self,
        model_name_or_path: str | Path,
        num_fraud_types: int,
        num_risk_actions: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(str(model_name_or_path))
        hidden_size = int(self.backbone.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.main_classifier = nn.Linear(hidden_size, 2)
        self.fraud_type_classifier = nn.Linear(hidden_size, num_fraud_types)
        self.risk_action_classifier = nn.Linear(hidden_size, num_risk_actions)
        self.loss_fn = nn.CrossEntropyLoss()

    def pooled_output(self, outputs) -> torch.Tensor:
        if getattr(outputs, "pooler_output", None) is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        fraud_type_labels: torch.Tensor | None = None,
        risk_action_labels: torch.Tensor | None = None,
        main_loss_weight: float = 1.0,
        fraud_type_loss_weight: float = 0.25,
        risk_action_loss_weight: float = 0.25,
    ) -> dict[str, Any]:
        inputs: dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**inputs)
        pooled = self.dropout(self.pooled_output(outputs))
        main_logits = self.main_classifier(pooled)
        fraud_type_logits = self.fraud_type_classifier(pooled)
        risk_action_logits = self.risk_action_classifier(pooled)

        loss = None
        losses: dict[str, torch.Tensor] = {}
        if labels is not None:
            losses["main_loss"] = self.loss_fn(main_logits, labels)
        if fraud_type_labels is not None:
            losses["fraud_type_loss"] = self.loss_fn(fraud_type_logits, fraud_type_labels)
        if risk_action_labels is not None:
            losses["risk_action_loss"] = self.loss_fn(risk_action_logits, risk_action_labels)
        if losses:
            loss = (
                main_loss_weight * losses.get("main_loss", 0)
                + fraud_type_loss_weight * losses.get("fraud_type_loss", 0)
                + risk_action_loss_weight * losses.get("risk_action_loss", 0)
            )

        return {
            "loss": loss,
            "losses": losses,
            "logits": main_logits,
            "fraud_type_logits": fraud_type_logits,
            "risk_action_logits": risk_action_logits,
        }
