from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class MultiTaskTransformer(nn.Module):
    def __init__(
        self,
        model_name_or_path: str | Path,
        num_fraud_types: int,
        num_interaction_strategies: int,
        num_call_types: int | None = None,
        dropout: float = 0.1,
        local_focus_enabled: bool = False,
        feedback_fusion_enabled: bool = False,
        uncertainty_weighting_enabled: bool = False,
        auxiliary_temperature: float = 1.0,
        label_cross_attention_enabled: bool = False,
        label_attention_window: int = 5,
        residual_fusion_enabled: bool = False,
        representation_residual_scale: float = 0.35,
        feedback_residual_enabled: bool = False,
        feedback_detach_enabled: bool = False,
        feedback_residual_scale: float = 0.25,
        direct_main_head_enabled: bool = False,
        direct_main_head_weight: float = 0.35,
        main_loss_type: str = "cross_entropy",
        focal_gamma: float = 1.5,
        focal_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(str(model_name_or_path), local_files_only=True)
        hidden_size = int(self.backbone.config.hidden_size)
        self.local_focus_enabled = bool(local_focus_enabled)
        self.feedback_fusion_enabled = bool(feedback_fusion_enabled)
        self.uncertainty_weighting_enabled = bool(uncertainty_weighting_enabled)
        self.auxiliary_temperature = max(float(auxiliary_temperature), 1e-6)
        self.label_cross_attention_enabled = bool(label_cross_attention_enabled)
        self.residual_fusion_enabled = bool(residual_fusion_enabled)
        self.representation_residual_scale = float(representation_residual_scale)
        self.feedback_residual_enabled = bool(feedback_residual_enabled)
        self.feedback_detach_enabled = bool(feedback_detach_enabled)
        self.feedback_residual_scale = float(feedback_residual_scale)
        self.direct_main_head_enabled = bool(direct_main_head_enabled)
        self.direct_main_head_weight = min(max(float(direct_main_head_weight), 0.0), 1.0)
        self.main_loss_type = str(main_loss_type)
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = focal_alpha if focal_alpha is None else float(focal_alpha)
        self.dropout = nn.Dropout(dropout)

        if self.local_focus_enabled:
            self.local_scorer = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1),
            )
            self.fusion_gate = nn.Linear(hidden_size * 2, hidden_size)
        else:
            self.local_scorer = None
            self.fusion_gate = None

        if self.residual_fusion_enabled:
            self.local_residual_projection = nn.Linear(hidden_size * 2, hidden_size)
            self.local_residual_norm = nn.LayerNorm(hidden_size)
        else:
            self.local_residual_projection = None
            self.local_residual_norm = None

        if self.label_cross_attention_enabled:
            self.cross_text_projection = nn.Linear(hidden_size, hidden_size)
            self.cross_label_projection = nn.Linear(hidden_size, hidden_size)
            kernel_size = max(1, int(label_attention_window))
            if kernel_size % 2 == 0:
                kernel_size += 1
            self.cross_score_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2)
            self.label_cross_projection = nn.Linear(hidden_size * 2, hidden_size)
            self.label_cross_norm = nn.LayerNorm(hidden_size)
        else:
            self.cross_text_projection = None
            self.cross_label_projection = None
            self.cross_score_conv = None
            self.label_cross_projection = None
            self.label_cross_norm = None

        self.main_classifier = nn.Linear(hidden_size, 2)
        self.direct_main_classifier = nn.Linear(hidden_size, 2) if self.direct_main_head_enabled else None
        self.fraud_type_classifier = nn.Linear(hidden_size, num_fraud_types)
        self.interaction_strategy_classifier = nn.Linear(hidden_size, num_interaction_strategies)
        self.call_type_classifier = nn.Linear(hidden_size, num_call_types) if num_call_types else None

        if self.feedback_fusion_enabled:
            feedback_size = num_fraud_types + num_interaction_strategies
            if num_call_types:
                feedback_size += num_call_types
            self.feedback_projection = nn.Linear(feedback_size, hidden_size)
            self.feedback_gate = nn.Linear(hidden_size * 2, hidden_size)
            self.feedback_norm = nn.LayerNorm(hidden_size) if self.feedback_residual_enabled else None
        else:
            self.feedback_projection = None
            self.feedback_gate = None
            self.feedback_norm = None

        if self.uncertainty_weighting_enabled:
            log_vars = {
                "main_loss": nn.Parameter(torch.zeros(1)),
                "fraud_type_loss": nn.Parameter(torch.zeros(1)),
                "interaction_strategy_loss": nn.Parameter(torch.zeros(1)),
            }
            if self.call_type_classifier is not None:
                log_vars["call_type_loss"] = nn.Parameter(torch.zeros(1))
            self.log_vars = nn.ParameterDict(log_vars)
        else:
            self.log_vars = None

        self.loss_fn = nn.CrossEntropyLoss()

    def pooled_output(self, outputs) -> torch.Tensor:
        if getattr(outputs, "pooler_output", None) is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0]

    def masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(values.dtype).unsqueeze(-1)
        summed = (values * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        return summed / counts

    def text_token_mask(
        self,
        attention_mask: torch.Tensor | None,
        token_type_ids: torch.Tensor | None,
        label_token_mask: torch.Tensor | None,
        sequence_output: torch.Tensor,
    ) -> torch.Tensor:
        if attention_mask is None:
            mask = sequence_output.new_ones(sequence_output.shape[:2], dtype=torch.bool)
        else:
            mask = attention_mask > 0
        if token_type_ids is not None and label_token_mask is not None:
            mask = mask & (token_type_ids == 0)
        elif label_token_mask is not None:
            mask = mask & ~(label_token_mask > 0)
        return mask

    def local_focus_pooling(
        self,
        sequence_output: torch.Tensor,
        global_repr: torch.Tensor,
        attention_mask: torch.Tensor | None,
        token_type_ids: torch.Tensor | None = None,
        label_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.local_focus_enabled or self.local_scorer is None:
            return global_repr, None

        valid_mask = self.text_token_mask(attention_mask, token_type_ids, label_token_mask, sequence_output)
        global_context = global_repr.unsqueeze(1).expand(-1, sequence_output.size(1), -1)
        local_scores = self.local_scorer(torch.cat([sequence_output, global_context], dim=-1)).squeeze(-1)
        local_scores = local_scores.masked_fill(~valid_mask, torch.finfo(local_scores.dtype).min)
        local_weights = torch.softmax(local_scores, dim=-1)
        local_weights = local_weights * valid_mask.to(local_weights.dtype)
        local_weights = local_weights / local_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        local_repr = torch.bmm(local_weights.unsqueeze(1), sequence_output).squeeze(1)
        return local_repr, local_weights

    def fuse_global_local(self, global_repr: torch.Tensor, local_repr: torch.Tensor) -> torch.Tensor:
        if not self.local_focus_enabled:
            return global_repr
        if self.residual_fusion_enabled and self.local_residual_projection is not None and self.local_residual_norm is not None:
            residual = torch.tanh(self.local_residual_projection(torch.cat([global_repr, local_repr], dim=-1)))
            return self.local_residual_norm(global_repr + self.representation_residual_scale * residual)
        if self.fusion_gate is None:
            return global_repr
        gate = torch.sigmoid(self.fusion_gate(torch.cat([global_repr, local_repr], dim=-1)))
        return gate * global_repr + (1.0 - gate) * local_repr

    def label_cross_attention_pooling(
        self,
        sequence_output: torch.Tensor,
        attention_mask: torch.Tensor | None,
        token_type_ids: torch.Tensor | None,
        label_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if (
            not self.label_cross_attention_enabled
            or self.cross_text_projection is None
            or self.cross_label_projection is None
            or label_token_mask is None
        ):
            return None, None

        label_mask = label_token_mask > 0
        if not bool(label_mask.any()):
            return None, None
        text_mask = self.text_token_mask(attention_mask, token_type_ids, label_token_mask, sequence_output)
        text_query = self.cross_text_projection(sequence_output)
        label_key = self.cross_label_projection(sequence_output)
        compatibility = torch.bmm(text_query, label_key.transpose(1, 2)) / math.sqrt(float(text_query.size(-1)))
        compatibility = compatibility.masked_fill(~label_mask.unsqueeze(1), torch.finfo(compatibility.dtype).min)
        token_scores = torch.logsumexp(compatibility, dim=-1)
        token_scores = token_scores.masked_fill(~text_mask, 0.0)
        if self.cross_score_conv is not None:
            token_scores = F.relu(self.cross_score_conv(token_scores.unsqueeze(1))).squeeze(1)
        token_scores = token_scores.masked_fill(~text_mask, torch.finfo(token_scores.dtype).min)
        weights = torch.softmax(token_scores, dim=-1)
        weights = weights * text_mask.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        label_aware_repr = torch.bmm(weights.unsqueeze(1), sequence_output).squeeze(1)
        return label_aware_repr, weights

    def fuse_label_cross_attention(
        self,
        shared_repr: torch.Tensor,
        label_aware_repr: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            label_aware_repr is None
            or not self.label_cross_attention_enabled
            or self.label_cross_projection is None
            or self.label_cross_norm is None
        ):
            return shared_repr
        residual = torch.tanh(self.label_cross_projection(torch.cat([shared_repr, label_aware_repr], dim=-1)))
        return self.label_cross_norm(shared_repr + self.representation_residual_scale * residual)

    def apply_task_feedback(
        self,
        shared_repr: torch.Tensor,
        fraud_type_logits: torch.Tensor,
        interaction_strategy_logits: torch.Tensor,
        call_type_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.feedback_fusion_enabled or self.feedback_projection is None or self.feedback_gate is None:
            return shared_repr
        fraud_source = fraud_type_logits.detach() if self.feedback_detach_enabled else fraud_type_logits
        interaction_source = interaction_strategy_logits.detach() if self.feedback_detach_enabled else interaction_strategy_logits
        feedback_parts = [
            torch.softmax(fraud_source / self.auxiliary_temperature, dim=-1),
            torch.softmax(interaction_source / self.auxiliary_temperature, dim=-1),
        ]
        if call_type_logits is not None:
            call_source = call_type_logits.detach() if self.feedback_detach_enabled else call_type_logits
            feedback_parts.append(torch.softmax(call_source / self.auxiliary_temperature, dim=-1))
        feedback_repr = torch.tanh(self.feedback_projection(torch.cat(feedback_parts, dim=-1)))
        gate = torch.sigmoid(self.feedback_gate(torch.cat([shared_repr, feedback_repr], dim=-1)))
        if self.feedback_residual_enabled and self.feedback_norm is not None:
            return self.feedback_norm(shared_repr + self.feedback_residual_scale * gate * feedback_repr)
        return gate * shared_repr + (1.0 - gate) * feedback_repr

    def classification_loss(self, logits: torch.Tensor, labels: torch.Tensor, loss_type: str | None = None) -> torch.Tensor:
        selected_loss = (loss_type or self.main_loss_type).lower()
        if selected_loss in {"focal", "focal_loss"}:
            ce_loss = F.cross_entropy(logits, labels, reduction="none")
            pt = torch.exp(-ce_loss)
            loss = ((1.0 - pt) ** self.focal_gamma) * ce_loss
            if self.focal_alpha is not None and logits.size(-1) == 2:
                alpha = torch.as_tensor(self.focal_alpha, dtype=logits.dtype, device=logits.device)
                alpha_t = torch.where(labels == 1, alpha, 1.0 - alpha)
                loss = alpha_t * loss
            return loss.mean()
        return self.loss_fn(logits, labels)

    def combine_losses(
        self,
        losses: dict[str, torch.Tensor],
        main_loss_weight: float,
        fraud_type_loss_weight: float,
        interaction_strategy_loss_weight: float,
        call_type_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        weight_map = {
            "main_loss": float(main_loss_weight),
            "fraud_type_loss": float(fraud_type_loss_weight),
            "interaction_strategy_loss": float(interaction_strategy_loss_weight),
            "call_type_loss": float(call_type_loss_weight),
        }
        if self.uncertainty_weighting_enabled and self.log_vars is not None:
            total_loss = next(iter(losses.values())).new_zeros(())
            for name, loss_value in losses.items():
                base_weight = weight_map[name]
                if base_weight <= 0.0:
                    continue
                log_var = self.log_vars[name]
                total_loss = total_loss + base_weight * (0.5 * torch.exp(-log_var) * loss_value + 0.5 * log_var)
            return total_loss

        total_loss = next(iter(losses.values())).new_zeros(())
        for name, loss_value in losses.items():
            total_loss = total_loss + weight_map[name] * loss_value
        return total_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        label_token_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        fraud_type_labels: torch.Tensor | None = None,
        interaction_strategy_labels: torch.Tensor | None = None,
        call_type_labels: torch.Tensor | None = None,
        main_loss_weight: float = 1.0,
        fraud_type_loss_weight: float = 0.2,
        interaction_strategy_loss_weight: float = 0.2,
        call_type_loss_weight: float = 0.0,
        main_loss_type: str | None = None,
    ) -> dict[str, Any]:
        inputs: dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**inputs)
        pooled = self.dropout(self.pooled_output(outputs))
        sequence_output = outputs.last_hidden_state
        local_repr, local_weights = self.local_focus_pooling(sequence_output, pooled, attention_mask, token_type_ids, label_token_mask)
        shared_repr = self.fuse_global_local(pooled, local_repr)
        label_aware_repr, label_cross_weights = self.label_cross_attention_pooling(
            sequence_output,
            attention_mask,
            token_type_ids,
            label_token_mask,
        )
        shared_repr = self.fuse_label_cross_attention(shared_repr, label_aware_repr)

        fraud_type_repr = self.dropout(local_repr if self.local_focus_enabled else shared_repr)
        interaction_repr = self.dropout(shared_repr)
        fraud_type_logits = self.fraud_type_classifier(fraud_type_repr)
        interaction_strategy_logits = self.interaction_strategy_classifier(interaction_repr)
        call_type_logits = self.call_type_classifier(interaction_repr) if self.call_type_classifier is not None else None
        main_repr = self.apply_task_feedback(shared_repr, fraud_type_logits, interaction_strategy_logits, call_type_logits)
        main_logits = self.main_classifier(self.dropout(main_repr))
        if self.direct_main_classifier is not None:
            direct_logits = self.direct_main_classifier(self.dropout(pooled))
            main_logits = (1.0 - self.direct_main_head_weight) * main_logits + self.direct_main_head_weight * direct_logits

        loss = None
        losses: dict[str, torch.Tensor] = {}
        if labels is not None:
            losses["main_loss"] = self.classification_loss(main_logits, labels, main_loss_type)
        if fraud_type_labels is not None:
            losses["fraud_type_loss"] = self.loss_fn(fraud_type_logits, fraud_type_labels)
        if interaction_strategy_labels is not None:
            losses["interaction_strategy_loss"] = self.loss_fn(interaction_strategy_logits, interaction_strategy_labels)
        if call_type_logits is not None and call_type_labels is not None:
            losses["call_type_loss"] = self.loss_fn(call_type_logits, call_type_labels)
        if losses:
            loss = self.combine_losses(
                losses,
                main_loss_weight=main_loss_weight,
                fraud_type_loss_weight=fraud_type_loss_weight,
                interaction_strategy_loss_weight=interaction_strategy_loss_weight,
                call_type_loss_weight=call_type_loss_weight,
            )

        local_focus_entropy = None
        if local_weights is not None:
            entropy = -(local_weights * local_weights.clamp_min(1e-6).log()).sum(dim=-1)
            local_focus_entropy = entropy.mean()

        label_cross_attention_entropy = None
        if label_cross_weights is not None:
            entropy = -(label_cross_weights * label_cross_weights.clamp_min(1e-6).log()).sum(dim=-1)
            label_cross_attention_entropy = entropy.mean()

        uncertainty = {}
        if self.uncertainty_weighting_enabled and self.log_vars is not None:
            uncertainty = {name: round(float(torch.exp(param.detach()).item()), 6) for name, param in self.log_vars.items()}

        return {
            "loss": loss,
            "losses": losses,
            "logits": main_logits,
            "fraud_type_logits": fraud_type_logits,
            "interaction_strategy_logits": interaction_strategy_logits,
            "call_type_logits": call_type_logits,
            "local_focus_entropy": local_focus_entropy,
            "label_cross_attention_entropy": label_cross_attention_entropy,
            "uncertainty": uncertainty,
        }
