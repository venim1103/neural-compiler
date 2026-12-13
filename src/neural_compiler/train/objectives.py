"""Masked SFT and GRPO execution-reward training objectives for P2/P3.

Both objectives operate directly on `TrajectoryRecord` batches and strictly
zero out loss contributions on prompt tokens and injected `<tool_response>`
turns (`loss_mask == 0`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel

from neural_compiler.eval.trajectories import TrajectoryRecord


@dataclass(frozen=True)
class SFTLossOutput:
    """Result of one masked causal-LM SFT loss computation."""

    loss: torch.Tensor
    active_tokens: int
    mean_nll: float


@dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for group-relative policy optimization (GRPO)."""

    clip_eps: float = 0.2
    kl_beta: float = 0.0
    adv_eps: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.clip_eps, bool)
            or not isinstance(self.clip_eps, (int, float))
            or not math.isfinite(self.clip_eps)
            or self.clip_eps <= 0.0
        ):
            raise ValueError("clip_eps must be a finite positive number")
        if (
            isinstance(self.kl_beta, bool)
            or not isinstance(self.kl_beta, (int, float))
            or not math.isfinite(self.kl_beta)
            or self.kl_beta < 0.0
        ):
            raise ValueError("kl_beta must be a finite nonnegative number")
        if (
            isinstance(self.adv_eps, bool)
            or not isinstance(self.adv_eps, (int, float))
            or not math.isfinite(self.adv_eps)
            or self.adv_eps <= 0.0
        ):
            raise ValueError("adv_eps must be a finite positive number")


@dataclass(frozen=True)
class GRPOLossOutput:
    """Result and diagnostics of one masked GRPO surrogate loss step."""

    loss: torch.Tensor
    active_tokens: int
    mean_advantage: float
    mean_ratio: float
    clip_fraction: float
    mean_kl: float


def _model_device(model: PreTrainedModel) -> torch.device:
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _validate_trainable_record(record: TrajectoryRecord) -> None:
    if not isinstance(record, TrajectoryRecord):
        raise TypeError("Expected TrajectoryRecord instances")
    if len(record.token_ids) < 2:
        raise ValueError(
            f"Trajectory {record.case_id!r} must have at least 2 tokens for causal LM loss"
        )
    if record.loss_mask[0] != 0:
        raise ValueError(
            f"Trajectory {record.case_id!r} cannot supervise token index 0 (no prefix)"
        )


def _target_logprobs(
    model: PreTrainedModel,
    token_ids: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Compute float32 next-token log-probabilities for positions `1 .. L-1`."""
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    outputs = model(input_ids=ids[:, :-1], use_cache=False)
    log_probs = F.log_softmax(outputs.logits[0].to(dtype=torch.float32), dim=-1)
    targets = ids[0, 1:].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


def masked_sft_loss(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
) -> SFTLossOutput:
    """Compute token-averaged causal NLL strictly over `loss_mask == 1` positions."""
    if not records:
        raise ValueError("masked_sft_loss requires at least one trajectory record")
    device = _model_device(model)
    total_nll: torch.Tensor | None = None
    total_active = 0

    for record in records:
        _validate_trainable_record(record)
        shift_mask = torch.tensor(
            record.loss_mask[1:], dtype=torch.bool, device=device
        )
        active = int(shift_mask.sum().item())
        if active == 0:
            continue
        token_lps = _target_logprobs(model, record.token_ids, device)
        nll_sum = -token_lps[shift_mask].sum()
        total_nll = nll_sum if total_nll is None else total_nll + nll_sum
        total_active += active

    if total_active == 0 or total_nll is None:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")

    loss = total_nll / float(total_active)
    return SFTLossOutput(
        loss=loss,
        active_tokens=total_active,
        mean_nll=float(loss.detach().item()),
    )


def compute_group_advantages(
    records: Sequence[TrajectoryRecord],
    *,
    adv_eps: float = 1e-6,
) -> tuple[float, ...]:
    """Compute per-case group-normalized GRPO advantages with zero-variance guard."""
    if not records:
        raise ValueError("compute_group_advantages requires at least one record")
    if (
        isinstance(adv_eps, bool)
        or not isinstance(adv_eps, (int, float))
        or not math.isfinite(adv_eps)
        or adv_eps <= 0.0
    ):
        raise ValueError("adv_eps must be a finite positive number")

    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, TrajectoryRecord):
            raise TypeError("Expected TrajectoryRecord instances")
        groups.setdefault(record.case_id, []).append(index)

    advantages = [0.0] * len(records)
    for indices in groups.values():
        rewards = [records[idx].reward for idx in indices]
        mean = sum(rewards) / len(rewards)
        variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(variance)
        if std < adv_eps:
            for idx in indices:
                advantages[idx] = 0.0
        else:
            denom = std + adv_eps
            for idx, reward in zip(indices, rewards):
                advantages[idx] = (reward - mean) / denom
    return tuple(advantages)


def grpo_loss(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    config: GRPOConfig = GRPOConfig(),
    *,
    ref_model: PreTrainedModel | None = None,
) -> GRPOLossOutput:
    """Compute masked clipped GRPO surrogate loss with optional Schulman k3 KL."""
    if not records:
        raise ValueError("grpo_loss requires at least one trajectory record")
    if not isinstance(config, GRPOConfig):
        raise TypeError("config must be a GRPOConfig instance")
    if config.kl_beta > 0.0 and ref_model is None:
        raise ValueError("kl_beta > 0 requires a reference model (`ref_model`)")

    advantages = compute_group_advantages(records, adv_eps=config.adv_eps)
    device = _model_device(model)
    ref_device = None if ref_model is None else _model_device(ref_model)

    total_loss: torch.Tensor | None = None
    total_active = 0
    ratio_sum = 0.0
    clipped_count = 0
    kl_sum = 0.0

    for record, adv in zip(records, advantages):
        _validate_trainable_record(record)
        shift_mask_list = record.loss_mask[1:]
        active_indices = [idx for idx, bit in enumerate(shift_mask_list) if bit == 1]
        if not active_indices:
            continue

        old_lp_values: list[float] = []
        for idx in active_indices:
            lp = record.token_logprobs[idx + 1]
            if lp is None:
                raise ValueError(
                    f"Trajectory {record.case_id!r} missing old logprob at active token {idx + 1}"
                )
            old_lp_values.append(float(lp))

        shift_mask = torch.tensor(shift_mask_list, dtype=torch.bool, device=device)
        new_lp = _target_logprobs(model, record.token_ids, device)[shift_mask]
        old_lp = torch.tensor(old_lp_values, dtype=torch.float32, device=device)

        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        low = 1.0 - config.clip_eps
        high = 1.0 + config.clip_eps
        clipped_ratio = torch.clamp(ratio, low, high)

        adv_tensor = torch.tensor(adv, dtype=torch.float32, device=device)
        surr_unclipped = ratio * adv_tensor
        surr_clipped = clipped_ratio * adv_tensor
        per_token_loss = -torch.minimum(surr_unclipped, surr_clipped)

        if config.kl_beta > 0.0 and ref_model is not None and ref_device is not None:
            with torch.no_grad():
                ref_mask = (
                    shift_mask
                    if ref_device == device
                    else shift_mask.to(device=ref_device)
                )
                ref_lp = _target_logprobs(ref_model, record.token_ids, ref_device)[
                    ref_mask
                ].to(device=device)
            log_diff = (ref_lp - new_lp).clamp(-20.0, 20.0)
            kl = torch.exp(log_diff) - log_diff - 1.0
            per_token_loss = per_token_loss + config.kl_beta * kl
            kl_sum += float(kl.detach().sum().item())

        active = len(active_indices)
        record_sum = per_token_loss.sum()
        total_loss = record_sum if total_loss is None else total_loss + record_sum
        total_active += active
        ratio_sum += float(ratio.detach().sum().item())
        clipped_count += int(
            ((ratio.detach() < low) | (ratio.detach() > high)).sum().item()
        )

    if total_active == 0 or total_loss is None:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")

    loss = total_loss / float(total_active)
    return GRPOLossOutput(
        loss=loss,
        active_tokens=total_active,
        mean_advantage=sum(advantages) / len(advantages),
        mean_ratio=ratio_sum / float(total_active),
        clip_fraction=clipped_count / float(total_active),
        mean_kl=kl_sum / float(total_active),
    )


__all__ = [
    "GRPOConfig",
    "GRPOLossOutput",
    "SFTLossOutput",
    "compute_group_advantages",
    "grpo_loss",
    "masked_sft_loss",
]
