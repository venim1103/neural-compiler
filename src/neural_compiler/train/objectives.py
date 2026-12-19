"""Masked SFT and GRPO execution-reward training objectives for P2/P3.

Both objectives operate directly on `TrajectoryRecord` batches and strictly
zero out loss contributions on prompt tokens and injected `<tool_response>`
turns (`loss_mask == 0`). Per-sequence backward helpers (`masked_sft_backward`
and `grpo_backward`) keep only one sequence's activation graph live at a time
and compute chunked float32 cross-entropy strictly on unmasked positions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from neural_compiler.bridge.native import ALL_LANGUAGES
from neural_compiler.eval.trajectories import TrajectoryRecord

_LOGIT_CHUNK_TOKENS = 128
_ROUTING_LANG_RE = re.compile(r"<parameter=language>\s*([A-Za-z]+)\s*</parameter>")


@dataclass(frozen=True)
class SFTLossOutput:
    """Result of one masked causal-LM SFT loss computation."""

    loss: torch.Tensor
    active_tokens: int
    mean_nll: float
    routing_tokens: int = 0
    mean_routing_nll: float | None = None


@dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for group-relative policy optimization (GRPO)."""

    clip_eps: float = 0.2
    kl_beta: float = 0.0
    adv_eps: float = 1e-6
    adv_std_floor: float = 0.0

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
        if (
            isinstance(self.adv_std_floor, bool)
            or not isinstance(self.adv_std_floor, (int, float))
            or not math.isfinite(self.adv_std_floor)
            or self.adv_std_floor < 0.0
        ):
            raise ValueError("adv_std_floor must be a finite nonnegative number")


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


def _input_device(model: PreTrainedModel) -> torch.device:
    """Return the embedding device for sharded `device_map=\"auto\"` models."""
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            for param in emb.parameters():
                return param.device
    return _model_device(model)


def _validate_loss_scale(loss_scale: float) -> float:
    if (
        isinstance(loss_scale, bool)
        or not isinstance(loss_scale, (int, float))
        or not math.isfinite(loss_scale)
        or loss_scale <= 0.0
    ):
        raise ValueError("loss_scale must be a finite positive number")
    return float(loss_scale)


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


def _active_target_logprobs(
    model: PreTrainedModel,
    token_ids: tuple[int, ...],
    active_positions: Sequence[int],
    *,
    chunk_tokens: int = _LOGIT_CHUNK_TOKENS,
) -> torch.Tensor:
    """Compute float32 next-token log-probabilities strictly at `active_positions`.

    Places `input_ids` on the embedding device and computes chunked fused
    cross-entropy on `outputs.logits.device`, avoiding full-sequence fp32 logit
    allocation and working seamlessly across multi-GPU `device_map=\"auto\"`.
    """
    in_device = _input_device(model)
    ids = torch.tensor([token_ids], dtype=torch.long, device=in_device)
    outputs = model(input_ids=ids[:, :-1], use_cache=False)
    logits = outputs.logits[0]
    out_device = logits.device
    if not active_positions:
        return torch.empty(0, dtype=torch.float32, device=out_device)

    pos_tensor = torch.tensor(active_positions, dtype=torch.long, device=out_device)
    active_logits = logits.index_select(0, pos_tensor)
    active_targets = torch.tensor(
        [token_ids[idx + 1] for idx in active_positions],
        dtype=torch.long,
        device=out_device,
    )
    if active_logits.shape[0] <= chunk_tokens:
        return -F.cross_entropy(
            active_logits.to(dtype=torch.float32),
            active_targets,
            reduction="none",
        )
    chunks: list[torch.Tensor] = []
    for start in range(0, active_logits.shape[0], chunk_tokens):
        end = start + chunk_tokens
        chunks.append(
            -F.cross_entropy(
                active_logits[start:end].to(dtype=torch.float32),
                active_targets[start:end],
                reduction="none",
            )
        )
    return torch.cat(chunks, dim=0)


def _validate_routing_token_weight(weight: float) -> float:
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 1.0
    ):
        raise ValueError("routing_token_weight must be a finite number >= 1.0")
    return float(weight)


def build_routing_token_weights(
    record: TrajectoryRecord,
    tokenizer: PreTrainedTokenizerBase,
    *,
    routing_token_weight: float = 1.0,
) -> tuple[float, ...]:
    """Return per-token SFT loss weights upweighting `<parameter=language>` tier tokens.

    Weights align 1-to-1 with `record.token_ids` and `record.loss_mask`:
    - `0.0` on masked tokens (`loss_mask == 0` or index 0),
    - `routing_token_weight` on active assistant tokens overlapping the language name
      inside `<parameter=language>\\s*<lang>\\s*</parameter>` (for valid tiers in
      `ALL_LANGUAGES`),
    - `1.0` on all other active assistant tokens.
    """
    if not isinstance(record, TrajectoryRecord):
        raise TypeError("Expected TrajectoryRecord instance")
    weight = _validate_routing_token_weight(routing_token_weight)
    n_tokens = len(record.token_ids)
    weights = [
        1.0 if idx > 0 and record.loss_mask[idx] == 1 else 0.0
        for idx in range(n_tokens)
    ]
    if weight == 1.0 or n_tokens < 2:
        return tuple(weights)

    idx = 1
    while idx < n_tokens:
        if record.loss_mask[idx] != 1:
            idx += 1
            continue
        seg_start = idx
        while idx < n_tokens and record.loss_mask[idx] == 1:
            idx += 1
        seg_end = idx

        pieces: list[str] = []
        spans: list[tuple[int, int, int]] = []
        cursor = 0
        for tok_idx in range(seg_start, seg_end):
            piece = tokenizer.decode(
                [record.token_ids[tok_idx]], skip_special_tokens=False
            )
            pieces.append(piece)
            next_cursor = cursor + len(piece)
            spans.append((cursor, next_cursor, tok_idx))
            cursor = next_cursor
        seg_text = "".join(pieces)
        for match in _ROUTING_LANG_RE.finditer(seg_text):
            if match.group(1) not in ALL_LANGUAGES:
                continue
            lang_start, lang_end = match.span(1)
            for char_start, char_end, tok_idx in spans:
                if char_start < lang_end and char_end > lang_start:
                    weights[tok_idx] = weight
    return tuple(weights)


def _extract_active_weights(
    record: TrajectoryRecord,
    active_positions: Sequence[int],
    rec_weights: Sequence[float] | None,
) -> tuple[list[float] | None, float]:
    if rec_weights is None:
        return None, float(len(active_positions))
    if len(rec_weights) != len(record.token_ids):
        raise ValueError(
            f"token_weights length ({len(rec_weights)}) must match "
            f"record.token_ids length ({len(record.token_ids)}) for {record.case_id!r}"
        )
    active_weights: list[float] = []
    weight_sum = 0.0
    for idx in active_positions:
        raw = rec_weights[idx + 1]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
            or raw < 0.0
        ):
            raise ValueError(
                f"Token weight at position {idx + 1} for {record.case_id!r} "
                "must be a finite nonnegative number"
            )
        w = float(raw)
        active_weights.append(w)
        weight_sum += w
    return active_weights, weight_sum


def masked_sft_loss(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    *,
    token_weights: Sequence[Sequence[float]] | None = None,
) -> SFTLossOutput:
    """Compute token-averaged causal NLL strictly over `loss_mask == 1` positions."""
    if not records:
        raise ValueError("masked_sft_loss requires at least one trajectory record")
    if token_weights is not None and len(token_weights) != len(records):
        raise ValueError(
            f"token_weights length ({len(token_weights)}) must match records length ({len(records)})"
        )
    total_nll: torch.Tensor | None = None
    total_active = 0
    total_weight = 0.0
    routing_tokens = 0
    routing_nll_sum = 0.0

    for rec_idx, record in enumerate(records):
        _validate_trainable_record(record)
        active_positions = [
            idx for idx, bit in enumerate(record.loss_mask[1:]) if bit == 1
        ]
        if not active_positions:
            continue
        rec_weights = None if token_weights is None else token_weights[rec_idx]
        active_weights, rec_weight_sum = _extract_active_weights(
            record, active_positions, rec_weights
        )
        token_lps = _active_target_logprobs(model, record.token_ids, active_positions)
        if active_weights is None:
            nll_sum = -token_lps.sum()
        else:
            w_tensor = torch.tensor(
                active_weights, dtype=torch.float32, device=token_lps.device
            )
            nll_sum = (-token_lps * w_tensor).sum()
            routing_mask = w_tensor > 1.0
            if bool(routing_mask.any().item()):
                routing_tokens += int(routing_mask.sum().item())
                routing_nll_sum += float(
                    (-token_lps.detach()[routing_mask]).sum().item()
                )
        total_nll = nll_sum if total_nll is None else total_nll + nll_sum
        total_active += len(active_positions)
        total_weight += rec_weight_sum

    if total_active == 0 or total_nll is None:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")
    if total_weight <= 0.0:
        raise ValueError("Batch contains zero total active token weight")

    loss = total_nll / total_weight
    return SFTLossOutput(
        loss=loss,
        active_tokens=total_active,
        mean_nll=float(loss.detach().item()),
        routing_tokens=routing_tokens,
        mean_routing_nll=(
            None if routing_tokens == 0 else routing_nll_sum / float(routing_tokens)
        ),
    )


def masked_sft_backward(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    *,
    loss_scale: float = 1.0,
    token_weights: Sequence[Sequence[float]] | None = None,
) -> SFTLossOutput:
    """Accumulate exact masked-SFT gradients one sequence at a time to bound VRAM."""
    if not records:
        raise ValueError("masked_sft_backward requires at least one trajectory record")
    if token_weights is not None and len(token_weights) != len(records):
        raise ValueError(
            f"token_weights length ({len(token_weights)}) must match records length ({len(records)})"
        )
    scale = _validate_loss_scale(loss_scale)

    prepared: list[tuple[TrajectoryRecord, list[int], list[float] | None]] = []
    total_active = 0
    total_weight = 0.0
    for rec_idx, record in enumerate(records):
        _validate_trainable_record(record)
        active_positions = [
            idx for idx, bit in enumerate(record.loss_mask[1:]) if bit == 1
        ]
        if active_positions:
            rec_weights = None if token_weights is None else token_weights[rec_idx]
            active_weights, rec_weight_sum = _extract_active_weights(
                record, active_positions, rec_weights
            )
            prepared.append((record, active_positions, active_weights))
            total_active += len(active_positions)
            total_weight += rec_weight_sum

    if total_active == 0:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")
    if total_weight <= 0.0:
        raise ValueError("Batch contains zero total active token weight")

    denom = total_weight * scale
    total_nll = 0.0
    routing_tokens = 0
    routing_nll_sum = 0.0
    for record, active_positions, active_weights in prepared:
        token_lps = _active_target_logprobs(model, record.token_ids, active_positions)
        if active_weights is None:
            nll_sum = -token_lps.sum()
        else:
            w_tensor = torch.tensor(
                active_weights, dtype=torch.float32, device=token_lps.device
            )
            nll_sum = (-token_lps * w_tensor).sum()
            routing_mask = w_tensor > 1.0
            if bool(routing_mask.any().item()):
                routing_tokens += int(routing_mask.sum().item())
                routing_nll_sum += float(
                    (-token_lps.detach()[routing_mask]).sum().item()
                )
        (nll_sum / denom).backward()
        total_nll += float(nll_sum.detach().item())

    mean_nll = total_nll / total_weight
    return SFTLossOutput(
        loss=torch.tensor(mean_nll, dtype=torch.float32),
        active_tokens=total_active,
        mean_nll=mean_nll,
        routing_tokens=routing_tokens,
        mean_routing_nll=(
            None if routing_tokens == 0 else routing_nll_sum / float(routing_tokens)
        ),
    )


def compute_group_advantages(
    records: Sequence[TrajectoryRecord],
    *,
    adv_eps: float = 1e-6,
    adv_std_floor: float = 0.0,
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
    if (
        isinstance(adv_std_floor, bool)
        or not isinstance(adv_std_floor, (int, float))
        or not math.isfinite(adv_std_floor)
        or adv_std_floor < 0.0
    ):
        raise ValueError("adv_std_floor must be a finite nonnegative number")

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
            denom = max(std, adv_std_floor) + adv_eps
            for idx, reward in zip(indices, rewards):
                advantages[idx] = (reward - mean) / denom
    return tuple(advantages)


def _validate_grpo_reference(
    config: GRPOConfig,
    ref_model: PreTrainedModel | None,
    ref_lora_state: Mapping[str, torch.Tensor] | None,
    use_base_as_ref: bool,
) -> None:
    if type(use_base_as_ref) is not bool:
        raise ValueError("use_base_as_ref must be a boolean")
    if ref_model is not None and (ref_lora_state is not None or use_base_as_ref):
        raise ValueError(
            "Specify at most one reference source (ref_model, ref_lora_state, or use_base_as_ref)"
        )
    if ref_lora_state is not None and use_base_as_ref:
        raise ValueError(
            "Specify either ref_lora_state or use_base_as_ref=True, not both"
        )
    if (
        config.kl_beta > 0.0
        and ref_model is None
        and ref_lora_state is None
        and not use_base_as_ref
    ):
        raise ValueError(
            "kl_beta > 0 requires ref_model, ref_lora_state, or use_base_as_ref=True"
        )


def _prepare_grpo_items(
    records: Sequence[TrajectoryRecord],
    advantages: tuple[float, ...],
) -> tuple[list[tuple[TrajectoryRecord, float, list[int], list[float]]], int]:
    items: list[tuple[TrajectoryRecord, float, list[int], list[float]]] = []
    total_active = 0
    for record, adv in zip(records, advantages):
        _validate_trainable_record(record)
        active_positions = [
            idx for idx, bit in enumerate(record.loss_mask[1:]) if bit == 1
        ]
        if not active_positions:
            continue
        old_lp_values: list[float] = []
        for idx in active_positions:
            lp = record.token_logprobs[idx + 1]
            if lp is None:
                raise ValueError(
                    f"Trajectory {record.case_id!r} missing old logprob at active token {idx + 1}"
                )
            old_lp_values.append(float(lp))
        items.append((record, adv, active_positions, old_lp_values))
        total_active += len(active_positions)
    if total_active == 0:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")
    return items, total_active


def _compute_reference_logprobs(
    model: PreTrainedModel,
    token_ids: tuple[int, ...],
    active_positions: Sequence[int],
    *,
    ref_model: PreTrainedModel | None,
    ref_lora_state: Mapping[str, torch.Tensor] | None,
    use_base_as_ref: bool,
) -> torch.Tensor:
    if ref_model is not None:
        with torch.no_grad():
            return _active_target_logprobs(ref_model, token_ids, active_positions)
    from .lora import lora_reference_context

    override = None if use_base_as_ref else ref_lora_state
    with torch.no_grad(), lora_reference_context(model, override):
        return _active_target_logprobs(model, token_ids, active_positions)


def _grpo_sequence_loss(
    model: PreTrainedModel,
    record: TrajectoryRecord,
    adv: float,
    active_positions: Sequence[int],
    old_lp_values: Sequence[float],
    config: GRPOConfig,
    *,
    ref_model: PreTrainedModel | None,
    ref_lora_state: Mapping[str, torch.Tensor] | None,
    use_base_as_ref: bool,
) -> tuple[torch.Tensor, float, int, float]:
    # Compute reference logprobs before allocating the trainable forward graph.
    ref_lp: torch.Tensor | None = None
    if config.kl_beta > 0.0:
        ref_lp = _compute_reference_logprobs(
            model,
            record.token_ids,
            active_positions,
            ref_model=ref_model,
            ref_lora_state=ref_lora_state,
            use_base_as_ref=use_base_as_ref,
        )

    new_lp = _active_target_logprobs(model, record.token_ids, active_positions)
    out_device = new_lp.device
    old_lp = torch.tensor(old_lp_values, dtype=torch.float32, device=out_device)

    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    low = 1.0 - config.clip_eps
    high = 1.0 + config.clip_eps
    clipped_ratio = torch.clamp(ratio, low, high)

    adv_tensor = torch.tensor(adv, dtype=torch.float32, device=out_device)
    surr_unclipped = ratio * adv_tensor
    surr_clipped = clipped_ratio * adv_tensor
    per_token_loss = -torch.minimum(surr_unclipped, surr_clipped)

    kl_val = 0.0
    if config.kl_beta > 0.0 and ref_lp is not None:
        ref_on_dev = ref_lp.to(device=out_device)
        log_diff = (ref_on_dev - new_lp).clamp(-20.0, 20.0)
        kl = torch.exp(log_diff) - log_diff - 1.0
        per_token_loss = per_token_loss + config.kl_beta * kl
        kl_val = float(kl.detach().sum().item())

    ratio_sum = float(ratio.detach().sum().item())
    clipped = int(((ratio.detach() < low) | (ratio.detach() > high)).sum().item())
    return per_token_loss.sum(), ratio_sum, clipped, kl_val


def grpo_loss(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    config: GRPOConfig = GRPOConfig(),
    *,
    ref_model: PreTrainedModel | None = None,
    ref_lora_state: Mapping[str, torch.Tensor] | None = None,
    use_base_as_ref: bool = False,
) -> GRPOLossOutput:
    """Compute masked clipped GRPO surrogate loss with optional Schulman k3 KL."""
    if not records:
        raise ValueError("grpo_loss requires at least one trajectory record")
    if not isinstance(config, GRPOConfig):
        raise TypeError("config must be a GRPOConfig instance")
    _validate_grpo_reference(config, ref_model, ref_lora_state, use_base_as_ref)

    advantages = compute_group_advantages(
        records, adv_eps=config.adv_eps, adv_std_floor=config.adv_std_floor
    )
    items, total_active = _prepare_grpo_items(records, advantages)

    num_sequences = float(len(items))
    total_seq_loss: torch.Tensor | None = None
    ratio_sum = 0.0
    clipped_count = 0
    kl_sum = 0.0

    for record, adv, active_positions, old_lp_values in items:
        record_sum, r_sum, clipped, k_sum = _grpo_sequence_loss(
            model,
            record,
            adv,
            active_positions,
            old_lp_values,
            config,
            ref_model=ref_model,
            ref_lora_state=ref_lora_state,
            use_base_as_ref=use_base_as_ref,
        )
        seq_mean = record_sum / float(len(active_positions))
        total_seq_loss = seq_mean if total_seq_loss is None else total_seq_loss + seq_mean
        ratio_sum += r_sum
        clipped_count += clipped
        kl_sum += k_sum

    assert total_seq_loss is not None
    loss = total_seq_loss / num_sequences
    return GRPOLossOutput(
        loss=loss,
        active_tokens=total_active,
        mean_advantage=sum(advantages) / len(advantages),
        mean_ratio=ratio_sum / float(total_active),
        clip_fraction=clipped_count / float(total_active),
        mean_kl=kl_sum / float(total_active),
    )


def grpo_backward(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    config: GRPOConfig = GRPOConfig(),
    *,
    loss_scale: float = 1.0,
    ref_model: PreTrainedModel | None = None,
    ref_lora_state: Mapping[str, torch.Tensor] | None = None,
    use_base_as_ref: bool = False,
) -> GRPOLossOutput:
    """Accumulate exact masked-GRPO gradients one sequence at a time to bound VRAM."""
    if not records:
        raise ValueError("grpo_backward requires at least one trajectory record")
    if not isinstance(config, GRPOConfig):
        raise TypeError("config must be a GRPOConfig instance")
    scale = _validate_loss_scale(loss_scale)
    _validate_grpo_reference(config, ref_model, ref_lora_state, use_base_as_ref)

    advantages = compute_group_advantages(
        records, adv_eps=config.adv_eps, adv_std_floor=config.adv_std_floor
    )
    items, total_active = _prepare_grpo_items(records, advantages)

    num_sequences = float(len(items))
    total_seq_loss_val = 0.0
    ratio_sum = 0.0
    clipped_count = 0
    kl_sum = 0.0

    for record, adv, active_positions, old_lp_values in items:
        record_sum, r_sum, clipped, k_sum = _grpo_sequence_loss(
            model,
            record,
            adv,
            active_positions,
            old_lp_values,
            config,
            ref_model=ref_model,
            ref_lora_state=ref_lora_state,
            use_base_as_ref=use_base_as_ref,
        )
        seq_len = float(len(active_positions))
        (record_sum / (seq_len * num_sequences * scale)).backward()
        total_seq_loss_val += float(record_sum.detach().item()) / seq_len
        ratio_sum += r_sum
        clipped_count += clipped
        kl_sum += k_sum

    mean_loss = total_seq_loss_val / num_sequences
    return GRPOLossOutput(
        loss=torch.tensor(mean_loss, dtype=torch.float32),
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
    "grpo_backward",
    "grpo_loss",
    "masked_sft_backward",
    "masked_sft_loss",
]
