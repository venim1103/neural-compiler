"""Bounded offline LoRA SFT and GRPO training loops for P2/P3."""

from __future__ import annotations

import math
import random
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from neural_compiler.eval.trajectories import TrajectoryRecord

from .lora import (
    LoRAConfig,
    LoRALinear,
    count_trainable_parameters,
    inject_lora,
    load_lora_weights,
    lora_parameters,
    lora_state_dict,
    save_lora_weights,
)
from .objectives import (
    GRPOConfig,
    build_routing_token_weights,
    grpo_backward,
    masked_sft_backward,
)

TrainMode = Literal["sft", "grpo"]


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and resource bounds for offline SFT/GRPO training."""

    epochs: int = 1
    batch_size: int = 4
    grad_accum_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_grad_norm: float | None = 1.0
    seed: int = 0
    lora: LoRAConfig | None = LoRAConfig()
    gradient_checkpointing: bool = False
    routing_token_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "grad_accum_steps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0.0
        ):
            raise ValueError("learning_rate must be a finite positive number")
        if (
            isinstance(self.weight_decay, bool)
            or not isinstance(self.weight_decay, (int, float))
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0.0
        ):
            raise ValueError("weight_decay must be a finite nonnegative number")
        if self.max_grad_norm is not None and (
            isinstance(self.max_grad_norm, bool)
            or not isinstance(self.max_grad_norm, (int, float))
            or not math.isfinite(self.max_grad_norm)
            or self.max_grad_norm <= 0.0
        ):
            raise ValueError("max_grad_norm must be a finite positive number or None")
        if self.lora is not None and not isinstance(self.lora, LoRAConfig):
            raise TypeError("lora must be a LoRAConfig instance or None")
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing must be a boolean")
        if (
            isinstance(self.routing_token_weight, bool)
            or not isinstance(self.routing_token_weight, (int, float))
            or not math.isfinite(self.routing_token_weight)
            or self.routing_token_weight < 1.0
        ):
            raise ValueError("routing_token_weight must be a finite number >= 1.0")


@dataclass(frozen=True)
class TrainStepMetrics:
    """Per-optimizer-step diagnostics for SFT or GRPO training."""

    step: int
    epoch: int
    loss: float
    active_tokens: int
    grad_norm: float
    mean_advantage: float | None = None
    mean_ratio: float | None = None
    clip_fraction: float | None = None
    mean_kl: float | None = None
    routing_tokens: int = 0
    mean_routing_nll: float | None = None


@dataclass(frozen=True)
class TrainSummary:
    """Bounded summary returned after an offline SFT or GRPO training run."""

    mode: TrainMode
    steps: int
    epochs: int
    records: int
    trainable_params: int
    total_params: int
    initial_loss: float
    final_loss: float
    total_active_tokens: int
    lora_modules: tuple[str, ...]
    history: tuple[TrainStepMetrics, ...]
    output_path: str | None = None
    routing_token_weight: float = 1.0
    total_routing_tokens: int = 0
    initial_routing_nll: float | None = None
    final_routing_nll: float | None = None


def _preflight_output(output_path: Path | str | None) -> Path | None:
    if output_path is None:
        return None
    path = Path(output_path)
    if path.exists() and path.is_dir():
        raise ValueError(f"output_path must be a file path, not a directory: {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")
    return path


def _existing_lora_names(model: PreTrainedModel) -> tuple[str, ...]:
    return tuple(
        name
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    )


def _prepare_trainable_model(
    model: PreTrainedModel,
    config: TrainConfig,
    *,
    init_lora_path: Path | str | None,
    require_lora: bool,
) -> tuple[list[torch.nn.Parameter], LoRAConfig | None, tuple[str, ...]]:
    active_lora_cfg: LoRAConfig | None = config.lora
    if init_lora_path is not None:
        active_lora_cfg = load_lora_weights(
            model, init_lora_path, inject_if_needed=True
        )
        names = _existing_lora_names(model)
        params = list(lora_parameters(model))
    elif config.lora is not None:
        names = _existing_lora_names(model)
        if not names:
            names = inject_lora(model, config.lora)
        params = list(lora_parameters(model))
    else:
        names = _existing_lora_names(model)
        params = [p for p in model.parameters() if p.requires_grad]

    if require_lora and (not names or active_lora_cfg is None):
        raise ValueError(
            "Saving a LoRA checkpoint requires LoRA adapters (`config.lora` or `init_lora_path`)"
        )
    if not params:
        raise ValueError("Model has no trainable parameters")
    return params, active_lora_cfg, names


@contextmanager
def _gradient_checkpointing_context(
    model: PreTrainedModel, enabled: bool
) -> Generator[None, None, None]:
    if not enabled:
        yield
        return
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    try:
        if prev_use_cache is not None:
            model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        yield
    finally:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache


def _resolve_grpo_reference(
    model: PreTrainedModel,
    grpo_config: GRPOConfig,
    *,
    lora_names: tuple[str, ...],
    init_lora_path: Path | str | None,
    ref_model: PreTrainedModel | None,
) -> tuple[PreTrainedModel | None, Mapping[str, torch.Tensor] | None, bool]:
    """Resolve explicit `ref_model` or zero-copy LoRA reference for KL > 0."""
    if grpo_config.kl_beta <= 0.0:
        return None, None, False
    if ref_model is not None:
        return ref_model, None, False
    if not lora_names:
        raise ValueError(
            "kl_beta > 0 requires a reference model (`ref_model`) when LoRA is inactive"
        )
    if init_lora_path is not None:
        return None, lora_state_dict(model), False
    # Check whether existing LoRA adapters already hold non-zero weights.
    has_nonzero_b = any(
        isinstance(mod, LoRALinear) and bool(mod.lora_b.detach().abs().max().item() > 0)
        for mod in model.modules()
    )
    if has_nonzero_b:
        return None, lora_state_dict(model), False
    return None, None, True


def _step_optimizer(
    optimizer: torch.optim.Optimizer,
    params: Sequence[torch.nn.Parameter],
    max_grad_norm: float | None,
) -> float:
    if max_grad_norm is not None:
        norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item())
    else:
        sq_sum = 0.0
        for param in params:
            if param.grad is not None:
                sq_sum += float(param.grad.detach().float().pow(2).sum().item())
        norm = math.sqrt(sq_sum)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def _group_batches(
    records: Sequence[TrajectoryRecord],
    batch_size: int,
    rng: random.Random,
) -> list[list[TrajectoryRecord]]:
    """Pack complete `case_id` groups into microbatches without splitting groups."""
    grouped: dict[str, list[TrajectoryRecord]] = {}
    for record in records:
        grouped.setdefault(record.case_id, []).append(record)
    case_ids = list(grouped)
    rng.shuffle(case_ids)

    batches: list[list[TrajectoryRecord]] = []
    current: list[TrajectoryRecord] = []
    for case_id in case_ids:
        group = grouped[case_id]
        if current and len(current) + len(group) > batch_size:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def _filter_trainable_records(
    records: Sequence[TrajectoryRecord],
) -> list[TrajectoryRecord]:
    """Filter out failed 0-generated-token or <2-token rollouts before batching."""
    trainable: list[TrajectoryRecord] = []
    for record in records:
        if not isinstance(record, TrajectoryRecord):
            raise TypeError("Expected TrajectoryRecord instances")
        if len(record.token_ids) >= 2 and sum(record.loss_mask[1:]) > 0:
            trainable.append(record)
    if not trainable:
        raise ValueError("Batch contains zero unmasked tokens (`loss_mask == 1`)")
    return trainable


def run_sft_training(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    config: TrainConfig = TrainConfig(),
    *,
    tokenizer: PreTrainedTokenizerBase | None = None,
    init_lora_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> TrainSummary:
    """Run bounded masked-SFT optimization over verified `TrajectoryRecord`s."""
    if not records:
        raise ValueError("run_sft_training requires at least one trajectory record")
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a TrainConfig instance")
    if config.routing_token_weight > 1.0 and tokenizer is None:
        raise ValueError("routing_token_weight > 1.0 requires a tokenizer")
    destination = _preflight_output(output_path)
    trainable_records = _filter_trainable_records(records)
    precomputed_weights: list[tuple[float, ...]] | None = None
    if config.routing_token_weight > 1.0:
        assert tokenizer is not None
        precomputed_weights = [
            build_routing_token_weights(
                rec, tokenizer, routing_token_weight=config.routing_token_weight
            )
            for rec in trainable_records
        ]

    params, active_lora_cfg, lora_names = _prepare_trainable_model(
        model,
        config,
        init_lora_path=init_lora_path,
        require_lora=destination is not None,
    )
    trainable, total = count_trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        params, lr=config.learning_rate, weight_decay=config.weight_decay
    )

    history: list[TrainStepMetrics] = []
    step_index = 0
    total_active_tokens = 0
    total_routing_tokens = 0

    try:
        with _gradient_checkpointing_context(model, config.gradient_checkpointing):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for epoch in range(config.epochs):
                rng = random.Random(config.seed + epoch)
                order_indices = list(range(len(trainable_records)))
                rng.shuffle(order_indices)
                microbatches = [
                    order_indices[idx : idx + config.batch_size]
                    for idx in range(0, len(order_indices), config.batch_size)
                ]
                grad_scale = float(min(config.grad_accum_steps, len(microbatches)))
                for start in range(0, len(microbatches), config.grad_accum_steps):
                    chunk = microbatches[start : start + config.grad_accum_steps]
                    divisor = float(len(chunk))
                    chunk_loss = 0.0
                    chunk_tokens = 0
                    chunk_routing_tokens = 0
                    chunk_routing_nll_sum = 0.0
                    for mb_indices in chunk:
                        microbatch = [trainable_records[i] for i in mb_indices]
                        mb_weights = (
                            None
                            if precomputed_weights is None
                            else [precomputed_weights[i] for i in mb_indices]
                        )
                        if mb_weights is None:
                            out = masked_sft_backward(
                                model, microbatch, loss_scale=grad_scale
                            )
                        else:
                            out = masked_sft_backward(
                                model,
                                microbatch,
                                loss_scale=grad_scale,
                                token_weights=mb_weights,
                            )
                        chunk_loss += out.mean_nll / divisor
                        chunk_tokens += out.active_tokens
                        if out.routing_tokens > 0 and out.mean_routing_nll is not None:
                            chunk_routing_tokens += out.routing_tokens
                            chunk_routing_nll_sum += (
                                out.mean_routing_nll * out.routing_tokens
                            )
                    grad_norm = _step_optimizer(
                        optimizer, params, config.max_grad_norm
                    )
                    step_index += 1
                    total_active_tokens += chunk_tokens
                    total_routing_tokens += chunk_routing_tokens
                    history.append(
                        TrainStepMetrics(
                            step=step_index,
                            epoch=epoch + 1,
                            loss=chunk_loss,
                            active_tokens=chunk_tokens,
                            grad_norm=grad_norm,
                            routing_tokens=chunk_routing_tokens,
                            mean_routing_nll=(
                                None
                                if chunk_routing_tokens == 0
                                else chunk_routing_nll_sum / float(chunk_routing_tokens)
                            ),
                        )
                    )
    finally:
        model.eval()

    saved_path: str | None = None
    if destination is not None and active_lora_cfg is not None:
        save_lora_weights(model, destination, active_lora_cfg)
        saved_path = str(destination)

    routing_nlls = [
        item.mean_routing_nll
        for item in history
        if item.mean_routing_nll is not None
    ]
    return TrainSummary(
        mode="sft",
        steps=step_index,
        epochs=config.epochs,
        records=len(trainable_records),
        trainable_params=trainable,
        total_params=total,
        initial_loss=history[0].loss,
        final_loss=history[-1].loss,
        total_active_tokens=total_active_tokens,
        lora_modules=lora_names,
        history=tuple(history),
        output_path=saved_path,
        routing_token_weight=float(config.routing_token_weight),
        total_routing_tokens=total_routing_tokens,
        initial_routing_nll=routing_nlls[0] if routing_nlls else None,
        final_routing_nll=routing_nlls[-1] if routing_nlls else None,
    )


def run_grpo_training(
    model: PreTrainedModel,
    records: Sequence[TrajectoryRecord],
    config: TrainConfig = TrainConfig(),
    grpo_config: GRPOConfig = GRPOConfig(),
    *,
    ref_model: PreTrainedModel | None = None,
    init_lora_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> TrainSummary:
    """Run bounded masked-GRPO optimization preserving complete `case_id` groups."""
    if not records:
        raise ValueError("run_grpo_training requires at least one trajectory record")
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a TrainConfig instance")
    if not isinstance(grpo_config, GRPOConfig):
        raise TypeError("grpo_config must be a GRPOConfig instance")
    destination = _preflight_output(output_path)
    trainable_records = _filter_trainable_records(records)

    params, active_lora_cfg, lora_names = _prepare_trainable_model(
        model,
        config,
        init_lora_path=init_lora_path,
        require_lora=destination is not None,
    )
    resolved_ref, ref_lora_state, use_base_ref = _resolve_grpo_reference(
        model,
        grpo_config,
        lora_names=lora_names,
        init_lora_path=init_lora_path,
        ref_model=ref_model,
    )
    trainable, total = count_trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        params, lr=config.learning_rate, weight_decay=config.weight_decay
    )

    history: list[TrainStepMetrics] = []
    step_index = 0
    total_active_tokens = 0

    try:
        with _gradient_checkpointing_context(model, config.gradient_checkpointing):
            model.train()
            if resolved_ref is not None:
                resolved_ref.eval()
            optimizer.zero_grad(set_to_none=True)
            for epoch in range(config.epochs):
                rng = random.Random(config.seed + epoch)
                microbatches = _group_batches(
                    trainable_records, config.batch_size, rng
                )
                grad_scale = float(min(config.grad_accum_steps, len(microbatches)))
                for start in range(0, len(microbatches), config.grad_accum_steps):
                    chunk = microbatches[start : start + config.grad_accum_steps]
                    divisor = float(len(chunk))
                    chunk_loss = 0.0
                    chunk_tokens = 0
                    adv_sum = 0.0
                    ratio_sum = 0.0
                    clip_sum = 0.0
                    kl_sum = 0.0
                    for microbatch in chunk:
                        out = grpo_backward(
                            model,
                            microbatch,
                            grpo_config,
                            loss_scale=grad_scale,
                            ref_model=resolved_ref,
                            ref_lora_state=ref_lora_state,
                            use_base_as_ref=use_base_ref,
                        )
                        chunk_loss += float(out.loss.detach().item()) / divisor
                        chunk_tokens += out.active_tokens
                        adv_sum += out.mean_advantage / divisor
                        ratio_sum += out.mean_ratio / divisor
                        clip_sum += out.clip_fraction / divisor
                        kl_sum += out.mean_kl / divisor
                    grad_norm = _step_optimizer(
                        optimizer, params, config.max_grad_norm
                    )
                    step_index += 1
                    total_active_tokens += chunk_tokens
                    history.append(
                        TrainStepMetrics(
                            step=step_index,
                            epoch=epoch + 1,
                            loss=chunk_loss,
                            active_tokens=chunk_tokens,
                            grad_norm=grad_norm,
                            mean_advantage=adv_sum,
                            mean_ratio=ratio_sum,
                            clip_fraction=clip_sum,
                            mean_kl=kl_sum,
                        )
                    )
    finally:
        model.eval()

    saved_path: str | None = None
    if destination is not None and active_lora_cfg is not None:
        save_lora_weights(model, destination, active_lora_cfg)
        saved_path = str(destination)

    return TrainSummary(
        mode="grpo",
        steps=step_index,
        epochs=config.epochs,
        records=len(trainable_records),
        trainable_params=trainable,
        total_params=total,
        initial_loss=history[0].loss,
        final_loss=history[-1].loss,
        total_active_tokens=total_active_tokens,
        lora_modules=lora_names,
        history=tuple(history),
        output_path=saved_path,
    )


__all__ = [
    "TrainConfig",
    "TrainMode",
    "TrainStepMetrics",
    "TrainSummary",
    "run_grpo_training",
    "run_sft_training",
]
