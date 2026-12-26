"""Iterative online GRPO driver (`rollout -> score -> masked update`) for P3."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from neural_compiler.bridge.execution import ExecutionResult
from neural_compiler.bridge.native import BridgePolicy, Language
from neural_compiler.bridge.protocol import _validate_allowed_languages
from neural_compiler.bridge.session import SamplingConfig
from neural_compiler.eval.harness import (
    Budgets,
    Executor,
    Path as EvalPath,
    PromptMode,
    Task,
    _PATHS,
    _validate_prompt_mode,
)
from neural_compiler.eval.trajectories import (
    RewardConfig,
    collect_trajectories,
    dump_trajectories,
    summarize_trajectory_languages,
)

from .loops import (
    TrainConfig,
    _gradient_checkpointing_context,
    _group_batches,
    _preflight_output,
    _prepare_trainable_model,
    _resolve_grpo_reference,
    _step_optimizer,
)
from .lora import LoRAConfig, count_trainable_parameters, save_lora_weights
from .objectives import GRPOConfig, grpo_backward


@dataclass(frozen=True)
class OnlineGRPOConfig:
    """Configuration for bounded iterative online GRPO rollouts and updates."""

    iterations: int = 1
    tasks_per_iter: int | None = None
    num_rollouts: int = 4
    path: EvalPath = "python_tool"
    sampling: SamplingConfig = SamplingConfig(temperature=0.7, top_p=0.95, seed=0)
    budgets: Budgets = Budgets()
    reward: RewardConfig = RewardConfig()
    train: TrainConfig = TrainConfig()
    grpo: GRPOConfig = GRPOConfig()
    prompt_mode: PromptMode = "neutral"
    loop_breaker: bool = False
    max_wall_hours: float | None = None

    def __post_init__(self) -> None:
        if type(self.iterations) is not int or self.iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        if self.tasks_per_iter is not None and (
            type(self.tasks_per_iter) is not int or self.tasks_per_iter <= 0
        ):
            raise ValueError("tasks_per_iter must be a positive integer or None")
        if type(self.num_rollouts) is not int or self.num_rollouts <= 0:
            raise ValueError("num_rollouts must be a positive integer")
        if self.path not in _PATHS:
            raise ValueError(f"Unknown evaluation path: {self.path}")
        if not isinstance(self.sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig instance")
        if not isinstance(self.budgets, Budgets):
            raise TypeError("budgets must be a Budgets instance")
        if not isinstance(self.reward, RewardConfig):
            raise TypeError("reward must be a RewardConfig instance")
        if not isinstance(self.train, TrainConfig):
            raise TypeError("train must be a TrainConfig instance")
        if not isinstance(self.grpo, GRPOConfig):
            raise TypeError("grpo must be a GRPOConfig instance")
        _validate_prompt_mode(self.prompt_mode)
        if type(self.loop_breaker) is not bool:
            raise ValueError("loop_breaker must be a boolean")
        if self.max_wall_hours is not None and (
            isinstance(self.max_wall_hours, bool)
            or not isinstance(self.max_wall_hours, (int, float))
            or not math.isfinite(self.max_wall_hours)
            or self.max_wall_hours <= 0.0
        ):
            raise ValueError(
                "max_wall_hours must be a finite positive number or None"
            )


@dataclass(frozen=True)
class OnlineGRPOIterationMetrics:
    """Per-iteration rollout and policy-update summary."""

    iteration: int
    tasks: int
    rollouts: int
    correct: int
    mean_reward: float
    steps: int
    active_tokens: int
    mean_loss: float | None
    mean_kl: float | None
    skipped_update: bool
    calls_by_language: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class OnlineGRPOSummary:
    """Bounded summary returned after an online iterative GRPO run."""

    iterations: int
    total_rollouts: int
    total_steps: int
    total_active_tokens: int
    trainable_params: int
    total_params: int
    initial_mean_reward: float
    final_mean_reward: float
    lora_modules: tuple[str, ...]
    history: tuple[OnlineGRPOIterationMetrics, ...]
    output_path: str | None = None
    rollout_log_path: str | None = None
    reward_config: dict[str, float | bool] = field(default_factory=dict)
    stopped_early: bool = False
    stop_reason: str | None = None


def _select_iteration_tasks(
    tasks: Sequence[Task],
    tasks_per_iter: int | None,
    iteration: int,
    seed: int,
) -> tuple[Task, ...]:
    if tasks_per_iter is None or tasks_per_iter >= len(tasks):
        return tuple(tasks)
    rng = random.Random(seed + iteration * 1009)
    indices = list(range(len(tasks)))
    rng.shuffle(indices)
    return tuple(tasks[idx] for idx in indices[:tasks_per_iter])


def grpo_checkpoint_state_path(output_path: Path | str) -> Path:
    """Return the sibling JSON completion sentinel path for a GRPO adapter."""
    dest = Path(output_path)
    return dest.with_name(f"{dest.name}.state.json")


def _save_json_atomic(destination: Path, payload: Mapping[str, Any]) -> None:
    tmp_dest = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        with tmp_dest.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_dest, destination)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise


def _save_lora_atomic(
    model: PreTrainedModel,
    destination: Path,
    config: LoRAConfig,
) -> None:
    tmp_dest = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        save_lora_weights(model, tmp_dest, config)
        os.replace(tmp_dest, destination)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise


def run_online_grpo(
    tasks: Sequence[Task],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    config: OnlineGRPOConfig = OnlineGRPOConfig(),
    *,
    policy: BridgePolicy = BridgePolicy(),
    allowed_languages: Sequence[Language] = ("python",),
    executor: Executor | None = None,
    language_executor: Callable[[Language, str, float], ExecutionResult] | None = None,
    tool_description: str | None = None,
    logit_processor: Callable[[tuple[int, ...], torch.Tensor], torch.Tensor]
    | None = None,
    ref_model: PreTrainedModel | None = None,
    init_lora_path: Path | str | None = None,
    output_path: Path | str | None = None,
    rollout_log_path: Path | str | None = None,
    synchronize: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> OnlineGRPOSummary:
    """Run bounded online GRPO: collect live rollouts, score via bridge, update LoRA."""
    if not tasks:
        raise ValueError("run_online_grpo requires at least one task")
    if not isinstance(config, OnlineGRPOConfig):
        raise TypeError("config must be an OnlineGRPOConfig instance")
    if not isinstance(policy, BridgePolicy):
        raise TypeError("policy must be a BridgePolicy instance")
    if logit_processor is not None and not callable(logit_processor):
        raise ValueError("logit_processor must be callable or None")
    if not callable(clock):
        raise ValueError("clock must be callable")
    languages = _validate_allowed_languages(allowed_languages)

    adapter_dest = _preflight_output(output_path)
    state_dest = (
        grpo_checkpoint_state_path(adapter_dest) if adapter_dest is not None else None
    )
    log_dest = _preflight_output(rollout_log_path)

    params, active_lora_cfg, lora_names = _prepare_trainable_model(
        model,
        config.train,
        init_lora_path=init_lora_path,
        require_lora=adapter_dest is not None,
    )
    resolved_ref, ref_lora_state, use_base_ref = _resolve_grpo_reference(
        model,
        config.grpo,
        lora_names=lora_names,
        init_lora_path=init_lora_path,
        ref_model=ref_model,
    )
    trainable, total = count_trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        params,
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )

    history: list[OnlineGRPOIterationMetrics] = []
    total_rollouts = 0
    total_steps = 0
    total_active_tokens = 0
    saved_adapter: str | None = None
    saved_log: str | None = None
    start_wall = float(clock())
    max_wall_seconds = (
        None
        if config.max_wall_hours is None
        else float(config.max_wall_hours) * 3600.0
    )
    stopped_early = False
    stop_reason: str | None = None
    if state_dest is not None:
        state_dest.unlink(missing_ok=True)

    try:
        if resolved_ref is not None:
            resolved_ref.eval()
        for iteration in range(config.iterations):
            iter_tasks = _select_iteration_tasks(
                tasks, config.tasks_per_iter, iteration, config.train.seed
            )
            iter_sampling = (
                config.sampling
                if config.sampling.seed is None
                else replace(
                    config.sampling,
                    seed=config.sampling.seed + iteration * 1_000_000,
                )
            )

            model.eval()
            records = collect_trajectories(
                iter_tasks,
                tokenizer,
                model,
                path=config.path,
                num_rollouts=config.num_rollouts,
                sampling=iter_sampling,
                budgets=config.budgets,
                policy=policy,
                allowed_languages=languages,
                executor=executor,
                language_executor=language_executor,
                tool_description=tool_description,
                record_logprobs=True,
                reward_config=config.reward,
                logit_processor=logit_processor,  # type: ignore[arg-type]
                prompt_mode=config.prompt_mode,
                loop_breaker=config.loop_breaker,
                synchronize=synchronize,
            )
            if log_dest is not None:
                mode = "w" if iteration == 0 else "a"
                with log_dest.open(mode, encoding="utf-8") as handle:
                    dump_trajectories(records, handle)
                    handle.flush()
                saved_log = str(log_dest)

            total_rollouts += len(records)
            correct_count = sum(1 for r in records if r.outcome == "correct")
            mean_reward = (
                sum(r.reward for r in records) / len(records) if records else 0.0
            )
            trainable_records = [
                r
                for r in records
                if len(r.token_ids) >= 2 and sum(r.loss_mask[1:]) > 0
            ]

            iter_steps = 0
            iter_tokens = 0
            loss_sum = 0.0
            kl_sum = 0.0
            skipped_update = not trainable_records

            if trainable_records:
                with _gradient_checkpointing_context(
                    model, config.train.gradient_checkpointing
                ):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    for epoch in range(config.train.epochs):
                        rng = random.Random(
                            config.train.seed + iteration * 100 + epoch
                        )
                        microbatches = _group_batches(
                            trainable_records, config.train.batch_size, rng
                        )
                        grad_scale = float(
                            min(config.train.grad_accum_steps, len(microbatches))
                        )
                        for start in range(
                            0, len(microbatches), config.train.grad_accum_steps
                        ):
                            chunk = microbatches[
                                start : start + config.train.grad_accum_steps
                            ]
                            divisor = float(len(chunk))
                            chunk_loss = 0.0
                            chunk_kl = 0.0
                            chunk_tokens = 0
                            for microbatch in chunk:
                                out = grpo_backward(
                                    model,
                                    microbatch,
                                    config.grpo,
                                    loss_scale=grad_scale,
                                    ref_model=resolved_ref,
                                    ref_lora_state=ref_lora_state,
                                    use_base_as_ref=use_base_ref,
                                )
                                chunk_loss += float(out.loss.detach().item()) / divisor
                                chunk_kl += out.mean_kl / divisor
                                chunk_tokens += out.active_tokens
                            _step_optimizer(
                                optimizer, params, config.train.max_grad_norm
                            )
                            iter_steps += 1
                            iter_tokens += chunk_tokens
                            loss_sum += chunk_loss
                            kl_sum += chunk_kl

            total_steps += iter_steps
            total_active_tokens += iter_tokens
            history.append(
                OnlineGRPOIterationMetrics(
                    iteration=iteration + 1,
                    tasks=len(iter_tasks),
                    rollouts=len(records),
                    correct=correct_count,
                    mean_reward=mean_reward,
                    steps=iter_steps,
                    active_tokens=iter_tokens,
                    mean_loss=None if iter_steps == 0 else loss_sum / iter_steps,
                    mean_kl=None if iter_steps == 0 else kl_sum / iter_steps,
                    skipped_update=skipped_update,
                    calls_by_language=summarize_trajectory_languages(records),
                )
            )
            model.eval()
            completed_iters = iteration + 1
            is_final_iter = completed_iters == config.iterations
            if adapter_dest is not None and active_lora_cfg is not None:
                _save_lora_atomic(model, adapter_dest, active_lora_cfg)
                saved_adapter = str(adapter_dest)
            if max_wall_seconds is not None and not is_final_iter:
                elapsed_wall = max(0.0, float(clock()) - start_wall)
                if elapsed_wall >= max_wall_seconds:
                    stopped_early = True
                    stop_reason = (
                        f"max_wall_hours ({config.max_wall_hours:g}h) reached after "
                        f"iteration {completed_iters}/{config.iterations} "
                        f"({elapsed_wall / 3600.0:.2f}h elapsed)"
                    )
            if state_dest is not None and active_lora_cfg is not None:
                _save_json_atomic(
                    state_dest,
                    {
                        "schema_version": 1,
                        "completed": is_final_iter,
                        "completed_iterations": completed_iters,
                        "target_iterations": config.iterations,
                        "stopped_early": stopped_early,
                        "stop_reason": stop_reason,
                    },
                )
            if stopped_early:
                print(
                    f"[wall-guard] Stopping online GRPO cleanly: {stop_reason}",
                    file=sys.stderr,
                    flush=True,
                )
                break
    finally:
        model.eval()

    return OnlineGRPOSummary(
        iterations=len(history),
        total_rollouts=total_rollouts,
        total_steps=total_steps,
        total_active_tokens=total_active_tokens,
        trainable_params=trainable,
        total_params=total,
        initial_mean_reward=history[0].mean_reward,
        final_mean_reward=history[-1].mean_reward,
        lora_modules=lora_names,
        history=tuple(history),
        output_path=saved_adapter,
        rollout_log_path=saved_log,
        reward_config=asdict(config.reward),
        stopped_early=stopped_early,
        stop_reason=stop_reason,
    )


__all__ = [
    "OnlineGRPOConfig",
    "OnlineGRPOIterationMetrics",
    "OnlineGRPOSummary",
    "grpo_checkpoint_state_path",
    "run_online_grpo",
]
