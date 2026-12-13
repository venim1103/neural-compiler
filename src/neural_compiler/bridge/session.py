"""Single-sequence, greedy decode with live hybrid-cache continuation."""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import (
    Cache,
    DynamicCache,
    DynamicLayer,
    LinearAttentionLayer,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

DEFAULT_CHECKPOINT_BYTES = 64 * 1024 * 1024


class CheckpointBudgetError(ValueError):
    """A valid snapshot or store request exceeds its byte budget."""


@dataclass(frozen=True)
class SamplingConfig:
    """Deterministic greedy (`temperature=0.0`) or seeded stochastic sampling."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0.0
        ):
            raise ValueError("temperature must be a finite number >= 0")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not (0.0 < self.top_p <= 1.0)
        ):
            raise ValueError("top_p must be a finite number in (0, 1]")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")


def _sample_from_logits(
    logits: torch.Tensor,
    sampling: SamplingConfig,
    generator: torch.Generator | None,
) -> int:
    if sampling.temperature == 0.0:
        maximum, token = logits.max(dim=-1)
        if not torch.isfinite(maximum).item():
            raise RuntimeError("Greedy decoding requires a finite maximum logit")
        return int(token.item())

    row = logits[0].detach().to(device="cpu", dtype=torch.float32)
    if torch.isnan(row).any().item() or torch.isposinf(row).any().item():
        raise RuntimeError("Stochastic decoding requires finite/masked logits")
    if not torch.isfinite(row).any().item():
        raise RuntimeError("Stochastic decoding requires at least one finite logit")

    scaled = row / float(sampling.temperature)
    if sampling.top_k is not None and sampling.top_k < scaled.numel():
        top_vals, top_idx = torch.topk(scaled, sampling.top_k)
        filtered = torch.full_like(scaled, float("-inf"))
        filtered.scatter_(0, top_idx, top_vals)
        scaled = filtered

    if sampling.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > sampling.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        filtered = sorted_logits.masked_fill(remove, float("-inf"))
        unsorted = torch.full_like(scaled, float("-inf"))
        unsorted.scatter_(0, sorted_indices, filtered)
        scaled = unsorted

    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all().item() or probs.sum().item() <= 0.0:
        raise RuntimeError("Sampling distribution is degenerate")
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())


@dataclass(frozen=True)
class DecodeResult:
    """Sampled IDs include the terminal EOS or callback-stop token, if any."""

    token_ids: tuple[int, ...]
    reason: Literal["stop", "eos", "length"]


@dataclass(frozen=True)
class SessionCheckpoint:
    """Process-local hybrid snapshot; private tensors are never lent to resumed sessions."""

    model: PreTrainedModel
    tokens: tuple[int, ...]
    pending_token: int | None
    cache_bytes: int
    _cache: DynamicCache
    _logits: torch.Tensor
    _tensor_versions: tuple[tuple[int, int, int], ...]
    _config: str
    _eos: frozenset[int]


def _snapshot_bytes(cache: Cache, logits: torch.Tensor) -> int:
    if type(cache) is not DynamicCache or cache.offloading:
        raise ValueError("Checkpoints support only non-offloaded DynamicCache")
    storages: dict[tuple[torch.device, int], int] = {}

    def checked_storage(
        value: torch.Tensor,
    ) -> tuple[torch.device, torch.UntypedStorage]:
        if value.device.type not in ("cpu", "cuda", "mps") or value.requires_grad:
            raise ValueError(
                "Checkpoints require inference tensors on cpu, cuda, or mps"
            )
        return value.device, value.untyped_storage()

    def count(value) -> None:
        if isinstance(value, torch.Tensor):
            device, storage = checked_storage(value)
            storages[(device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, (tuple, list)):
            for item in value:
                count(item)
        elif isinstance(value, dict):
            for item in value.values():
                count(item)

    checked_storage(logits)
    for layer in cache.layers:
        if type(layer) not in (DynamicLayer, LinearAttentionLayer):
            raise ValueError(f"Unsupported checkpoint layer: {type(layer).__name__}")
        for value in vars(layer).values():
            count(value)
    # Logits are cloned independently, materializing views without backing slack.
    return sum(storages.values()) + logits.numel() * logits.element_size()


def _tensor_versions(model: PreTrainedModel) -> tuple[tuple[int, int, int], ...]:
    tensors = [*model.parameters(), *model.buffers()]
    return tuple((id(tensor), tensor._version, tensor.data_ptr()) for tensor in tensors)


def _is_eval_mode(model: PreTrainedModel) -> bool:
    return all(not module.training for module in model.modules())


def _model_configuration(model: PreTrainedModel) -> str:
    generation = model.generation_config
    eos = None if generation is None else generation.eos_token_id
    return f"{model.config.to_json_string()}\neos_token_id={eos!r}"


def _validate_prefix_model(
    model: PreTrainedModel,
    versions: tuple[tuple[int, int, int], ...] | None,
    config: str | None,
) -> None:
    if (versions is not None and _tensor_versions(model) != versions) or (
        config is not None and _model_configuration(model) != config
    ):
        raise ValueError("Model weights or configuration changed after initial prefill")


def _validate_decode_request(
    max_new_tokens: int, on_token: Callable[[int], bool] | None
) -> None:
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if on_token is not None and not callable(on_token):
        raise ValueError("on_token must be callable or None")


def _validate_checkpoint_budget(max_cache_bytes: int) -> None:
    if type(max_cache_bytes) is not int or max_cache_bytes <= 0:
        raise ValueError("max_cache_bytes must be a positive integer")


def _validate_store_limits(max_total_bytes: int, max_entries: int) -> None:
    if type(max_total_bytes) is not int or max_total_bytes <= 0:
        raise ValueError("max_total_bytes must be a positive integer")
    if type(max_entries) is not int or max_entries <= 0:
        raise ValueError("max_entries must be a positive integer")


def _validate_token_ids(ids: Sequence[int]) -> None:
    if any(type(token) is not int for token in ids):
        raise ValueError("Token IDs must be integers")


class LiveSession:
    """Own a live cache; sampled stop/EOS tokens are pending until the next feed.

    Default greedy selection requires a finite maximum; masked -inf entries are
    allowed when another entry can be selected.
    Failed model forwards invalidate the session; resume a prior valid checkpoint
    or prefill a new session rather than reusing potentially mutated state.
    Input tensor construction failures before model entry preserve the cache.
    Invalid token budgets and non-callable stop callbacks are rejected before
    pending tokens are forwarded.
    Configuration changes are rejected even without tensor version counters.
    Returned caches must cover every forwarded token before a boundary is healthy.
    Configured EOS IDs are validated before model prefill.
    """

    _sampler_override: Callable[[LiveSession], int] | None = None

    def __init__(
        self,
        model: PreTrainedModel,
        prompt_ids: Sequence[int],
        *,
        sampling: SamplingConfig | None = None,
        record_logprobs: bool = False,
        logit_processor: Callable[[tuple[int, ...], torch.Tensor], torch.Tensor]
        | None = None,
    ):
        if not _is_eval_mode(model):
            raise ValueError("LiveSession requires a model in eval mode")
        if model.generation_config is None:
            raise ValueError("LiveSession requires a causal language model")
        if sampling is not None and not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig instance or None")
        if type(record_logprobs) is not bool:
            raise ValueError("record_logprobs must be a boolean")
        if logit_processor is not None and not callable(logit_processor):
            raise ValueError("logit_processor must be callable or None")
        self.model = model
        self.cache: Cache | None = None
        self.logits: torch.Tensor
        self._tokens = list(prompt_ids)
        self._loss_mask = [0] * len(self._tokens)
        self._token_logprobs: list[float | None] = [None] * len(self._tokens)
        self._sampling = SamplingConfig() if sampling is None else sampling
        self._record_logprobs = record_logprobs
        self._logit_processor = logit_processor
        self._last_processed_logits: torch.Tensor | None = None
        self._generator: torch.Generator | None = None
        if self._sampling.seed is not None:
            self._generator = torch.Generator(device="cpu")
            self._generator.manual_seed(self._sampling.seed)
        self._pending: int | None = None
        self._prefix_tensor_versions: tuple[tuple[int, int, int], ...] | None = None
        self._prefix_config: str | None = None
        self._cache_usable = True
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = []
        elif not isinstance(eos, list):
            eos = [eos]
        _validate_token_ids(eos)
        self._eos = set(eos)
        self._forward(self._tokens)
        self._prefix_config = _model_configuration(model)
        # Unversioned inference-mode models remain usable, but cannot supply checkpoints.
        tensors = [*model.parameters(), *model.buffers()]
        if all(
            tensor.device.type in ("cpu", "cuda", "mps") and not tensor.is_inference()
            for tensor in tensors
        ):
            self._prefix_tensor_versions = _tensor_versions(model)

    @property
    def tokens(self) -> tuple[int, ...]:
        return tuple(self._tokens)

    @property
    def loss_mask(self) -> tuple[int, ...]:
        return tuple(self._loss_mask)

    @property
    def token_logprobs(self) -> tuple[float | None, ...]:
        return tuple(self._token_logprobs)

    def _check_prefix_model(self) -> None:
        if not self._cache_usable:
            raise RuntimeError("Session is unusable after a failed forward")
        _validate_prefix_model(
            self.model, self._prefix_tensor_versions, self._prefix_config
        )

    def _check_model_state(self) -> None:
        if not _is_eval_mode(self.model):
            raise ValueError("LiveSession requires a model in eval mode")
        self._check_prefix_model()

    @torch.no_grad()
    def _forward(self, ids: Sequence[int], *, check_model: bool = True) -> None:
        if not ids:
            raise ValueError("Cannot prefill an empty token sequence")
        _validate_token_ids(ids)
        if check_model:
            self._check_model_state()
        elif not self._cache_usable:
            raise RuntimeError("Session is unusable after a failed forward")
        expected_cache_length = (
            0 if self.cache is None else self.cache.get_seq_length()
        ) + len(ids)
        input_ids = torch.tensor(
            [list(ids)], dtype=torch.long, device=self.model.device
        )
        self._cache_usable = False
        output = self.model(
            input_ids=input_ids,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        if not isinstance(output, CausalLMOutputWithPast) or not isinstance(
            output.past_key_values, Cache
        ):
            raise RuntimeError(
                "Model must return causal logits and a live Transformers Cache"
            )
        if output.logits is None:
            raise RuntimeError("Model returned no logits")
        if (
            not isinstance(output.logits, torch.Tensor)
            or output.logits.ndim != 3
            or output.logits.shape[0] != 1
            or output.logits.numel() == 0
        ):
            raise RuntimeError(
                "Model must return nonempty single-sequence causal logits"
            )
        if output.past_key_values.get_seq_length() != expected_cache_length:
            raise RuntimeError(
                "Model cache length does not match the forwarded-token boundary"
            )
        self.cache = output.past_key_values
        self.logits = output.logits[:, -1, :]
        self._cache_usable = True

    def _next_token(self) -> int:
        if self._sampler_override is not None:
            return self._sampler_override(self)
        logits = self.logits
        if self._logit_processor is not None:
            processed = self._logit_processor(self.tokens, logits)
            if (
                not isinstance(processed, torch.Tensor)
                or processed.shape != logits.shape
            ):
                raise RuntimeError(
                    "logit_processor must return a tensor matching logits shape"
                )
            self._last_processed_logits = processed
            logits = processed
        return _sample_from_logits(logits, self._sampling, self._generator)

    def decode_until(
        self,
        max_new_tokens: int,
        on_token: Callable[[int], bool] | None = None,
    ) -> DecodeResult:
        _validate_decode_request(max_new_tokens, on_token)
        # Validate eval mode, weights, and config once per turn rather than per token.
        self._check_model_state()
        if self._pending is not None:
            self._forward([self._pending], check_model=False)
            self._pending = None
        sampled = []
        for _ in range(max_new_tokens):
            vocab_size = self.logits.shape[-1]
            self._last_processed_logits = None
            token = self._next_token()
            processed_logits = self._last_processed_logits
            self._last_processed_logits = None
            _validate_token_ids((token,))
            if token < 0 or token >= vocab_size:
                raise ValueError(
                    "Sampled token ID is outside the model logit vocabulary"
                )
            token_logprob: float | None = None
            if self._record_logprobs:
                log_probs = torch.log_softmax(
                    self.logits[0].detach().to(dtype=torch.float32), dim=-1
                )
                lp = float(log_probs[token].item())
                if not math.isfinite(lp) and processed_logits is not None:
                    proc_lps = torch.log_softmax(
                        processed_logits[0].detach().to(dtype=torch.float32), dim=-1
                    )
                    lp = float(proc_lps[token].item())
                if not math.isfinite(lp):
                    raise RuntimeError(
                        "Recorded log-probability for sampled token must be finite"
                    )
                token_logprob = lp
            sampled.append(token)
            self._tokens.append(token)
            self._loss_mask.append(1)
            self._token_logprobs.append(token_logprob)
            self._pending = token
            if on_token is not None and on_token(token):
                return DecodeResult(tuple(sampled), "stop")
            if token in self._eos:
                return DecodeResult(tuple(sampled), "eos")
            self._forward([token], check_model=False)
            self._pending = None
        return DecodeResult(tuple(sampled), "length")

    def inject(self, response_ids: Sequence[int]) -> None:
        if not response_ids:
            raise ValueError("Tool response must not be empty")
        head = [] if self._pending is None else [self._pending]
        self._forward([*head, *response_ids])
        self._pending = None
        self._tokens.extend(response_ids)
        self._loss_mask.extend([0] * len(response_ids))
        self._token_logprobs.extend([None] * len(response_ids))

    def checkpoint(
        self, max_cache_bytes: int = DEFAULT_CHECKPOINT_BYTES
    ) -> SessionCheckpoint:
        """Capture this exact boundary without flushing or replaying pending tokens."""
        _validate_checkpoint_budget(max_cache_bytes)
        if self.cache is None:
            raise RuntimeError("Cannot checkpoint an absent cache")
        if not _is_eval_mode(self.model):
            raise ValueError("Checkpoints require a model in eval mode")
        self._check_prefix_model()
        size = _snapshot_bytes(self.cache, self.logits)
        if size > max_cache_bytes:
            raise CheckpointBudgetError(
                f"Checkpoint requires {size} bytes, exceeding {max_cache_bytes}"
            )
        if not isinstance(self.cache, DynamicCache):
            raise ValueError("Checkpoint requires DynamicCache")
        cached_tokens = len(self._tokens) - (self._pending is not None)
        if self.cache.get_seq_length() != cached_tokens:
            raise RuntimeError(
                "Cache length does not match the exact sampled-token boundary"
            )
        if self._prefix_tensor_versions is None or self._prefix_config is None:
            raise RuntimeError("Checkpoints require a version-tracked model")
        return SessionCheckpoint(
            self.model,
            self.tokens,
            self._pending,
            size,
            copy.deepcopy(self.cache),
            self.logits.detach().clone(),
            self._prefix_tensor_versions,
            self._prefix_config,
            frozenset(self._eos),
        )

    @classmethod
    def from_checkpoint(
        cls,
        model: PreTrainedModel,
        checkpoint: SessionCheckpoint,
    ) -> LiveSession:
        """Fork an independent session; no prefill or recurrent-state truncation."""
        if model is not checkpoint.model or not _is_eval_mode(model):
            raise ValueError("Checkpoint requires the same unchanged eval-mode model")
        if (
            _tensor_versions(model) != checkpoint._tensor_versions
            or _model_configuration(model) != checkpoint._config
        ):
            raise ValueError(
                "Model weights or configuration changed after checkpoint creation"
            )
        resumed = cls.__new__(cls)
        resumed.model = model
        resumed.cache = copy.deepcopy(checkpoint._cache)
        resumed.logits = checkpoint._logits.clone()
        resumed._tokens = list(checkpoint.tokens)
        resumed._loss_mask = [0] * len(checkpoint.tokens)
        resumed._token_logprobs = [None] * len(checkpoint.tokens)
        resumed._sampling = SamplingConfig()
        resumed._record_logprobs = False
        resumed._logit_processor = None
        resumed._last_processed_logits = None
        resumed._generator = None
        resumed._pending = checkpoint.pending_token
        resumed._eos = set(checkpoint._eos)
        resumed._prefix_tensor_versions = checkpoint._tensor_versions
        resumed._prefix_config = checkpoint._config
        resumed._cache_usable = True
        return resumed


class CheckpointStore:
    """Bounded process-local LRU store for exact-boundary hybrid checkpoints."""

    def __init__(
        self,
        max_total_bytes: int = 256 * 1024 * 1024,
        max_entries: int = 32,
    ) -> None:
        _validate_store_limits(max_total_bytes, max_entries)
        self.max_total_bytes = max_total_bytes
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[int, ...], SessionCheckpoint] = OrderedDict()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def entries(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def _evict_oldest(self) -> None:
        _, evicted = self._entries.popitem(last=False)
        self._total_bytes -= evicted.cache_bytes
        self.evictions += 1

    def put(self, checkpoint: SessionCheckpoint) -> None:
        if not isinstance(checkpoint, SessionCheckpoint):
            raise TypeError("CheckpointStore accepts only SessionCheckpoint instances")
        if checkpoint.cache_bytes > self.max_total_bytes:
            raise CheckpointBudgetError(
                f"Checkpoint requires {checkpoint.cache_bytes} bytes, "
                f"exceeding store budget {self.max_total_bytes}"
            )
        key = checkpoint.tokens
        existing = self._entries.pop(key, None)
        if existing is not None:
            self._total_bytes -= existing.cache_bytes
        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._total_bytes + checkpoint.cache_bytes > self.max_total_bytes
        ):
            self._evict_oldest()
        self._entries[key] = checkpoint
        self._total_bytes += checkpoint.cache_bytes

    def get(self, tokens: Sequence[int]) -> SessionCheckpoint | None:
        key = tuple(tokens)
        _validate_token_ids(key)
        checkpoint = self._entries.get(key)
        if checkpoint is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return checkpoint

    def match_prefix(
        self, tokens: Sequence[int]
    ) -> tuple[SessionCheckpoint, tuple[int, ...]] | None:
        """Return the longest stored prefix checkpoint and uncached suffix, if any."""
        target = tuple(tokens)
        _validate_token_ids(target)
        if not target:
            self.misses += 1
            return None
        best_key: tuple[int, ...] | None = None
        for key in self._entries:
            if (
                len(key) <= len(target)
                and target[: len(key)] == key
                and (best_key is None or len(key) > len(best_key))
            ):
                best_key = key
        if best_key is None:
            self.misses += 1
            return None
        self._entries.move_to_end(best_key)
        self.hits += 1
        return self._entries[best_key], target[len(best_key) :]

    def resume_prefix(
        self, model: PreTrainedModel, tokens: Sequence[int]
    ) -> tuple[LiveSession, int]:
        """Restore from the longest prefix checkpoint or cold-prefill on miss.

        Returns `(session, prefilled_tokens)` where `prefilled_tokens` counts
        tokens forwarded through the model to reach `tokens`.
        """
        target = tuple(tokens)
        matched = self.match_prefix(target)
        if matched is None:
            return LiveSession(model, target), len(target)
        checkpoint, suffix = matched
        session = LiveSession.from_checkpoint(model, checkpoint)
        if not suffix:
            return session, 0
        pending_tokens = 1 if checkpoint.pending_token is not None else 0
        session.inject(suffix)
        return session, len(suffix) + pending_tokens
