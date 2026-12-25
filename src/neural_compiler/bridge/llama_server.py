"""P5 llama-server OpenAI-compatible serving backend and DecodeSession adapter.

Provides:
- Colab port 8081 safety checks (refusing loopback port 8080 under Colab unless
  explicitly overridden, avoiding collisions with Colab's Jupyter proxy).
- Non-destructive sampling & prefix-caching defaults (`repeat_penalty=1.0`,
  `min_p=0.0`, `cache_prompt=True`) plus optional GBNF grammar forwarding.
- Full `timings.prompt_ms` / `prompt_n` / `cache_n` / `predicted_ms` telemetry
  capture and suite-level aggregation.
- `LlamaServerSession` conforming directly to `EvaluationHarness`'s
  `DecodeSession` protocol (`decode_until` + `inject`).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizerBase

from .session import DecodeResult, SamplingConfig

DEFAULT_LLAMA_SERVER_HOST = "127.0.0.1"
DEFAULT_LLAMA_SERVER_PORT = 8081
DEFAULT_LLAMA_SERVER_BASE_URL = (
    f"http://{DEFAULT_LLAMA_SERVER_HOST}:{DEFAULT_LLAMA_SERVER_PORT}"
)
COLAB_RESERVED_PORTS: frozenset[int] = frozenset({8080})
COLAB_ENV_MARKERS: tuple[str, ...] = (
    "COLAB_RELEASE_TAG",
    "COLAB_GPU",
    "COLAB_TPU_ADDR",
    "COLAB_BACKEND_VERSION",
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LlamaServerError(RuntimeError):
    """HTTP, transport, or protocol error communicating with `llama-server`."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


def _validate_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_nonnegative_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


def _validate_token_ids(ids: Sequence[int], label: str) -> list[int]:
    if isinstance(ids, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of integer token IDs")
    out = list(ids)
    if not out or not all(type(tid) is int and tid >= 0 for tid in out):
        raise ValueError(f"{label} must be a non-empty sequence of nonnegative ints")
    return out


def is_colab_environment(env: Mapping[str, str] | None = None) -> bool:
    """Return True when running inside Google Colab (detected via env markers)."""
    source = os.environ if env is None else env
    return any(bool(source.get(marker)) for marker in COLAB_ENV_MARKERS)


def select_safe_llama_server_port(
    port: int = DEFAULT_LLAMA_SERVER_PORT,
    *,
    allow_colab_port_8080: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Validate a `llama-server` TCP port and guard against Colab's port 8080."""
    _validate_bool(allow_colab_port_8080, "allow_colab_port_8080")
    if type(port) is not int or not (1 <= port <= 65535):
        raise ValueError("port must be an integer between 1 and 65535")
    if (
        not allow_colab_port_8080
        and port in COLAB_RESERVED_PORTS
        and is_colab_environment(env)
    ):
        raise ValueError(
            f"Port {port} conflicts with Google Colab's internal proxy; "
            f"use port {DEFAULT_LLAMA_SERVER_PORT} (or set allow_colab_port_8080=True)."
        )
    return port


def validate_llama_server_url(
    base_url: str,
    *,
    allow_colab_port_8080: bool = False,
    env: Mapping[str, str] | None = None,
) -> str:
    """Validate and normalize a `llama-server` base URL with Colab port-8081 safety."""
    _validate_bool(allow_colab_port_8080, "allow_colab_port_8080")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty http(s) URL")
    normalized = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(normalized)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid llama-server base_url: {base_url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(
            f"llama-server base_url must not include query or fragment: {base_url!r}"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in llama-server base_url: {base_url!r}") from exc
    if port is not None:
        if (
            not allow_colab_port_8080
            and parsed.hostname.lower() in _LOOPBACK_HOSTS
            and port in COLAB_RESERVED_PORTS
            and is_colab_environment(env)
        ):
            raise ValueError(
                f"Loopback port {port} in {base_url!r} conflicts with Google Colab's "
                f"internal proxy; bind llama-server to port {DEFAULT_LLAMA_SERVER_PORT}."
            )
    return normalized


def build_llama_server_command(
    model_path: str | Path,
    *,
    server_bin: str = "llama-server",
    host: str = DEFAULT_LLAMA_SERVER_HOST,
    port: int = DEFAULT_LLAMA_SERVER_PORT,
    ctx_size: int = 8192,
    n_gpu_layers: int = -1,
    parallel: int = 1,
    chat_template_file: str | Path | None = None,
    alias: str | None = None,
    allow_colab_port_8080: bool = False,
    env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a validated `llama-server` CLI launch command (default port 8081)."""
    if not isinstance(server_bin, str) or not server_bin.strip():
        raise ValueError("server_bin must be a non-empty executable name or path")
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a non-empty bind address")
    safe_port = select_safe_llama_server_port(
        port, allow_colab_port_8080=allow_colab_port_8080, env=env
    )
    _validate_positive_int(ctx_size, "ctx_size")
    if type(n_gpu_layers) is not int or n_gpu_layers < -1:
        raise ValueError("n_gpu_layers must be an integer >= -1")
    _validate_positive_int(parallel, "parallel")
    cmd = [
        server_bin.strip(),
        "--model",
        str(model_path),
        "--host",
        host.strip(),
        "--port",
        str(safe_port),
        "--ctx-size",
        str(ctx_size),
        "--n-gpu-layers",
        str(n_gpu_layers),
        "--parallel",
        str(parallel),
    ]
    if alias is not None:
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("alias must be a non-empty string or None")
        cmd.extend(["--alias", alias.strip()])
    if chat_template_file is not None:
        cmd.extend(["--jinja", "--chat-template-file", str(chat_template_file)])
    if extra_args:
        if isinstance(extra_args, (str, bytes)):
            raise ValueError("extra_args must be a sequence of CLI argument strings")
        cmd.extend(str(arg) for arg in extra_args)
    return cmd


@dataclass(frozen=True)
class LlamaServerConfig:
    """Client configuration for P5 `llama-server` OpenAI-compatible serving."""

    base_url: str = DEFAULT_LLAMA_SERVER_BASE_URL
    model: str = "qwen3.5"
    api_key: str | None = None
    repeat_penalty: float = 1.0
    min_p: float = 0.0
    cache_prompt: bool = True
    slot_id: int | None = 0
    request_timeout: float = 120.0
    use_token_ids: bool = True
    return_tokens: bool = True
    allow_colab_port_8080: bool = False

    def __post_init__(self) -> None:
        normalized = validate_llama_server_url(
            self.base_url, allow_colab_port_8080=self.allow_colab_port_8080
        )
        object.__setattr__(self, "base_url", normalized)
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if self.api_key is not None and (
            not isinstance(self.api_key, str) or not self.api_key.strip()
        ):
            raise ValueError("api_key must be a non-empty string or None")
        rp = _validate_nonnegative_finite(self.repeat_penalty, "repeat_penalty")
        if rp <= 0.0:
            raise ValueError("repeat_penalty must be > 0")
        mp = _validate_nonnegative_finite(self.min_p, "min_p")
        if mp > 1.0:
            raise ValueError("min_p must be in [0.0, 1.0]")
        _validate_bool(self.cache_prompt, "cache_prompt")
        if self.slot_id is not None and (
            type(self.slot_id) is not int or self.slot_id < 0
        ):
            raise ValueError("slot_id must be a nonnegative integer or None")
        timeout = _validate_nonnegative_finite(self.request_timeout, "request_timeout")
        if timeout <= 0.0:
            raise ValueError("request_timeout must be > 0")
        _validate_bool(self.use_token_ids, "use_token_ids")
        _validate_bool(self.return_tokens, "return_tokens")
        _validate_bool(self.allow_colab_port_8080, "allow_colab_port_8080")


def _opt_float(mapping: Mapping[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _opt_int(mapping: Mapping[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    if type(value) is int and value >= 0:
        return value
    return None


@dataclass(frozen=True)
class LlamaServerTimings:
    """Per-request `llama-server` timings and prefix-cache telemetry."""

    prompt_ms: float | None = None
    prompt_n: int | None = None
    prompt_per_second: float | None = None
    predicted_ms: float | None = None
    predicted_n: int | None = None
    predicted_per_second: float | None = None
    cache_n: int | None = None
    wall_ms: float = 0.0

    @property
    def prompt_cache_hit(self) -> bool:
        return self.cache_n is not None and self.cache_n > 0

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        wall_ms: float,
    ) -> LlamaServerTimings:
        raw_timings = payload.get("timings")
        timings: Mapping[str, Any] = (
            raw_timings if isinstance(raw_timings, Mapping) else {}
        )
        raw_usage = payload.get("usage")
        usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}

        prompt_n = _opt_int(timings, "prompt_n")
        if prompt_n is None:
            prompt_n = _opt_int(usage, "prompt_tokens")
        predicted_n = _opt_int(timings, "predicted_n")
        if predicted_n is None:
            predicted_n = _opt_int(usage, "completion_tokens")
        cache_n = _opt_int(timings, "cache_n")
        if cache_n is None:
            details = usage.get("prompt_tokens_details")
            if isinstance(details, Mapping):
                cache_n = _opt_int(details, "cached_tokens")

        return cls(
            prompt_ms=_opt_float(timings, "prompt_ms"),
            prompt_n=prompt_n,
            prompt_per_second=_opt_float(timings, "prompt_per_second"),
            predicted_ms=_opt_float(timings, "predicted_ms"),
            predicted_n=predicted_n,
            predicted_per_second=_opt_float(timings, "predicted_per_second"),
            cache_n=cache_n,
            wall_ms=_validate_nonnegative_finite(wall_ms, "wall_ms"),
        )


def summarize_llama_server_timings(
    records: Sequence[LlamaServerTimings],
) -> dict[str, object]:
    """Aggregate `timings.prompt_ms` and cache telemetry without imputing missing samples."""
    prompt_ms_vals = [r.prompt_ms for r in records if r.prompt_ms is not None]
    predicted_ms_vals = [r.predicted_ms for r in records if r.predicted_ms is not None]
    prompt_n_vals = [r.prompt_n for r in records if r.prompt_n is not None]
    predicted_n_vals = [r.predicted_n for r in records if r.predicted_n is not None]
    cache_n_vals = [r.cache_n for r in records if r.cache_n is not None]
    return {
        "turns": len(records),
        "prompt_ms_samples": len(prompt_ms_vals),
        "total_prompt_ms": sum(prompt_ms_vals) if prompt_ms_vals else None,
        "median_prompt_ms": statistics.median(prompt_ms_vals)
        if prompt_ms_vals
        else None,
        "predicted_ms_samples": len(predicted_ms_vals),
        "total_predicted_ms": sum(predicted_ms_vals) if predicted_ms_vals else None,
        "total_prompt_n": sum(prompt_n_vals) if prompt_n_vals else None,
        "total_predicted_n": sum(predicted_n_vals) if predicted_n_vals else None,
        "total_cache_n": sum(cache_n_vals) if cache_n_vals else None,
        "cache_hit_turns": sum(1 for r in records if r.prompt_cache_hit),
        "total_wall_ms": sum(r.wall_ms for r in records),
    }


@dataclass(frozen=True)
class LlamaServerCompletion:
    """Parsed completion response from `llama-server`."""

    text: str
    finish_reason: str
    token_ids: tuple[int, ...] | None
    timings: LlamaServerTimings
    stopped_word: str | None = None
    slot_id: int | None = None
    raw_response: Mapping[str, Any] = ()  # type: ignore[assignment]


class LlamaServerClient:
    """Thin stdlib HTTP client for `llama-server` OpenAI-compatible endpoints."""

    def __init__(self, config: LlamaServerConfig | None = None) -> None:
        self.config = LlamaServerConfig() if config is None else config
        parsed = urllib.parse.urlsplit(self.config.base_url)
        self._is_loopback = (
            parsed.hostname is not None
            and parsed.hostname.lower() in _LOOPBACK_HOSTS
        )

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key is not None:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], float]:
        req_timeout = (
            self.config.request_timeout
            if timeout is None
            else _validate_nonnegative_finite(timeout, "timeout")
        )
        if req_timeout <= 0.0:
            raise ValueError("timeout must be > 0")
        url = f"{self.config.base_url}{path}"
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )
        request = urllib.request.Request(
            url,
            data=body,
            headers=self._headers(),
            method=method,
        )
        opener = _NO_PROXY_OPENER if self._is_loopback else urllib.request.build_opener()
        t0 = time.perf_counter()
        try:
            with opener.open(request, timeout=req_timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            raise LlamaServerError(
                f"llama-server HTTP {exc.code} on {method} {path}: {err_body or exc.reason}",
                status_code=exc.code,
                response_body=err_body,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaServerError(
                f"llama-server transport error on {method} {path}: {exc}"
            ) from exc
        wall_ms = (time.perf_counter() - t0) * 1000.0
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LlamaServerError(
                f"llama-server returned invalid JSON on {method} {path}: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise LlamaServerError(
                f"llama-server response on {method} {path} must be a JSON object"
            )
        return decoded, wall_ms

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Query `GET /health` on `llama-server`."""
        data, _ = self._request_json("GET", "/health", timeout=timeout)
        return data

    def _build_sampling_fields(
        self,
        *,
        max_tokens: int,
        sampling: SamplingConfig | None,
        stop: Sequence[str],
        grammar: str | None,
        slot_id: int | None,
        cache_prompt: bool | None,
        repeat_penalty: float | None,
        min_p: float | None,
    ) -> dict[str, Any]:
        _validate_positive_int(max_tokens, "max_tokens")
        cfg_sampling = SamplingConfig() if sampling is None else sampling
        if not isinstance(cfg_sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig instance or None")
        eff_cache = (
            self.config.cache_prompt
            if cache_prompt is None
            else _validate_bool(cache_prompt, "cache_prompt")
        )
        eff_rp = (
            self.config.repeat_penalty
            if repeat_penalty is None
            else _validate_nonnegative_finite(repeat_penalty, "repeat_penalty")
        )
        if eff_rp <= 0.0:
            raise ValueError("repeat_penalty must be > 0")
        eff_min_p = (
            self.config.min_p
            if min_p is None
            else _validate_nonnegative_finite(min_p, "min_p")
        )
        if eff_min_p > 1.0:
            raise ValueError("min_p must be in [0.0, 1.0]")

        fields: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": cfg_sampling.temperature,
            "top_p": cfg_sampling.top_p,
            "repeat_penalty": eff_rp,
            "min_p": eff_min_p,
            "cache_prompt": eff_cache,
            "stream": False,
        }
        if cfg_sampling.top_k is not None:
            fields["top_k"] = cfg_sampling.top_k
        if cfg_sampling.seed is not None:
            fields["seed"] = cfg_sampling.seed
        if stop:
            if isinstance(stop, (str, bytes)):
                raise ValueError("stop must be a sequence of stop strings")
            fields["stop"] = [str(s) for s in stop]
        if grammar is not None:
            if not isinstance(grammar, str) or not grammar.strip():
                raise ValueError("grammar must be a non-empty GBNF string or None")
            fields["grammar"] = grammar
        if slot_id is not None:
            if type(slot_id) is not int or slot_id < 0:
                raise ValueError("slot_id must be a nonnegative integer or None")
            fields["id_slot"] = slot_id
        return fields

    def _parse_completion_payload(
        self,
        data: dict[str, Any],
        *,
        wall_ms: float,
        chat: bool,
    ) -> LlamaServerCompletion:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LlamaServerError("llama-server response is missing choices[0]")
        choice = choices[0]
        if chat:
            message = choice.get("message")
            if not isinstance(message, dict):
                raise LlamaServerError("llama-server chat response missing choices[0].message")
            text = str(message.get("content") or "")
        else:
            raw_text = choice.get("text")
            if not isinstance(raw_text, str):
                raise LlamaServerError("llama-server completion response missing choices[0].text")
            text = raw_text
        finish_reason = str(choice.get("finish_reason") or "stop")
        raw_tokens = choice.get("tokens")
        if raw_tokens is None:
            raw_tokens = data.get("tokens")
        token_ids: tuple[int, ...] | None = None
        if isinstance(raw_tokens, list) and all(
            type(tid) is int and tid >= 0 for tid in raw_tokens
        ):
            token_ids = tuple(raw_tokens)

        stopped_word: str | None = None
        for candidate in (
            choice.get("stopped_word"),
            choice.get("stopping_word"),
            data.get("stopped_word"),
            data.get("stopping_word"),
        ):
            if isinstance(candidate, str) and candidate:
                stopped_word = candidate
                break

        raw_slot = data.get("id_slot")
        slot_id = raw_slot if type(raw_slot) is int and raw_slot >= 0 else None
        timings = LlamaServerTimings.from_payload(data, wall_ms=wall_ms)
        return LlamaServerCompletion(
            text=text,
            finish_reason=finish_reason,
            token_ids=token_ids,
            timings=timings,
            stopped_word=stopped_word,
            slot_id=slot_id,
            raw_response=data,
        )

    def complete(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int,
        sampling: SamplingConfig | None = None,
        stop: Sequence[str] = (),
        grammar: str | None = None,
        slot_id: int | None = None,
        use_default_slot: bool = True,
        cache_prompt: bool | None = None,
        repeat_penalty: float | None = None,
        min_p: float | None = None,
        return_tokens: bool | None = None,
        timeout: float | None = None,
    ) -> LlamaServerCompletion:
        """Call `POST /v1/completions` with prompt caching and non-destructive sampling."""
        eff_slot = self.config.slot_id if (slot_id is None and use_default_slot) else slot_id
        payload = self._build_sampling_fields(
            max_tokens=max_tokens,
            sampling=sampling,
            stop=stop,
            grammar=grammar,
            slot_id=eff_slot,
            cache_prompt=cache_prompt,
            repeat_penalty=repeat_penalty,
            min_p=min_p,
        )
        if isinstance(prompt, str):
            if not prompt:
                raise ValueError("prompt must be non-empty")
            payload["prompt"] = prompt
        else:
            payload["prompt"] = _validate_token_ids(prompt, "prompt")
        eff_return_tokens = (
            self.config.return_tokens
            if return_tokens is None
            else _validate_bool(return_tokens, "return_tokens")
        )
        if eff_return_tokens:
            payload["return_tokens"] = True
        data, wall_ms = self._request_json(
            "POST", "/v1/completions", payload, timeout=timeout
        )
        return self._parse_completion_payload(data, wall_ms=wall_ms, chat=False)

    def chat_complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        tools: Sequence[Mapping[str, Any]] | None = None,
        sampling: SamplingConfig | None = None,
        stop: Sequence[str] = (),
        grammar: str | None = None,
        slot_id: int | None = None,
        use_default_slot: bool = True,
        cache_prompt: bool | None = None,
        repeat_penalty: float | None = None,
        min_p: float | None = None,
        enable_thinking: bool = False,
        timeout: float | None = None,
    ) -> LlamaServerCompletion:
        """Call `POST /v1/chat/completions` with non-destructive defaults and timings."""
        _validate_bool(enable_thinking, "enable_thinking")
        if not messages:
            raise ValueError("messages must be non-empty")
        eff_slot = self.config.slot_id if (slot_id is None and use_default_slot) else slot_id
        payload = self._build_sampling_fields(
            max_tokens=max_tokens,
            sampling=sampling,
            stop=stop,
            grammar=grammar,
            slot_id=eff_slot,
            cache_prompt=cache_prompt,
            repeat_penalty=repeat_penalty,
            min_p=min_p,
        )
        payload["messages"] = [dict(m) for m in messages]
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if tools is not None:
            payload["tools"] = [dict(t) for t in tools]
        data, wall_ms = self._request_json(
            "POST", "/v1/chat/completions", payload, timeout=timeout
        )
        return self._parse_completion_payload(data, wall_ms=wall_ms, chat=True)


def _ends_with_subseq(seq: Sequence[int], suffix: Sequence[int]) -> bool:
    if not suffix or len(seq) < len(suffix):
        return False
    return list(seq[-len(suffix) :]) == list(suffix)


class LlamaServerSession:
    """`DecodeSession`-compatible multi-turn session backed by `llama-server`.

    Maintains the exact token sequence across tool-call turns and sends
    `cache_prompt=True` (with optional `id_slot`) so `llama-server` reuses its
    KV / recurrent prefix cache across tool-response injections.
    """

    def __init__(
        self,
        client: LlamaServerClient,
        tokenizer: PreTrainedTokenizerBase,
        prompt_ids: Sequence[int],
        *,
        sampling: SamplingConfig | None = None,
        grammar: str | None = None,
        stop_sequences: Sequence[str] = ("</tool_call>",),
        slot_id: int | None = None,
        use_default_slot: bool = True,
        use_token_ids: bool | None = None,
    ) -> None:
        if not isinstance(client, LlamaServerClient):
            raise TypeError("client must be a LlamaServerClient instance")
        if sampling is not None and not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig instance or None")
        if grammar is not None and (not isinstance(grammar, str) or not grammar.strip()):
            raise ValueError("grammar must be a non-empty GBNF string or None")
        if isinstance(stop_sequences, (str, bytes)):
            raise ValueError("stop_sequences must be a sequence of strings")
        eos_id = tokenizer.eos_token_id
        if isinstance(eos_id, list):
            if not eos_id or not all(type(tid) is int and tid >= 0 for tid in eos_id):
                raise ValueError("tokenizer.eos_token_id must contain nonnegative ints")
            primary_eos = eos_id[0]
            eos_set = set(eos_id)
        elif type(eos_id) is int and eos_id >= 0:
            primary_eos = eos_id
            eos_set = {eos_id}
        else:
            raise ValueError("tokenizer must define a valid integer eos_token_id")

        self.client = client
        self.tokenizer = tokenizer
        self._tokens: list[int] = _validate_token_ids(prompt_ids, "prompt_ids")
        self._sampling = SamplingConfig() if sampling is None else sampling
        self._grammar = grammar
        self._stop_sequences = tuple(str(s) for s in stop_sequences)
        self._slot_id = (
            client.config.slot_id
            if (slot_id is None and use_default_slot)
            else slot_id
        )
        self._use_token_ids = (
            client.config.use_token_ids
            if use_token_ids is None
            else _validate_bool(use_token_ids, "use_token_ids")
        )
        self._eos_id = primary_eos
        self._eos_ids = eos_set
        self._timings: list[LlamaServerTimings] = []

    @property
    def tokens(self) -> tuple[int, ...]:
        return tuple(self._tokens)

    @property
    def turn_timings(self) -> tuple[LlamaServerTimings, ...]:
        return tuple(self._timings)

    def timings_summary(self) -> dict[str, object]:
        return summarize_llama_server_timings(self._timings)

    def inject(self, response_ids: Sequence[int]) -> None:
        ids = _validate_token_ids(response_ids, "response_ids")
        self._tokens.extend(ids)

    def decode_until(
        self,
        max_new_tokens: int,
        on_token: Callable[[int], bool] | None = None,
    ) -> DecodeResult:
        _validate_positive_int(max_new_tokens, "max_new_tokens")
        if on_token is not None and not callable(on_token):
            raise ValueError("on_token must be callable or None")

        prompt: str | list[int] = (
            list(self._tokens)
            if self._use_token_ids
            else self.tokenizer.decode(self._tokens, skip_special_tokens=False)
        )
        completion = self.client.complete(
            prompt,
            max_tokens=max_new_tokens,
            sampling=self._sampling,
            stop=self._stop_sequences,
            grammar=self._grammar,
            slot_id=self._slot_id,
            use_default_slot=False,
        )
        self._timings.append(completion.timings)

        if completion.token_ids is not None:
            generated_ids = list(completion.token_ids)
        else:
            generated_ids = list(
                self.tokenizer.encode(completion.text, add_special_tokens=False)
            )

        if completion.finish_reason == "stop" and completion.stopped_word:
            stop_ids = list(
                self.tokenizer.encode(completion.stopped_word, add_special_tokens=False)
            )
            if stop_ids and not _ends_with_subseq(generated_ids, stop_ids):
                generated_ids.extend(stop_ids)

        emitted: list[int] = []
        for tid in generated_ids:
            if type(tid) is not int or tid < 0:
                raise LlamaServerError(f"Invalid token ID returned by llama-server: {tid!r}")
            self._tokens.append(tid)
            emitted.append(tid)
            if tid in self._eos_ids:
                if on_token is not None:
                    on_token(tid)
                return DecodeResult(tuple(emitted), "eos")
            if on_token is not None and on_token(tid):
                return DecodeResult(tuple(emitted), "stop")
            if len(emitted) >= max_new_tokens:
                return DecodeResult(tuple(emitted), "length")

        if completion.finish_reason == "length":
            if len(emitted) != max_new_tokens:
                raise LlamaServerError(
                    f"llama-server reported finish_reason='length' with {len(emitted)} tokens "
                    f"(expected {max_new_tokens}); enable return_tokens=True to avoid "
                    "re-tokenization drift."
                )
            return DecodeResult(tuple(emitted), "length")

        # Server stopped on EOS and stripped the EOS token from `text`/`tokens`.
        self._tokens.append(self._eos_id)
        emitted.append(self._eos_id)
        if on_token is not None:
            on_token(self._eos_id)
        return DecodeResult(tuple(emitted), "eos")


def make_llama_server_session_factory(
    client: LlamaServerClient,
    tokenizer: PreTrainedTokenizerBase,
    *,
    sampling: SamplingConfig | None = None,
    grammar: str | None = None,
    stop_sequences: Sequence[str] = ("</tool_call>",),
    slot_id: int | None = None,
    use_default_slot: bool = True,
    use_token_ids: bool | None = None,
    on_session: Callable[[LlamaServerSession], None] | None = None,
) -> Callable[[Sequence[int]], LlamaServerSession]:
    """Create a `session_factory` pluggable directly into `EvaluationHarness`."""
    if on_session is not None and not callable(on_session):
        raise ValueError("on_session must be callable or None")

    def factory(prompt_ids: Sequence[int]) -> LlamaServerSession:
        session = LlamaServerSession(
            client,
            tokenizer,
            prompt_ids,
            sampling=sampling,
            grammar=grammar,
            stop_sequences=stop_sequences,
            slot_id=slot_id,
            use_default_slot=use_default_slot,
            use_token_ids=use_token_ids,
        )
        if on_session is not None:
            on_session(session)
        return session

    return factory
