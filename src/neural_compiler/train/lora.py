"""Pure-PyTorch LoRA adapters with safetensors persistence and zero-overhead merge.

Targets Qwen3.5 full-attention and Gated DeltaNet linear-attention projections
without adding third-party fine-tuning dependencies to the locked baseline.
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)

LORA_METADATA_KEY = "neural_compiler_lora_config"


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for low-rank adapter injection."""

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (int, float))
            or not math.isfinite(self.alpha)
            or self.alpha <= 0.0
        ):
            raise ValueError("alpha must be a finite positive number")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not (0.0 <= self.dropout < 1.0)
        ):
            raise ValueError("dropout must be a finite number in [0, 1)")
        if not isinstance(self.target_modules, tuple) or not self.target_modules:
            raise ValueError("target_modules must be a nonempty tuple of module names")
        if any(
            not isinstance(name, str) or not name.strip()
            for name in self.target_modules
        ):
            raise ValueError("target_modules entries must be nonempty strings")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must not contain duplicates")

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.rank)


class LoRALinear(nn.Module):
    """Frozen `nn.Linear` augmented with trainable low-rank factors `B @ A`."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear requires an nn.Linear base module")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        # Keep LoRA parameters in float32 for bf16/fp16 base weights so small
        # AdamW updates do not underflow below reduced-precision ULP resolution.
        adapter_dtype = (
            torch.float32
            if base.weight.dtype in (torch.float16, torch.bfloat16)
            else base.weight.dtype
        )
        self.lora_a = nn.Parameter(
            torch.empty((rank, base.in_features), device=device, dtype=adapter_dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, rank), device=device, dtype=adapter_dtype)
        )
        self._lora_disabled: bool = False
        self._override_lora: tuple[torch.Tensor, torch.Tensor] | None = None
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self._lora_disabled:
            return out
        if self._override_lora is not None:
            lora_a, lora_b = self._override_lora
        else:
            lora_a, lora_b = self.lora_a, self.lora_b
        dropped = self.dropout(x)
        if dropped.dtype != lora_a.dtype:
            dropped = dropped.to(dtype=lora_a.dtype)
        delta = F.linear(F.linear(dropped, lora_a), lora_b) * self.scaling
        if delta.dtype != out.dtype:
            delta = delta.to(dtype=out.dtype)
        return out + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Fold adapter weights into a standalone `nn.Linear` with zero overhead."""
        delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(
            (self.base.weight.float() + delta).to(dtype=self.base.weight.dtype)
        )
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _set_submodule(root: nn.Module, qualified_name: str, replacement: nn.Module) -> None:
    parts = qualified_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def inject_lora(
    model: nn.Module,
    config: LoRAConfig = LoRAConfig(),
    *,
    freeze_base: bool = True,
) -> tuple[str, ...]:
    """Replace target `nn.Linear` submodules with `LoRALinear` adapters."""
    if not isinstance(config, LoRAConfig):
        raise TypeError("config must be a LoRAConfig instance")
    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    targets = set(config.target_modules)
    matches: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and isinstance(module, nn.Linear):
            matches.append((name, module))
    if not matches:
        raise ValueError(
            f"No nn.Linear modules matched target_modules={config.target_modules}"
        )

    replaced: list[str] = []
    for name, linear in matches:
        adapter = LoRALinear(
            linear,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        _set_submodule(model, name, adapter)
        replaced.append(name)
    return tuple(replaced)


def lora_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield trainable `lora_a` and `lora_b` parameters from `model`."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_a
            yield module.lora_b


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract independent detached contiguous CPU adapter tensors keyed by module name."""
    tensors: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            tensors[f"{name}.lora_a"] = (
                module.lora_a.detach().to("cpu").clone().contiguous()
            )
            tensors[f"{name}.lora_b"] = (
                module.lora_b.detach().to("cpu").clone().contiguous()
            )
    return tensors


def save_lora_weights(
    model: nn.Module,
    destination: Path | str,
    config: LoRAConfig,
) -> Path:
    """Save LoRA adapter weights and config metadata to a safetensors file."""
    if not isinstance(config, LoRAConfig):
        raise TypeError("config must be a LoRAConfig instance")
    tensors = lora_state_dict(model)
    if not tensors:
        raise ValueError("Model contains no LoRALinear modules to save")
    path = Path(destination)
    metadata = {
        LORA_METADATA_KEY: json.dumps(
            {
                "rank": config.rank,
                "alpha": config.alpha,
                "dropout": config.dropout,
                "target_modules": list(config.target_modules),
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
    }
    save_file(tensors, str(path), metadata=metadata)
    return path


def load_lora_weights(
    model: nn.Module,
    source: Path | str,
    *,
    inject_if_needed: bool = False,
) -> LoRAConfig:
    """Load safetensors LoRA weights strictly into `model` and return its config."""
    path = Path(source)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
        if LORA_METADATA_KEY not in metadata:
            raise ValueError(f"Missing {LORA_METADATA_KEY} metadata in {path}")
        raw_cfg = json.loads(metadata[LORA_METADATA_KEY])
        config = LoRAConfig(
            rank=raw_cfg["rank"],
            alpha=raw_cfg["alpha"],
            dropout=raw_cfg["dropout"],
            target_modules=tuple(raw_cfg["target_modules"]),
        )
        loaded_keys = set(reader.keys())
        tensors = {key: reader.get_tensor(key) for key in loaded_keys}

    adapters = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not adapters and inject_if_needed:
        inject_lora(model, config)
        adapters = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, LoRALinear)
        }

    expected_keys = {
        f"{name}.{suffix}"
        for name in adapters
        for suffix in ("lora_a", "lora_b")
    }
    if expected_keys != loaded_keys:
        missing = sorted(expected_keys - loaded_keys)
        unexpected = sorted(loaded_keys - expected_keys)
        raise ValueError(
            f"LoRA weight key mismatch (missing={missing}, unexpected={unexpected})"
        )

    with torch.no_grad():
        for name, adapter in adapters.items():
            for suffix in ("lora_a", "lora_b"):
                target = getattr(adapter, suffix)
                src = tensors[f"{name}.{suffix}"]
                if tuple(src.shape) != tuple(target.shape):
                    raise ValueError(
                        f"Shape mismatch for {name}.{suffix}: "
                        f"expected {tuple(target.shape)}, got {tuple(src.shape)}"
                    )
                target.copy_(src.to(device=target.device, dtype=target.dtype))
    return config


def merge_lora(model: nn.Module) -> tuple[str, ...]:
    """Fold all `LoRALinear` adapters back into plain `nn.Linear` layers."""
    adapters: list[tuple[str, LoRALinear]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]
    if not adapters:
        return ()
    merged_names: list[str] = []
    for name, adapter in adapters:
        _set_submodule(model, name, adapter.merged_linear())
        merged_names.append(name)
    return tuple(merged_names)


@contextmanager
def lora_reference_context(
    model: nn.Module,
    ref_state: Mapping[str, torch.Tensor] | None = None,
) -> Generator[None, None, None]:
    """Temporarily evaluate `model` as a frozen reference without copying base weights.

    When `ref_state` is None, all `LoRALinear` deltas are bypassed (evaluating the
    exact frozen base model). When `ref_state` is supplied (e.g. a snapshot of
    initial SFT LoRA tensors), adapters evaluate those tensors via non-mutating
    overrides so active `lora_a`/`lora_b` autograd versions and optimizer state
    remain untouched. Submodule training flags are restored on exit.
    """
    adapters = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not adapters:
        raise ValueError(
            "Model contains no LoRALinear modules for zero-copy reference evaluation"
        )
    if ref_state is not None:
        expected_keys = {
            f"{name}.{suffix}"
            for name in adapters
            for suffix in ("lora_a", "lora_b")
        }
        provided_keys = set(ref_state.keys())
        if expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            unexpected = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"Reference LoRA key mismatch (missing={missing}, unexpected={unexpected})"
            )

    saved_training = [(mod, mod.training) for mod in model.modules()]
    saved_adapters = {
        name: (adapter._lora_disabled, adapter._override_lora)
        for name, adapter in adapters.items()
    }
    try:
        model.eval()
        for name, adapter in adapters.items():
            if ref_state is None:
                adapter._lora_disabled = True
                adapter._override_lora = None
            else:
                src_a = ref_state[f"{name}.lora_a"]
                src_b = ref_state[f"{name}.lora_b"]
                if tuple(src_a.shape) != tuple(adapter.lora_a.shape) or tuple(
                    src_b.shape
                ) != tuple(adapter.lora_b.shape):
                    raise ValueError(
                        f"Reference LoRA shape mismatch for {name!r}"
                    )
                adapter._lora_disabled = False
                adapter._override_lora = (
                    src_a.detach().to(
                        device=adapter.lora_a.device, dtype=adapter.lora_a.dtype
                    ),
                    src_b.detach().to(
                        device=adapter.lora_b.device, dtype=adapter.lora_b.dtype
                    ),
                )
        yield
    finally:
        for name, adapter in adapters.items():
            disabled, override = saved_adapters[name]
            adapter._lora_disabled = disabled
            adapter._override_lora = override
        for mod, was_training in saved_training:
            mod.train(was_training)


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(trainable_params, total_params)` for logging and budget checks."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


__all__ = [
    "DEFAULT_LORA_TARGETS",
    "LORA_METADATA_KEY",
    "LoRAConfig",
    "LoRALinear",
    "count_trainable_parameters",
    "inject_lora",
    "load_lora_weights",
    "lora_parameters",
    "lora_reference_context",
    "lora_state_dict",
    "merge_lora",
    "save_lora_weights",
]
