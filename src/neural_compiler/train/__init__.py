"""P2/P3 training primitives: masked SFT, GRPO, and pure-PyTorch LoRA adapters."""

from .lora import (
    DEFAULT_LORA_TARGETS,
    LORA_METADATA_KEY,
    LoRAConfig,
    LoRALinear,
    count_trainable_parameters,
    inject_lora,
    load_lora_weights,
    lora_parameters,
    lora_state_dict,
    merge_lora,
    save_lora_weights,
)
from .objectives import (
    GRPOConfig,
    GRPOLossOutput,
    SFTLossOutput,
    compute_group_advantages,
    grpo_loss,
    masked_sft_loss,
)

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "GRPOConfig",
    "GRPOLossOutput",
    "LORA_METADATA_KEY",
    "LoRAConfig",
    "LoRALinear",
    "SFTLossOutput",
    "compute_group_advantages",
    "count_trainable_parameters",
    "grpo_loss",
    "inject_lora",
    "load_lora_weights",
    "lora_parameters",
    "lora_state_dict",
    "masked_sft_loss",
    "merge_lora",
    "save_lora_weights",
]
