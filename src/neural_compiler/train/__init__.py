"""P2/P3 training primitives: masked SFT, GRPO, pure-PyTorch LoRA, and training loops."""

from .loops import (
    TrainConfig,
    TrainMode,
    TrainStepMetrics,
    TrainSummary,
    run_grpo_training,
    run_sft_training,
)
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
from .online import (
    OnlineGRPOConfig,
    OnlineGRPOIterationMetrics,
    OnlineGRPOSummary,
    run_online_grpo,
)

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "GRPOConfig",
    "GRPOLossOutput",
    "LORA_METADATA_KEY",
    "LoRAConfig",
    "LoRALinear",
    "OnlineGRPOConfig",
    "OnlineGRPOIterationMetrics",
    "OnlineGRPOSummary",
    "SFTLossOutput",
    "TrainConfig",
    "TrainMode",
    "TrainStepMetrics",
    "TrainSummary",
    "compute_group_advantages",
    "count_trainable_parameters",
    "grpo_loss",
    "inject_lora",
    "load_lora_weights",
    "lora_parameters",
    "lora_state_dict",
    "masked_sft_loss",
    "merge_lora",
    "run_grpo_training",
    "run_online_grpo",
    "run_sft_training",
    "save_lora_weights",
]
