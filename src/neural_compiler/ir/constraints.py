"""R2 research track: vectorized logit-masking constraints for valid-by-construction decoding.

All constraints operate as pure `logit_processor(tokens, logits) -> masked_logits`
callables compatible with `LiveSession(..., logit_processor=...)`, returning a
cloned/masked tensor without mutating raw `session.logits`.
"""

from __future__ import annotations

import string
from collections.abc import Sequence

import torch
from transformers import PreTrainedTokenizerBase

from neural_compiler.bridge.native import Language
from neural_compiler.bridge.protocol import ProtocolError, _validate_allowed_languages

_WAT_ALLOWED_CHARS = frozenset(
    string.ascii_letters + string.digits + " \t\r\n()._$-;"
)


class AllowedTokenSetConstraint:
    """Mask every token ID outside a fixed allowed set to `-inf`."""

    def __init__(self, allowed_ids: Sequence[int], vocab_size: int) -> None:
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer")
        unique = tuple(sorted(set(allowed_ids)))
        if not unique:
            raise ValueError("allowed_ids must not be empty")
        if any(type(tid) is not int or not (0 <= tid < vocab_size) for tid in unique):
            raise ValueError("allowed_ids must be valid token IDs in [0, vocab_size)")
        self.vocab_size = vocab_size
        self.allowed_ids = unique
        mask = torch.ones(vocab_size, dtype=torch.bool)
        mask[list(unique)] = False
        self._disallow_mask = mask

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        if logits.shape[-1] != self.vocab_size:
            raise ValueError(
                f"Logits vocab_size {logits.shape[-1]} != constraint vocab_size {self.vocab_size}"
            )
        disallow = self._disallow_mask.to(device=logits.device)
        return logits.masked_fill(disallow.unsqueeze(0), float("-inf"))


class PrefixSequenceConstraint:
    """Force an exact token prefix starting at `start_index`, then pass through."""

    def __init__(self, prefix_ids: Sequence[int], *, start_index: int = 0) -> None:
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start_index must be a nonnegative integer")
        prefix = tuple(prefix_ids)
        if not prefix or any(type(tid) is not int or tid < 0 for tid in prefix):
            raise ValueError("prefix_ids must be a nonempty sequence of nonnegative ints")
        self.prefix_ids = prefix
        self.start_index = start_index

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        offset = len(tokens) - self.start_index
        if not (0 <= offset < len(self.prefix_ids)):
            return logits
        required = self.prefix_ids[offset]
        if required >= logits.shape[-1]:
            raise ValueError("Required prefix token ID exceeds logits vocabulary")
        masked = torch.full_like(logits, float("-inf"))
        masked[:, required] = logits[:, required]
        return masked


class ToolCallSyntaxConstraint:
    """Prevent illegal delimiter transitions and force `<function=run>` inside `<tool_call>`."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        allowed_languages: Sequence[Language] = ("python",),
        start_index: int = 0,
    ) -> None:
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start_index must be a nonnegative integer")
        self.allowed_languages = _validate_allowed_languages(allowed_languages)
        self.start_index = start_index
        markers: dict[str, int] = {}
        for marker in (
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|im_start|>",
            "<|im_end|>",
        ):
            ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(ids) != 1:
                raise ProtocolError(f"{marker} must be a single tokenizer token")
            markers[marker] = ids[0]
        self._start = markers["<tool_call>"]
        self._end = markers["</tool_call>"]
        # Any turn or tool-response delimiter resets tool-call state so literal
        # `<tool_call>` tokens inside system/user prompts or tool responses never
        # leak into assistant generation.
        self._reset_tokens = frozenset(
            (
                markers["</tool_call>"],
                markers["<tool_response>"],
                markers["</tool_response>"],
                markers["<|im_start|>"],
                markers["<|im_end|>"],
            )
        )
        self._outside_forbidden = (
            markers["</tool_call>"],
            markers["<tool_response>"],
            markers["</tool_response>"],
            markers["<|im_start|>"],
        )
        self._inside_forbidden = (
            markers["<tool_call>"],
            markers["<tool_response>"],
            markers["</tool_response>"],
            markers["<|im_start|>"],
            markers["<|im_end|>"],
        )
        prefix_text = (
            "\n<function=run>\n<parameter=code>\n"
            if self.allowed_languages == ("python",)
            else "\n<function=run>\n"
        )
        self._call_prefix = tuple(
            tokenizer.encode(prefix_text, add_special_tokens=False)
        )

    def _inside_call_offset(self, tokens: tuple[int, ...]) -> int | None:
        in_call = False
        start_pos = -1
        for idx in range(self.start_index, len(tokens)):
            tid = tokens[idx]
            if tid == self._start:
                in_call = True
                start_pos = idx
            elif tid in self._reset_tokens:
                in_call = False
                start_pos = -1
        if not in_call:
            return None
        return len(tokens) - (start_pos + 1)

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        offset = self._inside_call_offset(tokens)
        vocab = logits.shape[-1]
        if offset is None:
            out = logits.clone()
            for tid in self._outside_forbidden:
                if tid < vocab:
                    out[:, tid] = float("-inf")
            return out

        if offset < len(self._call_prefix):
            required = self._call_prefix[offset]
            if required < vocab:
                masked = torch.full_like(logits, float("-inf"))
                masked[:, required] = logits[:, required]
                return masked

        out = logits.clone()
        for tid in self._inside_forbidden:
            if tid < vocab:
                out[:, tid] = float("-inf")
        return out


class WatLexicalConstraint:
    """R2 lexical mask restricting tokens to valid WAT ASCII characters plus stop tokens."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        extra_allowed_ids: Sequence[int] = (),
    ) -> None:
        vocab_size = len(tokenizer)
        allowed: list[int] = []
        extra = set(extra_allowed_ids)
        for token_id in range(vocab_size):
            if token_id in extra:
                allowed.append(token_id)
                continue
            piece = tokenizer.decode([token_id], skip_special_tokens=False)
            if piece and all(ch in _WAT_ALLOWED_CHARS for ch in piece):
                allowed.append(token_id)
        if not allowed:
            raise ValueError("Tokenizer contains no valid WAT ASCII tokens")
        self._inner = AllowedTokenSetConstraint(allowed, vocab_size)

    @property
    def allowed_ids(self) -> tuple[int, ...]:
        return self._inner.allowed_ids

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        return self._inner(tokens, logits)


__all__ = [
    "AllowedTokenSetConstraint",
    "PrefixSequenceConstraint",
    "ToolCallSyntaxConstraint",
    "WatLexicalConstraint",
]
