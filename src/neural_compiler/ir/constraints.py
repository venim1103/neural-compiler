"""R2 research track: vectorized logit-masking constraints for valid-by-construction decoding.

All constraints operate as pure `logit_processor(tokens, logits) -> masked_logits`
callables compatible with `LiveSession(..., logit_processor=...)`, returning a
cloned/masked tensor without mutating raw `session.logits`.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Sequence

import torch
from transformers import PreTrainedTokenizerBase

from neural_compiler.bridge.native import Language
from neural_compiler.bridge.protocol import ProtocolError, _validate_allowed_languages
from neural_compiler.ir.dsl import DSL_INTRINSICS, DSLCompileError, compile_dsl_to_wat

_WAT_ALLOWED_CHARS = frozenset(
    string.ascii_letters + string.digits + " \t\r\n()._$-;"
)

_DSL_CODE_ALLOWED_CHARS = frozenset(
    string.ascii_letters + string.digits + " \t\r\n()[]+-*/%<>=!:,;.#_&|^~"
)
_DSL_COMMENT_ALLOWED_CHARS = frozenset(
    chr(c) for c in range(32, 127)
) | frozenset("\t\r\n")
_DSL_ALLOWED_CALLS = frozenset(DSL_INTRINSICS) | frozenset(
    {"range", "len", "sum", "reversed", "print"}
)
_DSL_ALLOWED_ATTRS = frozenset({"append", "pop"})
_DSL_ALLOWED_KEYWORDS = frozenset(
    {
        "if",
        "elif",
        "else",
        "for",
        "in",
        "while",
        "break",
        "continue",
        "pass",
        "and",
        "or",
        "not",
        "True",
        "False",
    }
)
_DSL_ALWAYS_FORBIDDEN_KEYWORDS = frozenset(
    {
        "class",
        "import",
        "from",
        "as",
        "lambda",
        "try",
        "except",
        "finally",
        "raise",
        "with",
        "yield",
        "global",
        "nonlocal",
        "del",
        "assert",
        "async",
        "await",
        "None",
        "is",
    }
)
_DSL_DEF_KEYWORDS = frozenset({"def", "return"})
_DSL_TOPLEVEL_FORBIDDEN_KEYWORDS = _DSL_ALWAYS_FORBIDDEN_KEYWORDS | _DSL_DEF_KEYWORDS
_DSL_CLOSE_TAG = "</parameter>"
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEF_SOLVE_RE = re.compile(r"^[ \t]*def[ \t]+solve[ \t]*\(", flags=re.MULTILINE)
_FLOAT_RE = re.compile(r"(?:\d\.(?!\.)|\.\d)")
_SINGLE_SLASH_RE = re.compile(r"(?<![/<])/(?![/])")
_LANG_PARAM_RE = re.compile(
    r"<parameter=language>(.*?)</parameter>", flags=re.DOTALL
)
_POST_CLOSE_VALID_RE = re.compile(
    r"^[ \t\r\n]*(?:</function>[ \t\r\n]*(?:</tool_call>[ \t\r\n]*)?)?$"
)


def _strip_comments_preserve_newlines(text: str) -> str:
    """Remove `#...` comments while preserving line breaks."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    for line in lines:
        idx = line.find("#")
        if idx == -1:
            out.append(line)
        else:
            ending = "\n" if line.endswith("\n") else ""
            out.append(line[:idx] + ending)
    return "".join(out)


def _find_closing_tag_start(code_no_comments: str) -> int | None:
    """Locate the start of a `</parameter>` closing tag outside `#` comments.

    A `</` sequence is never valid in R1 DSL, so it always starts a closing tag.
    A line-leading `<` at bracket/paren depth 0 also starts a closing tag (handling
    single-byte tokenizers that emit `<` before `/parameter>`).
    """
    depth = 0
    line_start = True
    i = 0
    n = len(code_no_comments)
    while i < n:
        ch = code_no_comments[i]
        if ch == "<":
            if i + 1 < n and code_no_comments[i + 1] == "/":
                return i
            if line_start and depth == 0:
                return i
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "\n":
            line_start = True
        elif ch not in " \t\r":
            line_start = False
        i += 1
    return None


def _is_valid_close_tag_suffix(tag_part: str) -> bool:
    """Return True if `tag_part` is a valid prefix or completion of `</parameter>`."""
    if _DSL_CLOSE_TAG.startswith(tag_part):
        return True
    if tag_part.startswith(_DSL_CLOSE_TAG):
        rest = tag_part[len(_DSL_CLOSE_TAG) :]
        return bool(_POST_CLOSE_VALID_RE.match(rest)) or (
            "</function>".startswith(rest.lstrip(" \t\r\n"))
        )
    return False


def _is_valid_completed_dsl_prefix(completed_code: str) -> bool:
    """Validate completed DSL lines via `compile_dsl_to_wat`."""
    stripped = completed_code.strip()
    if not stripped:
        return True
    try:
        compile_dsl_to_wat(completed_code)
        return True
    except DSLCompileError:
        pass

    # Find last non-blank, non-comment code line to close any open block header.
    last_code_line = ""
    for raw_line in reversed(completed_code.splitlines()):
        no_comment = raw_line.split("#", 1)[0].rstrip()
        if no_comment.strip():
            last_code_line = no_comment
            break
    if not last_code_line:
        return True

    suffix_lines: list[str] = []
    if last_code_line.endswith(":"):
        indent_len = len(last_code_line) - len(last_code_line.lstrip(" \t"))
        indent_prefix = last_code_line[:indent_len]
        suffix_lines.append(f"{indent_prefix}    pass\n")
    if _DEF_SOLVE_RE.search(completed_code) is None:
        suffix_lines.append("print(0)\n")

    closed = (
        completed_code
        + ("" if completed_code.endswith("\n") else "\n")
        + "".join(suffix_lines)
    )
    try:
        compile_dsl_to_wat(closed)
        return True
    except DSLCompileError:
        return False


def _has_balanced_closable_body(src: str) -> bool:
    """Return True if `src` has non-empty code, balanced `()`/`[]`, and no dangling `:` header."""
    code = _strip_comments_preserve_newlines(src)
    if not code.strip():
        return False
    stack: list[str] = []
    for ch in code:
        if ch in "([":
            stack.append(ch)
        elif ch == ")":
            if not stack or stack[-1] != "(":
                return False
            stack.pop()
        elif ch == "]":
            if not stack or stack[-1] != "[":
                return False
            stack.pop()
    if stack:
        return False
    for raw_line in reversed(code.splitlines()):
        stripped = raw_line.strip()
        if stripped:
            return not stripped.endswith(":")
    return False


def _is_valid_dsl_code_prefix(
    text: str,
    *,
    allow_def: bool,
    check_completed_lines: bool,
    can_close_fn: Callable[[str], bool],
) -> bool:
    """Exact incremental lexical + structural validator for an R1 DSL code prefix."""
    code = _strip_comments_preserve_newlines(text)
    close_pos = _find_closing_tag_start(code)
    if close_pos is not None:
        tag_part = code[close_pos:]
        if not _is_valid_close_tag_suffix(tag_part):
            return False
        before_tag = code[:close_pos]
        if not can_close_fn(before_tag):
            return False
        return True

    if any(ch not in _DSL_CODE_ALLOWED_CHARS for ch in code):
        return False

    # Reject float literals (`0.5`, `1.`, `.5`) and triple slashes (`///`).
    if "///" in code or _FLOAT_RE.search(code) is not None:
        return False

    # Reject single `/` unless it is the final character awaiting the second `/` of `//`.
    for m in _SINGLE_SLASH_RE.finditer(code):
        if m.end() < len(code):
            return False

    # Validate attribute access: only `<ident>.append(` and `<ident>.pop(`.
    n = len(code)
    for i, ch in enumerate(code):
        if ch != ".":
            continue
        if i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_"):
            return False
        j = i + 1
        while j < n and (code[j].isalnum() or code[j] == "_"):
            j += 1
        attr = code[i + 1 : j]
        if j == n:
            if not any(allowed.startswith(attr) for allowed in _DSL_ALLOWED_ATTRS):
                return False
        else:
            if attr not in _DSL_ALLOWED_ATTRS:
                return False
            k = j
            while k < n and code[k] in " \t":
                k += 1
            if k < n and code[k] != "(":
                return False

    # Reject literal/2D indexing (`][`) such as `[1, 2, 3][i]` or `A[i][j]`.
    if "][" in code.replace(" ", "").replace("\t", ""):
        return False

    # Validate balanced `()` / `[]`, no nested list literals, no tuples/lists inside `.append(` or `[...]`.
    stack: list[tuple[str, str]] = []  # (delim, kind: 'list'|'subscript'|'append'|'call'|'group')
    in_list_depth = 0
    in_append_depth = 0
    for i, ch in enumerate(code):
        if ch == "[":
            j = i - 1
            while j >= 0 and code[j] in " \t":
                j -= 1
            is_subscript = j >= 0 and (code[j].isalnum() or code[j] == "_")
            if is_subscript:
                stack.append(("[", "subscript"))
            else:
                if in_list_depth > 0 or in_append_depth > 0:
                    return False
                stack.append(("[", "list"))
                in_list_depth += 1
        elif ch == "(":
            # Determine if this opens `.append(`, another call, or a grouping paren.
            j = i - 1
            while j >= 0 and code[j] in " \t":
                j -= 1
            kind = "group"
            if j >= 0 and (code[j].isalnum() or code[j] == "_"):
                k = j
                while k >= 0 and (code[k].isalnum() or code[k] == "_"):
                    k -= 1
                ident = code[k + 1 : j + 1]
                if k >= 0 and code[k] == "." and ident == "append":
                    kind = "append"
                elif ident not in _DSL_ALLOWED_KEYWORDS:
                    kind = "call"
            stack.append(("(", kind))
            if kind == "append":
                in_append_depth += 1
        elif ch == ",":
            if stack:
                top_delim, top_kind = stack[-1]
                # Reject multiple args to `.append(a, b)` and tuple literals inside
                # `.append((a, b))` or `[(a, b)]`.
                if top_kind == "append":
                    return False
                if top_delim == "(" and top_kind == "group" and (
                    in_list_depth > 0 or in_append_depth > 0
                ):
                    return False
        elif ch == ":":
            # List slicing (`xs[:-1]`, `xs[1:3]`) is unsupported in R1 DSL.
            if stack and stack[-1][0] == "[":
                return False
        elif ch == "]":
            if not stack or stack[-1][0] != "[":
                return False
            _, top_kind = stack.pop()
            if top_kind == "list":
                in_list_depth -= 1
        elif ch == ")":
            if not stack or stack[-1][0] != "(":
                return False
            _, top_kind = stack.pop()
            if top_kind == "append":
                in_append_depth -= 1

    # Validate forbidden keywords (once complete) and direct function calls.
    allowed_kw = (
        _DSL_ALLOWED_KEYWORDS | _DSL_DEF_KEYWORDS
        if allow_def
        else _DSL_ALLOWED_KEYWORDS
    )
    forbidden_kw = (
        _DSL_ALWAYS_FORBIDDEN_KEYWORDS
        if allow_def
        else _DSL_TOPLEVEL_FORBIDDEN_KEYWORDS
    )
    for m in _IDENT_RE.finditer(code):
        word = m.group(0)
        start, end = m.start(), m.end()
        preceded_by_dot = start > 0 and code[start - 1] == "."
        if end < n:
            if not preceded_by_dot and word in forbidden_kw:
                return False
            # Check for direct call `word(`.
            if not preceded_by_dot and word not in allowed_kw:
                k = end
                while k < n and code[k] in " \t":
                    k += 1
                if k < n and code[k] == "(":
                    if word not in _DSL_ALLOWED_CALLS:
                        if not allow_def:
                            return False
                        # When allow_def=True, allow calls to `def word(` definitions.
                        if (
                            re.search(rf"\bdef[ \t]+{re.escape(word)}\b", code)
                            is None
                        ):
                            return False

    # Reject multi-variable `for` loop targets (`for i, c in ...`).
    for line in code.splitlines():
        s = line.lstrip(" \t")
        if s.startswith("for "):
            after_for = s[4:]
            in_idx = after_for.find(" in ")
            target_part = after_for if in_idx == -1 else after_for[:in_idx]
            if "," in target_part:
                return False

    # Validate completed top-level/indented statements on newline at depth 0.
    if check_completed_lines and not stack and "\n" in code:
        last_nl = code.rfind("\n")
        completed = code[: last_nl + 1]
        if not _is_valid_completed_dsl_prefix(completed):
            return False

    return True


class CompositeLogitConstraint:
    """Apply a sequence of logit constraints in order."""

    def __init__(
        self,
        constraints: Sequence[
            Callable[[tuple[int, ...], torch.Tensor], torch.Tensor]
        ],
    ) -> None:
        self.constraints = tuple(constraints)
        if not self.constraints:
            raise ValueError("constraints must not be empty")

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        out = logits
        for constraint in self.constraints:
            out = constraint(tokens, out)
        return out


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
        forced_language: Language | None = None,
        retry_language: Language | None = None,
        start_index: int = 0,
    ) -> None:
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start_index must be a nonnegative integer")
        self.allowed_languages = _validate_allowed_languages(allowed_languages)
        if forced_language is not None and forced_language not in self.allowed_languages:
            raise ValueError(
                f"forced_language {forced_language!r} must be in allowed_languages {self.allowed_languages}"
            )
        if retry_language is not None:
            if forced_language is None:
                raise ValueError("retry_language requires forced_language")
            if retry_language not in self.allowed_languages:
                raise ValueError(
                    f"retry_language {retry_language!r} must be in allowed_languages {self.allowed_languages}"
                )
        self.forced_language = forced_language
        self.retry_language = retry_language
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
        self._response_end = markers["</tool_response>"]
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
        if self.allowed_languages == ("python",):
            prefix_text = "\n<function=run>\n<parameter=code>\n"
        elif self.forced_language is not None:
            prefix_text = (
                f"\n<function=run>\n<parameter=language>\n{self.forced_language}\n"
                "</parameter>\n<parameter=code>\n"
            )
        else:
            prefix_text = "\n<function=run>\n"
        self._call_prefix = tuple(
            tokenizer.encode(prefix_text, add_special_tokens=False)
        )
        if self.retry_language is not None:
            retry_prefix_text = (
                f"\n<function=run>\n<parameter=language>\n{self.retry_language}\n"
                "</parameter>\n<parameter=code>\n"
            )
            self._retry_call_prefix: tuple[int, ...] | None = tuple(
                tokenizer.encode(retry_prefix_text, add_special_tokens=False)
            )
        else:
            self._retry_call_prefix = None

    def _inside_call_state(self, tokens: tuple[int, ...]) -> tuple[int | None, bool]:
        in_call = False
        start_pos = -1
        seen_response = False
        for idx in range(self.start_index, len(tokens)):
            tid = tokens[idx]
            if tid == self._response_end:
                seen_response = True
            if tid == self._start:
                in_call = True
                start_pos = idx
            elif tid in self._reset_tokens:
                in_call = False
                start_pos = -1
        if not in_call:
            return None, seen_response
        return len(tokens) - (start_pos + 1), seen_response

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        offset, seen_response = self._inside_call_state(tokens)
        vocab = logits.shape[-1]
        if offset is None:
            out = logits.clone()
            for tid in self._outside_forbidden:
                if tid < vocab:
                    out[:, tid] = float("-inf")
            return out

        active_prefix = (
            self._retry_call_prefix
            if seen_response and self._retry_call_prefix is not None
            else self._call_prefix
        )
        if offset < len(active_prefix):
            required = active_prefix[offset]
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


class DslGrammarConstraint:
    """Two-stage grammar constraint for R1 Typed Surface DSL inside `<parameter=code>`.

    Activates only while generating the code body of a `dsl` tool call (either single-
    tier `allowed_languages=("dsl",)` or multi-tier calls after
    `<parameter=language>dsl</parameter>`), releasing cleanly once `</parameter>` closes.

    Stage 1 applies precomputed O(1) vocabulary masks (cached per tensor device) to ban
    illegal characters (`{}`, quotes, non-ASCII), single `/` float division, float
    literals, unsupported attributes, and forbidden keywords.
    Stage 2 validates the top-`lookahead_k` candidate tokens across BPE boundaries with
    incremental lexical/bracket/slice/call checking. By default (`allow_def=True`,
    `require_compile_on_close=False`, `check_completed_lines=False`), `def`/`return`
    helpers are permitted to match `ir/dsl.py` and `</parameter>` may close any non-empty,
    bracket-balanced script not ending on a dangling `:` header so the model never locks
    into token-budget exhaustion if a semantic error needs compiler feedback.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        allowed_languages: Sequence[Language] = ("dsl",),
        start_index: int = 0,
        lookahead_k: int = 32,
        allow_def: bool = True,
        require_compile_on_close: bool = False,
        check_completed_lines: bool = False,
    ) -> None:
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start_index must be a nonnegative integer")
        if type(lookahead_k) is not int or lookahead_k <= 0:
            raise ValueError("lookahead_k must be a positive integer")
        self.allowed_languages = _validate_allowed_languages(allowed_languages)
        self.start_index = start_index
        self.lookahead_k = lookahead_k
        self.allow_def = bool(allow_def)
        self.require_compile_on_close = bool(require_compile_on_close)
        self.check_completed_lines = bool(check_completed_lines)
        self._tokenizer = tokenizer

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
        self._reset_tokens = frozenset(
            (
                markers["</tool_call>"],
                markers["<tool_response>"],
                markers["</tool_response>"],
                markers["<|im_start|>"],
                markers["<|im_end|>"],
            )
        )
        special_forbidden = frozenset(markers.values())

        vocab_size = len(tokenizer)
        self.vocab_size = vocab_size
        pieces = tokenizer.batch_decode(
            [[tid] for tid in range(vocab_size)], skip_special_tokens=False
        )
        self._pieces: tuple[str, ...] = tuple(pieces)

        forbidden_kw = (
            _DSL_ALWAYS_FORBIDDEN_KEYWORDS
            if self.allow_def
            else _DSL_TOPLEVEL_FORBIDDEN_KEYWORDS
        )
        code_disallow = torch.zeros(vocab_size, dtype=torch.bool)
        comment_disallow = torch.zeros(vocab_size, dtype=torch.bool)

        for tid, piece in enumerate(self._pieces):
            if tid in special_forbidden or not piece:
                code_disallow[tid] = True
                comment_disallow[tid] = True
                continue
            if any(ch not in _DSL_COMMENT_ALLOWED_CHARS for ch in piece):
                code_disallow[tid] = True
                comment_disallow[tid] = True
                continue

            # If this token starts or completes `</parameter>`, keep it available for Stage 2.
            stripped_nl = piece.lstrip(" \t\r\n")
            if stripped_nl.startswith("</") and _is_valid_close_tag_suffix(stripped_nl):
                continue

            # Strip `#...` comments inside the piece before applying static code checks.
            code_part = _strip_comments_preserve_newlines(piece)
            if not code_part:
                continue

            if any(ch not in _DSL_CODE_ALLOWED_CHARS for ch in code_part):
                code_disallow[tid] = True
                continue
            if "///" in code_part or _FLOAT_RE.search(code_part) is not None:
                code_disallow[tid] = True
                continue
            # Reject single `/` followed by a non-`/` char inside the token (except `</`).
            bad_slash = False
            for m in _SINGLE_SLASH_RE.finditer(code_part):
                if m.end() < len(code_part):
                    bad_slash = True
                    break
            if bad_slash:
                code_disallow[tid] = True
                continue
            # Reject standalone forbidden keywords bounded inside the token.
            bad_kw = False
            for m in _IDENT_RE.finditer(code_part):
                if m.start() > 0 and m.end() < len(code_part):
                    if code_part[m.start() - 1] != "." and m.group(0) in forbidden_kw:
                        bad_kw = True
                        break
            if bad_kw:
                code_disallow[tid] = True
                continue
            # Reject invalid `.attr` embedded inside a single token.
            bad_attr = False
            for idx, ch in enumerate(code_part):
                if ch != ".":
                    continue
                j = idx + 1
                while j < len(code_part) and (
                    code_part[j].isalnum() or code_part[j] == "_"
                ):
                    j += 1
                attr = code_part[idx + 1 : j]
                if j == len(code_part):
                    if not any(
                        allowed.startswith(attr) for allowed in _DSL_ALLOWED_ATTRS
                    ):
                        bad_attr = True
                        break
                elif attr not in _DSL_ALLOWED_ATTRS:
                    bad_attr = True
                    break
            if bad_attr:
                code_disallow[tid] = True

        self._code_disallow_cpu = code_disallow
        self._comment_disallow_cpu = comment_disallow
        self._code_disallow_by_device: dict[
            tuple[torch.device, int], torch.Tensor
        ] = {}
        self._comment_disallow_by_device: dict[
            tuple[torch.device, int], torch.Tensor
        ] = {}

    def _get_device_mask(
        self, *, in_comment: bool, device: torch.device, vocab: int
    ) -> torch.Tensor:
        cache = (
            self._comment_disallow_by_device
            if in_comment
            else self._code_disallow_by_device
        )
        key = (device, vocab)
        mask = cache.get(key)
        if mask is None:
            src = self._comment_disallow_cpu if in_comment else self._code_disallow_cpu
            if vocab > self.vocab_size:
                padded = torch.ones(vocab, dtype=torch.bool)
                padded[: self.vocab_size] = src
                mask = padded.to(device=device)
            else:
                mask = src.to(device=device)
            cache[key] = mask
        return mask

    def _extract_active_dsl_code(self, tokens: tuple[int, ...]) -> str | None:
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

        call_tokens = tokens[start_pos + 1 :]
        if not call_tokens:
            return None
        call_text = self._tokenizer.decode(list(call_tokens), skip_special_tokens=False)
        code_marker = "<parameter=code>"
        code_idx = call_text.rfind(code_marker)
        if code_idx == -1:
            return None
        after_code = call_text[code_idx + len(code_marker) :]
        if _DSL_CLOSE_TAG in after_code:
            return None

        before_code = call_text[:code_idx]
        lang_matches = _LANG_PARAM_RE.findall(before_code)
        if lang_matches:
            lang = lang_matches[-1].strip().lower()
            if lang != "dsl":
                return None
        elif self.allowed_languages != ("dsl",):
            return None
        return after_code

    def __call__(
        self, tokens: tuple[int, ...], logits: torch.Tensor
    ) -> torch.Tensor:
        code_prefix = self._extract_active_dsl_code(tokens)
        if code_prefix is None:
            return logits

        vocab = logits.shape[-1]
        if vocab < self.vocab_size:
            raise ValueError(
                f"Logits vocab_size {vocab} < constraint vocab_size {self.vocab_size}"
            )

        # If already mid-closing-tag (`</...` or line-leading `<`), deterministically
        # mask to valid continuations of `</parameter>`.
        code_no_comments = _strip_comments_preserve_newlines(code_prefix)
        close_pos = _find_closing_tag_start(code_no_comments)
        if close_pos is not None:
            partial_tag = code_no_comments[close_pos:]
            remaining = (
                _DSL_CLOSE_TAG[len(partial_tag) :]
                if _DSL_CLOSE_TAG.startswith(partial_tag)
                else ""
            )
            if remaining:
                out = torch.full_like(logits, float("-inf"))
                any_allowed = False
                for tid, piece in enumerate(self._pieces):
                    if not piece:
                        continue
                    if remaining.startswith(piece) or (
                        piece.startswith(remaining)
                        and _is_valid_close_tag_suffix(partial_tag + piece)
                    ):
                        out[:, tid] = logits[:, tid]
                        any_allowed = True
                if any_allowed:
                    return out

        # Stage 1: O(1) vectorized vocabulary mask (also masks padded lm_head slots).
        last_line = code_prefix.rsplit("\n", 1)[-1]
        in_comment = "#" in last_line
        disallow = self._get_device_mask(
            in_comment=in_comment, device=logits.device, vocab=vocab
        )
        stage1 = logits.masked_fill(disallow.unsqueeze(0), float("-inf"))

        # Stage 2: Exact cross-token & AST/compiler lookahead on top-K candidates.
        close_cache: dict[str, bool] = {}

        def _can_close(src: str) -> bool:
            cached = close_cache.get(src)
            if cached is not None:
                return cached
            if not _has_balanced_closable_body(src):
                close_cache[src] = False
                return False
            if not self.require_compile_on_close:
                close_cache[src] = True
                return True
            try:
                compile_dsl_to_wat(src)
                ok = True
            except DSLCompileError:
                ok = False
            close_cache[src] = ok
            return ok

        def _filter_topk(k: int) -> tuple[torch.Tensor, int]:
            k_eff = min(k, vocab)
            top_vals, top_ids = torch.topk(stage1[0], k_eff)
            out = stage1.clone()
            kept = 0
            for val_t, tid_t in zip(top_vals.tolist(), top_ids.tolist()):
                if val_t == float("-inf"):
                    break
                if tid_t >= self.vocab_size:
                    out[0, tid_t] = float("-inf")
                    continue
                piece = self._pieces[tid_t]
                candidate = code_prefix + piece
                if _is_valid_dsl_code_prefix(
                    candidate,
                    allow_def=self.allow_def,
                    check_completed_lines=(
                        self.check_completed_lines and "\n" in piece
                    ),
                    can_close_fn=_can_close,
                ):
                    kept += 1
                else:
                    out[0, tid_t] = float("-inf")
            return out, kept

        masked, kept = _filter_topk(self.lookahead_k)
        if kept > 0:
            return masked

        expanded_k = max(self.lookahead_k * 8, 256)
        if expanded_k > self.lookahead_k:
            masked, kept = _filter_topk(expanded_k)
            if kept > 0:
                return masked

        # Fail-safe: never return an all-`-inf` tensor.
        if bool(torch.isfinite(stage1).any().item()):
            return stage1
        return logits.clone()


__all__ = [
    "AllowedTokenSetConstraint",
    "CompositeLogitConstraint",
    "DslGrammarConstraint",
    "PrefixSequenceConstraint",
    "ToolCallSyntaxConstraint",
    "WatLexicalConstraint",
]
