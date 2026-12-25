"""P5 GBNF grammar exporter for llama.cpp (`llama-server`) constrained decoding.

Exports right-recursive, `llama.cpp`-compatible GBNF grammars aligned with:
- R1 typed surface DSL (`src/neural_compiler/ir/dsl.py`), including all
  `DSL_INTRINSICS`, 64-bit integer arithmetic (`//` only, no `/` or floats),
  1D integer lists, and optional `def`/`return`.
- Qwen native `<tool_call>` framing (`src/neural_compiler/bridge/protocol.py`),
  supporting single-tier, multi-tier, optional `router_plan` (`Plan: ...`),
  optional `Final answer: ...` termination, and DSL-constrained code bodies.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from neural_compiler.bridge.native import Language
from neural_compiler.bridge.protocol import _validate_allowed_languages

from .dsl import DSL_INTRINSICS

_RULE_DEF_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*)\s*::=\s*(.*)$")
_NONTERMINAL_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]*")


def _validate_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _gbnf_string(literal: str) -> str:
    escaped = (
        literal.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _dsl_grammar_rules(*, allow_def: bool, allow_comments: bool) -> list[str]:
    intrinsic_alts = " | ".join(_gbnf_string(name) for name in DSL_INTRINSICS)
    comment_tail = ' (hws "#" [^\\n\\r]*)?' if allow_comments else ""
    blank_line = (
        'hws ("#" [^\\n\\r]*)? nl' if allow_comments else "hws nl"
    )
    top_item = "dsl-def-stmt | dsl-stmt" if allow_def else "dsl-stmt"
    simple_stmt_parts = [
        "dsl-print-stmt",
        "dsl-append-stmt",
        "dsl-assign-stmt",
        "dsl-augassign-stmt",
    ]
    if allow_def:
        simple_stmt_parts.append("dsl-return-stmt")
    simple_stmt_parts.extend(["dsl-flow-stmt", "dsl-expr"])
    simple_stmt_rhs = " | ".join(simple_stmt_parts)

    rules = [
        f"dsl-program ::= (dsl-blank-line)* dsl-top-item (nl (dsl-blank-line)* dsl-top-item)* ({comment_tail.strip() + ' ' if allow_comments else ''}nl)?",
        f"dsl-blank-line ::= {blank_line}",
        f"dsl-top-item ::= {top_item}",
        "dsl-stmt ::= dsl-compound-stmt | dsl-simple-line",
        f"dsl-simple-line ::= dsl-simple-stmt{comment_tail}",
        f"dsl-simple-stmt ::= {simple_stmt_rhs}",
        'dsl-print-stmt ::= "print" hws "(" hws dsl-expr (hws "," hws dsl-expr)* hws ")"',
        'dsl-append-stmt ::= dsl-ident hws "." "append" hws "(" hws dsl-expr hws ")"',
        'dsl-assign-stmt ::= dsl-target-list hws "=" hws dsl-expr-list',
        "dsl-target-list ::= dsl-single-target (hws \",\" hws dsl-single-target)*",
        "dsl-single-target ::= dsl-subscript | dsl-ident",
        'dsl-augassign-stmt ::= dsl-single-target hws dsl-augop hws dsl-expr',
        'dsl-augop ::= "+=" | "-=" | "*=" | "//=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="',
        'dsl-flow-stmt ::= "break" | "continue" | "pass"',
        "dsl-expr-list ::= dsl-expr (hws \",\" hws dsl-expr)*",
        "dsl-compound-stmt ::= dsl-if-stmt | dsl-while-stmt | dsl-for-stmt",
        'dsl-if-stmt ::= "if" hws1 dsl-expr hws ":"'
        f"{comment_tail} dsl-block"
        ' (nl hws "elif" hws1 dsl-expr hws ":"'
        f"{comment_tail} dsl-block)*"
        ' (nl hws "else" hws ":"'
        f"{comment_tail} dsl-block)?",
        'dsl-while-stmt ::= "while" hws1 dsl-expr hws ":"'
        f"{comment_tail} dsl-block",
        'dsl-for-stmt ::= "for" hws1 dsl-ident hws1 "in" hws1 dsl-iterable hws ":"'
        f"{comment_tail} dsl-block",
        'dsl-iterable ::= "range" hws "(" hws dsl-arg-list hws ")" | "reversed" hws "(" hws dsl-ident hws ")" | dsl-ident',
        "dsl-block ::= nl (dsl-blank-line)* hws1 dsl-stmt (nl (dsl-blank-line)* hws1 dsl-stmt)*",
        'dsl-expr ::= dsl-or-expr (hws1 "if" hws1 dsl-or-expr hws1 "else" hws1 dsl-expr)?',
        'dsl-or-expr ::= dsl-and-expr (hws1 "or" hws1 dsl-and-expr)*',
        'dsl-and-expr ::= dsl-not-expr (hws1 "and" hws1 dsl-not-expr)*',
        'dsl-not-expr ::= "not" hws1 dsl-not-expr | dsl-cmp-expr',
        "dsl-cmp-expr ::= dsl-bitor-expr (hws dsl-cmp-op hws dsl-bitor-expr)*",
        'dsl-cmp-op ::= "==" | "!=" | "<=" | ">=" | "<" | ">"',
        'dsl-bitor-expr ::= dsl-bitxor-expr (hws "|" hws dsl-bitxor-expr)*',
        'dsl-bitxor-expr ::= dsl-bitand-expr (hws "^" hws dsl-bitand-expr)*',
        'dsl-bitand-expr ::= dsl-shift-expr (hws "&" hws dsl-shift-expr)*',
        'dsl-shift-expr ::= dsl-add-expr (hws ("<<" | ">>") hws dsl-add-expr)*',
        'dsl-add-expr ::= dsl-mul-expr (hws ("+" | "-") hws dsl-mul-expr)*',
        'dsl-mul-expr ::= dsl-unary-expr (hws ("*" | "//" | "%") hws dsl-unary-expr)*',
        'dsl-unary-expr ::= ("+" | "-" | "~") hws dsl-unary-expr | dsl-pow-expr',
        'dsl-pow-expr ::= dsl-atom (hws "**" hws dsl-unary-expr)?',
        'dsl-atom ::= dsl-int | dsl-bool | dsl-list-lit | dsl-call | dsl-pop-expr | dsl-subscript | dsl-ident | "(" hws dsl-expr hws ")"',
        'dsl-list-lit ::= "[" hws (dsl-expr (hws "," hws dsl-expr)*)? hws "]"',
        'dsl-pop-expr ::= dsl-ident hws "." "pop" hws "(" hws ")"',
        'dsl-subscript ::= dsl-ident hws "[" hws dsl-expr hws "]"',
        'dsl-call ::= dsl-callable hws "(" hws (dsl-arg-list)? hws ")"',
        'dsl-callable ::= dsl-intrinsic | "pow" | "len" | "sum" | dsl-ident',
        f"dsl-intrinsic ::= {intrinsic_alts}",
        'dsl-arg-list ::= dsl-expr (hws "," hws dsl-expr)*',
        "dsl-int ::= [0-9]+",
        'dsl-bool ::= "True" | "False"',
        "dsl-ident ::= [A-Za-z_] [A-Za-z0-9_]*",
        "hws ::= [ \\t]*",
        "hws1 ::= [ \\t]+",
        'nl ::= "\\n"',
    ]
    if allow_def:
        rules.insert(
            13,
            'dsl-return-stmt ::= "return" hws1 dsl-expr-list',
        )
        rules.insert(
            15,
            'dsl-def-stmt ::= "def" hws1 dsl-ident hws "(" hws (dsl-param-list)? hws ")" hws ":"'
            f"{comment_tail} dsl-block",
        )
        rules.insert(
            16,
            'dsl-param-list ::= dsl-ident (hws "," hws dsl-ident)*',
        )
    return rules


def export_dsl_gbnf(
    *,
    allow_def: bool = True,
    allow_comments: bool = True,
) -> str:
    """Export a standalone GBNF grammar for R1 typed surface DSL programs."""
    _validate_bool(allow_def, "allow_def")
    _validate_bool(allow_comments, "allow_comments")
    lines = ["root ::= dsl-program", *_dsl_grammar_rules(
        allow_def=allow_def,
        allow_comments=allow_comments,
    )]
    return "\n".join(lines) + "\n"


def export_tool_call_gbnf(
    *,
    allowed_languages: Sequence[Language] = ("python",),
    forced_language: Language | None = None,
    constrain_dsl: bool = False,
    allow_def: bool = True,
    allow_comments: bool = True,
    allow_plan_prefix: bool = False,
    allow_final_answer: bool = True,
) -> str:
    """Export a Qwen `<tool_call>` / `Final answer:` GBNF grammar for llama-server.

    When `constrain_dsl=True` and `"dsl"` is active, the `dsl` `<parameter=code>`
    branch is constrained to `dsl-program`, while non-DSL languages use a safe
    delimiter-free `generic-code` rule that cannot close `</parameter>` early.
    """
    languages = _validate_allowed_languages(allowed_languages)
    if forced_language is not None:
        if forced_language not in languages:
            raise ValueError(
                f"forced_language {forced_language!r} must be in allowed_languages {languages!r}"
            )
        active_languages: tuple[Language, ...] = (forced_language,)
    else:
        active_languages = languages

    _validate_bool(constrain_dsl, "constrain_dsl")
    _validate_bool(allow_def, "allow_def")
    _validate_bool(allow_comments, "allow_comments")
    _validate_bool(allow_plan_prefix, "allow_plan_prefix")
    _validate_bool(allow_final_answer, "allow_final_answer")

    include_dsl_rules = constrain_dsl and ("dsl" in active_languages)
    non_dsl_langs = tuple(
        lang for lang in active_languages if not (include_dsl_rules and lang == "dsl")
    )

    rules: list[str] = []
    if allow_final_answer:
        root_rhs = (
            "(plan-line)? tool-call | final-answer"
            if allow_plan_prefix
            else "tool-call | final-answer"
        )
    else:
        root_rhs = "(plan-line)? tool-call" if allow_plan_prefix else "tool-call"
    rules.append(f"root ::= {root_rhs}")

    if allow_plan_prefix:
        rules.append(
            'plan-line ::= "Plan: scale=" [^\\n\\r]+ ", work=" [^\\n\\r]+ '
            '", fits_i64=" ("yes" | "no") "\\n"'
        )
    if allow_final_answer:
        rules.append('final-answer ::= "Final answer: " [^\\n\\r]+ ("\\n")?')

    rules.append(
        'tool-call ::= "<tool_call>\\n<function=run>\\n" tool-params "\\n</function>\\n</tool_call>"'
    )

    param_branches: list[str] = []
    if include_dsl_rules:
        if languages == ("dsl",):
            rules.append(
                'dsl-params ::= ("<parameter=language>\\ndsl\\n</parameter>\\n")? '
                '"<parameter=code>\\n" dsl-program "\\n</parameter>"'
            )
        else:
            rules.append(
                'dsl-params ::= "<parameter=language>\\ndsl\\n</parameter>\\n" '
                '"<parameter=code>\\n" dsl-program "\\n</parameter>"'
            )
        param_branches.append("dsl-params")

    if non_dsl_langs:
        if languages == ("python",) and forced_language is None:
            rules.append(
                'generic-params ::= ("<parameter=language>\\npython\\n</parameter>\\n")? '
                '"<parameter=code>\\n" generic-code "\\n</parameter>"'
            )
        elif len(non_dsl_langs) == 1 and languages == non_dsl_langs:
            lang_lit = _gbnf_string(non_dsl_langs[0])
            rules.append(
                f'generic-params ::= ("<parameter=language>\\n" {lang_lit} "\\n</parameter>\\n")? '
                '"<parameter=code>\\n" generic-code "\\n</parameter>"'
            )
        else:
            lang_alts = " | ".join(_gbnf_string(lang) for lang in non_dsl_langs)
            rules.append(f"generic-lang ::= {lang_alts}")
            rules.append(
                'generic-params ::= "<parameter=language>\\n" generic-lang "\\n</parameter>\\n" '
                '"<parameter=code>\\n" generic-code "\\n</parameter>"'
            )
        param_branches.append("generic-params")

    rules.append(f"tool-params ::= {' | '.join(param_branches)}")

    if non_dsl_langs:
        # Matches arbitrary code while forbidding the literal closing tag `</parameter>`.
        rules.append("generic-code ::= generic-code-char+")
        rules.append(
            'generic-code-char ::= [^<] | "<" [^/] | "</" [^p] | "</p" [^a] '
            '| "</pa" [^r] | "</par" [^a] | "</para" [^m] | "</param" [^e] '
            '| "</parame" [^t] | "</paramet" [^e] | "</paramete" [^r] '
            '| "</parameter" [^>]'
        )

    if include_dsl_rules:
        rules.extend(
            _dsl_grammar_rules(
                allow_def=allow_def,
                allow_comments=allow_comments,
            )
        )

    return "\n".join(rules) + "\n"


def _strip_comment(line: str) -> str:
    in_string = False
    in_class = False
    escape = False
    for idx, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if in_class:
            if ch == "\\":
                escape = True
            elif ch == "]":
                in_class = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            in_class = True
        elif ch == "#":
            return line[:idx]
    return line


def _scan_rhs(rule_name: str, rhs: str) -> tuple[set[str], set[str]]:
    """Validate delimiters in `rhs` and return `(referenced_rules, leading_rules)`."""
    referenced: set[str] = set()
    leading: set[str] = set()
    paren_depth = 0
    at_alt_start = True
    i = 0
    n = len(rhs)
    while i < n:
        ch = rhs[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == '"':
            at_alt_start = False
            i += 1
            closed = False
            while i < n:
                if rhs[i] == "\\":
                    i += 2
                    continue
                if rhs[i] == '"':
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                raise ValueError(f"Rule {rule_name!r} has an unterminated string literal")
            continue
        if ch == "[":
            at_alt_start = False
            i += 1
            if i < n and rhs[i] == "^":
                i += 1
            if i < n and rhs[i] == "]":
                i += 1
            closed = False
            while i < n:
                if rhs[i] == "\\":
                    i += 2
                    continue
                if rhs[i] == "]":
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                raise ValueError(f"Rule {rule_name!r} has an unterminated character class")
            continue
        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise ValueError(f"Rule {rule_name!r} has an unmatched ')'")
            i += 1
            continue
        if ch == "|":
            if paren_depth == 0:
                at_alt_start = True
            i += 1
            continue
        if ch in "*+?":
            i += 1
            continue
        match = _NONTERMINAL_RE.match(rhs, i)
        if match is not None:
            ident = match.group(0)
            referenced.add(ident)
            if paren_depth == 0 and at_alt_start:
                leading.add(ident)
                at_alt_start = False
            i = match.end()
            continue
        raise ValueError(
            f"Rule {rule_name!r} contains unexpected GBNF token starting with {ch!r}"
        )
    if paren_depth != 0:
        raise ValueError(f"Rule {rule_name!r} has unbalanced parentheses")
    return referenced, leading


def validate_gbnf_syntax(grammar: str) -> tuple[str, ...]:
    """Validate a GBNF grammar offline and return its defined rule names.

    Checks non-empty input, `root` rule presence, unique `name ::= rhs` definitions,
    balanced quotes/classes/parentheses, zero undefined non-terminals, and zero
    direct left-recursion.
    """
    if not isinstance(grammar, str) or not grammar.strip():
        raise ValueError("GBNF grammar must be a non-empty string")
    if "\x00" in grammar:
        raise ValueError("GBNF grammar must not contain NUL bytes")

    rules: dict[str, str] = {}
    order: list[str] = []
    current_rule: str | None = None
    for raw_line in grammar.splitlines():
        cleaned = _strip_comment(raw_line).strip()
        if not cleaned:
            continue
        match = _RULE_DEF_RE.match(cleaned)
        if match is not None:
            name, rhs = match.group(1), match.group(2).strip()
            if name in rules:
                raise ValueError(f"Duplicate GBNF rule definition: {name!r}")
            rules[name] = rhs
            order.append(name)
            current_rule = name
        else:
            if current_rule is None:
                raise ValueError(
                    f"GBNF content before first rule definition: {cleaned!r}"
                )
            rules[current_rule] = f"{rules[current_rule]} {cleaned}".strip()

    if not rules:
        raise ValueError("GBNF grammar defines no rules")
    if "root" not in rules:
        raise ValueError("GBNF grammar must define a 'root' rule")

    defined = set(rules)
    for name in order:
        rhs = rules[name]
        if not rhs:
            raise ValueError(f"GBNF rule {name!r} has an empty right-hand side")
        referenced, leading = _scan_rhs(name, rhs)
        if name in leading:
            raise ValueError(f"GBNF rule {name!r} is directly left-recursive")
        undefined = sorted(referenced - defined)
        if undefined:
            raise ValueError(
                f"GBNF rule {name!r} references undefined rule(s): {', '.join(undefined)}"
            )
    return tuple(order)
