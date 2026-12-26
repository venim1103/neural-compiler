"""Command-line entry point for neural-compiler."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from neural_compiler import __version__


def _build_logit_constraint(
    tokenizer: object,
    *,
    allowed_languages: tuple[str, ...],
    constrain_tool_syntax: bool,
    constrain_dsl_grammar: bool,
    forced_language: str | None = None,
    retry_language: str | None = None,
) -> object | None:
    constraints: list[object] = []
    if constrain_tool_syntax or forced_language is not None:
        from neural_compiler.ir import ToolCallSyntaxConstraint

        constraints.append(
            ToolCallSyntaxConstraint(
                tokenizer,
                allowed_languages=allowed_languages,  # type: ignore[arg-type]
                forced_language=forced_language,  # type: ignore[arg-type]
                retry_language=retry_language,  # type: ignore[arg-type]
            )
        )
    if constrain_dsl_grammar and "dsl" in allowed_languages:
        from neural_compiler.ir import DslGrammarConstraint

        constraints.append(
            DslGrammarConstraint(
                tokenizer, allowed_languages=allowed_languages  # type: ignore[arg-type]
            )
        )
    if not constraints:
        return None
    if len(constraints) == 1:
        return constraints[0]
    from neural_compiler.ir import CompositeLogitConstraint

    return CompositeLogitConstraint(constraints)  # type: ignore[arg-type]


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_llama_server_grammars(
    spec: str | None,
    *,
    best_languages: tuple[str, ...],
    constrain_tool_syntax: bool,
    constrain_dsl_grammar: bool,
    prompt_mode: str,
) -> tuple[str | None, str | None]:
    from neural_compiler.ir import export_tool_call_gbnf, validate_gbnf_syntax

    allow_plan_prefix = prompt_mode == "router_plan"
    if spec is None:
        if not (constrain_tool_syntax or constrain_dsl_grammar):
            return None, None
        tool_gbnf = (
            export_tool_call_gbnf(
                allowed_languages=("python",),
                constrain_dsl=False,
                allow_plan_prefix=allow_plan_prefix,
                allow_final_answer=True,
            )
            if constrain_tool_syntax
            else None
        )
        best_gbnf = (
            export_tool_call_gbnf(
                allowed_languages=best_languages,  # type: ignore[arg-type]
                constrain_dsl=constrain_dsl_grammar,
                allow_plan_prefix=allow_plan_prefix,
                allow_final_answer=True,
            )
            if (constrain_tool_syntax or (constrain_dsl_grammar and "dsl" in best_languages))
            else None
        )
        return tool_gbnf, best_gbnf
    if spec in ("auto", "tool_call"):
        tool_gbnf = export_tool_call_gbnf(
            allowed_languages=("python",),
            constrain_dsl=False,
            allow_plan_prefix=allow_plan_prefix,
            allow_final_answer=True,
        )
        best_gbnf = export_tool_call_gbnf(
            allowed_languages=best_languages,  # type: ignore[arg-type]
            constrain_dsl=(
                constrain_dsl_grammar or (spec == "auto" and "dsl" in best_languages)
            ),
            allow_plan_prefix=allow_plan_prefix,
            allow_final_answer=True,
        )
        return tool_gbnf, best_gbnf
    if spec == "dsl":
        if "dsl" not in best_languages:
            raise ValueError(
                "--llama-server-grammar dsl requires 'dsl' in --current-best-lang/--current-best-langs"
            )
        tool_gbnf = export_tool_call_gbnf(
            allowed_languages=("python",),
            constrain_dsl=False,
            allow_plan_prefix=allow_plan_prefix,
            allow_final_answer=True,
        )
        best_gbnf = export_tool_call_gbnf(
            allowed_languages=best_languages,  # type: ignore[arg-type]
            constrain_dsl=True,
            allow_plan_prefix=allow_plan_prefix,
            allow_final_answer=True,
        )
        return tool_gbnf, best_gbnf
    grammar_path = Path(spec)
    if not grammar_path.is_file():
        raise FileNotFoundError(
            f"--llama-server-grammar file not found: {grammar_path}"
        )
    custom_grammar = grammar_path.read_text(encoding="utf-8")
    validate_gbnf_syntax(custom_grammar)
    return custom_grammar, custom_grammar


def _write_case_results_atomic(path: Path, results: object) -> None:
    from neural_compiler.eval import dump_case_results

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            dump_case_results(results, handle)  # type: ignore[arg-type]
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_trajectories_atomic(path: Path, records: object) -> None:
    from neural_compiler.eval import dump_trajectories

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            dump_trajectories(records, handle)  # type: ignore[arg-type]
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_transcript_entries(path: Path) -> list[dict[str, object]]:
    """Read schema-v1 transcript records from a .json or .jsonl file."""
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    raw_entries: list[object] = []
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(payload, dict) and isinstance(payload.get("transcripts"), list):
            raw_entries = payload["transcripts"]
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return [entry for entry in raw_entries if isinstance(entry, dict)]


def _load_existing_transcripts(
    path: Path, keep_keys: set[tuple[str, str]]
) -> list[dict[str, object]]:
    """Recover prior transcript records matching resumed `(case_id, path)` keys."""
    if not keep_keys:
        return []
    deduped: dict[tuple[str, str], dict[str, object]] = {}
    for entry in _read_transcript_entries(path):
        case_id = entry.get("case_id")
        eval_path = entry.get("path")
        if isinstance(case_id, str) and isinstance(eval_path, str):
            key = (case_id, eval_path)
            if key in keep_keys:
                deduped[key] = entry
    return list(deduped.values())


def _write_transcripts_file_atomic(
    path: Path, entries: list[dict[str, object]]
) -> None:
    if path.suffix.lower() == ".json":
        _write_json_atomic(path, {"schema_version": 1, "transcripts": entries})
        return
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_program(path: Path) -> str:
    from neural_compiler.bridge.execution import MAX_CODE_BYTES

    with path.open("rb") as source:
        raw = source.read(MAX_CODE_BYTES + 1)
    if len(raw) > MAX_CODE_BYTES:
        raise ValueError(f"Program exceeds {MAX_CODE_BYTES} UTF-8 bytes")
    return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural-compiler")
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Execution wall-clock timeout in seconds (default: 20)",
    )
    parser.add_argument(
        "--compiler",
        choices=("gcc", "tcc"),
        default="gcc",
        help="C compiler inside the jail for --run-c (default: gcc)",
    )
    parser.add_argument(
        "--sandbox",
        choices=("bwrap", "container"),
        default="bwrap",
        help="Execution sandbox backend: `bwrap` (strict default, no fallback) or explicit opt-in `container` (rlimit + process-group + optional seccomp for outer-container hosts like Kaggle without CLONE_NEWUSER)",
    )
    parser.add_argument(
        "--wat-fuel",
        type=int,
        metavar="COUNT",
        help="Override the API fuel limit for --run-wat or --run-dsl",
    )
    parser.add_argument(
        "--emit-wat",
        action="store_true",
        help="Compile --run-dsl to WAT and print without executing",
    )
    parser.add_argument(
        "--hex-max-insns",
        type=int,
        metavar="COUNT",
        help="Override the API instruction limit for --run-hex",
    )
    parser.add_argument(
        "--eval-tasks",
        type=Path,
        metavar="FILE",
        help="Check exact task references with --eval-report or --serving-report",
    )
    parser.add_argument(
        "--eval-development-tasks",
        type=Path,
        metavar="FILE",
        help="Report declared development-task overlaps alongside --eval-tasks",
    )
    parser.add_argument(
        "--check-serving-logits",
        action="store_true",
        help="Check recorded CPU logits against full reprefill with --serving-report",
    )
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help="Family preset (`core`, `held_out`, `compute_bound`, `compute_bound_dev`, `all`) or comma list for --export-tasks or --collect-trajectories",
    )
    parser.add_argument(
        "--per-family",
        type=int,
        default=None,
        metavar="COUNT",
        help="Number of tasks per family for --export-tasks (default: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic generator seed for --export-tasks (default: 0)",
    )
    parser.add_argument(
        "--check-overlap",
        type=Path,
        default=None,
        metavar="FILE",
        help="Inspect declared overlaps against an existing tasks file with --export-tasks",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Local path or HuggingFace model ID for --run-eval",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Destination JSON path for schema-v1 case results from --run-eval",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default=None,
        help="Model load dtype for --run-eval (default: auto)",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional HuggingFace device_map (e.g. `cuda` or `auto`) for --run-eval",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow HuggingFace Hub downloads with --run-eval (default: local cache only)",
    )
    parser.add_argument(
        "--llama-server-url",
        type=str,
        default=None,
        metavar="URL",
        help="OpenAI-compatible llama-server base URL for --run-eval (e.g. `http://127.0.0.1:8081`; enforces Colab port 8081 safety)",
    )
    parser.add_argument(
        "--llama-server-grammar",
        type=str,
        default=None,
        metavar="SPEC",
        help="GBNF grammar for tool-enabled paths with --llama-server-url: `auto`, `tool_call`, `dsl`, or path to a `.gbnf` file",
    )
    parser.add_argument(
        "--current-best-lang",
        choices=("python", "c", "asm", "wat", "hex", "dsl"),
        default=None,
        help="Execution language for the `current_best` path in --run-eval (default: python)",
    )
    parser.add_argument(
        "--current-best-langs",
        type=str,
        default=None,
        help="Comma-separated allowed execution languages for multi-tier `current_best` routing in --run-eval (e.g. `python,c,dsl`); mutually exclusive with --current-best-lang",
    )
    parser.add_argument(
        "--languages",
        type=str,
        default=None,
        help="Comma-separated allowed execution languages (e.g. `python,c` or `dsl`) for --collect-trajectories or --train-online-grpo",
    )
    parser.add_argument(
        "--constrain-tool-syntax",
        action="store_true",
        help="Apply ToolCallSyntaxConstraint during tool-enabled decoding in --run-eval, --collect-trajectories, or --train-online-grpo",
    )
    parser.add_argument(
        "--constrain-dsl-grammar",
        action="store_true",
        help="Apply DslGrammarConstraint inside `dsl` <parameter=code> spans during --run-eval, --collect-trajectories, or --train-online-grpo",
    )
    parser.add_argument(
        "--max-generated-tokens",
        type=int,
        default=None,
        metavar="COUNT",
        help="Override generated/turn token budget for --run-eval",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        metavar="COUNT",
        help="Override serial tool-call budget for --run-eval",
    )
    parser.add_argument(
        "--wall-seconds",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Override per-case wall-clock budget for --run-eval or --collect-trajectories",
    )
    parser.add_argument(
        "--num-rollouts",
        type=int,
        default=None,
        metavar="COUNT",
        help="Number of rollouts per task for --collect-trajectories (default: 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for --collect-trajectories (default: 0.0 greedy)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top-p for --collect-trajectories (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        metavar="COUNT",
        help="Top-k sampling cutoff for --collect-trajectories",
    )
    parser.add_argument(
        "--path",
        choices=("no_tool", "python_tool", "current_best"),
        default=None,
        help="Evaluation path for --collect-trajectories (default: python_tool)",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("neutral", "compiler", "router", "router_plan"),
        default=None,
        help="System prompt style for --run-eval, --collect-trajectories, or --train-online-grpo (default: neutral)",
    )
    parser.add_argument(
        "--loop-breaker",
        action="store_true",
        help="Opt-in: inject a loop-breaker hint into tool responses on duplicate calls or repeated identical failures during --run-eval, --collect-trajectories, or --train-online-grpo (default: off)",
    )
    parser.add_argument(
        "--force-language",
        choices=("python", "c", "asm", "wat", "hex", "dsl"),
        default=None,
        help="Force `<parameter=language>` inside `<tool_call>` via ToolCallSyntaxConstraint during --collect-trajectories (off-policy multi-tier SFT sampling under a shared prompt)",
    )
    parser.add_argument(
        "--retry-language",
        choices=("python", "c", "asm", "wat", "hex", "dsl"),
        default=None,
        help="Force `<parameter=language>` on Turn 2+ calls (after `</tool_response>`) during --collect-trajectories (requires --force-language)",
    )
    parser.add_argument(
        "--first-call-timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="Optional shorter wall-clock timeout for Call 1 only during --collect-trajectories (useful for collecting Turn-1 timeout -> Turn-2 recovery SFT)",
    )
    parser.add_argument(
        "--timeout-recovery-only",
        action="store_true",
        help="Keep only verified Turn-1 timeout -> Turn-2 recovery trajectories with Turn 1 masked out of loss_mask during --collect-trajectories",
    )
    parser.add_argument(
        "--top-k-per-case",
        type=int,
        default=None,
        metavar="COUNT",
        help="Keep at most the top-K highest-reward verified trajectories per case_id during --collect-trajectories (--sft-only or --timeout-recovery-only) or --merge-trajectories",
    )
    parser.add_argument(
        "--max-tasks-per-family",
        type=int,
        default=None,
        metavar="COUNT",
        help="Take at most COUNT tasks per family (preserving family order) during --collect-trajectories (useful for fast stratified routing probes)",
    )
    parser.add_argument(
        "--length-penalty",
        type=float,
        default=None,
        help="Per-generated-token reward penalty for --collect-trajectories or --train-online-grpo (default: 0.0)",
    )
    parser.add_argument(
        "--exec-penalty",
        type=float,
        default=None,
        help="Per-second tool execution time reward penalty for --collect-trajectories or --train-online-grpo (default: 0.0)",
    )
    parser.add_argument(
        "--exec-grace-seconds",
        type=float,
        default=None,
        metavar="SEC",
        help="Grace threshold in seconds subtracted from tool execution time before applying --exec-penalty (default: 0.0)",
    )
    parser.add_argument(
        "--gate-efficiency-on-correct",
        action="store_true",
        help="Apply --length-penalty / --exec-penalty only on correct rollouts (capped at 0.5*correct_reward) during --collect-trajectories or --train-online-grpo",
    )
    parser.add_argument(
        "--dump-transcripts",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional JSON (.json) or JSONL (.jsonl) file to record per-case prompts, verbatim tool code, stdout/stderr, and answers during --run-eval",
    )
    parser.add_argument(
        "--reuse-no-tool-cases",
        type=Path,
        default=None,
        metavar="FILE",
        help="Reuse pre-validated `no_tool` CaseResults from an earlier schema-v1 cases JSON file during --run-eval instead of re-running unconstrained no_tool inference",
    )
    parser.add_argument(
        "--reuse-python-cases",
        type=Path,
        default=None,
        metavar="FILE",
        help="Reuse pre-validated `python_tool` CaseResults from an earlier schema-v1 cases JSON file (same model/adapter) during --run-eval instead of re-running python_tool inference",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional schema-v1 JSON checkpoint file for --run-eval; atomically saves after each completed case/path, resumes automatically if present, and removes itself once --output is written",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        metavar="INDEX",
        help="0-based data-parallel worker shard index for --run-eval or --collect-trajectories (requires --num-shards)",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=None,
        metavar="COUNT",
        help="Total data-parallel worker shard count for --run-eval or --collect-trajectories (requires --shard-index)",
    )
    parser.add_argument(
        "--merge-transcripts",
        type=Path,
        nargs="+",
        default=None,
        metavar="FILE",
        help="Optional shard transcript files (.json or .jsonl) to merge canonically alongside --merge-eval-shards (requires --dump-transcripts)",
    )
    parser.add_argument(
        "--sft-only",
        action="store_true",
        help="Filter saved rollouts with filter_sft_trajectories in --collect-trajectories",
    )
    parser.add_argument(
        "--require-tool-call",
        action="store_true",
        help="Require at least one tool call when filtering with --sft-only",
    )
    parser.add_argument(
        "--lora",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional LoRA safetensors adapter to load for eval, rollout collection, or continued training",
    )
    parser.add_argument(
        "--no-merge-lora",
        action="store_true",
        help="Keep LoRA adapters unmerged during --run-eval or --collect-trajectories",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        metavar="COUNT",
        help="Training epochs for --train-sft or --train-grpo (default: 1)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="COUNT",
        help="Microbatch size for --train-sft or --train-grpo (default: 4)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        metavar="COUNT",
        help="Gradient accumulation steps for --train-sft or --train-grpo (default: 1)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate for --train-sft or --train-grpo (default: 1e-4)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="AdamW weight decay for --train-sft or --train-grpo (default: 0.0)",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="Gradient clipping norm for --train-sft or --train-grpo (default: 1.0)",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        metavar="RANK",
        help="LoRA rank for --train-sft or --train-grpo (default: 16)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=None,
        help="LoRA scaling alpha for --train-sft or --train-grpo (default: 32.0)",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=None,
        help="LoRA input dropout for --train-sft or --train-grpo (default: 0.0)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing during --train-sft, --train-grpo, or --train-online-grpo",
    )
    parser.add_argument(
        "--routing-token-weight",
        type=float,
        default=None,
        help="Loss weight multiplier (>= 1.0) on `<parameter=language>` tier-selection tokens during --train-sft (default: 1.0)",
    )
    parser.add_argument(
        "--clip-eps",
        type=float,
        default=None,
        help="GRPO policy-ratio clipping epsilon for --train-grpo (default: 0.2)",
    )
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=None,
        help="GRPO reference KL penalty weight for --train-grpo or --train-online-grpo (default: 0.0)",
    )
    parser.add_argument(
        "--adv-std-floor",
        type=float,
        default=None,
        help="Minimum reward std denominator floor for GRPO group advantage normalization (default: 0.0)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        metavar="COUNT",
        help="Outer rollout-and-update iterations for --train-online-grpo (default: 1)",
    )
    parser.add_argument(
        "--tasks-per-iter",
        type=int,
        default=None,
        metavar="COUNT",
        help="Tasks sampled per iteration for --train-online-grpo (default: all tasks)",
    )
    parser.add_argument(
        "--rollout-log",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional JSONL path to save collected rollouts during --train-online-grpo",
    )
    parser.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        metavar="HOURS",
        help="Optional wall-clock budget in hours for --train-online-grpo; stops cleanly after a completed iteration when elapsed >= budget",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--version", action="store_true", help="Print package version")
    action.add_argument(
        "--run-python",
        type=Path,
        metavar="FILE",
        help="Run a Python file in the P0 namespace executor",
    )
    action.add_argument(
        "--run-c",
        type=Path,
        metavar="FILE",
        help="Compile and run a strict C99 file in the P1 jail executor",
    )
    action.add_argument(
        "--run-asm",
        type=Path,
        metavar="FILE",
        help="Assemble and run an x86-64 assembly file (`long long solve(void)`) in the P1 jail executor",
    )
    action.add_argument(
        "--run-wat",
        type=Path,
        metavar="FILE",
        help="Run WAT exporting solve() -> i64 in a jailed Wasmtime worker",
    )
    action.add_argument(
        "--run-dsl",
        type=Path,
        metavar="FILE",
        help="Compile R1 typed surface DSL to WAT and execute in a jailed Wasmtime worker",
    )
    action.add_argument(
        "--run-hex",
        type=Path,
        metavar="FILE",
        help="Emulate x86-64 machine-code hex in a jailed Unicorn worker",
    )
    action.add_argument(
        "--check-imports",
        type=Path,
        metavar="FILE",
        help="Evaluate static Python AST imports against the candidate math/stdlib allowlist without executing",
    )
    action.add_argument(
        "--eval-report",
        type=Path,
        metavar="FILE",
        help="Replay a matched report from saved case evidence without model or program execution",
    )
    action.add_argument(
        "--serving-report",
        type=Path,
        metavar="FILE",
        help="Replay saved serving-comparison observations without inference or execution",
    )
    action.add_argument(
        "--export-tasks",
        type=Path,
        metavar="FILE",
        help="Export a deterministic schema-v1 synthetic task cohort JSON file",
    )
    action.add_argument(
        "--export-gbnf",
        choices=("dsl", "tool_call"),
        default=None,
        metavar="KIND",
        help="Export a validated llama.cpp GBNF grammar (`dsl` or `tool_call`) to stdout or --output",
    )
    action.add_argument(
        "--run-eval",
        type=Path,
        metavar="FILE",
        help="Run matched evaluation on a schema-v1 tasks file and save case evidence",
    )
    action.add_argument(
        "--collect-trajectories",
        type=Path,
        metavar="FILE",
        help="Collect verified masked trajectories (JSONL) on a schema-v1 tasks file",
    )
    action.add_argument(
        "--train-sft",
        type=Path,
        metavar="FILE",
        help="Run offline masked-SFT LoRA training from a trajectory JSONL file",
    )
    action.add_argument(
        "--train-grpo",
        type=Path,
        metavar="FILE",
        help="Run offline masked-GRPO LoRA training from a trajectory JSONL file",
    )
    action.add_argument(
        "--train-online-grpo",
        type=Path,
        metavar="FILE",
        help="Run iterative online GRPO (`rollout -> score -> update`) on a schema-v1 tasks file",
    )
    action.add_argument(
        "--merge-eval-shards",
        type=Path,
        nargs="+",
        metavar="FILE",
        help="Deterministically merge sharded schema-v1 case JSON files into canonical task order and validate references",
    )
    action.add_argument(
        "--merge-trajectories",
        type=Path,
        nargs="+",
        metavar="FILE",
        help="Deterministically merge sharded schema-v1 trajectory JSONL files into canonical task order",
    )
    args = parser.parse_args(argv)
    model_action = bool(
        args.run_eval
        or args.collect_trajectories
        or args.train_sft
        or args.train_grpo
        or args.train_online_grpo
    )
    merge_action = bool(args.merge_eval_shards or args.merge_trajectories)
    train_action = bool(args.train_sft or args.train_grpo or args.train_online_grpo)
    rollout_action = bool(args.collect_trajectories or args.train_online_grpo)
    grpo_action = bool(args.train_grpo or args.train_online_grpo)
    if args.eval_tasks is not None and not (
        args.eval_report or args.serving_report or merge_action
    ):
        parser.error(
            "--eval-tasks requires --eval-report, --serving-report, --merge-eval-shards, or --merge-trajectories"
        )
    if args.check_serving_logits and args.serving_report is None:
        parser.error("--check-serving-logits requires --serving-report")
    if args.eval_development_tasks is not None and args.eval_tasks is None:
        parser.error("--eval-development-tasks requires --eval-tasks")
    if args.families is not None and not (
        args.export_tasks or args.collect_trajectories
    ):
        parser.error("--families requires --export-tasks or --collect-trajectories")
    for flag, value in (
        ("--per-family", args.per_family),
        ("--check-overlap", args.check_overlap),
    ):
        if value is not None and args.export_tasks is None:
            parser.error(f"{flag} requires --export-tasks")
    if args.seed is not None and not (
        args.export_tasks or rollout_action or train_action
    ):
        parser.error(
            "--seed requires --export-tasks, --collect-trajectories, --train-sft, --train-grpo, or --train-online-grpo"
        )
    if args.output is not None and not (
        model_action or merge_action or args.export_gbnf is not None
    ):
        parser.error(
            "--output requires --run-eval, --collect-trajectories, --train-sft, --train-grpo, --train-online-grpo, --merge-eval-shards, --merge-trajectories, or --export-gbnf"
        )
    for flag, value in (
        ("--model", args.model),
        ("--dtype", args.dtype),
        ("--device-map", args.device_map),
        ("--lora", args.lora),
    ):
        if value is not None and not model_action:
            parser.error(
                f"{flag} requires --run-eval, --collect-trajectories, --train-sft, --train-grpo, or --train-online-grpo"
            )
    if args.allow_download and not model_action:
        parser.error(
            "--allow-download requires --run-eval, --collect-trajectories, --train-sft, --train-grpo, or --train-online-grpo"
        )
    if args.no_merge_lora and not (args.run_eval or args.collect_trajectories):
        parser.error("--no-merge-lora requires --run-eval or --collect-trajectories")
    for flag, value in (
        ("--max-generated-tokens", args.max_generated_tokens),
        ("--max-calls", args.max_calls),
        ("--wall-seconds", args.wall_seconds),
    ):
        if value is not None and not (args.run_eval or rollout_action):
            parser.error(
                f"{flag} requires --run-eval, --collect-trajectories, or --train-online-grpo"
            )
    if args.current_best_lang is not None and args.run_eval is None:
        parser.error("--current-best-lang requires --run-eval")
    if args.current_best_langs is not None and args.run_eval is None:
        parser.error("--current-best-langs requires --run-eval")
    if args.current_best_lang is not None and args.current_best_langs is not None:
        parser.error("--current-best-lang and --current-best-langs are mutually exclusive")
    if args.dump_transcripts is not None and not (
        args.run_eval or args.merge_eval_shards
    ):
        parser.error("--dump-transcripts requires --run-eval or --merge-eval-shards")
    if args.merge_transcripts is not None:
        if args.merge_eval_shards is None:
            parser.error("--merge-transcripts requires --merge-eval-shards")
        if args.dump_transcripts is None:
            parser.error("--merge-transcripts requires --dump-transcripts")
    if args.merge_eval_shards is not None:
        if args.eval_tasks is None:
            parser.error("--merge-eval-shards requires --eval-tasks")
        if args.output is None:
            parser.error("--merge-eval-shards requires --output")
        if args.dump_transcripts is not None and args.merge_transcripts is None:
            parser.error(
                "--dump-transcripts with --merge-eval-shards requires --merge-transcripts"
            )
    if args.merge_trajectories is not None and args.output is None:
        parser.error("--merge-trajectories requires --output")
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be provided together")
    if args.shard_index is not None:
        if args.run_eval is None and args.collect_trajectories is None:
            parser.error(
                "--shard-index and --num-shards require --run-eval or --collect-trajectories"
            )
        assert args.num_shards is not None
        if args.num_shards <= 0:
            parser.error("--num-shards must be a positive integer")
        if args.shard_index < 0 or args.shard_index >= args.num_shards:
            parser.error(
                f"--shard-index must be in [0, {args.num_shards - 1}], got {args.shard_index}"
            )
    if args.reuse_no_tool_cases is not None and args.run_eval is None:
        parser.error("--reuse-no-tool-cases requires --run-eval")
    if args.reuse_python_cases is not None and args.run_eval is None:
        parser.error("--reuse-python-cases requires --run-eval")
    if args.checkpoint is not None and args.run_eval is None:
        parser.error("--checkpoint requires --run-eval")
    if args.llama_server_url is not None and args.run_eval is None:
        parser.error("--llama-server-url requires --run-eval")
    if args.llama_server_grammar is not None and args.llama_server_url is None:
        parser.error("--llama-server-grammar requires --llama-server-url")
    if args.llama_server_url is not None:
        for flag, value in (
            ("--dtype", args.dtype),
            ("--device-map", args.device_map),
            ("--lora", args.lora),
        ):
            if value is not None:
                parser.error(f"{flag} cannot be combined with --llama-server-url")
        if args.no_merge_lora:
            parser.error("--no-merge-lora cannot be combined with --llama-server-url")
    if args.languages is not None and not (
        rollout_action or args.export_gbnf == "tool_call"
    ):
        parser.error(
            "--languages requires --collect-trajectories, --train-online-grpo, or --export-gbnf tool_call"
        )
    if args.constrain_tool_syntax and not (args.run_eval or rollout_action):
        parser.error(
            "--constrain-tool-syntax requires --run-eval, --collect-trajectories, or --train-online-grpo"
        )
    if args.constrain_tool_syntax and args.path == "no_tool":
        parser.error(
            "--constrain-tool-syntax cannot be combined with --path no_tool"
        )
    if args.constrain_dsl_grammar and not (
        args.run_eval or rollout_action or args.export_gbnf == "tool_call"
    ):
        parser.error(
            "--constrain-dsl-grammar requires --run-eval, --collect-trajectories, --train-online-grpo, or --export-gbnf tool_call"
        )
    if args.constrain_dsl_grammar and args.path == "no_tool":
        parser.error(
            "--constrain-dsl-grammar cannot be combined with --path no_tool"
        )
    if args.prompt_mode is not None and not (
        args.run_eval or rollout_action or args.export_gbnf == "tool_call"
    ):
        parser.error(
            "--prompt-mode requires --run-eval, --collect-trajectories, --train-online-grpo, or --export-gbnf tool_call"
        )
    if args.loop_breaker and not (args.run_eval or rollout_action):
        parser.error(
            "--loop-breaker requires --run-eval, --collect-trajectories, or --train-online-grpo"
        )
    if args.loop_breaker and args.path == "no_tool":
        parser.error("--loop-breaker cannot be combined with --path no_tool")
    for flag, value in (
        ("--num-rollouts", args.num_rollouts),
        ("--temperature", args.temperature),
        ("--top-p", args.top_p),
        ("--top-k", args.top_k),
        ("--path", args.path),
        ("--length-penalty", args.length_penalty),
        ("--exec-penalty", args.exec_penalty),
        ("--exec-grace-seconds", args.exec_grace_seconds),
    ):
        if value is not None and not rollout_action:
            parser.error(
                f"{flag} requires --collect-trajectories or --train-online-grpo"
            )
    if args.gate_efficiency_on_correct and not rollout_action:
        parser.error(
            "--gate-efficiency-on-correct requires --collect-trajectories or --train-online-grpo"
        )
    if args.sft_only and args.collect_trajectories is None:
        parser.error("--sft-only requires --collect-trajectories")
    if args.timeout_recovery_only and args.collect_trajectories is None:
        parser.error("--timeout-recovery-only requires --collect-trajectories")
    if args.timeout_recovery_only and args.sft_only:
        parser.error("--timeout-recovery-only cannot be combined with --sft-only")
    if args.require_tool_call and not args.sft_only:
        parser.error("--require-tool-call requires --sft-only")
    if args.force_language is not None and not (
        args.collect_trajectories is not None or args.export_gbnf == "tool_call"
    ):
        parser.error(
            "--force-language requires --collect-trajectories or --export-gbnf tool_call"
        )
    if args.force_language is not None and args.path == "no_tool":
        parser.error("--force-language cannot be combined with --path no_tool")
    if args.retry_language is not None:
        if args.collect_trajectories is None:
            parser.error("--retry-language requires --collect-trajectories")
        if args.force_language is None:
            parser.error("--retry-language requires --force-language")
    if args.first_call_timeout is not None:
        if args.collect_trajectories is None:
            parser.error("--first-call-timeout requires --collect-trajectories")
        if (
            not math.isfinite(args.first_call_timeout)
            or args.first_call_timeout <= 0.0
        ):
            parser.error("--first-call-timeout must be a finite positive number")
    if args.top_k_per_case is not None:
        if args.top_k_per_case <= 0:
            parser.error("--top-k-per-case must be a positive integer")
        if args.merge_trajectories is None and not (
            args.collect_trajectories is not None
            and (args.sft_only or args.timeout_recovery_only)
        ):
            parser.error(
                "--top-k-per-case requires --merge-trajectories or (--collect-trajectories with --sft-only or --timeout-recovery-only)"
            )
    if args.max_tasks_per_family is not None:
        if args.collect_trajectories is None:
            parser.error("--max-tasks-per-family requires --collect-trajectories")
        if args.max_tasks_per_family <= 0:
            parser.error("--max-tasks-per-family must be a positive integer")
    if args.routing_token_weight is not None:
        if args.train_sft is None:
            parser.error("--routing-token-weight requires --train-sft")
        if (
            not math.isfinite(args.routing_token_weight)
            or args.routing_token_weight < 1.0
        ):
            parser.error("--routing-token-weight must be a finite number >= 1.0")
    for flag, value in (
        ("--epochs", args.epochs),
        ("--batch-size", args.batch_size),
        ("--grad-accum-steps", args.grad_accum_steps),
        ("--lr", args.lr),
        ("--weight-decay", args.weight_decay),
        ("--max-grad-norm", args.max_grad_norm),
        ("--lora-rank", args.lora_rank),
        ("--lora-alpha", args.lora_alpha),
        ("--lora-dropout", args.lora_dropout),
    ):
        if value is not None and not train_action:
            parser.error(
                f"{flag} requires --train-sft or --train-grpo (or --train-online-grpo)"
            )
    if args.gradient_checkpointing and not train_action:
        parser.error(
            "--gradient-checkpointing requires --train-sft, --train-grpo, or --train-online-grpo"
        )
    for flag, value in (
        ("--clip-eps", args.clip_eps),
        ("--kl-beta", args.kl_beta),
        ("--adv-std-floor", args.adv_std_floor),
    ):
        if value is not None and not grpo_action:
            parser.error(f"{flag} requires --train-grpo or --train-online-grpo")
    for flag, value in (
        ("--iterations", args.iterations),
        ("--tasks-per-iter", args.tasks_per_iter),
        ("--rollout-log", args.rollout_log),
        ("--max-wall-hours", args.max_wall_hours),
    ):
        if value is not None and args.train_online_grpo is None:
            parser.error(f"{flag} requires --train-online-grpo")
    if args.max_wall_hours is not None and (
        not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0.0
    ):
        parser.error("--max-wall-hours must be a finite positive number")
    for name, action_val in (
        ("--run-eval", args.run_eval),
        ("--collect-trajectories", args.collect_trajectories),
        ("--train-sft", args.train_sft),
        ("--train-grpo", args.train_grpo),
        ("--train-online-grpo", args.train_online_grpo),
    ):
        if action_val is not None:
            if args.model is None:
                parser.error(f"{name} requires --model")
            if args.output is None:
                parser.error(f"{name} requires --output")
    if args.emit_wat and args.run_dsl is None:
        parser.error("--emit-wat requires --run-dsl")
    if args.wat_fuel is not None:
        if args.run_wat is None and args.run_dsl is None:
            parser.error("--wat-fuel requires --run-wat or --run-dsl")
        from neural_compiler.bridge.native import _validate_runtime_budget

        _validate_runtime_budget("wat", args.wat_fuel, "--wat-fuel")
    if args.hex_max_insns is not None:
        if args.run_hex is None:
            parser.error("--hex-max-insns requires --run-hex")
        from neural_compiler.bridge.native import _validate_runtime_budget

        _validate_runtime_budget("hex", args.hex_max_insns, "--hex-max-insns")
    if args.version:
        print(json.dumps({"name": "neural-compiler", "version": __version__}))
        return 0
    if args.export_tasks is not None:
        from neural_compiler.eval import (
            export_task_cohort,
            load_tasks,
            resolve_family_selection,
        )

        selected_families = resolve_family_selection(
            "core" if args.families is None else args.families
        )
        overlap_tasks = None
        if args.check_overlap is not None:
            with args.check_overlap.open(encoding="utf-8") as source:
                overlap_tasks = load_tasks(source)
        summary = export_task_cohort(
            args.export_tasks,
            families=selected_families,
            per_family=20 if args.per_family is None else args.per_family,
            seed=0 if args.seed is None else args.seed,
            check_overlap_tasks=overlap_tasks,
        )
        print(json.dumps(summary, allow_nan=False))
        return 0
    if args.export_gbnf is not None:
        from neural_compiler.bridge.protocol import _validate_allowed_languages
        from neural_compiler.ir import (
            export_dsl_gbnf,
            export_tool_call_gbnf,
            validate_gbnf_syntax,
        )

        if args.export_gbnf == "dsl":
            grammar = export_dsl_gbnf()
        else:
            allowed_langs = (
                ("python",)
                if args.languages is None
                else _validate_allowed_languages(
                    tuple(part.strip() for part in args.languages.split(","))  # type: ignore[arg-type]
                )
            )
            grammar = export_tool_call_gbnf(
                allowed_languages=allowed_langs,
                forced_language=args.force_language,  # type: ignore[arg-type]
                constrain_dsl=args.constrain_dsl_grammar,
                allow_plan_prefix=(args.prompt_mode == "router_plan"),
                allow_final_answer=True,
            )
        rules = validate_gbnf_syntax(grammar)
        if args.output is not None:
            if args.output.exists() and args.output.is_dir():
                raise ValueError(
                    f"--output must be a file path, not a directory: {args.output}"
                )
            if not args.output.parent.is_dir():
                raise FileNotFoundError(
                    f"Output directory does not exist: {args.output.parent}"
                )
            _write_text_atomic(args.output, grammar)
            print(
                json.dumps(
                    {
                        "kind": args.export_gbnf,
                        "output": str(args.output),
                        "rules": len(rules),
                        "bytes": len(grammar.encode("utf-8")),
                    },
                    allow_nan=False,
                )
            )
        else:
            sys.stdout.write(grammar)
        return 0
    if args.run_eval is not None:
        from neural_compiler.bridge import (
            BridgePolicy,
            LlamaServerClient,
            LlamaServerConfig,
            LlamaServerSession,
            summarize_llama_server_timings,
        )
        from neural_compiler.eval import (
            Budgets,
            CaseResult,
            load_case_results,
            load_local_causal_lm,
            load_local_tokenizer,
            load_tasks,
            matched_report,
            run_matched_llama_server,
            run_matched_model,
            validate_references,
        )
        from neural_compiler.eval.runner import (
            _index_resumed_cases,
            _index_reusable_no_tool_cases,
            _index_reusable_python_cases,
        )

        budget_kwargs: dict[str, object] = {"execution_seconds": args.timeout}
        if args.max_generated_tokens is not None:
            budget_kwargs["generated_tokens"] = args.max_generated_tokens
            budget_kwargs["turn_tokens"] = args.max_generated_tokens
        if args.max_calls is not None:
            budget_kwargs["calls"] = args.max_calls
        if args.wall_seconds is not None:
            budget_kwargs["wall_seconds"] = args.wall_seconds
        budgets = Budgets(**budget_kwargs)  # type: ignore[arg-type]
        policy = BridgePolicy(
            timeout=args.timeout,
            c_compiler=args.compiler,
            sandbox=args.sandbox,
        )
        for dest, label in (
            (args.output, "--output"),
            (args.dump_transcripts, "--dump-transcripts"),
            (args.checkpoint, "--checkpoint"),
        ):
            if dest is None:
                continue
            if dest.exists() and dest.is_dir():
                raise ValueError(
                    f"{label} must be a file path, not a directory: {dest}"
                )
            if not dest.parent.is_dir():
                raise FileNotFoundError(
                    f"Output directory does not exist: {dest.parent}"
                )
        if (
            args.dump_transcripts is not None
            and args.dump_transcripts.resolve() == args.output.resolve()
        ):
            raise ValueError(
                "--dump-transcripts must be a distinct file path from --output"
            )
        if args.checkpoint is not None:
            resolved_ckpt = args.checkpoint.resolve()
            if resolved_ckpt == args.output.resolve():
                raise ValueError(
                    "--checkpoint must be a distinct file path from --output"
                )
            if (
                args.dump_transcripts is not None
                and resolved_ckpt == args.dump_transcripts.resolve()
            ):
                raise ValueError(
                    "--checkpoint must be a distinct file path from --dump-transcripts"
                )
            if (
                args.reuse_no_tool_cases is not None
                and resolved_ckpt == args.reuse_no_tool_cases.resolve()
            ):
                raise ValueError(
                    "--checkpoint must be a distinct file path from --reuse-no-tool-cases"
                )
            if (
                args.reuse_python_cases is not None
                and resolved_ckpt == args.reuse_python_cases.resolve()
            ):
                raise ValueError(
                    "--checkpoint must be a distinct file path from --reuse-python-cases"
                )
        with args.run_eval.open(encoding="utf-8") as source:
            all_tasks = load_tasks(source)
        if args.num_shards is not None:
            if args.num_shards > len(all_tasks):
                raise ValueError(
                    f"--num-shards ({args.num_shards}) exceeds task count ({len(all_tasks)})"
                )
            tasks = tuple(
                task
                for idx, task in enumerate(all_tasks)
                if idx % args.num_shards == args.shard_index
            )
        else:
            tasks = all_tasks
        reused_no_tool_cases = None
        reused_no_tool_index = None
        if args.reuse_no_tool_cases is not None:
            if not args.reuse_no_tool_cases.is_file():
                raise FileNotFoundError(
                    f"--reuse-no-tool-cases file not found: {args.reuse_no_tool_cases}"
                )
            with args.reuse_no_tool_cases.open(encoding="utf-8") as reuse_source:
                reused_no_tool_cases = load_case_results(reuse_source)
            reused_no_tool_index = _index_reusable_no_tool_cases(
                tasks, reused_no_tool_cases, budgets
            )
        reused_python_cases = None
        reused_python_index = None
        if args.reuse_python_cases is not None:
            if not args.reuse_python_cases.is_file():
                raise FileNotFoundError(
                    f"--reuse-python-cases file not found: {args.reuse_python_cases}"
                )
            if (
                reused_no_tool_cases is not None
                and args.reuse_no_tool_cases is not None
                and args.reuse_python_cases.resolve()
                == args.reuse_no_tool_cases.resolve()
            ):
                reused_python_cases = reused_no_tool_cases
            else:
                with args.reuse_python_cases.open(encoding="utf-8") as reuse_source:
                    reused_python_cases = load_case_results(reuse_source)
            reused_python_index = _index_reusable_python_cases(
                tasks, reused_python_cases, budgets
            )
        resumed_cases: tuple[CaseResult, ...] | None = None
        if (
            args.checkpoint is not None
            and args.checkpoint.is_file()
            and args.checkpoint.stat().st_size > 0
        ):
            with args.checkpoint.open(encoding="utf-8") as ckpt_source:
                resumed_cases = load_case_results(ckpt_source)
            _index_resumed_cases(
                tasks,
                resumed_cases,
                budgets,
                reused_no_tool_index=reused_no_tool_index,
                reused_python_index=reused_python_index,
            )
        from neural_compiler.bridge.protocol import _validate_allowed_languages

        if args.current_best_langs is not None:
            best_languages = _validate_allowed_languages(
                tuple(part.strip() for part in args.current_best_langs.split(","))  # type: ignore[arg-type]
            )
        else:
            best_languages = (
                "python" if args.current_best_lang is None else args.current_best_lang,
            )
        effective_prompt_mode = (
            "neutral" if args.prompt_mode is None else args.prompt_mode
        )
        llama_client: LlamaServerClient | None = None
        llama_tool_grammar: str | None = None
        llama_best_grammar: str | None = None
        model = None
        tool_constraint = None
        best_constraint = None
        if args.llama_server_url is not None:
            llama_client = LlamaServerClient(
                LlamaServerConfig(
                    base_url=args.llama_server_url,
                    model=args.model,
                )
            )
            llama_tool_grammar, llama_best_grammar = _resolve_llama_server_grammars(
                args.llama_server_grammar,
                best_languages=best_languages,
                constrain_tool_syntax=args.constrain_tool_syntax,
                constrain_dsl_grammar=args.constrain_dsl_grammar,
                prompt_mode=effective_prompt_mode,
            )
            tokenizer = load_local_tokenizer(
                args.model,
                local_files_only=not args.allow_download,
            )
        else:
            tokenizer, model = load_local_causal_lm(
                args.model,
                device_map=args.device_map,
                dtype="auto" if args.dtype is None else args.dtype,
                local_files_only=not args.allow_download,
                lora_path=args.lora,
                merge_adapter=not args.no_merge_lora,
            )
            tool_constraint = _build_logit_constraint(
                tokenizer,
                allowed_languages=("python",),
                constrain_tool_syntax=args.constrain_tool_syntax,
                constrain_dsl_grammar=False,
            )
            best_constraint = _build_logit_constraint(
                tokenizer,
                allowed_languages=best_languages,
                constrain_tool_syntax=args.constrain_tool_syntax,
                constrain_dsl_grammar=args.constrain_dsl_grammar,
            )
        checkpoint_results: list[CaseResult] = list(resumed_cases or ())
        checkpoint_keys: set[tuple[str, str]] = {
            (case.case_id, case.path) for case in checkpoint_results
        }
        total_expected = len(tasks) * 3
        if args.checkpoint is not None and checkpoint_keys:
            print(
                f"[checkpoint] Resuming --run-eval from {args.checkpoint}: "
                f"{len(checkpoint_keys)}/{total_expected} case-paths already completed.",
                file=sys.stderr,
                flush=True,
            )

        def _on_eval_result(result: CaseResult) -> None:
            if args.checkpoint is None:
                return
            key = (result.case_id, result.path)
            if key in checkpoint_keys:
                return
            checkpoint_keys.add(key)
            checkpoint_results.append(result)
            _write_case_results_atomic(args.checkpoint, checkpoint_results)
            print(
                f"[checkpoint] Saved {len(checkpoint_keys)}/{total_expected} "
                f"({result.case_id} [{result.path}] -> {result.outcome})",
                file=sys.stderr,
                flush=True,
            )

        with ExitStack() as stack:
            transcript_sink = None
            if args.dump_transcripts is not None:
                preserved_transcripts = (
                    _load_existing_transcripts(args.dump_transcripts, checkpoint_keys)
                    if checkpoint_keys
                    else []
                )
                if args.dump_transcripts.suffix.lower() == ".json":
                    transcript_records: list[dict[str, object]] = list(
                        preserved_transcripts
                    )
                    wrote_json_transcript = False

                    def _flush_json_transcripts() -> None:
                        nonlocal wrote_json_transcript
                        _write_json_atomic(
                            args.dump_transcripts,
                            {
                                "schema_version": 1,
                                "transcripts": transcript_records,
                            },
                        )
                        wrote_json_transcript = True

                    def _append_json_transcript(record: dict[str, object]) -> None:
                        transcript_records.append(record)
                        _flush_json_transcripts()

                    def _ensure_json_transcript() -> None:
                        if not wrote_json_transcript:
                            _flush_json_transcripts()

                    stack.callback(_ensure_json_transcript)
                    transcript_sink = _append_json_transcript
                else:
                    transcript_handle = stack.enter_context(
                        args.dump_transcripts.open("w", encoding="utf-8")
                    )
                    for prior in preserved_transcripts:
                        transcript_handle.write(
                            json.dumps(prior, sort_keys=True, allow_nan=False) + "\n"
                        )
                    if preserved_transcripts:
                        transcript_handle.flush()

                    def _write_transcript(record: dict[str, object]) -> None:
                        transcript_handle.write(
                            json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                        )
                        transcript_handle.flush()

                    transcript_sink = _write_transcript
            llama_sessions: list[LlamaServerSession] = []
            if llama_client is not None:
                results = run_matched_llama_server(
                    tasks,
                    tokenizer,
                    llama_client,
                    budgets=budgets,
                    python_policy=policy,
                    current_best_language=best_languages[0],
                    current_best_languages=(
                        best_languages if args.current_best_langs is not None else None
                    ),
                    tool_grammar=llama_tool_grammar,
                    current_best_grammar=llama_best_grammar,
                    prompt_mode=effective_prompt_mode,
                    transcript_sink=transcript_sink,
                    loop_breaker=args.loop_breaker,
                    reuse_no_tool_cases=reused_no_tool_cases,
                    reuse_python_cases=reused_python_cases,
                    resume_cases=resumed_cases,
                    on_result=_on_eval_result if args.checkpoint is not None else None,
                    on_session=llama_sessions.append,
                )
            else:
                assert model is not None
                results = run_matched_model(
                    tasks,
                    tokenizer,
                    model,
                    budgets=budgets,
                    python_policy=policy,
                    current_best_language=best_languages[0],
                    current_best_languages=(
                        best_languages if args.current_best_langs is not None else None
                    ),
                    tool_logit_processor=tool_constraint,
                    current_best_logit_processor=best_constraint,
                    prompt_mode=effective_prompt_mode,
                    transcript_sink=transcript_sink,
                    loop_breaker=args.loop_breaker,
                    reuse_no_tool_cases=reused_no_tool_cases,
                    reuse_python_cases=reused_python_cases,
                    resume_cases=resumed_cases,
                    on_result=_on_eval_result if args.checkpoint is not None else None,
                )
        _write_case_results_atomic(args.output, results)
        if args.checkpoint is not None:
            args.checkpoint.unlink(missing_ok=True)
        report = matched_report(results)
        report["reference_validation"] = validate_references(tasks, results)
        if llama_client is not None:
            all_timings = [
                timing
                for session in llama_sessions
                for timing in session.turn_timings
            ]
            report["llama_server_timings"] = summarize_llama_server_timings(all_timings)
        print(json.dumps(report, allow_nan=False))
        return 0
    if args.collect_trajectories is not None:
        from neural_compiler.bridge import BridgePolicy, SamplingConfig
        from neural_compiler.eval import (
            Budgets,
            RewardConfig,
            collect_trajectories,
            filter_sft_trajectories,
            filter_timeout_recovery_trajectories,
            load_local_causal_lm,
            load_tasks,
            resolve_family_selection,
            summarize_trajectory_languages,
        )

        budget_kwargs = {"execution_seconds": args.timeout}
        if args.max_generated_tokens is not None:
            budget_kwargs["generated_tokens"] = args.max_generated_tokens
            budget_kwargs["turn_tokens"] = args.max_generated_tokens
        if args.max_calls is not None:
            budget_kwargs["calls"] = args.max_calls
        if args.wall_seconds is not None:
            budget_kwargs["wall_seconds"] = args.wall_seconds
        budgets = Budgets(**budget_kwargs)  # type: ignore[arg-type]
        policy = BridgePolicy(
            timeout=args.timeout,
            c_compiler=args.compiler,
            sandbox=args.sandbox,
        )
        effective_seed = (
            None
            if args.seed is None
            else args.seed
            + (0 if args.shard_index is None else args.shard_index * 1_000_000)
        )
        sampling = SamplingConfig(
            temperature=0.0 if args.temperature is None else args.temperature,
            top_p=1.0 if args.top_p is None else args.top_p,
            top_k=args.top_k,
            seed=effective_seed,
        )
        reward_cfg = RewardConfig(
            length_penalty_per_token=(
                0.0 if args.length_penalty is None else args.length_penalty
            ),
            execution_penalty_per_second=(
                0.0 if args.exec_penalty is None else args.exec_penalty
            ),
            execution_grace_seconds=(
                0.0 if args.exec_grace_seconds is None else args.exec_grace_seconds
            ),
            gate_efficiency_on_correct=args.gate_efficiency_on_correct,
        )
        from neural_compiler.bridge.protocol import _validate_allowed_languages

        allowed_langs = (
            ("python",)
            if args.languages is None
            else _validate_allowed_languages(
                tuple(part.strip() for part in args.languages.split(","))  # type: ignore[arg-type]
            )
        )
        if args.force_language is not None and args.force_language not in allowed_langs:
            raise ValueError(
                f"--force-language {args.force_language!r} must be included in --languages ({','.join(allowed_langs)})"
            )
        if args.retry_language is not None and args.retry_language not in allowed_langs:
            raise ValueError(
                f"--retry-language {args.retry_language!r} must be included in --languages ({','.join(allowed_langs)})"
            )
        if args.output.exists() and args.output.is_dir():
            raise ValueError(
                f"--output must be a file path, not a directory: {args.output}"
            )
        if not args.output.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {args.output.parent}"
            )
        with args.collect_trajectories.open(encoding="utf-8") as source:
            all_tasks = load_tasks(source)
        if args.families is not None:
            selected_families = set(resolve_family_selection(args.families))
            all_tasks = tuple(
                task for task in all_tasks if task.family in selected_families
            )
        if args.max_tasks_per_family is not None:
            family_counts: dict[str, int] = {}
            capped_tasks = []
            for task in all_tasks:
                seen = family_counts.get(task.family, 0)
                if seen < args.max_tasks_per_family:
                    capped_tasks.append(task)
                    family_counts[task.family] = seen + 1
            all_tasks = tuple(capped_tasks)
        if not all_tasks:
            _write_trajectories_atomic(args.output, ())
            summary = {
                "output": str(args.output),
                "tasks": 0,
                "collected": 0,
                "saved": 0,
                "correct": 0,
                "mean_reward": 0.0,
                "calls_by_language": {},
                "reward_config": asdict(reward_cfg),
            }
            print(json.dumps(summary, allow_nan=False))
            return 0
        if args.num_shards is not None:
            if args.num_shards > len(all_tasks):
                raise ValueError(
                    f"--num-shards ({args.num_shards}) exceeds task count ({len(all_tasks)})"
                )
            tasks = tuple(
                task
                for idx, task in enumerate(all_tasks)
                if idx % args.num_shards == args.shard_index
            )
        else:
            tasks = all_tasks
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
            lora_path=args.lora,
            merge_adapter=not args.no_merge_lora,
        )
        constraint = _build_logit_constraint(
            tokenizer,
            allowed_languages=allowed_langs,
            constrain_tool_syntax=args.constrain_tool_syntax,
            constrain_dsl_grammar=args.constrain_dsl_grammar,
            forced_language=args.force_language,
            retry_language=args.retry_language,
        )
        collect_extra = (
            {"first_call_timeout_seconds": args.first_call_timeout}
            if args.first_call_timeout is not None
            else {}
        )
        records = collect_trajectories(
            tasks,
            tokenizer,
            model,
            path="python_tool" if args.path is None else args.path,
            num_rollouts=1 if args.num_rollouts is None else args.num_rollouts,
            sampling=sampling,
            budgets=budgets,
            policy=policy,
            allowed_languages=allowed_langs,
            reward_config=reward_cfg,
            logit_processor=constraint,
            prompt_mode="neutral" if args.prompt_mode is None else args.prompt_mode,
            loop_breaker=args.loop_breaker,
            **collect_extra,
        )
        if args.timeout_recovery_only:
            saved = filter_timeout_recovery_trajectories(
                records,
                recovery_language=args.retry_language or "c",
                top_k_per_case=args.top_k_per_case,
            )
        elif args.sft_only:
            saved = filter_sft_trajectories(
                records,
                require_tool_call=args.require_tool_call,
                top_k_per_case=args.top_k_per_case,
            )
        else:
            saved = records
        _write_trajectories_atomic(args.output, saved)
        summary = {
            "output": str(args.output),
            "tasks": len(tasks),
            "collected": len(records),
            "saved": len(saved),
            "correct": sum(1 for r in records if r.outcome == "correct"),
            "mean_reward": (
                sum(r.reward for r in records) / len(records) if records else 0.0
            ),
            "calls_by_language": summarize_trajectory_languages(saved),
            "reward_config": asdict(reward_cfg),
        }
        print(json.dumps(summary, allow_nan=False))
        return 0
    if args.train_sft is not None or args.train_grpo is not None:
        from neural_compiler.eval import load_local_causal_lm, load_trajectories
        from neural_compiler.train import (
            GRPOConfig,
            LoRAConfig,
            TrainConfig,
            run_grpo_training,
            run_sft_training,
        )

        if args.output.exists() and args.output.is_dir():
            raise ValueError(
                f"--output must be a file path, not a directory: {args.output}"
            )
        if not args.output.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {args.output.parent}"
            )
        lora_cfg = LoRAConfig(
            rank=16 if args.lora_rank is None else args.lora_rank,
            alpha=32.0 if args.lora_alpha is None else args.lora_alpha,
            dropout=0.0 if args.lora_dropout is None else args.lora_dropout,
        )
        train_cfg = TrainConfig(
            epochs=1 if args.epochs is None else args.epochs,
            batch_size=4 if args.batch_size is None else args.batch_size,
            grad_accum_steps=(
                1 if args.grad_accum_steps is None else args.grad_accum_steps
            ),
            learning_rate=1e-4 if args.lr is None else args.lr,
            weight_decay=0.0 if args.weight_decay is None else args.weight_decay,
            max_grad_norm=(
                1.0 if args.max_grad_norm is None else args.max_grad_norm
            ),
            seed=0 if args.seed is None else args.seed,
            lora=lora_cfg,
            gradient_checkpointing=args.gradient_checkpointing,
            routing_token_weight=(
                1.0 if args.routing_token_weight is None else args.routing_token_weight
            ),
        )
        grpo_cfg = (
            GRPOConfig(
                clip_eps=0.2 if args.clip_eps is None else args.clip_eps,
                kl_beta=0.0 if args.kl_beta is None else args.kl_beta,
                adv_std_floor=(
                    0.0 if args.adv_std_floor is None else args.adv_std_floor
                ),
            )
            if args.train_grpo is not None
            else None
        )
        source_path = args.train_sft if args.train_sft is not None else args.train_grpo
        with source_path.open(encoding="utf-8") as source:
            records = load_trajectories(source)
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
        )
        if args.train_sft is not None:
            train_summary = run_sft_training(
                model,
                records,
                train_cfg,
                tokenizer=tokenizer,
                init_lora_path=args.lora,
                output_path=args.output,
            )
        else:
            assert grpo_cfg is not None
            train_summary = run_grpo_training(
                model,
                records,
                train_cfg,
                grpo_cfg,
                init_lora_path=args.lora,
                output_path=args.output,
            )
        print(json.dumps(asdict(train_summary), allow_nan=False))
        return 0
    if args.train_online_grpo is not None:
        from neural_compiler.bridge import BridgePolicy, SamplingConfig
        from neural_compiler.eval import (
            Budgets,
            RewardConfig,
            load_local_causal_lm,
            load_tasks,
        )
        from neural_compiler.train import (
            GRPOConfig,
            LoRAConfig,
            OnlineGRPOConfig,
            TrainConfig,
            run_online_grpo,
        )

        for dest, label in (
            (args.output, "--output"),
            (args.rollout_log, "--rollout-log"),
        ):
            if dest is None:
                continue
            if dest.exists() and dest.is_dir():
                raise ValueError(
                    f"{label} must be a file path, not a directory: {dest}"
                )
            if not dest.parent.is_dir():
                raise FileNotFoundError(
                    f"Output directory does not exist: {dest.parent}"
                )

        budget_kwargs = {"execution_seconds": args.timeout}
        if args.max_generated_tokens is not None:
            budget_kwargs["generated_tokens"] = args.max_generated_tokens
            budget_kwargs["turn_tokens"] = args.max_generated_tokens
        if args.max_calls is not None:
            budget_kwargs["calls"] = args.max_calls
        if args.wall_seconds is not None:
            budget_kwargs["wall_seconds"] = args.wall_seconds
        budgets = Budgets(**budget_kwargs)  # type: ignore[arg-type]
        policy = BridgePolicy(
            timeout=args.timeout,
            c_compiler=args.compiler,
            sandbox=args.sandbox,
        )
        seed = 0 if args.seed is None else args.seed
        sampling = SamplingConfig(
            temperature=0.7 if args.temperature is None else args.temperature,
            top_p=0.95 if args.top_p is None else args.top_p,
            top_k=args.top_k,
            seed=seed,
        )
        lora_cfg = LoRAConfig(
            rank=16 if args.lora_rank is None else args.lora_rank,
            alpha=32.0 if args.lora_alpha is None else args.lora_alpha,
            dropout=0.0 if args.lora_dropout is None else args.lora_dropout,
        )
        train_cfg = TrainConfig(
            epochs=1 if args.epochs is None else args.epochs,
            batch_size=4 if args.batch_size is None else args.batch_size,
            grad_accum_steps=(
                1 if args.grad_accum_steps is None else args.grad_accum_steps
            ),
            learning_rate=1e-4 if args.lr is None else args.lr,
            weight_decay=0.0 if args.weight_decay is None else args.weight_decay,
            max_grad_norm=(
                1.0 if args.max_grad_norm is None else args.max_grad_norm
            ),
            seed=seed,
            lora=lora_cfg,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        grpo_cfg = GRPOConfig(
            clip_eps=0.2 if args.clip_eps is None else args.clip_eps,
            kl_beta=0.0 if args.kl_beta is None else args.kl_beta,
            adv_std_floor=(
                0.0 if args.adv_std_floor is None else args.adv_std_floor
            ),
        )
        reward_cfg = RewardConfig(
            length_penalty_per_token=(
                0.0 if args.length_penalty is None else args.length_penalty
            ),
            execution_penalty_per_second=(
                0.0 if args.exec_penalty is None else args.exec_penalty
            ),
            execution_grace_seconds=(
                0.0 if args.exec_grace_seconds is None else args.exec_grace_seconds
            ),
            gate_efficiency_on_correct=args.gate_efficiency_on_correct,
        )
        online_cfg = OnlineGRPOConfig(
            iterations=1 if args.iterations is None else args.iterations,
            tasks_per_iter=args.tasks_per_iter,
            num_rollouts=4 if args.num_rollouts is None else args.num_rollouts,
            path="python_tool" if args.path is None else args.path,
            sampling=sampling,
            budgets=budgets,
            reward=reward_cfg,
            train=train_cfg,
            grpo=grpo_cfg,
            prompt_mode="neutral" if args.prompt_mode is None else args.prompt_mode,
            loop_breaker=args.loop_breaker,
            max_wall_hours=args.max_wall_hours,
        )
        from neural_compiler.bridge.protocol import _validate_allowed_languages

        allowed_langs = (
            ("python",)
            if args.languages is None
            else _validate_allowed_languages(
                tuple(part.strip() for part in args.languages.split(","))  # type: ignore[arg-type]
            )
        )
        with args.train_online_grpo.open(encoding="utf-8") as source:
            tasks = load_tasks(source)
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
        )
        constraint = _build_logit_constraint(
            tokenizer,
            allowed_languages=allowed_langs,
            constrain_tool_syntax=args.constrain_tool_syntax,
            constrain_dsl_grammar=args.constrain_dsl_grammar,
        )
        online_summary = run_online_grpo(
            tasks,
            tokenizer,
            model,
            online_cfg,
            policy=policy,
            allowed_languages=allowed_langs,
            logit_processor=constraint,
            init_lora_path=args.lora,
            output_path=args.output,
            rollout_log_path=args.rollout_log,
        )
        print(json.dumps(asdict(online_summary), allow_nan=False))
        return 0
    if args.merge_eval_shards is not None:
        from neural_compiler.eval import (
            CaseResult,
            load_case_results,
            load_tasks,
            matched_report,
            validate_references,
        )

        for dest, label in (
            (args.output, "--output"),
            (args.dump_transcripts, "--dump-transcripts"),
        ):
            if dest is None:
                continue
            if dest.exists() and dest.is_dir():
                raise ValueError(
                    f"{label} must be a file path, not a directory: {dest}"
                )
            if not dest.parent.is_dir():
                raise FileNotFoundError(
                    f"Output directory does not exist: {dest.parent}"
                )
        if (
            args.dump_transcripts is not None
            and args.dump_transcripts.resolve() == args.output.resolve()
        ):
            raise ValueError(
                "--dump-transcripts must be a distinct file path from --output"
            )
        with args.eval_tasks.open(encoding="utf-8") as source:
            tasks = load_tasks(source)
        by_key: dict[tuple[str, str], CaseResult] = {}
        for shard_path in args.merge_eval_shards:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Eval shard file not found: {shard_path}")
            with shard_path.open(encoding="utf-8") as shard_source:
                shard_cases = load_case_results(shard_source)
            for case in shard_cases:
                key = (case.case_id, case.path)
                if key in by_key:
                    raise ValueError(
                        f"Duplicate case result {case.case_id}/{case.path} across shards"
                    )
                by_key[key] = case
        paths_order = ("no_tool", "python_tool", "current_best")
        ordered_cases: list[CaseResult] = []
        for task in tasks:
            for eval_path in paths_order:
                key = (task.case_id, eval_path)
                if key not in by_key:
                    raise ValueError(
                        f"Missing case result for {task.case_id}/{eval_path} across shards"
                    )
                ordered_cases.append(by_key.pop(key))
        if by_key:
            extra_id, extra_path = next(iter(by_key))
            raise ValueError(
                f"Unexpected case result {extra_id}/{extra_path} not present in --eval-tasks"
            )
        merged_results = tuple(ordered_cases)
        validation = validate_references(tasks, merged_results)
        _write_case_results_atomic(args.output, merged_results)
        if args.merge_transcripts is not None and args.dump_transcripts is not None:
            task_order = {task.case_id: idx for idx, task in enumerate(tasks)}
            path_order = {name: idx for idx, name in enumerate(paths_order)}
            merged_transcripts: dict[tuple[str, str], dict[str, object]] = {}
            for t_path in args.merge_transcripts:
                if not t_path.is_file():
                    raise FileNotFoundError(
                        f"Transcript shard file not found: {t_path}"
                    )
                for entry in _read_transcript_entries(t_path):
                    cid = entry.get("case_id")
                    epath = entry.get("path")
                    if isinstance(cid, str) and isinstance(epath, str):
                        merged_transcripts[(cid, epath)] = entry
            ordered_transcripts = [
                merged_transcripts[key]
                for key in sorted(
                    merged_transcripts,
                    key=lambda item: (
                        task_order.get(item[0], len(task_order)),
                        path_order.get(item[1], len(path_order)),
                        item[0],
                        item[1],
                    ),
                )
            ]
            _write_transcripts_file_atomic(args.dump_transcripts, ordered_transcripts)
        report = matched_report(merged_results)
        report["reference_validation"] = validation
        print(json.dumps(report, allow_nan=False))
        return 0
    if args.merge_trajectories is not None:
        from neural_compiler.eval import (
            filter_sft_trajectories,
            load_tasks,
            load_trajectories,
            summarize_trajectory_languages,
        )

        if args.output.exists() and args.output.is_dir():
            raise ValueError(
                f"--output must be a file path, not a directory: {args.output}"
            )
        if not args.output.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {args.output.parent}"
            )
        all_records = []
        for shard_path in args.merge_trajectories:
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"Trajectory shard file not found: {shard_path}"
                )
            with shard_path.open(encoding="utf-8") as shard_source:
                all_records.extend(load_trajectories(shard_source))
        task_count: int | None = None
        if args.eval_tasks is not None:
            with args.eval_tasks.open(encoding="utf-8") as source:
                tasks = load_tasks(source)
            task_count = len(tasks)
            task_order = {task.case_id: idx for idx, task in enumerate(tasks)}
            for rec in all_records:
                if rec.case_id not in task_order:
                    raise ValueError(
                        f"Trajectory case_id {rec.case_id} is not present in --eval-tasks"
                    )
            all_records.sort(
                key=lambda rec: (task_order[rec.case_id], rec.path, rec.rollout_index)
            )
        merged_traj = (
            filter_sft_trajectories(
                all_records, top_k_per_case=args.top_k_per_case
            )
            if args.top_k_per_case is not None
            else tuple(all_records)
        )
        _write_trajectories_atomic(args.output, merged_traj)
        summary = {
            "output": str(args.output),
            "shards": len(args.merge_trajectories),
            "tasks": (
                task_count
                if task_count is not None
                else len({rec.case_id for rec in merged_traj})
            ),
            "saved": len(merged_traj),
            "correct": sum(1 for rec in merged_traj if rec.outcome == "correct"),
            "mean_reward": (
                sum(rec.reward for rec in merged_traj) / len(merged_traj)
                if merged_traj
                else 0.0
            ),
            "calls_by_language": summarize_trajectory_languages(merged_traj),
        }
        print(json.dumps(summary, allow_nan=False))
        return 0
    if args.eval_report or args.serving_report:
        from neural_compiler.eval import (
            ServingCaseResult,
            inspect_task_overlap,
            load_case_results,
            load_serving_results,
            load_tasks,
            matched_report,
            summarize_serving,
            validate_references,
            validate_serving_logits,
        )

        serving_results: tuple[ServingCaseResult, ...] | None = None
        report_path = args.eval_report or args.serving_report
        with report_path.open(encoding="utf-8") as source:
            if args.eval_report:
                results = load_case_results(source)
            else:
                serving_results = load_serving_results(
                    source, include_logits=args.check_serving_logits
                )
                results = tuple(row.case for row in serving_results)
        reference_checks: dict[str, int] | None = None
        task_overlap: dict[str, object] | None = None
        if args.eval_tasks is not None:
            with args.eval_tasks.open(encoding="utf-8") as source:
                tasks = load_tasks(source)
            reference_checks = validate_references(tasks, results)
            if args.eval_development_tasks is not None:
                with args.eval_development_tasks.open(encoding="utf-8") as source:
                    development = load_tasks(source)
                task_overlap = inspect_task_overlap(development, tasks)
        if serving_results is None:
            report = matched_report(results)
        else:
            logit_checks = (
                validate_serving_logits(serving_results)
                if args.check_serving_logits
                else None
            )
            report = summarize_serving(serving_results)
            if logit_checks is not None:
                report["logit_validation"] = logit_checks
        if reference_checks is not None:
            report["reference_validation"] = reference_checks
        if task_overlap is not None:
            report["task_overlap"] = task_overlap
        print(json.dumps(report, allow_nan=False))
        return 0
    if args.check_imports:
        from neural_compiler.bridge import evaluate_import_policy

        report = evaluate_import_policy(_read_program(args.check_imports))
        print(json.dumps(asdict(report)))
        return 0 if report.compliant else 1
    if args.run_dsl is not None:
        from neural_compiler.ir import DSLCompileError, compile_dsl_to_wat, run_dsl

        code = _read_program(args.run_dsl)
        if args.emit_wat:
            try:
                wat = compile_dsl_to_wat(code)
            except DSLCompileError as exc:
                print(json.dumps({"status": "compile_error", "stderr": str(exc)}))
                return 1
            print(wat, end="")
            return 0
        sandbox_kw = {"sandbox": args.sandbox} if args.sandbox != "bwrap" else {}
        result = run_dsl(
            code,
            timeout=args.timeout,
            **sandbox_kw,
            **({"fuel": args.wat_fuel} if args.wat_fuel is not None else {}),
        )
        print(json.dumps(asdict(result)))
        return 0 if result.status == "ok" else 1
    if args.run_python or args.run_c or args.run_asm or args.run_wat or args.run_hex:
        from neural_compiler.bridge import run_asm, run_c, run_hex, run_python, run_wat

        sandbox_kw = {"sandbox": args.sandbox} if args.sandbox != "bwrap" else {}
        if args.run_python:
            result = run_python(
                _read_program(args.run_python),
                timeout=args.timeout,
                **sandbox_kw,
            )
        elif args.run_c:
            result = run_c(
                _read_program(args.run_c),
                timeout=args.timeout,
                compiler=args.compiler,
                **sandbox_kw,
            )
        elif args.run_asm:
            result = run_asm(
                _read_program(args.run_asm),
                timeout=args.timeout,
                **sandbox_kw,
            )
        elif args.run_wat:
            result = run_wat(
                _read_program(args.run_wat),
                timeout=args.timeout,
                **sandbox_kw,
                **({"fuel": args.wat_fuel} if args.wat_fuel is not None else {}),
            )
        else:
            result = run_hex(
                _read_program(args.run_hex),
                timeout=args.timeout,
                **sandbox_kw,
                **(
                    {"max_insns": args.hex_max_insns}
                    if args.hex_max_insns is not None
                    else {}
                ),
            )
        print(json.dumps(asdict(result)))
        return 0 if result.status == "ok" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
