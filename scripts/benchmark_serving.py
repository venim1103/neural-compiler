"""Reproducible GPU/CPU serving comparison across hybrid continuation strategies.

Compares `live_pause_resume`, `prefix_cached_resubmission`, and
`full_reprefill_resubmission` on `Qwen/Qwen3.5-4B` (or any compatible local
causal LM + optional LoRA adapter) under identical tasks, prompts, checkers,
and token/wall-clock budgets, saving strict schema-v1 `serving_cases` evidence
replayable via `neural-compiler --serving-report`.

Optionally evaluates an OpenAI-compatible P5 `llama-server` endpoint
(`--llama-server-url` / `--llama-server-grammar`) either side-by-side against
the PyTorch modes or standalone (`--llama-server-only`, loading only the local
tokenizer) with `timings.prompt_ms` and prefix-cache telemetry.

Safety defaults:
- Offline-by-default (`local_files_only=True`, `trust_remote_code=False`) unless
  `--allow-download` is explicitly passed.
- Enforces Google Colab port-8081 safety on `--llama-server-url`.
- Use `--dry-run` to inspect resolved budgets, cohort metadata, and output paths
  without loading a model or running jailed execution.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

import neural_compiler
from neural_compiler.bridge import (
    BridgePolicy,
    LlamaServerClient,
    LlamaServerConfig,
    LlamaServerSession,
    execute_program,
    make_llama_server_session_factory,
    summarize_llama_server_timings,
)
from neural_compiler.eval import (
    ALL_SERVING_MODES,
    Budgets,
    CaseResult,
    EvaluationHarness,
    PromptMode,
    ServingCaseResult,
    ServingMode,
    Task,
    dump_case_results,
    dump_serving_results,
    dump_tasks,
    generate_matched_suite,
    load_local_causal_lm,
    load_local_tokenizer,
    load_tasks,
    make_device_synchronizer,
    resolve_family_selection,
    run_serving_comparison,
    summarize,
    summarize_serving,
    validate_references,
    validate_serving_logits,
)
from neural_compiler.ir import export_tool_call_gbnf, validate_gbnf_syntax

_MODE_ALIASES: dict[str, ServingMode] = {
    "live": "live_pause_resume",
    "live_pause_resume": "live_pause_resume",
    "prefix": "prefix_cached_resubmission",
    "prefix_cached_resubmission": "prefix_cached_resubmission",
    "full": "full_reprefill_resubmission",
    "full_reprefill": "full_reprefill_resubmission",
    "full_reprefill_resubmission": "full_reprefill_resubmission",
}


def resolve_serving_modes(selection: str) -> tuple[ServingMode, ...]:
    """Resolve `all` or a comma-separated list of serving mode names/aliases."""
    token = selection.strip()
    if not token:
        raise ValueError("modes selection must not be empty")
    if token == "all":
        return ALL_SERVING_MODES
    resolved: list[ServingMode] = []
    for raw in token.split(","):
        key = raw.strip()
        if not key:
            raise ValueError("modes selection must not contain empty entries")
        mode = _MODE_ALIASES.get(key)
        if mode is None:
            raise ValueError(
                f"Unknown serving mode {key!r}; expected one of: "
                f"{', '.join(ALL_SERVING_MODES)} (or aliases live, prefix, full)"
            )
        if mode in resolved:
            raise ValueError(f"Duplicate serving mode: {mode}")
        resolved.append(mode)
    return tuple(resolved)


def resolve_llama_server_grammar(
    spec: str | None,
    *,
    prompt_mode: str = "neutral",
) -> str | None:
    """Resolve `--llama-server-grammar` for `python_tool` serving benchmarks."""
    if spec is None:
        return None
    if spec in ("auto", "tool_call"):
        return export_tool_call_gbnf(
            allowed_languages=("python",),
            constrain_dsl=False,
            allow_plan_prefix=(prompt_mode == "router_plan"),
            allow_final_answer=True,
        )
    if spec == "dsl":
        raise ValueError(
            "--llama-server-grammar dsl is not supported for python_tool serving "
            "benchmarks (use auto, tool_call, or a .gbnf file)"
        )
    grammar_path = Path(spec)
    if not grammar_path.is_file():
        raise FileNotFoundError(
            f"--llama-server-grammar file not found: {grammar_path}"
        )
    custom_grammar = grammar_path.read_text(encoding="utf-8")
    validate_gbnf_syntax(custom_grammar)
    return custom_grammar


def run_llama_server_serving(
    tasks: Sequence[Task],
    tokenizer: object,
    client: LlamaServerClient,
    *,
    budgets: Budgets,
    executor: Callable[[str, float], object],
    grammar: str | None = None,
    prompt_mode: PromptMode = "neutral",
    warmup_cases: int = 0,
) -> tuple[tuple[CaseResult, ...], dict[str, LlamaServerSession | None]]:
    """Run untimed warmup + timed `python_tool` serving sweep via `llama-server`."""
    noop_sync = lambda: None  # noqa: E731
    warmup_count = min(warmup_cases, len(tasks))
    if warmup_count > 0:
        warmup_factory = make_llama_server_session_factory(
            client,
            tokenizer,  # type: ignore[arg-type]
            grammar=grammar,
            stop_sequences=("</tool_call>",),
        )
        warmup_harness = EvaluationHarness(
            tokenizer,  # type: ignore[arg-type]
            warmup_factory,
            noop_sync,
            budgets=budgets,
            executor=executor,  # type: ignore[arg-type]
            prompt_mode=prompt_mode,
        )
        for task in tasks[:warmup_count]:
            warmup_harness.run(task, "python_tool")

    cases: list[CaseResult] = []
    sessions_by_case: dict[str, LlamaServerSession | None] = {}
    for task in tasks:
        active_session: LlamaServerSession | None = None

        def _capture_session(session: LlamaServerSession) -> None:
            nonlocal active_session
            active_session = session

        factory = make_llama_server_session_factory(
            client,
            tokenizer,  # type: ignore[arg-type]
            grammar=grammar,
            stop_sequences=("</tool_call>",),
            on_session=_capture_session,
        )
        harness = EvaluationHarness(
            tokenizer,  # type: ignore[arg-type]
            factory,
            noop_sync,
            budgets=budgets,
            executor=executor,  # type: ignore[arg-type]
            prompt_mode=prompt_mode,
        )
        cases.append(harness.run(task, "python_tool"))
        sessions_by_case[task.case_id] = active_session
    return tuple(cases), sessions_by_case


def _compare_llama_vs_pytorch(
    llama_cases: Sequence[CaseResult],
    llama_sessions: Mapping[str, LlamaServerSession | None],
    pytorch_results: Sequence[ServingCaseResult],
    modes: Sequence[ServingMode],
) -> dict[str, dict[str, object]]:
    """Compute matched paired deltas comparing `llama-server` against each PyTorch mode."""
    llama_by_id = {row.case_id: row for row in llama_cases}
    pt_by_mode: dict[ServingMode, dict[str, ServingCaseResult]] = {
        mode: {} for mode in modes
    }
    for row in pytorch_results:
        if row.mode in pt_by_mode:
            pt_by_mode[row.mode][row.case.case_id] = row

    paired_deltas: dict[str, dict[str, object]] = {}
    for mode in modes:
        pt_rows = pt_by_mode[mode]
        shared_ids = sorted(set(llama_by_id) & set(pt_rows))
        if not shared_ids:
            continue
        n = len(shared_ids)
        both = target_only = baseline_only = neither = 0
        time_deltas: list[float] = []
        pt_total = 0.0
        llama_total = 0.0
        token_matches = 0
        for case_id in shared_ids:
            llama_case = llama_by_id[case_id]
            pt_row = pt_rows[case_id]
            t_ok = llama_case.outcome == "correct"
            b_ok = pt_row.case.outcome == "correct"
            if t_ok and b_ok:
                both += 1
            elif t_ok:
                target_only += 1
            elif b_ok:
                baseline_only += 1
            else:
                neither += 1
            time_deltas.append(llama_case.elapsed_seconds - pt_row.case.elapsed_seconds)
            pt_total += pt_row.case.elapsed_seconds
            llama_total += llama_case.elapsed_seconds
            session = llama_sessions.get(case_id)
            if session is not None and session.tokens == pt_row.final_tokens:
                token_matches += 1
        paired_deltas[f"llama_server_vs_{mode}"] = {
            "pairs": n,
            "accuracy_delta": (target_only - baseline_only) / n,
            "both_correct": both,
            "target_only_correct": target_only,
            "baseline_only_correct": baseline_only,
            "neither_correct": neither,
            "elapsed_delta_mean_seconds": sum(time_deltas) / n,
            "elapsed_delta_p50_seconds": statistics.median(time_deltas),
            "pytorch_elapsed_seconds": pt_total,
            "llama_server_elapsed_seconds": llama_total,
            "speedup_ratio": (pt_total / llama_total) if llama_total > 0.0 else None,
            "exact_token_history_matches": token_matches,
        }
    return paired_deltas


def _preflight_output_file(path: Path | None, flag: str) -> None:
    if path is None:
        return
    if path.exists() and path.is_dir():
        raise ValueError(f"{flag} must be a file path, not a directory: {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")


def _collect_environment_manifest(
    *,
    model_ref: str,
    dtype: str | None,
    device_map: str | None,
    lora_path: Path | None,
    modes: Sequence[ServingMode],
    task_count: int,
    max_store_bytes: int,
    max_checkpoint_bytes: int,
    prompt_mode: str = "neutral",
    llama_server_url: str | None = None,
    llama_server_grammar: str | None = None,
    llama_server_only: bool = False,
) -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[1]
    git_sha: str | None = None
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = None

    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_vram_gb = round(props.total_memory / (1024**3), 2)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "neural_compiler_version": neural_compiler.__version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count()
        if torch.cuda.is_available()
        else 0,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "model": model_ref,
        "dtype": dtype,
        "device_map": device_map,
        "lora": None if lora_path is None else str(lora_path),
        "modes": list(modes),
        "tasks": task_count,
        "max_store_bytes": max_store_bytes,
        "max_checkpoint_bytes": max_checkpoint_bytes,
        "prompt_mode": prompt_mode,
        "llama_server_url": llama_server_url,
        "llama_server_grammar": llama_server_grammar,
        "llama_server_only": llama_server_only,
    }


def compute_logit_diagnostics(
    results: Sequence[ServingCaseResult],
) -> dict[str, object]:
    """Summarize token-history parity and max abs logit drift across serving modes.

    Unlike `validate_serving_logits`, this never raises on reduced-precision GPU
    drift (e.g. bf16 matmul non-associativity) so GPU runs always report exact
    observed numerical divergence alongside latency.
    """
    by_case: dict[str, dict[ServingMode, ServingCaseResult]] = {}
    for row in results:
        by_case.setdefault(row.case.case_id, {})[row.mode] = row

    pair_stats: dict[str, dict[str, object]] = {}
    for pair_name, left_mode, right_mode in (
        (
            "live_vs_full_reprefill",
            "live_pause_resume",
            "full_reprefill_resubmission",
        ),
        (
            "prefix_vs_full_reprefill",
            "prefix_cached_resubmission",
            "full_reprefill_resubmission",
        ),
        (
            "prefix_vs_live",
            "prefix_cached_resubmission",
            "live_pause_resume",
        ),
    ):
        compared = 0
        exact_token_matches = 0
        exact_logit_matches = 0
        max_abs_diffs: list[float] = []
        for rows in by_case.values():
            if left_mode not in rows or right_mode not in rows:
                continue
            a, b = rows[left_mode], rows[right_mode]
            compared += 1
            if a.final_tokens == b.final_tokens:
                exact_token_matches += 1
            if (
                a.final_logits is not None
                and b.final_logits is not None
                and a.final_logits.shape == b.final_logits.shape
                and a.final_tokens == b.final_tokens
                and a.logit_prefix_tokens == b.logit_prefix_tokens
            ):
                if torch.equal(a.final_logits, b.final_logits):
                    exact_logit_matches += 1
                diff = float(
                    (a.final_logits.double() - b.final_logits.double())
                    .abs()
                    .max()
                    .item()
                )
                if math.isfinite(diff):
                    max_abs_diffs.append(diff)
        if compared > 0:
            pair_stats[pair_name] = {
                "compared_cases": compared,
                "exact_token_history_matches": exact_token_matches,
                "exact_logit_tensor_matches": exact_logit_matches,
                "max_abs_logit_diff": max(max_abs_diffs) if max_abs_diffs else None,
            }
    return pair_stats


def format_serving_table(report: dict[str, object]) -> str:
    """Render a compact ASCII comparison table from a serving benchmark report."""
    env: dict[str, object] = report["environment"]  # type: ignore[assignment]
    summary = report.get("serving_summary")
    logit_diag: dict[str, dict[str, object]] = report.get("logit_diagnostics", {})  # type: ignore[assignment]
    llama_report = report.get("llama_server")

    gpu_label = env.get("gpu_name") or "cpu"
    if isinstance(summary, dict):
        by_mode: dict[str, dict[str, object]] = summary["by_mode"]  # type: ignore[assignment]
        deltas: dict[str, dict[str, object]] = summary["paired_deltas"]  # type: ignore[assignment]
        lines = [
            f"Model: {env['model']} | Dtype: {env['dtype']} | Device: {env['device_map'] or 'cpu'} ({gpu_label})",
            f"Paired cases: {summary['paired_cases']} | Output: {report['serving_cases_path']}",
            "",
            "=== Serving Strategy Comparison ===",
            (
                "mode".ljust(30)
                + "acc".rjust(9)
                + "total_s".rjust(10)
                + "s/corr".rjust(10)
                + "prefill".rjust(10)
                + "gen".rjust(8)
                + "ckpt_MB".rjust(10)
                + "hit/miss".rjust(10)
            ),
        ]
        for mode, stats in by_mode.items():
            acc = f"{stats['correct']}/{stats['cases']}"
            total_s = f"{float(stats['elapsed_seconds']):.2f}"
            spc_val = stats.get("seconds_per_correct")
            spc = "n/a" if spc_val is None else f"{float(spc_val):.2f}"
            prefill = str(stats["prefill_tokens"])
            gen = str(stats["generated_tokens"])
            ckpt_mb = f"{float(stats['checkpoint_bytes_peak']) / (1024 * 1024):.2f}"
            hit_miss = f"{stats['cache_hits']}/{stats['cache_misses']}"
            lines.append(
                mode.ljust(30)
                + acc.rjust(9)
                + total_s.rjust(10)
                + spc.rjust(10)
                + prefill.rjust(10)
                + gen.rjust(8)
                + ckpt_mb.rjust(10)
                + hit_miss.rjust(10)
            )

        if deltas:
            lines.extend(["", "=== Paired Deltas (Elapsed Time & Accuracy) ==="])
            for name, delta in deltas.items():
                dt = delta.get("elapsed_delta_mean_seconds")
                da = delta.get("accuracy_delta")
                dt_str = "n/a" if dt is None else f"{float(dt):+.4f}s"
                da_str = "n/a" if da is None else f"{float(da):+.4f}"
                lines.append(
                    f"  {name}: mean_elapsed_delta={dt_str}, accuracy_delta={da_str}"
                )

        if logit_diag:
            lines.extend(["", "=== Boundary Token & Logit Agreement ==="])
            for name, diag in logit_diag.items():
                max_diff = diag.get("max_abs_logit_diff")
                diff_str = "n/a" if max_diff is None else f"{float(max_diff):.3e}"
                lines.append(
                    f"  {name}: token_match={diag['exact_token_history_matches']}/{diag['compared_cases']}, "
                    f"exact_logits={diag['exact_logit_tensor_matches']}/{diag['compared_cases']}, "
                    f"max_abs_diff={diff_str}"
                )
    else:
        lines = [
            f"Model: {env['model']} | Backend: llama-server ({env.get('llama_server_url')})",
            f"Tasks: {env['tasks']} | Grammar: {env.get('llama_server_grammar') or 'none'}",
        ]

    if isinstance(llama_report, dict):
        ls_summary: dict[str, object] = llama_report["summary"]  # type: ignore[assignment]
        ls_timings: dict[str, object] = llama_report["timings"]  # type: ignore[assignment]
        ls_acc = f"{ls_summary['correct']}/{ls_summary['cases']}"
        ls_total_s = f"{float(ls_summary['elapsed_seconds']):.2f}"
        ls_spc_val = ls_summary.get("seconds_per_correct")
        ls_spc = "n/a" if ls_spc_val is None else f"{float(ls_spc_val):.2f}"
        total_prompt_ms = ls_timings.get("total_prompt_ms")
        median_prompt_ms = ls_timings.get("median_prompt_ms")
        total_pred_ms = ls_timings.get("total_predicted_ms")
        prompt_ms_str = (
            "n/a" if total_prompt_ms is None else f"{float(total_prompt_ms):.1f}ms"
        )
        median_prompt_str = (
            "n/a" if median_prompt_ms is None else f"{float(median_prompt_ms):.1f}ms"
        )
        pred_ms_str = (
            "n/a" if total_pred_ms is None else f"{float(total_pred_ms):.1f}ms"
        )
        prompt_n = ls_timings.get("total_prompt_n")
        cache_n = ls_timings.get("total_cache_n")
        lines.extend(
            [
                "",
                "=== P5 llama-server Serving Telemetry ===",
                (
                    f"  url={llama_report['url']} | grammar={llama_report.get('grammar_spec') or 'none'} | "
                    f"acc={ls_acc} | total_s={ls_total_s} | s/corr={ls_spc} | "
                    f"gen={ls_summary['generated_tokens']}"
                ),
                (
                    f"  turns={ls_timings['turns']} | prompt_ms={prompt_ms_str} "
                    f"(median={median_prompt_str}, samples={ls_timings['prompt_ms_samples']}) | "
                    f"predicted_ms={pred_ms_str} | wall_ms={float(ls_timings['total_wall_ms']):.1f}ms"
                ),
                (
                    f"  prompt_n={'n/a' if prompt_n is None else prompt_n} | "
                    f"cache_n={'n/a' if cache_n is None else cache_n} | "
                    f"cache_hit_turns={ls_timings['cache_hit_turns']}/{ls_timings['turns']}"
                ),
            ]
        )
        paired_vs_pt = llama_report.get("paired_vs_pytorch")
        if isinstance(paired_vs_pt, dict) and paired_vs_pt:
            lines.extend(["", "=== Paired Deltas (llama-server vs. PyTorch) ==="])
            for name, delta in paired_vs_pt.items():
                dt = delta.get("elapsed_delta_mean_seconds")
                da = delta.get("accuracy_delta")
                sp = delta.get("speedup_ratio")
                dt_str = "n/a" if dt is None else f"{float(dt):+.4f}s"
                da_str = "n/a" if da is None else f"{float(da):+.4f}"
                sp_str = "n/a" if sp is None else f"{float(sp):.2f}x"
                lines.append(
                    f"  {name}: mean_elapsed_delta={dt_str}, speedup={sp_str}, "
                    f"accuracy_delta={da_str}, "
                    f"token_match={delta['exact_token_history_matches']}/{delta['pairs']}"
                )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark_serving",
        description=(
            "Reproducible GPU/CPU serving comparison across live_pause_resume, "
            "prefix_cached_resubmission, and full_reprefill_resubmission with "
            "schema-v1 serving_cases output."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3.5-4B",
        help="Local path or HuggingFace model ID (default: Qwen/Qwen3.5-4B)",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Model load dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="cuda",
        help="HuggingFace device_map (e.g. `cuda`, `auto`, or `cpu`; default: cuda)",
    )
    parser.add_argument(
        "--lora",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional LoRA safetensors adapter to load before comparison",
    )
    parser.add_argument(
        "--no-merge-lora",
        action="store_true",
        help="Keep LoRA adapters unmerged during serving comparison",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow HuggingFace Hub download (default: local cache only)",
    )
    parser.add_argument(
        "--llama-server-url",
        type=str,
        default=None,
        metavar="URL",
        help="Optional OpenAI-compatible llama-server base URL (e.g. `http://127.0.0.1:8081`; enforces Colab port 8081 safety)",
    )
    parser.add_argument(
        "--llama-server-grammar",
        type=str,
        default=None,
        metavar="SPEC",
        help="Optional GBNF grammar for llama-server (`auto`, `tool_call`, or path to a `.gbnf` file; requires --llama-server-url)",
    )
    parser.add_argument(
        "--llama-server-only",
        action="store_true",
        help="Benchmark llama-server standalone without loading PyTorch model weights (requires --llama-server-url)",
    )
    parser.add_argument(
        "--llama-cases-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional path to save schema-v1 cases JSON from the llama-server benchmark leg",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=None,
        metavar="FILE",
        help="Existing schema-v1 tasks JSON file (default: generate synthetic cohort)",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="held_out",
        help="Family preset (`core`, `held_out`, `all`) or comma list when --tasks is omitted (default: held_out)",
    )
    parser.add_argument(
        "--per-family",
        type=int,
        default=2,
        metavar="COUNT",
        help="Tasks per family when generating a synthetic cohort (default: 2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Deterministic generator seed when --tasks is omitted (default: 1)",
    )
    parser.add_argument(
        "--tasks-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional path to save the schema-v1 tasks JSON used for this run",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="all",
        help="Comma list of serving modes (`live`, `prefix`, `full`, or full names; default: all)",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("neutral", "compiler", "router", "router_plan"),
        default="neutral",
        help="System prompt style (`neutral`, `compiler`, `router`, or `router_plan`; default: neutral)",
    )
    parser.add_argument(
        "--max-store-mb",
        type=int,
        default=1024,
        metavar="MB",
        help="Per-case CheckpointStore byte budget in MiB (default: 1024)",
    )
    parser.add_argument(
        "--max-checkpoint-mb",
        type=int,
        default=256,
        metavar="MB",
        help="Per-snapshot checkpoint byte budget in MiB (default: 256)",
    )
    parser.add_argument(
        "--max-store-entries",
        type=int,
        default=32,
        metavar="COUNT",
        help="Per-case CheckpointStore entry limit (default: 32)",
    )
    parser.add_argument(
        "--max-generated-tokens",
        type=int,
        default=1024,
        metavar="COUNT",
        help="Per-case/turn generated token budget (default: 1024)",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=5,
        metavar="COUNT",
        help="Maximum serial tool calls per case (default: 5)",
    )
    parser.add_argument(
        "--wall-seconds",
        type=float,
        default=120.0,
        metavar="SEC",
        help="Per-case wall-clock budget in seconds (default: 120.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        metavar="SEC",
        help="Per-tool jailed execution timeout in seconds (default: 20.0)",
    )
    parser.add_argument(
        "--sandbox",
        choices=("bwrap", "container"),
        default="bwrap",
        help="Sandbox backend: `bwrap` (strict default) or opt-in `container`",
    )
    parser.add_argument(
        "--warmup-cases",
        type=int,
        default=1,
        metavar="COUNT",
        help="Number of untimed warmup tasks before the timed sweep (default: 1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Destination path for schema-v1 serving_cases JSON (required unless --dry-run)",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional JSON path for environment manifest, serving summary, and logit diagnostics",
    )
    parser.add_argument(
        "--omit-logits",
        action="store_true",
        help="Omit final_logits tensors from saved serving_cases JSON to reduce disk size on 4B models",
    )
    parser.add_argument(
        "--check-logits",
        action="store_true",
        help="Enforce strict validate_serving_logits() (exact live/prefix & float64 1e-6/1e-5 vs full reprefill)",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout output format: `table` or `json` (default: table)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print resolved plan without loading a model",
    )
    args = parser.parse_args(argv)

    if args.llama_server_grammar is not None and args.llama_server_url is None:
        parser.error("--llama-server-grammar requires --llama-server-url")
    if args.llama_server_only and args.llama_server_url is None:
        parser.error("--llama-server-only requires --llama-server-url")
    if args.llama_cases_out is not None and args.llama_server_url is None:
        parser.error("--llama-cases-out requires --llama-server-url")
    if args.llama_server_only:
        if args.output is not None:
            parser.error(
                "--output writes PyTorch serving_cases and cannot be combined with "
                "--llama-server-only (use --llama-cases-out and/or --summary-out)"
            )
        if args.check_logits:
            parser.error("--check-logits cannot be combined with --llama-server-only")
        if args.omit_logits:
            parser.error("--omit-logits cannot be combined with --llama-server-only")
        if args.lora is not None:
            parser.error("--lora cannot be combined with --llama-server-only")
        if args.no_merge_lora:
            parser.error("--no-merge-lora cannot be combined with --llama-server-only")
    if not args.dry_run and not args.llama_server_only and args.output is None:
        parser.error("--output is required unless --dry-run or --llama-server-only is set")
    if args.omit_logits and args.check_logits:
        parser.error("--omit-logits cannot be combined with --check-logits")
    if args.no_merge_lora and args.lora is None:
        parser.error("--no-merge-lora requires --lora")
    if args.max_store_mb <= 0:
        parser.error("--max-store-mb must be a positive integer")
    if args.max_checkpoint_mb <= 0:
        parser.error("--max-checkpoint-mb must be a positive integer")
    if args.max_store_entries <= 0:
        parser.error("--max-store-entries must be a positive integer")
    if args.warmup_cases < 0:
        parser.error("--warmup-cases must be a nonnegative integer")

    modes: tuple[ServingMode, ...] = (
        () if args.llama_server_only else resolve_serving_modes(args.modes)
    )
    llama_client: LlamaServerClient | None = None
    llama_grammar: str | None = None
    if args.llama_server_url is not None:
        llama_client = LlamaServerClient(
            LlamaServerConfig(
                base_url=args.llama_server_url,
                model=args.model,
            )
        )
        llama_grammar = resolve_llama_server_grammar(
            args.llama_server_grammar,
            prompt_mode=args.prompt_mode,
        )
    budgets = Budgets(
        generated_tokens=args.max_generated_tokens,
        turn_tokens=args.max_generated_tokens,
        calls=args.max_calls,
        wall_seconds=args.wall_seconds,
        execution_seconds=args.timeout,
    )
    policy = BridgePolicy(timeout=args.timeout, sandbox=args.sandbox)
    max_store_bytes = args.max_store_mb * 1024 * 1024
    max_checkpoint_bytes = args.max_checkpoint_mb * 1024 * 1024

    if not args.dry_run:
        _preflight_output_file(args.output, "--output")
        _preflight_output_file(args.tasks_out, "--tasks-out")
        _preflight_output_file(args.summary_out, "--summary-out")
        _preflight_output_file(args.llama_cases_out, "--llama-cases-out")

    tasks: tuple[Task, ...]
    if args.tasks is not None:
        with args.tasks.open(encoding="utf-8") as source:
            tasks = load_tasks(source)
    else:
        selected_families = resolve_family_selection(args.families)
        tasks = generate_matched_suite(
            families=selected_families,
            per_family=args.per_family,
            seed=args.seed,
        )

    device_map = None if args.device_map == "cpu" else args.device_map
    manifest = _collect_environment_manifest(
        model_ref=args.model,
        dtype=None if args.llama_server_only else args.dtype,
        device_map=None if args.llama_server_only else device_map,
        lora_path=None if args.llama_server_only else args.lora,
        modes=modes,
        task_count=len(tasks),
        max_store_bytes=max_store_bytes,
        max_checkpoint_bytes=max_checkpoint_bytes,
        prompt_mode=args.prompt_mode,
        llama_server_url=(
            None if llama_client is None else llama_client.config.base_url
        ),
        llama_server_grammar=args.llama_server_grammar,
        llama_server_only=args.llama_server_only,
    )

    if args.dry_run:
        plan = {
            "dry_run": True,
            "environment": manifest,
            "budgets": {
                "generated_tokens": budgets.generated_tokens,
                "turn_tokens": budgets.turn_tokens,
                "calls": budgets.calls,
                "wall_seconds": budgets.wall_seconds,
                "execution_seconds": budgets.execution_seconds,
            },
            "omit_logits": args.omit_logits,
            "check_logits": args.check_logits,
            "warmup_cases": min(args.warmup_cases, len(tasks)),
            "output": None if args.output is None else str(args.output),
            "tasks_out": None if args.tasks_out is None else str(args.tasks_out),
            "summary_out": None if args.summary_out is None else str(args.summary_out),
            "llama_cases_out": (
                None if args.llama_cases_out is None else str(args.llama_cases_out)
            ),
        }
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    if args.tasks_out is not None:
        with args.tasks_out.open("w", encoding="utf-8") as dest:
            dump_tasks(tasks, dest)

    def _python_exec(code: str, timeout: float = 20.0):
        return execute_program("python", code, policy, timeout=timeout)

    results: tuple[ServingCaseResult, ...] = ()
    logit_diagnostics: dict[str, object] = {}
    serving_summary: dict[str, object] | None = None

    if args.llama_server_only:
        tokenizer = load_local_tokenizer(
            args.model,
            local_files_only=not args.allow_download,
        )
    else:
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=device_map,
            dtype=args.dtype,
            local_files_only=not args.allow_download,
            lora_path=args.lora,
            merge_adapter=not args.no_merge_lora,
        )
        synchronize = make_device_synchronizer(model)

        warmup_count = min(args.warmup_cases, len(tasks))
        if warmup_count > 0:
            run_serving_comparison(
                tasks[:warmup_count],
                tokenizer,
                model,
                synchronize,
                path="python_tool",
                budgets=budgets,
                executor=_python_exec,
                modes=(modes[0],),
                max_store_bytes=max_store_bytes,
                max_store_entries=args.max_store_entries,
                max_checkpoint_bytes=max_checkpoint_bytes,
                prompt_mode=args.prompt_mode,
            )

        results = run_serving_comparison(
            tasks,
            tokenizer,
            model,
            synchronize,
            path="python_tool",
            budgets=budgets,
            executor=_python_exec,
            modes=modes,
            max_store_bytes=max_store_bytes,
            max_store_entries=args.max_store_entries,
            max_checkpoint_bytes=max_checkpoint_bytes,
            prompt_mode=args.prompt_mode,
        )

        logit_diagnostics = compute_logit_diagnostics(results)
        logit_validation: dict[str, object] | None = None
        if args.check_logits:
            logit_validation = validate_serving_logits(results)

        to_save: tuple[ServingCaseResult, ...] = (
            tuple(replace(row, final_logits=None) for row in results)
            if args.omit_logits
            else results
        )
        assert args.output is not None
        with args.output.open("w", encoding="utf-8") as dest:
            dump_serving_results(to_save, dest)

        serving_summary = summarize_serving(to_save)
        serving_summary["reference_validation"] = validate_references(
            tasks, tuple(row.case for row in to_save)
        )
        if logit_validation is not None:
            serving_summary["logit_validation"] = logit_validation

    llama_report: dict[str, object] | None = None
    if llama_client is not None:
        llama_cases, llama_sessions = run_llama_server_serving(
            tasks,
            tokenizer,
            llama_client,
            budgets=budgets,
            executor=_python_exec,
            grammar=llama_grammar,
            prompt_mode=args.prompt_mode,
            warmup_cases=args.warmup_cases,
        )
        if args.llama_cases_out is not None:
            with args.llama_cases_out.open("w", encoding="utf-8") as dest:
                dump_case_results(llama_cases, dest)
        all_timings = [
            timing
            for session in llama_sessions.values()
            if session is not None
            for timing in session.turn_timings
        ]
        by_family_cases: dict[str, list[CaseResult]] = {}
        for row in llama_cases:
            by_family_cases.setdefault(row.family, []).append(row)
        llama_report = {
            "url": llama_client.config.base_url,
            "grammar_spec": args.llama_server_grammar,
            "cases_path": (
                None if args.llama_cases_out is None else str(args.llama_cases_out)
            ),
            "summary": summarize(llama_cases),
            "by_family": {
                family: summarize(family_rows)
                for family, family_rows in sorted(by_family_cases.items())
            },
            "timings": summarize_llama_server_timings(all_timings),
            "reference_validation": validate_references(tasks, llama_cases),
            "paired_vs_pytorch": (
                _compare_llama_vs_pytorch(llama_cases, llama_sessions, results, modes)
                if results
                else {}
            ),
        }

    report: dict[str, object] = {
        "schema_version": 1,
        "environment": manifest,
        "serving_cases_path": None if args.output is None else str(args.output),
        "tasks_path": None if args.tasks_out is None else str(args.tasks_out),
        "omit_logits": args.omit_logits,
        "serving_summary": serving_summary,
        "logit_diagnostics": logit_diagnostics,
    }
    if llama_report is not None:
        report["llama_server"] = llama_report
    if args.summary_out is not None:
        with args.summary_out.open("w", encoding="utf-8") as dest:
            json.dump(report, dest, indent=2, allow_nan=False)
            dest.write("\n")

    if args.format == "json":
        print(json.dumps(report, allow_nan=False))
    else:
        print(format_serving_table(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
