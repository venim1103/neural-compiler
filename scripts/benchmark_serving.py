"""Reproducible GPU/CPU serving comparison across hybrid continuation strategies.

Compares `live_pause_resume`, `prefix_cached_resubmission`, and
`full_reprefill_resubmission` on `Qwen/Qwen3.5-4B` (or any compatible local
causal LM + optional LoRA adapter) under identical tasks, prompts, checkers,
and token/wall-clock budgets, saving strict schema-v1 `serving_cases` evidence
replayable via `neural-compiler --serving-report`.

Safety defaults:
- Offline-by-default (`local_files_only=True`, `trust_remote_code=False`) unless
  `--allow-download` is explicitly passed.
- Use `--dry-run` to inspect resolved budgets, cohort metadata, and output paths
  without loading a model or running jailed execution.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

import neural_compiler
from neural_compiler.bridge import BridgePolicy, execute_program
from neural_compiler.eval import (
    ALL_SERVING_MODES,
    Budgets,
    ServingCaseResult,
    ServingMode,
    Task,
    dump_serving_results,
    dump_tasks,
    generate_matched_suite,
    load_local_causal_lm,
    load_tasks,
    make_device_synchronizer,
    resolve_family_selection,
    run_serving_comparison,
    summarize_serving,
    validate_references,
    validate_serving_logits,
)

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
    dtype: str,
    device_map: str | None,
    lora_path: Path | None,
    modes: Sequence[ServingMode],
    task_count: int,
    max_store_bytes: int,
    max_checkpoint_bytes: int,
    prompt_mode: str = "neutral",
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
    summary: dict[str, object] = report["serving_summary"]  # type: ignore[assignment]
    by_mode: dict[str, dict[str, object]] = summary["by_mode"]  # type: ignore[assignment]
    deltas: dict[str, dict[str, object]] = summary["paired_deltas"]  # type: ignore[assignment]
    logit_diag: dict[str, dict[str, object]] = report["logit_diagnostics"]  # type: ignore[assignment]

    gpu_label = env.get("gpu_name") or "cpu"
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
            lines.append(f"  {name}: mean_elapsed_delta={dt_str}, accuracy_delta={da_str}")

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

    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is set")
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

    modes = resolve_serving_modes(args.modes)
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
        dtype=args.dtype,
        device_map=device_map,
        lora_path=args.lora,
        modes=modes,
        task_count=len(tasks),
        max_store_bytes=max_store_bytes,
        max_checkpoint_bytes=max_checkpoint_bytes,
        prompt_mode=args.prompt_mode,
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
        }
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    if args.tasks_out is not None:
        with args.tasks_out.open("w", encoding="utf-8") as dest:
            dump_tasks(tasks, dest)

    tokenizer, model = load_local_causal_lm(
        args.model,
        device_map=device_map,
        dtype=args.dtype,
        local_files_only=not args.allow_download,
        lora_path=args.lora,
        merge_adapter=not args.no_merge_lora,
    )
    synchronize = make_device_synchronizer(model)

    def _python_exec(code: str, timeout: float = 20.0):
        return execute_program("python", code, policy, timeout=timeout)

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

    report: dict[str, object] = {
        "schema_version": 1,
        "environment": manifest,
        "serving_cases_path": str(args.output),
        "tasks_path": None
        if args.tasks_out is None
        else str(args.tasks_out),
        "omit_logits": args.omit_logits,
        "serving_summary": serving_summary,
        "logit_diagnostics": logit_diagnostics,
    }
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
