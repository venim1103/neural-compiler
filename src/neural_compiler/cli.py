"""Command-line entry point for neural-compiler."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from neural_compiler import __version__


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
        "--wat-fuel",
        type=int,
        metavar="COUNT",
        help="Override the API fuel limit for --run-wat",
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
        help="Family preset (`core`, `held_out`, `all`) or comma list for --export-tasks",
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
        "--current-best-lang",
        choices=("python", "c", "asm", "wat", "hex"),
        default=None,
        help="Execution language for the `current_best` path in --run-eval (default: python)",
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
        "--sft-only",
        action="store_true",
        help="Filter saved rollouts with filter_sft_trajectories in --collect-trajectories",
    )
    parser.add_argument(
        "--require-tool-call",
        action="store_true",
        help="Require at least one tool call when filtering with --sft-only",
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
    args = parser.parse_args(argv)
    if args.eval_tasks is not None and not (args.eval_report or args.serving_report):
        parser.error("--eval-tasks requires --eval-report or --serving-report")
    if args.check_serving_logits and args.serving_report is None:
        parser.error("--check-serving-logits requires --serving-report")
    if args.eval_development_tasks is not None and args.eval_tasks is None:
        parser.error("--eval-development-tasks requires --eval-tasks")
    for flag, value in (
        ("--families", args.families),
        ("--per-family", args.per_family),
        ("--check-overlap", args.check_overlap),
    ):
        if value is not None and args.export_tasks is None:
            parser.error(f"{flag} requires --export-tasks")
    if args.seed is not None and not (args.export_tasks or args.collect_trajectories):
        parser.error("--seed requires --export-tasks or --collect-trajectories")
    for flag, value in (
        ("--model", args.model),
        ("--output", args.output),
        ("--dtype", args.dtype),
        ("--device-map", args.device_map),
        ("--max-generated-tokens", args.max_generated_tokens),
        ("--max-calls", args.max_calls),
        ("--wall-seconds", args.wall_seconds),
    ):
        if value is not None and not (args.run_eval or args.collect_trajectories):
            parser.error(f"{flag} requires --run-eval or --collect-trajectories")
    if args.current_best_lang is not None and args.run_eval is None:
        parser.error("--current-best-lang requires --run-eval")
    if args.allow_download and not (args.run_eval or args.collect_trajectories):
        parser.error("--allow-download requires --run-eval or --collect-trajectories")
    for flag, value in (
        ("--num-rollouts", args.num_rollouts),
        ("--temperature", args.temperature),
        ("--top-p", args.top_p),
        ("--top-k", args.top_k),
        ("--path", args.path),
    ):
        if value is not None and args.collect_trajectories is None:
            parser.error(f"{flag} requires --collect-trajectories")
    if args.sft_only and args.collect_trajectories is None:
        parser.error("--sft-only requires --collect-trajectories")
    if args.require_tool_call and not args.sft_only:
        parser.error("--require-tool-call requires --sft-only")
    if args.run_eval is not None:
        if args.model is None:
            parser.error("--run-eval requires --model")
        if args.output is None:
            parser.error("--run-eval requires --output")
    if args.collect_trajectories is not None:
        if args.model is None:
            parser.error("--collect-trajectories requires --model")
        if args.output is None:
            parser.error("--collect-trajectories requires --output")
    for flag, limit, source, language in (
        ("--wat-fuel", args.wat_fuel, args.run_wat, "wat"),
        ("--hex-max-insns", args.hex_max_insns, args.run_hex, "hex"),
    ):
        if limit is not None:
            if source is None:
                parser.error(f"{flag} requires --run-{language}")
            from neural_compiler.bridge.native import _validate_runtime_budget

            _validate_runtime_budget(language, limit, flag)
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
    if args.run_eval is not None:
        from neural_compiler.bridge import BridgePolicy
        from neural_compiler.eval import (
            Budgets,
            dump_case_results,
            load_local_causal_lm,
            load_tasks,
            matched_report,
            run_matched_model,
            validate_references,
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
        policy = BridgePolicy(timeout=args.timeout, c_compiler=args.compiler)
        if args.output.exists() and args.output.is_dir():
            raise ValueError(
                f"--output must be a file path, not a directory: {args.output}"
            )
        if not args.output.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {args.output.parent}"
            )
        with args.run_eval.open(encoding="utf-8") as source:
            tasks = load_tasks(source)
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
        )
        results = run_matched_model(
            tasks,
            tokenizer,
            model,
            budgets=budgets,
            python_policy=policy,
            current_best_language=(
                "python"
                if args.current_best_lang is None
                else args.current_best_lang
            ),
        )
        with args.output.open("w", encoding="utf-8") as destination:
            dump_case_results(results, destination)
        report = matched_report(results)
        report["reference_validation"] = validate_references(tasks, results)
        print(json.dumps(report, allow_nan=False))
        return 0
    if args.collect_trajectories is not None:
        from neural_compiler.bridge import BridgePolicy, SamplingConfig
        from neural_compiler.eval import (
            Budgets,
            collect_trajectories,
            dump_trajectories,
            filter_sft_trajectories,
            load_local_causal_lm,
            load_tasks,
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
        policy = BridgePolicy(timeout=args.timeout, c_compiler=args.compiler)
        sampling = SamplingConfig(
            temperature=0.0 if args.temperature is None else args.temperature,
            top_p=1.0 if args.top_p is None else args.top_p,
            top_k=args.top_k,
            seed=args.seed,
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
            tasks = load_tasks(source)
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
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
        )
        saved = (
            filter_sft_trajectories(
                records, require_tool_call=args.require_tool_call
            )
            if args.sft_only
            else records
        )
        with args.output.open("w", encoding="utf-8") as destination:
            dump_trajectories(saved, destination)
        summary = {
            "output": str(args.output),
            "tasks": len(tasks),
            "collected": len(records),
            "saved": len(saved),
            "correct": sum(1 for r in records if r.outcome == "correct"),
            "mean_reward": (
                sum(r.reward for r in records) / len(records) if records else 0.0
            ),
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
    if args.run_python or args.run_c or args.run_asm or args.run_wat or args.run_hex:
        from neural_compiler.bridge import run_asm, run_c, run_hex, run_python, run_wat

        if args.run_python:
            result = run_python(_read_program(args.run_python), timeout=args.timeout)
        elif args.run_c:
            result = run_c(
                _read_program(args.run_c),
                timeout=args.timeout,
                compiler=args.compiler,
            )
        elif args.run_asm:
            result = run_asm(_read_program(args.run_asm), timeout=args.timeout)
        elif args.run_wat:
            result = run_wat(
                _read_program(args.run_wat),
                timeout=args.timeout,
                **({"fuel": args.wat_fuel} if args.wat_fuel is not None else {}),
            )
        else:
            result = run_hex(
                _read_program(args.run_hex),
                timeout=args.timeout,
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
