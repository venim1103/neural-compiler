"""Command-line entry point for neural-compiler."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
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
        choices=("python", "c", "asm", "wat", "hex", "dsl"),
        default=None,
        help="Execution language for the `current_best` path in --run-eval (default: python)",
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
        choices=("neutral", "compiler"),
        default=None,
        help="System prompt style for --run-eval, --collect-trajectories, or --train-online-grpo (default: neutral)",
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
    args = parser.parse_args(argv)
    model_action = bool(
        args.run_eval
        or args.collect_trajectories
        or args.train_sft
        or args.train_grpo
        or args.train_online_grpo
    )
    train_action = bool(args.train_sft or args.train_grpo or args.train_online_grpo)
    rollout_action = bool(args.collect_trajectories or args.train_online_grpo)
    grpo_action = bool(args.train_grpo or args.train_online_grpo)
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
    if args.seed is not None and not (
        args.export_tasks or rollout_action or train_action
    ):
        parser.error(
            "--seed requires --export-tasks, --collect-trajectories, --train-sft, --train-grpo, or --train-online-grpo"
        )
    for flag, value in (
        ("--model", args.model),
        ("--output", args.output),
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
    if args.dump_transcripts is not None and args.run_eval is None:
        parser.error("--dump-transcripts requires --run-eval")
    if args.reuse_no_tool_cases is not None and args.run_eval is None:
        parser.error("--reuse-no-tool-cases requires --run-eval")
    if args.languages is not None and not rollout_action:
        parser.error(
            "--languages requires --collect-trajectories or --train-online-grpo"
        )
    if args.constrain_tool_syntax and not (args.run_eval or rollout_action):
        parser.error(
            "--constrain-tool-syntax requires --run-eval, --collect-trajectories, or --train-online-grpo"
        )
    if args.constrain_tool_syntax and args.path == "no_tool":
        parser.error(
            "--constrain-tool-syntax cannot be combined with --path no_tool"
        )
    if args.prompt_mode is not None and not (args.run_eval or rollout_action):
        parser.error(
            "--prompt-mode requires --run-eval, --collect-trajectories, or --train-online-grpo"
        )
    for flag, value in (
        ("--num-rollouts", args.num_rollouts),
        ("--temperature", args.temperature),
        ("--top-p", args.top_p),
        ("--top-k", args.top_k),
        ("--path", args.path),
        ("--length-penalty", args.length_penalty),
        ("--exec-penalty", args.exec_penalty),
    ):
        if value is not None and not rollout_action:
            parser.error(
                f"{flag} requires --collect-trajectories or --train-online-grpo"
            )
    if args.sft_only and args.collect_trajectories is None:
        parser.error("--sft-only requires --collect-trajectories")
    if args.require_tool_call and not args.sft_only:
        parser.error("--require-tool-call requires --sft-only")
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
    ):
        if value is not None and not grpo_action:
            parser.error(f"{flag} requires --train-grpo or --train-online-grpo")
    for flag, value in (
        ("--iterations", args.iterations),
        ("--tasks-per-iter", args.tasks_per_iter),
        ("--rollout-log", args.rollout_log),
    ):
        if value is not None and args.train_online_grpo is None:
            parser.error(f"{flag} requires --train-online-grpo")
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
    if args.run_eval is not None:
        from neural_compiler.bridge import BridgePolicy
        from neural_compiler.eval import (
            Budgets,
            dump_case_results,
            load_case_results,
            load_local_causal_lm,
            load_tasks,
            matched_report,
            run_matched_model,
            validate_references,
        )
        from neural_compiler.eval.runner import _index_reusable_no_tool_cases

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
        with args.run_eval.open(encoding="utf-8") as source:
            tasks = load_tasks(source)
        reused_no_tool_cases = None
        if args.reuse_no_tool_cases is not None:
            if not args.reuse_no_tool_cases.is_file():
                raise FileNotFoundError(
                    f"--reuse-no-tool-cases file not found: {args.reuse_no_tool_cases}"
                )
            with args.reuse_no_tool_cases.open(encoding="utf-8") as reuse_source:
                reused_no_tool_cases = load_case_results(reuse_source)
            _index_reusable_no_tool_cases(tasks, reused_no_tool_cases, budgets)
        tokenizer, model = load_local_causal_lm(
            args.model,
            device_map=args.device_map,
            dtype="auto" if args.dtype is None else args.dtype,
            local_files_only=not args.allow_download,
            lora_path=args.lora,
            merge_adapter=not args.no_merge_lora,
        )
        best_lang = (
            "python" if args.current_best_lang is None else args.current_best_lang
        )
        tool_constraint = None
        best_constraint = None
        if args.constrain_tool_syntax:
            from neural_compiler.ir import ToolCallSyntaxConstraint

            tool_constraint = ToolCallSyntaxConstraint(
                tokenizer, allowed_languages=("python",)
            )
            best_constraint = ToolCallSyntaxConstraint(
                tokenizer, allowed_languages=(best_lang,)
            )
        with ExitStack() as stack:
            transcript_sink = None
            if args.dump_transcripts is not None:
                transcript_handle = stack.enter_context(
                    args.dump_transcripts.open("w", encoding="utf-8")
                )
                if args.dump_transcripts.suffix.lower() == ".json":
                    transcript_records: list[dict[str, object]] = []

                    def _flush_json_transcripts() -> None:
                        json.dump(
                            {
                                "schema_version": 1,
                                "transcripts": transcript_records,
                            },
                            transcript_handle,
                            sort_keys=True,
                            allow_nan=False,
                        )
                        transcript_handle.write("\n")
                        transcript_handle.flush()

                    stack.callback(_flush_json_transcripts)
                    transcript_sink = transcript_records.append
                else:

                    def _write_transcript(record: dict[str, object]) -> None:
                        transcript_handle.write(
                            json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                        )
                        transcript_handle.flush()

                    transcript_sink = _write_transcript
            results = run_matched_model(
                tasks,
                tokenizer,
                model,
                budgets=budgets,
                python_policy=policy,
                current_best_language=best_lang,
                tool_logit_processor=tool_constraint,
                current_best_logit_processor=best_constraint,
                prompt_mode="neutral" if args.prompt_mode is None else args.prompt_mode,
                transcript_sink=transcript_sink,
                reuse_no_tool_cases=reused_no_tool_cases,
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
            RewardConfig,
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
        reward_cfg = RewardConfig(
            length_penalty_per_token=(
                0.0 if args.length_penalty is None else args.length_penalty
            ),
            execution_penalty_per_second=(
                0.0 if args.exec_penalty is None else args.exec_penalty
            ),
        )
        from neural_compiler.bridge.protocol import _validate_allowed_languages

        allowed_langs = (
            ("python",)
            if args.languages is None
            else _validate_allowed_languages(
                tuple(part.strip() for part in args.languages.split(","))  # type: ignore[arg-type]
            )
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
            lora_path=args.lora,
            merge_adapter=not args.no_merge_lora,
        )
        constraint = None
        if args.constrain_tool_syntax:
            from neural_compiler.ir import ToolCallSyntaxConstraint

            constraint = ToolCallSyntaxConstraint(
                tokenizer, allowed_languages=allowed_langs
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
        )
        grpo_cfg = (
            GRPOConfig(
                clip_eps=0.2 if args.clip_eps is None else args.clip_eps,
                kl_beta=0.0 if args.kl_beta is None else args.kl_beta,
            )
            if args.train_grpo is not None
            else None
        )
        source_path = args.train_sft if args.train_sft is not None else args.train_grpo
        with source_path.open(encoding="utf-8") as source:
            records = load_trajectories(source)
        _, model = load_local_causal_lm(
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
        policy = BridgePolicy(timeout=args.timeout, c_compiler=args.compiler)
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
        )
        reward_cfg = RewardConfig(
            length_penalty_per_token=(
                0.0 if args.length_penalty is None else args.length_penalty
            ),
            execution_penalty_per_second=(
                0.0 if args.exec_penalty is None else args.exec_penalty
            ),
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
        constraint = None
        if args.constrain_tool_syntax:
            from neural_compiler.ir import ToolCallSyntaxConstraint

            constraint = ToolCallSyntaxConstraint(
                tokenizer, allowed_languages=allowed_langs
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
        result = run_dsl(
            code,
            timeout=args.timeout,
            **({"fuel": args.wat_fuel} if args.wat_fuel is not None else {}),
        )
        print(json.dumps(asdict(result)))
        return 0 if result.status == "ok" else 1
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
