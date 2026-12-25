"""Offline tests for held-out task families, cohort export, and matched model runner."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import torch

from neural_compiler.bridge import BridgePolicy, ExecutionResult
from neural_compiler.cli import main
from neural_compiler.eval import (
    ALL_SYNTHETIC_FAMILIES,
    COMPUTE_BOUND_DEV_FAMILIES,
    COMPUTE_BOUND_FAMILIES,
    HELD_OUT_FAMILIES,
    SYNTHETIC_FAMILIES,
    Budgets,
    CallRecord,
    IntegerChecker,
    RationalChecker,
    Task,
    dump_case_results,
    dump_tasks,
    export_task_cohort,
    generate_family_tasks,
    load_case_results,
    load_local_causal_lm,
    load_tasks,
    make_device_synchronizer,
    matched_report,
    resolve_family_selection,
    run_matched_model,
    validate_references,
)


def test_held_out_families_are_deterministic_disjoint_and_round_trip():
    assert len(SYNTHETIC_FAMILIES) == 5
    assert len(HELD_OUT_FAMILIES) == 5
    assert set(SYNTHETIC_FAMILIES).isdisjoint(HELD_OUT_FAMILIES)
    assert ALL_SYNTHETIC_FAMILIES == SYNTHETIC_FAMILIES + HELD_OUT_FAMILIES

    for family in HELD_OUT_FAMILIES:
        batch_a = generate_family_tasks(family, count=4, seed=23)
        batch_b = generate_family_tasks(family, count=4, seed=23)
        batch_c = generate_family_tasks(family, count=4, seed=91)
        assert batch_a == batch_b
        assert [task.prompt for task in batch_a] != [task.prompt for task in batch_c]
        assert len({task.case_id for task in batch_a}) == 4
        assert len({task.prompt for task in batch_a}) == 4
        for task in batch_a:
            assert task.family == family
            checker = task.checker
            if isinstance(checker, IntegerChecker):
                assert checker(f"Final answer: {checker.expected}").correct
                assert not checker(f"Final answer: {checker.expected + 1}").correct
            elif isinstance(checker, RationalChecker):
                num, den = checker.expected.numerator, checker.expected.denominator
                assert checker(f"Final answer: {num}/{den}").correct
                assert not checker(f"Final answer: {num + 1}/{den}").correct
            else:
                pytest.fail(f"Unexpected checker type: {type(checker)}")

        stream = io.StringIO()
        dump_tasks(batch_a, stream)
        stream.seek(0)
        reloaded = load_tasks(stream)
        assert reloaded == batch_a


@pytest.mark.parametrize(
    "selection,expected",
    [
        ("core", SYNTHETIC_FAMILIES),
        ("held_out", HELD_OUT_FAMILIES),
        ("all", ALL_SYNTHETIC_FAMILIES),
        ("gcd_lcm_pair,fibonacci_mod", ("gcd_lcm_pair", "fibonacci_mod")),
    ],
)
def test_resolve_family_selection_valid(selection: str, expected: tuple[str, ...]):
    assert resolve_family_selection(selection) == expected


@pytest.mark.parametrize(
    "bad_selection",
    [
        "",
        "   ",
        "core,",
        "gcd_lcm_pair,gcd_lcm_pair",
        "nonexistent_family",
    ],
)
def test_resolve_family_selection_rejects_invalid(bad_selection: str):
    with pytest.raises(ValueError):
        resolve_family_selection(bad_selection)


def test_make_device_synchronizer_derives_from_model_device(hybrid_model, monkeypatch):
    # Tiny CPU fixture returns a safe no-op synchronizer.
    sync = make_device_synchronizer(hybrid_model)
    sync()

    synced: list[object] = []

    class FakeCudaModel:
        device = torch.device("cuda", 0)

    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev=None: synced.append(dev)
    )
    cuda_sync = make_device_synchronizer(FakeCudaModel())  # type: ignore[arg-type]
    cuda_sync()
    assert synced == [torch.device("cuda", 0)]

    # Multi-GPU sharded model synchronizes every unique CUDA device in index order.
    synced.clear()

    class FakeParam:
        def __init__(self, device: torch.device) -> None:
            self.device = device

    class FakeMultiGpuModel:
        device = torch.device("cuda", 0)

        def parameters(self):
            return [
                FakeParam(torch.device("cuda", 1)),
                FakeParam(torch.device("cuda", 0)),
                FakeParam(torch.device("cuda", 1)),
            ]

        def buffers(self):
            return [FakeParam(torch.device("cpu"))]

    multi_sync = make_device_synchronizer(FakeMultiGpuModel())  # type: ignore[arg-type]
    multi_sync()
    assert synced == [torch.device("cuda", 0), torch.device("cuda", 1)]


def test_load_local_causal_lm_enforces_safe_defaults(monkeypatch):
    import neural_compiler.eval.runner as runner_mod

    tok_calls: list[tuple[str, dict[str, object]]] = []
    model_calls: list[tuple[str, dict[str, object]]] = []

    class FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

    fake_model = FakeModel()
    monkeypatch.setattr(
        runner_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(
            lambda ref, **kw: tok_calls.append((ref, kw)) or "fake-tokenizer"
        ),
    )
    monkeypatch.setattr(
        runner_mod.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda ref, **kw: model_calls.append((ref, kw)) or fake_model),
    )

    tok, model = load_local_causal_lm("/local/qwen", dtype="bfloat16", device_map="cpu")
    assert tok == "fake-tokenizer"
    assert model is fake_model and fake_model.eval_called
    assert tok_calls == [
        ("/local/qwen", {"local_files_only": True, "trust_remote_code": False})
    ]
    assert model_calls == [
        (
            "/local/qwen",
            {
                "dtype": torch.bfloat16,
                "local_files_only": True,
                "trust_remote_code": False,
                "device_map": "cpu",
            },
        )
    ]

    with pytest.raises(ValueError, match="model_path"):
        load_local_causal_lm("   ")
    with pytest.raises(ValueError, match="Unsupported dtype"):
        load_local_causal_lm("/local/qwen", dtype="fp8")


def test_load_local_causal_lm_merges_chat_im_end_into_generation_eos(
    tokenizer, hybrid_model, monkeypatch
):
    import neural_compiler.eval.runner as runner_mod

    # Simulate Qwen/Qwen3.5-4B shipping only <|endoftext|> (id 1) in generation_config
    # while assistant turns terminate with <|im_end|> (tokenizer.eos_token_id).
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    assert im_end_id != 1
    hybrid_model.generation_config.eos_token_id = 1

    monkeypatch.setattr(
        runner_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda ref, **kw: tokenizer),
    )
    monkeypatch.setattr(
        runner_mod.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda ref, **kw: hybrid_model),
    )

    _, loaded = load_local_causal_lm("/local/qwen35", dtype="float32")
    assert loaded.generation_config.eos_token_id == [1, im_end_id]


def test_run_matched_model_end_to_end_on_tiny_cpu_hybrid(tokenizer, hybrid_model):
    tasks = generate_family_tasks("gcd_lcm_pair", count=1, seed=5)
    budgets = Budgets(
        generated_tokens=8,
        turn_tokens=8,
        call_body_tokens=16,
        response_tokens=32,
        calls=2,
        prompt_tokens=512,
        context_tokens=1024,
        wall_seconds=30.0,
        execution_seconds=5.0,
    )

    def fake_exec(code: str, timeout: float = 20) -> ExecutionResult:
        return ExecutionResult("ok", "42\n", "", 0)

    results = run_matched_model(
        tasks,
        tokenizer,
        hybrid_model,
        budgets=budgets,
        python_executor=fake_exec,
        current_best_executor=fake_exec,
    )
    assert len(results) == 3
    assert {row.path for row in results} == {"no_tool", "python_tool", "current_best"}

    buffer = io.StringIO()
    dump_case_results(results, buffer)
    buffer.seek(0)
    reloaded = load_case_results(buffer)
    assert reloaded == results

    ref_checks = validate_references(tasks, reloaded)
    assert ref_checks["tasks"] == 1
    assert ref_checks["records"] == 3
    report = matched_report(reloaded)
    assert report["paired_cases"] == 1


def test_run_matched_model_validation(tokenizer, hybrid_model):
    task = Task("case-1", "unit", "Compute 2+2.", IntegerChecker(4))
    with pytest.raises(ValueError, match="at least one task"):
        run_matched_model([], tokenizer, hybrid_model)
    with pytest.raises(ValueError, match="Unsupported execution language"):
        run_matched_model(
            [task],
            tokenizer,
            hybrid_model,
            current_best_language="rust",  # type: ignore[arg-type]
        )
    hybrid_model.train()
    try:
        with pytest.raises(ValueError, match="eval mode"):
            run_matched_model([task], tokenizer, hybrid_model)
    finally:
        hybrid_model.eval()


def test_export_task_cohort_and_cli_round_trip(tmp_path: Path, capsys):
    dev_file = tmp_path / "dev.json"
    eval_file = tmp_path / "held_out.json"
    export_task_cohort(dev_file, families=SYNTHETIC_FAMILIES, per_family=2, seed=1)

    rc = main(
        [
            "--export-tasks",
            str(eval_file),
            "--families",
            "held_out",
            "--per-family",
            "3",
            "--seed",
            "7",
            "--check-overlap",
            str(dev_file),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tasks"] == 15
    assert payload["per_family"] == 3
    assert payload["seed"] == 7
    assert payload["task_overlap"]["overlapping_case_ids"] == []
    assert payload["task_overlap"]["overlapping_families"] == []

    with eval_file.open(encoding="utf-8") as source:
        loaded = load_tasks(source)
    assert len(loaded) == 15
    assert {task.family for task in loaded} == set(HELD_OUT_FAMILIES)


def test_cli_run_eval_writes_evidence_and_prints_report(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod

    tasks_file = tmp_path / "tasks.json"
    out_file = tmp_path / "results.json"
    export_task_cohort(
        tasks_file, families=("fibonacci_mod",), per_family=1, seed=3
    )

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)

    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/local/qwen",
            "--output",
            str(out_file),
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["paired_cases"] == 1
    assert report["reference_validation"]["tasks"] == 1
    assert report["reference_validation"]["records"] == 3
    assert out_file.is_file()

    # Replaying the written file via --eval-report must agree exactly.
    replay_rc = main(
        ["--eval-report", str(out_file), "--eval-tasks", str(tasks_file)]
    )
    assert replay_rc == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed == report


@pytest.mark.parametrize(
    "argv,expected_err",
    [
        (["--families", "core"], "--families requires --export-tasks"),
        (["--per-family", "5"], "--per-family requires --export-tasks"),
        (["--seed", "1"], "--seed requires --export-tasks"),
        (["--model", "/m"], "--model requires --run-eval"),
        (["--output", "/o.json"], "--output requires --run-eval"),
        (["--allow-download"], "--allow-download requires --run-eval"),
        (["--run-eval", "t.json", "--output", "o.json"], "--run-eval requires --model"),
        (["--run-eval", "t.json", "--model", "/m"], "--run-eval requires --output"),
    ],
)
def test_cli_export_and_run_eval_flag_guards(
    argv: list[str], expected_err: str, capsys
):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_err in captured.err


def test_policy_executor_routes_to_bridge_execute_program(monkeypatch):
    import neural_compiler.eval.runner as runner_mod

    seen: list[tuple[str, str, BridgePolicy, float]] = []

    def fake_execute(language, code, policy, *, timeout=None):
        seen.append((language, code, policy, timeout))
        return ExecutionResult("ok", "1\n", "", 0)

    monkeypatch.setattr(runner_mod, "execute_program", fake_execute)
    policy = BridgePolicy(timeout=5.0, c_compiler="tcc")
    executor = runner_mod._policy_executor("c", policy)
    res = executor("int main(void){return 0;}", timeout=3.0)
    assert res.status == "ok"
    assert seen == [("c", "int main(void){return 0;}", policy, 3.0)]


def test_run_matched_model_configures_non_python_and_multi_tier_current_best(
    tokenizer, hybrid_model, monkeypatch
):
    from neural_compiler.bridge.session import LiveSession

    task = Task("c-tier-1", "unit", "Compute 42.", IntegerChecker(42))
    budgets = Budgets(
        generated_tokens=256,
        turn_tokens=256,
        calls=2,
        wall_seconds=30.0,
        execution_seconds=5.0,
    )
    c_script = (
        "<tool_call>\n<function=run>\n<parameter=language>c</parameter>\n"
        "<parameter=code>\nint main(void){return 0;}\n</parameter>\n</function>\n</tool_call>"
        "Final answer: 42<|im_end|>"
    )
    no_tool_script = "Final answer: 42<|im_end|>"
    py_script = (
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(42)\n</parameter>\n</function>\n</tool_call>"
        "Final answer: 42<|im_end|>"
    )
    streams = iter(
        [
            iter(tokenizer.encode(no_tool_script, add_special_tokens=False)),
            iter(tokenizer.encode(py_script, add_special_tokens=False)),
            iter(tokenizer.encode(c_script, add_special_tokens=False)),
        ]
    )
    active_stream = None

    orig_init = LiveSession.__init__

    def tracked_init(self, model, prompt_ids):
        nonlocal active_stream
        active_stream = next(streams)
        orig_init(self, model, prompt_ids)

    monkeypatch.setattr(LiveSession, "__init__", tracked_init)
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active_stream))

    seen_best: list[str] = []

    def fake_py(code: str, timeout: float = 20) -> ExecutionResult:
        return ExecutionResult("ok", "42\n", "", 0)

    def fake_best(code: str, timeout: float = 20) -> ExecutionResult:
        seen_best.append(code)
        return ExecutionResult("ok", "42\n", "", 0)

    results = run_matched_model(
        [task],
        tokenizer,
        hybrid_model,
        budgets=budgets,
        current_best_language="c",
        python_executor=fake_py,
        current_best_executor=fake_best,
    )
    by_path = {row.path: row for row in results}
    assert by_path["current_best"].outcome == "correct", by_path["current_best"]
    assert seen_best == ["int main(void){return 0;}"]

    with pytest.raises(ValueError, match="current_best_language_executor"):
        run_matched_model(
            [task],
            tokenizer,
            hybrid_model,
            budgets=budgets,
            current_best_languages=("python", "c"),
            current_best_executor=fake_best,
        )


def test_cli_run_eval_preflights_output_before_loading_model(
    tmp_path: Path, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(
        tasks_file, families=("fibonacci_mod",), per_family=1, seed=3
    )

    def forbid_load(*args, **kwargs):
        raise AssertionError("Model must not load when --output is invalid")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)

    missing_parent = tmp_path / "missing_dir" / "out.json"
    with pytest.raises(FileNotFoundError, match="Output directory"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(missing_parent),
            ]
        )

    with pytest.raises(ValueError, match="not a directory"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path),
            ]
        )
    assert capsys.readouterr().out == ""


def test_cli_prompt_mode_flag_guard_and_forwarding(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--prompt-mode", "compiler"])
    assert exc.value.code == 2
    assert "--prompt-mode requires" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    out_file = tmp_path / "out.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=1)

    seen_modes: list[str] = []
    orig_run_matched = runner_mod.run_matched_model

    def spy_run_matched(*args, **kwargs):
        seen_modes.append(kwargs["prompt_mode"])
        return orig_run_matched(*args, **kwargs)

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(eval_pkg, "run_matched_model", spy_run_matched)
    monkeypatch.setattr(runner_mod, "run_matched_model", spy_run_matched)

    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_file),
            "--prompt-mode",
            "compiler",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert seen_modes == ["compiler"]


def test_cli_length_penalty_flag_guard_validation_and_forwarding(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.train as train_pkg
    from neural_compiler.train import OnlineGRPOSummary

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--length-penalty", "0.001"])
    assert exc.value.code == 2
    assert "--length-penalty requires" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--exec-penalty", "0.05"])
    assert exc.value.code == 2
    assert "--exec-penalty requires" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=1)

    # Negative --length-penalty / --exec-penalty must fail before loading the model.
    def forbid_load(*args, **kwargs):
        raise AssertionError("Model must not load for invalid reward penalty")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)
    with pytest.raises(ValueError, match="length_penalty_per_token"):
        main(
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "traj.jsonl"),
                "--length-penalty",
                "-0.01",
            ]
        )
    with pytest.raises(ValueError, match="execution_penalty_per_second"):
        main(
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "traj.jsonl"),
                "--exec-penalty",
                "-0.05",
            ]
        )

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)

    seen_collect: list[tuple[float, float]] = []

    def spy_collect(*args, **kwargs):
        rcfg = kwargs["reward_config"]
        seen_collect.append(
            (rcfg.length_penalty_per_token, rcfg.execution_penalty_per_second)
        )
        return ()

    monkeypatch.setattr(eval_pkg, "collect_trajectories", spy_collect)
    rc_collect = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "traj.jsonl"),
            "--length-penalty",
            "0.0005",
            "--exec-penalty",
            "0.02",
        ]
    )
    assert rc_collect == 0
    assert seen_collect == [(0.0005, 0.02)]
    capsys.readouterr()

    seen_grpo: list[tuple[float, float, tuple[str, ...], str]] = []

    def spy_online_grpo(tasks, tok, model, config, **kwargs):
        seen_grpo.append(
            (
                config.reward.length_penalty_per_token,
                config.reward.execution_penalty_per_second,
                tuple(kwargs["allowed_languages"]),
                config.path,
            )
        )
        return OnlineGRPOSummary(
            iterations=1,
            total_rollouts=0,
            total_steps=0,
            total_active_tokens=0,
            trainable_params=0,
            total_params=0,
            initial_mean_reward=0.0,
            final_mean_reward=0.0,
            lora_modules=(),
            history=(),
        )

    monkeypatch.setattr(train_pkg, "run_online_grpo", spy_online_grpo)
    rc_grpo = main(
        [
            "--train-online-grpo",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "grpo.safetensors"),
            "--languages",
            "c",
            "--path",
            "current_best",
            "--length-penalty",
            "0.0005",
            "--exec-penalty",
            "0.02",
        ]
    )
    assert rc_grpo == 0
    assert seen_grpo == [(0.0005, 0.02, ("c",), "current_best")]


@pytest.mark.parametrize("transcript_name", ["transcripts.jsonl", "transcripts.json"])
def test_cli_dump_transcripts_guard_validation_and_verbatim_capture(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys, transcript_name: str
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.bridge.session import LiveSession

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--dump-transcripts", str(tmp_path / transcript_name)])
    assert exc.value.code == 2
    assert "--dump-transcripts requires --run-eval" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    out_file = tmp_path / "cases.json"
    transcript_file = tmp_path / transcript_name
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=1)

    def forbid_load(*args, **kwargs):
        raise AssertionError("Model must not load for invalid --dump-transcripts")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)
    with pytest.raises(ValueError, match="distinct file path"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--dump-transcripts",
                str(out_file),
            ]
        )
    with pytest.raises(FileNotFoundError, match="Output directory"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--dump-transcripts",
                str(tmp_path / "missing" / "transcripts.jsonl"),
            ]
        )

    py_code = "print(42)"
    c_code = "int main(void){return 0;}"
    no_tool_script = "Final answer: 42<|im_end|>"
    py_script = (
        f"<tool_call>\n<function=run>\n<parameter=code>\n{py_code}\n"
        "</parameter>\n</function>\n</tool_call>Final answer: 42<|im_end|>"
    )
    c_script = (
        f"<tool_call>\n<function=run>\n<parameter=language>c</parameter>\n"
        f"<parameter=code>\n{c_code}\n</parameter>\n</function>\n</tool_call>"
        "Final answer: 42<|im_end|>"
    )
    streams = iter(
        [
            iter(tokenizer.encode(no_tool_script, add_special_tokens=False)),
            iter(tokenizer.encode(py_script, add_special_tokens=False)),
            iter(tokenizer.encode(c_script, add_special_tokens=False)),
        ]
    )
    active_stream = None
    orig_init = LiveSession.__init__

    def tracked_init(self, model, prompt_ids, **kwargs):
        nonlocal active_stream
        active_stream = next(streams)
        orig_init(self, model, prompt_ids, **kwargs)

    def fake_execute(language, code, policy, *, timeout=None):
        if language == "python":
            return ExecutionResult("ok", "42\n", "", 0)
        return ExecutionResult("compile_error", "", "syntax error", 1)

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "execute_program", fake_execute)
    monkeypatch.setattr(LiveSession, "__init__", tracked_init)
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active_stream))

    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--current-best-lang",
            "c",
            "--output",
            str(out_file),
            "--dump-transcripts",
            str(transcript_file),
            "--max-generated-tokens",
            "128",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # Schema-v1 CaseResult output stays intact and valid.
    with out_file.open(encoding="utf-8") as handle:
        reloaded = load_case_results(handle)
    assert len(reloaded) == 3

    # JSON / JSONL transcripts capture verbatim code, stdout, stderr, and returncode.
    if transcript_name.endswith(".json"):
        payload = json.loads(transcript_file.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
        lines = payload["transcripts"]
    else:
        lines = [
            json.loads(line)
            for line in transcript_file.read_text(encoding="utf-8").splitlines()
        ]
    assert len(lines) == 3
    by_path = {entry["path"]: entry for entry in lines}
    assert by_path["no_tool"]["calls"] == []
    assert by_path["no_tool"]["answer"] == "Final answer: 42"
    assert by_path["python_tool"]["calls"][0]["language"] == "python"
    assert by_path["python_tool"]["calls"][0]["code"] == py_code
    assert by_path["python_tool"]["calls"][0]["stdout"] == "42\n"
    assert by_path["python_tool"]["calls"][0]["returncode"] == 0
    assert by_path["current_best"]["calls"][0]["language"] == "c"
    assert by_path["current_best"]["calls"][0]["code"] == c_code
    assert by_path["current_best"]["calls"][0]["status"] == "compile_error"
    assert by_path["current_best"]["calls"][0]["stderr"] == "syntax error"
    assert by_path["current_best"]["calls"][0]["returncode"] == 1


def test_cli_reuse_no_tool_cases_validation_and_inference_skip(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.bridge.session import LiveSession
    from neural_compiler.eval import dump_case_results, load_tasks, validate_references
    from neural_compiler.eval.harness import (
        CaseResult,
        IntegerChecker,
        _task_text_digest,
    )

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--reuse-no-tool-cases", str(tmp_path / "prev.json")])
    assert exc.value.code == 2
    assert "--reuse-no-tool-cases requires --run-eval" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(
        tasks_file, families=("modular_exponentiation",), per_family=1, seed=1
    )
    with tasks_file.open(encoding="utf-8") as handle:
        tasks = load_tasks(handle)
    task = tasks[0]
    assert isinstance(task.checker, IntegerChecker)

    budgets = Budgets(
        generated_tokens=256,
        turn_tokens=256,
        calls=2,
        wall_seconds=30.0,
        execution_seconds=20.0,
    )
    valid_prev_no_tool = CaseResult(
        case_id=task.case_id,
        family=task.family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="Response turn ended at the generation-token limit",
        answer="partial work",
        elapsed_seconds=12.5,
        generated_tokens=256,
        injected_tokens=0,
        calls=(),
        prompt_tokens=40,
        task_text_sha256=_task_text_digest(task),
        budgets=budgets,
    )
    prev_file = tmp_path / "prev_cases.json"
    with prev_file.open("w", encoding="utf-8") as handle:
        dump_case_results((valid_prev_no_tool,), handle)

    def forbid_load(*args, **kwargs):
        raise AssertionError("Model must not load for invalid --reuse-no-tool-cases")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)

    # Missing file fails before model load.
    with pytest.raises(FileNotFoundError, match="--reuse-no-tool-cases"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "out.json"),
                "--reuse-no-tool-cases",
                str(tmp_path / "missing.json"),
            ]
        )

    # Mismatched budgets fail before model load.
    with pytest.raises(ValueError, match="budgets differ"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "out.json"),
                "--reuse-no-tool-cases",
                str(prev_file),
                "--max-generated-tokens",
                "64",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )

    # Tampered task_text_sha256 fails before model load.
    bad_digest_file = tmp_path / "bad_digest.json"
    bad_case = CaseResult(
        case_id=task.case_id,
        family=task.family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="x",
        answer="",
        elapsed_seconds=1.0,
        generated_tokens=1,
        injected_tokens=0,
        calls=(),
        prompt_tokens=10,
        task_text_sha256="0" * 64,
        budgets=budgets,
    )
    with bad_digest_file.open("w", encoding="utf-8") as handle:
        dump_case_results((bad_case,), handle)
    with pytest.raises(ValueError, match="task_text_sha256 mismatch"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "out.json"),
                "--reuse-no-tool-cases",
                str(bad_digest_file),
                "--max-generated-tokens",
                "256",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )

    # Valid reuse skips no_tool LiveSession completely (only 2 sessions for python_tool + current_best).
    expected_val = task.checker.expected
    py_script = (
        f"<tool_call>\n<function=run>\n<parameter=code>\nprint({expected_val})\n"
        f"</parameter>\n</function>\n</tool_call>Final answer: {expected_val}<|im_end|>"
    )
    dsl_script = (
        f"<tool_call>\n<function=run>\n<parameter=language>dsl</parameter>\n"
        f"<parameter=code>\ndef solve():\n    return {expected_val}\n"
        f"</parameter>\n</function>\n</tool_call>Final answer: {expected_val}<|im_end|>"
    )
    streams = iter(
        [
            iter(tokenizer.encode(py_script, add_special_tokens=False)),
            iter(tokenizer.encode(dsl_script, add_special_tokens=False)),
        ]
    )
    session_count = 0
    active_stream = None
    orig_init = LiveSession.__init__

    def tracked_init(self, model, prompt_ids, **kwargs):
        nonlocal session_count, active_stream
        session_count += 1
        active_stream = next(streams)
        orig_init(self, model, prompt_ids, **kwargs)

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(
        runner_mod,
        "execute_program",
        lambda lang, code, policy, *, timeout=None: ExecutionResult(
            "ok", f"{expected_val}\n", "", 0
        ),
    )
    monkeypatch.setattr(LiveSession, "__init__", tracked_init)
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active_stream))

    out_file = tmp_path / "dsl_cases.json"
    transcript_file = tmp_path / "dsl_transcripts.json"
    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--current-best-lang",
            "dsl",
            "--reuse-no-tool-cases",
            str(prev_file),
            "--dump-transcripts",
            str(transcript_file),
            "--output",
            str(out_file),
            "--max-generated-tokens",
            "256",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert session_count == 2
    capsys.readouterr()

    with out_file.open(encoding="utf-8") as handle:
        reloaded = load_case_results(handle)
    assert len(reloaded) == 3
    by_path = {row.path: row for row in reloaded}
    assert by_path["no_tool"] == valid_prev_no_tool
    assert by_path["python_tool"].outcome == "correct"
    assert by_path["current_best"].outcome == "correct"
    validate_references(tasks, reloaded)

    transcripts = json.loads(transcript_file.read_text(encoding="utf-8"))[
        "transcripts"
    ]
    t_by_path = {entry["path"]: entry for entry in transcripts}
    assert t_by_path["no_tool"]["reused"] is True
    assert t_by_path["no_tool"]["elapsed_seconds"] == 12.5
    assert "reused" not in t_by_path["current_best"]

    # CLI guard + combined --reuse-no-tool-cases & --reuse-python-cases skips both
    # no_tool and python_tool sessions (only 1 session for current_best).
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--reuse-python-cases", str(tmp_path / "prev.json")])
    assert exc.value.code == 2
    assert "--reuse-python-cases requires --run-eval" in capsys.readouterr().err

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)
    with pytest.raises(FileNotFoundError, match="--reuse-python-cases"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "out_py_missing.json"),
                "--reuse-python-cases",
                str(tmp_path / "missing_py.json"),
            ]
        )

    session_count = 0
    streams = iter([iter(tokenizer.encode(dsl_script, add_special_tokens=False))])
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)

    out_both = tmp_path / "dsl_both_reused.json"
    transcript_both = tmp_path / "dsl_both_transcripts.json"
    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--current-best-lang",
            "dsl",
            "--reuse-no-tool-cases",
            str(out_file),
            "--reuse-python-cases",
            str(out_file),
            "--dump-transcripts",
            str(transcript_both),
            "--output",
            str(out_both),
            "--max-generated-tokens",
            "256",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert session_count == 1
    capsys.readouterr()

    with out_both.open(encoding="utf-8") as handle:
        reloaded_both = load_case_results(handle)
    by_path_both = {row.path: row for row in reloaded_both}
    assert by_path_both["no_tool"] == by_path["no_tool"]
    assert by_path_both["python_tool"] == by_path["python_tool"]
    assert by_path_both["current_best"].outcome == "correct"
    validate_references(tasks, reloaded_both)

    t_both = {
        entry["path"]: entry
        for entry in json.loads(transcript_both.read_text(encoding="utf-8"))[
            "transcripts"
        ]
    }
    assert t_both["no_tool"]["reused"] is True
    assert t_both["python_tool"]["reused"] is True
    assert "reused" not in t_both["current_best"]


@pytest.mark.parametrize("transcript_name", ["transcripts.json", "transcripts.jsonl"])
def test_cli_eval_checkpoint_guards_and_mid_run_resume(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys, transcript_name: str
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.bridge.session import LiveSession
    from neural_compiler.eval import dump_case_results, load_tasks, validate_references
    from neural_compiler.eval.harness import (
        CaseResult,
        IntegerChecker,
        _task_text_digest,
    )

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--checkpoint", str(tmp_path / "ckpt.json")])
    assert exc.value.code == 2
    assert "--checkpoint requires --run-eval" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(
        tasks_file, families=("modular_exponentiation",), per_family=2, seed=5
    )
    with tasks_file.open(encoding="utf-8") as handle:
        tasks = load_tasks(handle)
    assert len(tasks) == 2
    for task in tasks:
        assert isinstance(task.checker, IntegerChecker)

    out_file = tmp_path / "cases.json"
    ckpt_file = tmp_path / "cases.checkpoint.json"
    transcript_file = tmp_path / transcript_name

    def forbid_load(*args, **kwargs):
        raise AssertionError("Model must not load for invalid --checkpoint")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)

    # Distinct path checks fail before loading the model.
    with pytest.raises(ValueError, match="distinct file path from --output"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--checkpoint",
                str(out_file),
            ]
        )
    with pytest.raises(ValueError, match="distinct file path from --dump-transcripts"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--dump-transcripts",
                str(transcript_file),
                "--checkpoint",
                str(transcript_file),
            ]
        )

    # Mismatched budgets or tampered digest in an existing checkpoint fail pre-load.
    budgets = Budgets(
        generated_tokens=256,
        turn_tokens=256,
        calls=2,
        wall_seconds=30.0,
        execution_seconds=20.0,
    )
    bad_ckpt = tmp_path / "bad_ckpt.json"
    bad_case = CaseResult(
        case_id=tasks[0].case_id,
        family=tasks[0].family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="x",
        answer="",
        elapsed_seconds=1.0,
        generated_tokens=1,
        injected_tokens=0,
        calls=(),
        prompt_tokens=10,
        task_text_sha256="0" * 64,
        budgets=budgets,
    )
    with bad_ckpt.open("w", encoding="utf-8") as handle:
        dump_case_results((bad_case,), handle)
    with pytest.raises(ValueError, match="Checkpoint task_text_sha256 mismatch"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--checkpoint",
                str(bad_ckpt),
                "--max-generated-tokens",
                "256",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )
    valid_digest_ckpt = tmp_path / "valid_digest_ckpt.json"
    valid_digest_case = CaseResult(
        case_id=tasks[0].case_id,
        family=tasks[0].family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="x",
        answer="",
        elapsed_seconds=1.0,
        generated_tokens=1,
        injected_tokens=0,
        calls=(),
        prompt_tokens=10,
        task_text_sha256=_task_text_digest(tasks[0]),
        budgets=budgets,
    )
    with valid_digest_ckpt.open("w", encoding="utf-8") as handle:
        dump_case_results((valid_digest_case,), handle)
    with pytest.raises(ValueError, match="Checkpoint budgets differ"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_file),
                "--checkpoint",
                str(valid_digest_ckpt),
                "--max-generated-tokens",
                "64",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )

    # Build deterministic scripts for all 6 (task, path) pairs.
    expected_by_task = [task.checker.expected for task in tasks]

    def _scripts_for(expected_val: int) -> list[str]:
        return [
            f"Final answer: {expected_val}<|im_end|>",
            (
                f"<tool_call>\n<function=run>\n<parameter=code>\nprint({expected_val})\n"
                f"</parameter>\n</function>\n</tool_call>Final answer: {expected_val}<|im_end|>"
            ),
            (
                f"<tool_call>\n<function=run>\n<parameter=code>\nprint({expected_val})\n"
                f"</parameter>\n</function>\n</tool_call>Final answer: {expected_val}<|im_end|>"
            ),
        ]

    all_scripts = _scripts_for(expected_by_task[0]) + _scripts_for(expected_by_task[1])

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(
        runner_mod,
        "execute_program",
        lambda lang, code, policy, *, timeout=None: ExecutionResult(
            "ok",
            f"{expected_by_task[0] if str(expected_by_task[0]) in code else expected_by_task[1]}\n",
            "",
            0,
        ),
    )

    # Run 1: crash on the 3rd LiveSession (after 2 of 6 case-paths are checkpointed).
    run1_streams = iter(
        [iter(tokenizer.encode(s, add_special_tokens=False)) for s in all_scripts[:2]]
    )
    run1_sessions = 0
    active_stream = None
    orig_init = LiveSession.__init__

    def flaky_init(self, model, prompt_ids, **kwargs):
        nonlocal run1_sessions, active_stream
        run1_sessions += 1
        if run1_sessions == 3:
            raise RuntimeError("simulated mid-eval T4 disconnect")
        active_stream = next(run1_streams)
        orig_init(self, model, prompt_ids, **kwargs)

    monkeypatch.setattr(LiveSession, "__init__", flaky_init)
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active_stream))

    cli_args = [
        "--run-eval",
        str(tasks_file),
        "--model",
        "/fake/qwen",
        "--checkpoint",
        str(ckpt_file),
        "--dump-transcripts",
        str(transcript_file),
        "--output",
        str(out_file),
        "--max-generated-tokens",
        "256",
        "--max-calls",
        "2",
        "--wall-seconds",
        "30",
    ]
    with pytest.raises(RuntimeError, match="simulated mid-eval T4 disconnect"):
        main(cli_args)

    assert not out_file.exists()
    assert ckpt_file.is_file()
    assert not list(tmp_path.glob(".*.tmp.*"))
    with ckpt_file.open(encoding="utf-8") as handle:
        partial_cases = load_case_results(handle)
    assert len(partial_cases) == 2
    assert [(c.case_id, c.path) for c in partial_cases] == [
        (tasks[0].case_id, "no_tool"),
        (tasks[0].case_id, "python_tool"),
    ]

    # Run 2: resume from checkpoint; only the 4 remaining case-paths invoke LiveSession.
    run2_streams = iter(
        [iter(tokenizer.encode(s, add_special_tokens=False)) for s in all_scripts[2:]]
    )
    run2_sessions = 0

    def resumed_init(self, model, prompt_ids, **kwargs):
        nonlocal run2_sessions, active_stream
        run2_sessions += 1
        active_stream = next(run2_streams)
        orig_init(self, model, prompt_ids, **kwargs)

    monkeypatch.setattr(LiveSession, "__init__", resumed_init)

    rc = main(cli_args)
    assert rc == 0
    assert run2_sessions == 4
    assert not ckpt_file.exists()
    assert out_file.is_file()
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["paired_cases"] == 2
    assert "Resuming --run-eval" in captured.err

    with out_file.open(encoding="utf-8") as handle:
        final_cases = load_case_results(handle)
    assert len(final_cases) == 6
    assert final_cases[:2] == partial_cases
    assert all(case.outcome == "correct" for case in final_cases)
    validate_references(tasks, final_cases)

    if transcript_name.endswith(".json"):
        t_rows = json.loads(transcript_file.read_text(encoding="utf-8"))["transcripts"]
    else:
        t_rows = [
            json.loads(line)
            for line in transcript_file.read_text(encoding="utf-8").splitlines()
        ]
    assert len(t_rows) == 6
    assert len({(row["case_id"], row["path"]) for row in t_rows}) == 6

    # Verify checkpoint + --reuse-no-tool-cases rejects conflicting cached no_tool.
    prev_no_tool = CaseResult(
        case_id=tasks[0].case_id,
        family=tasks[0].family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="limit",
        answer="",
        elapsed_seconds=5.0,
        generated_tokens=256,
        injected_tokens=0,
        calls=(),
        prompt_tokens=20,
        task_text_sha256=_task_text_digest(tasks[0]),
        budgets=budgets,
    )
    prev_no_tool_1 = CaseResult(
        case_id=tasks[1].case_id,
        family=tasks[1].family,
        path="no_tool",
        outcome="budget_exhausted",
        diagnostic="limit",
        answer="",
        elapsed_seconds=5.0,
        generated_tokens=256,
        injected_tokens=0,
        calls=(),
        prompt_tokens=20,
        task_text_sha256=_task_text_digest(tasks[1]),
        budgets=budgets,
    )
    reuse_file = tmp_path / "reuse_prev.json"
    with reuse_file.open("w", encoding="utf-8") as handle:
        dump_case_results((prev_no_tool, prev_no_tool_1), handle)
    conflict_ckpt = tmp_path / "conflict.checkpoint.json"
    with conflict_ckpt.open("w", encoding="utf-8") as handle:
        dump_case_results((partial_cases[0],), handle)
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", forbid_load)
    with pytest.raises(ValueError, match="differs from --reuse-no-tool-cases"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--reuse-no-tool-cases",
                str(reuse_file),
                "--checkpoint",
                str(conflict_ckpt),
                "--output",
                str(tmp_path / "conflict_out.json"),
                "--max-generated-tokens",
                "256",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )


def test_cli_eval_and_collect_sharding_and_canonical_merge(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    import neural_compiler.eval.trajectories as trajectories_mod
    from neural_compiler.bridge.session import LiveSession
    from neural_compiler.eval import load_trajectories

    # 1. CLI sharding and merge validation guards fail fast.
    for bad_argv, expected_err in (
        (
            ["--run-eval", str(tmp_path / "t.json"), "--shard-index", "0"],
            "must be provided together",
        ),
        (
            [
                "--run-eval",
                str(tmp_path / "t.json"),
                "--shard-index",
                "2",
                "--num-shards",
                "2",
            ],
            "--shard-index must be in",
        ),
        (
            ["--merge-eval-shards", str(tmp_path / "s0.json")],
            "--merge-eval-shards requires --eval-tasks",
        ),
        (
            [
                "--merge-eval-shards",
                str(tmp_path / "s0.json"),
                "--eval-tasks",
                str(tmp_path / "t.json"),
                "--output",
                str(tmp_path / "out.json"),
                "--dump-transcripts",
                str(tmp_path / "tr.json"),
            ],
            "requires --merge-transcripts",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(bad_argv)
        assert exc.value.code == 2
        assert expected_err in capsys.readouterr().err

    tasks_file = tmp_path / "tasks4.json"
    export_task_cohort(
        tasks_file, families=("modular_exponentiation",), per_family=4, seed=9
    )
    with tasks_file.open(encoding="utf-8") as handle:
        tasks = load_tasks(handle)
    assert len(tasks) == 4
    expected_vals = []
    for task in tasks:
        assert isinstance(task.checker, IntegerChecker)
        expected_vals.append(task.checker.expected)

    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)

    def fake_exec(lang, code, policy, *, timeout=None):
        for val in expected_vals:
            if str(val) in code:
                return ExecutionResult("ok", f"{val}\n", "", 0)
        return ExecutionResult("ok", "0\n", "", 0)

    monkeypatch.setattr(runner_mod, "execute_program", fake_exec)
    monkeypatch.setattr(trajectories_mod, "execute_program", fake_exec)

    orig_init = LiveSession.__init__

    def _run_eval_shard(shard_idx: int) -> tuple[Path, Path]:
        shard_indices = [i for i in range(len(tasks)) if i % 2 == shard_idx]
        scripts = []
        for idx in shard_indices:
            val = expected_vals[idx]
            scripts.extend(
                [
                    f"Final answer: {val}<|im_end|>",
                    (
                        f"<tool_call>\n<function=run>\n<parameter=code>\nprint({val})\n"
                        f"</parameter>\n</function>\n</tool_call>Final answer: {val}<|im_end|>"
                    ),
                    (
                        f"<tool_call>\n<function=run>\n<parameter=code>\nprint({val})\n"
                        f"</parameter>\n</function>\n</tool_call>Final answer: {val}<|im_end|>"
                    ),
                ]
            )
        streams = iter(
            [iter(tokenizer.encode(s, add_special_tokens=False)) for s in scripts]
        )
        sessions = 0
        active = None

        def shard_init(self, model, prompt_ids, **kwargs):
            nonlocal sessions, active
            sessions += 1
            active = next(streams)
            orig_init(self, model, prompt_ids, **kwargs)

        monkeypatch.setattr(LiveSession, "__init__", shard_init)
        monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active))

        shard_out = tmp_path / f"cases.shard{shard_idx}.json"
        shard_ckpt = tmp_path / f"cases.ckpt.shard{shard_idx}.json"
        shard_tr = tmp_path / f"transcripts.shard{shard_idx}.json"
        rc = main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--shard-index",
                str(shard_idx),
                "--num-shards",
                "2",
                "--checkpoint",
                str(shard_ckpt),
                "--dump-transcripts",
                str(shard_tr),
                "--output",
                str(shard_out),
                "--max-generated-tokens",
                "256",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )
        assert rc == 0
        assert sessions == 6
        assert not shard_ckpt.exists()
        capsys.readouterr()
        return shard_out, shard_tr

    s0_out, s0_tr = _run_eval_shard(0)
    s1_out, s1_tr = _run_eval_shard(1)

    # 2. Merge shards (intentionally passing shard 1 before shard 0) and verify canonical order.
    merged_out = tmp_path / "merged_cases.json"
    merged_tr = tmp_path / "merged_transcripts.json"
    rc = main(
        [
            "--merge-eval-shards",
            str(s1_out),
            str(s0_out),
            "--eval-tasks",
            str(tasks_file),
            "--merge-transcripts",
            str(s1_tr),
            str(s0_tr),
            "--dump-transcripts",
            str(merged_tr),
            "--output",
            str(merged_out),
        ]
    )
    assert rc == 0
    merge_report = json.loads(capsys.readouterr().out)
    assert merge_report["paired_cases"] == 4

    with merged_out.open(encoding="utf-8") as handle:
        merged_cases = load_case_results(handle)
    assert len(merged_cases) == 12
    expected_keys = [
        (task.case_id, path)
        for task in tasks
        for path in ("no_tool", "python_tool", "current_best")
    ]
    assert [(c.case_id, c.path) for c in merged_cases] == expected_keys
    validate_references(tasks, merged_cases)

    t_rows = json.loads(merged_tr.read_text(encoding="utf-8"))["transcripts"]
    assert [(r["case_id"], r["path"]) for r in t_rows] == expected_keys

    # Duplicate or incomplete shards are rejected by --merge-eval-shards.
    with pytest.raises(ValueError, match="Duplicate case result"):
        main(
            [
                "--merge-eval-shards",
                str(s0_out),
                str(s0_out),
                "--eval-tasks",
                str(tasks_file),
                "--output",
                str(tmp_path / "dup.json"),
            ]
        )
    with pytest.raises(ValueError, match="Missing case result"):
        main(
            [
                "--merge-eval-shards",
                str(s0_out),
                "--eval-tasks",
                str(tasks_file),
                "--output",
                str(tmp_path / "missing.json"),
            ]
        )

    # 3. Sharded --collect-trajectories + --merge-trajectories preserve canonical task order.
    traj_shards = []
    for shard_idx in (0, 1):
        shard_indices = [i for i in range(len(tasks)) if i % 2 == shard_idx]
        scripts = [
            (
                f"<tool_call>\n<function=run>\n<parameter=code>\nprint({expected_vals[idx]})\n"
                f"</parameter>\n</function>\n</tool_call>Final answer: {expected_vals[idx]}<|im_end|>"
            )
            for idx in shard_indices
        ]
        streams = iter(
            [iter(tokenizer.encode(s, add_special_tokens=False)) for s in scripts]
        )
        active = None

        def collect_init(self, model, prompt_ids, **kwargs):
            nonlocal active
            active = next(streams)
            orig_init(self, model, prompt_ids, **kwargs)

        monkeypatch.setattr(LiveSession, "__init__", collect_init)
        monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active))

        shard_traj = tmp_path / f"traj.shard{shard_idx}.jsonl"
        rc = main(
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--shard-index",
                str(shard_idx),
                "--num-shards",
                "2",
                "--num-rollouts",
                "1",
                "--seed",
                "7",
                "--output",
                str(shard_traj),
                "--max-generated-tokens",
                "256",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
            ]
        )
        assert rc == 0
        capsys.readouterr()
        traj_shards.append(shard_traj)

    merged_traj_file = tmp_path / "merged_traj.jsonl"
    rc = main(
        [
            "--merge-trajectories",
            str(traj_shards[1]),
            str(traj_shards[0]),
            "--eval-tasks",
            str(tasks_file),
            "--output",
            str(merged_traj_file),
        ]
    )
    assert rc == 0
    traj_summary = json.loads(capsys.readouterr().out)
    assert traj_summary["shards"] == 2
    assert traj_summary["tasks"] == 4
    assert traj_summary["saved"] == 4
    with merged_traj_file.open(encoding="utf-8") as handle:
        merged_traj = load_trajectories(handle)
    assert [rec.case_id for rec in merged_traj] == [task.case_id for task in tasks]


def test_compute_bound_families_are_exact_disjoint_and_exportable() -> None:
    import math

    from neural_compiler.eval.families import (
        _divisor_sum_prefix_mod,
        _prime_sum_sieve,
        _totient_sum,
    )

    assert COMPUTE_BOUND_FAMILIES == (
        "prime_sum_sieve",
        "totient_sum",
        "divisor_sum_prefix",
    )
    assert set(COMPUTE_BOUND_FAMILIES).isdisjoint(SYNTHETIC_FAMILIES)
    assert set(COMPUTE_BOUND_FAMILIES).isdisjoint(HELD_OUT_FAMILIES)
    assert ALL_SYNTHETIC_FAMILIES == SYNTHETIC_FAMILIES + HELD_OUT_FAMILIES
    assert resolve_family_selection("compute_bound") == COMPUTE_BOUND_FAMILIES

    # Cross-check fast reference implementations against brute-force formulas on small N.
    for n in (1, 2, 3, 10, 37, 120):
        brute_primes = sum(
            k
            for k in range(2, n + 1)
            if all(k % d != 0 for d in range(2, math.isqrt(k) + 1))
        )
        assert _prime_sum_sieve(n) == brute_primes

        brute_phi = sum(
            sum(1 for a in range(1, k + 1) if math.gcd(a, k) == 1)
            for k in range(1, n + 1)
        )
        assert _totient_sum(n) == brute_phi

        mod = 1_000_000_007
        brute_sigma = (
            sum(
                sum(d for d in range(1, k + 1) if k % d == 0)
                for k in range(1, n + 1)
            )
            % mod
        )
        assert _divisor_sum_prefix_mod(n, mod) == brute_sigma

    for family in COMPUTE_BOUND_FAMILIES:
        batch_a = generate_family_tasks(family, count=2, seed=11)
        batch_b = generate_family_tasks(family, count=2, seed=11)
        batch_c = generate_family_tasks(family, count=2, seed=29)
        assert batch_a == batch_b
        assert [t.prompt for t in batch_a] != [t.prompt for t in batch_c]
        for task in batch_a:
            assert task.family == family
            assert isinstance(task.checker, IntegerChecker)
            assert task.checker(f"Final answer: {task.checker.expected}").correct
            assert not task.checker(
                f"Final answer: {task.checker.expected + 1}"
            ).correct

    buf = io.StringIO()
    suite = tuple(
        t
        for family in COMPUTE_BOUND_FAMILIES
        for t in generate_family_tasks(family, count=1, seed=5)
    )
    dump_tasks(suite, buf)
    buf.seek(0)
    assert load_tasks(buf) == suite


def test_compute_bound_dev_families_are_exact_disjoint_and_exportable() -> None:
    from neural_compiler.eval.families import (
        _divisor_count_prefix,
        _mobius_sum,
        _prime_factor_count_sum,
        _tribonacci_mod,
    )

    assert COMPUTE_BOUND_DEV_FAMILIES == (
        "prime_sum_sieve",
        "divisor_sum_prefix",
        "mobius_sum",
        "divisor_count_prefix",
        "prime_factor_count_sum",
        "tribonacci_mod",
    )
    assert set(COMPUTE_BOUND_DEV_FAMILIES).isdisjoint(SYNTHETIC_FAMILIES)
    assert set(COMPUTE_BOUND_DEV_FAMILIES).isdisjoint(HELD_OUT_FAMILIES)
    assert "totient_sum" not in COMPUTE_BOUND_DEV_FAMILIES
    assert resolve_family_selection("compute_bound_dev") == COMPUTE_BOUND_DEV_FAMILIES
    assert (
        resolve_family_selection("core,compute_bound_dev")
        == SYNTHETIC_FAMILIES + COMPUTE_BOUND_DEV_FAMILIES
    )

    def _brute_mobius(k: int) -> int:
        if k == 1:
            return 1
        rem = k
        factors = 0
        d = 2
        while d * d <= rem:
            if rem % d == 0:
                rem //= d
                factors += 1
                if rem % d == 0:
                    return 0
            d += 1
        if rem > 1:
            factors += 1
        return -1 if (factors % 2) else 1

    for n in (0, 1, 2, 3, 10, 37, 120):
        assert _mobius_sum(n) == sum(_brute_mobius(k) for k in range(1, n + 1))
        brute_d = sum(
            sum(1 for d in range(1, k + 1) if k % d == 0) for k in range(1, n + 1)
        )
        assert _divisor_count_prefix(n) == brute_d

        brute_omega = 0
        for k in range(2, n + 1):
            rem = k
            d = 2
            while d * d <= rem:
                if rem % d == 0:
                    brute_omega += 1
                    while rem % d == 0:
                        rem //= d
                d += 1
            if rem > 1:
                brute_omega += 1
        assert _prime_factor_count_sum(n) == brute_omega

    # Exercise Dirichlet hyperbola recursion in _mobius_sum (n > 4096).
    n_hyper = 5000
    mu_table = [1] * (n_hyper + 1)
    mu_table[0] = 0
    is_prime = [True] * (n_hyper + 1)
    for p in range(2, n_hyper + 1):
        if is_prime[p]:
            for mult in range(p, n_hyper + 1, p):
                is_prime[mult] = False
                mu_table[mult] = -mu_table[mult]
            p2 = p * p
            for mult in range(p2, n_hyper + 1, p2):
                mu_table[mult] = 0
    assert _mobius_sum(n_hyper) == sum(mu_table)

    for n, a, b, c, mod in (
        (0, 2, 3, 5, 1_000_000_007),
        (1, 2, 3, 5, 1_000_000_007),
        (2, 2, 3, 5, 1_000_000_007),
        (3, 2, 3, 5, 1_000_000_007),
        (25, 4, 1, 6, 998_244_353),
        (60, 5, 3, 2, 1_000_000_009),
    ):
        t0, t1, t2 = 0, 1 % mod, 1 % mod
        if n == 0:
            expected_t = t0
        elif n == 1:
            expected_t = t1
        elif n == 2:
            expected_t = t2
        else:
            for _ in range(3, n + 1):
                t0, t1, t2 = t1, t2, (a * t2 + b * t1 + c * t0) % mod
            expected_t = t2
        assert _tribonacci_mod(n, a, b, c, mod) == expected_t

    new_families = (
        "mobius_sum",
        "divisor_count_prefix",
        "prime_factor_count_sum",
        "tribonacci_mod",
    )
    for family in new_families:
        batch_a = generate_family_tasks(family, count=2, seed=17)
        batch_b = generate_family_tasks(family, count=2, seed=17)
        batch_c = generate_family_tasks(family, count=2, seed=41)
        assert batch_a == batch_b
        assert [t.prompt for t in batch_a] != [t.prompt for t in batch_c]
        for task in batch_a:
            assert task.family == family
            assert isinstance(task.checker, IntegerChecker)
            assert task.checker(f"Final answer: {task.checker.expected}").correct
            assert not task.checker(
                f"Final answer: {task.checker.expected + 1}"
            ).correct

    buf = io.StringIO()
    suite = tuple(
        t
        for family in new_families
        for t in generate_family_tasks(family, count=1, seed=9)
    )
    dump_tasks(suite, buf)
    buf.seek(0)
    assert load_tasks(buf) == suite


def test_cli_current_best_langs_routing_telemetry_and_legacy_records(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.bridge.session import LiveSession

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--current-best-langs", "python,c,dsl"])
    assert exc.value.code == 2
    assert "--current-best-langs requires --run-eval" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--run-eval",
                str(tmp_path / "tasks.json"),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "out.json"),
                "--current-best-lang",
                "c",
                "--current-best-langs",
                "python,c,dsl",
            ]
        )
    assert exc.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--gate-efficiency-on-correct"])
    assert exc.value.code == 2
    assert "--gate-efficiency-on-correct requires" in capsys.readouterr().err

    tasks = (
        Task("route-0", "gcd_lcm_pair", "Compute lcm(6, 10).", IntegerChecker(30)),
        Task("route-1", "divisor_sum", "Compute sum of divisors of 6.", IntegerChecker(12)),
    )
    tasks_file = tmp_path / "route_tasks.json"
    with tasks_file.open("w", encoding="utf-8") as handle:
        dump_tasks(tasks, handle)

    scripts = [
        # task 0: no_tool, python_tool, current_best (routes to dsl)
        "Final answer: 30<|im_end|>",
        (
            "<tool_call>\n<function=run>\n<parameter=code>\nprint(30)\n"
            "</parameter>\n</function>\n</tool_call>Final answer: 30<|im_end|>"
        ),
        (
            "<tool_call>\n<function=run>\n<parameter=language>\ndsl\n</parameter>\n"
            "<parameter=code>\nprint(lcm(6, 10))\n</parameter>\n</function>\n</tool_call>"
            "Final answer: 30<|im_end|>"
        ),
        # task 1: no_tool, python_tool, current_best (routes to python)
        "Final answer: 12<|im_end|>",
        (
            "<tool_call>\n<function=run>\n<parameter=code>\nprint(12)\n"
            "</parameter>\n</function>\n</tool_call>Final answer: 12<|im_end|>"
        ),
        (
            "<tool_call>\n<function=run>\n<parameter=language>\npython\n</parameter>\n"
            "<parameter=code>\nprint(1 + 2 + 3 + 6)\n</parameter>\n</function>\n</tool_call>"
            "Final answer: 12<|im_end|>"
        ),
    ]
    streams = iter(
        [iter(tokenizer.encode(script, add_special_tokens=False)) for script in scripts]
    )
    active = None
    orig_init = LiveSession.__init__

    def fake_init(self, model, prompt_ids, **kwargs):
        nonlocal active
        active = next(streams)
        orig_init(self, model, prompt_ids, **kwargs)

    monkeypatch.setattr(LiveSession, "__init__", fake_init)
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(active))
    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda *a, **kw: (tokenizer, hybrid_model.eval()),
    )
    monkeypatch.setattr(
        runner_mod,
        "load_local_causal_lm",
        lambda *a, **kw: (tokenizer, hybrid_model.eval()),
    )
    monkeypatch.setattr(
        runner_mod,
        "execute_program",
        lambda lang, code, policy, timeout=None: ExecutionResult(
            "ok", "30\n" if lang == "dsl" else "12\n"
        ),
    )

    out_file = tmp_path / "router_cases.json"
    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--current-best-langs",
            "python,dsl",
            "--constrain-tool-syntax",
            "--constrain-dsl-grammar",
            "--output",
            str(out_file),
            "--max-generated-tokens",
            "256",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["by_path"]["current_best"]["correct"] == 2
    assert report["by_path"]["current_best"]["calls_by_language"] == {
        "python": 1,
        "dsl": 1,
    }
    assert report["by_family"]["gcd_lcm_pair"]["current_best"][
        "calls_by_language"
    ] == {"dsl": 1}
    assert report["by_family"]["divisor_sum"]["current_best"][
        "calls_by_language"
    ] == {"python": 1}
    assert report["by_path"]["python_tool"]["calls_by_language"] == {"python": 2}

    with out_file.open(encoding="utf-8") as handle:
        loaded = load_case_results(handle)
    best_by_id = {r.case_id: r for r in loaded if r.path == "current_best"}
    assert best_by_id["route-0"].calls[0].language == "dsl"
    assert best_by_id["route-1"].calls[0].language == "python"

    # Legacy schema-v1 JSON lacking `CallRecord.language` still loads cleanly.
    raw_doc = json.loads(out_file.read_text(encoding="utf-8"))
    for case in raw_doc["cases"]:
        for call in case["calls"]:
            call.pop("language", None)
    legacy_loaded = load_case_results(io.StringIO(json.dumps(raw_doc)))
    assert all(
        call.language is None for row in legacy_loaded for call in row.calls
    )
    assert matched_report(legacy_loaded)["by_path"]["current_best"][
        "calls_by_language"
    ] == {}
    with pytest.raises(ValueError, match="Unsupported execution language"):
        CallRecord("ok", 0.01, 2, language="rust")  # type: ignore[arg-type]


def test_mixed_preset_family_selection_and_cli_merge_top_k_per_case(
    tmp_path: Path, capsys
) -> None:
    from neural_compiler.eval import (
        TrajectoryRecord,
        dump_trajectories,
        load_trajectories,
    )

    dev_mix = resolve_family_selection("core,prime_sum_sieve,divisor_sum_prefix")
    eval_mix = resolve_family_selection("held_out,totient_sum")
    assert dev_mix == SYNTHETIC_FAMILIES + ("prime_sum_sieve", "divisor_sum_prefix")
    assert eval_mix == HELD_OUT_FAMILIES + ("totient_sum",)
    assert set(dev_mix).isdisjoint(eval_mix)

    with pytest.raises(ValueError, match="duplicate"):
        resolve_family_selection("core,modular_exponentiation")
    with pytest.raises(ValueError, match="Unknown"):
        resolve_family_selection("core,not_a_family")

    tasks = (
        Task("m-0", "prime_sum_sieve", "Sum primes <= 10.", IntegerChecker(17)),
        Task("m-1", "gcd_lcm_pair", "Compute gcd(6, 9).", IntegerChecker(3)),
    )
    tasks_file = tmp_path / "tasks.json"
    with tasks_file.open("w", encoding="utf-8") as handle:
        dump_tasks(tasks, handle)

    def _rec(case_id: str, idx: int, reward: float, lang: str) -> TrajectoryRecord:
        return TrajectoryRecord(
            case_id=case_id,
            family="prime_sum_sieve" if case_id == "m-0" else "gcd_lcm_pair",
            path="current_best",
            rollout_index=idx,
            outcome="correct",
            reward=reward,
            token_ids=(1, 2, 3, 4),
            loss_mask=(0, 0, 1, 1),
            token_logprobs=(None, None, -0.1, -0.2),
            prompt_tokens=2,
            generated_tokens=2,
            injected_tokens=0,
            calls=(CallRecord("ok", 0.05, 4, 0.01, language=lang),),  # type: ignore[arg-type]
            answer="Final answer: 17",
            diagnostic="",
            elapsed_seconds=1.0,
        )

    shard_py = tmp_path / "py.jsonl"
    shard_c = tmp_path / "c.jsonl"
    shard_dsl = tmp_path / "dsl.jsonl"
    with shard_py.open("w", encoding="utf-8") as fh:
        dump_trajectories((_rec("m-0", 0, 0.70, "python"), _rec("m-1", 0, 0.85, "python")), fh)
    with shard_c.open("w", encoding="utf-8") as fh:
        dump_trajectories((_rec("m-0", 0, 0.94, "c"),), fh)
    with shard_dsl.open("w", encoding="utf-8") as fh:
        dump_trajectories((_rec("m-1", 0, 0.96, "dsl"),), fh)

    merged_out = tmp_path / "best_of_tiers.jsonl"
    rc = main(
        [
            "--merge-trajectories",
            str(shard_py),
            str(shard_c),
            str(shard_dsl),
            "--eval-tasks",
            str(tasks_file),
            "--top-k-per-case",
            "1",
            "--output",
            str(merged_out),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["saved"] == 2
    assert summary["calls_by_language"] == {"c": 1, "dsl": 1}
    with merged_out.open(encoding="utf-8") as handle:
        loaded = load_trajectories(handle)
    assert [(r.case_id, r.calls[0].language) for r in loaded] == [
        ("m-0", "c"),
        ("m-1", "dsl"),
    ]


def test_cli_loop_breaker_flag_guard_default_off_and_forwarding(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    import neural_compiler.eval.trajectories as traj_mod
    import neural_compiler.train as train_pkg
    from neural_compiler.eval.harness import EvaluationHarness
    from neural_compiler.train import OnlineGRPOConfig, OnlineGRPOSummary

    # 1. CLI guards reject invalid combinations cleanly.
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--loop-breaker"])
    assert exc.value.code == 2
    assert "--loop-breaker requires" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=1)

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "no_tool.jsonl"),
                "--path",
                "no_tool",
                "--loop-breaker",
            ]
        )
    assert exc.value.code == 2
    assert "--loop-breaker cannot be combined with --path no_tool" in capsys.readouterr().err

    # 2. Strict boolean validation across runner, trajectories, and OnlineGRPOConfig.
    with tasks_file.open(encoding="utf-8") as handle:
        loaded_tasks = load_tasks(handle)
    with pytest.raises(ValueError, match="loop_breaker must be a boolean"):
        runner_mod.run_matched_model(
            loaded_tasks,
            tokenizer,
            hybrid_model,
            loop_breaker=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="loop_breaker must be a boolean"):
        traj_mod.collect_trajectories(
            loaded_tasks,
            tokenizer,
            hybrid_model,
            loop_breaker=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="loop_breaker must be a boolean"):
        OnlineGRPOConfig(loop_breaker=1)  # type: ignore[arg-type]

    # 3. --run-eval defaults to loop_breaker=False and forwards --loop-breaker to EvaluationHarness.
    fake_loader = lambda ref, **kw: (tokenizer, hybrid_model)  # noqa: E731
    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", fake_loader)
    monkeypatch.setattr(runner_mod, "load_local_causal_lm", fake_loader)

    seen_harness_flags: list[bool] = []
    orig_harness_init = EvaluationHarness.__init__

    def spy_harness_init(self, *args, **kwargs):
        orig_harness_init(self, *args, **kwargs)
        seen_harness_flags.append(self._loop_breaker)

    monkeypatch.setattr(EvaluationHarness, "__init__", spy_harness_init)

    out_default = tmp_path / "eval_default.json"
    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_default),
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert seen_harness_flags == [False, False, False]
    capsys.readouterr()

    seen_harness_flags.clear()
    out_enabled = tmp_path / "eval_breaker.json"
    rc = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_enabled),
            "--loop-breaker",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    # no_tool stays False; python_tool and current_best receive loop_breaker=True.
    assert seen_harness_flags == [False, True, True]
    capsys.readouterr()

    # 4. --collect-trajectories defaults to False and forwards True to EvaluationHarness.
    seen_harness_flags.clear()
    rc = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "collect_default.jsonl"),
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert seen_harness_flags == [False]
    capsys.readouterr()

    seen_harness_flags.clear()
    rc = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "collect_breaker.jsonl"),
            "--loop-breaker",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    assert seen_harness_flags == [True]
    capsys.readouterr()

    # 5. --train-online-grpo defaults to False and forwards True into OnlineGRPOConfig.
    seen_grpo_flags: list[bool] = []

    def spy_online_grpo(tasks, tok, model, config, **kwargs):
        seen_grpo_flags.append(config.loop_breaker)
        return OnlineGRPOSummary(
            iterations=1,
            total_rollouts=0,
            total_steps=0,
            total_active_tokens=0,
            trainable_params=0,
            total_params=0,
            initial_mean_reward=0.0,
            final_mean_reward=0.0,
            lora_modules=(),
            history=(),
        )

    monkeypatch.setattr(train_pkg, "run_online_grpo", spy_online_grpo)
    for extra_flags in ([], ["--loop-breaker"]):
        rc = main(
            [
                "--train-online-grpo",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "grpo.safetensors"),
                *extra_flags,
            ]
        )
        assert rc == 0
        capsys.readouterr()
    assert seen_grpo_flags == [False, True]






