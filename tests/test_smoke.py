"""Baseline unit tests for neural_compiler primitives."""

from __future__ import annotations

import ctypes
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from neural_compiler import gdn_exact_read, gdn_exact_write, snap_bipolar
from neural_compiler.bridge import ExecutionResult
from neural_compiler.cli import main


def test_snap_bipolar_restores_drifted_bits() -> None:
    drifted = torch.tensor([0.94, -0.96, 1.05, -1.04, 0.25])
    snapped = snap_bipolar(drifted, eps=0.1)
    expected = torch.tensor([1.0, -1.0, 1.0, -1.0, 0.25])
    assert torch.allclose(snapped, expected)


def test_gdn_exact_write_and_read_without_crosstalk() -> None:
    state = torch.zeros((8, 16), dtype=torch.float32)
    val_a = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    val_b = torch.tensor([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0])

    state = gdn_exact_write(state, 3, val_a)
    state = gdn_exact_write(state, 11, val_b)

    assert torch.equal(gdn_exact_read(state, 3), val_a)
    assert torch.equal(gdn_exact_read(state, 11), val_b)
    assert torch.equal(gdn_exact_read(state, 0), torch.zeros(8))


def test_cli_version(capsys) -> None:
    rc = main(["--version"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "0.1.0" in captured.out


def test_cli_check_imports_and_native_flags(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    from neural_compiler import bridge

    clean = tmp_path / "clean.py"
    clean.write_text("import math\nprint(math.comb(10, 5))\n", encoding="utf-8")
    assert main(["--check-imports", str(clean)]) == 0
    clean_report = json.loads(capsys.readouterr().out)
    assert clean_report["compliant"] is True

    disallowed = tmp_path / "bad.py"
    disallowed.write_text("import subprocess\n", encoding="utf-8")
    assert main(["--check-imports", str(disallowed)]) == 1
    bad_report = json.loads(capsys.readouterr().out)
    assert bad_report["compliant"] is False
    assert bad_report["disallowed"] == [{"module": "subprocess", "line": 1}]

    recorded: list[tuple[str, str, float, str]] = []

    def fake_c(
        code: str, timeout: float = 20, *, compiler: str = "gcc"
    ) -> ExecutionResult:
        recorded.append(("c", code, timeout, compiler))
        return ExecutionResult("ok", stdout="42\n", returncode=0)

    def fake_asm(code: str, timeout: float = 20) -> ExecutionResult:
        recorded.append(("asm", code, timeout, ""))
        return ExecutionResult("compile_error", stderr="bad asm", returncode=1)

    monkeypatch.setattr(bridge, "run_c", fake_c)
    monkeypatch.setattr(bridge, "run_asm", fake_asm)

    c_file = tmp_path / "prog.c"
    c_file.write_text("int main(void){return 0;}", encoding="utf-8")
    assert main(["--timeout", "3.5", "--compiler", "tcc", "--run-c", str(c_file)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"

    asm_file = tmp_path / "solve.s"
    asm_file.write_text("ret", encoding="utf-8")
    assert main(["--timeout", "2.0", "--run-asm", str(asm_file)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "compile_error"
    assert recorded == [
        ("c", "int main(void){return 0;}", 3.5, "tcc"),
        ("asm", "ret", 2.0, ""),
    ]


@pytest.mark.parametrize(
    "runner,result",
    [
        ("run_wat", ExecutionResult("ok", "42\n", "", 0)),
        ("run_hex", ExecutionResult("timeout", "", "instruction limit", 3)),
    ],
)
@pytest.mark.parametrize("bounded", [False, True])
def test_cli_standalone_runtime_flags(
    monkeypatch, tmp_path: Path, capsys, runner, result, bounded
):
    from neural_compiler import bridge

    received = []

    def fake_runtime(code, timeout=20, **options):
        received.append((code, timeout, options))
        return result

    monkeypatch.setattr(bridge, runner, fake_runtime)
    source = tmp_path / "program"
    source.write_bytes(b"fixture\r\n")
    action = "--" + runner.replace("_", "-")
    flag, keyword = (
        ("--wat-fuel", "fuel")
        if runner == "run_wat"
        else ("--hex-max-insns", "max_insns")
    )
    arguments = [flag, "17"] if bounded else []
    assert main(["--timeout", "2.5", *arguments, action, str(source)]) == (
        0 if result.status == "ok" else 1
    )
    assert received == [("fixture\n", 2.5, {keyword: 17} if bounded else {})]
    assert json.loads(capsys.readouterr().out) == {
        "status": result.status,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
    }


@pytest.mark.parametrize(
    "flag,action,counter",
    [
        ("--wat-fuel", "--run-wat", ctypes.c_uint64),
        ("--hex-max-insns", "--run-hex", ctypes.c_size_t),
    ],
)
@pytest.mark.parametrize("overflow", [False, True])
def test_cli_runtime_work_limits_fail_before_file_access(
    tmp_path: Path, monkeypatch, flag, action, counter, overflow
):
    value = 1 << (8 * ctypes.sizeof(counter)) if overflow else 0
    monkeypatch.setattr(
        Path,
        "open",
        lambda *args, **kwargs: pytest.fail("Invalid work limit read a file"),
    )
    with pytest.raises(ValueError, match=rf"{flag}.*(positive integer|counter)"):
        main([flag, str(value), action, str(tmp_path / "absent")])


@pytest.mark.parametrize(
    "flag,action,required",
    [
        ("--wat-fuel", "--run-hex", "--run-wat"),
        ("--hex-max-insns", "--run-wat", "--run-hex"),
    ],
)
def test_cli_runtime_work_options_require_matching_action(
    tmp_path: Path, capsys, flag, action, required
):
    with pytest.raises(SystemExit) as error:
        main([flag, "17", action, str(tmp_path / "absent")])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{flag} requires {required}" in captured.err


@pytest.mark.parametrize(
    "with_tasks,serving,check_logits,with_development",
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, False, False, True),
        (False, True, False, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, True, True),
    ],
)
def test_cli_replays_failed_cases_without_execution(
    monkeypatch,
    tmp_path: Path,
    capsys,
    with_tasks,
    serving,
    check_logits,
    with_development,
):
    from neural_compiler import bridge
    from neural_compiler.bridge.session import LiveSession
    from neural_compiler.eval import (
        ALL_SERVING_MODES,
        CaseResult,
        IntegerChecker,
        ServingCaseResult,
        Task,
        dump_case_results,
        dump_serving_results,
        dump_tasks,
        matched_report,
        summarize_serving,
    )

    def forbid_execution(*args, **kwargs):
        raise AssertionError("Evidence replay must not execute a model or program")

    for name in ("run_python", "run_c", "run_asm"):
        monkeypatch.setattr(bridge, name, forbid_execution)
    monkeypatch.setattr(LiveSession, "__init__", forbid_execution)
    rows = tuple(
        CaseResult(
            "case",
            "synthetic",
            path,
            "wrong_answer",
            "Mismatch",
            "Final answer: 0",
            2,
            3,
            0,
            (),
        )
        for path in ("no_tool", "python_tool", "current_best")
    )
    evidence = tmp_path / "cases.json"
    if serving:
        serving_rows = tuple(
            ServingCaseResult(
                mode,
                rows[1],
                (1, 2, 3),
                torch.tensor(
                    [[-float("inf"), 1.0 if check_logits else float("nan"), 1.25]]
                ),
                3 + index,
                64 if index == 1 else 0,
                index,
                1,
                0,
                logit_prefix_tokens=2,
            )
            for index, mode in enumerate(ALL_SERVING_MODES)
        )
        with evidence.open("w", encoding="utf-8") as destination:
            dump_serving_results(serving_rows, destination)
        arguments = ["--serving-report", str(evidence)]
        report = summarize_serving(serving_rows)
    else:
        with evidence.open("w", encoding="utf-8") as destination:
            dump_case_results(rows, destination)
        arguments = ["--eval-report", str(evidence)]
        report = matched_report(rows)
    expected = json.loads(json.dumps(report, allow_nan=False))
    if with_tasks:
        specification = tmp_path / "tasks.json"
        task = Task("case", "synthetic", "A unit fixture.", IntegerChecker(42))
        with specification.open("w", encoding="utf-8") as destination:
            dump_tasks([task], destination)
        arguments.extend(["--eval-tasks", str(specification)])
        expected["reference_validation"] = {
            "tasks": 1,
            "records": 3,
            "answer_checks": 3,
            "task_text_checks": 0,
            "nonfinal_records": 0,
        }
    if with_development:
        development = tmp_path / "development.json"
        with development.open("w", encoding="utf-8") as destination:
            dump_tasks(
                [
                    Task(
                        "development",
                        "development",
                        "A unit fixture.",
                        IntegerChecker(99),
                    )
                ],
                destination,
            )
        arguments.extend(["--eval-development-tasks", str(development)])
        expected["task_overlap"] = {
            "development_tasks": 1,
            "evaluation_tasks": 1,
            "overlapping_case_ids": [],
            "overlapping_families": [],
            "evaluation_prompt_overlap_ids": ["case"],
        }
    if check_logits:
        arguments.append("--check-serving-logits")
        expected["logit_validation"] = {
            "cases": 1,
            "full_reprefill_comparisons": 2,
            "cache_live_exact_pairs": 1,
            "atol": 1e-6,
            "rtol": 1e-5,
        }
    reconstructions = 0
    frombuffer = torch.frombuffer

    def count_reconstruction(*args, **kwargs):
        nonlocal reconstructions
        reconstructions += 1
        return frombuffer(*args, **kwargs)

    monkeypatch.setattr(torch, "frombuffer", count_reconstruction)
    assert main(arguments) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == expected
    assert captured.err == ""
    assert reconstructions == (len(ALL_SERVING_MODES) if check_logits else 0)


def test_cli_rejects_invalid_evidence_without_report(tmp_path: Path, capsys):
    evidence = tmp_path / "invalid.json"
    evidence.write_text('{"schema_version":2,"cases":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported evidence schema_version"):
        main(["--eval-report", str(evidence)])
    assert capsys.readouterr().out == ""


def test_cli_rejects_incomplete_pairing_without_report(tmp_path: Path, capsys):
    from neural_compiler.eval import CaseResult, dump_case_results

    evidence = tmp_path / "incomplete.json"
    record = CaseResult(
        "case", "synthetic", "no_tool", "correct", "", "42", 1, 1, 0, ()
    )
    with evidence.open("w", encoding="utf-8") as destination:
        dump_case_results([record], destination)
    with pytest.raises(ValueError, match="Missing baseline/current-best result"):
        main(["--eval-report", str(evidence)])
    assert capsys.readouterr().out == ""


def test_cli_eval_tasks_requires_report_before_file_access(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--eval-tasks", str(tmp_path / "absent.json")])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "--eval-tasks requires --eval-report" in captured.err


def test_cli_reference_mismatch_never_prints_a_report(tmp_path: Path, capsys):
    from neural_compiler.eval import (
        CaseResult,
        IntegerChecker,
        Task,
        dump_case_results,
        dump_tasks,
    )

    evidence, specification = tmp_path / "cases.json", tmp_path / "tasks.json"
    rows = [
        CaseResult(
            "case", "synthetic", path, "correct", "", "Final answer: 0", 1, 3, 0, ()
        )
        for path in ("no_tool", "python_tool", "current_best")
    ]
    with evidence.open("w", encoding="utf-8") as destination:
        dump_case_results(rows, destination)
    task = Task("case", "synthetic", "A unit fixture.", IntegerChecker(42))
    with specification.open("w", encoding="utf-8") as destination:
        dump_tasks([task], destination)
    with pytest.raises(ValueError, match="Recorded outcome differs from reference"):
        main(["--eval-report", str(evidence), "--eval-tasks", str(specification)])
    assert capsys.readouterr().out == ""


def test_cli_rejects_unpaired_serving_without_report(tmp_path: Path, capsys):
    from neural_compiler.eval import (
        CaseResult,
        ServingCaseResult,
        dump_serving_results,
    )

    case = CaseResult("a", "unit", "python_tool", "correct", "", "42", 1, 3, 0, ())
    first = ServingCaseResult("live_pause_resume", case, (), None, 3, 0, 0, 0, 0)
    rows = [
        first,
        replace(first, mode="prefix_cached_resubmission"),
        replace(first, case=replace(case, case_id="b")),
    ]
    evidence = tmp_path / "unpaired.json"
    with evidence.open("w", encoding="utf-8") as destination:
        dump_serving_results(rows, destination)
    with pytest.raises(ValueError, match="Missing serving modes for b"):
        main(["--serving-report", str(evidence)])
    assert capsys.readouterr().out == ""


def test_cli_logit_mismatch_never_prints_a_report(tmp_path: Path, capsys):
    from neural_compiler.eval import (
        CaseResult,
        ServingCaseResult,
        dump_serving_results,
    )

    case = CaseResult("case", "unit", "python_tool", "correct", "", "42", 1, 3, 0, ())
    reference = ServingCaseResult(
        "full_reprefill_resubmission",
        case,
        (1, 2, 3),
        torch.tensor([[0.0, 1.0]]),
        3,
        0,
        0,
        0,
        0,
        logit_prefix_tokens=2,
    )
    live = replace(
        reference,
        mode="live_pause_resume",
        final_logits=torch.tensor([[2e-6, 1.0]]),
    )
    evidence = tmp_path / "mismatched.json"
    with evidence.open("w", encoding="utf-8") as destination:
        dump_serving_results([reference, live], destination)
    with pytest.raises(ValueError, match="Logits differ from full reprefill"):
        main(["--serving-report", str(evidence), "--check-serving-logits"])
    assert capsys.readouterr().out == ""


def test_cli_logit_checks_require_serving_report_before_file_access(
    tmp_path: Path, capsys
):
    absent = str(tmp_path / "absent")
    for action in (
        [],
        ["--version"],
        ["--eval-report", absent],
        ["--run-python", absent],
    ):
        with pytest.raises(SystemExit) as error:
            main([*action, "--check-serving-logits"])
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--check-serving-logits requires --serving-report" in captured.err


def test_cli_development_tasks_require_references_before_file_access(
    tmp_path: Path, capsys
):
    absent = str(tmp_path / "absent.json")
    for action in (
        [],
        ["--version"],
        ["--eval-report", absent],
        ["--serving-report", absent],
    ):
        with pytest.raises(SystemExit) as error:
            main([*action, "--eval-development-tasks", absent])
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--eval-development-tasks requires --eval-tasks" in captured.err


def test_cli_invalid_development_tasks_never_print_a_report(tmp_path: Path, capsys):
    from neural_compiler.eval import (
        CaseResult,
        IntegerChecker,
        Task,
        dump_case_results,
        dump_tasks,
    )

    evidence = tmp_path / "cases.json"
    specification = tmp_path / "tasks.json"
    development = tmp_path / "development.json"
    rows = [
        CaseResult("case", "unit", path, "correct", "", "Final answer: 42", 1, 1, 0, ())
        for path in ("no_tool", "python_tool", "current_best")
    ]
    with evidence.open("w", encoding="utf-8") as destination:
        dump_case_results(rows, destination)
    with specification.open("w", encoding="utf-8") as destination:
        dump_tasks(
            [Task("case", "unit", "A fixture.", IntegerChecker(42))], destination
        )
    development.write_text('{"schema_version":2,"tasks":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported.*schema_version"):
        main(
            [
                "--eval-report",
                str(evidence),
                "--eval-tasks",
                str(specification),
                "--eval-development-tasks",
                str(development),
            ]
        )
    assert capsys.readouterr().out == ""


def test_gpu_pipeline_script_dry_run_cohorts_and_argument_guards(tmp_path: Path):
    import os
    import shlex
    import shutil
    import subprocess
    import sys

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash unavailable on runner")
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_qwen35_pipeline.sh"
    assert script.is_file()

    env = {**os.environ, "PYTHON_BIN": sys.executable}

    # 1. --help succeeds without touching disk or models.
    help_proc = subprocess.run(
        [bash, str(script), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--stages" in help_proc.stdout
    assert "--gradient-checkpointing" in help_proc.stdout
    assert "--loop-breaker" in help_proc.stdout
    assert "--llama-server-url" in help_proc.stdout
    assert "--llama-server-grammar" in help_proc.stdout
    assert "--max-wall-hours" in help_proc.stdout

    # 2. --dry-run prints all expected CLI stages and stays offline by default.
    run_dir = tmp_path / "dry_run"
    dry_proc = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--model",
            "/local/qwen35-4b",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    out = dry_proc.stdout
    assert "--export-tasks" in out
    assert "--run-eval" in out
    assert "--collect-trajectories" in out
    assert "--train-sft" in out
    assert "--train-online-grpo" in out
    assert "--gradient-checkpointing" in out
    assert "--current-best-lang dsl" in out
    assert "--constrain-tool-syntax" in out
    assert "--dump-transcripts" in out
    assert "baseline_transcripts.json" in out
    assert "grpo_transcripts.json" in out
    assert "dsl_eval_transcripts.json" in out
    assert "baseline_cases.checkpoint.json" in out
    assert "grpo_cases.checkpoint.json" in out
    assert "dsl_eval_cases.checkpoint.json" in out
    dsl_lines = [
        line
        for line in out.splitlines()
        if "--run-eval" in line and "--current-best-lang dsl" in line
    ]
    assert len(dsl_lines) == 1
    dsl_tokens = shlex.split(dsl_lines[0])
    assert dsl_tokens[dsl_tokens.index("--reuse-no-tool-cases") + 1].endswith(
        "grpo_cases.json"
    )
    assert dsl_tokens[dsl_tokens.index("--reuse-python-cases") + 1].endswith(
        "grpo_cases.json"
    )
    assert dsl_tokens[dsl_tokens.index("--checkpoint") + 1].endswith(
        "dsl_eval_cases.checkpoint.json"
    )
    grpo_lines = [
        line for line in out.splitlines() if "--train-online-grpo" in line
    ]
    assert len(grpo_lines) == 1
    grpo_tokens = shlex.split(grpo_lines[0])
    assert grpo_tokens[grpo_tokens.index("--languages") + 1] == "python,c"
    assert grpo_tokens[grpo_tokens.index("--path") + 1] == "current_best"
    assert "--lr 5e-5" in out
    assert "--eval-report" in out
    assert "--allow-download" not in out
    assert "--loop-breaker" not in out
    assert "--llama-server-url" not in out
    assert "--llama-server-grammar" not in out
    assert "--max-wall-hours" not in out
    assert not run_dir.exists()

    # 3. Unknown stage or option fails cleanly with exit code 2.
    bad_stage = subprocess.run(
        [bash, str(script), "--dry-run", "--stages", "bogus"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_stage.returncode == 2
    assert "unknown stage" in bad_stage.stderr

    bad_prompt = subprocess.run(
        [bash, str(script), "--dry-run", "--prompt-mode", "bogus"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_prompt.returncode == 2
    assert "unsupported --prompt-mode" in bad_prompt.stderr

    compiler_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--prompt-mode",
            "compiler",
            "--stages",
            "baseline,collect,grpo",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert compiler_dry.returncode == 0, compiler_dry.stderr
    assert "--prompt-mode compiler" in compiler_dry.stdout

    bad_grpo_lang = subprocess.run(
        [bash, str(script), "--dry-run", "--grpo-languages", "rust"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_grpo_lang.returncode == 2
    assert "unsupported language" in bad_grpo_lang.stderr

    bad_penalty = subprocess.run(
        [bash, str(script), "--dry-run", "--length-penalty", "-0.01"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_penalty.returncode == 2
    assert "unsupported --length-penalty" in bad_penalty.stderr

    bad_exec_penalty = subprocess.run(
        [bash, str(script), "--dry-run", "--exec-penalty", "-0.1"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_exec_penalty.returncode == 2
    assert "unsupported --exec-penalty" in bad_exec_penalty.stderr

    grpo_custom_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--grpo-languages",
            "c",
            "--length-penalty",
            "0.0005",
            "--exec-penalty",
            "0.05",
            "--stages",
            "collect,grpo",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert grpo_custom_dry.returncode == 0, grpo_custom_dry.stderr
    assert "--languages c" in grpo_custom_dry.stdout
    assert "--path current_best" in grpo_custom_dry.stdout
    assert "--compiler tcc" in grpo_custom_dry.stdout
    assert "--length-penalty 0.0005" in grpo_custom_dry.stdout
    assert "--exec-penalty 0.05" in grpo_custom_dry.stdout

    # Standalone dsl_eval without eval stage or existing grpo_cases.json omits --reuse-no-tool-cases.
    dsl_only_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "dsl_eval",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert dsl_only_dry.returncode == 0, dsl_only_dry.stderr
    assert "--reuse-no-tool-cases" not in dsl_only_dry.stdout
    assert "--reuse-python-cases" not in dsl_only_dry.stdout

    # Opt-in grammar-constrained DSL A/B stage (`dsl_eval_constrained`) and `--constrain-dsl-grammar`.
    dsl_constr_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "eval,dsl_eval,dsl_eval_constrained,summary",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert dsl_constr_dry.returncode == 0, dsl_constr_dry.stderr
    constr_lines = [
        line
        for line in dsl_constr_dry.stdout.splitlines()
        if "dsl_constrained_cases.json" in line and "--run-eval" in line
    ]
    assert len(constr_lines) == 1, dsl_constr_dry.stdout
    assert "--constrain-dsl-grammar" in constr_lines[0]
    assert "--constrain-tool-syntax" in constr_lines[0]
    assert "--reuse-no-tool-cases" in constr_lines[0]
    assert "--reuse-python-cases" in constr_lines[0]
    assert "replay_dsl_constrained.json" in dsl_constr_dry.stdout

    # Opt-in autonomous multi-tier routing stage (`router_eval`) + `--gate-efficiency-on-correct`.
    router_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "grpo,eval,router_eval,summary",
            "--router-languages",
            "python,c,dsl",
            "--constrain-dsl-grammar",
            "--gate-efficiency-on-correct",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert router_dry.returncode == 0, router_dry.stderr
    router_lines = [
        line
        for line in router_dry.stdout.splitlines()
        if "router_eval_cases.json" in line and "--run-eval" in line
    ]
    assert len(router_lines) == 1, router_dry.stdout
    router_tokens = shlex.split(router_lines[0])
    assert (
        router_tokens[router_tokens.index("--current-best-langs") + 1]
        == "python,c,dsl"
    )
    assert "--constrain-dsl-grammar" in router_tokens
    assert "--reuse-no-tool-cases" in router_tokens
    assert "--reuse-python-cases" in router_tokens
    assert "--gate-efficiency-on-correct" in router_dry.stdout
    assert "replay_router_eval.json" in router_dry.stdout

    # Best-of-Tiers router SFT + mixed compute_bound cohorts + compact `--prompt-mode router`.
    router_sft_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "cohorts,collect,sft,grpo,router_eval,summary",
            "--dev-families",
            "core,prime_sum_sieve,divisor_sum_prefix",
            "--eval-families",
            "held_out,totient_sum",
            "--prompt-mode",
            "router",
            "--sft-languages",
            "dsl,c,python",
            "--router-sft",
            "--grpo-languages",
            "python,c,dsl",
            "--router-languages",
            "python,c,dsl",
            "--constrain-dsl-grammar",
            "--gate-efficiency-on-correct",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert router_sft_dry.returncode == 0, router_sft_dry.stderr
    dev_export_lines = [
        line
        for line in router_sft_dry.stdout.splitlines()
        if "--export-tasks" in line and "logs/export_dev.json" in line
    ]
    eval_export_lines = [
        line
        for line in router_sft_dry.stdout.splitlines()
        if "--export-tasks" in line and "logs/export_eval.json" in line
    ]
    assert len(dev_export_lines) == 1 and len(eval_export_lines) == 1
    dev_tokens = shlex.split(dev_export_lines[0])
    eval_tokens = shlex.split(eval_export_lines[0])
    assert (
        dev_tokens[dev_tokens.index("--families") + 1]
        == "core,prime_sum_sieve,divisor_sum_prefix"
    )
    assert eval_tokens[eval_tokens.index("--families") + 1] == "held_out,totient_sum"

    collect_lines = [
        line
        for line in router_sft_dry.stdout.splitlines()
        if "--collect-trajectories" in line
    ]
    assert len(collect_lines) == 3, router_sft_dry.stdout
    forced_langs = []
    for cl in collect_lines:
        ctoks = shlex.split(cl)
        assert ctoks[ctoks.index("--languages") + 1] == "dsl,c,python"
        assert ctoks[ctoks.index("--prompt-mode") + 1] == "router"
        assert ctoks[ctoks.index("--path") + 1] == "current_best"
        forced_langs.append(ctoks[ctoks.index("--force-language") + 1])
    assert forced_langs == ["dsl", "c", "python"]

    merge_lines = [
        line
        for line in router_sft_dry.stdout.splitlines()
        if "--merge-trajectories" in line
    ]
    assert len(merge_lines) == 1
    merge_tokens = shlex.split(merge_lines[0])
    assert merge_tokens[merge_tokens.index("--top-k-per-case") + 1] == "1"

    bad_router_sft = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--sft-languages",
            "dsl",
            "--router-sft",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_router_sft.returncode == 2
    assert "--router-sft requires at least two languages" in bad_router_sft.stderr

    # 3c. v5 routing-token SFT weighting + opt-in sft_router_probe dry-run checks.
    v5_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "sft,sft_router_probe,grpo",
            "--prompt-mode",
            "router",
            "--routing-token-weight",
            "20.0",
            "--sft-probe-per-family",
            "4",
            "--require-multitier-sft",
            "--grpo-languages",
            "python,c,dsl",
            "--exec-penalty",
            "0.25",
            "--length-penalty",
            "0.0001",
            "--gate-efficiency-on-correct",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert v5_dry.returncode == 0, v5_dry.stderr
    sft_lines = [line for line in v5_dry.stdout.splitlines() if "--train-sft" in line]
    assert len(sft_lines) == 1, v5_dry.stdout
    sft_tokens = shlex.split(sft_lines[0])
    assert sft_tokens[sft_tokens.index("--routing-token-weight") + 1] == "20.0"

    probe_lines = [
        line
        for line in v5_dry.stdout.splitlines()
        if "--collect-trajectories" in line and "sft_router_probe.jsonl" in line
    ]
    assert len(probe_lines) == 1, v5_dry.stdout
    probe_tokens = shlex.split(probe_lines[0])
    assert probe_tokens[probe_tokens.index("--max-tasks-per-family") + 1] == "4"
    assert probe_tokens[probe_tokens.index("--num-rollouts") + 1] == "1"
    assert probe_tokens[probe_tokens.index("--temperature") + 1] == "0.0"
    assert probe_tokens[probe_tokens.index("--languages") + 1] == "python,c,dsl"
    assert probe_tokens[probe_tokens.index("--path") + 1] == "current_best"
    assert "--lora" in probe_tokens

    # 3e. v6 dry-run: dev-per-family, compute_bound_dev, exec-grace-seconds,
    #     collect caps, sft-dsl-families, recovery-families, reuse-no-tool-cases,
    #     collect-timeout-recovery, router_plan, and greedy sft_router_probe.
    reused_no_tool = tmp_path / "prev_no_tool_cases.json"
    v6_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--run-dir",
            str(run_dir),
            "--stages",
            "cohorts,collect,sft,sft_router_probe,grpo,router_eval",
            "--dev-families",
            "core,compute_bound_dev",
            "--eval-families",
            "held_out,totient_sum",
            "--dev-per-family",
            "16",
            "--per-family",
            "20",
            "--prompt-mode",
            "router_plan",
            "--sft-languages",
            "dsl,c,python",
            "--sft-dsl-families",
            "modular_exponentiation,binomial_coefficient,linear_congruence,recurrence_prefix",
            "--collect-max-calls",
            "2",
            "--collect-timeout",
            "6",
            "--router-sft",
            "--collect-timeout-recovery",
            "--recovery-first-call-timeout",
            "1.5",
            "--recovery-max-tasks-per-family",
            "3",
            "--recovery-families",
            "compute_bound_dev",
            "--reuse-no-tool-cases",
            str(reused_no_tool),
            "--routing-token-weight",
            "25.0",
            "--sft-probe-temperature",
            "0.0",
            "--grpo-languages",
            "python,c,dsl",
            "--length-penalty",
            "0.0",
            "--exec-penalty",
            "0.25",
            "--exec-grace-seconds",
            "0.25",
            "--gate-efficiency-on-correct",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert v6_dry.returncode == 0, v6_dry.stderr
    v6_dev_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--export-tasks" in line and "export_dev.json" in line
    ]
    v6_eval_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--export-tasks" in line and "export_eval.json" in line
    ]
    assert len(v6_dev_lines) == 1 and len(v6_eval_lines) == 1, v6_dry.stdout
    v6_dev_toks = shlex.split(v6_dev_lines[0])
    v6_eval_toks = shlex.split(v6_eval_lines[0])
    assert v6_dev_toks[v6_dev_toks.index("--families") + 1] == "core,compute_bound_dev"
    assert v6_dev_toks[v6_dev_toks.index("--per-family") + 1] == "16"
    assert v6_eval_toks[v6_eval_toks.index("--families") + 1] == "held_out,totient_sum"
    assert v6_eval_toks[v6_eval_toks.index("--per-family") + 1] == "20"

    v6_dsl_collect_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--collect-trajectories" in line and "collect_sft_dsl.json" in line
    ]
    v6_c_collect_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--collect-trajectories" in line and "collect_sft_c.json" in line
    ]
    assert len(v6_dsl_collect_lines) == 1 and len(v6_c_collect_lines) == 1, v6_dry.stdout
    v6_dsl_toks = shlex.split(v6_dsl_collect_lines[0])
    v6_c_toks = shlex.split(v6_c_collect_lines[0])
    assert v6_dsl_toks[v6_dsl_toks.index("--max-calls") + 1] == "2"
    assert v6_dsl_toks[v6_dsl_toks.index("--timeout") + 1] == "6"
    assert (
        v6_dsl_toks[v6_dsl_toks.index("--families") + 1]
        == "modular_exponentiation,binomial_coefficient,linear_congruence,recurrence_prefix"
    )
    assert v6_c_toks[v6_c_toks.index("--max-calls") + 1] == "2"
    assert v6_c_toks[v6_c_toks.index("--timeout") + 1] == "6"
    assert "--families" not in v6_c_toks

    v6_rec_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--collect-trajectories" in line and "--timeout-recovery-only" in line
    ]
    assert len(v6_rec_lines) == 1, v6_dry.stdout
    v6_rec_toks = shlex.split(v6_rec_lines[0])
    assert v6_rec_toks[v6_rec_toks.index("--prompt-mode") + 1] == "router_plan"
    assert v6_rec_toks[v6_rec_toks.index("--families") + 1] == "compute_bound_dev"
    assert v6_rec_toks[v6_rec_toks.index("--max-calls") + 1] == "5"
    assert v6_rec_toks[v6_rec_toks.index("--timeout") + 1] == "20"
    assert v6_rec_toks[v6_rec_toks.index("--force-language") + 1] == "python"
    assert v6_rec_toks[v6_rec_toks.index("--retry-language") + 1] == "c"
    assert v6_rec_toks[v6_rec_toks.index("--first-call-timeout") + 1] == "1.5"
    assert v6_rec_toks[v6_rec_toks.index("--max-tasks-per-family") + 1] == "3"
    assert v6_rec_toks[v6_rec_toks.index("--exec-grace-seconds") + 1] == "0.25"
    assert v6_rec_toks[v6_rec_toks.index("--top-k-per-case") + 1] == "1"

    v6_merge_lines = [
        line for line in v6_dry.stdout.splitlines() if "--merge-trajectories" in line
    ]
    assert len(v6_merge_lines) == 2, v6_dry.stdout
    assert "sft_trajectories.best.jsonl" in v6_merge_lines[1]
    assert "sft_trajectories.timeout_recovery.jsonl" in v6_merge_lines[1]

    v6_probe_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--collect-trajectories" in line and "sft_router_probe.jsonl" in line
    ]
    assert len(v6_probe_lines) == 1, v6_dry.stdout
    v6_probe_toks = shlex.split(v6_probe_lines[0])
    assert v6_probe_toks[v6_probe_toks.index("--temperature") + 1] == "0.0"
    assert v6_probe_toks[v6_probe_toks.index("--exec-grace-seconds") + 1] == "0.25"
    assert v6_probe_toks[v6_probe_toks.index("--prompt-mode") + 1] == "router_plan"

    v6_router_eval_lines = [
        line
        for line in v6_dry.stdout.splitlines()
        if "--run-eval" in line and "router_eval_report.json" in line
    ]
    assert len(v6_router_eval_lines) == 1, v6_dry.stdout
    v6_router_eval_toks = shlex.split(v6_router_eval_lines[0])
    assert v6_router_eval_toks[v6_router_eval_toks.index("--max-calls") + 1] == "5"
    assert v6_router_eval_toks[v6_router_eval_toks.index("--timeout") + 1] == "20"
    assert (
        v6_router_eval_toks[v6_router_eval_toks.index("--reuse-no-tool-cases") + 1]
        == str(reused_no_tool)
    )

    # 3d. Offline verification of sft_router_probe per-family logging & --require-multitier-sft gate.
    probe_dir = tmp_path / "probe_gate_run"
    (probe_dir / "logs").mkdir(parents=True, exist_ok=True)
    probe_log = probe_dir / "logs" / "sft_router_probe.json"
    probe_traj = probe_dir / "sft_router_probe.jsonl"
    probe_traj.write_text(
        json.dumps({"family": "binomial_coefficient", "calls": [{"language": "dsl"}]})
        + "\n"
        + json.dumps({"family": "divisor_sum_prefix", "calls": [{"language": "c"}]})
        + "\n",
        encoding="utf-8",
    )
    probe_log.write_text(
        json.dumps(
            {
                "saved": 2,
                "correct": 2,
                "mean_reward": 0.95,
                "calls_by_language": {"c": 1, "dsl": 1},
            }
        ),
        encoding="utf-8",
    )
    probe_ok = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(probe_dir),
            "--resume",
            "--stages",
            "sft_router_probe",
            "--require-multitier-sft",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert probe_ok.returncode == 0, probe_ok.stderr
    assert "Post-SFT router probe by family:" in probe_ok.stdout
    assert "binomial_coefficient: {'dsl': 1}" in probe_ok.stdout
    assert "divisor_sum_prefix: {'c': 1}" in probe_ok.stdout
    updated_probe_log = json.loads(probe_log.read_text(encoding="utf-8"))
    assert updated_probe_log["calls_by_family_language"] == {
        "binomial_coefficient": {"dsl": 1},
        "divisor_sum_prefix": {"c": 1},
    }
    probe_timings = json.loads(
        (probe_dir / "logs" / "stage_timings.json").read_text(encoding="utf-8")
    )
    assert probe_timings["order"] == ["sft_router_probe"]
    assert probe_timings["stages"]["sft_router_probe"]["status"] == "skipped"

    probe_log.write_text(
        json.dumps(
            {
                "saved": 2,
                "correct": 2,
                "mean_reward": 0.90,
                "calls_by_language": {"python": 2},
            }
        ),
        encoding="utf-8",
    )
    probe_fail = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(probe_dir),
            "--resume",
            "--stages",
            "sft_router_probe",
            "--require-multitier-sft",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert probe_fail.returncode == 1
    assert "--require-multitier-sft failed" in probe_fail.stderr
    probe_fail_timings = json.loads(
        (probe_dir / "logs" / "stage_timings.json").read_text(encoding="utf-8")
    )
    assert probe_fail_timings["stages"]["sft_router_probe"]["status"] == "failed"

    # 4. Real offline execution of the `cohorts` stage exports disjoint schema-v1 JSON.
    cohort_dir = tmp_path / "cohort_run"
    cohort_proc = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(cohort_dir),
            "--stages",
            "cohorts",
            "--per-family",
            "2",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert cohort_proc.returncode == 0, cohort_proc.stderr
    assert (cohort_dir / "dev_tasks.json").is_file()
    assert (cohort_dir / "eval_tasks.json").is_file()
    eval_log = json.loads((cohort_dir / "logs" / "export_eval.json").read_text(encoding="utf-8"))
    assert eval_log["tasks"] == 10
    assert eval_log["task_overlap"]["overlapping_families"] == []

    # 4b. Offline v6 cohorts: core,compute_bound_dev (--dev-per-family 1) vs held_out,totient_sum (--per-family 2).
    v6_cohort_dir = tmp_path / "v6_cohort_run"
    v6_cohort_proc = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(v6_cohort_dir),
            "--stages",
            "cohorts",
            "--dev-families",
            "core,compute_bound_dev",
            "--eval-families",
            "held_out,totient_sum",
            "--dev-per-family",
            "1",
            "--per-family",
            "2",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert v6_cohort_proc.returncode == 0, v6_cohort_proc.stderr
    v6_dev_log = json.loads(
        (v6_cohort_dir / "logs" / "export_dev.json").read_text(encoding="utf-8")
    )
    v6_eval_log = json.loads(
        (v6_cohort_dir / "logs" / "export_eval.json").read_text(encoding="utf-8")
    )
    assert v6_dev_log["tasks"] == 11
    assert v6_eval_log["tasks"] == 12
    assert v6_eval_log["task_overlap"]["overlapping_families"] == []
    assert v6_eval_log["task_overlap"]["overlapping_case_ids"] == []
    v6_timings = json.loads(
        (v6_cohort_dir / "logs" / "stage_timings.json").read_text(encoding="utf-8")
    )
    assert v6_timings["schema_version"] == 1
    assert v6_timings["order"] == ["cohorts"]
    assert v6_timings["stages"]["cohorts"]["status"] == "ok"
    assert v6_timings["stages"]["cohorts"]["elapsed_seconds"] >= 0
    assert v6_timings["total_seconds"] == v6_timings["stages"]["cohorts"]["elapsed_seconds"]

    # 5. Multi-worker 2xT4 sharding + explicit container sandbox dry-run & guards.
    sharded_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--sandbox",
            "container",
            "--num-workers",
            "2",
            "--worker-stagger-seconds",
            "20",
            "--stages",
            "preflight,baseline,collect,eval,dsl_eval",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert sharded_dry.returncode == 0, sharded_dry.stderr
    for token in (
        "--sandbox container",
        "CUDA_VISIBLE_DEVICES=0",
        "CUDA_VISIBLE_DEVICES=1",
        "--shard-index 0 --num-shards 2",
        "--shard-index 1 --num-shards 2",
        "--merge-eval-shards",
        "--merge-transcripts",
        "--merge-trajectories",
    ):
        assert token in sharded_dry.stdout, f"Missing {token!r} in sharded dry-run"

    for bad_flag in (
        ["--sandbox", "invalid"],
        ["--num-workers", "0"],
        ["--sft-languages", "rust"],
        ["--grpo-adv-std-floor", "-0.1"],
        ["--routing-token-weight", "0.5"],
        ["--sft-probe-per-family", "0"],
        ["--dev-per-family", "0"],
        ["--exec-grace-seconds", "-0.1"],
        ["--sft-probe-temperature", "-0.5"],
        ["--recovery-first-call-timeout", "0"],
        ["--recovery-max-tasks-per-family", "0"],
        ["--sft-languages", "python", "--collect-timeout-recovery"],
        ["--collect-max-calls", "0"],
        ["--collect-timeout", "0"],
        ["--sft-dsl-families", ",core"],
        ["--recovery-families", "compute_bound_dev,"],
    ):
        bad_run = subprocess.run(
            [bash, str(script), "--dry-run", *bad_flag],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert bad_run.returncode == 2

    missing_reuse = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(tmp_path / "missing_reuse_run"),
            "--stages",
            "cohorts",
            "--reuse-no-tool-cases",
            str(tmp_path / "does_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert missing_reuse.returncode == 2
    assert "--reuse-no-tool-cases file not found" in missing_reuse.stderr

    # 6. Multi-language SFT collect + opt-in sft_eval + adv-std-floor dry-run checks.
    balanced_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--sft-languages",
            "python,c",
            "--num-rollouts",
            "4",
            "--grpo-adv-std-floor",
            "0.1",
            "--stages",
            "collect,sft,sft_eval,grpo,summary",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert balanced_dry.returncode == 0, balanced_dry.stderr
    for token in (
        "--languages python",
        "--languages c --path current_best",
        "--num-rollouts 2",
        "--merge-trajectories",
        "sft_eval_cases.json",
        "sft_eval_cases.checkpoint.json",
        "--adv-std-floor 0.1",
        "replay_sft_eval.json",
    ):
        assert token in balanced_dry.stdout, f"Missing {token!r} in balanced dry-run"

    # 7. Opt-in --loop-breaker forwards cleanly to eval, collect, probe, and GRPO stages.
    breaker_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--loop-breaker",
            "--sft-languages",
            "python,c",
            "--collect-timeout-recovery",
            "--stages",
            "baseline,collect,sft_router_probe,grpo,eval,dsl_eval,router_eval",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert breaker_dry.returncode == 0, breaker_dry.stderr
    cli_stage_lines = [
        line
        for line in breaker_dry.stdout.splitlines()
        if any(
            flag in line
            for flag in ("--run-eval", "--collect-trajectories", "--train-online-grpo")
        )
    ]
    assert len(cli_stage_lines) >= 7
    for line in cli_stage_lines:
        assert "--loop-breaker" in line, f"Missing --loop-breaker in: {line}"

    # 8. Opt-in --llama-server-url / --llama-server-grammar argument guards and eval-stage passthrough.
    bad_grammar_no_url = subprocess.run(
        [bash, str(script), "--dry-run", "--llama-server-grammar", "auto"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_grammar_no_url.returncode == 2
    assert "--llama-server-grammar requires --llama-server-url" in bad_grammar_no_url.stderr

    bad_server_url = subprocess.run(
        [bash, str(script), "--dry-run", "--llama-server-url", "ftp://127.0.0.1:8081"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_server_url.returncode == 2
    assert "invalid --llama-server-url" in bad_server_url.stderr

    missing_grammar_file = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(tmp_path / "missing_gbnf"),
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--llama-server-grammar",
            str(tmp_path / "does_not_exist.gbnf"),
            "--stages",
            "baseline",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert missing_grammar_file.returncode == 2
    assert "--llama-server-grammar file not found" in missing_grammar_file.stderr

    llama_eval_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--llama-server-grammar",
            "auto",
            "--stages",
            "baseline,collect,sft,sft_eval,sft_router_probe,grpo,eval,dsl_eval,dsl_eval_constrained,router_eval",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert llama_eval_dry.returncode == 0, llama_eval_dry.stderr
    llama_eval_lines = [
        line for line in llama_eval_dry.stdout.splitlines() if "--run-eval" in line
    ]
    assert len(llama_eval_lines) == 6
    for line in llama_eval_lines:
        tokens = shlex.split(line)
        assert tokens[tokens.index("--llama-server-url") + 1] == "http://127.0.0.1:8081"
        assert tokens[tokens.index("--llama-server-grammar") + 1] == "auto"
        assert "--dtype" not in tokens, f"Unexpected --dtype with --llama-server-url: {line}"
        assert "--device-map" not in tokens, f"Unexpected --device-map with --llama-server-url: {line}"
        assert "--lora" not in tokens, f"Unexpected --lora with --llama-server-url: {line}"

    llama_non_eval_lines = [
        line
        for line in llama_eval_dry.stdout.splitlines()
        if any(
            flag in line
            for flag in ("--collect-trajectories", "--train-sft", "--train-online-grpo")
        )
    ]
    assert len(llama_non_eval_lines) == 4
    for line in llama_non_eval_lines:
        tokens = shlex.split(line)
        assert "--llama-server-url" not in tokens
        assert "--llama-server-grammar" not in tokens
        assert "--dtype" in tokens
        assert "--device-map" in tokens

    llama_url_only_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--stages",
            "baseline,router_eval",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert llama_url_only_dry.returncode == 0, llama_url_only_dry.stderr
    url_only_lines = [
        line for line in llama_url_only_dry.stdout.splitlines() if "--run-eval" in line
    ]
    assert len(url_only_lines) == 2
    for line in url_only_lines:
        tokens = shlex.split(line)
        assert tokens[tokens.index("--llama-server-url") + 1] == "http://127.0.0.1:8081"
        assert "--llama-server-grammar" not in tokens

    # 9. Opt-in --max-wall-hours validation, GRPO dry-run forwarding, and live CPU clean stop (exit 0).
    for bad_hours in ("0", "-1.5", "abc"):
        bad_wall = subprocess.run(
            [bash, str(script), "--dry-run", "--max-wall-hours", bad_hours],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert bad_wall.returncode == 2
        assert "unsupported --max-wall-hours" in bad_wall.stderr

    wall_dry = subprocess.run(
        [
            bash,
            str(script),
            "--dry-run",
            "--max-wall-hours",
            "11.5",
            "--stages",
            "baseline,collect,sft,grpo,eval,summary",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert wall_dry.returncode == 0, wall_dry.stderr
    grpo_wall_lines = [
        line for line in wall_dry.stdout.splitlines() if "--train-online-grpo" in line
    ]
    assert len(grpo_wall_lines) == 1
    grpo_wall_tokens = shlex.split(grpo_wall_lines[0])
    assert grpo_wall_tokens[grpo_wall_tokens.index("--max-wall-hours") + 1] == "11.5"
    non_grpo_wall_lines = [
        line
        for line in wall_dry.stdout.splitlines()
        if "--max-wall-hours" in line and "--train-online-grpo" not in line
    ]
    assert non_grpo_wall_lines == []

    # Live CPU execution: backdated NEURAL_COMPILER_PIPELINE_START_EPOCH makes the wall guard
    # deterministic; cohorts finishes, budget trips before baseline (never loads model),
    # records logs/wall_clock_stop.json + stage_timings.json, runs offline summary, and exits 0.
    import time

    wall_run_dir = tmp_path / "wall_stop_live"
    wall_env = dict(env)
    wall_env["NEURAL_COMPILER_PIPELINE_START_EPOCH"] = f"{time.time() - 120.0:.6f}"
    wall_live = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(wall_run_dir),
            "--model",
            "/nonexistent/local/model",
            "--per-family",
            "1",
            "--max-wall-hours",
            "0.01",
            "--stages",
            "cohorts,baseline,eval,summary",
        ],
        capture_output=True,
        text=True,
        env=wall_env,
        check=False,
    )
    assert wall_live.returncode == 0, wall_live.stderr
    assert "Pipeline stopped cleanly at --max-wall-hours 0.01h guard (exit 0)" in wall_live.stdout
    assert (wall_run_dir / "dev_tasks.json").is_file()
    assert (wall_run_dir / "eval_tasks.json").is_file()
    wall_stop_json = wall_run_dir / "logs" / "wall_clock_stop.json"
    assert wall_stop_json.is_file()
    wall_stop_data = json.loads(wall_stop_json.read_text(encoding="utf-8"))
    assert wall_stop_data["schema_version"] == 1
    assert wall_stop_data["next_stage"] == "baseline"
    assert wall_stop_data["max_wall_hours"] == pytest.approx(0.01)
    assert wall_stop_data["elapsed_seconds"] >= 100.0
    timings_data = json.loads(
        (wall_run_dir / "logs" / "stage_timings.json").read_text(encoding="utf-8")
    )
    assert timings_data["stages"]["cohorts"]["status"] == "ok"
    assert timings_data["stages"]["baseline"]["status"] == "stopped_wall_limit"
    assert timings_data["stages"]["eval"]["status"] == "stopped_wall_limit"
    assert timings_data["stages"]["summary"]["status"] == "ok"

    # 10. GRPO completion sentinel under --resume: distinguishes complete vs partial/crashed/legacy.
    def _run_grpo_resume_probe(
        name: str,
        *,
        grpo_iters: int = 4,
        state_payload: dict[str, object] | None = None,
        legacy_log_payload: dict[str, object] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
        probe_dir = tmp_path / f"grpo_resume_{name}"
        (probe_dir / "logs").mkdir(parents=True, exist_ok=True)
        (probe_dir / "grpo_lora.safetensors").write_bytes(b"fake-safetensors-bytes")
        if state_payload is not None:
            (probe_dir / "grpo_lora.safetensors.state.json").write_text(
                json.dumps(state_payload), encoding="utf-8"
            )
        if legacy_log_payload is not None:
            (probe_dir / "logs" / "train_online_grpo.json").write_text(
                json.dumps(legacy_log_payload), encoding="utf-8"
            )
        probe_env = dict(env)
        probe_env["NEURAL_COMPILER_PIPELINE_START_EPOCH"] = f"{time.time() - 120.0:.6f}"
        proc = subprocess.run(
            [
                bash,
                str(script),
                "--run-dir",
                str(probe_dir),
                "--model",
                "/nonexistent/local/model",
                "--grpo-iterations",
                str(grpo_iters),
                "--max-wall-hours",
                "0.01",
                "--resume",
                "--stages",
                "grpo",
            ],
            capture_output=True,
            text=True,
            env=probe_env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        timings = json.loads(
            (probe_dir / "logs" / "stage_timings.json").read_text(encoding="utf-8")
        )
        return proc, timings

    # 10a. Completed sentinel matching target iterations -> skipped.
    proc_done, timings_done = _run_grpo_resume_probe(
        "complete",
        grpo_iters=4,
        state_payload={
            "schema_version": 1,
            "completed": True,
            "completed_iterations": 4,
            "target_iterations": 4,
            "stopped_early": False,
            "stop_reason": None,
        },
    )
    assert "Skipping grpo (--resume)" in proc_done.stdout
    assert "4/4 iterations" in proc_done.stdout
    assert timings_done["stages"]["grpo"]["status"] == "skipped"

    # 10b. Partial wall-stopped sentinel -> NOT skipped (re-runs Stage 5, hitting wall guard cleanly).
    proc_partial, timings_partial = _run_grpo_resume_probe(
        "partial_wall",
        grpo_iters=4,
        state_payload={
            "schema_version": 1,
            "completed": False,
            "completed_iterations": 2,
            "target_iterations": 4,
            "stopped_early": True,
            "stop_reason": "max_wall_hours (11.5h) reached after iteration 2/4",
        },
    )
    assert "Resuming grpo (--resume)" in proc_partial.stdout
    assert "partial (2/4 iterations;" in proc_partial.stdout
    assert timings_partial["stages"]["grpo"]["status"] == "stopped_wall_limit"

    # 10c. Completed sentinel with fewer iterations than newly requested target -> NOT skipped.
    proc_short, timings_short = _run_grpo_resume_probe(
        "fewer_iters",
        grpo_iters=4,
        state_payload={
            "schema_version": 1,
            "completed": True,
            "completed_iterations": 2,
            "target_iterations": 2,
            "stopped_early": False,
            "stop_reason": None,
        },
    )
    assert "Resuming grpo (--resume)" in proc_short.stdout
    assert "requested --grpo-iterations 4" in proc_short.stdout
    assert timings_short["stages"]["grpo"]["status"] == "stopped_wall_limit"

    # 10d. Legacy pre-sentinel completed train_online_grpo.json -> skipped.
    proc_legacy, timings_legacy = _run_grpo_resume_probe(
        "legacy_complete",
        grpo_iters=4,
        legacy_log_payload={"iterations": 4, "stopped_early": False},
    )
    assert "Skipping grpo (--resume)" in proc_legacy.stdout
    assert "legacy log: 4 iterations" in proc_legacy.stdout
    assert timings_legacy["stages"]["grpo"]["status"] == "skipped"

    # 10e. Orphan/crashed adapter without sentinel or completed log -> NOT skipped.
    proc_orphan, timings_orphan = _run_grpo_resume_probe("orphan_crashed", grpo_iters=4)
    assert "Resuming grpo (--resume)" in proc_orphan.stdout
    assert "missing GRPO completion sentinel" in proc_orphan.stdout
    assert timings_orphan["stages"]["grpo"]["status"] == "stopped_wall_limit"


def test_gpu_pipeline_preflight_writes_manifest_observability_fields(
    tmp_path: Path,
) -> None:
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash unavailable on runner")
    if importlib.util.find_spec("wasmtime") is None:
        pytest.skip("wasmtime unavailable for live preflight probe")

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_qwen35_pipeline.sh"
    env = {**os.environ, "PYTHON_BIN": sys.executable}

    # 1. Default flags -> prompt_mode="neutral", loop_breaker=False, constrain_dsl_grammar=False.
    default_dir = tmp_path / "preflight_default"
    default_proc = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(default_dir),
            "--model",
            "/nonexistent/local/model",
            "--sandbox",
            "container",
            "--stages",
            "preflight",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert default_proc.returncode == 0, default_proc.stderr
    default_manifest = json.loads(
        (default_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert default_manifest["prompt_mode"] == "neutral"
    assert default_manifest["loop_breaker"] is False
    assert default_manifest["constrain_dsl_grammar"] is False

    # 2. Explicit overrides -> prompt_mode="router", loop_breaker=True, constrain_dsl_grammar=True.
    override_dir = tmp_path / "preflight_overrides"
    override_proc = subprocess.run(
        [
            bash,
            str(script),
            "--run-dir",
            str(override_dir),
            "--model",
            "/nonexistent/local/model",
            "--sandbox",
            "container",
            "--prompt-mode",
            "router",
            "--loop-breaker",
            "--constrain-dsl-grammar",
            "--stages",
            "preflight",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert override_proc.returncode == 0, override_proc.stderr
    override_manifest = json.loads(
        (override_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert override_manifest["prompt_mode"] == "router"
    assert override_manifest["loop_breaker"] is True
    assert override_manifest["constrain_dsl_grammar"] is True


def test_kaggle_notebook_structure_syntax_and_script_references() -> None:
    import ast

    nb_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "kaggle_qwen35_runner.ipynb"
    )
    assert nb_path.is_file()
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"].get("accelerator") == "GPU"

    cells = notebook["cells"]
    assert len(cells) >= 7
    code_sources: list[str] = []
    for cell in cells:
        assert cell["cell_type"] in ("markdown", "code")
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None
            ast.parse(source, filename=f"{nb_path.name}#{cell.get('id', '?')}")
            code_sources.append(source)

    combined = "\n".join(code_sources)
    for expected in (
        "https://github.com/venim1103/neural-compiler.git",
        "/kaggle/working/neural-compiler-runs",
        "/tmp/hf_cache",
        "/tmp/pip_cache",
        'SANDBOX = "container"',
        "--sandbox",
        "--num-workers",
        "--worker-stagger-seconds",
        "snapshot_download",
        "load_local_causal_lm",
        "LiveSession",
        "decode_until",
        "Triton/CUDA JIT warmup",
        'DEVICE_MAP = "cuda:0"',
        'DEV_FAMILIES = "core"',
        'EVAL_FAMILIES = "held_out"',
        'SFT_LANGUAGES = "dsl,c,python"',
        "ROUTER_SFT = False",
        "SFT_TOP_K_PER_CASE = 0",
        "SFT_EPOCHS = 1",
        "--dev-families",
        "--eval-families",
        "--router-sft",
        "--sft-top-k-per-case",
        'SFT_LR = "1e-5"',
        "ROUTING_TOKEN_WEIGHT = 1.0",
        "DEV_PER_FAMILY = 0",
        "COLLECT_TIMEOUT_RECOVERY = False",
        "RECOVERY_FIRST_CALL_TIMEOUT = 2.0",
        "RECOVERY_MAX_TASKS_PER_FAMILY = 4",
        'RECOVERY_FAMILIES = ""',
        'SFT_DSL_FAMILIES = ""',
        "COLLECT_MAX_CALLS = 0",
        "COLLECT_TIMEOUT = 0.0",
        'REUSE_NO_TOOL_CASES = ""',
        'REUSE_NO_TOOL_CASES_FROM_BRANCH = ""',
        "RESOLVED_REUSE_NO_TOOL_CASES",
        "RUN_SFT_ROUTER_PROBE = False",
        "SFT_PROBE_PER_FAMILY = 4",
        "SFT_PROBE_TEMPERATURE = 0.0",
        "REQUIRE_MULTITIER_SFT = False",
        "EXEC_GRACE_SECONDS = 0.0",
        "sft_router_probe",
        "--dev-per-family",
        "--collect-max-calls",
        "--collect-timeout",
        "--sft-dsl-families",
        "--recovery-families",
        "--reuse-no-tool-cases",
        "--exec-grace-seconds",
        "--sft-probe-temperature",
        "--collect-timeout-recovery",
        "--routing-token-weight",
        "--sft-probe-per-family",
        "--require-multitier-sft",
        "stage_timings.json",
        "collect_sft_best.json",
        "collect_sft_timeout_recovery.json",
        "route_w=",
        "GRPO_ITERATIONS = 4",
        'GRPO_LR = "5e-6"',
        'GRPO_LANGUAGES = "dsl"',
        "KL_BETA = 0.05",
        "GRPO_ADV_STD_FLOOR = 0.1",
        "LENGTH_PENALTY = 0.0",
        "EXEC_PENALTY = 0.0",
        "GATE_EFFICIENCY_ON_CORRECT = False",
        "Run config: run=",
        "WARNING: Multi-tier routing is enabled with LENGTH_PENALTY=0.0",
        "RUN_SFT_EVAL = False",
        "RUN_DSL_CONSTRAINED_EVAL = False",
        "RUN_ROUTER_EVAL = False",
        'ROUTER_LANGUAGES = "python,c,dsl"',
        "CONSTRAIN_DSL_GRAMMAR = False",
        "LOOP_BREAKER = False",
        "loop_breaker={LOOP_BREAKER}",
        'LLAMA_SERVER_URL = ""',
        'LLAMA_SERVER_GRAMMAR = ""',
        "llama_server=",
        'PIPELINE_STAGES = ""',
        "MAX_WALL_HOURS = 11.5",
        "NOTEBOOK_START_EPOCH",
        "NEURAL_COMPILER_PIPELINE_START_EPOCH",
        "max_wall={MAX_WALL_HOURS}h",
        "--max-wall-hours",
        "wall_clock_stop.json",
        "[wall-stop]",
        "dsl_eval_constrained",
        "router_eval",
        "--router-languages",
        "--constrain-dsl-grammar",
        "--loop-breaker",
        "--llama-server-url",
        "--llama-server-grammar",
        "--llama-cases-out",
        "llama_serving_cases.json",
        "paired_vs_pytorch",
        "--gate-efficiency-on-correct",
        "replay_dsl_constrained.json",
        "replay_router_eval.json",
        "sft_router_probe.json",
        "initial_routing_nll",
        "final_routing_nll",
        "PIPELINE_ERROR = None",
        "Skipping serving benchmark because Cell 5 failed",
        "raise PIPELINE_ERROR",
        "--sft-languages",
        "--grpo-adv-std-floor",
        "results_no_weights.zip",
        'HF_TOKEN_SECRET = "HF_TOKEN"',
        "_load_kaggle_secret",
        'os.environ["HF_TOKEN"]',
        "PUSH_RESULTS_TO_GITHUB = True",
        'RESULTS_BRANCH = "kaggle-results"',
        'GITHUB_TOKEN_SECRET = "GITHUB_RESULTS_TOKEN"',
        "GIT_ASKPASS",
        "push_results_to_github",
        "[skip ci]",
        "scripts/run_qwen35_pipeline.sh",
        "scripts/benchmark_tiers.py",
        "scripts/benchmark_serving.py",
        "--serving-report",
    ):
        assert expected in combined, f"Missing expected reference: {expected}"


def test_colab_notebook_structure_syntax_and_script_references() -> None:
    import ast

    nb_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "colab_qwen35_runner.ipynb"
    )
    assert nb_path.is_file()
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"].get("accelerator") == "GPU"

    cells = notebook["cells"]
    assert len(cells) >= 7
    code_sources: list[str] = []
    for cell in cells:
        assert cell["cell_type"] in ("markdown", "code")
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            # Keep committed notebooks clean (no stale execution outputs) and valid Python.
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None
            ast.parse(source, filename=f"{nb_path.name}#{cell.get('id', '?')}")
            for line in source.splitlines():
                if '#@param {type:"string"}' in line:
                    stmt = ast.parse(line).body[0]
                    assert isinstance(stmt, ast.Assign)
                    assert isinstance(stmt.value, ast.Constant) and isinstance(
                        stmt.value.value, str
                    ), f"Colab string param must be a plain string literal: {line}"
            code_sources.append(source)

    combined = "\n".join(code_sources)
    for expected in (
        "https://github.com/venim1103/neural-compiler.git",
        "drive.mount",
        ".runs",
        "flash-linear-attention==0.6.0",
        "fla-core==0.6.0",
        "causal-conv1d",
        "get_device_capability",
        'SANDBOX = "bwrap"',
        "--sandbox",
        "--num-workers",
        "--worker-stagger-seconds",
        "snapshot_download",
        "load_local_causal_lm",
        "LiveSession",
        "decode_until",
        "Triton/CUDA JIT warmup",
        'DEVICE_MAP = "cuda:0"',
        "PROMPT_MODE",
        "router_plan",
        "--prompt-mode",
        'DEV_FAMILIES = "core"',
        'EVAL_FAMILIES = "held_out"',
        "DEV_PER_FAMILY = 0",
        'SFT_LANGUAGES = "dsl,c,python"',
        'SFT_DSL_FAMILIES = ""',
        "COLLECT_MAX_CALLS = 0",
        "COLLECT_TIMEOUT = 0.0",
        "ROUTER_SFT = False",
        "SFT_TOP_K_PER_CASE = 0",
        "COLLECT_TIMEOUT_RECOVERY = False",
        "RECOVERY_FIRST_CALL_TIMEOUT = 2.0",
        "RECOVERY_MAX_TASKS_PER_FAMILY = 4",
        'RECOVERY_FAMILIES = ""',
        'REUSE_NO_TOOL_CASES = ""',
        'REUSE_NO_TOOL_CASES_FROM_BRANCH = ""',
        "RESOLVED_REUSE_NO_TOOL_CASES",
        "SFT_EPOCHS = 1",
        'SFT_LR = "1e-5"',
        "ROUTING_TOKEN_WEIGHT = 1.0",
        "RUN_SFT_ROUTER_PROBE = False",
        "SFT_PROBE_PER_FAMILY = 4",
        "SFT_PROBE_TEMPERATURE = 0.0",
        "REQUIRE_MULTITIER_SFT = False",
        "GRPO_ITERATIONS = 4",
        'GRPO_LR = "5e-6"',
        "GRPO_LANGUAGES",
        'GRPO_LANGUAGES = "dsl"',
        "KL_BETA = 0.05",
        "GRPO_ADV_STD_FLOOR = 0.1",
        "LENGTH_PENALTY = 0.0",
        "EXEC_PENALTY = 0.0",
        "EXEC_GRACE_SECONDS = 0.0",
        "GATE_EFFICIENCY_ON_CORRECT = False",
        "RUN_SFT_EVAL = False",
        "RUN_DSL_CONSTRAINED_EVAL = False",
        "RUN_ROUTER_EVAL = False",
        'ROUTER_LANGUAGES = "python,c,dsl"',
        "CONSTRAIN_DSL_GRAMMAR = False",
        "LOOP_BREAKER = False",
        "loop_breaker={LOOP_BREAKER}",
        'LLAMA_SERVER_URL = ""',
        'LLAMA_SERVER_GRAMMAR = ""',
        "llama_server=",
        'PIPELINE_STAGES = ""',
        "MAX_WALL_HOURS = 0.0",
        "NOTEBOOK_START_EPOCH",
        "NEURAL_COMPILER_PIPELINE_START_EPOCH",
        "max_wall={MAX_WALL_HOURS}h",
        "--max-wall-hours",
        "wall_clock_stop.json",
        "[wall-stop]",
        "--dev-families",
        "--eval-families",
        "--dev-per-family",
        "--sft-languages",
        "--sft-dsl-families",
        "--collect-max-calls",
        "--collect-timeout",
        "--router-sft",
        "--sft-top-k-per-case",
        "--collect-timeout-recovery",
        "--recovery-families",
        "--reuse-no-tool-cases",
        "--routing-token-weight",
        "--sft-probe-per-family",
        "--sft-probe-temperature",
        "--require-multitier-sft",
        "--grpo-languages",
        "--router-languages",
        "--grpo-adv-std-floor",
        "--length-penalty",
        "--exec-penalty",
        "--exec-grace-seconds",
        "--gate-efficiency-on-correct",
        "--constrain-dsl-grammar",
        "--loop-breaker",
        "--llama-server-url",
        "--llama-server-grammar",
        "--llama-cases-out",
        "llama_serving_cases.json",
        "paired_vs_pytorch",
        "sft_router_probe",
        "dsl_eval_constrained",
        "router_eval",
        "Run config: run=",
        "WARNING: Multi-tier routing is enabled with LENGTH_PENALTY=0.0",
        "PIPELINE_ERROR = None",
        "Skipping serving benchmark because Cell 5 failed",
        "raise PIPELINE_ERROR",
        "results_no_weights.zip",
        "stage_timings.json",
        "collect_sft_best.json",
        "collect_sft_timeout_recovery.json",
        "collect_sft.json",
        "train_sft.json",
        "sft_router_probe.json",
        "train_online_grpo.json",
        "replay_dsl_constrained.json",
        "replay_router_eval.json",
        "initial_routing_nll",
        "final_routing_nll",
        'HF_TOKEN_SECRET = "HF_TOKEN"',
        "_load_colab_secret",
        'os.environ["HF_TOKEN"]',
        "PUSH_RESULTS_TO_GITHUB = True",
        'RESULTS_BRANCH = "kaggle-results"',
        'GITHUB_TOKEN_SECRET = "GITHUB_RESULTS_TOKEN"',
        "GIT_ASKPASS",
        "push_results_to_github",
        "[skip ci]",
        "--no-gradient-checkpointing",
        "scripts/run_qwen35_pipeline.sh",
        "scripts/benchmark_tiers.py",
        "scripts/benchmark_serving.py",
        "--serving-report",
    ):
        assert expected in combined, f"Missing expected reference: {expected}"


def test_benchmark_serving_dry_run_accepts_router_prompt_mode() -> None:
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_serving.py"
    for mode in ("router", "router_plan"):
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--model",
                "/tmp/fake-model",
                "--prompt-mode",
                mode,
                "--per-family",
                "1",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        plan = json.loads(result.stdout)
        assert plan["dry_run"] is True
        assert plan["environment"]["prompt_mode"] == mode


@pytest.mark.parametrize(
    "notebook_name",
    ("colab_qwen35_runner.ipynb", "kaggle_qwen35_runner.ipynb"),
)
def test_notebooks_default_loop_breaker_off_and_forward_flag_when_enabled(
    notebook_name: str,
) -> None:
    import ast

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / notebook_name
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    # Cell 1 (config) must define LOOP_BREAKER = False by default.
    config_tree = ast.parse(code_cells[0], filename=f"{notebook_name}#config")
    loop_breaker_assigns = [
        node.value
        for node in config_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "LOOP_BREAKER"
            for target in node.targets
        )
    ]
    assert len(loop_breaker_assigns) == 1
    assert isinstance(loop_breaker_assigns[0], ast.Constant)
    assert loop_breaker_assigns[0].value is False

    # Pipeline runner cell must NOT include "--loop-breaker" unconditionally and must
    # append "--loop-breaker" to pipeline_cmd inside `if LOOP_BREAKER:`.
    pipeline_cells = [src for src in code_cells if "pipeline_cmd = [" in src]
    assert len(pipeline_cells) == 1
    pipeline_tree = ast.parse(pipeline_cells[0], filename=f"{notebook_name}#pipeline")

    init_assigns = [
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pipeline_cmd"
            for target in node.targets
        )
    ]
    assert len(init_assigns) == 1
    assert isinstance(init_assigns[0].value, ast.List)
    unconditional_args = [
        elt.value
        for elt in init_assigns[0].value.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    ]
    assert "--loop-breaker" not in unconditional_args

    gated_forwards = [
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "LOOP_BREAKER"
        and any(
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "pipeline_cmd"
            and stmt.value.func.attr == "append"
            and len(stmt.value.args) == 1
            and isinstance(stmt.value.args[0], ast.Constant)
            and stmt.value.args[0].value == "--loop-breaker"
            for stmt in node.body
        )
    ]
    assert len(gated_forwards) == 1


@pytest.mark.parametrize(
    "notebook_name",
    ("colab_qwen35_runner.ipynb", "kaggle_qwen35_runner.ipynb"),
)
def test_notebooks_default_llama_server_empty_and_forward_flags_when_set(
    notebook_name: str,
) -> None:
    import ast

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / notebook_name
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    # Cell 1 (config) must define LLAMA_SERVER_URL = "" and LLAMA_SERVER_GRAMMAR = "".
    config_tree = ast.parse(code_cells[0], filename=f"{notebook_name}#config")
    for var_name in ("LLAMA_SERVER_URL", "LLAMA_SERVER_GRAMMAR"):
        assigns = [
            node.value
            for node in config_tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == var_name
                for target in node.targets
            )
        ]
        assert len(assigns) == 1, f"Expected single assignment to {var_name}"
        assert isinstance(assigns[0], ast.Constant)
        assert assigns[0].value == ""

    # Pipeline runner cell must omit both flags from the unconditional list and
    # forward each via `if <VAR>.strip(): pipeline_cmd.extend([<flag>, <VAR>.strip()])`.
    pipeline_cells = [src for src in code_cells if "pipeline_cmd = [" in src]
    assert len(pipeline_cells) == 1
    pipeline_tree = ast.parse(pipeline_cells[0], filename=f"{notebook_name}#pipeline")

    init_assigns = [
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pipeline_cmd"
            for target in node.targets
        )
    ]
    assert len(init_assigns) == 1
    assert isinstance(init_assigns[0].value, ast.List)
    unconditional_args = [
        elt.value
        for elt in init_assigns[0].value.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    ]
    assert "--llama-server-url" not in unconditional_args
    assert "--llama-server-grammar" not in unconditional_args

    def _is_strip_call(expr: ast.expr, var_name: str) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id == var_name
            and expr.func.attr == "strip"
            and not expr.args
            and not expr.keywords
        )

    for var_name, flag in (
        ("LLAMA_SERVER_URL", "--llama-server-url"),
        ("LLAMA_SERVER_GRAMMAR", "--llama-server-grammar"),
    ):
        gated_forwards = [
            node
            for node in pipeline_tree.body
            if isinstance(node, ast.If)
            and _is_strip_call(node.test, var_name)
            and any(
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id == "pipeline_cmd"
                and stmt.value.func.attr == "extend"
                and len(stmt.value.args) == 1
                and isinstance(stmt.value.args[0], ast.List)
                and len(stmt.value.args[0].elts) == 2
                and isinstance(stmt.value.args[0].elts[0], ast.Constant)
                and stmt.value.args[0].elts[0].value == flag
                and _is_strip_call(stmt.value.args[0].elts[1], var_name)
                for stmt in node.body
            )
        ]
        assert len(gated_forwards) == 1, f"Missing gated forward for {flag}"


@pytest.mark.parametrize(
    ("notebook_name", "expected_default"),
    (
        ("kaggle_qwen35_runner.ipynb", 11.5),
        ("colab_qwen35_runner.ipynb", 0.0),
    ),
)
def test_notebooks_default_max_wall_hours_and_wire_clean_stop(
    notebook_name: str,
    expected_default: float,
) -> None:
    import ast

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / notebook_name
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    # Cell 1 (config) must define MAX_WALL_HOURS and NOTEBOOK_START_EPOCH.
    config_tree = ast.parse(code_cells[0], filename=f"{notebook_name}#config")
    assigns = [
        node.value
        for node in config_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "MAX_WALL_HOURS"
            for target in node.targets
        )
    ]
    assert len(assigns) == 1
    assert isinstance(assigns[0], ast.Constant)
    assert assigns[0].value == pytest.approx(expected_default)
    assert "NOTEBOOK_START_EPOCH" in code_cells[0]
    assert "NEURAL_COMPILER_PIPELINE_START_EPOCH" in code_cells[0]

    # Cell 5 (pipeline) must omit --max-wall-hours from the unconditional list and
    # gate it behind `if MAX_WALL_HOURS > 0.0:`.
    pipeline_cells = [src for src in code_cells if "pipeline_cmd = [" in src]
    assert len(pipeline_cells) == 1
    pipeline_tree = ast.parse(pipeline_cells[0], filename=f"{notebook_name}#pipeline")

    init_assigns = [
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pipeline_cmd"
            for target in node.targets
        )
    ]
    assert len(init_assigns) == 1
    assert isinstance(init_assigns[0].value, ast.List)
    unconditional_args = [
        elt.value
        for elt in init_assigns[0].value.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    ]
    assert "--max-wall-hours" not in unconditional_args

    gated = [
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "MAX_WALL_HOURS"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Gt)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == 0.0
        and any(
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "pipeline_cmd"
            and stmt.value.func.attr == "extend"
            and len(stmt.value.args) == 1
            and isinstance(stmt.value.args[0], ast.List)
            and len(stmt.value.args[0].elts) == 2
            and isinstance(stmt.value.args[0].elts[0], ast.Constant)
            and stmt.value.args[0].elts[0].value == "--max-wall-hours"
            for stmt in node.body
        )
    ]
    assert len(gated) == 1

    # Cell 6 (serving benchmark) must skip when wall_clock_stop.json exists or wall budget elapsed.
    serving_cells = [src for src in code_cells if "benchmark_serving.py" in src]
    assert len(serving_cells) == 1
    assert "wall_clock_stop.json" in serving_cells[0]
    assert "Skipping serving benchmark because Cell 5 stopped cleanly" in serving_cells[0]
    assert "NOTEBOOK_START_EPOCH" in serving_cells[0]

    # Cell 7 (artifacts/push) must report wall_clock_stop.json, GRPO stop fields, and tag [wall-stop].
    artifact_cells = [src for src in code_cells if "push_results_to_github" in src]
    assert len(artifact_cells) == 1
    assert "wall_clock_stop.json" in artifact_cells[0]
    assert '"stopped_early"' in artifact_cells[0]
    assert '"stop_reason"' in artifact_cells[0]
    assert "[wall-stop]" in artifact_cells[0]


@pytest.mark.parametrize(
    "notebook_name",
    ("colab_qwen35_runner.ipynb", "kaggle_qwen35_runner.ipynb"),
)
def test_notebooks_serving_and_artifact_cells_wire_llama_server(
    notebook_name: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import time
    import zipfile

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / notebook_name
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    serving_cells = [src for src in code_cells if "benchmark_serving.py" in src]
    artifact_cells = [src for src in code_cells if "push_results_to_github" in src]
    assert len(serving_cells) == 1
    assert len(artifact_cells) == 1
    serving_src = serving_cells[0]
    artifact_src = artifact_cells[0]

    def _run_cell6(llama_url: str, llama_grammar: str) -> tuple[list[list[str]], str]:
        recorded: list[list[str]] = []
        run_dir = tmp_path / f"cell6_{len(recorded)}_{abs(hash((llama_url, llama_grammar)))}"
        run_dir.mkdir(parents=True, exist_ok=True)
        ns: dict[str, object] = {
            "RUN_DIR": run_dir,
            "NOTEBOOK_START_EPOCH": time.time(),
            "PIPELINE_ERROR": None,
            "DRY_RUN": True,
            "MAX_WALL_HOURS": 0.0,
            "MODEL_ID": "Qwen/Qwen3.5-4B",
            "RESOLVED_DTYPE": "bfloat16",
            "DEVICE_MAP": "cuda:0",
            "SANDBOX": "bwrap",
            "SERVING_PER_FAMILY": 2,
            "PROMPT_MODE": "router_plan",
            "ALLOW_DOWNLOAD": False,
            "OMIT_SERVING_LOGITS": True,
            "LLAMA_SERVER_URL": llama_url,
            "LLAMA_SERVER_GRAMMAR": llama_grammar,
            "run_streamed": lambda cmd: recorded.append(list(cmd)),
        }
        exec(compile(serving_src, f"{notebook_name}#serving", "exec"), ns)
        return recorded, capsys.readouterr().out

    # 1. Empty URL omits all llama-server flags even if grammar is accidentally set.
    for grammar in ("", "auto"):
        cmds, _ = _run_cell6("", grammar)
        assert len(cmds) == 1
        assert "--llama-server-url" not in cmds[0]
        assert "--llama-server-grammar" not in cmds[0]
        assert "--llama-cases-out" not in cmds[0]

    # 2. URL + 'auto' grammar forwards url, grammar, and --llama-cases-out.
    cmds_auto, _ = _run_cell6(" http://127.0.0.1:8081 ", " auto ")
    assert len(cmds_auto) == 1
    cmd = cmds_auto[0]
    assert cmd[cmd.index("--llama-server-url") + 1] == "http://127.0.0.1:8081"
    assert cmd[cmd.index("--llama-server-grammar") + 1] == "auto"
    assert cmd[cmd.index("--llama-cases-out") + 1].endswith("llama_serving_cases.json")

    # 3. URL + 'dsl' grammar forwards url and cases-out, omits incompatible 'dsl' grammar, and notes why.
    cmds_dsl, out_dsl = _run_cell6("http://127.0.0.1:8081", "dsl")
    assert len(cmds_dsl) == 1
    assert "--llama-server-url" in cmds_dsl[0]
    assert "--llama-cases-out" in cmds_dsl[0]
    assert "--llama-server-grammar" not in cmds_dsl[0]
    assert "omitting LLAMA_SERVER_GRAMMAR='dsl'" in out_dsl

    # 4. Cell 7 displays side-by-side serving_summary + llama_server telemetry and bundles llama_serving_cases.json.
    side_dir = tmp_path / "cell7_side_by_side"
    side_dir.mkdir()
    (side_dir / "llama_serving_cases.json").write_text('{"schema_version": 1, "cases": []}\n', encoding="utf-8")
    (side_dir / "serving_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "serving_summary": {"by_mode": {"live_pause_resume": {"cases": 2, "correct": 2}}},
                "logit_diagnostics": {"live_vs_prefix": {"max_abs_logit_diff": 0.0}},
                "llama_server": {
                    "url": "http://127.0.0.1:8081",
                    "grammar_spec": "auto",
                    "cases_path": str(side_dir / "llama_serving_cases.json"),
                    "summary": {"cases": 2, "correct": 2},
                    "timings": {"turns": 4, "total_prompt_ms": 42.5, "cache_hit_turns": 2},
                    "paired_vs_pytorch": {"llama_server_vs_live_pause_resume": {"speedup_ratio": 2.4}},
                },
            }
        ),
        encoding="utf-8",
    )
    ns_side: dict[str, object] = {
        "Path": Path,
        "RUN_DIR": side_dir,
        "RUN_NAME": "smoke_side",
        "DRY_RUN": False,
        "PUSH_RESULTS_TO_GITHUB": False,
        "PIPELINE_ERROR": None,
    }
    exec(compile(artifact_src, f"{notebook_name}#artifacts_side", "exec"), ns_side)
    side_out = capsys.readouterr().out
    assert "live_pause_resume" in side_out
    assert "live_vs_prefix" in side_out
    assert "total_prompt_ms" in side_out
    assert "42.5" in side_out
    assert "llama_server_vs_live_pause_resume" in side_out
    with zipfile.ZipFile(side_dir / "results_no_weights.zip") as zf:
        assert "smoke_side/llama_serving_cases.json" in zf.namelist()
        assert "smoke_side/serving_summary.json" in zf.namelist()

    # 5. Cell 7 handles --llama-server-only summary (serving_summary=None) without crashing.
    only_dir = tmp_path / "cell7_llama_only"
    only_dir.mkdir()
    (only_dir / "serving_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "serving_summary": None,
                "logit_diagnostics": {},
                "llama_server": {
                    "url": "http://127.0.0.1:8081",
                    "grammar_spec": "auto",
                    "cases_path": None,
                    "summary": {"cases": 1, "correct": 1},
                    "timings": {"turns": 2, "total_prompt_ms": None, "cache_hit_turns": 1},
                    "paired_vs_pytorch": {},
                },
            }
        ),
        encoding="utf-8",
    )
    ns_only: dict[str, object] = {
        "Path": Path,
        "RUN_DIR": only_dir,
        "RUN_NAME": "smoke_only",
        "DRY_RUN": False,
        "PUSH_RESULTS_TO_GITHUB": False,
        "PIPELINE_ERROR": None,
    }
    exec(compile(artifact_src, f"{notebook_name}#artifacts_only", "exec"), ns_only)
    only_out = capsys.readouterr().out
    assert "http://127.0.0.1:8081" in only_out
    assert '"total_prompt_ms": null' in only_out


