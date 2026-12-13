"""Tests for the reproducible GPU/CPU serving-comparison benchmark script."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from neural_compiler.bridge import ExecutionResult
from neural_compiler.bridge.session import LiveSession, _snapshot_bytes
from neural_compiler.cli import main as cli_main
from neural_compiler.eval import load_serving_results


def _load_serving_benchmark_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_serving.py"
    spec = importlib.util.spec_from_file_location("benchmark_serving", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_serving"] = module
    spec.loader.exec_module(module)
    return module


def test_benchmark_serving_dry_run_and_argument_guards(
    tmp_path: Path, capsys
) -> None:
    mod = _load_serving_benchmark_module()

    rc = mod.main(
        [
            "--dry-run",
            "--model",
            "/local/qwen35-4b",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "2",
            "--modes",
            "live,prefix,full",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["environment"]["tasks"] == 2
    assert payload["environment"]["modes"] == [
        "live_pause_resume",
        "prefix_cached_resubmission",
        "full_reprefill_resubmission",
    ]

    for argv, expected in (
        ([], "--output is required"),
        (
            ["--dry-run", "--omit-logits", "--check-logits"],
            "--omit-logits cannot be combined with --check-logits",
        ),
        (["--dry-run", "--no-merge-lora"], "--no-merge-lora requires --lora"),
        (["--dry-run", "--max-store-mb", "0"], "--max-store-mb"),
        (["--dry-run", "--max-checkpoint-mb", "0"], "--max-checkpoint-mb"),
        (["--dry-run", "--warmup-cases", "-1"], "--warmup-cases"),
    ):
        with pytest.raises(SystemExit) as exc:
            mod.main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err

    with pytest.raises(ValueError, match="Unknown serving mode"):
        mod.resolve_serving_modes("live,bogus")
    with pytest.raises(ValueError, match="Duplicate serving mode"):
        mod.resolve_serving_modes("live,live_pause_resume")
    with pytest.raises(ValueError, match="not a directory"):
        mod.main(["--output", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="Output directory"):
        mod.main(["--output", str(tmp_path / "missing" / "out.json")])


def test_benchmark_serving_end_to_end_schema_v1_and_cli_replay(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    mod = _load_serving_benchmark_module()
    monkeypatch.setattr(
        mod,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )
    monkeypatch.setattr(
        mod,
        "execute_program",
        lambda lang, code, policy, timeout=20.0: ExecutionResult("ok", "42\n", "", 0),
    )

    # Script deterministic one-tool-call + final-answer completions so every mode
    # exercises tool-call pause/checkpoint/resume and ends on an exact boundary.
    call_ids = tokenizer.encode(
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(42)\n"
        "</parameter>\n</function>\n</tool_call>",
        add_special_tokens=False,
    )
    answer_ids = tokenizer.encode("Final answer: 42<|im_end|>", add_special_tokens=False)
    tool_resp_end = tokenizer.encode("</tool_response>", add_special_tokens=False)[0]

    def fake_next_token(self: LiveSession) -> int:
        # Count generated tokens in the current turn (trailing 1s in _loss_mask),
        # which stays identical across live, prefix-cached, and full-reprefill modes.
        turn_offset = 0
        for bit in reversed(self._loss_mask):
            if bit == 1:
                turn_offset += 1
            else:
                break
        active_ids = answer_ids if tool_resp_end in self._tokens else call_ids
        if turn_offset < len(active_ids):
            return active_ids[turn_offset]
        return tokenizer.eos_token_id

    monkeypatch.setattr(LiveSession, "_next_token", fake_next_token)

    tasks_out = tmp_path / "serving_tasks.json"
    cases_out = tmp_path / "serving_cases.json"
    summary_out = tmp_path / "serving_summary.json"

    rc = mod.main(
        [
            "--model",
            "/fake/qwen35-4b",
            "--dtype",
            "float32",
            "--device-map",
            "cpu",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "1",
            "--seed",
            "5",
            "--warmup-cases",
            "1",
            "--max-generated-tokens",
            "128",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
            "--check-logits",
            "--tasks-out",
            str(tasks_out),
            "--output",
            str(cases_out),
            "--summary-out",
            str(summary_out),
        ]
    )
    assert rc == 0
    table = capsys.readouterr().out
    assert "Serving Strategy Comparison" in table
    assert "live_pause_resume" in table
    assert "prefix_cached_resubmission" in table
    assert "full_reprefill_resubmission" in table
    assert "mean_elapsed_delta=n/a" not in table
    assert "Boundary Token & Logit Agreement" in table

    assert tasks_out.is_file() and cases_out.is_file() and summary_out.is_file()
    saved_summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert saved_summary["schema_version"] == 1
    assert saved_summary["serving_summary"]["paired_cases"] == 1
    assert saved_summary["serving_summary"]["logit_validation"]["cache_live_exact_pairs"] == 1
    assert saved_summary["logit_diagnostics"]["prefix_vs_live"]["exact_logit_tensor_matches"] == 1

    # Saved schema-v1 evidence replays cleanly through the public CLI with strict logit checks.
    replay_rc = cli_main(
        [
            "--serving-report",
            str(cases_out),
            "--eval-tasks",
            str(tasks_out),
            "--check-serving-logits",
        ]
    )
    assert replay_rc == 0
    replay_payload = json.loads(capsys.readouterr().out)
    assert replay_payload["paired_cases"] == 1
    assert replay_payload["logit_validation"]["cache_live_exact_pairs"] == 1
    assert replay_payload["reference_validation"]["tasks"] == 1

    # --omit-logits saves valid schema-v1 serving_cases with null logits (replayable without --check-serving-logits).
    compact_out = tmp_path / "compact_cases.json"
    rc_compact = mod.main(
        [
            "--model",
            "/fake/qwen35-4b",
            "--dtype",
            "float32",
            "--device-map",
            "cpu",
            "--tasks",
            str(tasks_out),
            "--warmup-cases",
            "0",
            "--max-generated-tokens",
            "128",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
            "--omit-logits",
            "--format",
            "json",
            "--output",
            str(compact_out),
        ]
    )
    assert rc_compact == 0
    compact_json = json.loads(capsys.readouterr().out)
    assert compact_json["omit_logits"] is True
    with compact_out.open(encoding="utf-8") as handle:
        loaded = load_serving_results(handle, include_logits=True)
    assert len(loaded) == 3
    assert all(row.final_logits is None for row in loaded)

    replay_compact_rc = cli_main(
        ["--serving-report", str(compact_out), "--eval-tasks", str(tasks_out)]
    )
    assert replay_compact_rc == 0
    assert json.loads(capsys.readouterr().out)["paired_cases"] == 1


def test_snapshot_bytes_rejects_meta_and_grad_tensors(hybrid_model) -> None:
    session = LiveSession(hybrid_model, [1, 2, 3])
    assert session.cache is not None
    grad_logits = session.logits.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="cpu, cuda, or mps"):
        _snapshot_bytes(session.cache, grad_logits)

    meta_logits = torch.empty((1, 8), device="meta")
    with pytest.raises(ValueError, match="cpu, cuda, or mps"):
        _snapshot_bytes(session.cache, meta_logits)


def test_benchmark_serving_dry_run_records_prompt_mode(capsys) -> None:
    mod = _load_serving_benchmark_module()
    rc = mod.main(
        [
            "--dry-run",
            "--per-family",
            "1",
            "--prompt-mode",
            "compiler",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["environment"]["prompt_mode"] == "compiler"

