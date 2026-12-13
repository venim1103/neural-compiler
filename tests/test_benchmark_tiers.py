"""Tests for the deterministic multi-tier token and jailed-latency benchmark script."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from neural_compiler.bridge import run_python


def _load_benchmark_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_tiers.py"
    spec = importlib.util.spec_from_file_location("benchmark_tiers", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_tiers"] = module
    spec.loader.exec_module(module)
    return module


def _require_full_toolchain() -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap unavailable on runner")
    if shutil.which("gcc") is None or shutil.which("tcc") is None:
        pytest.skip("gcc or tcc unavailable on runner")
    probe = run_python("print(0)")
    if probe.status == "sandbox_error":
        pytest.skip(f"bubblewrap namespaces unavailable: {probe.stderr}")


def test_benchmark_tiers_tokens_only_deterministic_and_compact_dsl(
    tmp_path: Path, capsys
) -> None:
    mod = _load_benchmark_module()
    out_file = tmp_path / "tokens.json"

    rc = mod.main(
        [
            "--tokens-only",
            "--per-family",
            "2",
            "--seed",
            "7",
            "--format",
            "json",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload["schema_version"] == 1
    assert stdout_payload["tokenizer_mode"] == "lexical_fallback"
    assert stdout_payload["tokens_only"] is True
    assert len(stdout_payload["families"]) == 7
    assert len(stdout_payload["measurements"]) == 7 * 2 * 5

    # Token counts must be 100% deterministic across repeated calls.
    summary = file_payload["summary_by_tier"]
    assert summary["c_tcc"]["total_tokens"] == summary["c_gcc"]["total_tokens"]
    assert summary["dsl"]["total_tokens"] < summary["c_gcc"]["total_tokens"]
    assert summary["dsl"]["total_tokens"] < summary["wat"]["total_tokens"]
    assert summary["dsl"]["total_tokens"] <= summary["python"]["total_tokens"]

    # Table formatting renders cleanly.
    table = mod.format_report_table(stdout_payload)
    assert "TOTAL TOKENS" in table and "RATIO vs PYTHON" in table


def test_benchmark_tiers_executes_and_verifies_all_seven_families_in_jail(
    tmp_path: Path, capsys
) -> None:
    _require_full_toolchain()
    mod = _load_benchmark_module()
    out_file = tmp_path / "jailed_bench.json"

    rc = mod.main(
        [
            "--per-family",
            "1",
            "--seed",
            "3",
            "--reps",
            "1",
            "--warmup",
            "0",
            "--timeout",
            "10",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    table_out = capsys.readouterr().out
    assert "Jailed Execution Median Latency (ms)" in table_out
    assert "7/7" in table_out

    report = json.loads(out_file.read_text(encoding="utf-8"))
    for tier in mod.ALL_TIERS:
        stats = report["summary_by_tier"][tier]
        assert stats["verified_cases"] == 7, (tier, stats)
        assert stats["median_of_medians_ms"] is not None and stats["median_of_medians_ms"] > 0.0
    assert report["summary_by_tier"]["dsl"]["median_dsl_compile_ms"] >= 0.0


def test_benchmark_tiers_rejects_invalid_arguments(tmp_path: Path, capsys) -> None:
    mod = _load_benchmark_module()

    with pytest.raises(ValueError, match="Unsupported or non-i64 family"):
        mod.resolve_benchmark_families("harmonic_partial_sum")
    with pytest.raises(ValueError, match="Unknown tier"):
        mod.resolve_tiers("python,rust")
    with pytest.raises(ValueError, match="reps"):
        mod.run_benchmark(reps=0, tokens_only=True)
    with pytest.raises(ValueError, match="must be a file path"):
        mod.main(["--tokens-only", "--output", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="Output directory"):
        mod.main(["--tokens-only", "--output", str(tmp_path / "missing" / "out.json")])
    with pytest.raises(SystemExit) as exc:
        mod.main(["--allow-download"])
    assert exc.value.code == 2
    assert "--allow-download requires --tokenizer" in capsys.readouterr().err
