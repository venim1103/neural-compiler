"""Tests for the compiled native C launcher and Python launcher fallback."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest

from neural_compiler.bridge import execution, launcher, run_python


def test_native_launcher_compiles_and_caches(monkeypatch):
    if launcher._find_c_compiler() is None:
        pytest.skip("No C compiler available on runner")
    launcher.reset_launcher_cache()
    first = launcher.get_native_launcher()
    assert first is not None and first.is_file()
    second = launcher.get_native_launcher()
    assert second == first


def test_native_launcher_falls_back_when_no_compiler(monkeypatch, tmp_path: Path):
    launcher.reset_launcher_cache()
    monkeypatch.setattr(launcher, "_find_c_compiler", lambda: None)
    assert launcher.get_native_launcher() is None

    recorded: list[list[str]] = []

    def fake_supervise(command, timeout, output_limit, pass_fds=(), *, stdin_fd=None):
        recorded.append(list(command))
        assert stdin_fd is not None
        import os

        os.write(stdin_fd, execution._JAIL_READY)
        return execution.ExecutionResult("ok", "42\n", returncode=0)

    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(execution, "_supervise", fake_supervise)
    res = execution.run_jailed(["/usr/bin/true"], tmp_path, timeout=2)
    assert res.status == "ok"
    assert execution._LAUNCHER in recorded[-1]
    assert "--jail" not in recorded[-1]
    launcher.reset_launcher_cache()


def test_native_and_python_launchers_agree_in_real_jail(monkeypatch):
    if launcher._find_c_compiler() is None:
        pytest.skip("No C compiler available on runner")
    probe = run_python("print(42)")
    if probe.status == "sandbox_error":
        pytest.skip(f"bubblewrap namespaces unavailable: {probe.stderr}")
    assert probe.status == "ok" and probe.stdout.strip() == "42"

    # Verify rlimits and stdout/stderr parity under native C launcher.
    program = (
        "import json, resource\n"
        "print(json.dumps({"
        "'as': list(resource.getrlimit(resource.RLIMIT_AS)), "
        "'core': list(resource.getrlimit(resource.RLIMIT_CORE)), "
        "'nofile': list(resource.getrlimit(resource.RLIMIT_NOFILE))"
        "}))\n"
    )
    native_res = run_python(program, timeout=5)
    assert native_res.status == "ok", native_res

    monkeypatch.setattr(execution, "get_native_launcher", lambda: None)
    py_res = run_python(program, timeout=5)
    assert py_res.status == "ok", py_res
    assert native_res.stdout == py_res.stdout


def test_native_launcher_cold_latency_under_python_fallback(monkeypatch):
    if launcher._find_c_compiler() is None:
        pytest.skip("No C compiler available on runner")
    probe = run_python("print(6 * 7)")
    if probe.status == "sandbox_error":
        pytest.skip(f"bubblewrap namespaces unavailable: {probe.stderr}")
    assert probe.status == "ok" and probe.stdout.strip() == "42"

    # Measure bounded 10-call median for native C launcher vs Python wrapper.
    native_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        res = run_python("print(6 * 7)", timeout=5)
        native_times.append((time.perf_counter() - t0) * 1e3)
        assert res.status == "ok" and res.stdout.strip() == "42"

    monkeypatch.setattr(execution, "get_native_launcher", lambda: None)
    py_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        res = run_python("print(6 * 7)", timeout=5)
        py_times.append((time.perf_counter() - t0) * 1e3)
        assert res.status == "ok" and res.stdout.strip() == "42"

    assert statistics.median(native_times) < statistics.median(py_times)


def test_native_launcher_falls_back_on_compiler_timeout(monkeypatch):
    import subprocess

    launcher.reset_launcher_cache()
    monkeypatch.setattr(launcher, "_find_c_compiler", lambda: "/usr/bin/gcc")

    def stall(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=15)

    monkeypatch.setattr(launcher.subprocess, "run", stall)
    assert launcher.get_native_launcher() is None
    launcher.reset_launcher_cache()


def test_launcher_setup_consumes_jail_deadline(monkeypatch, tmp_path: Path):
    clock = [0.0]

    def slow_launcher():
        clock[0] = 3.0
        return None

    monkeypatch.setattr(execution.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(execution, "get_native_launcher", slow_launcher)
    monkeypatch.setattr(
        execution, "_supervise", lambda *a, **kw: pytest.fail("must not launch")
    )
    res = execution.run_jailed(["/usr/bin/true"], tmp_path, timeout=2.0)
    assert res.status == "timeout"
    assert "setup" in res.stderr.lower()
