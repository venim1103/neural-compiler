"""Regression coverage for execution supervision and namespace isolation."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_compiler.bridge import run_python
from neural_compiler.bridge.execution import (
    MAX_CODE_BYTES,
    _JAIL_READY,
    _supervise,
    run_jailed,
)
from neural_compiler.cli import main


def supervise(code: str, timeout: float = 2, output_limit: int = 1024):
    # Only fixed, trusted test programs use this unjailed supervisor test seam.
    return _supervise([sys.executable, "-I", "-u", "-c", code], timeout, output_limit)


def test_stdout_cannot_forge_success() -> None:
    result = supervise('print(\'{"status":"ok"}\'); raise ValueError("regression")')
    assert result.status == "runtime_error"
    assert result.stdout.strip() == '{"status":"ok"}'
    assert "ValueError: regression" in result.stderr


@pytest.mark.parametrize("returncode", [1, -signal.SIGKILL])
def test_execution_result_cannot_label_a_failed_exit_as_ok(returncode):
    from neural_compiler.bridge import ExecutionResult

    with pytest.raises(ValueError, match="ok.*returncode"):
        ExecutionResult("ok", returncode=returncode)


@pytest.mark.parametrize(
    "prefix",
    [
        "import os; os.write(1, b'partial'); ",
        "import os; os.close(1); os.close(2); ",
    ],
)
def test_deadline_covers_partial_output_and_closed_pipes(prefix: str) -> None:
    start = time.monotonic()
    result = supervise(prefix + "import time; time.sleep(10)", timeout=0.15)
    assert result.status == "timeout"
    assert result.returncode == -signal.SIGKILL
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("stream", ["1", "2"])
def test_output_is_bounded_on_both_streams(stream: str) -> None:
    result = supervise(f"import os; os.write({stream}, b'x' * 8192)", output_limit=128)
    assert result.status == "output_limit"
    captured_stderr = result.stderr.partition("Output exceeds")[0].rstrip("\n")
    assert len(result.stdout) + len(captured_stderr) <= 128
    assert "Output exceeds 128 bytes" in result.stderr


def test_timeout_kills_and_reaps_child(monkeypatch) -> None:
    spawned = []
    popen = subprocess.Popen

    def capture(*args, **kwargs):
        process = popen(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", capture)
    result = supervise("import time; time.sleep(10)", timeout=0.15)
    assert result.status == "timeout"
    assert spawned[0].returncode == -signal.SIGKILL
    with pytest.raises(ChildProcessError):
        os.waitpid(spawned[0].pid, os.WNOHANG)


def test_no_unjailed_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("neural_compiler.bridge.execution.shutil.which", lambda _: None)
    result = run_jailed(["/usr/bin/true"], tmp_path)
    assert result.status == "sandbox_error"
    assert "bwrap" in result.stderr


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeout_is_explicit(
    timeout: float, tmp_path: Path, monkeypatch
) -> None:
    def forbid_launch(*args, **kwargs):
        raise AssertionError("Invalid timeouts must fail before subprocess launch")

    monkeypatch.setattr(subprocess, "Popen", forbid_launch)
    with pytest.raises(ValueError, match="finite positive"):
        run_jailed(["/usr/bin/true"], tmp_path, timeout)


def test_code_limit_counts_utf8_bytes() -> None:
    with pytest.raises(ValueError, match="UTF-8 bytes"):
        run_python("#" + "\u00e9" * (MAX_CODE_BYTES // 2))


@pytest.fixture
def jail():
    probe = run_python("print(42)")
    if probe.status == "sandbox_error":
        pytest.skip(f"bubblewrap namespaces unavailable: {probe.stderr}")
    assert probe.status == "ok", probe


def test_python_stdlib_and_clean_request_state(jail) -> None:
    first = run_python("import math; x = math.comb(40, 20); print(x)")
    assert first.status == "ok"
    assert first.stdout.strip() == "137846528820"
    second = run_python("print(x)")
    assert second.status == "runtime_error"
    assert "NameError" in second.stderr


def test_python_errors_are_not_success(jail) -> None:
    result = run_python("print(42); raise ValueError('regression')")
    assert result.status == "runtime_error"
    assert result.stdout.strip() == "42"
    assert "ValueError: regression" in result.stderr


@pytest.mark.parametrize(
    "diagnostic", ["bwrap: forged setup failure", "Jail exec failed: forged failure"]
)
def test_guest_stderr_cannot_forge_jail_failure(jail, diagnostic: str) -> None:
    result = run_python(
        f"import sys; print({diagnostic!r}, file=sys.stderr); raise SystemExit(1)",
        timeout=2,
    )
    assert result.status == "runtime_error"
    assert result.returncode == 1
    assert result.stderr.strip() == diagnostic


def test_real_bwrap_setup_failure_remains_explicit(jail, tmp_path: Path) -> None:
    result = run_jailed(["/usr/bin/true"], tmp_path / "missing", timeout=2)
    assert result.status == "sandbox_error"
    assert result.returncode != 0
    assert "bwrap:" in result.stderr


@pytest.mark.parametrize("failure", ["missing", "format"])
def test_jailed_exec_setup_failure_is_not_a_guest_error(
    jail, tmp_path: Path, failure: str
) -> None:
    if failure == "format":
        executable = tmp_path / "invalid-executable"
        executable.write_text("not an executable\n", encoding="ascii")
        executable.chmod(0o700)
    result = run_jailed(["/work/invalid-executable"], tmp_path, timeout=2)
    assert result.status == "sandbox_error", result
    assert result.returncode != 0
    assert "Jail exec failed:" in result.stderr
    assert "/work/invalid-executable" in result.stderr


def test_startup_descriptor_is_closed_for_guest_and_parent(
    jail, monkeypatch, tmp_path: Path
) -> None:
    from neural_compiler.bridge import execution

    original = execution._supervise
    descriptors = []

    def capture(command, timeout, output_limit, pass_fds=(), *, stdin_fd=None):
        assert stdin_fd is not None
        fd = stdin_fd
        assert fd not in pass_fds
        descriptors.append(fd)
        code = (
            "import errno, os, stat\n"
            "assert os.read(0, 1) == b''\n"
            "try:\n"
            "    os.write(0, b'forged report')\n"
            "except OSError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('Guest can write startup channel')\n"
            "try:\n"
            "    ancestor = os.open('/proc/1/fd/0', os.O_RDWR)\n"
            "except OSError as exc:\n"
            "    if exc.errno not in (errno.ENOENT, errno.EACCES, errno.EPERM, errno.ENXIO):\n"
            "        raise\n"
            "else:\n"
            "    os.close(ancestor)\n"
            "    raise AssertionError('Ancestor startup descriptor leaked')\n"
            "for entry in os.listdir('/proc/self/fd'):\n"
            "    try:\n"
            "        mode = os.fstat(int(entry)).st_mode\n"
            "    except OSError as exc:\n"
            "        if exc.errno != errno.EBADF:\n"
            "            raise\n"
            "    else:\n"
            "        assert not stat.S_ISSOCK(mode), 'Socket descriptor leaked into guest'\n"
            "try:\n"
            f"    os.fstat({fd})\n"
            "except OSError:\n"
            "    print('closed')\n"
            "else:\n"
            "    raise AssertionError('Startup descriptor leaked')"
        )
        command = [*command[:-1], code]
        return original(command, timeout, output_limit, pass_fds, stdin_fd=stdin_fd)

    monkeypatch.setattr(execution, "_supervise", capture)
    result = run_jailed(
        ["/usr/bin/python3", "-I", "-c", "placeholder"], tmp_path, timeout=2
    )
    assert result.status == "ok", result
    assert result.stdout.strip() == "closed"
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("report", [b"", b"invalid report", _JAIL_READY + b"x"])
def test_missing_or_invalid_startup_report_cannot_be_success(
    monkeypatch, tmp_path: Path, report: bytes
) -> None:
    from neural_compiler.bridge import execution

    def fake_supervise(command, timeout, output_limit, pass_fds=(), *, stdin_fd=None):
        assert stdin_fd is not None
        os.write(stdin_fd, report)
        return execution.ExecutionResult("ok", "42\n", returncode=0)

    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(execution, "_supervise", fake_supervise)
    result = run_jailed(["/usr/bin/true"], tmp_path, timeout=2)
    assert result.status == "sandbox_error"
    assert "startup report" in result.stderr
    assert result.stdout == "42\n"


@pytest.mark.parametrize("extra,status", [(0, "ok"), (1, "output_limit")])
def test_python_output_budget_at_exact_boundary(jail, extra: int, status: str) -> None:
    result = run_python(f"print('x' * {64 * 1024 - 1 + extra})")
    assert result.status == status
    assert len(result.stdout.encode("utf-8")) == 64 * 1024


def test_host_file_is_not_visible(jail, tmp_path: Path) -> None:
    sentinel = tmp_path / "host-only"
    sentinel.write_text("test sentinel", encoding="utf-8")
    result = run_python(f"print(open({str(sentinel)!r}).read())")
    assert result.status == "runtime_error"
    assert "FileNotFoundError" in result.stderr
    assert "test sentinel" not in result.stdout


def test_cli_runs_python_with_structured_failure(jail, tmp_path: Path, capsys) -> None:
    import json

    source = tmp_path / "prog.py"
    source.write_text("raise ValueError('cli regression')", encoding="utf-8")
    assert main(["--run-python", str(source)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "runtime_error"
    assert "cli regression" in result["stderr"]


@pytest.mark.parametrize("action", ["--run-python", "--run-wat", "--run-hex"])
def test_cli_accepts_exact_utf8_source_limit_without_changing_newlines(
    tmp_path, monkeypatch, capsys, action
):
    from neural_compiler import bridge

    raw = b"#" + b"\xc3\xa9" * (MAX_CODE_BYTES // 2 - 3) + b"\r\nabc"
    source = tmp_path / "boundary.py"
    source.write_bytes(raw)
    received = []

    def fake_runtime(code, timeout=20):
        received.append(code)
        return bridge.ExecutionResult("ok", "42\n")

    monkeypatch.setattr(bridge, action[2:].replace("-", "_"), fake_runtime)
    assert main([action, str(source)]) == 0
    assert received == [raw.decode("utf-8").replace("\r\n", "\n")]
    assert '"status": "ok"' in capsys.readouterr().out


@pytest.mark.parametrize(
    "action", ["--run-c", "--check-imports", "--run-wat", "--run-hex"]
)
def test_cli_source_ingestion_reads_only_the_bounded_prefix(
    tmp_path, monkeypatch, action
):
    from contextlib import contextmanager
    from neural_compiler import bridge

    source = tmp_path / "oversized-source"
    source.write_bytes(b"x" * (MAX_CODE_BYTES + 2))
    open_file = Path.open
    sizes = []

    @contextmanager
    def bounded_open(path, mode="r", **kwargs):
        assert mode == "rb", "Source must be bounded by bytes before UTF-8 decoding"
        with open_file(path, mode, **kwargs) as stream:

            def bounded_read(size=-1):
                assert 0 < size <= MAX_CODE_BYTES + 1
                sizes.append(size)
                return stream.read(size)

            yield SimpleNamespace(read=bounded_read)

    def reject_processing(*args, **kwargs):
        pytest.fail("Oversized source must not reach execution or AST processing")

    monkeypatch.setattr(Path, "open", bounded_open)
    monkeypatch.setattr(bridge, "run_c", reject_processing)
    monkeypatch.setattr(bridge, "run_wat", reject_processing)
    monkeypatch.setattr(bridge, "run_hex", reject_processing)
    monkeypatch.setattr(bridge, "evaluate_import_policy", reject_processing)
    with pytest.raises(ValueError, match="Program exceeds .* UTF-8 bytes"):
        main([action, str(source)])
    assert sizes == [MAX_CODE_BYTES + 1]


@pytest.mark.parametrize(
    "action,code,dependency,work_args,status",
    [
        (
            "--run-wat",
            '(module (func (export "solve") (result i64) i64.const 42))',
            "wasmtime",
            (),
            "ok",
        ),
        ("--run-hex", "b8 2a 00 00 00 c3", "unicorn", (), "ok"),
        (
            "--run-wat",
            '(module (func (export "solve") (result i64) (loop $again (br $again)) i64.const 0))',
            "wasmtime",
            ("--wat-fuel", "1000"),
            "timeout",
        ),
        (
            "--run-hex",
            "eb fe",
            "unicorn",
            ("--hex-max-insns", "100"),
            "timeout",
        ),
    ],
)
def test_cli_standalone_runtime_uses_jailed_worker(
    jail, tmp_path: Path, capsys, action, code, dependency, work_args, status
):
    import importlib.util
    import json

    if importlib.util.find_spec(dependency) is None:
        pytest.skip(f"{dependency} unavailable; no unjailed fallback")
    source = tmp_path / "program"
    source.write_text(code, encoding="utf-8")
    assert main(["--timeout", "3", *work_args, action, str(source)]) == (
        0 if status == "ok" else 1
    )
    result = json.loads(capsys.readouterr().out)
    if status == "ok":
        assert result == {
            "status": "ok",
            "stdout": "42\n",
            "stderr": "",
            "returncode": 0,
        }
    else:
        assert result["status"] == "timeout" and result["returncode"] == 3
        assert result["stdout"] == ""
        diagnostic = "fuel" if dependency == "wasmtime" else "instruction limit"
        assert diagnostic in result["stderr"]


def test_run_jailed_command_assembly_and_fd_plumbing(
    monkeypatch, tmp_path: Path
) -> None:
    from contextlib import contextmanager
    from neural_compiler.bridge import execution
    from neural_compiler.bridge.cgroups import CgroupLimits
    from neural_compiler.bridge.seccomp import SeccompPolicy

    recorded: list[tuple[list[str], tuple[int, ...]]] = []

    @contextmanager
    def fake_filter(_policy):
        yield 17

    @contextmanager
    def fake_cgroup(_limits):
        m_fd = os.memfd_create("test-cgroup-member", os.MFD_CLOEXEC)
        s_fd = os.memfd_create("test-cgroup-status", os.MFD_CLOEXEC)
        try:
            yield m_fd, s_fd
        finally:
            os.close(m_fd)
            os.close(s_fd)

    def fake_supervise(command, timeout, output_limit, pass_fds=(), *, stdin_fd=None):
        recorded.append((list(command), tuple(pass_fds)))
        assert stdin_fd is not None
        os.write(stdin_fd, execution._JAIL_READY)
        return execution.ExecutionResult("ok", "done\n", returncode=0)

    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(execution, "export_filter", fake_filter)
    monkeypatch.setattr(execution, "request_cgroup", fake_cgroup)
    monkeypatch.setattr(execution, "_supervise", fake_supervise)

    res_ro = run_jailed(
        ["/usr/bin/python3", "/work/a.py"],
        tmp_path,
        writable=False,
        runtime_prefix=Path("/usr"),
    )
    assert res_ro.status == "ok"
    cmd_ro, fds_ro = recorded[-1]
    assert fds_ro == ()
    assert "--ro-bind" in cmd_ro and "--bind" not in cmd_ro
    assert cmd_ro.count("/usr") == 2

    res_rw = run_jailed(
        ["/work/prog"],
        tmp_path,
        writable=True,
        runtime_prefix=Path("/opt/venv"),
        seccomp=SeccompPolicy(("read", "write", "exit_group")),
        cgroup=CgroupLimits(tmp_path, 4096, 16),
    )
    assert res_rw.status == "ok"
    cmd_rw, fds_rw = recorded[-1]
    assert len(fds_rw) == 3 and fds_rw[0] == 17
    bwrap_idx = cmd_rw.index("/usr/bin/bwrap")
    assert bwrap_idx > 0
    if "--cgroup" in cmd_rw[:bwrap_idx]:
        assert cmd_rw[1] == "--cgroup"
    else:
        assert cmd_rw[:4] == [
            "/usr/bin/python3",
            "-I",
            "-c",
            execution._CGROUP_LAUNCHER,
        ]
    bind_idx = cmd_rw.index("--bind")
    assert cmd_rw[bind_idx + 1 : bind_idx + 3] == [str(tmp_path.resolve()), "/work"]
    assert "/opt/venv" in cmd_rw
    seccomp_idx = cmd_rw.index("--seccomp")
    assert cmd_rw[seccomp_idx + 1] == "17"


@pytest.mark.parametrize(
    "returncode,diagnostic,status,message",
    [
        (1, b"bwrap: guest diagnostic\n", "runtime_error", "bwrap:"),
        (-signal.SIGXCPU, b"", "timeout", "CPU time limit exceeded"),
    ],
)
def test_supervise_classifies_nonzero_and_sigxcpu_failures(
    monkeypatch, returncode, diagnostic, status, message
) -> None:
    from types import SimpleNamespace

    stdout_read, stdout_write = os.pipe()
    os.close(stdout_write)
    stderr_read, stderr_write = os.pipe()
    try:
        os.write(stderr_write, diagnostic)
    finally:
        os.close(stderr_write)
    with os.fdopen(stdout_read, "rb") as stdout, os.fdopen(stderr_read, "rb") as stderr:
        process = SimpleNamespace(
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            wait=lambda timeout=None: returncode,
        )
        monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
        result = _supervise(["fixture-not-executed"], timeout=2, output_limit=1024)
    assert result.status == status
    assert message in result.stderr
    assert result.returncode == returncode


@pytest.mark.parametrize("stage_delay,expected", [(1, [8]), (6, [])])
def test_python_preparation_consumes_shared_deadline(
    monkeypatch, stage_delay, expected
):
    from neural_compiler.bridge import execution, imports

    now = 0
    received = []
    write_text = Path.write_text
    evaluate = imports.evaluate_import_policy

    def delayed_policy(*args, **kwargs):
        nonlocal now
        report = evaluate(*args, **kwargs)
        now += stage_delay
        return report

    def delayed_write(path, *args, **kwargs):
        nonlocal now
        result = write_text(path, *args, **kwargs)
        now += stage_delay
        return result

    def fake_run_jailed(command, workdir, timeout=20, **kwargs):
        received.append(timeout)
        return execution.ExecutionResult("ok", "6\n")

    monkeypatch.setattr(execution, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(imports, "evaluate_import_policy", delayed_policy)
    monkeypatch.setattr(Path, "write_text", delayed_write)
    monkeypatch.setattr(execution, "run_jailed", fake_run_jailed)
    result = run_python(
        "import math\nprint(math.factorial(3))",
        timeout=10,
        allowed_imports=imports.CANDIDATE_MATH_MODULES,
    )
    assert received == expected
    assert result.status == ("ok" if expected else "timeout")
    if not expected:
        assert "setup" in result.stderr.lower()


def test_run_python_static_import_policy_prefilter(monkeypatch) -> None:
    from neural_compiler.bridge import execution
    from neural_compiler.bridge.imports import CANDIDATE_MATH_MODULES

    monkeypatch.setattr(
        execution, "run_jailed", lambda *a, **kw: pytest.fail("Must not launch jail")
    )
    disallowed = run_python(
        "import subprocess\nprint(1)\n", allowed_imports=CANDIDATE_MATH_MODULES
    )
    assert disallowed.status == "sandbox_error"
    assert "subprocess" in disallowed.stderr

    unresolved = run_python(
        "__import__('os')\n", allowed_imports=CANDIDATE_MATH_MODULES
    )
    assert unresolved.status == "sandbox_error"
    assert "__import__" in unresolved.stderr

    syntax_err = run_python("def broken(:\n", allowed_imports=CANDIDATE_MATH_MODULES)
    assert syntax_err.status == "compile_error"
    assert "syntax" in syntax_err.stderr.lower()

    launched: list[list[str]] = []
    monkeypatch.setattr(
        execution,
        "run_jailed",
        lambda cmd, *a, **kw: (
            launched.append(list(cmd)) or execution.ExecutionResult("ok", "6\n")
        ),
    )
    allowed = run_python(
        "import math\nprint(math.factorial(3))\n",
        allowed_imports=CANDIDATE_MATH_MODULES,
    )
    assert allowed.status == "ok" and allowed.stdout.strip() == "6"
    assert len(launched) == 1


def test_bwrap_no_proc_opt_in_and_etc_alternatives_python_resolution(
    monkeypatch, tmp_path: Path
) -> None:
    from neural_compiler.bridge import execution

    recorded: list[list[str]] = []

    def fake_supervise(command, timeout, output_limit, pass_fds=(), *, stdin_fd=None):
        recorded.append(list(command))
        assert stdin_fd is not None
        os.write(stdin_fd, execution._JAIL_READY)
        return execution.ExecutionResult("ok", "ok\n", returncode=0)

    monkeypatch.setattr(execution.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(execution, "_supervise", fake_supervise)

    monkeypatch.delenv("NEURAL_COMPILER_BWRAP_NO_PROC", raising=False)
    res_default = run_jailed(["/usr/bin/true"], tmp_path)
    assert res_default.status == "ok"
    assert "--proc" in recorded[-1]

    monkeypatch.setenv("NEURAL_COMPILER_BWRAP_NO_PROC", "1")
    res_no_proc = run_jailed(["/usr/bin/true"], tmp_path)
    assert res_no_proc.status == "ok"
    assert "--proc" not in recorded[-1]
    assert "--unshare-all" in recorded[-1]

    # /etc/alternatives/python3 -> /usr/bin/python3.13 resolves inside /usr.
    monkeypatch.setattr(execution.os.path, "islink", lambda p: p == "/usr/bin/python3")
    monkeypatch.setattr(
        execution.os, "readlink", lambda p: "/etc/alternatives/python3"
    )
    monkeypatch.setattr(
        execution.os.path, "realpath", lambda p: "/usr/bin/python3.13"
    )
    assert execution._resolve_jailed_executable("/usr/bin/python3") == "/usr/bin/python3.13"
    # Non-symlink or venv executables are preserved verbatim.
    assert execution._resolve_jailed_executable("/opt/venv/bin/python3") == "/opt/venv/bin/python3"

