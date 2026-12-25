"""In-jail C99 and assembly compilation + execution through the supervised bridge.

This is a P1 bridge prerequisite, not a production security boundary: compiled
binaries still require accepted seccomp/cgroup policies and independent
containment qualification before running untrusted workloads.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import execution as _execution
from . import runtime
from .cgroups import CgroupLimits
from .execution import (
    MAX_OUTPUT_BYTES,
    MEMORY_BYTES,
    ExecutionResult,
    SandboxMode,
    _build_bwrap_base_args,
    _canonicalize_container_stderr,
    _resolve_jailed_executable,
    _sandbox_error,
    _validate_execution_budget,
    _validate_sandbox_mode,
    run_jailed,
    run_python,
    validate_code,
)
from .seccomp import SeccompPolicy

ASM_HARNESS = (
    "#include <stdio.h>\n"
    "long long solve(void);\n"
    'int main(void){printf("%lld\\n", solve());return 0;}\n'
)


def _validate_runtime_budget(
    language: str, budget: int, name: str = "execution budget"
) -> None:
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"{name} must be a positive integer")
    counter = ctypes.c_uint64 if language == "wat" else ctypes.c_size_t
    if counter(budget).value != budget:
        raise ValueError(
            f"{name} exceeds the unsigned {8 * ctypes.sizeof(counter)}-bit counter range"
        )


def _request_deadline(timeout: float, output_limit: int) -> float:
    _validate_execution_budget(timeout, output_limit)
    return time.monotonic() + timeout


def _compile_and_run(
    compile_command: list[str],
    workdir: Path,
    deadline: float,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    compile_seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return ExecutionResult(
            "timeout", stderr="Native setup exhausted the wall-clock deadline"
        )
    compiled = run_jailed(
        compile_command,
        workdir,
        remaining,
        writable=True,
        output_limit=output_limit,
        seccomp=compile_seccomp,
        cgroup=cgroup,
        sandbox=sandbox,
    )
    if compiled.status != "ok":
        status = (
            "compile_error" if compiled.status == "runtime_error" else compiled.status
        )
        return ExecutionResult(
            status,
            compiled.stdout,
            compiled.stderr,
            compiled.returncode,
        )
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return ExecutionResult(
            "timeout",
            stderr="Compilation exhausted the wall-clock deadline",
        )
    return run_jailed(
        ["/work/prog"],
        workdir,
        remaining,
        writable=False,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox,
    )


CCompiler = Literal["gcc", "tcc"]
CSanitizer = Literal["none", "ubsan"]

_C_COMPILER_COMMANDS: dict[CCompiler, list[str]] = {
    "gcc": [
        "/usr/bin/gcc",
        "-std=c99",
        "-pedantic-errors",
        "-O2",
        "-o",
        "/work/prog",
        "/work/prog.c",
        "-lm",
    ],
    "tcc": [
        "/usr/bin/tcc",
        "-Wall",
        "-Werror",
        "-o",
        "/work/prog",
        "/work/prog.c",
        "-lm",
    ],
}

_C_SANITIZER_FLAGS: dict[CSanitizer, tuple[str, ...]] = {
    "none": (),
    "ubsan": (
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
    ),
}


def _build_c_compile_command(
    compiler: CCompiler, sanitizer: CSanitizer
) -> list[str]:
    if compiler not in _C_COMPILER_COMMANDS:
        raise ValueError(f"Unsupported C compiler: {compiler!r}")
    if sanitizer not in _C_SANITIZER_FLAGS:
        raise ValueError(f"Unsupported C sanitizer mode: {sanitizer!r}")
    if sanitizer != "none" and compiler != "gcc":
        raise ValueError(
            f"C sanitizer mode {sanitizer!r} requires compiler='gcc', not {compiler!r}"
        )
    base = list(_C_COMPILER_COMMANDS[compiler])
    extra = _C_SANITIZER_FLAGS[sanitizer]
    if extra:
        # Insert sanitizer flags before `-o` so both compile and link stages see them.
        out_index = base.index("-o")
        base[out_index:out_index] = list(extra)
    return base


_INT128_HINT = (
    "Hint: __int128 is not supported in strict C99/tcc; "
    "use int64_t/uint64_t (long long) with a modular addition/doubling mulmod helper "
    "to avoid 64-bit multiplication overflow."
)


def run_c(
    code: str,
    timeout: float = 20,
    *,
    compiler: CCompiler = "gcc",
    sanitizer: CSanitizer = "none",
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    compile_seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Compile C inside a writable jail (`gcc` C99 or `tcc`), then run read-only."""
    sandbox_mode = _validate_sandbox_mode(sandbox)
    compile_command = _build_c_compile_command(compiler, sanitizer)
    validate_code(code)
    deadline = _request_deadline(timeout, output_limit)
    result = None
    try:
        with tempfile.TemporaryDirectory(prefix="neural-compiler-c-") as directory:
            work = Path(directory)
            (work / "prog.c").write_text(code, encoding="utf-8")
            result = _compile_and_run(
                compile_command,
                work,
                deadline,
                output_limit=output_limit,
                seccomp=seccomp,
                compile_seccomp=compile_seccomp,
                cgroup=cgroup,
                sandbox=sandbox_mode,
            )
        if (
            result.status == "compile_error"
            and ("__int128" in code or "__int128" in result.stderr)
            and _INT128_HINT not in result.stderr
        ):
            stderr = f"{result.stderr}\n{_INT128_HINT}".strip()
            result = ExecutionResult(
                result.status,
                result.stdout,
                stderr,
                result.returncode,
            )
        return result
    except OSError as exc:
        return _sandbox_error(exc, result)


def run_asm(
    code: str,
    timeout: float = 20,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    compile_seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Assemble and link a `long long solve(void)` routine inside the jail."""
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    deadline = _request_deadline(timeout, output_limit)
    result = None
    try:
        with tempfile.TemporaryDirectory(prefix="neural-compiler-asm-") as directory:
            work = Path(directory)
            (work / "solve.s").write_text(code + "\n", encoding="utf-8")
            (work / "main.c").write_text(ASM_HARNESS, encoding="utf-8")
            result = _compile_and_run(
                [
                    "/usr/bin/gcc",
                    "-no-pie",
                    "-o",
                    "/work/prog",
                    "/work/main.c",
                    "/work/solve.s",
                ],
                work,
                deadline,
                output_limit=output_limit,
                seccomp=seccomp,
                compile_seccomp=compile_seccomp,
                cgroup=cgroup,
                sandbox=sandbox_mode,
            )
        return result
    except OSError as exc:
        return _sandbox_error(exc, result)


def _run_jailed_runtime(
    language: str,
    code: str,
    budget: int,
    timeout: float,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    _validate_runtime_budget(language, budget)
    deadline = _request_deadline(timeout, output_limit)
    result = None
    try:
        runtime_source = Path(runtime.__file__).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(
            prefix=f"neural-compiler-{language}-"
        ) as directory:
            work = Path(directory)
            (work / "runtime.py").write_text(runtime_source, encoding="utf-8")
            (work / "program").write_text(code, encoding="utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ExecutionResult(
                    "timeout", stderr="Native setup exhausted the wall-clock deadline"
                )
            result = run_jailed(
                [
                    _resolve_jailed_executable(sys.executable),
                    "-I",
                    "/work/runtime.py",
                    language,
                    "/work/program",
                    str(budget),
                ],
                work,
                remaining,
                writable=False,
                output_limit=output_limit,
                runtime_prefix=Path(sys.prefix),
                seccomp=seccomp,
                cgroup=cgroup,
                sandbox=sandbox_mode,
            )
    except OSError as exc:
        return _sandbox_error(exc, result)
    if result.status == "runtime_error":
        mapped = {2: "compile_error", 3: "timeout", 4: "sandbox_error"}.get(
            result.returncode
        )
        if mapped is not None:
            return ExecutionResult(
                mapped,
                result.stdout,
                result.stderr,
                result.returncode,
            )
    return result


_DEFAULT_RUN_JAILED = run_jailed
_DISABLE_WASM_WORKER_ENV = "NEURAL_COMPILER_DISABLE_WASM_WORKER"
_WORKER_RESPONSE_GRACE_SECONDS = 0.25
_WORKER_READY_MAX_BYTES = 16 * 1024


def _send_frame_sock(sock: socket.socket, payload: bytes, deadline: float) -> None:
    frame = memoryview(struct.pack(">I", len(payload)) + payload)
    sent = 0
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_WRITE)
        while sent < len(frame):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Wall-clock deadline exceeded")
            events = selector.select(remaining)
            if not events:
                raise TimeoutError("Wall-clock deadline exceeded")
            try:
                written = sock.send(frame[sent:])
            except (BlockingIOError, InterruptedError):
                continue
            if written <= 0:
                raise BrokenPipeError("Wasm worker closed control socket")
            sent += written


def _recv_exact_sock(sock: socket.socket, length: int, deadline: float) -> bytes:
    buf = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        while len(buf) < length:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Wall-clock deadline exceeded")
            events = selector.select(remaining)
            if not events:
                raise TimeoutError("Wall-clock deadline exceeded")
            try:
                chunk = sock.recv(length - len(buf))
            except (BlockingIOError, InterruptedError):
                continue
            if not chunk:
                raise EOFError("Wasm worker closed control socket")
            buf.extend(chunk)
    return bytes(buf)


def _recv_frame_sock(sock: socket.socket, max_bytes: int, deadline: float) -> bytes:
    header = _recv_exact_sock(sock, 4, deadline)
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > max_bytes:
        raise ValueError(f"Invalid worker response frame size: {length}")
    return _recv_exact_sock(sock, length, deadline)


class _PrewarmedWasmWorker:
    """Long-lived jailed Wasmtime zygote that forks a fresh child per request."""

    def __init__(
        self,
        sandbox: SandboxMode,
        *,
        bwrap_no_proc: bool,
        executable: str,
        prefix: str,
    ) -> None:
        self.sandbox = sandbox
        self.bwrap_no_proc = bwrap_no_proc
        self.executable = executable
        self.prefix = prefix
        self._lock = threading.Lock()
        self._owner_pid = os.getpid()
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._workdir: tempfile.TemporaryDirectory[str] | None = None
        self._container_tmp: tempfile.TemporaryDirectory[str] | None = None
        self.worker_pid: int | None = None

    def _detach_after_fork(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._proc is not None and self._proc.stderr is not None:
            try:
                self._proc.stderr.close()
            except OSError:
                pass
        self._sock = None
        self._proc = None
        self._workdir = None
        self._container_tmp = None
        self.worker_pid = None
        self._owner_pid = os.getpid()

    def _close_locked(self, *, graceful: bool = True) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        proc = self._proc
        self._proc = None
        self.worker_pid = None
        if proc is not None:
            if proc.poll() is None:
                if graceful:
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
        if self._workdir is not None:
            try:
                self._workdir.cleanup()
            except OSError:
                pass
            self._workdir = None
        if self._container_tmp is not None:
            try:
                self._container_tmp.cleanup()
            except OSError:
                pass
            self._container_tmp = None

    def close(self) -> None:
        with self._lock:
            if self._owner_pid != os.getpid():
                self._detach_after_fork()
                return
            self._close_locked(graceful=True)

    def _read_startup_stderr(self) -> tuple[str, int | None]:
        proc = self._proc
        if proc is None:
            return "", None
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        stderr = ""
        if proc.stderr is not None:
            try:
                stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
            except OSError:
                stderr = ""
        return stderr, proc.returncode

    def _start_locked(self, deadline: float) -> ExecutionResult | None:
        runtime_source = Path(runtime.__file__).read_text(encoding="utf-8")
        workdir = tempfile.TemporaryDirectory(prefix="neural-compiler-wasm-worker-")
        container_tmp: tempfile.TemporaryDirectory[str] | None = None
        host_sock: socket.socket | None = None
        worker_sock: socket.socket | None = None
        try:
            work = Path(workdir.name)
            (work / "runtime.py").write_text(runtime_source, encoding="utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                workdir.cleanup()
                return ExecutionResult(
                    "timeout",
                    stderr="Wasm worker startup exhausted the wall-clock deadline",
                )
            python_exe = _resolve_jailed_executable(self.executable)
            popen_kwargs: dict[str, object] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
                "start_new_session": True,
            }
            if self.sandbox == "bwrap":
                bwrap_args = _build_bwrap_base_args(
                    work,
                    writable=False,
                    runtime_prefix=Path(self.prefix),
                )
                if bwrap_args is None:
                    workdir.cleanup()
                    return ExecutionResult(
                        "sandbox_error", stderr="bubblewrap (bwrap) is required"
                    )
                cmd = [
                    *bwrap_args,
                    python_exe,
                    "-I",
                    "/work/runtime.py",
                    "--worker",
                    str(MEMORY_BYTES),
                ]
            else:
                container_tmp = tempfile.TemporaryDirectory(
                    prefix="neural-compiler-wasm-tmp-"
                )
                cmd = [
                    python_exe,
                    "-I",
                    str(work / "runtime.py"),
                    "--worker",
                    str(MEMORY_BYTES),
                ]
                popen_kwargs["cwd"] = str(work.resolve())
                popen_kwargs["env"] = {
                    "PATH": "/usr/bin:/bin",
                    "TMPDIR": container_tmp.name,
                }

            host_sock, worker_sock = socket.socketpair(
                socket.AF_UNIX, socket.SOCK_STREAM
            )
            popen_kwargs["stdin"] = worker_sock.fileno()
            try:
                proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[call-overload]
            finally:
                worker_sock.close()
                worker_sock = None

            host_sock.setblocking(False)
            self._workdir = workdir
            self._container_tmp = container_tmp
            self._proc = proc
            self._sock = host_sock
            host_sock = None
            workdir = None  # type: ignore[assignment]
            container_tmp = None

            try:
                raw_ready = _recv_frame_sock(
                    self._sock, _WORKER_READY_MAX_BYTES, deadline
                )
            except TimeoutError:
                self._close_locked(graceful=False)
                return ExecutionResult(
                    "timeout",
                    stderr="Wasm worker startup exhausted the wall-clock deadline",
                )
            except (EOFError, OSError, ValueError) as exc:
                stderr, returncode = self._read_startup_stderr()
                self._close_locked(graceful=False)
                detail = stderr or str(exc)
                return ExecutionResult(
                    "sandbox_error",
                    stderr=detail,
                    returncode=returncode,
                )

            try:
                ready_msg = json.loads(raw_ready.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._close_locked(graceful=False)
                return ExecutionResult(
                    "sandbox_error", stderr=f"Invalid worker startup message: {exc}"
                )

            if not isinstance(ready_msg, dict) or not ready_msg.get("ready"):
                err_text = str(
                    ready_msg.get("error", "Wasm worker failed to initialize")
                    if isinstance(ready_msg, dict)
                    else "Wasm worker failed to initialize"
                )
                status_code = (
                    int(ready_msg["status"])
                    if isinstance(ready_msg, dict)
                    and isinstance(ready_msg.get("status"), int)
                    else 4
                )
                self._close_locked(graceful=True)
                return ExecutionResult(
                    "sandbox_error", stderr=err_text, returncode=status_code
                )

            self.worker_pid = (
                int(ready_msg["pid"])
                if isinstance(ready_msg.get("pid"), int)
                else proc.pid
            )
            return None
        except OSError as exc:
            self._close_locked(graceful=False)
            return _sandbox_error(exc)
        finally:
            if worker_sock is not None:
                worker_sock.close()
            if host_sock is not None:
                host_sock.close()
            if container_tmp is not None:
                container_tmp.cleanup()
            if workdir is not None:
                workdir.cleanup()

    def execute(
        self,
        code: str,
        fuel: int,
        deadline: float,
        output_limit: int,
    ) -> ExecutionResult:
        with self._lock:
            if self._owner_pid != os.getpid():
                self._detach_after_fork()
            if self.sandbox == "bwrap" and _execution.shutil.which("bwrap") is None:
                self._close_locked(graceful=True)
                return ExecutionResult(
                    "sandbox_error", stderr="bubblewrap (bwrap) is required"
                )

            for attempt in range(2):
                was_warm = (
                    self._proc is not None
                    and self._proc.poll() is None
                    and self._sock is not None
                )
                if not was_warm:
                    self._close_locked(graceful=False)
                    startup_error = self._start_locked(deadline)
                    if startup_error is not None:
                        return startup_error

                assert self._sock is not None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ExecutionResult(
                        "timeout",
                        stderr="Native setup exhausted the wall-clock deadline",
                    )

                request_payload = json.dumps(
                    {
                        "code": code,
                        "fuel": fuel,
                        "timeout": remaining,
                        "output_limit": output_limit,
                    }
                ).encode("utf-8")
                try:
                    _send_frame_sock(self._sock, request_payload, deadline)
                    raw_response = _recv_frame_sock(
                        self._sock,
                        output_limit * 4 + 16384,
                        deadline + _WORKER_RESPONSE_GRACE_SECONDS,
                    )
                except TimeoutError:
                    self._close_locked(graceful=False)
                    return ExecutionResult(
                        "timeout", stderr="Wall-clock deadline exceeded"
                    )
                except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
                    self._close_locked(graceful=False)
                    if was_warm and attempt == 0:
                        continue
                    return ExecutionResult(
                        "sandbox_error", stderr=f"Wasm worker IPC failed: {exc}"
                    )
                except ValueError as exc:
                    self._close_locked(graceful=False)
                    return ExecutionResult("sandbox_error", stderr=str(exc))

                try:
                    payload = json.loads(raw_response.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("Worker response must be a JSON object")
                    status = payload["status"]
                    stdout = str(payload.get("stdout", ""))
                    stderr = str(payload.get("stderr", ""))
                    returncode = payload.get("returncode")
                    if returncode is not None and type(returncode) is not int:
                        raise ValueError("Invalid worker returncode")
                    if (
                        self.sandbox == "container"
                        and stderr
                        and self._workdir is not None
                    ):
                        stderr = _canonicalize_container_stderr(
                            stderr,
                            Path(self._workdir.name),
                            None
                            if self._container_tmp is None
                            else self._container_tmp.name,
                        )
                    return ExecutionResult(status, stdout, stderr, returncode)
                except (KeyError, TypeError, UnicodeDecodeError, ValueError) as exc:
                    self._close_locked(graceful=False)
                    return ExecutionResult(
                        "sandbox_error",
                        stderr=f"Invalid worker response payload: {exc}",
                    )

            return ExecutionResult(
                "sandbox_error", stderr="Wasm worker failed to restart"
            )


_WASM_WORKERS_LOCK = threading.Lock()
_WASM_WORKERS: dict[tuple[SandboxMode, bool, str, str], _PrewarmedWasmWorker] = {}


def _get_wasm_worker(sandbox: SandboxMode) -> _PrewarmedWasmWorker:
    key = (
        sandbox,
        os.environ.get(_execution._BWRAP_NO_PROC_ENV) == "1",
        sys.executable,
        sys.prefix,
    )
    with _WASM_WORKERS_LOCK:
        worker = _WASM_WORKERS.get(key)
        if worker is None:
            worker = _PrewarmedWasmWorker(
                sandbox,
                bwrap_no_proc=key[1],
                executable=key[2],
                prefix=key[3],
            )
            _WASM_WORKERS[key] = worker
        return worker


def shutdown_wasm_workers() -> None:
    """Shut down all pre-warmed jailed Wasmtime workers and clean up temp dirs."""
    with _WASM_WORKERS_LOCK:
        workers = list(_WASM_WORKERS.values())
        _WASM_WORKERS.clear()
    for worker in workers:
        worker.close()


atexit.register(shutdown_wasm_workers)


def _should_use_wasm_worker(
    *,
    seccomp: SeccompPolicy | None,
    cgroup: CgroupLimits | None,
) -> bool:
    return (
        seccomp is None
        and cgroup is None
        and run_jailed is _DEFAULT_RUN_JAILED
        and os.environ.get(_DISABLE_WASM_WORKER_ENV) != "1"
    )


def run_wat(
    code: str,
    fuel: int = 20_000_000_000,
    timeout: float = 20,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Execute WAT (`export "solve" -> i64`) in a jailed Wasmtime worker.

    Uses a pre-warmed jailed Wasmtime fork-per-request worker when no custom
    per-request seccomp/cgroup policy is supplied, avoiding repeated Python +
    Wasmtime cold starts while isolating each request in a fresh forked child
    with per-request `RLIMIT_CPU`, fuel, and memory limits.

    Fuel must be a positive integer representable by an unsigned 64-bit counter.
    Missing/unloadable runtime imports are sandbox_error, not guest errors.
    """
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    _validate_runtime_budget("wat", fuel, "fuel")
    deadline = _request_deadline(timeout, output_limit)
    if _should_use_wasm_worker(seccomp=seccomp, cgroup=cgroup):
        return _get_wasm_worker(sandbox_mode).execute(
            code, fuel, deadline, output_limit
        )
    return _run_jailed_runtime(
        "wat",
        code,
        fuel,
        timeout,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox_mode,
    )


def run_hex(
    code: str,
    max_insns: int = 200_000_000,
    timeout: float = 20,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Emulate raw x86-64 machine-code hex in a jailed Unicorn process.

    The positive instruction budget must be representable by C ``size_t``.
    Missing/unloadable runtime imports are sandbox_error, not guest errors.
    """
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    try:
        blob = bytes.fromhex(code)
    except ValueError:
        return ExecutionResult(
            "compile_error",
            stderr="not an even-length hex string (whitespace only between bytes)",
        )
    if not blob:
        return ExecutionResult("compile_error", stderr="empty hex string")
    return _run_jailed_runtime(
        "hex",
        code,
        max_insns,
        timeout,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox_mode,
    )


Language = Literal["python", "c", "asm", "wat", "hex", "dsl"]
ALL_LANGUAGES: tuple[Language, ...] = ("python", "c", "asm", "wat", "hex", "dsl")
DEFAULT_WAT_FUEL = 20_000_000_000
DEFAULT_DSL_FUEL = 2_000_000_000


@dataclass(frozen=True)
class BridgePolicy:
    """Shared execution and containment configuration across bridge tiers.

    Import allowlists are snapshotted so caller mutation cannot change admission.
    """

    timeout: float = 20.0
    output_limit: int = MAX_OUTPUT_BYTES
    seccomp: SeccompPolicy | None = None
    compile_seccomp: SeccompPolicy | None = None
    cgroup: CgroupLimits | None = None
    allowed_imports: Set[str] | None = None
    allow_unresolved_imports: bool = False
    c_compiler: CCompiler = "gcc"
    c_sanitizer: CSanitizer = "none"
    wat_fuel: int = DEFAULT_WAT_FUEL
    dsl_fuel: int | None = None
    hex_max_insns: int = 200_000_000
    sandbox: SandboxMode = "bwrap"

    def __post_init__(self) -> None:
        _validate_execution_budget(self.timeout, self.output_limit)
        _validate_sandbox_mode(self.sandbox)
        _build_c_compile_command(self.c_compiler, self.c_sanitizer)
        _validate_runtime_budget("wat", self.wat_fuel, "wat_fuel")
        if self.dsl_fuel is not None:
            _validate_runtime_budget("wat", self.dsl_fuel, "dsl_fuel")
        _validate_runtime_budget("hex", self.hex_max_insns, "hex_max_insns")
        if self.allowed_imports is not None:
            object.__setattr__(self, "allowed_imports", frozenset(self.allowed_imports))


def execute_program(
    language: Language,
    code: str,
    policy: BridgePolicy = BridgePolicy(),
    *,
    timeout: float | None = None,
) -> ExecutionResult:
    """Dispatch `code` to the jailed executor for `language` under `policy`."""
    effective_timeout = policy.timeout if timeout is None else timeout
    if language == "python":
        return run_python(
            code,
            timeout=effective_timeout,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            cgroup=policy.cgroup,
            allowed_imports=policy.allowed_imports,
            allow_unresolved_imports=policy.allow_unresolved_imports,
            sandbox=policy.sandbox,
        )
    if language == "c":
        return run_c(
            code,
            timeout=effective_timeout,
            compiler=policy.c_compiler,
            sanitizer=policy.c_sanitizer,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            compile_seccomp=policy.compile_seccomp,
            cgroup=policy.cgroup,
            sandbox=policy.sandbox,
        )
    if language == "asm":
        return run_asm(
            code,
            timeout=effective_timeout,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            compile_seccomp=policy.compile_seccomp,
            cgroup=policy.cgroup,
            sandbox=policy.sandbox,
        )
    if language == "wat":
        return run_wat(
            code,
            fuel=policy.wat_fuel,
            timeout=effective_timeout,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            cgroup=policy.cgroup,
            sandbox=policy.sandbox,
        )
    if language == "hex":
        return run_hex(
            code,
            max_insns=policy.hex_max_insns,
            timeout=effective_timeout,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            cgroup=policy.cgroup,
            sandbox=policy.sandbox,
        )
    if language == "dsl":
        from neural_compiler.ir import dsl as ir_dsl

        effective_fuel = (
            policy.dsl_fuel
            if policy.dsl_fuel is not None
            else (
                policy.wat_fuel
                if policy.wat_fuel != DEFAULT_WAT_FUEL
                else DEFAULT_DSL_FUEL
            )
        )
        return ir_dsl.run_dsl(
            code,
            fuel=effective_fuel,
            timeout=effective_timeout,
            output_limit=policy.output_limit,
            seccomp=policy.seccomp,
            cgroup=policy.cgroup,
            sandbox=policy.sandbox,
        )
    raise ValueError(f"Unsupported execution language: {language!r}")
