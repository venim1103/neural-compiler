"""Per-request Linux namespace execution.

This is a P0 foundation, not a production security boundary: accepted policies and
independent containment qualification are still required for untrusted workloads.
"""

from __future__ import annotations

import math
import os
import selectors
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Mapping, Set
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from .cgroups import CgroupError, CgroupLimits, request_cgroup
from .launcher import JAIL_LAUNCHER_MOUNT, get_native_launcher
from .seccomp import SeccompError, SeccompPolicy, export_filter

SandboxMode = Literal["bwrap", "container"]
Status = Literal[
    "ok",
    "compile_error",
    "runtime_error",
    "timeout",
    "output_limit",
    "sandbox_error",
]


def _validate_sandbox_mode(sandbox: str) -> SandboxMode:
    if sandbox not in get_args(SandboxMode):
        raise ValueError(
            f"Unsupported sandbox mode: {sandbox!r} (valid: {', '.join(get_args(SandboxMode))})"
        )
    return sandbox  # type: ignore[return-value]


def _validate_execution_status(status: str) -> None:
    if status not in get_args(Status):
        raise ValueError(f"Unknown execution status: {status!r}")


@dataclass(frozen=True)
class ExecutionResult:
    status: Status
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None

    def __post_init__(self) -> None:
        _validate_execution_status(self.status)
        if self.status == "ok" and self.returncode not in (None, 0):
            raise ValueError("ok results require returncode 0 or None")


def _sandbox_error(
    error: Exception, result: ExecutionResult | None = None
) -> ExecutionResult:
    return ExecutionResult(
        "sandbox_error",
        "" if result is None else result.stdout,
        str(error) if result is None else f"{result.stderr}\n{error}".strip(),
        None if result is None else result.returncode,
    )


MAX_CODE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 64 * 1024
MEMORY_BYTES = 512 * 1024 * 1024
_JAIL_READY = b"neural-compiler-jail-ready\n"
_JAIL_EXEC_ERROR = b"Jail exec failed: "

_LAUNCHER = f"""
import os, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[1]), int(sys.argv[1])))
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[2]), int(sys.argv[2]) + 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
status = os.dup(0)
os.close(0)
if os.open("/dev/null", os.O_RDONLY) != 0:
    raise OSError("Failed to restore guest stdin")
os.set_inheritable(0, True)
if os.write(status, {_JAIL_READY!r}) != {len(_JAIL_READY)}:
    raise OSError("Incomplete jail startup report")
try:
    os.execv(sys.argv[3], sys.argv[3:])
except OSError as exc:
    report = ({_JAIL_EXEC_ERROR!r} + (repr(sys.argv[3]) + ": " + str(exc)).encode("utf-8", errors="replace"))[:4096]
    if os.write(status, report) != len(report):
        raise OSError("Incomplete jail exec failure report")
    os.close(status)
    raise SystemExit(125)
"""

_CONTAINER_SECCOMP_LAUNCHER = f"""
import ctypes, os, resource, sys
filter_fd = int(sys.argv[1])
chunks = []
while True:
    chunk = os.read(filter_fd, 4096)
    if not chunk:
        break
    chunks.append(chunk)
os.close(filter_fd)
bpf = b"".join(chunks)
if not bpf or len(bpf) % 8 != 0 or len(bpf) > 4096 * 8:
    raise OSError("Invalid seccomp BPF program")
libc = ctypes.CDLL(None, use_errno=True)
libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
libc.prctl.restype = ctypes.c_int
resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]), int(sys.argv[2])))
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[3]), int(sys.argv[3]) + 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
status = os.dup(0)
os.close(0)
if os.open("/dev/null", os.O_RDONLY) != 0:
    raise OSError("Failed to restore guest stdin")
os.set_inheritable(0, True)
if os.write(status, {_JAIL_READY!r}) != {len(_JAIL_READY)}:
    raise OSError("Incomplete jail startup report")
if libc.prctl(38, 1, 0, 0, 0) != 0:
    err = ctypes.get_errno()
    report = ({_JAIL_EXEC_ERROR!r} + f"'prctl(PR_SET_NO_NEW_PRIVS)': {{os.strerror(err)}}".encode("utf-8", errors="replace"))[:4096]
    os.write(status, report)
    os.close(status)
    raise SystemExit(125)
class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
buf = ctypes.create_string_buffer(bpf, len(bpf))
prog = _SockFprog(len(bpf) // 8, ctypes.addressof(buf))
if libc.prctl(22, 2, ctypes.addressof(prog), 0, 0) != 0:
    err = ctypes.get_errno()
    report = ({_JAIL_EXEC_ERROR!r} + f"'prctl(PR_SET_SECCOMP)': {{os.strerror(err)}}".encode("utf-8", errors="replace"))[:4096]
    os.write(status, report)
    os.close(status)
    raise SystemExit(125)
try:
    os.execv(sys.argv[4], sys.argv[4:])
except OSError as exc:
    report = ({_JAIL_EXEC_ERROR!r} + (repr(sys.argv[4]) + ": " + str(exc)).encode("utf-8", errors="replace"))[:4096]
    if os.write(status, report) != len(report):
        raise OSError("Incomplete jail exec failure report")
    os.close(status)
    raise SystemExit(125)
"""

_CGROUP_LAUNCHER = """
import os, sys
membership, status = map(int, sys.argv[1:3])
try:
    os.set_inheritable(status, False)
    if os.write(membership, b"0") != 1:
        raise OSError("Incomplete cgroup membership write")
    os.close(membership)
    os.execv(sys.argv[3], sys.argv[3:])
except OSError as exc:
    os.write(status, ("Cgroup setup failed: " + str(exc)).encode("utf-8")[:4096])
    os._exit(125)
"""


def validate_code(code: str) -> None:
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise ValueError(f"Program exceeds {MAX_CODE_BYTES} UTF-8 bytes")


def _validate_execution_budget(timeout: float, output_limit: int) -> None:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if type(output_limit) is not int or output_limit <= 0:
        raise ValueError("output_limit must be a positive integer")


def _supervise(
    command: list[str],
    timeout: float,
    output_limit: int,
    pass_fds: tuple[int, ...] = (),
    *,
    stdin_fd: int | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ExecutionResult:
    deadline = time.monotonic() + timeout
    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL if stdin_fd is None else stdin_fd,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "start_new_session": True,
        "pass_fds": pass_fds,
    }
    if cwd is not None:
        popen_kwargs["cwd"] = str(cwd)
    if env is not None:
        popen_kwargs["env"] = dict(env)
    try:
        process = subprocess.Popen(command, **popen_kwargs)  # type: ignore[call-overload]
    except OSError as exc:
        return ExecutionResult("sandbox_error", stderr=str(exc))

    assert process.stdout is not None and process.stderr is not None
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    total = 0
    status: Status = "ok"
    diagnostic = ""
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status, diagnostic = "timeout", "Wall-clock deadline exceeded"
                    break
                for key, _ in selector.select(remaining):
                    chunk = os.read(key.fileobj.fileno(), 8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    buffers[key.data].extend(chunk[: max(0, output_limit - total)])
                    total += len(chunk)
                    if total > output_limit:
                        status, diagnostic = (
                            "output_limit",
                            f"Output exceeds {output_limit} bytes",
                        )
                        break
                if status != "ok":
                    break
        if status == "ok":
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                status, diagnostic = "timeout", "Wall-clock deadline exceeded"
    finally:
        # On timeout or supervisor failure, kill before reaping so this PID cannot
        # be reused while it is still being used as the process-group identifier.
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        process.stdout.close()
        process.stderr.close()

    stdout = buffers["stdout"].decode("utf-8", errors="replace")
    stderr = buffers["stderr"].decode("utf-8", errors="replace")
    if diagnostic:
        stderr = f"{stderr}\n{diagnostic}".strip()
    elif process.returncode:
        if process.returncode == -signal.SIGXCPU:
            status = "timeout"
            stderr = f"{stderr}\nCPU time limit exceeded".strip()
        else:
            status = "runtime_error"
            if not stderr:
                stderr = f"Process exited with code {process.returncode}"
    return ExecutionResult(status, stdout, stderr, process.returncode)


_BWRAP_NO_PROC_ENV = "NEURAL_COMPILER_BWRAP_NO_PROC"


def _resolve_jailed_executable(executable: str) -> str:
    """Resolve symlinks that detour through `/etc/` (e.g. Colab `/etc/alternatives`)."""
    try:
        if os.path.islink(executable):
            target = os.readlink(executable)
            if target.startswith("/etc/"):
                resolved = os.path.realpath(executable)
                if resolved.startswith("/usr/"):
                    return resolved
    except OSError:
        pass
    return executable


def _rewrite_container_command(command: list[str], workdir: Path) -> list[str]:
    """Map `/work` guest paths onto the private host temp directory in container mode."""
    resolved = str(workdir.resolve())
    rewritten: list[str] = []
    for token in command:
        if token == "/work":
            rewritten.append(resolved)
        elif token.startswith("/work/"):
            rewritten.append(os.path.join(resolved, token[len("/work/") :]))
        else:
            rewritten.append(token)
    return rewritten


def _canonicalize_container_stderr(
    stderr: str, workdir: Path, container_tmp: str | None
) -> str:
    """Replace randomized container temp paths in stderr with canonical `/work` and `/tmp`."""
    if not stderr:
        return stderr
    normalized = stderr
    for raw_work in dict.fromkeys((str(workdir.resolve()), str(workdir))):
        if raw_work and raw_work != "/work":
            normalized = normalized.replace(raw_work, "/work")
    if container_tmp:
        for raw_tmp in dict.fromkeys((str(Path(container_tmp).resolve()), container_tmp)):
            if raw_tmp and raw_tmp != "/tmp":
                normalized = normalized.replace(raw_tmp, "/tmp")
    return normalized


def _build_bwrap_base_args(
    workdir: Path,
    *,
    writable: bool = False,
    runtime_prefix: Path | None = None,
) -> list[str] | None:
    """Build the common bubblewrap isolation prefix, or None if bwrap is absent."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None
    resolved_workdir = workdir.resolve()
    args = [
        bwrap,
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
    ]
    if os.environ.get(_BWRAP_NO_PROC_ENV) != "1":
        args += ["--proc", "/proc"]
    args += [
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
    ]
    if runtime_prefix is not None and runtime_prefix != Path("/usr"):
        args += ["--ro-bind", str(runtime_prefix), str(runtime_prefix)]
    args += [
        "--bind" if writable else "--ro-bind",
        str(resolved_workdir),
        "/work",
        "--chdir",
        "/work",
    ]
    return args


def run_jailed(
    command: list[str],
    workdir: Path,
    timeout: float = 20,
    *,
    writable: bool = False,
    output_limit: int = MAX_OUTPUT_BYTES,
    runtime_prefix: Path | None = None,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Run a trusted command specification against guest files in a private jail.

    Guest stdout/stderr are data, never a status/control protocol. The default
    ``sandbox="bwrap"`` requires bubblewrap + user namespaces and deliberately
    never falls back automatically. Callers running inside an already-isolated
    disposable outer container without ``CLONE_NEWUSER`` (e.g. Kaggle) may
    explicitly opt into ``sandbox="container"``, which enforces a private temp
    workdir/TMPDIR, cleared env, hard ``setrlimit`` caps, process-group
    supervision, and optional ``PR_SET_SECCOMP`` BPF filtering without bwrap.
    Optional cgroups require an existing caller-delegated subtree; this function
    never enables controllers or changes host delegation. Synchronous setup is
    charged to the timeout but is not itself interruptible by the supervisor.
    """
    sandbox_mode = _validate_sandbox_mode(sandbox)
    _validate_execution_budget(timeout, output_limit)
    deadline = time.monotonic() + timeout
    resolved_workdir = workdir.resolve()
    args: list[str] = []
    if sandbox_mode == "bwrap":
        bwrap_args = _build_bwrap_base_args(
            resolved_workdir,
            writable=writable,
            runtime_prefix=runtime_prefix,
        )
        if bwrap_args is None:
            return ExecutionResult(
                "sandbox_error", stderr="bubblewrap (bwrap) is required"
            )
        args = bwrap_args
    result: ExecutionResult | None = None
    try:
        startup_reader, startup_writer = socket.socketpair(
            socket.AF_UNIX, socket.SOCK_DGRAM
        )
        with (
            startup_reader,
            startup_writer,
            tempfile.TemporaryDirectory(prefix="neural-compiler-tmp-")
            if sandbox_mode == "container"
            else nullcontext(None) as container_tmp,
            request_cgroup(cgroup)
            if cgroup is not None
            else nullcontext(None) as group_fds,
            export_filter(seccomp)
            if seccomp is not None
            else nullcontext(None) as filter_fd,
        ):
            startup_reader.setblocking(False)
            native_launcher = get_native_launcher()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result = ExecutionResult(
                    "timeout", stderr="Jail setup exhausted the wall-clock deadline"
                )
                return result
            if sandbox_mode == "bwrap":
                if filter_fd is not None:
                    args += ["--seccomp", str(filter_fd)]
                if native_launcher is not None:
                    args += [
                        "--ro-bind",
                        str(native_launcher),
                        JAIL_LAUNCHER_MOUNT,
                        JAIL_LAUNCHER_MOUNT,
                        "--jail",
                        str(MEMORY_BYTES),
                        str(math.ceil(remaining)),
                        *command,
                    ]
                else:
                    args += [
                        _resolve_jailed_executable("/usr/bin/python3"),
                        "-I",
                        "-c",
                        _LAUNCHER,
                        str(MEMORY_BYTES),
                        str(math.ceil(remaining)),
                        *command,
                    ]
            else:
                container_cmd = _rewrite_container_command(command, resolved_workdir)
                if native_launcher is not None:
                    if filter_fd is not None:
                        args = [
                            str(native_launcher),
                            "--jail-seccomp",
                            str(filter_fd),
                            str(MEMORY_BYTES),
                            str(math.ceil(remaining)),
                            *container_cmd,
                        ]
                    else:
                        args = [
                            str(native_launcher),
                            "--jail",
                            str(MEMORY_BYTES),
                            str(math.ceil(remaining)),
                            *container_cmd,
                        ]
                else:
                    if filter_fd is not None:
                        args = [
                            _resolve_jailed_executable("/usr/bin/python3"),
                            "-I",
                            "-c",
                            _CONTAINER_SECCOMP_LAUNCHER,
                            str(filter_fd),
                            str(MEMORY_BYTES),
                            str(math.ceil(remaining)),
                            *container_cmd,
                        ]
                    else:
                        args = [
                            _resolve_jailed_executable("/usr/bin/python3"),
                            "-I",
                            "-c",
                            _LAUNCHER,
                            str(MEMORY_BYTES),
                            str(math.ceil(remaining)),
                            *container_cmd,
                        ]
            inherited = () if filter_fd is None else (filter_fd,)
            if group_fds is not None:
                # Join before guest processes spawn. The status fd closes on
                # exec, so guest output cannot forge setup diagnostics.
                if native_launcher is not None:
                    args = [
                        str(native_launcher),
                        "--cgroup",
                        *(str(fd) for fd in group_fds),
                        *args,
                    ]
                else:
                    args = [
                        "/usr/bin/python3",
                        "-I",
                        "-c",
                        _CGROUP_LAUNCHER,
                        *(str(fd) for fd in group_fds),
                        *args,
                    ]
                inherited += group_fds
            # The launcher's non-inheritable duplicate closes on successful exec.
            if sandbox_mode == "container":
                assert container_tmp is not None
                result = _supervise(
                    args,
                    remaining,
                    output_limit,
                    pass_fds=inherited,
                    stdin_fd=startup_writer.fileno(),
                    cwd=resolved_workdir,
                    env={"PATH": "/usr/bin:/bin", "TMPDIR": container_tmp},
                )
            else:
                result = _supervise(
                    args,
                    remaining,
                    output_limit,
                    pass_fds=inherited,
                    stdin_fd=startup_writer.fileno(),
                )
            if result.status in {"ok", "runtime_error"}:
                try:
                    report = startup_reader.recv(len(_JAIL_READY) + 1)
                except BlockingIOError:
                    report = b""
                if report != _JAIL_READY:
                    result = ExecutionResult(
                        "sandbox_error",
                        result.stdout,
                        f"{result.stderr}\nMissing or invalid jail startup report".strip(),
                        result.returncode,
                    )
                else:
                    try:
                        failure = startup_reader.recv(4097)
                    except BlockingIOError:
                        failure = b""
                    if failure:
                        diagnostic = (
                            failure.decode("utf-8", errors="replace")
                            if failure.startswith(_JAIL_EXEC_ERROR)
                            and len(failure) <= 4096
                            else "Invalid jail exec failure report"
                        )
                        result = ExecutionResult(
                            "sandbox_error",
                            result.stdout,
                            f"{result.stderr}\n{diagnostic}".strip(),
                            result.returncode,
                        )
            if group_fds is not None:
                os.lseek(group_fds[1], 0, os.SEEK_SET)
                diagnostic = os.read(group_fds[1], 4096)
                if diagnostic:
                    result = ExecutionResult(
                        "sandbox_error",
                        result.stdout,
                        diagnostic.decode("utf-8", errors="replace"),
                        result.returncode,
                    )
            if sandbox_mode == "container" and result.stderr:
                normalized_stderr = _canonicalize_container_stderr(
                    result.stderr, resolved_workdir, container_tmp
                )
                if normalized_stderr != result.stderr:
                    result = ExecutionResult(
                        result.status,
                        result.stdout,
                        normalized_stderr,
                        result.returncode,
                    )
        return result
    except (SeccompError, CgroupError, OSError) as exc:
        return _sandbox_error(exc, result)


def run_python(
    code: str,
    timeout: float = 20,
    *,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    allowed_imports: Set[str] | None = None,
    allow_unresolved_imports: bool = False,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Execute Python with bounded output and a supervised subprocess deadline.

    Synchronous import/source setup consumes the allowance but is not interruptible.
    """
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    _validate_execution_budget(timeout, output_limit)
    deadline = time.monotonic() + timeout
    if allowed_imports is not None:
        from .imports import evaluate_import_policy

        try:
            report = evaluate_import_policy(
                code,
                allowed_imports,
                allow_unresolved=allow_unresolved_imports,
            )
        except SyntaxError as exc:
            return ExecutionResult(
                "compile_error",
                stderr=f"Import policy syntax check failed: {exc}",
            )
        if not report.compliant:
            blocked = [site.module for site in (*report.disallowed, *report.unresolved)]
            return ExecutionResult(
                "sandbox_error",
                stderr=f"Blocked by static import policy: {', '.join(blocked)}",
            )
    result = None
    try:
        with tempfile.TemporaryDirectory(prefix="neural-compiler-") as directory:
            work = Path(directory)
            (work / "prog.py").write_text(code, encoding="utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ExecutionResult(
                    "timeout", stderr="Python setup exhausted the wall-clock deadline"
                )
            result = run_jailed(
                [
                    _resolve_jailed_executable("/usr/bin/python3"),
                    "-I",
                    "-u",
                    "/work/prog.py",
                ],
                work,
                remaining,
                output_limit=output_limit,
                seccomp=seccomp,
                cgroup=cgroup,
                sandbox=sandbox_mode,
            )
        return result
    except OSError as exc:
        return _sandbox_error(exc, result)
