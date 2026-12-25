"""Standalone jailed harness for the research Wasm and x86 emulation paths.

Supports two execution modes:
- One-shot CLI (`runtime.py <wat|hex> <source-path> <budget>`).
- Pre-warmed fork-per-request Wasmtime worker (`runtime.py --worker <memory-bytes>`),
  which imports Wasmtime and builds the Engine once inside the jail, then forks a
  fresh isolated child process (with per-request `RLIMIT_CPU`, process group, output
  cap, and hard `SIGKILL` + `waitpid` supervision) for each WAT/DSL request.
"""

from __future__ import annotations

import json
import math
import os
import resource
import selectors
import signal
import struct
import sys
import time
from pathlib import Path
from typing import Any

_MAX_LIST_OUTPUT_ELEMENTS = 1024
_MAX_WORKER_REQUEST_BYTES = 256 * 1024
_WORKER_FSIZE_BYTES = 16 * 1024 * 1024
_WORKER_NOFILE_LIMIT = 64


def _build_wasmtime_engine(wasmtime_mod: Any) -> Any:
    config = wasmtime_mod.Config()
    config.consume_fuel = True
    config.parallel_compilation = False
    # Wasmtime's large default virtual reservations conflict with RLIMIT_AS.
    config.memory_reservation = 0
    config.memory_guard_size = 0
    if hasattr(type(config), "memory_reservation_for_growth"):
        config.memory_reservation_for_growth = 0
    elif hasattr(type(config), "dynamic_memory_reserved_for_growth"):
        config.dynamic_memory_reserved_for_growth = 0
    return wasmtime_mod.Engine(config)


def _run_wat_with_engine(
    wasmtime_mod: Any, engine: Any, code: str, fuel: int
) -> tuple[int, str]:
    try:
        module = wasmtime_mod.Module(engine, code)
    except wasmtime_mod.WasmtimeError as exc:
        return 2, str(exc)
    store = wasmtime_mod.Store(engine)
    store.set_fuel(fuel)
    store.set_limits(memory_size=64 * 1024 * 1024, table_elements=100_000, instances=1)
    try:
        instance = wasmtime_mod.Instance(store, module, [])
        exports = instance.exports(store)
        solve = exports.get("solve")
        i64_type = wasmtime_mod.ValType.i64()
        if isinstance(solve, wasmtime_mod.Func):
            signature = solve.type(store)
            if (
                signature.params
                or not (1 <= len(signature.results) <= 16)
                or any(res_type != i64_type for res_type in signature.results)
            ):
                return 1, "solve must take no arguments and return 1 to 16 i64 values"
            result = solve(store)
            if len(signature.results) == 1:
                return 0, str(result)
            return 0, " ".join(str(v) for v in result)

        solve_list = exports.get("solve_list")
        if not isinstance(solve_list, wasmtime_mod.Func):
            return 1, "Module must export a function named solve"
        signature = solve_list.type(store)
        if (
            signature.params
            or len(signature.results) != 1
            or signature.results[0] != i64_type
        ):
            return 1, "solve_list must take no arguments and return one i64 handle"
        memory = exports.get("memory")
        if not isinstance(memory, wasmtime_mod.Memory):
            return 1, "solve_list module must export linear memory"
        hdr = int(solve_list(store))
        mem_len = memory.data_len(store)
        if hdr <= 0 or hdr + 12 > mem_len:
            return 1, f"solve_list returned invalid list handle: {hdr}"
        length, _cap, data_ptr = struct.unpack(
            "<III", memory.read(store, hdr, hdr + 12)
        )
        if length > _MAX_LIST_OUTPUT_ELEMENTS:
            return (
                1,
                f"List output length {length} exceeds maximum ({_MAX_LIST_OUTPUT_ELEMENTS})",
            )
        if length == 0:
            return 0, ""
        end_ptr = data_ptr + length * 8
        if end_ptr > mem_len:
            return 1, "solve_list data pointer out of bounds"
        values = struct.unpack(f"<{length}q", memory.read(store, data_ptr, end_ptr))
        return 0, " ".join(str(v) for v in values)
    except wasmtime_mod.Trap as exc:
        return (
            3 if exc.trap_code == wasmtime_mod.TrapCode.OUT_OF_FUEL else 1
        ), str(exc)
    except wasmtime_mod.WasmtimeError as exc:
        return 1, str(exc)


def run_wat(code: str, fuel: int) -> tuple[int, str]:
    try:
        import wasmtime
    except (ImportError, OSError) as exc:
        return 4, f"Wasmtime runtime unavailable: {exc}"
    engine = _build_wasmtime_engine(wasmtime)
    return _run_wat_with_engine(wasmtime, engine, code, fuel)


def run_hex(code: str, max_insns: int) -> tuple[int, str]:
    try:
        from unicorn import UC_ARCH_X86, UC_MODE_64, Uc, UcError
        from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_RIP, UC_X86_REG_RSP
    except (ImportError, OSError) as exc:
        return 4, f"Unicorn runtime unavailable: {exc}"

    blob = bytes.fromhex(code)
    base, stack, ret = 0x100000, 0x800000, 0x300000
    emulator = Uc(UC_ARCH_X86, UC_MODE_64)
    emulator.ctl_set_tcg_buffer_size(32 * 1024 * 1024)
    emulator.mem_map(base, 0x100000)
    emulator.mem_map(stack - 0x100000, 0x200000)
    emulator.mem_map(ret, 0x1000)
    emulator.mem_write(base, blob)
    rsp = stack - 0x1000
    emulator.mem_write(rsp, ret.to_bytes(8, "little"))
    emulator.reg_write(UC_X86_REG_RSP, rsp)
    try:
        emulator.emu_start(base, ret, count=max_insns)
    except UcError as exc:
        return 1, str(exc)
    if (
        emulator.reg_read(UC_X86_REG_RIP) != ret
        or emulator.reg_read(UC_X86_REG_RSP) != rsp + 8
    ):
        return 3, "did not return before the instruction limit"
    value = emulator.reg_read(UC_X86_REG_RAX)
    return 0, str(value - (1 << 64) if value >> 63 else value)


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(data):
        try:
            written = os.write(fd, view[sent:])
        except InterruptedError:
            continue
        if written <= 0:
            raise BrokenPipeError("Short write on worker control socket")
        sent += written


def _read_exact_fd(fd: int, length: int, *, allow_eof: bool) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        try:
            chunk = os.read(fd, length - len(chunks))
        except InterruptedError:
            continue
        if not chunk:
            if allow_eof and not chunks:
                return b""
            raise EOFError("Unexpected EOF on worker control socket")
        chunks.extend(chunk)
    return bytes(chunks)


def _send_frame_fd(fd: int, payload: bytes) -> None:
    _write_all_fd(fd, struct.pack(">I", len(payload)) + payload)


def _recv_frame_fd(fd: int, max_bytes: int) -> bytes | None:
    header = _read_exact_fd(fd, 4, allow_eof=True)
    if not header:
        return None
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > max_bytes:
        raise ValueError(f"Invalid worker request frame size: {length}")
    return _read_exact_fd(fd, length, allow_eof=False)


def _execute_wat_in_fork(
    wasmtime_mod: Any,
    engine: Any,
    ctrl_fd: int,
    code: str,
    fuel: int,
    timeout: float,
    output_limit: int,
) -> dict[str, Any]:
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        pid = os.fork()
    except OSError:
        for fd in (out_r, out_w, err_r, err_w):
            os.close(fd)
        raise

    if pid == 0:
        try:
            os.close(ctrl_fd)
            os.close(out_r)
            os.close(err_r)
            os.setsid()
            cpu_secs = max(1, math.ceil(timeout))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs + 1))
            os.dup2(out_w, 1)
            os.dup2(err_w, 2)
            if out_w not in (1, 2):
                os.close(out_w)
            if err_w not in (1, 2):
                os.close(err_w)
            status_code, output = _run_wat_with_engine(wasmtime_mod, engine, code, fuel)
            payload = (output + "\n").encode("utf-8", errors="replace")
            _write_all_fd(1 if status_code == 0 else 2, payload)
            os._exit(status_code)
        except BaseException as exc:
            try:
                _write_all_fd(
                    2, f"Worker child error: {exc}\n".encode("utf-8", errors="replace")
                )
            except OSError:
                pass
            os._exit(1)

    os.close(out_w)
    os.close(err_w)
    deadline = time.monotonic() + timeout
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    total = 0
    status = "ok"
    diagnostic = ""
    wait_status: int | None = None
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(out_r, selectors.EVENT_READ, "stdout")
            selector.register(err_r, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status, diagnostic = "timeout", "Wall-clock deadline exceeded"
                    break
                for key, _ in selector.select(remaining):
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fd)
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
            poll_sleep = 0.0002
            while True:
                waited_pid, wstatus = os.waitpid(pid, os.WNOHANG)
                if waited_pid == pid:
                    wait_status = wstatus
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status, diagnostic = "timeout", "Wall-clock deadline exceeded"
                    break
                time.sleep(min(poll_sleep, remaining))
                poll_sleep = min(poll_sleep * 2.0, 0.005)
    finally:
        if wait_status is None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, wait_status = os.waitpid(pid, 0)
        os.close(out_r)
        os.close(err_r)

    returncode = os.waitstatus_to_exitcode(wait_status)
    stdout = buffers["stdout"].decode("utf-8", errors="replace")
    stderr = buffers["stderr"].decode("utf-8", errors="replace")
    if diagnostic:
        stderr = f"{stderr}\n{diagnostic}".strip()
    elif returncode != 0:
        if returncode == -signal.SIGXCPU:
            status = "timeout"
            stderr = f"{stderr}\nCPU time limit exceeded".strip()
        else:
            status = {
                2: "compile_error",
                3: "timeout",
                4: "sandbox_error",
            }.get(returncode, "runtime_error")
            if not stderr:
                stderr = f"Process exited with code {returncode}"
    return {
        "status": status,
        "stdout": stdout,
        "stderr": stderr,
        "returncode": returncode,
    }


def _serve_wat_worker(memory_bytes: int) -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    ctrl_fd = os.dup(0)
    os.set_inheritable(ctrl_fd, False)
    os.close(0)
    if os.open("/dev/null", os.O_RDONLY) != 0:
        raise OSError("Failed to restore worker stdin")
    os.set_inheritable(0, True)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(
            resource.RLIMIT_FSIZE, (_WORKER_FSIZE_BYTES, _WORKER_FSIZE_BYTES)
        )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(
            resource.RLIMIT_NOFILE, (_WORKER_NOFILE_LIMIT, _WORKER_NOFILE_LIMIT)
        )
        try:
            import wasmtime
        except (ImportError, OSError) as exc:
            _send_frame_fd(
                ctrl_fd,
                json.dumps(
                    {
                        "ready": False,
                        "status": 4,
                        "error": f"Wasmtime runtime unavailable: {exc}",
                    }
                ).encode("utf-8"),
            )
            return 4

        engine = _build_wasmtime_engine(wasmtime)
        _send_frame_fd(
            ctrl_fd,
            json.dumps({"ready": True, "pid": os.getpid()}).encode("utf-8"),
        )

        while True:
            raw = _recv_frame_fd(ctrl_fd, _MAX_WORKER_REQUEST_BYTES)
            if raw is None:
                return 0
            req = json.loads(raw.decode("utf-8"))
            response = _execute_wat_in_fork(
                wasmtime,
                engine,
                ctrl_fd,
                str(req["code"]),
                int(req["fuel"]),
                float(req["timeout"]),
                int(req["output_limit"]),
            )
            _send_frame_fd(ctrl_fd, json.dumps(response).encode("utf-8"))
    except (BrokenPipeError, ConnectionResetError, EOFError):
        return 0
    finally:
        os.close(ctrl_fd)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        mem_limit = int(sys.argv[2]) if len(sys.argv) >= 3 else 512 * 1024 * 1024
        raise SystemExit(_serve_wat_worker(mem_limit))
    language, source, budget = sys.argv[1:]
    code = Path(source).read_text(encoding="utf-8")
    status, output = (
        run_wat(code, int(budget)) if language == "wat" else run_hex(code, int(budget))
    )
    print(output, file=sys.stdout if status == 0 else sys.stderr)
    raise SystemExit(status)
