"""In-jail C99 and assembly compilation + execution through the supervised bridge.

This is a P1 bridge prerequisite, not a production security boundary: compiled
binaries still require accepted seccomp/cgroup policies and independent
containment qualification before running untrusted workloads.
"""

from __future__ import annotations

import ctypes
import sys
import tempfile
import time
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import runtime
from .cgroups import CgroupLimits
from .execution import (
    MAX_OUTPUT_BYTES,
    ExecutionResult,
    SandboxMode,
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

    Fuel must be a positive integer representable by an unsigned 64-bit counter.
    Missing/unloadable runtime imports are sandbox_error, not guest errors.
    """
    return _run_jailed_runtime(
        "wat",
        code,
        fuel,
        timeout,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox,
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
