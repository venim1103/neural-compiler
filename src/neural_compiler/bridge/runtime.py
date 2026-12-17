"""Standalone jailed harness for the research Wasm and x86 emulation paths."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

_MAX_LIST_OUTPUT_ELEMENTS = 1024


def run_wat(code: str, fuel: int) -> tuple[int, str]:
    try:
        import wasmtime
    except (ImportError, OSError) as exc:
        return 4, f"Wasmtime runtime unavailable: {exc}"

    config = wasmtime.Config()
    config.consume_fuel = True
    config.parallel_compilation = False
    # Wasmtime's large default virtual reservations conflict with RLIMIT_AS.
    config.memory_reservation = 0
    config.memory_guard_size = 0
    if hasattr(type(config), "memory_reservation_for_growth"):
        config.memory_reservation_for_growth = 0
    elif hasattr(type(config), "dynamic_memory_reserved_for_growth"):
        config.dynamic_memory_reserved_for_growth = 0
    engine = wasmtime.Engine(config)
    try:
        module = wasmtime.Module(engine, code)
    except wasmtime.WasmtimeError as exc:
        return 2, str(exc)
    store = wasmtime.Store(engine)
    store.set_fuel(fuel)
    store.set_limits(memory_size=64 * 1024 * 1024, table_elements=100_000, instances=1)
    try:
        instance = wasmtime.Instance(store, module, [])
        exports = instance.exports(store)
        solve = exports.get("solve")
        i64_type = wasmtime.ValType.i64()
        if isinstance(solve, wasmtime.Func):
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
        if not isinstance(solve_list, wasmtime.Func):
            return 1, "Module must export a function named solve"
        signature = solve_list.type(store)
        if (
            signature.params
            or len(signature.results) != 1
            or signature.results[0] != i64_type
        ):
            return 1, "solve_list must take no arguments and return one i64 handle"
        memory = exports.get("memory")
        if not isinstance(memory, wasmtime.Memory):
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
    except wasmtime.Trap as exc:
        return (3 if exc.trap_code == wasmtime.TrapCode.OUT_OF_FUEL else 1), str(exc)
    except wasmtime.WasmtimeError as exc:
        return 1, str(exc)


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


if __name__ == "__main__":
    language, source, budget = sys.argv[1:]
    code = Path(source).read_text(encoding="utf-8")
    status, output = (
        run_wat(code, int(budget)) if language == "wat" else run_hex(code, int(budget))
    )
    print(output, file=sys.stdout if status == 0 else sys.stderr)
    raise SystemExit(status)
