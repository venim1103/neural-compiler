"""R1 research track: compact typed surface DSL lowered to jailed Wasmtime (WAT).

Parses a statically-typed `i64` Python-subset via stdlib `ast` with lowered
math/number-theory intrinsics (`powmod`, `gcd`, `lcm`, `modinv`, `isqrt`,
`comb`, `fibmod`, `abs`, `min`, `max`), emits valid WebAssembly Text (WAT)
exporting `solve() -> i64`, and executes inside the existing jailed `run_wat`
sandbox (`bwrap` + `wasmtime` Cranelift + fuel limits).
"""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass

from neural_compiler.bridge.cgroups import CgroupLimits
from neural_compiler.bridge.execution import (
    MAX_OUTPUT_BYTES,
    ExecutionResult,
    SandboxMode,
    _validate_execution_budget,
    _validate_sandbox_mode,
    validate_code,
)
from neural_compiler.bridge.native import _validate_runtime_budget, run_wat
from neural_compiler.bridge.seccomp import SeccompPolicy

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_VALID_DSL_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DSL_INTRINSICS: tuple[str, ...] = (
    "abs",
    "min",
    "max",
    "gcd",
    "lcm",
    "powmod",
    "modinv",
    "isqrt",
    "comb",
    "fibmod",
)


class DSLCompileError(ValueError):
    """Invalid syntax, unsupported construct, or type error in the R1 surface DSL."""


def _validate_identifier(name: str, kind: str) -> None:
    if not _VALID_DSL_IDENT.fullmatch(name):
        raise DSLCompileError(
            f"Invalid {kind} name {name!r}: only ASCII letters, digits, and '_' are supported"
        )
    if name.startswith("__"):
        raise DSLCompileError(
            f"Invalid {kind} name {name!r}: names starting with '__' are reserved"
        )


_HELPER_WAT: dict[str, tuple[tuple[str, ...], str]] = {
    "__floordiv": (
        (),
        """  (func $__floordiv (param $a i64) (param $b i64) (result i64)
    (local $q i64)
    (local $r i64)
    (local.set $q (i64.div_s (local.get $a) (local.get $b)))
    (local.set $r (i64.rem_s (local.get $a) (local.get $b)))
    (if (i32.and
          (i64.ne (local.get $r) (i64.const 0))
          (i64.lt_s (i64.xor (local.get $a) (local.get $b)) (i64.const 0)))
      (then (local.set $q (i64.sub (local.get $q) (i64.const 1)))))
    (local.get $q))""",
    ),
    "__mod": (
        (),
        """  (func $__mod (param $a i64) (param $b i64) (result i64)
    (local $r i64)
    (local.set $r (i64.rem_s (local.get $a) (local.get $b)))
    (if (i32.and
          (i64.ne (local.get $r) (i64.const 0))
          (i64.lt_s (i64.xor (local.get $r) (local.get $b)) (i64.const 0)))
      (then (local.set $r (i64.add (local.get $r) (local.get $b)))))
    (local.get $r))""",
    ),
    "__abs": (
        (),
        """  (func $__abs (param $x i64) (result i64)
    (if (result i64) (i64.lt_s (local.get $x) (i64.const 0))
      (then (i64.sub (i64.const 0) (local.get $x)))
      (else (local.get $x))))""",
    ),
    "__min2": (
        (),
        """  (func $__min2 (param $a i64) (param $b i64) (result i64)
    (select (local.get $a) (local.get $b) (i64.le_s (local.get $a) (local.get $b))))""",
    ),
    "__max2": (
        (),
        """  (func $__max2 (param $a i64) (param $b i64) (result i64)
    (select (local.get $a) (local.get $b) (i64.ge_s (local.get $a) (local.get $b))))""",
    ),
    "__ipow": (
        (),
        """  (func $__ipow (param $base i64) (param $exp i64) (result i64)
    (local $res i64)
    (if (i64.lt_s (local.get $exp) (i64.const 0)) (then (unreachable)))
    (local.set $res (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.le_s (local.get $exp) (i64.const 0)))
        (if (i64.ne (i64.and (local.get $exp) (i64.const 1)) (i64.const 0))
          (then (local.set $res (i64.mul (local.get $res) (local.get $base)))))
        (local.set $base (i64.mul (local.get $base) (local.get $base)))
        (local.set $exp (i64.shr_u (local.get $exp) (i64.const 1)))
        (br $loop)))
    (local.get $res))""",
    ),
    "__mulmod": (
        ("__mod",),
        """  (func $__mulmod (param $a i64) (param $b i64) (param $m i64) (result i64)
    (local $res i64)
    (if (i64.le_s (local.get $m) (i64.const 0)) (then (unreachable)))
    (local.set $a (call $__mod (local.get $a) (local.get $m)))
    (local.set $b (call $__mod (local.get $b) (local.get $m)))
    (if (i64.le_s (local.get $m) (i64.const 3037000499))
      (then (return (i64.rem_u (i64.mul (local.get $a) (local.get $b)) (local.get $m)))))
    (local.set $res (i64.const 0))
    (block $done
      (loop $loop
        (br_if $done (i64.eqz (local.get $b)))
        (if (i64.ne (i64.and (local.get $b) (i64.const 1)) (i64.const 0))
          (then
            (local.set $res (i64.add (local.get $res) (local.get $a)))
            (if (i64.ge_u (local.get $res) (local.get $m))
              (then (local.set $res (i64.sub (local.get $res) (local.get $m)))))))
        (local.set $a (i64.add (local.get $a) (local.get $a)))
        (if (i64.ge_u (local.get $a) (local.get $m))
          (then (local.set $a (i64.sub (local.get $a) (local.get $m)))))
        (local.set $b (i64.shr_u (local.get $b) (i64.const 1)))
        (br $loop)))
    (local.get $res))""",
    ),
    "__powmod": (
        ("__mod", "__mulmod"),
        """  (func $__powmod (param $base i64) (param $exp i64) (param $m i64) (result i64)
    (local $res i64)
    (if (i32.or (i64.le_s (local.get $m) (i64.const 0))
                (i64.lt_s (local.get $exp) (i64.const 0)))
      (then (unreachable)))
    (if (i64.eq (local.get $m) (i64.const 1)) (then (return (i64.const 0))))
    (local.set $res (i64.const 1))
    (local.set $base (call $__mod (local.get $base) (local.get $m)))
    (block $done
      (loop $loop
        (br_if $done (i64.le_s (local.get $exp) (i64.const 0)))
        (if (i64.ne (i64.and (local.get $exp) (i64.const 1)) (i64.const 0))
          (then (local.set $res (call $__mulmod (local.get $res) (local.get $base) (local.get $m)))))
        (local.set $base (call $__mulmod (local.get $base) (local.get $base) (local.get $m)))
        (local.set $exp (i64.shr_u (local.get $exp) (i64.const 1)))
        (br $loop)))
    (local.get $res))""",
    ),
    "__gcd": (
        ("__abs",),
        """  (func $__gcd (param $a i64) (param $b i64) (result i64)
    (local $t i64)
    (local.set $a (call $__abs (local.get $a)))
    (local.set $b (call $__abs (local.get $b)))
    (block $done
      (loop $loop
        (br_if $done (i64.eqz (local.get $b)))
        (local.set $t (i64.rem_u (local.get $a) (local.get $b)))
        (local.set $a (local.get $b))
        (local.set $b (local.get $t))
        (br $loop)))
    (local.get $a))""",
    ),
    "__lcm": (
        ("__abs", "__gcd"),
        """  (func $__lcm (param $a i64) (param $b i64) (result i64)
    (local $g i64)
    (if (i32.or (i64.eqz (local.get $a)) (i64.eqz (local.get $b)))
      (then (return (i64.const 0))))
    (local.set $a (call $__abs (local.get $a)))
    (local.set $b (call $__abs (local.get $b)))
    (local.set $g (call $__gcd (local.get $a) (local.get $b)))
    (i64.mul (i64.div_u (local.get $a) (local.get $g)) (local.get $b)))""",
    ),
    "__modinv": (
        ("__mod",),
        """  (func $__modinv (param $a i64) (param $m i64) (result i64)
    (local $t i64)
    (local $newt i64)
    (local $r i64)
    (local $newr i64)
    (local $q i64)
    (local $tmp i64)
    (if (i64.le_s (local.get $m) (i64.const 0)) (then (unreachable)))
    (local.set $t (i64.const 0))
    (local.set $newt (i64.const 1))
    (local.set $r (local.get $m))
    (local.set $newr (call $__mod (local.get $a) (local.get $m)))
    (block $done
      (loop $loop
        (br_if $done (i64.eqz (local.get $newr)))
        (local.set $q (i64.div_s (local.get $r) (local.get $newr)))
        (local.set $tmp (i64.sub (local.get $t) (i64.mul (local.get $q) (local.get $newt))))
        (local.set $t (local.get $newt))
        (local.set $newt (local.get $tmp))
        (local.set $tmp (i64.sub (local.get $r) (i64.mul (local.get $q) (local.get $newr))))
        (local.set $r (local.get $newr))
        (local.set $newr (local.get $tmp))
        (br $loop)))
    (if (i64.ne (local.get $r) (i64.const 1)) (then (unreachable)))
    (if (i64.lt_s (local.get $t) (i64.const 0))
      (then (local.set $t (i64.add (local.get $t) (local.get $m)))))
    (local.get $t))""",
    ),
    "__isqrt": (
        (),
        """  (func $__isqrt (param $n i64) (result i64)
    (local $lo i64)
    (local $hi i64)
    (local $mid i64)
    (local $ans i64)
    (if (i64.lt_s (local.get $n) (i64.const 0)) (then (unreachable)))
    (if (i64.le_s (local.get $n) (i64.const 1)) (then (return (local.get $n))))
    (local.set $lo (i64.const 1))
    (local.set $hi (i64.const 3037000499))
    (if (i64.lt_s (local.get $n) (local.get $hi))
      (then (local.set $hi (local.get $n))))
    (local.set $ans (i64.const 0))
    (block $done
      (loop $loop
        (br_if $done (i64.gt_s (local.get $lo) (local.get $hi)))
        (local.set $mid (i64.shr_u (i64.add (local.get $lo) (local.get $hi)) (i64.const 1)))
        (if (i64.le_u (i64.mul (local.get $mid) (local.get $mid)) (local.get $n))
          (then
            (local.set $ans (local.get $mid))
            (local.set $lo (i64.add (local.get $mid) (i64.const 1))))
          (else
            (local.set $hi (i64.sub (local.get $mid) (i64.const 1)))))
        (br $loop)))
    (local.get $ans))""",
    ),
    "__comb": (
        ("__gcd",),
        """  (func $__comb (param $n i64) (param $k i64) (result i64)
    (local $res i64)
    (local $i i64)
    (local $num i64)
    (local $den i64)
    (local $g i64)
    (if (i32.or (i64.lt_s (local.get $n) (i64.const 0))
                (i32.or (i64.lt_s (local.get $k) (i64.const 0))
                        (i64.gt_s (local.get $k) (local.get $n))))
      (then (return (i64.const 0))))
    (if (i64.gt_s (local.get $k) (i64.sub (local.get $n) (local.get $k)))
      (then (local.set $k (i64.sub (local.get $n) (local.get $k)))))
    (local.set $res (i64.const 1))
    (local.set $i (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.gt_s (local.get $i) (local.get $k)))
        (local.set $num (i64.add (i64.sub (local.get $n) (local.get $k)) (local.get $i)))
        (local.set $den (local.get $i))
        (local.set $g (call $__gcd (local.get $num) (local.get $den)))
        (local.set $num (i64.div_u (local.get $num) (local.get $g)))
        (local.set $den (i64.div_u (local.get $den) (local.get $g)))
        (local.set $res (i64.mul (i64.div_u (local.get $res) (local.get $den)) (local.get $num)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $res))""",
    ),
    "__fibmod": (
        ("__mod", "__mulmod"),
        """  (func $__fibmod (param $n i64) (param $m i64) (result i64)
    (local $a i64)
    (local $b i64)
    (local $c i64)
    (local $d i64)
    (local $bit i64)
    (local $two_b_minus_a i64)
    (if (i32.or (i64.lt_s (local.get $n) (i64.const 0))
                (i64.le_s (local.get $m) (i64.const 0)))
      (then (unreachable)))
    (if (i64.eq (local.get $m) (i64.const 1)) (then (return (i64.const 0))))
    (local.set $a (i64.const 0))
    (local.set $b (i64.const 1))
    (local.set $bit (i64.const 62))
    (block $skip
      (loop $find
        (br_if $skip (i64.lt_s (local.get $bit) (i64.const 0)))
        (br_if $skip (i64.ne (i64.and (i64.shr_u (local.get $n) (local.get $bit)) (i64.const 1)) (i64.const 0)))
        (local.set $bit (i64.sub (local.get $bit) (i64.const 1)))
        (br $find)))
    (block $done
      (loop $loop
        (br_if $done (i64.lt_s (local.get $bit) (i64.const 0)))
        (local.set $two_b_minus_a
          (call $__mod
            (i64.sub (i64.add (local.get $b) (local.get $b)) (local.get $a))
            (local.get $m)))
        (local.set $c (call $__mulmod (local.get $a) (local.get $two_b_minus_a) (local.get $m)))
        (local.set $d
          (call $__mod
            (i64.add
              (call $__mulmod (local.get $a) (local.get $a) (local.get $m))
              (call $__mulmod (local.get $b) (local.get $b) (local.get $m)))
            (local.get $m)))
        (if (i64.ne (i64.and (i64.shr_u (local.get $n) (local.get $bit)) (i64.const 1)) (i64.const 0))
          (then
            (local.set $a (local.get $d))
            (local.set $b (call $__mod (i64.add (local.get $c) (local.get $d)) (local.get $m))))
          (else
            (local.set $a (local.get $c))
            (local.set $b (local.get $d))))
        (local.set $bit (i64.sub (local.get $bit) (i64.const 1)))
        (br $loop)))
    (local.get $a))""",
    ),
}


@dataclass
class _LoopLabels:
    break_label: str
    continue_label: str
    step_code: list[str]


class _FunctionCompiler:
    def __init__(
        self,
        name: str,
        params: list[str],
        user_funcs: dict[str, int],
        used_helpers: set[str],
        result_arity: int = 1,
    ) -> None:
        self.name = name
        self.params = list(params)
        self.user_funcs = user_funcs
        self.used_helpers = used_helpers
        self.result_arity = result_arity
        self.locals_order: list[str] = []
        self.defined_vars: set[str] = set(params)
        self._temp_counter = 0
        self._label_counter = 0
        self._loops: list[_LoopLabels] = []

    def _use_helper(self, helper: str) -> str:
        if helper not in self.used_helpers:
            deps, _ = _HELPER_WAT[helper]
            for dep in deps:
                self._use_helper(dep)
            self.used_helpers.add(helper)
        return f"${helper}"

    def _ensure_local(self, var: str) -> str:
        _validate_identifier(var, "variable")
        if var not in self.defined_vars:
            self.defined_vars.add(var)
            self.locals_order.append(var)
        return f"${var}"

    def _fresh_temp(self, prefix: str = "__tmp") -> str:
        self._temp_counter += 1
        name = f"{prefix}_{self._temp_counter}"
        self.locals_order.append(name)
        return f"${name}"

    def _fresh_label(self, prefix: str) -> str:
        self._label_counter += 1
        return f"${prefix}_{self._label_counter}"

    def _emit_expr(self, node: ast.expr) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return f"(i64.const {1 if node.value else 0})"
            if isinstance(node.value, int):
                if not (_I64_MIN <= node.value <= _I64_MAX):
                    raise DSLCompileError(
                        f"Integer literal {node.value} exceeds signed 64-bit range"
                    )
                return f"(i64.const {node.value})"
            raise DSLCompileError(
                f"Unsupported constant type: {type(node.value).__name__}"
            )
        if isinstance(node, ast.Name):
            if node.id not in self.defined_vars:
                raise DSLCompileError(f"Undefined variable: {node.id!r}")
            return f"(local.get ${node.id})"
        if isinstance(node, ast.UnaryOp):
            if (
                isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int
                and node.operand.value == -_I64_MIN
            ):
                return f"(i64.const {_I64_MIN})"
            operand = self._emit_expr(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return f"(i64.sub (i64.const 0) {operand})"
            if isinstance(node.op, ast.Invert):
                return f"(i64.xor {operand} (i64.const -1))"
            if isinstance(node.op, ast.Not):
                return f"(i64.extend_i32_u (i64.eqz {operand}))"
            raise DSLCompileError(
                f"Unsupported unary operator: {type(node.op).__name__}"
            )
        if isinstance(node, ast.BinOp):
            left = self._emit_expr(node.left)
            right = self._emit_expr(node.right)
            if isinstance(node.op, ast.Add):
                return f"(i64.add {left} {right})"
            if isinstance(node.op, ast.Sub):
                return f"(i64.sub {left} {right})"
            if isinstance(node.op, ast.Mult):
                return f"(i64.mul {left} {right})"
            if isinstance(node.op, ast.FloorDiv):
                return f"(call {self._use_helper('__floordiv')} {left} {right})"
            if isinstance(node.op, ast.Mod):
                return f"(call {self._use_helper('__mod')} {left} {right})"
            if isinstance(node.op, ast.BitAnd):
                return f"(i64.and {left} {right})"
            if isinstance(node.op, ast.BitOr):
                return f"(i64.or {left} {right})"
            if isinstance(node.op, ast.BitXor):
                return f"(i64.xor {left} {right})"
            if isinstance(node.op, ast.LShift):
                return f"(i64.shl {left} {right})"
            if isinstance(node.op, ast.RShift):
                return f"(i64.shr_s {left} {right})"
            if isinstance(node.op, ast.Pow):
                return f"(call {self._use_helper('__ipow')} {left} {right})"
            raise DSLCompileError(
                f"Unsupported binary operator: {type(node.op).__name__} (use '//' for integer division)"
            )
        if isinstance(node, ast.BoolOp):
            values = [self._emit_expr(v) for v in node.values]
            if isinstance(node.op, ast.And):
                acc = values[-1]
                for expr in reversed(values[:-1]):
                    acc = (
                        f"(if (result i64) (i64.ne {expr} (i64.const 0)) "
                        f"(then {acc}) (else (i64.const 0)))"
                    )
                return acc
            if isinstance(node.op, ast.Or):
                acc = values[-1]
                for expr in reversed(values[:-1]):
                    tmp = self._fresh_temp("__or")
                    acc = (
                        f"(if (result i64) (i64.ne (local.tee {tmp} {expr}) (i64.const 0)) "
                        f"(then (local.get {tmp})) (else {acc}))"
                    )
                return acc
            raise DSLCompileError(f"Unsupported boolean op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            return self._emit_compare(node)
        if isinstance(node, ast.IfExp):
            test = self._emit_expr(node.test)
            body = self._emit_expr(node.body)
            orelse = self._emit_expr(node.orelse)
            return (
                f"(if (result i64) (i64.ne {test} (i64.const 0)) "
                f"(then {body}) (else {orelse}))"
            )
        if isinstance(node, ast.Call):
            return self._emit_call(node)
        raise DSLCompileError(f"Unsupported expression: {type(node).__name__}")

    def _emit_compare(self, node: ast.Compare) -> str:
        op_map = {
            ast.Eq: "i64.eq",
            ast.NotEq: "i64.ne",
            ast.Lt: "i64.lt_s",
            ast.LtE: "i64.le_s",
            ast.Gt: "i64.gt_s",
            ast.GtE: "i64.ge_s",
        }
        if len(node.ops) == 1:
            op_type = type(node.ops[0])
            if op_type not in op_map:
                raise DSLCompileError(f"Unsupported comparison: {op_type.__name__}")
            left = self._emit_expr(node.left)
            right = self._emit_expr(node.comparators[0])
            return f"(i64.extend_i32_u ({op_map[op_type]} {left} {right}))"

        # Chained comparison: a < b < c -> evaluate each intermediate once via temps.
        parts: list[str] = []
        prev = self._emit_expr(node.left)
        for index, (op, comp) in enumerate(zip(node.ops, node.comparators)):
            op_type = type(op)
            if op_type not in op_map:
                raise DSLCompileError(f"Unsupported comparison: {op_type.__name__}")
            right_expr = self._emit_expr(comp)
            if index < len(node.comparators) - 1:
                tmp = self._fresh_temp("__cmp")
                parts.append(
                    f"(i64.extend_i32_u ({op_map[op_type]} {prev} (local.tee {tmp} {right_expr})))"
                )
                prev = f"(local.get {tmp})"
            else:
                parts.append(f"(i64.extend_i32_u ({op_map[op_type]} {prev} {right_expr}))")
        acc = parts[-1]
        for part in reversed(parts[:-1]):
            acc = (
                f"(if (result i64) (i64.ne {part} (i64.const 0)) "
                f"(then {acc}) (else (i64.const 0)))"
            )
        return acc

    def _emit_call(self, node: ast.Call) -> str:
        if node.keywords:
            raise DSLCompileError("Keyword arguments are not supported in the R1 DSL")
        if not isinstance(node.func, ast.Name):
            raise DSLCompileError("Only direct function calls are supported")
        name = node.func.id
        args = [self._emit_expr(arg) for arg in node.args]

        fixed_intrinsics: dict[str, tuple[int, str]] = {
            "abs": (1, "__abs"),
            "gcd": (2, "__gcd"),
            "lcm": (2, "__lcm"),
            "powmod": (3, "__powmod"),
            "modinv": (2, "__modinv"),
            "isqrt": (1, "__isqrt"),
            "comb": (2, "__comb"),
            "fibmod": (2, "__fibmod"),
        }
        if name in fixed_intrinsics:
            arity, helper = fixed_intrinsics[name]
            if len(args) != arity:
                raise DSLCompileError(
                    f"Intrinsic {name!r} expects {arity} argument(s), got {len(args)}"
                )
            return f"(call {self._use_helper(helper)} {' '.join(args)})"
        if name in ("min", "max"):
            if len(args) < 2:
                raise DSLCompileError(f"Intrinsic {name!r} expects at least 2 arguments")
            helper = self._use_helper("__min2" if name == "min" else "__max2")
            acc = args[0]
            for arg in args[1:]:
                acc = f"(call {helper} {acc} {arg})"
            return acc
        if name == "pow":
            if len(args) == 2:
                return f"(call {self._use_helper('__ipow')} {args[0]} {args[1]})"
            if len(args) == 3:
                return f"(call {self._use_helper('__powmod')} {args[0]} {args[1]} {args[2]})"
            raise DSLCompileError("pow() expects 2 or 3 arguments")
        if name in self.user_funcs:
            expected = self.user_funcs[name]
            if len(args) != expected:
                raise DSLCompileError(
                    f"Function {name!r} expects {expected} argument(s), got {len(args)}"
                )
            joined = (" " + " ".join(args)) if args else ""
            return f"(call ${name}{joined})"
        raise DSLCompileError(f"Unknown function or intrinsic: {name!r}")

    def emit_stmts(self, stmts: list[ast.stmt], indent: int = 4) -> list[str]:
        out: list[str] = []
        for stmt in stmts:
            out.extend(self._emit_stmt(stmt, indent))
        return out

    def _emit_stmt(self, stmt: ast.stmt, indent: int) -> list[str]:
        pad = " " * indent
        if isinstance(stmt, ast.Pass):
            return []
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise DSLCompileError("Chained assignments are not supported")
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                expr = self._emit_expr(stmt.value)
                local = self._ensure_local(target.id)
                return [f"{pad}(local.set {local} {expr})"]
            if isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple):
                if len(target.elts) != len(stmt.value.elts):
                    raise DSLCompileError("Tuple unpack arity mismatch")
                lines: list[str] = []
                temps: list[str] = []
                for val in stmt.value.elts:
                    tmp = self._fresh_temp("__swap")
                    lines.append(f"{pad}(local.set {tmp} {self._emit_expr(val)})")
                    temps.append(tmp)
                for elt, tmp in zip(target.elts, temps):
                    if not isinstance(elt, ast.Name):
                        raise DSLCompileError("Only simple variable targets are supported")
                    local = self._ensure_local(elt.id)
                    lines.append(f"{pad}(local.set {local} (local.get {tmp}))")
                return lines
            raise DSLCompileError("Unsupported assignment target")
        if isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name) or stmt.value is None:
                raise DSLCompileError(
                    "Annotated assignments require a simple variable and value"
                )
            expr = self._emit_expr(stmt.value)
            local = self._ensure_local(stmt.target.id)
            return [f"{pad}(local.set {local} {expr})"]
        if isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise DSLCompileError("Augmented assignment target must be a variable")
            if stmt.target.id not in self.defined_vars:
                raise DSLCompileError(f"Undefined variable: {stmt.target.id!r}")
            synth = ast.BinOp(
                left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                op=stmt.op,
                right=stmt.value,
            )
            expr = self._emit_expr(synth)
            return [f"{pad}(local.set ${stmt.target.id} {expr})"]
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise DSLCompileError("return must provide an integer value")
            if self.result_arity == 1:
                if isinstance(stmt.value, ast.Tuple):
                    raise DSLCompileError(
                        f"Function {self.name!r} expects 1 return value, got {len(stmt.value.elts)}"
                    )
                return [f"{pad}(return {self._emit_expr(stmt.value)})"]
            if not isinstance(stmt.value, ast.Tuple):
                raise DSLCompileError(
                    f"Function {self.name!r} expects {self.result_arity} return values, got 1"
                )
            if len(stmt.value.elts) != self.result_arity:
                raise DSLCompileError(
                    f"Function {self.name!r} expects {self.result_arity} return values, "
                    f"got {len(stmt.value.elts)}"
                )
            exprs = " ".join(self._emit_expr(elt) for elt in stmt.value.elts)
            return [f"{pad}(return {exprs})"]
        if isinstance(stmt, ast.If):
            test = self._emit_expr(stmt.test)
            lines = [f"{pad}(if (i64.ne {test} (i64.const 0))"]
            lines.append(f"{pad}  (then")
            lines.extend(self.emit_stmts(stmt.body, indent + 4))
            lines.append(f"{pad}  )")
            if stmt.orelse:
                lines.append(f"{pad}  (else")
                lines.extend(self.emit_stmts(stmt.orelse, indent + 4))
                lines.append(f"{pad}  )")
            lines.append(f"{pad})")
            return lines
        if isinstance(stmt, ast.While):
            if stmt.orelse:
                raise DSLCompileError("while ... else is not supported")
            brk = self._fresh_label("break")
            cont = self._fresh_label("cont")
            self._loops.append(_LoopLabels(brk, cont, []))
            try:
                test = self._emit_expr(stmt.test)
                body_lines = self.emit_stmts(stmt.body, indent + 4)
            finally:
                self._loops.pop()
            return [
                f"{pad}(block {brk}",
                f"{pad}  (loop {cont}",
                f"{pad}    (br_if {brk} (i64.eqz {test}))",
                *body_lines,
                f"{pad}    (br {cont})))",
            ]
        if isinstance(stmt, ast.For):
            return self._emit_for_range(stmt, indent)
        if isinstance(stmt, ast.Break):
            if not self._loops:
                raise DSLCompileError("'break' outside loop")
            return [f"{pad}(br {self._loops[-1].break_label})"]
        if isinstance(stmt, ast.Continue):
            if not self._loops:
                raise DSLCompileError("'continue' outside loop")
            active = self._loops[-1]
            return [*active.step_code, f"{pad}(br {active.continue_label})"]
        if isinstance(stmt, ast.Expr):
            # Allow discarding a call/expr result cleanly.
            return [f"{pad}(drop {self._emit_expr(stmt.value)})"]
        raise DSLCompileError(f"Unsupported statement: {type(stmt).__name__}")

    def _emit_for_range(self, stmt: ast.For, indent: int) -> list[str]:
        pad = " " * indent
        if stmt.orelse:
            raise DSLCompileError("for ... else is not supported")
        if not isinstance(stmt.target, ast.Name):
            raise DSLCompileError("for loop target must be a single variable")
        if (
            not isinstance(stmt.iter, ast.Call)
            or not isinstance(stmt.iter.func, ast.Name)
            or stmt.iter.func.id != "range"
            or stmt.iter.keywords
            or not (1 <= len(stmt.iter.args) <= 3)
        ):
            raise DSLCompileError("for loops only support range(stop | start, stop [, step])")
        args = [self._emit_expr(arg) for arg in stmt.iter.args]
        if len(args) == 1:
            start_expr, stop_expr, step_expr = "(i64.const 0)", args[0], "(i64.const 1)"
        elif len(args) == 2:
            start_expr, stop_expr, step_expr = args[0], args[1], "(i64.const 1)"
        else:
            start_expr, stop_expr, step_expr = args[0], args[1], args[2]

        var_local = self._ensure_local(stmt.target.id)
        stop_tmp = self._fresh_temp("__stop")
        step_tmp = self._fresh_temp("__step")
        brk = self._fresh_label("break")
        cont = self._fresh_label("cont")
        step_line = (
            f"{pad}    (local.set {var_local} "
            f"(i64.add (local.get {var_local}) (local.get {step_tmp})))"
        )
        self._loops.append(_LoopLabels(brk, cont, [step_line]))
        try:
            body_lines = self.emit_stmts(stmt.body, indent + 4)
        finally:
            self._loops.pop()
        exit_cond = (
            f"(if (result i32) (i64.gt_s (local.get {step_tmp}) (i64.const 0)) "
            f"(then (i64.ge_s (local.get {var_local}) (local.get {stop_tmp}))) "
            f"(else (i64.le_s (local.get {var_local}) (local.get {stop_tmp}))))"
        )
        return [
            f"{pad}(local.set {var_local} {start_expr})",
            f"{pad}(local.set {stop_tmp} {stop_expr})",
            f"{pad}(local.set {step_tmp} {step_expr})",
            f"{pad}(if (i64.eqz (local.get {step_tmp})) (then (unreachable)))",
            f"{pad}(block {brk}",
            f"{pad}  (loop {cont}",
            f"{pad}    (br_if {brk} {exit_cond})",
            *body_lines,
            step_line,
            f"{pad}    (br {cont})))",
        ]

    def build_wat(self, body: list[ast.stmt], *, export: bool = False) -> str:
        body_lines = self.emit_stmts(body, indent=4)
        export_clause = f' (export "{self.name}")' if export else ""
        param_clause = "".join(f" (param ${p} i64)" for p in self.params)
        result_types = " ".join(["i64"] * self.result_arity)
        fallback_zeros = " ".join(["(i64.const 0)"] * self.result_arity)
        local_lines = [f"    (local ${loc} i64)" for loc in self.locals_order]
        return "\n".join(
            [
                f"  (func ${self.name}{export_clause}{param_clause} (result {result_types})",
                *local_lines,
                *body_lines,
                f"    {fallback_zeros})",
            ]
        )


_MAX_DSL_RESULTS = 16


def _infer_result_arity(fn: ast.FunctionDef) -> int:
    """Infer return arity (1..16 i64 values for `solve`, strictly 1 for helpers)."""
    arities: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Return):
            if node.value is None:
                raise DSLCompileError("return must provide an integer value")
            if isinstance(node.value, ast.Tuple):
                count = len(node.value.elts)
                if not (1 <= count <= _MAX_DSL_RESULTS):
                    raise DSLCompileError(
                        f"return tuple must contain 1 to {_MAX_DSL_RESULTS} integer values"
                    )
                arities.add(count)
            else:
                arities.add(1)
    if not arities:
        return 1
    if len(arities) > 1:
        raise DSLCompileError(
            f"Function {fn.name!r} has inconsistent return arities: {sorted(arities)}"
        )
    arity = next(iter(arities))
    if arity > 1 and fn.name != "solve":
        raise DSLCompileError(
            f"Helper function {fn.name!r} must return a single 64-bit integer"
        )
    return arity


def _is_solve_entrypoint_stmt(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr):
        return False
    expr = stmt.value
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "print"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        expr = expr.args[0]
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "solve"
        and not expr.args
        and not expr.keywords
    )


def _extract_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    if not tree.body:
        raise DSLCompileError("DSL program must not be empty")
    func_defs: list[ast.FunctionDef] = []
    top_stmts: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            func_defs.append(node)
        else:
            top_stmts.append(node)

    names = [fn.name for fn in func_defs]
    if len(set(names)) != len(names):
        raise DSLCompileError("Duplicate function definitions are not allowed")

    if "solve" in names:
        if top_stmts:
            if not (
                len(top_stmts) == 1
                and tree.body[-1] is top_stmts[0]
                and _is_solve_entrypoint_stmt(top_stmts[0])
            ):
                raise DSLCompileError(
                    "Top-level statements cannot be mixed with an explicit solve() definition"
                )
        return func_defs

    if not top_stmts:
        raise DSLCompileError("DSL program must define solve() or top-level statements")

    # Implicit script mode: wrap top-level statements into solve(), treating a trailing
    # bare expression (or `print(e1, e2, ...)`) as `return ...`.
    last = top_stmts[-1]
    if isinstance(last, ast.Expr):
        value = last.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "print"
        ):
            if value.keywords:
                raise DSLCompileError(
                    "Keyword arguments are not supported in print() in the R1 DSL"
                )
            if not (1 <= len(value.args) <= _MAX_DSL_RESULTS):
                raise DSLCompileError(
                    f"print() expects 1 to {_MAX_DSL_RESULTS} integer arguments, "
                    f"got {len(value.args)}"
                )
            value = (
                value.args[0]
                if len(value.args) == 1
                else ast.Tuple(elts=list(value.args), ctx=ast.Load())
            )
        body = [*top_stmts[:-1], ast.Return(value=value)]
    else:
        raise DSLCompileError(
            "Top-level DSL script must end with a result expression or define solve()"
        )
    synth_solve = ast.FunctionDef(
        name="solve",
        args=ast.arguments(
            posonlyargs=[],
            args=[],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=body,
        decorator_list=[],
    )
    return [*func_defs, synth_solve]


def compile_dsl_to_wat(code: str) -> str:
    """Compile a compact R1 typed-surface DSL program into WAT exporting `solve() -> i64`."""
    validate_code(code)
    try:
        tree = ast.parse(code, filename="<r1-dsl>")
    except SyntaxError as exc:
        raise DSLCompileError(f"DSL syntax error: {exc}") from exc

    funcs = _extract_functions(tree)
    user_funcs: dict[str, int] = {}
    for fn in funcs:
        _validate_identifier(fn.name, "function")
        if fn.decorator_list:
            raise DSLCompileError("Decorators are not supported in the R1 DSL")
        if (
            fn.args.posonlyargs
            or fn.args.vararg
            or fn.args.kwonlyargs
            or fn.args.kwarg
            or fn.args.defaults
        ):
            raise DSLCompileError(
                f"Function {fn.name!r} only supports plain positional parameters"
            )
        for arg in fn.args.args:
            _validate_identifier(arg.arg, "parameter")
        if fn.name in DSL_INTRINSICS:
            raise DSLCompileError(
                f"Function {fn.name!r} shadows built-in DSL intrinsic"
            )
        user_funcs[fn.name] = len(fn.args.args)
    if user_funcs.get("solve") != 0:
        raise DSLCompileError("solve() must take zero arguments")

    used_helpers: set[str] = set()
    wat_funcs: list[str] = []
    for fn in funcs:
        params = [arg.arg for arg in fn.args.args]
        result_arity = _infer_result_arity(fn)
        compiler = _FunctionCompiler(
            fn.name,
            params,
            user_funcs,
            used_helpers,
            result_arity=result_arity,
        )
        wat_funcs.append(compiler.build_wat(fn.body, export=(fn.name == "solve")))

    helper_sections = [
        source
        for name, (_, source) in _HELPER_WAT.items()
        if name in used_helpers
    ]
    return "\n".join(["(module", *helper_sections, *wat_funcs, ")"]) + "\n"


def run_dsl(
    code: str,
    *,
    fuel: int = 20_000_000_000,
    timeout: float = 20,
    output_limit: int = MAX_OUTPUT_BYTES,
    seccomp: SeccompPolicy | None = None,
    cgroup: CgroupLimits | None = None,
    sandbox: SandboxMode = "bwrap",
) -> ExecutionResult:
    """Compile R1 typed DSL to WAT and execute in the jailed Wasmtime worker."""
    sandbox_mode = _validate_sandbox_mode(sandbox)
    validate_code(code)
    _validate_execution_budget(timeout, output_limit)
    _validate_runtime_budget("wat", fuel, "fuel")
    deadline = time.monotonic() + timeout
    try:
        wat = compile_dsl_to_wat(code)
    except DSLCompileError as exc:
        return ExecutionResult("compile_error", stderr=str(exc))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return ExecutionResult(
            "timeout", stderr="DSL compilation exhausted the wall-clock deadline"
        )
    return run_wat(
        wat,
        fuel=fuel,
        timeout=remaining,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox_mode,
    )


__all__ = [
    "DSLCompileError",
    "DSL_INTRINSICS",
    "compile_dsl_to_wat",
    "run_dsl",
]
