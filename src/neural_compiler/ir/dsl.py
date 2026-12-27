"""R1 research track: compact typed surface DSL lowered to jailed Wasmtime (WAT).

Parses a statically-typed `i64` Python-subset via stdlib `ast` with lowered
math/number-theory intrinsics (`powmod`, `mulmod`, `gcd`, `lcm`, `modinv`,
`isqrt`, `comb`, `fibmod`, `abs`, `min`, `max`), emits valid WebAssembly Text
(WAT) exporting `solve() -> i64`, and executes inside the existing jailed
`run_wat` sandbox (`bwrap` + `wasmtime` Cranelift + fuel limits).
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
DEFAULT_DSL_FUEL = 2_000_000_000
_DSL_TRAP_HINT = (
    "Hint: Wasm unreachable trap in R1 DSL — check for signed 64-bit overflow "
    "(apply % M or use mulmod(a, b, M)), division/modulo by zero, negative exponent, "
    "or out-of-bounds list index."
)
_DSL_FUEL_HINT = (
    "Hint: R1 DSL ran out of execution fuel — check for an infinite loop, use a "
    "preallocated [0] * (n + 1) sieve for O(n log log n) prefix sums, or use an "
    "O(sqrt(n)) / O(log n) algorithm or built-in intrinsic "
    "(e.g., fibmod(n, m), powmod(a, e, m))."
)

_DSL_INTRINSIC_SIGNATURES: dict[str, str] = {
    "abs": "abs(x)",
    "min": "min(a, b)",
    "max": "max(a, b)",
    "gcd": "gcd(a, b)",
    "lcm": "lcm(a, b)",
    "powmod": "powmod(a, e, m)",
    "mulmod": "mulmod(a, b, m)",
    "modinv": "modinv(a, m)",
    "isqrt": "isqrt(n)",
    "comb": "comb(n, k)",
    "fibmod": "fibmod(n, m)",
}

DSL_INTRINSICS: tuple[str, ...] = tuple(_DSL_INTRINSIC_SIGNATURES)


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
    "__add_checked": (
        (),
        """  (func $__add_checked (param $a i64) (param $b i64) (result i64)
    (local $r i64)
    (local.set $r (i64.add (local.get $a) (local.get $b)))
    (if (i64.lt_s (i64.and (i64.xor (local.get $a) (local.get $r))
                           (i64.xor (local.get $b) (local.get $r)))
                  (i64.const 0))
      (then (unreachable)))
    (local.get $r))""",
    ),
    "__sub_checked": (
        (),
        """  (func $__sub_checked (param $a i64) (param $b i64) (result i64)
    (local $r i64)
    (local.set $r (i64.sub (local.get $a) (local.get $b)))
    (if (i64.lt_s (i64.and (i64.xor (local.get $a) (local.get $b))
                           (i64.xor (local.get $a) (local.get $r)))
                  (i64.const 0))
      (then (unreachable)))
    (local.get $r))""",
    ),
    "__mul_checked": (
        (),
        """  (func $__mul_checked (param $a i64) (param $b i64) (result i64)
    (local $r i64)
    (if (i32.or (i64.eqz (local.get $a)) (i64.eqz (local.get $b)))
      (then (return (i64.const 0))))
    (if (i32.or
          (i32.and (i64.eq (local.get $a) (i64.const -9223372036854775808))
                   (i64.eq (local.get $b) (i64.const -1)))
          (i32.and (i64.eq (local.get $b) (i64.const -9223372036854775808))
                   (i64.eq (local.get $a) (i64.const -1))))
      (then (unreachable)))
    (local.set $r (i64.mul (local.get $a) (local.get $b)))
    (if (i64.ne (i64.div_s (local.get $r) (local.get $a)) (local.get $b))
      (then (unreachable)))
    (local.get $r))""",
    ),
    "__ipow": (
        ("__mul_checked",),
        """  (func $__ipow (param $base i64) (param $exp i64) (result i64)
    (local $res i64)
    (if (i64.lt_s (local.get $exp) (i64.const 0)) (then (unreachable)))
    (local.set $res (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.le_s (local.get $exp) (i64.const 0)))
        (if (i64.ne (i64.and (local.get $exp) (i64.const 1)) (i64.const 0))
          (then (local.set $res (call $__mul_checked (local.get $res) (local.get $base)))))
        (local.set $exp (i64.shr_u (local.get $exp) (i64.const 1)))
        (br_if $done (i64.eqz (local.get $exp)))
        (local.set $base (call $__mul_checked (local.get $base) (local.get $base)))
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
        ("__abs", "__gcd", "__mul_checked"),
        """  (func $__lcm (param $a i64) (param $b i64) (result i64)
    (local $g i64)
    (if (i32.or (i64.eqz (local.get $a)) (i64.eqz (local.get $b)))
      (then (return (i64.const 0))))
    (local.set $a (call $__abs (local.get $a)))
    (local.set $b (call $__abs (local.get $b)))
    (local.set $g (call $__gcd (local.get $a) (local.get $b)))
    (call $__mul_checked (i64.div_u (local.get $a) (local.get $g)) (local.get $b)))""",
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
        ("__gcd", "__mul_checked"),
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
        (local.set $res (call $__mul_checked (i64.div_u (local.get $res) (local.get $den)) (local.get $num)))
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
    "__alloc_bytes": (
        (),
        """  (func $__alloc_bytes (param $bytes i32) (result i32)
    (local $ptr i32)
    (local $end i32)
    (local $cur_bytes i32)
    (local $need_pages i32)
    (if (i32.or (i32.lt_s (local.get $bytes) (i32.const 0))
                (i32.gt_u (local.get $bytes) (i32.const 67108864)))
      (then (unreachable)))
    (local.set $bytes (i32.and (i32.add (local.get $bytes) (i32.const 7)) (i32.const -8)))
    (local.set $ptr (global.get $__heap))
    (local.set $end (i32.add (local.get $ptr) (local.get $bytes)))
    (if (i32.or (i32.lt_u (local.get $end) (local.get $ptr))
                (i32.gt_u (local.get $end) (i32.const 67108864)))
      (then (unreachable)))
    (local.set $cur_bytes (i32.shl (memory.size) (i32.const 16)))
    (if (i32.gt_u (local.get $end) (local.get $cur_bytes))
      (then
        (local.set $need_pages
          (i32.shr_u
            (i32.add (i32.sub (local.get $end) (local.get $cur_bytes)) (i32.const 65535))
            (i32.const 16)))
        (if (i32.eq (memory.grow (local.get $need_pages)) (i32.const -1))
          (then (unreachable)))))
    (global.set $__heap (local.get $end))
    (local.get $ptr))""",
    ),
    "__list_new": (
        ("__alloc_bytes",),
        """  (func $__list_new (param $length i64) (param $fill i64) (result i64)
    (local $n i32)
    (local $cap i32)
    (local $hdr i32)
    (local $data i32)
    (local $i i32)
    (if (i32.or (i64.lt_s (local.get $length) (i64.const 0))
                (i64.gt_s (local.get $length) (i64.const 4000000)))
      (then (unreachable)))
    (local.set $n (i32.wrap_i64 (local.get $length)))
    (local.set $cap (select (local.get $n) (i32.const 4) (i32.gt_u (local.get $n) (i32.const 4))))
    (local.set $hdr (call $__alloc_bytes (i32.const 16)))
    (local.set $data (call $__alloc_bytes (i32.shl (local.get $cap) (i32.const 3))))
    (i32.store (local.get $hdr) (local.get $n))
    (i32.store offset=4 (local.get $hdr) (local.get $cap))
    (i32.store offset=8 (local.get $hdr) (local.get $data))
    (if (i64.ne (local.get $fill) (i64.const 0))
      (then
        (local.set $i (i32.const 0))
        (block $done
          (loop $loop
            (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
            (i64.store (i32.add (local.get $data) (i32.shl (local.get $i) (i32.const 3)))
                       (local.get $fill))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $loop)))))
    (i64.extend_i32_u (local.get $hdr)))""",
    ),
    "__list_len": (
        (),
        """  (func $__list_len (param $h i64) (result i64)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (i64.extend_i32_u (i32.load (i32.wrap_i64 (local.get $h)))))""",
    ),
    "__list_get": (
        (),
        """  (func $__list_get (param $h i64) (param $idx i64) (result i64)
    (local $hdr i32)
    (local $n i64)
    (local $data i32)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (local.set $hdr (i32.wrap_i64 (local.get $h)))
    (local.set $n (i64.extend_i32_u (i32.load (local.get $hdr))))
    (if (i64.lt_s (local.get $idx) (i64.const 0))
      (then (local.set $idx (i64.add (local.get $idx) (local.get $n)))))
    (if (i32.or (i64.lt_s (local.get $idx) (i64.const 0))
                (i64.ge_s (local.get $idx) (local.get $n)))
      (then (unreachable)))
    (local.set $data (i32.load offset=8 (local.get $hdr)))
    (i64.load (i32.add (local.get $data) (i32.shl (i32.wrap_i64 (local.get $idx)) (i32.const 3)))))""",
    ),
    "__list_set": (
        (),
        """  (func $__list_set (param $h i64) (param $idx i64) (param $val i64)
    (local $hdr i32)
    (local $n i64)
    (local $data i32)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (local.set $hdr (i32.wrap_i64 (local.get $h)))
    (local.set $n (i64.extend_i32_u (i32.load (local.get $hdr))))
    (if (i64.lt_s (local.get $idx) (i64.const 0))
      (then (local.set $idx (i64.add (local.get $idx) (local.get $n)))))
    (if (i32.or (i64.lt_s (local.get $idx) (i64.const 0))
                (i64.ge_s (local.get $idx) (local.get $n)))
      (then (unreachable)))
    (local.set $data (i32.load offset=8 (local.get $hdr)))
    (i64.store (i32.add (local.get $data) (i32.shl (i32.wrap_i64 (local.get $idx)) (i32.const 3)))
               (local.get $val)))""",
    ),
    "__list_append": (
        ("__alloc_bytes",),
        """  (func $__list_append (param $h i64) (param $val i64)
    (local $hdr i32)
    (local $n i32)
    (local $cap i32)
    (local $data i32)
    (local $new_cap i32)
    (local $new_data i32)
    (local $i i32)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (local.set $hdr (i32.wrap_i64 (local.get $h)))
    (local.set $n (i32.load (local.get $hdr)))
    (local.set $cap (i32.load offset=4 (local.get $hdr)))
    (local.set $data (i32.load offset=8 (local.get $hdr)))
    (if (i32.ge_u (local.get $n) (local.get $cap))
      (then
        (local.set $new_cap
          (select (i32.const 4) (i32.shl (local.get $cap) (i32.const 1)) (i32.eqz (local.get $cap))))
        (if (i32.or (i32.le_u (local.get $new_cap) (local.get $cap))
                    (i32.gt_u (local.get $new_cap) (i32.const 4000000)))
          (then (unreachable)))
        (local.set $new_data (call $__alloc_bytes (i32.shl (local.get $new_cap) (i32.const 3))))
        (local.set $i (i32.const 0))
        (block $copy_done
          (loop $copy_loop
            (br_if $copy_done (i32.ge_u (local.get $i) (local.get $n)))
            (i64.store
              (i32.add (local.get $new_data) (i32.shl (local.get $i) (i32.const 3)))
              (i64.load (i32.add (local.get $data) (i32.shl (local.get $i) (i32.const 3)))))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $copy_loop)))
        (i32.store offset=4 (local.get $hdr) (local.get $new_cap))
        (i32.store offset=8 (local.get $hdr) (local.get $new_data))
        (local.set $data (local.get $new_data))))
    (i64.store (i32.add (local.get $data) (i32.shl (local.get $n) (i32.const 3)))
               (local.get $val))
    (i32.store (local.get $hdr) (i32.add (local.get $n) (i32.const 1))))""",
    ),
    "__list_pop": (
        (),
        """  (func $__list_pop (param $h i64) (result i64)
    (local $hdr i32)
    (local $n i32)
    (local $data i32)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (local.set $hdr (i32.wrap_i64 (local.get $h)))
    (local.set $n (i32.load (local.get $hdr)))
    (if (i32.eqz (local.get $n)) (then (unreachable)))
    (local.set $n (i32.sub (local.get $n) (i32.const 1)))
    (i32.store (local.get $hdr) (local.get $n))
    (local.set $data (i32.load offset=8 (local.get $hdr)))
    (i64.load (i32.add (local.get $data) (i32.shl (local.get $n) (i32.const 3)))))""",
    ),
    "__list_sum": (
        ("__add_checked",),
        """  (func $__list_sum (param $h i64) (result i64)
    (local $hdr i32)
    (local $n i32)
    (local $data i32)
    (local $i i32)
    (local $acc i64)
    (if (i64.eqz (local.get $h)) (then (unreachable)))
    (local.set $hdr (i32.wrap_i64 (local.get $h)))
    (local.set $n (i32.load (local.get $hdr)))
    (local.set $data (i32.load offset=8 (local.get $hdr)))
    (local.set $acc (i64.const 0))
    (local.set $i (i32.const 0))
    (block $done
      (loop $loop
        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $acc
          (call $__add_checked
            (local.get $acc)
            (i64.load (i32.add (local.get $data) (i32.shl (local.get $i) (i32.const 3))))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $loop)))
    (local.get $acc))""",
    ),
}

_MEMORY_HELPERS: frozenset[str] = frozenset(
    {
        "__alloc_bytes",
        "__list_new",
        "__list_len",
        "__list_get",
        "__list_set",
        "__list_append",
        "__list_pop",
        "__list_sum",
    }
)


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
        self.list_vars: set[str] = set()
        self.returns_list: bool = False
        self._saw_scalar_return: bool = False
        self._saw_list_return: bool = False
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

    def _ensure_local(self, var: str, *, is_list: bool = False) -> str:
        _validate_identifier(var, "variable")
        if var in self.defined_vars:
            if (var in self.list_vars) != is_list:
                raise DSLCompileError(
                    f"Variable {var!r} cannot change type between 64-bit integer and list"
                )
        else:
            self.defined_vars.add(var)
            self.locals_order.append(var)
            if is_list:
                self.list_vars.add(var)
        return f"${var}"

    def _is_list_expr(self, node: ast.expr) -> bool:
        if isinstance(node, ast.List):
            return True
        if isinstance(node, ast.Name) and node.id in self.list_vars:
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return isinstance(node.left, ast.List) or isinstance(node.right, ast.List)
        return False

    def _emit_list_init(
        self, target_local: str, node: ast.expr, indent: int
    ) -> list[str]:
        pad = " " * indent
        if isinstance(node, ast.Name) and node.id in self.list_vars:
            return [f"{pad}(local.set {target_local} (local.get ${node.id}))"]
        if isinstance(node, ast.List):
            for elt in node.elts:
                if self._is_list_expr(elt):
                    raise DSLCompileError(
                        "Nested lists are not supported; only 1D i64 lists are supported "
                        "(use scalar variables or built-in intrinsics like fibmod(n, m) instead of 2D matrices)"
                    )
            lines = [
                f"{pad}(local.set {target_local} "
                f"(call {self._use_helper('__list_new')} (i64.const {len(node.elts)}) (i64.const 0)))"
            ]
            if node.elts:
                set_helper = self._use_helper("__list_set")
                for idx, elt in enumerate(node.elts):
                    lines.append(
                        f"{pad}(call {set_helper} (local.get {target_local}) "
                        f"(i64.const {idx}) {self._emit_expr(elt)})"
                    )
            return lines
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.List) and isinstance(node.right, ast.List):
                raise DSLCompileError("Cannot multiply two lists")
            list_node = node.left if isinstance(node.left, ast.List) else node.right
            count_node = node.right if isinstance(node.left, ast.List) else node.left
            assert isinstance(list_node, ast.List)
            if len(list_node.elts) != 1:
                raise DSLCompileError(
                    "List repetition only supports single-element templates like [0] * n"
                )
            if self._is_list_expr(list_node.elts[0]):
                raise DSLCompileError(
                    "Nested lists are not supported; only 1D i64 lists are supported "
                    "(use scalar variables or built-in intrinsics like fibmod(n, m) instead of 2D matrices)"
                )
            fill_expr = self._emit_expr(list_node.elts[0])
            count_expr = self._emit_expr(count_node)
            return [
                f"{pad}(local.set {target_local} "
                f"(call {self._use_helper('__list_new')} {count_expr} {fill_expr}))"
            ]
        raise DSLCompileError(f"Unsupported list initializer: {type(node).__name__}")

    def _emit_binop_expr(self, op: ast.operator, left: str, right: str) -> str:
        if isinstance(op, ast.Add):
            return f"(call {self._use_helper('__add_checked')} {left} {right})"
        if isinstance(op, ast.Sub):
            return f"(call {self._use_helper('__sub_checked')} {left} {right})"
        if isinstance(op, ast.Mult):
            return f"(call {self._use_helper('__mul_checked')} {left} {right})"
        if isinstance(op, ast.FloorDiv):
            return f"(call {self._use_helper('__floordiv')} {left} {right})"
        if isinstance(op, ast.Mod):
            return f"(call {self._use_helper('__mod')} {left} {right})"
        if isinstance(op, ast.BitAnd):
            return f"(i64.and {left} {right})"
        if isinstance(op, ast.BitOr):
            return f"(i64.or {left} {right})"
        if isinstance(op, ast.BitXor):
            return f"(i64.xor {left} {right})"
        if isinstance(op, ast.LShift):
            return f"(i64.shl {left} {right})"
        if isinstance(op, ast.RShift):
            return f"(i64.shr_s {left} {right})"
        if isinstance(op, ast.Pow):
            return f"(call {self._use_helper('__ipow')} {left} {right})"
        raise DSLCompileError(
            f"Unsupported binary operator: {type(op).__name__} (use '//' for integer division)"
        )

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
            if isinstance(node.value, float):
                raise DSLCompileError(
                    "Unsupported constant type: float "
                    "(R1 DSL is integer-only; use '//' for integer division and isqrt(n) instead of ** 0.5)"
                )
            raise DSLCompileError(
                f"Unsupported constant type: {type(node.value).__name__}"
            )
        if isinstance(node, ast.Name):
            if node.id not in self.defined_vars:
                if node.id in _DSL_INTRINSIC_SIGNATURES:
                    raise DSLCompileError(
                        f"Undefined variable: {node.id!r} "
                        f"(built-in intrinsic must be called as "
                        f"{_DSL_INTRINSIC_SIGNATURES[node.id]})"
                    )
                raise DSLCompileError(f"Undefined variable: {node.id!r}")
            if node.id in self.list_vars:
                raise DSLCompileError(
                    f"List variable {node.id!r} cannot be used as a scalar 64-bit integer; "
                    f"index it with {node.id}[i] or pass it to len()/sum()"
                )
            return f"(local.get ${node.id})"
        if isinstance(node, ast.List):
            raise DSLCompileError(
                "List literals must be assigned to a variable (e.g. xs = [1, 2]) or "
                "iterated in a for loop; return scalar 64-bit integer(s) via print(a, b)"
            )
        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name) or node.value.id not in self.list_vars:
                raise DSLCompileError(
                    "Only 1D integer list variables support indexing (xs[i])"
                )
            if isinstance(node.slice, ast.Slice):
                raise DSLCompileError("List slicing is not supported in the R1 DSL")
            idx_expr = self._emit_expr(node.slice)
            return (
                f"(call {self._use_helper('__list_get')} "
                f"(local.get ${node.value.id}) {idx_expr})"
            )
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
                return (
                    f"(call {self._use_helper('__sub_checked')} (i64.const 0) {operand})"
                )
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
            return self._emit_binop_expr(node.op, left, right)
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
        if isinstance(node, ast.Dict):
            raise DSLCompileError(
                "Unsupported expression: Dict "
                "(dicts are not supported in the R1 DSL; use parallel 1D integer lists "
                "like ks = []; vs = [] or scalar variables/loops)"
            )
        if isinstance(node, ast.Tuple):
            raise DSLCompileError(
                "Unsupported expression: Tuple "
                "(tuple values are not supported in the R1 DSL; use separate scalar "
                "variables, parallel 1D integer lists, or simultaneous scalar swaps "
                "like a, b = b, a)"
            )
        if isinstance(node, ast.ListComp):
            raise DSLCompileError(
                "Unsupported expression: ListComp "
                "(list comprehensions are not supported in the R1 DSL; preallocate "
                "xs = [0] * (n + 1) and fill it with a for loop, or use xs = [] and "
                "xs.append(v))"
            )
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
        if isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.list_vars
            ):
                if node.func.attr == "pop":
                    if node.args:
                        raise DSLCompileError("list.pop() takes no arguments in the R1 DSL")
                    return (
                        f"(call {self._use_helper('__list_pop')} "
                        f"(local.get ${node.func.value.id}))"
                    )
                if node.func.attr == "append":
                    raise DSLCompileError(
                        "list.append() returns None and can only be used as a statement"
                    )
            raise DSLCompileError("Only direct function calls and 1D list append/pop are supported")
        if not isinstance(node.func, ast.Name):
            raise DSLCompileError("Only direct function calls are supported")
        name = node.func.id
        if name in ("len", "sum"):
            if len(node.args) != 1:
                raise DSLCompileError(f"{name}() expects 1 list argument, got {len(node.args)}")
            arg = node.args[0]
            if not isinstance(arg, ast.Name) or arg.id not in self.list_vars:
                raise DSLCompileError(f"{name}() expects a 1D integer list variable")
            helper = "__list_len" if name == "len" else "__list_sum"
            return f"(call {self._use_helper(helper)} (local.get ${arg.id}))"
        if name == "list" and name not in self.user_funcs:
            if (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "range"
            ):
                raise DSLCompileError(
                    "list(range(...)) is not supported in the R1 DSL; preallocate "
                    "xs = [0] * (n + 1) and fill it with a for loop "
                    "(e.g., for i in range(n + 1): xs[i] = i)"
                )
            raise DSLCompileError(
                "list() is not supported in the R1 DSL; use a 1D list literal "
                "(xs = [] or xs = [1, 2]) or preallocate xs = [0] * n with a for loop"
            )
        if name == "range" and name not in self.user_funcs:
            raise DSLCompileError(
                "range() can only be used as a for-loop iterator in the R1 DSL "
                "(for i in range(...):); to build a list, preallocate xs = [0] * (n + 1) "
                "and fill it with a for loop"
            )
        args = [self._emit_expr(arg) for arg in node.args]

        fixed_intrinsics: dict[str, tuple[int, str]] = {
            "abs": (1, "__abs"),
            "gcd": (2, "__gcd"),
            "lcm": (2, "__lcm"),
            "powmod": (3, "__powmod"),
            "mulmod": (3, "__mulmod"),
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
                if self._is_list_expr(stmt.value):
                    local = self._ensure_local(target.id, is_list=True)
                    return self._emit_list_init(local, stmt.value, indent)
                expr = self._emit_expr(stmt.value)
                local = self._ensure_local(target.id, is_list=False)
                return [f"{pad}(local.set {local} {expr})"]
            if isinstance(target, ast.Subscript):
                if (
                    not isinstance(target.value, ast.Name)
                    or target.value.id not in self.list_vars
                ):
                    raise DSLCompileError(
                        "Only 1D integer list variables support indexed assignment (xs[i] = v)"
                    )
                if isinstance(target.slice, ast.Slice):
                    raise DSLCompileError("List slicing assignment is not supported in the R1 DSL")
                idx_expr = self._emit_expr(target.slice)
                val_expr = self._emit_expr(stmt.value)
                return [
                    f"{pad}(call {self._use_helper('__list_set')} "
                    f"(local.get ${target.value.id}) {idx_expr} {val_expr})"
                ]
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
            if isinstance(target, ast.Tuple):
                raise DSLCompileError(
                    "Tuple unpacking only supports literal right-hand tuples like "
                    "'a, b = b, a % b'; to unpack a list, index elements explicitly (a = xs[0]; b = xs[1])"
                )
            raise DSLCompileError("Unsupported assignment target")
        if isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name) or stmt.value is None:
                raise DSLCompileError(
                    "Annotated assignments require a simple variable and value"
                )
            if self._is_list_expr(stmt.value):
                local = self._ensure_local(stmt.target.id, is_list=True)
                return self._emit_list_init(local, stmt.value, indent)
            expr = self._emit_expr(stmt.value)
            local = self._ensure_local(stmt.target.id, is_list=False)
            return [f"{pad}(local.set {local} {expr})"]
        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript):
                if (
                    not isinstance(stmt.target.value, ast.Name)
                    or stmt.target.value.id not in self.list_vars
                ):
                    raise DSLCompileError(
                        "Only 1D integer list variables support indexed augmented assignment"
                    )
                if isinstance(stmt.target.slice, ast.Slice):
                    raise DSLCompileError("List slicing is not supported in the R1 DSL")
                idx_tmp = self._fresh_temp("__idx")
                cur_tmp = self._fresh_temp("__cur")
                idx_expr = self._emit_expr(stmt.target.slice)
                rhs_expr = self._emit_expr(stmt.value)
                combined = self._emit_binop_expr(
                    stmt.op, f"(local.get {cur_tmp})", rhs_expr
                )
                get_helper = self._use_helper("__list_get")
                set_helper = self._use_helper("__list_set")
                return [
                    f"{pad}(local.set {idx_tmp} {idx_expr})",
                    f"{pad}(local.set {cur_tmp} (call {get_helper} (local.get ${stmt.target.value.id}) (local.get {idx_tmp})))",
                    f"{pad}(call {set_helper} (local.get ${stmt.target.value.id}) (local.get {idx_tmp}) {combined})",
                ]
            if not isinstance(stmt.target, ast.Name):
                raise DSLCompileError("Augmented assignment target must be a variable")
            if stmt.target.id not in self.defined_vars:
                raise DSLCompileError(f"Undefined variable: {stmt.target.id!r}")
            if stmt.target.id in self.list_vars:
                raise DSLCompileError(
                    f"Augmented assignment is not supported on list variable {stmt.target.id!r}; "
                    f"use {stmt.target.id}.append(v)"
                )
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
                if isinstance(stmt.value, ast.Starred):
                    if self.name != "solve" or not self._is_list_expr(stmt.value.value):
                        raise DSLCompileError(
                            "print(*xs) requires a 1D integer list in the R1 DSL"
                        )
                    list_target = stmt.value.value
                elif self.name == "solve" and self._is_list_expr(stmt.value):
                    list_target = stmt.value
                elif self.name != "solve" and self._is_list_expr(stmt.value):
                    raise DSLCompileError(
                        f"Helper function {self.name!r} cannot return a list in the R1 DSL "
                        "(helpers only return a single 64-bit integer); compute and return a "
                        "scalar integer inside the helper, or allocate the list at top level"
                    )
                else:
                    list_target = None

                if list_target is not None:
                    if self._saw_scalar_return:
                        raise DSLCompileError(
                            "solve() cannot mix scalar and list return values"
                        )
                    self._saw_list_return = True
                    self._use_helper("__list_len")
                    if (
                        isinstance(list_target, ast.Name)
                        and list_target.id in self.list_vars
                    ):
                        return [f"{pad}(return (local.get ${list_target.id}))"]
                    tmp = self._fresh_temp("__ret_list")
                    lines = self._emit_list_init(tmp, list_target, indent)
                    lines.append(f"{pad}(return (local.get {tmp}))")
                    return lines

                if self._saw_list_return:
                    raise DSLCompileError(
                        "solve() cannot mix scalar and list return values"
                    )
                self._saw_scalar_return = True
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
            return self._emit_for(stmt, indent)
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
            if (
                isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id in self.list_vars
                and stmt.value.func.attr == "append"
            ):
                if stmt.value.keywords or len(stmt.value.args) != 1:
                    raise DSLCompileError(
                        "list.append() expects exactly 1 integer argument"
                    )
                val_expr = self._emit_expr(stmt.value.args[0])
                return [
                    f"{pad}(call {self._use_helper('__list_append')} "
                    f"(local.get ${stmt.value.func.value.id}) {val_expr})"
                ]
            # Allow discarding a call/expr result cleanly.
            return [f"{pad}(drop {self._emit_expr(stmt.value)})"]
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            raise DSLCompileError(
                f"Unsupported statement: {type(stmt).__name__} "
                "(no imports needed; call built-in abs, min, max, gcd, lcm, "
                "powmod, modinv, isqrt, comb, fibmod directly)"
            )
        raise DSLCompileError(f"Unsupported statement: {type(stmt).__name__}")

    def _emit_for_list(
        self,
        target_name: str,
        iter_node: ast.expr,
        body: list[ast.stmt],
        indent: int,
        *,
        reverse: bool,
    ) -> list[str]:
        pad = " " * indent
        if isinstance(iter_node, ast.Name) and iter_node.id in self.list_vars:
            list_local = f"${iter_node.id}"
            init_lines: list[str] = []
        else:
            list_local = self._fresh_temp("__list")
            init_lines = self._emit_list_init(list_local, iter_node, indent)
        var_local = self._ensure_local(target_name, is_list=False)
        idx_tmp = self._fresh_temp("__idx")
        len_helper = self._use_helper("__list_len")
        get_helper = self._use_helper("__list_get")
        brk = self._fresh_label("break")
        cont = self._fresh_label("cont")
        if reverse:
            step_line = (
                f"{pad}    (local.set {idx_tmp} "
                f"(i64.sub (local.get {idx_tmp}) (i64.const 1)))"
            )
            setup_lines = [
                f"{pad}(local.set {idx_tmp} "
                f"(i64.sub (call {len_helper} (local.get {list_local})) (i64.const 1)))"
            ]
            exit_cond = f"(i64.lt_s (local.get {idx_tmp}) (i64.const 0))"
        else:
            len_tmp = self._fresh_temp("__len")
            step_line = (
                f"{pad}    (local.set {idx_tmp} "
                f"(i64.add (local.get {idx_tmp}) (i64.const 1)))"
            )
            setup_lines = [
                f"{pad}(local.set {idx_tmp} (i64.const 0))",
                f"{pad}(local.set {len_tmp} (call {len_helper} (local.get {list_local})))",
            ]
            exit_cond = f"(i64.ge_s (local.get {idx_tmp}) (local.get {len_tmp}))"
        self._loops.append(_LoopLabels(brk, cont, [step_line]))
        try:
            body_lines = self.emit_stmts(body, indent + 4)
        finally:
            self._loops.pop()
        return [
            *init_lines,
            *setup_lines,
            f"{pad}(block {brk}",
            f"{pad}  (loop {cont}",
            f"{pad}    (br_if {brk} {exit_cond})",
            f"{pad}    (local.set {var_local} (call {get_helper} (local.get {list_local}) (local.get {idx_tmp})))",
            *body_lines,
            step_line,
            f"{pad}    (br {cont})))",
        ]

    def _emit_for(self, stmt: ast.For, indent: int) -> list[str]:
        pad = " " * indent
        if stmt.orelse:
            raise DSLCompileError("for ... else is not supported")
        if not isinstance(stmt.target, ast.Name):
            raise DSLCompileError("for loop target must be a single variable")
        if self._is_list_expr(stmt.iter):
            return self._emit_for_list(
                stmt.target.id, stmt.iter, stmt.body, indent, reverse=False
            )
        if (
            isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and stmt.iter.func.id == "reversed"
            and not stmt.iter.keywords
            and len(stmt.iter.args) == 1
        ):
            inner = stmt.iter.args[0]
            if self._is_list_expr(inner):
                return self._emit_for_list(
                    stmt.target.id, inner, stmt.body, indent, reverse=True
                )
            raise DSLCompileError(
                "reversed() only supports 1D integer lists in the R1 DSL"
            )
        if (
            not isinstance(stmt.iter, ast.Call)
            or not isinstance(stmt.iter.func, ast.Name)
            or stmt.iter.func.id != "range"
            or stmt.iter.keywords
            or not (1 <= len(stmt.iter.args) <= 3)
        ):
            raise DSLCompileError(
                "for loops only support range(stop | start, stop [, step]), 1D lists, or reversed(list)"
            )
        args = [self._emit_expr(arg) for arg in stmt.iter.args]
        if len(args) == 1:
            start_expr, stop_expr, step_expr = "(i64.const 0)", args[0], "(i64.const 1)"
        elif len(args) == 2:
            start_expr, stop_expr, step_expr = args[0], args[1], "(i64.const 1)"
        else:
            start_expr, stop_expr, step_expr = args[0], args[1], args[2]

        var_local = self._ensure_local(stmt.target.id, is_list=False)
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
        self.returns_list = self._saw_list_return
        export_name = "solve_list" if (export and self.returns_list) else self.name
        export_clause = f' (export "{export_name}")' if export else ""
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
            if any(isinstance(arg, ast.Starred) for arg in value.args):
                if len(value.args) != 1:
                    raise DSLCompileError(
                        "Starred print(*xs) only supports a single 1D integer list"
                    )
                value = value.args[0]
            else:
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
                f"Function {fn.name!r} shadows built-in DSL intrinsic; "
                f"remove the def and call {_DSL_INTRINSIC_SIGNATURES[fn.name]} directly"
            )
        user_funcs[fn.name] = len(fn.args.args)
    if user_funcs.get("solve") != 0:
        raise DSLCompileError("solve() must take zero arguments")

    used_helpers: set[str] = set()
    wat_funcs: list[str] = []
    exports_list = False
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
        if fn.name == "solve" and compiler.returns_list:
            exports_list = True

    memory_decl = (
        '  (memory (export "memory") 1 1024)'
        if exports_list
        else "  (memory 1 1024)"
    )
    memory_header = (
        [memory_decl, "  (global $__heap (mut i32) (i32.const 16))"]
        if used_helpers & _MEMORY_HELPERS
        else []
    )
    helper_sections = [
        source
        for name, (_, source) in _HELPER_WAT.items()
        if name in used_helpers
    ]
    return "\n".join(["(module", *memory_header, *helper_sections, *wat_funcs, ")"]) + "\n"


def run_dsl(
    code: str,
    *,
    fuel: int = DEFAULT_DSL_FUEL,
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
    result = run_wat(
        wat,
        fuel=fuel,
        timeout=remaining,
        output_limit=output_limit,
        seccomp=seccomp,
        cgroup=cgroup,
        sandbox=sandbox_mode,
    )
    if (
        result.status == "runtime_error"
        and "unreachable" in result.stderr.lower()
        and _DSL_TRAP_HINT not in result.stderr
    ):
        stderr = f"{result.stderr.rstrip()}\n{_DSL_TRAP_HINT}".strip()
        return ExecutionResult(result.status, result.stdout, stderr, result.returncode)
    if (
        result.status == "timeout"
        and "fuel" in result.stderr.lower()
        and _DSL_FUEL_HINT not in result.stderr
    ):
        stderr = f"{result.stderr.rstrip()}\n{_DSL_FUEL_HINT}".strip()
        return ExecutionResult(result.status, result.stdout, stderr, result.returncode)
    return result


__all__ = [
    "DEFAULT_DSL_FUEL",
    "DSLCompileError",
    "DSL_INTRINSICS",
    "compile_dsl_to_wat",
    "run_dsl",
]
