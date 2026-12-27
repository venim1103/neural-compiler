"""Tests for P4 R1 typed surface DSL -> WAT compiler and R2 constrained decoding."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import torch

from neural_compiler.bridge import LiveSession, SamplingConfig, run_python
from neural_compiler.cli import main
from neural_compiler.ir import (
    AllowedTokenSetConstraint,
    CompositeLogitConstraint,
    DSLCompileError,
    DslGrammarConstraint,
    PrefixSequenceConstraint,
    ToolCallSyntaxConstraint,
    WatLexicalConstraint,
    compile_dsl_to_wat,
    run_dsl,
)


def _require_jail_and_wasmtime() -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap unavailable on runner")
    probe = run_python("print(0)")
    if probe.status == "sandbox_error":
        pytest.skip(f"bubblewrap namespaces unavailable: {probe.stderr}")


def test_r1_dsl_compiles_and_matches_python_across_algorithmic_tasks() -> None:
    from neural_compiler.eval.families import _fib_mod

    _require_jail_and_wasmtime()

    cases: list[tuple[str, int]] = [
        # Top-level script mode + modular exponentiation intrinsic.
        ("powmod(37, 987654321, 1000000007)", pow(37, 987654321, 1000000007)),
        # Large modulus (> 2^31.5) exercising overflow-safe Russian-peasant mulmod.
        (
            "powmod(123456789, 987654321, 1000000000000037)",
            pow(123456789, 987654321, 1000000000000037),
        ),
        # gcd, lcm, and modular inverse.
        (
            "lcm(420, 660) + modinv(17, 1000000007)",
            math.lcm(420, 660) + pow(17, -1, 1000000007),
        ),
        # Fast-doubling fibmod + comb + isqrt.
        (
            "fibmod(1000000, 1000000007) + comb(50, 20) + isqrt(1234567890123)",
            _fib_mod(1000000, 1000000007)
            + math.comb(50, 20)
            + math.isqrt(1234567890123),
        ),
        # Explicit solve() with loop, break, continue, tuple swap, and helper function.
        (
            """
def divisor_sum(n):
    total = 0
    lim = isqrt(n)
    for d in range(1, lim + 1):
        if n % d != 0:
            continue
        total += d
        other = n // d
        if other != d:
            total += other
    return total

def solve():
    a, b = 10, 20
    a, b = b, a
    return divisor_sum(360) + a - b
""",
            sum(d for d in range(1, 361) if 360 % d == 0) + 10,
        ),
        # Python-compatible floor division & modulo on negative values, chained compare, short-circuit.
        (
            """
def solve():
    x = -7 // 3
    y = -7 % 3
    ok = 1 if (-5 < x < 0 and (0 or y == 2)) else 0
    return x * 100 + y * 10 + ok
""",
            (-7 // 3) * 100 + (-7 % 3) * 10 + 1,
        ),
        # Countdown for-range with negative step and while loop with break.
        (
            """
def solve():
    s = 0
    for i in range(10, 0, -2):
        s += i
    k = 0
    while k < 100:
        if k == 7:
            break
        k += 1
    return s + k
""",
            sum(range(10, 0, -2)) + 7,
        ),
        # Explicit solve() with trailing print(solve()) entrypoint.
        (
            """
def helper(x):
    return x + 1

def solve():
    return helper(41)

print(solve())
""",
            42,
        ),
        # Explicit solve() with bare trailing solve() entrypoint.
        (
            """
def solve():
    return fibmod(20, 1000000007)

solve()
""",
            _fib_mod(20, 1000000007),
        ),
    ]

    for source, expected in cases:
        res = run_dsl(source, timeout=10)
        assert res.status == "ok", (source, res)
        assert int(res.stdout.strip()) == expected, (source, res)

    # Multi-value 64-bit integer output via top-level print(a, b) and solve() tuple return.
    multi_cases = [
        (
            """
# Continued fraction [2; 1, 1, 2] -> 13/5
num = 2
den = 1
t = num
num = 1 * num + den
den = t
t = num
num = 1 * num + den
den = t
t = num
num = 2 * num + den
den = t
print(num, den)
""",
            "13 5",
        ),
        (
            """
def solve():
    return gcd(48, 18), lcm(48, 18)
""",
            "6 144",
        ),
    ]
    for source, expected_stdout in multi_cases:
        res = run_dsl(source, timeout=10)
        assert res.status == "ok", (source, res)
        assert res.stdout.strip() == expected_stdout, (source, res)


def test_r1_dsl_fuel_exhaustion_and_compile_errors() -> None:
    _require_jail_and_wasmtime()

    inf_loop = "def solve():\n    while 1:\n        pass\n    return 0\n"
    res = run_dsl(inf_loop, fuel=10_000, timeout=5)
    assert res.status == "timeout", res

    for bad_code in (
        "",
        "import os\n1",
        "1.5 + 2.5",
        "'hello'",
        "def solve(x): return x",
        "def solve(): return unknown_var",
        "def solve(): return powmod(2, 3)",
        "def solve():\n    break\n    return 0\n",
        "1 << 70\n" + str(1 << 80),
        "def solve():\n    return 42\nprint(solve() + 1)\n",
        "x = 1\ndef solve():\n    return 42\nprint(solve())\n",
        "print(solve())\ndef solve():\n    return 42\n",
        "def solve():\n    return 42\nprint(solve(), 1)\n",
        "print()\n",
        "print(1, 2, sep=',')\n",
        "def helper():\n    return 1, 2\ndef solve():\n    return 0\n",
        "def solve():\n    if 1:\n        return 1, 2\n    return 3\n",
    ):
        with pytest.raises(DSLCompileError):
            compile_dsl_to_wat(bad_code)
        err_res = run_dsl(bad_code, timeout=5)
        assert err_res.status == "compile_error", (bad_code, err_res)


def test_r1_dsl_cli_run_and_emit_wat(tmp_path: Path, capsys) -> None:
    _require_jail_and_wasmtime()

    prog = tmp_path / "prog.dsl"
    prog.write_text("powmod(2, 10, 1000)\n", encoding="utf-8")

    assert main(["--run-dsl", str(prog), "--emit-wat"]) == 0
    wat_out = capsys.readouterr().out
    assert '(export "solve")' in wat_out and "$__powmod" in wat_out

    assert main(["--run-dsl", str(prog), "--wat-fuel", "1000000"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok" and payload["stdout"].strip() == "24"

    bad = tmp_path / "bad.dsl"
    bad.write_text("import sys\n1\n", encoding="utf-8")
    assert main(["--run-dsl", str(bad), "--emit-wat"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "compile_error"

    with pytest.raises(SystemExit) as exc:
        main(["--emit-wat"])
    assert exc.value.code == 2
    assert "--emit-wat requires --run-dsl" in capsys.readouterr().err


def test_r2_constrained_decoding_preserves_raw_logits_and_enforces_masks(
    tokenizer, hybrid_model
) -> None:
    prompt = tokenizer.encode("Compute:", add_special_tokens=False)

    # 1. AllowedTokenSetConstraint restricts sampled tokens strictly to allowed IDs
    # while leaving session.logits unmutated (raw).
    allowed = tuple(sorted(set(tokenizer.encode("0123456789", add_special_tokens=False))))
    constraint = AllowedTokenSetConstraint(allowed, len(tokenizer))

    raw_session = LiveSession(hybrid_model, prompt)
    raw_initial_logits = raw_session.logits.clone()

    constrained = LiveSession(
        hybrid_model,
        prompt,
        sampling=SamplingConfig(temperature=0.8, seed=11),
        logit_processor=constraint,
    )
    assert torch.equal(constrained.logits, raw_initial_logits)
    out = constrained.decode_until(6)
    assert all(tid in allowed for tid in out.token_ids)
    # Raw logits at final boundary still contain finite entries outside `allowed`.
    disallowed_id = next(i for i in range(len(tokenizer)) if i not in allowed)
    assert torch.isfinite(constrained.logits[0, disallowed_id]).item()

    # 2. PrefixSequenceConstraint forces exact token sequence from prompt boundary.
    forced_ids = tuple(tokenizer.encode("42", add_special_tokens=False))
    prefix_session = LiveSession(
        hybrid_model,
        prompt,
        logit_processor=PrefixSequenceConstraint(forced_ids, start_index=len(prompt)),
    )
    prefix_out = prefix_session.decode_until(len(forced_ids))
    assert prefix_out.token_ids == forced_ids

    # 3. ToolCallSyntaxConstraint forces `<function=run><parameter=code>` immediately
    # after `<tool_call>` and blocks forged delimiters outside/inside calls.
    tc_start = tokenizer.encode("<tool_call>", add_special_tokens=False)[0]
    tc_end = tokenizer.encode("</tool_call>", add_special_tokens=False)[0]
    tc_constraint = ToolCallSyntaxConstraint(tokenizer)
    tc_session = LiveSession(
        hybrid_model,
        [*prompt, tc_start],
        logit_processor=tc_constraint,
    )
    expected_prefix = tuple(
        tokenizer.encode("\n<function=run>\n<parameter=code>\n", add_special_tokens=False)
    )
    tc_out = tc_session.decode_until(len(expected_prefix))
    assert tc_out.token_ids == expected_prefix

    # Outside a tool call, `</tool_call>` must be masked to -inf.
    masked_outside = tc_constraint(tuple(prompt), raw_initial_logits)
    assert masked_outside[0, tc_end].item() == float("-inf")
    assert torch.isfinite(raw_initial_logits[0, tc_end]).item()

    # 4. WatLexicalConstraint emits only valid WAT ASCII characters.
    wat_constraint = WatLexicalConstraint(tokenizer, extra_allowed_ids=(tc_end,))
    wat_session = LiveSession(
        hybrid_model,
        prompt,
        sampling=SamplingConfig(temperature=0.9, seed=7),
        logit_processor=wat_constraint,
    )
    wat_out = wat_session.decode_until(8)
    assert all(tid in wat_constraint.allowed_ids for tid in wat_out.token_ids)

    # Invalid logit_processor is rejected cleanly before model prefill.
    with pytest.raises(ValueError, match="logit_processor"):
        LiveSession(hybrid_model, prompt, logit_processor="not-callable")  # type: ignore[arg-type]


def test_dsl_tier_and_constrained_decoding_in_matched_eval_and_cli(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    import copy

    import neural_compiler.eval as eval_pkg
    from neural_compiler.bridge import BridgePolicy, execute_program
    from neural_compiler.eval import (
        Budgets,
        export_task_cohort,
        generate_family_tasks,
        run_matched_model,
    )

    _require_jail_and_wasmtime()

    # 1. BridgePolicy dispatches "dsl" directly through execute_program.
    res = execute_program(
        "dsl", "powmod(2, 10, 1000)", BridgePolicy(timeout=10, wat_fuel=1_000_000)
    )
    assert res.status == "ok" and res.stdout.strip() == "24", res

    # 2. run_matched_model accepts dsl + ToolCallSyntaxConstraint on tool paths only.
    tasks = generate_family_tasks("gcd_lcm_pair", count=1, seed=12)
    constraint_calls = 0
    base_constraint = ToolCallSyntaxConstraint(tokenizer, allowed_languages=("dsl",))

    def tracked_constraint(tokens, logits):
        nonlocal constraint_calls
        constraint_calls += 1
        return base_constraint(tokens, logits)

    budgets = Budgets(
        generated_tokens=4,
        turn_tokens=4,
        calls=1,
        wall_seconds=30.0,
        execution_seconds=5.0,
    )
    matched = run_matched_model(
        tasks,
        tokenizer,
        hybrid_model,
        budgets=budgets,
        current_best_language="dsl",
        current_best_logit_processor=tracked_constraint,
    )
    assert len(matched) == 3
    assert constraint_calls > 0

    # 3. CLI --run-eval --current-best-lang dsl --constrain-tool-syntax and --collect-trajectories --languages dsl.
    tasks_file = tmp_path / "tasks.json"
    eval_out = tmp_path / "eval.json"
    traj_out = tmp_path / "traj.jsonl"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=8)
    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )

    rc_eval = main(
        [
            "--run-eval",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(eval_out),
            "--current-best-lang",
            "dsl",
            "--constrain-tool-syntax",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc_eval == 0
    assert json.loads(capsys.readouterr().out)["paired_cases"] == 1

    rc_traj = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(traj_out),
            "--languages",
            "python,dsl",
            "--constrain-tool-syntax",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc_traj == 0
    assert json.loads(capsys.readouterr().out)["collected"] == 1

    # Flag guards for --languages and --constrain-tool-syntax.
    for argv, expected in (
        (["--languages", "dsl"], "--languages requires --collect-trajectories"),
        (["--constrain-tool-syntax"], "--constrain-tool-syntax requires --run-eval"),
        (
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(traj_out),
                "--path",
                "no_tool",
                "--constrain-tool-syntax",
            ],
            "--constrain-tool-syntax cannot be combined with --path no_tool",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err


def test_r1_dsl_budget_preflight_int64_min_or_value_and_reserved_identifiers() -> None:
    # 1. Budget/fuel preflight runs BEFORE DSL AST compilation (bad syntax still raises ValueError).
    with pytest.raises(ValueError, match="timeout"):
        run_dsl("def broken(:", timeout=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout"):
        run_dsl("def broken(:", timeout=0)
    with pytest.raises(ValueError, match="output_limit"):
        run_dsl("def broken(:", output_limit=0)
    with pytest.raises(ValueError, match="fuel"):
        run_dsl("def broken(:", fuel=0)
    with pytest.raises(ValueError, match="fuel"):
        run_dsl("def broken(:", fuel=1 << 64)

    # 2. Reserved '__'-prefixed and non-ASCII identifiers are rejected cleanly.
    for bad_ident_code in (
        "__tmp_1 = 1\n__tmp_1\n",
        "def __powmod():\n    return 1\ndef solve():\n    return __powmod()\n",
        "def helper(__x):\n    return __x\ndef solve():\n    return helper(1)\n",
        "α = 1\nα\n",
        "def f(β):\n    return β\ndef solve():\n    return f(1)\n",
    ):
        with pytest.raises(DSLCompileError):
            compile_dsl_to_wat(bad_ident_code)
        res = run_dsl(bad_ident_code, timeout=5)
        assert res.status == "compile_error", (bad_ident_code, res)

    # 3. INT64_MIN literal and Python value-preserving short-circuit `or`.
    _require_jail_and_wasmtime()
    min_res = run_dsl("-9223372036854775808", timeout=10)
    assert min_res.status == "ok" and int(min_res.stdout.strip()) == -(1 << 63), min_res

    with pytest.raises(DSLCompileError):
        compile_dsl_to_wat("-9223372036854775809")

    or_res = run_dsl(
        """
def solve():
    a = 5 or (1 // 0)
    b = 0 or 7 or (1 // 0)
    c = 0 or 0
    return a * 100 + b * 10 + c
""",
        timeout=10,
    )
    assert or_res.status == "ok" and int(or_res.stdout.strip()) == 570, or_res


def test_r1_dsl_1d_lists_checked_overflow_and_actionable_diagnostics() -> None:
    # 1. Actionable diagnostics for shadowed intrinsics, float literals, imports, and list misuse.
    with pytest.raises(DSLCompileError, match="remove the def and call gcd"):
        compile_dsl_to_wat("def gcd(a, b):\n    return a\ngcd(4, 2)\n")
    with pytest.raises(DSLCompileError, match="isqrt"):
        compile_dsl_to_wat("n = 9\nint_root = n ** 0.5\nint_root\n")
    with pytest.raises(DSLCompileError, match="no imports needed"):
        compile_dsl_to_wat("import math\nmath.gcd(4, 2)\n")
    with pytest.raises(DSLCompileError, match="fibmod"):
        compile_dsl_to_wat("xs = [[1, 2]]\n0\n")
    with pytest.raises(DSLCompileError, match="index elements explicitly"):
        compile_dsl_to_wat("xs = [1, 2]\na, b = xs\nprint(a, b)\n")
    with pytest.raises(DSLCompileError, match="cannot be used as a scalar"):
        compile_dsl_to_wat("xs = [1, 2]\nprint(xs + 1)\n")
    with pytest.raises(DSLCompileError, match="only supports a single 1D integer list"):
        compile_dsl_to_wat("xs = [1, 2]\nprint(1, *xs)\n")
    with pytest.raises(DSLCompileError, match="requires a 1D integer list"):
        compile_dsl_to_wat("x = 5\nprint(*x)\n")
    with pytest.raises(DSLCompileError, match="cannot change type"):
        compile_dsl_to_wat("xs = [1, 2]\nxs = 5\nprint(xs)\n")
    with pytest.raises(
        DSLCompileError, match=r"Unsupported expression: Dict.*parallel 1D integer lists"
    ):
        compile_dsl_to_wat("factors = {}\nprint(0)\n")
    with pytest.raises(
        DSLCompileError, match=r"Unsupported expression: Tuple.*simultaneous scalar swaps"
    ):
        compile_dsl_to_wat("xs = []\nxs.append((1, 2))\nprint(0)\n")
    with pytest.raises(
        DSLCompileError, match=r"Unsupported expression: ListComp.*\[0\] \* \(n \+ 1\)"
    ):
        compile_dsl_to_wat("n = 5\nphi = [i for i in range(n + 1)]\nprint(sum(phi))\n")
    with pytest.raises(
        DSLCompileError, match=r"list\(range\(\.\.\.\)\) is not supported.*\[0\] \* \(n \+ 1\)"
    ):
        compile_dsl_to_wat("n = 5\nphi = list(range(n + 1))\nprint(sum(phi))\n")
    with pytest.raises(DSLCompileError, match=r"list\(\) is not supported"):
        compile_dsl_to_wat("xs = list()\nprint(0)\n")
    with pytest.raises(
        DSLCompileError, match=r"range\(\) can only be used as a for-loop iterator"
    ):
        compile_dsl_to_wat("r = range(5)\nprint(0)\n")
    with pytest.raises(
        DSLCompileError,
        match=r"Helper function 'sieve_phi' cannot return a list.*allocate the list at top level",
    ):
        compile_dsl_to_wat(
            "def sieve_phi(n):\n"
            "    phi = [0] * (n + 1)\n"
            "    return phi\n"
            "print(sieve_phi(5))\n"
        )
    with pytest.raises(
        DSLCompileError,
        match=r"Helper function 'make_list' cannot return a list",
    ):
        compile_dsl_to_wat(
            "def make_list(n):\n"
            "    return [0] * n\n"
            "print(make_list(5))\n"
        )
    with pytest.raises(
        DSLCompileError,
        match=r"Undefined variable: 'fibmod'.*fibmod\(n, m\)",
    ):
        compile_dsl_to_wat("print(fibmod)\n")
    with pytest.raises(DSLCompileError, match=r"remove the def and call fibmod\(n, m\) directly"):
        compile_dsl_to_wat("def fibmod(n, m):\n    return n % m\nprint(fibmod(5, 7))\n")

    # Scalar-only programs should not emit linear memory boilerplate.
    scalar_wat = compile_dsl_to_wat("powmod(2, 10, 1000)\n")
    assert "(memory " not in scalar_wat

    _require_jail_and_wasmtime()

    # 2. 1D integer lists: literals, [v] * n, indexing (pos/neg), mutation, augassign,
    #    append/pop, len/sum, forward & reversed iteration (including continue/break).
    list_cases: list[tuple[str, str]] = [
        # Continued fraction [2; 1, 1, 2] -> 13/5 via reversed(list).
        (
            """
cf = [2, 1, 1, 2]
num = 1
den = 0
for a in reversed(cf):
    num, den = a * num + den, num
print(num, den)
""",
            "13 5",
        ),
        # DP array with [0] * n, negative indexing, augmented index assignment, and sum/len.
        (
            """
dp = [0] * 10
dp[0] = 1
dp[1] = 1
for i in range(2, len(dp)):
    dp[i] = dp[i - 1] + dp[i - 2]
dp[-1] += 100
print(dp[-1], sum(dp))
""",
            "155 243",
        ),
        # Dynamic growth via append/pop (exceeding initial capacity 4) and inline list iteration.
        (
            """
xs = []
for i in range(1, 13):
    xs.append(i * i)
last = xs.pop()
total = 0
for v in xs:
    if v == 16:
        continue
    total += v
for v in [10, 20, 30]:
    total += v
print(last, len(xs), total)
""",
            f"144 11 {sum(i * i for i in range(1, 12) if i * i != 16) + 60}",
        ),
        # Recurrence prefix printed directly via print(xs) and print(*xs).
        (
            """
seq = [1, 2]
for i in range(4):
    seq.append(3 * seq[-1] - seq[-2])
print(seq)
""",
            "1 2 5 13 34 89",
        ),
        (
            """
seq = [1, 2]
for i in range(4):
    seq.append(3 * seq[-1] - seq[-2])
print(*seq)
""",
            "1 2 5 13 34 89",
        ),
        ("print([3, -7, 42])\n", "3 -7 42"),
        ("print([])\n", ""),
    ]
    for source, expected in list_cases:
        res = run_dsl(source, timeout=10)
        assert res.status == "ok", (source, res)
        assert res.stdout.strip() == expected, (source, res)

    # Returning a list exceeding the 1,024-element runtime cap fails cleanly.
    oversize_list = run_dsl("xs = [0] * 1025\nprint(xs)\n", timeout=10)
    assert oversize_list.status == "runtime_error", oversize_list
    assert "exceeds maximum" in oversize_list.stderr, oversize_list

    # Out-of-bounds list indexing traps safely.
    oob = run_dsl("xs = [1, 2, 3]\nprint(xs[3])\n", timeout=10)
    assert oob.status == "runtime_error", oob
    neg_oob = run_dsl("xs = [1, 2, 3]\nprint(xs[-4])\n", timeout=10)
    assert neg_oob.status == "runtime_error", neg_oob

    # 3. Checked signed 64-bit arithmetic traps on overflow instead of silently wrapping.
    for overflow_src in (
        "a = 9223372036854775807\nprint(a + 1)\n",
        "a = -9223372036854775808\nprint(a - 1)\n",
        "a = -9223372036854775808\nprint(-a)\n",
        "a = 10000000000\nprint(a * a)\n",
        "print(2 ** 63)\n",
        "print(comb(100, 50))\n",
    ):
        ov_res = run_dsl(overflow_src, timeout=10)
        assert ov_res.status == "runtime_error", (overflow_src, ov_res)
        assert "mulmod(a, b, M)" in ov_res.stderr, (overflow_src, ov_res)

    # 4. Built-in mulmod(a, b, m) avoids i64 overflow even for moduli > 3e9,
    #    and fuel exhaustion attaches an actionable hint.
    large_m = 1000000000000037
    large_a = 987654321012345
    large_b = 876543210987654
    mulmod_res = run_dsl(
        f"print(mulmod({large_a}, {large_b}, {large_m}))\n", timeout=10
    )
    assert mulmod_res.status == "ok", mulmod_res
    assert int(mulmod_res.stdout.strip()) == (large_a * large_b) % large_m

    fuel_res = run_dsl("i = 0\nwhile 1:\n    i += 1\nprint(i)\n", fuel=50_000, timeout=10)
    assert fuel_res.status == "timeout", fuel_res
    assert "execution fuel" in fuel_res.stderr, fuel_res
    assert "fibmod(n, m)" in fuel_res.stderr, fuel_res
    assert "powmod(a, e, m)" in fuel_res.stderr, fuel_res
    assert "[0] * (n + 1)" in fuel_res.stderr, fuel_res

    # Boundary non-overflowing powers (2**62 and (-2)**63 == INT64_MIN) succeed.
    pow_ok = run_dsl("print(2 ** 62, (-2) ** 63)\n", timeout=10)
    assert pow_ok.status == "ok", pow_ok
    assert pow_ok.stdout.strip() == f"{1 << 62} {-(1 << 63)}"


def test_bridge_policy_dsl_fuel_default_and_overrides(monkeypatch) -> None:
    import neural_compiler.ir.dsl as ir_dsl
    from neural_compiler.bridge import BridgePolicy, ExecutionResult, execute_program

    seen_fuels: list[int] = []

    def spy_run_dsl(code: str, **kwargs):
        seen_fuels.append(kwargs["fuel"])
        return ExecutionResult("ok", "42\n", "", 0)

    monkeypatch.setattr(ir_dsl, "run_dsl", spy_run_dsl)

    execute_program("dsl", "42", BridgePolicy())
    execute_program("dsl", "42", BridgePolicy(wat_fuel=1_000_000))
    execute_program("dsl", "42", BridgePolicy(dsl_fuel=500_000))
    execute_program("dsl", "42", BridgePolicy(wat_fuel=1_000_000, dsl_fuel=500_000))
    assert seen_fuels == [ir_dsl.DEFAULT_DSL_FUEL, 1_000_000, 500_000, 500_000]

    with pytest.raises(ValueError, match="dsl_fuel"):
        BridgePolicy(dsl_fuel=0)


def test_tool_call_syntax_constraint_ignores_prompt_tool_call_tokens(
    tokenizer, hybrid_model
) -> None:
    # A literal `<tool_call>` inside the user prompt is separated from assistant
    # generation by `<|im_end|>` / `<|im_start|>`, so the constraint must NOT
    # force `<function=run>` at token 0 of the assistant reply.
    prompt_with_literal_tag = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Solve the task."},
            {"role": "user", "content": "Explain what <tool_call> does."},
        ],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tc_constraint = ToolCallSyntaxConstraint(tokenizer)
    tc_end = tokenizer.encode("</tool_call>", add_special_tokens=False)[0]

    session = LiveSession(hybrid_model, prompt_with_literal_tag)
    masked = tc_constraint(tuple(prompt_with_literal_tag), session.logits)
    # Outside-call mode: `</tool_call>` is masked, but ordinary tokens remain finite.
    assert masked[0, tc_end].item() == float("-inf")
    finite_count = int(torch.isfinite(masked[0]).sum().item())
    assert finite_count > 10

    # Explicit `start_index` also ignores any unclosed `<tool_call>` in raw prompts.
    tc_start = tokenizer.encode("<tool_call>", add_special_tokens=False)[0]
    raw_prompt = [*tokenizer.encode("Raw:", add_special_tokens=False), tc_start]
    scoped_constraint = ToolCallSyntaxConstraint(
        tokenizer, start_index=len(raw_prompt)
    )
    masked_scoped = scoped_constraint(tuple(raw_prompt), session.logits)
    assert int(torch.isfinite(masked_scoped[0]).sum().item()) > 10
    with pytest.raises(ValueError, match="start_index"):
        ToolCallSyntaxConstraint(tokenizer, start_index=-1)


def test_dsl_grammar_constraint_blocks_v3_failure_modes_and_preserves_valid_dsl(
    tokenizer,
) -> None:
    vocab_size = len(tokenizer)
    uniform = torch.zeros((1, vocab_size), dtype=torch.float32)

    def _tok(ch: str) -> int:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, (ch, ids)
        return ids[0]

    def _masked(
        constraint: DslGrammarConstraint,
        call_prefix: str,
        *,
        boost_chars: tuple[str, ...] = (),
    ) -> torch.Tensor:
        logits = uniform.clone()
        for idx, ch in enumerate(boost_chars):
            logits[0, _tok(ch)] = 10.0 - idx * 0.1
        ids = tuple(tokenizer.encode(call_prefix, add_special_tokens=False))
        return constraint(ids, logits)

    constraint = DslGrammarConstraint(
        tokenizer, allowed_languages=("dsl",), lookahead_k=32
    )

    # 1. Outside `<parameter=code>` or after `</parameter>`: constraint is a no-op.
    outside = _masked(constraint, "Final answer: 42")
    assert torch.equal(outside, uniform)
    closed = _masked(
        constraint,
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(1)\n</parameter>\n",
    )
    assert torch.equal(closed, uniform)

    # 2. Dicts, strings, quotes, non-ASCII blocked in Stage 1 inside `<parameter=code>`.
    header = "<tool_call>\n<function=run>\n<parameter=code>\n"
    m_start = _masked(constraint, header + "factors = ")
    for forbidden in ("{", "}", "'", '"'):
        assert m_start[0, _tok(forbidden)].item() == float("-inf")
    assert torch.isfinite(m_start[0, _tok("[")])
    assert torch.isfinite(m_start[0, _tok("0")])

    # 3. Single `/` float division blocked; `//` integer division allowed; float literals blocked.
    m_div = _masked(constraint, header + "x = 10 /", boost_chars=(" ", "/", "2"))
    assert m_div[0, _tok(" ")].item() == float("-inf")
    assert m_div[0, _tok("2")].item() == float("-inf")
    assert torch.isfinite(m_div[0, _tok("/")])

    m_float = _masked(constraint, header + "x = 1", boost_chars=(".", "0"))
    assert m_float[0, _tok(".")].item() == float("-inf")
    assert torch.isfinite(m_float[0, _tok("0")])

    # 4. Forbidden keywords (`import`, `from`) blocked once complete; `def`/`return` allowed
    #    by default (matching `ir/dsl.py`) and blocked when `allow_def=False`.
    m_def_default = _masked(constraint, header + "def", boost_chars=(" ", "_"))
    assert torch.isfinite(m_def_default[0, _tok(" ")])
    m_ret_paren = _masked(
        constraint, header + "def f(x):\n    return", boost_chars=("(", " ")
    )
    assert torch.isfinite(m_ret_paren[0, _tok("(")])

    no_def_constraint = DslGrammarConstraint(
        tokenizer, allowed_languages=("dsl",), lookahead_k=32, allow_def=False
    )
    m_def_blocked = _masked(no_def_constraint, header + "def", boost_chars=(" ", "_"))
    assert m_def_blocked[0, _tok(" ")].item() == float("-inf")
    assert torch.isfinite(m_def_blocked[0, _tok("_")])  # e.g., variable `def_val`

    m_from = _masked(constraint, header + "from", boost_chars=(" ", "_"))
    assert m_from[0, _tok(" ")].item() == float("-inf")

    # 5. Nested lists, list slicing (`xs[:-1]`), tuples inside `.append(` / `[...]`, and
    #    invalid `.attr` blocked; 1D list subscripting inside `.append(ys[i])` and `.append`/`.pop` allowed.
    m_nested = _masked(constraint, header + "xs = [", boost_chars=("[", "1"))
    assert m_nested[0, _tok("[")].item() == float("-inf")
    assert torch.isfinite(m_nested[0, _tok("1")])

    m_slice = _masked(constraint, header + "xs = [1, 2]\ny = xs[", boost_chars=(":", "0"))
    assert m_slice[0, _tok(":")].item() == float("-inf")
    assert torch.isfinite(m_slice[0, _tok("0")])

    m_append_tuple = _masked(
        constraint, header + "xs = []\nxs.append((1", boost_chars=(",", ")")
    )
    assert m_append_tuple[0, _tok(",")].item() == float("-inf")
    assert torch.isfinite(m_append_tuple[0, _tok(")")])

    m_append_multi = _masked(
        constraint, header + "xs = []\nxs.append(1", boost_chars=(",", ")")
    )
    assert m_append_multi[0, _tok(",")].item() == float("-inf")
    assert torch.isfinite(m_append_multi[0, _tok(")")])

    m_append_sub = _masked(
        constraint, header + "ys = [1, 2]\nxs = []\nxs.append(ys", boost_chars=("[", ")")
    )
    assert torch.isfinite(m_append_sub[0, _tok("[")])

    m_attr = _masked(constraint, header + "xs = [1]\nxs.", boost_chars=("g", "i", "a", "p"))
    assert m_attr[0, _tok("g")].item() == float("-inf")  # .get
    assert m_attr[0, _tok("i")].item() == float("-inf")  # .items
    assert torch.isfinite(m_attr[0, _tok("a")])  # .append
    assert torch.isfinite(m_attr[0, _tok("p")])  # .pop

    # 6. Multi-variable `for i, c in ...` and unknown calls like `enumerate(` blocked;
    #    built-in intrinsics (`mulmod`, `fibmod`, `gcd`, `print`) allowed.
    m_for = _masked(constraint, header + "xs = [1, 2]\nfor i", boost_chars=(",", " "))
    assert m_for[0, _tok(",")].item() == float("-inf")
    assert torch.isfinite(m_for[0, _tok(" ")])

    m_call = _masked(constraint, header + "x = enumerate", boost_chars=("(", "_"))
    assert m_call[0, _tok("(")].item() == float("-inf")

    m_intrinsic = _masked(constraint, header + "x = mulmod", boost_chars=("(",))
    assert torch.isfinite(m_intrinsic[0, _tok("(")])

    # 7. Closing `<` blocked on empty body, unbalanced delimiters, or dangling `:` header;
    #    allowed by default on non-empty balanced code (preventing close-tag lock-in), while
    #    opt-in `require_compile_on_close=True` still enforces `compile_dsl_to_wat`.
    m_empty_close = _masked(constraint, header + "\n", boost_chars=("<", "x"))
    assert m_empty_close[0, _tok("<")].item() == float("-inf")
    assert torch.isfinite(m_empty_close[0, _tok("x")])

    # Inside an unclosed `[...]`, `<` may still be a comparison (`2 < 3`), while `</`
    # closing-tag continuation is blocked until delimiters are balanced.
    m_unbalanced_close = _masked(
        constraint, header + "xs = [1, 2\n<", boost_chars=("/", "3")
    )
    assert m_unbalanced_close[0, _tok("/")].item() == float("-inf")
    assert torch.isfinite(m_unbalanced_close[0, _tok("3")])

    m_dangling_block_close = _masked(
        constraint, header + "if 1:\n", boost_chars=("<", " ")
    )
    assert m_dangling_block_close[0, _tok("<")].item() == float("-inf")

    m_nonempty_close = _masked(constraint, header + "x = 5\n", boost_chars=("<", "p"))
    assert torch.isfinite(m_nonempty_close[0, _tok("<")])
    assert torch.isfinite(m_nonempty_close[0, _tok("p")])

    strict_close = DslGrammarConstraint(
        tokenizer,
        allowed_languages=("dsl",),
        lookahead_k=32,
        require_compile_on_close=True,
    )
    m_strict_early = _masked(strict_close, header + "x = 5\n", boost_chars=("<", "p"))
    assert m_strict_early[0, _tok("<")].item() == float("-inf")
    assert torch.isfinite(m_strict_early[0, _tok("p")])

    m_valid_close = _masked(
        strict_close, header + "xs = [1, 2]\nprint(xs)\n", boost_chars=("<",)
    )
    assert torch.isfinite(m_valid_close[0, _tok("<")])

    # Once `<` starts a closing tag, continuations are locked to `/parameter>`.
    m_mid_close = _masked(constraint, header + "print(1)\n<", boost_chars=("/", "a"))
    assert torch.isfinite(m_mid_close[0, _tok("/")])
    assert m_mid_close[0, _tok("a")].item() == float("-inf")

    # 8. Comments may contain arbitrary printable ASCII (`{`, `'`, `/`, `0.5`).
    m_comment = _masked(
        constraint, header + "# note about {dict} and 0.5", boost_chars=("{", "/", "\n")
    )
    assert torch.isfinite(m_comment[0, _tok("{")])
    assert torch.isfinite(m_comment[0, _tok("/")])
    assert torch.isfinite(m_comment[0, _tok("\n")])

    # 9. Valid full DSL scripts (swaps + 1D list + helper `def` + `def solve()` + continued
    #    fraction `reversed(terms)`) pass every token step.
    for valid_script in (
        (
            "a, b = 12, 18\n"
            "while b != 0:\n"
            "    a, b = b, a % b\n"
            "xs = [a, mulmod(7, 9, 13)]\n"
            "xs.append(xs[0] + 1)\n"
            "print(xs)\n"
            "</parameter>"
        ),
        (
            "def step(a, b, m):\n"
            "    return (a + b) % m\n"
            "def solve():\n"
            "    return step(5, 8, 11)\n"
            "</parameter>"
        ),
        (
            "terms = [3, 7, 15, 1]\n"
            "p, q = 1, 0\n"
            "for a in reversed(terms):\n"
            "    p, q = a * p + q, p\n"
            "print(p, q)\n"
            "</parameter>"
        ),
    ):
        prefix_ids = list(tokenizer.encode(header, add_special_tokens=False))
        script_ids = tokenizer.encode(valid_script, add_special_tokens=False)
        for tid in script_ids:
            logits = uniform.clone()
            logits[0, tid] = 5.0
            masked = constraint(tuple(prefix_ids), logits)
            assert torch.isfinite(masked[0, tid]), (
                f"Valid DSL token {tokenizer.decode([tid])!r} masked after "
                f"{tokenizer.decode(prefix_ids)!r}"
            )
            prefix_ids.append(tid)

    # 10. Multi-tier isolation: activates on `language=dsl`, leaves `language=python` untouched.
    multi = DslGrammarConstraint(
        tokenizer, allowed_languages=("python", "c", "dsl"), lookahead_k=32
    )
    py_call = (
        "<tool_call>\n<function=run>\n"
        "<parameter=language>python</parameter>\n"
        "<parameter=code>\nfactors = "
    )
    dsl_call = (
        "<tool_call>\n<function=run>\n"
        "<parameter=language>dsl</parameter>\n"
        "<parameter=code>\nfactors = "
    )
    assert torch.equal(_masked(multi, py_call), uniform)
    assert _masked(multi, dsl_call)[0, _tok("{")].item() == float("-inf")

    # 11. Composes cleanly with ToolCallSyntaxConstraint via CompositeLogitConstraint.
    composed = CompositeLogitConstraint(
        (
            ToolCallSyntaxConstraint(tokenizer, allowed_languages=("dsl",)),
            constraint,
        )
    )
    assert composed(
        tuple(tokenizer.encode(header + "factors = ", add_special_tokens=False)),
        uniform,
    )[0, _tok("{")].item() == float("-inf")

    with pytest.raises(ValueError, match="lookahead_k"):
        DslGrammarConstraint(tokenizer, lookahead_k=0)

    # 12. Padded lm_head vocab (e.g. Qwen3.5-4B: 248320 logits vs 248077 tokenizer tokens).
    padded_vocab = vocab_size + 243
    padded_logits = torch.zeros((1, padded_vocab), dtype=torch.float32)
    padded_logits[0, vocab_size:] = 50.0  # high logits on alignment tail must be masked
    padded_logits[0, _tok("{")] = 20.0
    padded_logits[0, _tok("1")] = 5.0
    m_padded = constraint(
        tuple(tokenizer.encode(header + "x = ", add_special_tokens=False)),
        padded_logits,
    )
    assert m_padded.shape == (1, padded_vocab)
    assert bool(torch.isneginf(m_padded[0, vocab_size:]).all().item())
    assert m_padded[0, _tok("{")].item() == float("-inf")
    assert torch.isfinite(m_padded[0, _tok("1")])

    # Mid-closing-tag branch also masks padded slots to -inf.
    m_padded_close = constraint(
        tuple(tokenizer.encode(header + "print(1)\n<", add_special_tokens=False)),
        padded_logits,
    )
    assert bool(torch.isneginf(m_padded_close[0, vocab_size:]).all().item())
    assert torch.isfinite(m_padded_close[0, _tok("/")])

    # Vocab smaller than tokenizer still raises ValueError.
    with pytest.raises(ValueError, match="Logits vocab_size"):
        constraint(
            tuple(tokenizer.encode(header + "x = ", add_special_tokens=False)),
            torch.zeros((1, vocab_size - 1), dtype=torch.float32),
        )


def test_cli_constrain_dsl_grammar_guards_and_builder(tokenizer, capsys) -> None:
    from neural_compiler.cli import _build_logit_constraint

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--constrain-dsl-grammar"])
    assert exc.value.code == 2
    assert "--constrain-dsl-grammar requires" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--collect-trajectories",
                "/tmp/fake.json",
                "--model",
                "/tmp/fake",
                "--output",
                "/tmp/out.jsonl",
                "--path",
                "no_tool",
                "--constrain-dsl-grammar",
            ]
        )
    assert exc.value.code == 2
    assert "cannot be combined with --path no_tool" in capsys.readouterr().err

    assert (
        _build_logit_constraint(
            tokenizer,
            allowed_languages=("python",),
            constrain_tool_syntax=False,
            constrain_dsl_grammar=True,
        )
        is None
    )
    dsl_only = _build_logit_constraint(
        tokenizer,
        allowed_languages=("dsl",),
        constrain_tool_syntax=False,
        constrain_dsl_grammar=True,
    )
    assert isinstance(dsl_only, DslGrammarConstraint)
    both = _build_logit_constraint(
        tokenizer,
        allowed_languages=("dsl",),
        constrain_tool_syntax=True,
        constrain_dsl_grammar=True,
    )
    assert isinstance(both, CompositeLogitConstraint)
    assert len(both.constraints) == 2

    # forced_language forces ToolCallSyntaxConstraint even when constrain_tool_syntax=False
    # and composes with DslGrammarConstraint under a multi-tier allowed_languages tuple.
    from neural_compiler.ir import ToolCallSyntaxConstraint

    forced = _build_logit_constraint(
        tokenizer,
        allowed_languages=("python", "c", "dsl"),
        constrain_tool_syntax=False,
        constrain_dsl_grammar=True,
        forced_language="dsl",
    )
    assert isinstance(forced, CompositeLogitConstraint)
    assert isinstance(forced.constraints[0], ToolCallSyntaxConstraint)
    assert forced.constraints[0].forced_language == "dsl"
    assert isinstance(forced.constraints[1], DslGrammarConstraint)

    # Forced prefix tokens emit exact `<function=run>\n<parameter=language>\ndsl\n</parameter>\n<parameter=code>\n`.
    vocab_size = len(tokenizer)
    uniform = torch.zeros((1, vocab_size), dtype=torch.float32)
    forced_prefix_ids = tokenizer.encode(
        "\n<function=run>\n<parameter=language>\ndsl\n</parameter>\n<parameter=code>\n",
        add_special_tokens=False,
    )
    history = list(tokenizer.encode("<tool_call>", add_special_tokens=False))
    for expected_tid in forced_prefix_ids:
        masked = forced(tuple(history), uniform)
        finite_ids = torch.isfinite(masked[0]).nonzero(as_tuple=False).flatten().tolist()
        assert finite_ids == [expected_tid]
        history.append(expected_tid)

    # Once inside `<parameter=code>` of forced `dsl`, DslGrammarConstraint bans `{`.
    brace_ids = tokenizer.encode("{", add_special_tokens=False)
    assert len(brace_ids) == 1
    masked_code = forced(tuple(history), uniform)
    assert masked_code[0, brace_ids[0]].item() == float("-inf")

    with pytest.raises(ValueError, match="forced_language"):
        ToolCallSyntaxConstraint(
            tokenizer,
            allowed_languages=("python", "c"),
            forced_language="dsl",
        )

    # retry_language forces Turn 1 to forced_language and Turn 2+ (after `</tool_response>`) to retry_language.
    retry_constraint = _build_logit_constraint(
        tokenizer,
        allowed_languages=("python", "c", "dsl"),
        constrain_tool_syntax=False,
        constrain_dsl_grammar=False,
        forced_language="python",
        retry_language="c",
    )
    assert isinstance(retry_constraint, ToolCallSyntaxConstraint)
    assert retry_constraint.forced_language == "python"
    assert retry_constraint.retry_language == "c"

    turn1_prefix = tokenizer.encode(
        "\n<function=run>\n<parameter=language>\npython\n</parameter>\n<parameter=code>\n",
        add_special_tokens=False,
    )
    turn1_hist = list(tokenizer.encode("<tool_call>", add_special_tokens=False))
    for expected_tid in turn1_prefix:
        masked = retry_constraint(tuple(turn1_hist), uniform)
        finite_ids = torch.isfinite(masked[0]).nonzero(as_tuple=False).flatten().tolist()
        assert finite_ids == [expected_tid]
        turn1_hist.append(expected_tid)

    turn2_prefix = tokenizer.encode(
        "\n<function=run>\n<parameter=language>\nc\n</parameter>\n<parameter=code>\n",
        add_special_tokens=False,
    )
    turn2_hist = turn1_hist + list(
        tokenizer.encode(
            "print(1)\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_response>\n{\"status\":\"timeout\"}\n</tool_response>\n<tool_call>",
            add_special_tokens=False,
        )
    )
    for expected_tid in turn2_prefix:
        masked = retry_constraint(tuple(turn2_hist), uniform)
        finite_ids = torch.isfinite(masked[0]).nonzero(as_tuple=False).flatten().tolist()
        assert finite_ids == [expected_tid]
        turn2_hist.append(expected_tid)

    with pytest.raises(ValueError, match="retry_language requires forced_language"):
        ToolCallSyntaxConstraint(
            tokenizer, allowed_languages=("python", "c"), retry_language="c"
        )
    with pytest.raises(ValueError, match="retry_language"):
        ToolCallSyntaxConstraint(
            tokenizer,
            allowed_languages=("python", "c"),
            forced_language="python",
            retry_language="dsl",
        )

    # CLI validation guards for --force-language and --top-k-per-case.
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--force-language", "dsl"])
    assert exc.value.code == 2
    assert "--force-language requires --collect-trajectories" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--collect-trajectories",
                "/tmp/fake.json",
                "--model",
                "/tmp/fake",
                "--output",
                "/tmp/out.jsonl",
                "--path",
                "no_tool",
                "--force-language",
                "dsl",
            ]
        )
    assert exc.value.code == 2
    assert "--force-language cannot be combined with --path no_tool" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(["--version", "--top-k-per-case", "1"])
    assert exc.value.code == 2
    assert "--top-k-per-case requires" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--merge-trajectories",
                "/tmp/a.jsonl",
                "--output",
                "/tmp/out.jsonl",
                "--top-k-per-case",
                "0",
            ]
        )
    assert exc.value.code == 2
    assert "--top-k-per-case must be a positive integer" in capsys.readouterr().err



