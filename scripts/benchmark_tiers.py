"""Deterministic token-count and jailed-latency benchmark across bridge tiers.

Compares `python`, `c_tcc`, `c_gcc`, `wat`, and `dsl` (R1 Typed Surface DSL)
across the 7 integer-valued (`i64`) synthetic task families in
`neural_compiler.eval.families`. Every executed tier runs inside the real
supervised `bwrap` jail (`run_python`, `run_c`, `run_wat`, `run_dsl`) and is
verified against the task's exact `IntegerChecker`.

By default the script runs completely offline with a deterministic lexical
token counter (`tokenizer_mode="lexical_fallback"`). Pass `--tokenizer
Qwen/Qwen3.5-4B` (from local HF cache, or with `--allow-download`) to measure
exact model tokenizer counts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from neural_compiler.bridge import ExecutionResult, run_c, run_python, run_wat
from neural_compiler.eval.families import (
    _GENERATORS,
    HELD_OUT_FAMILIES,
    SYNTHETIC_FAMILIES,
)
from neural_compiler.eval.harness import Task
from neural_compiler.ir import compile_dsl_to_wat, run_dsl

INTEGER_BENCHMARK_FAMILIES: tuple[str, ...] = (
    "modular_exponentiation",
    "binomial_coefficient",
    "linear_congruence",
    "gcd_lcm_pair",
    "fibonacci_mod",
    "polynomial_eval_mod",
    "divisor_sum",
)

ALL_TIERS: tuple[str, ...] = ("python", "c_tcc", "c_gcc", "wat", "dsl")

_LEXICAL_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|<<|>>|//|\+=|-=|\*=|/=|%=|\S"
)


@dataclass(frozen=True)
class FamilyPrograms:
    """Equivalent source programs for one deterministic synthetic task instance."""

    case_id: str
    family: str
    expected: str
    task: Task
    python: str
    c: str
    dsl: str
    wat: str
    dsl_compile_ms: float


@dataclass(frozen=True)
class TierMeasurement:
    """Token count, verification outcome, and jailed latency for one (case, tier)."""

    case_id: str
    family: str
    tier: str
    tokens: int
    utf8_bytes: int
    lines: int
    executed: bool
    verified: bool | None
    status: str | None
    reps: int
    median_ms: float | None
    min_ms: float | None
    p95_ms: float | None
    max_ms: float | None
    dsl_compile_ms: float | None = None


def lexical_token_count(source: str) -> int:
    """Deterministic offline code-token estimator (identifiers, literals, operators)."""
    return len(_LEXICAL_TOKEN_RE.findall(source))


def build_token_counter(
    tokenizer_ref: str | None = None,
    *,
    allow_download: bool = False,
) -> tuple[str, Callable[[str], int]]:
    """Return `(tokenizer_mode, count_fn)` without downloading unless opted in."""
    if tokenizer_ref is None:
        return "lexical_fallback", lexical_token_count
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_ref,
        local_files_only=not allow_download,
        trust_remote_code=False,
    )

    def _hf_count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return f"hf:{tokenizer_ref}", _hf_count


def _build_sources(family: str, params: tuple[int, ...]) -> tuple[str, str, str]:
    """Return `(python_src, c99_src, dsl_src)` for one integer family instance."""
    if family == "modular_exponentiation":
        b, e, m = params
        py = f"print(pow({b}, {e}, {m}))\n"
        dsl = f"powmod({b}, {e}, {m})\n"
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long b = {b}LL % {m}LL, e = {e}LL, m = {m}LL, r = 1;\n"
            "    while (e > 0) {\n"
            "        if (e & 1LL) r = (r * b) % m;\n"
            "        b = (b * b) % m;\n"
            "        e >>= 1;\n"
            "    }\n"
            '    printf("%lld\\n", r);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "binomial_coefficient":
        n, k = params
        py = f"import math\nprint(math.comb({n}, {k}))\n"
        dsl = f"comb({n}, {k})\n"
        c99 = (
            "#include <stdio.h>\n"
            "static long long gcd(long long a, long long b) {\n"
            "    while (b != 0) { long long t = a % b; a = b; b = t; }\n"
            "    return a;\n"
            "}\n"
            "int main(void) {\n"
            f"    long long n = {n}LL, k = {k}LL, r = 1, i;\n"
            "    if (k > n - k) k = n - k;\n"
            "    for (i = 1; i <= k; i++) {\n"
            "        long long num = n - k + i, den = i, g = gcd(num, den);\n"
            "        r = (r / (den / g)) * (num / g);\n"
            "    }\n"
            '    printf("%lld\\n", r);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "linear_congruence":
        mul, rem, mod = params
        py = f"print(({rem} * pow({mul}, -1, {mod})) % {mod})\n"
        dsl = f"({rem} * modinv({mul}, {mod})) % {mod}\n"
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long m = {mod}LL, t = 0, nt = 1, r = m, nr = {mul}LL % m;\n"
            "    while (nr != 0) {\n"
            "        long long q = r / nr, tmp;\n"
            "        tmp = t - q * nt; t = nt; nt = tmp;\n"
            "        tmp = r - q * nr; r = nr; nr = tmp;\n"
            "    }\n"
            "    if (t < 0) t += m;\n"
            f'    printf("%lld\\n", ({rem}LL * t) % m);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "gcd_lcm_pair":
        a, b = params
        py = f"import math\nprint(math.lcm({a}, {b}))\n"
        dsl = f"lcm({a}, {b})\n"
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long a = {a}LL, b = {b}LL, x = a, y = b;\n"
            "    while (y != 0) { long long t = x % y; x = y; y = t; }\n"
            '    printf("%lld\\n", (a / x) * b);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "fibonacci_mod":
        index, mod = params
        py = (
            "def fib(n, m):\n"
            "    a, b = 0, 1\n"
            "    for bit in bin(n)[2:]:\n"
            "        c = (a * ((2 * b - a) % m)) % m\n"
            "        d = (a * a + b * b) % m\n"
            '        a, b = (d, (c + d) % m) if bit == "1" else (c, d)\n'
            "    return a\n"
            f"print(fib({index}, {mod}))\n"
        )
        dsl = f"fibmod({index}, {mod})\n"
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long n = {index}LL, m = {mod}LL, a = 0, b = 1;\n"
            "    int bit = 62;\n"
            "    while (bit >= 0 && !((n >> bit) & 1LL)) bit--;\n"
            "    for (; bit >= 0; bit--) {\n"
            "        long long t = (2 * b - a) % m;\n"
            "        if (t < 0) t += m;\n"
            "        long long c = (a * t) % m;\n"
            "        long long d = ((a * a) % m + (b * b) % m) % m;\n"
            "        if ((n >> bit) & 1LL) { a = d; b = (c + d) % m; }\n"
            "        else { a = c; b = d; }\n"
            "    }\n"
            '    printf("%lld\\n", a);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "polynomial_eval_mod":
        coeffs = params[:-2]
        x, mod = params[-2], params[-1]
        rev = list(reversed(coeffs))
        py = (
            "acc = 0\n"
            f"for c in {rev!r}:\n"
            f"    acc = (acc * {x} + c) % {mod}\n"
            "print(acc)\n"
        )
        dsl_lines = [f"a = {rev[0]} % {mod}"]
        for coeff in rev[1:]:
            dsl_lines.append(f"a = (a * {x} + {coeff}) % {mod}")
        dsl_lines.append("a")
        dsl = "\n".join(dsl_lines) + "\n"
        csv = ", ".join(f"{c}LL" for c in rev)
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long cs[] = {{{csv}}};\n"
            f"    long long acc = 0, x = {x}LL, m = {mod}LL;\n"
            "    int i, n = (int)(sizeof(cs) / sizeof(cs[0]));\n"
            "    for (i = 0; i < n; i++) acc = (acc * x + cs[i]) % m;\n"
            '    printf("%lld\\n", acc);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    if family == "divisor_sum":
        (n,) = params
        py = (
            "import math\n"
            f"n = {n}\n"
            "total = 0\n"
            "for d in range(1, math.isqrt(n) + 1):\n"
            "    if n % d == 0:\n"
            "        total += d + (0 if d * d == n else n // d)\n"
            "print(total)\n"
        )
        dsl = (
            f"n = {n}\n"
            "total = 0\n"
            "for d in range(1, isqrt(n) + 1):\n"
            "    if n % d == 0:\n"
            "        total += d + (0 if d * d == n else n // d)\n"
            "total\n"
        )
        c99 = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            f"    long long n = {n}LL, total = 0, d;\n"
            "    for (d = 1; d * d <= n; d++) {\n"
            "        if (n % d == 0) {\n"
            "            long long other = n / d;\n"
            "            total += d + (other == d ? 0 : other);\n"
            "        }\n"
            "    }\n"
            '    printf("%lld\\n", total);\n'
            "    return 0;\n"
            "}\n"
        )
        return py, c99, dsl

    raise ValueError(
        f"Family {family!r} is not an integer (i64) benchmark family; "
        f"supported: {', '.join(INTEGER_BENCHMARK_FAMILIES)}"
    )


def resolve_benchmark_families(selection: str) -> tuple[str, ...]:
    """Resolve preset (`integer`, `core`, `held_out`) or comma-separated families."""
    token = selection.strip()
    if not token:
        raise ValueError("families selection must not be empty")
    presets = {
        "integer": INTEGER_BENCHMARK_FAMILIES,
        "all": INTEGER_BENCHMARK_FAMILIES,
        "core": tuple(f for f in SYNTHETIC_FAMILIES if f in INTEGER_BENCHMARK_FAMILIES),
        "held_out": tuple(
            f for f in HELD_OUT_FAMILIES if f in INTEGER_BENCHMARK_FAMILIES
        ),
    }
    if token in presets:
        return presets[token]
    names = tuple(part.strip() for part in token.split(","))
    if any(not name for name in names):
        raise ValueError("families selection must not contain empty entries")
    if len(set(names)) != len(names):
        raise ValueError("families selection must not contain duplicates")
    unsupported = [n for n in names if n not in INTEGER_BENCHMARK_FAMILIES]
    if unsupported:
        raise ValueError(
            f"Unsupported or non-i64 family for tier benchmark: {', '.join(unsupported)} "
            f"(supported: {', '.join(INTEGER_BENCHMARK_FAMILIES)})"
        )
    return names


def resolve_tiers(selection: str) -> tuple[str, ...]:
    """Validate and resolve a comma-separated tier selection."""
    token = selection.strip()
    if not token:
        raise ValueError("tiers selection must not be empty")
    if token == "all":
        return ALL_TIERS
    tiers = tuple(part.strip() for part in token.split(","))
    if any(not t for t in tiers):
        raise ValueError("tiers selection must not contain empty entries")
    if len(set(tiers)) != len(tiers):
        raise ValueError("tiers selection must not contain duplicates")
    unknown = [t for t in tiers if t not in ALL_TIERS]
    if unknown:
        raise ValueError(
            f"Unknown tier(s): {', '.join(unknown)} (valid: {', '.join(ALL_TIERS)})"
        )
    return tiers


def generate_benchmark_instances(
    families: Sequence[str] = INTEGER_BENCHMARK_FAMILIES,
    *,
    per_family: int = 1,
    seed: int = 0,
) -> tuple[FamilyPrograms, ...]:
    """Generate deterministic `(python, c, dsl, wat)` programs for each instance."""
    if type(per_family) is not int or per_family <= 0:
        raise ValueError("per_family must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not families:
        raise ValueError("families must not be empty")

    instances: list[FamilyPrograms] = []
    for fam_idx, family in enumerate(families):
        if family not in INTEGER_BENCHMARK_FAMILIES:
            raise ValueError(f"Unsupported integer benchmark family: {family!r}")
        fam_seed = seed + fam_idx * 1009
        rng = random.Random(fam_seed)
        sampler = _GENERATORS[family]
        seen: set[tuple[int, ...]] = set()
        produced = 0
        attempts = 0
        max_attempts = per_family * 25
        while produced < per_family:
            if attempts >= max_attempts:
                raise ValueError(
                    f"Cannot sample {per_family} distinct tasks for {family!r}"
                )
            attempts += 1
            case_id = f"{family}-s{fam_seed}-{produced}"
            params, task = sampler(rng, case_id, family)
            if params in seen:
                continue
            seen.add(params)
            py_src, c_src, dsl_src = _build_sources(family, params)
            t0 = time.perf_counter()
            wat_src = compile_dsl_to_wat(dsl_src)
            compile_ms = (time.perf_counter() - t0) * 1e3
            instances.append(
                FamilyPrograms(
                    case_id=case_id,
                    family=family,
                    expected=str(getattr(task.checker, "expected", "")),
                    task=task,
                    python=py_src,
                    c=c_src,
                    dsl=dsl_src,
                    wat=wat_src,
                    dsl_compile_ms=compile_ms,
                )
            )
            produced += 1
    return tuple(instances)


def _execute_tier(
    tier: str, prog: FamilyPrograms, timeout: float, sandbox: str = "bwrap"
) -> ExecutionResult:
    if tier == "python":
        return run_python(prog.python, timeout=timeout, sandbox=sandbox)  # type: ignore[arg-type]
    if tier == "c_tcc":
        return run_c(prog.c, timeout=timeout, compiler="tcc", sandbox=sandbox)  # type: ignore[arg-type]
    if tier == "c_gcc":
        return run_c(prog.c, timeout=timeout, compiler="gcc", sandbox=sandbox)  # type: ignore[arg-type]
    if tier == "wat":
        return run_wat(prog.wat, timeout=timeout, sandbox=sandbox)  # type: ignore[arg-type]
    if tier == "dsl":
        return run_dsl(prog.dsl, timeout=timeout, sandbox=sandbox)  # type: ignore[arg-type]
    raise ValueError(f"Unknown tier: {tier!r}")


def _source_for_tier(tier: str, prog: FamilyPrograms) -> str:
    if tier == "python":
        return prog.python
    if tier in ("c_tcc", "c_gcc"):
        return prog.c
    if tier == "wat":
        return prog.wat
    if tier == "dsl":
        return prog.dsl
    raise ValueError(f"Unknown tier: {tier!r}")


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def run_benchmark(
    *,
    families: Sequence[str] = INTEGER_BENCHMARK_FAMILIES,
    tiers: Sequence[str] = ALL_TIERS,
    per_family: int = 1,
    seed: int = 0,
    reps: int = 5,
    warmup: int = 1,
    timeout: float = 20.0,
    tokens_only: bool = False,
    tokenizer_ref: str | None = None,
    allow_download: bool = False,
    sandbox: str = "bwrap",
) -> dict[str, object]:
    """Run deterministic token and jailed-execution benchmarks across tiers."""
    if type(reps) is not int or reps <= 0:
        raise ValueError("reps must be a positive integer")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0.0
    ):
        raise ValueError("timeout must be a finite positive number")

    tokenizer_mode, count_tokens = build_token_counter(
        tokenizer_ref, allow_download=allow_download
    )
    instances = generate_benchmark_instances(
        families, per_family=per_family, seed=seed
    )

    measurements: list[TierMeasurement] = []
    for prog in instances:
        for tier in tiers:
            src = _source_for_tier(tier, prog)
            toks = count_tokens(src)
            nbytes = len(src.encode("utf-8"))
            nlines = len(src.splitlines())
            dsl_ms = prog.dsl_compile_ms if tier == "dsl" else None

            if tokens_only:
                measurements.append(
                    TierMeasurement(
                        case_id=prog.case_id,
                        family=prog.family,
                        tier=tier,
                        tokens=toks,
                        utf8_bytes=nbytes,
                        lines=nlines,
                        executed=False,
                        verified=None,
                        status=None,
                        reps=0,
                        median_ms=None,
                        min_ms=None,
                        p95_ms=None,
                        max_ms=None,
                        dsl_compile_ms=dsl_ms,
                    )
                )
                continue

            for _ in range(warmup):
                _execute_tier(tier, prog, timeout, sandbox=sandbox)

            timings: list[float] = []
            verified = True
            last_status = "ok"
            for _ in range(reps):
                t0 = time.perf_counter()
                res = _execute_tier(tier, prog, timeout, sandbox=sandbox)
                elapsed_ms = (time.perf_counter() - t0) * 1e3
                timings.append(elapsed_ms)
                last_status = res.status
                if res.status != "ok":
                    verified = False
                else:
                    check = prog.task.checker(f"Final answer: {res.stdout.strip()}")
                    if not (check.valid and check.correct):
                        verified = False

            measurements.append(
                TierMeasurement(
                    case_id=prog.case_id,
                    family=prog.family,
                    tier=tier,
                    tokens=toks,
                    utf8_bytes=nbytes,
                    lines=nlines,
                    executed=True,
                    verified=verified,
                    status=last_status,
                    reps=reps,
                    median_ms=statistics.median(timings),
                    min_ms=min(timings),
                    p95_ms=_p95(timings),
                    max_ms=max(timings),
                    dsl_compile_ms=dsl_ms,
                )
            )

    by_tier: dict[str, dict[str, object]] = {}
    python_total_tokens = sum(m.tokens for m in measurements if m.tier == "python")
    for tier in tiers:
        rows = [m for m in measurements if m.tier == tier]
        total_tokens = sum(m.tokens for m in rows)
        total_bytes = sum(m.utf8_bytes for m in rows)
        med_latencies = [m.median_ms for m in rows if m.median_ms is not None]
        verified_rows = [m for m in rows if m.verified is True]
        tier_summary: dict[str, object] = {
            "cases": len(rows),
            "total_tokens": total_tokens,
            "mean_tokens": total_tokens / len(rows) if rows else 0.0,
            "total_utf8_bytes": total_bytes,
            "token_ratio_vs_python": (
                round(total_tokens / python_total_tokens, 3)
                if python_total_tokens > 0
                else None
            ),
            "verified_cases": len(verified_rows) if not tokens_only else None,
            "median_of_medians_ms": (
                round(statistics.median(med_latencies), 3) if med_latencies else None
            ),
            "mean_of_medians_ms": (
                round(statistics.fmean(med_latencies), 3) if med_latencies else None
            ),
        }
        if tier == "dsl":
            compile_vals = [
                m.dsl_compile_ms for m in rows if m.dsl_compile_ms is not None
            ]
            tier_summary["median_dsl_compile_ms"] = (
                round(statistics.median(compile_vals), 3) if compile_vals else None
            )
        by_tier[tier] = tier_summary

    by_family: dict[str, dict[str, dict[str, object]]] = {}
    for family in families:
        fam_entry: dict[str, dict[str, object]] = {}
        for tier in tiers:
            rows = [m for m in measurements if m.family == family and m.tier == tier]
            med_latencies = [m.median_ms for m in rows if m.median_ms is not None]
            fam_entry[tier] = {
                "mean_tokens": round(
                    sum(m.tokens for m in rows) / len(rows), 2
                )
                if rows
                else 0.0,
                "median_ms": (
                    round(statistics.median(med_latencies), 3)
                    if med_latencies
                    else None
                ),
                "verified": (
                    all(m.verified is True for m in rows) if not tokens_only else None
                ),
            }
        by_family[family] = fam_entry

    return {
        "schema_version": 1,
        "tokenizer_mode": tokenizer_mode,
        "tokens_only": tokens_only,
        "seed": seed,
        "per_family": per_family,
        "reps": 0 if tokens_only else reps,
        "warmup": 0 if tokens_only else warmup,
        "families": list(families),
        "tiers": list(tiers),
        "summary_by_tier": by_tier,
        "summary_by_family": by_family,
        "measurements": [asdict(m) for m in measurements],
    }


def format_report_table(report: dict[str, object]) -> str:
    """Render a compact ASCII comparison table from a benchmark report."""
    tiers: list[str] = list(report["tiers"])  # type: ignore[arg-type]
    families: list[str] = list(report["families"])  # type: ignore[arg-type]
    by_tier: dict[str, dict[str, object]] = report["summary_by_tier"]  # type: ignore[assignment]
    by_family: dict[str, dict[str, dict[str, object]]] = report["summary_by_family"]  # type: ignore[assignment]
    tokens_only = bool(report["tokens_only"])
    mode_label = (
        "tokens-only" if tokens_only else f"jailed ({report['reps']} reps)"
    )

    lines = [
        f"Tokenizer: {report['tokenizer_mode']} | Seed: {report['seed']} "
        f"| Families: {len(families)} x {report['per_family']} "
        f"| Mode: {mode_label}",
        "",
        "=== Token Counts by Family ===",
        "family".ljust(24) + "".join(t.rjust(10) for t in tiers),
    ]
    for fam in families:
        row = fam.ljust(24)
        for t in tiers:
            val = by_family[fam][t]["mean_tokens"]
            row += f"{val:.1f}".rjust(10)
        lines.append(row)
    lines.append(
        "TOTAL TOKENS".ljust(24)
        + "".join(str(by_tier[t]["total_tokens"]).rjust(10) for t in tiers)
    )
    lines.append(
        "RATIO vs PYTHON".ljust(24)
        + "".join(
            (
                f"{by_tier[t]['token_ratio_vs_python']:.2f}x"
                if by_tier[t]["token_ratio_vs_python"] is not None
                else "n/a"
            ).rjust(10)
            for t in tiers
        )
    )

    if not tokens_only:
        lines.extend(
            [
                "",
                "=== Jailed Execution Median Latency (ms) ===",
                "family".ljust(24) + "".join(t.rjust(10) for t in tiers),
            ]
        )
        for fam in families:
            row = fam.ljust(24)
            for t in tiers:
                lat = by_family[fam][t]["median_ms"]
                ok = by_family[fam][t]["verified"]
                cell = "FAIL" if not ok else (f"{lat:.2f}" if lat is not None else "n/a")
                row += cell.rjust(10)
            lines.append(row)
        lines.append(
            "MEDIAN (ms)".ljust(24)
            + "".join(
                (
                    f"{by_tier[t]['median_of_medians_ms']:.2f}"
                    if by_tier[t]["median_of_medians_ms"] is not None
                    else "n/a"
                ).rjust(10)
                for t in tiers
            )
        )
        lines.append(
            "VERIFIED".ljust(24)
            + "".join(
                f"{by_tier[t]['verified_cases']}/{by_tier[t]['cases']}".rjust(10)
                for t in tiers
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark_tiers",
        description=(
            "Deterministic token-count and jailed-latency benchmark comparing "
            "Python, C (tcc/gcc), WAT, and R1 DSL across integer synthetic task families."
        ),
    )
    parser.add_argument(
        "--families",
        type=str,
        default="integer",
        help="Preset (`integer`, `core`, `held_out`) or comma list (default: integer)",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default="all",
        help="Comma list from `python,c_tcc,c_gcc,wat,dsl` or `all` (default: all)",
    )
    parser.add_argument(
        "--per-family",
        type=int,
        default=1,
        metavar="COUNT",
        help="Number of deterministic instances per family (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic generator seed (default: 0)",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        metavar="COUNT",
        help="Timed jailed execution repetitions per instance/tier (default: 5)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        metavar="COUNT",
        help="Untimed warmup calls per instance/tier before timing (default: 1)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-execution wall timeout in seconds (default: 20.0)",
    )
    parser.add_argument(
        "--sandbox",
        choices=("bwrap", "container"),
        default="bwrap",
        help="Sandbox backend: `bwrap` (strict default) or opt-in `container`",
    )
    parser.add_argument(
        "--tokens-only",
        action="store_true",
        help="Measure token counts and DSL->WAT compilation without executing jailed runs",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer ID/path (default: deterministic lexical counter)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow HuggingFace Hub download when --tokenizer is specified",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout output format: `table` or `json` (default: table)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional JSON destination path to save the full benchmark report",
    )
    args = parser.parse_args(argv)

    if args.allow_download and args.tokenizer is None:
        parser.error("--allow-download requires --tokenizer")
    if args.output is not None:
        if args.output.exists() and args.output.is_dir():
            raise ValueError(
                f"--output must be a file path, not a directory: {args.output}"
            )
        if not args.output.parent.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {args.output.parent}"
            )

    families = resolve_benchmark_families(args.families)
    tiers = resolve_tiers(args.tiers)
    report = run_benchmark(
        families=families,
        tiers=tiers,
        per_family=args.per_family,
        seed=args.seed,
        reps=args.reps,
        warmup=args.warmup,
        timeout=args.timeout,
        tokens_only=args.tokens_only,
        tokenizer_ref=args.tokenizer,
        allow_download=args.allow_download,
        sandbox=args.sandbox,
    )

    if args.output is not None:
        with args.output.open("w", encoding="utf-8") as dest:
            json.dump(report, dest, indent=2, allow_nan=False)
            dest.write("\n")

    if args.format == "json":
        print(json.dumps(report, allow_nan=False))
    else:
        print(format_report_table(report), end="")

    if not args.tokens_only:
        by_tier = report["summary_by_tier"]
        assert isinstance(by_tier, dict)
        for tier_stats in by_tier.values():
            if tier_stats["verified_cases"] != tier_stats["cases"]:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
