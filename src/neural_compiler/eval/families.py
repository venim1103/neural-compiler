"""Deterministic synthetic task-family generators for offline harness verification.

These parameterized generators produce synthetic unit fixtures for harness and
reporting checks; they are not accepted benchmark splits or accuracy evidence.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import compress

from .harness import (
    IntegerChecker,
    IntegerSequenceChecker,
    RationalChecker,
    Task,
)

_PRIMES_LARGE = (1000000007, 1000000009, 998244353, 1000000033)
_PRIMES_MEDIUM = (10007, 65537, 100003, 1000003)
_RECURRENCE_MODULI = (997, 1009, 10007, 65537)


def _sample_modular_exponentiation(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    modulus = rng.choice(_PRIMES_LARGE)
    base = rng.randrange(2, 500)
    exponent = rng.randrange(10**7, 10**9)
    expected = pow(base, exponent, modulus)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Compute {base} to the power {exponent}, modulo {modulus}.",
        checker=IntegerChecker(expected),
    )
    return (base, exponent, modulus), task


def _sample_binomial_coefficient(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(24, 65)
    k = rng.randrange(6, n // 2 + 1)
    expected = math.comb(n, k)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Compute the binomial coefficient C({n}, {k}).",
        checker=IntegerChecker(expected),
    )
    return (n, k), task


def _sample_linear_congruence(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    modulus = rng.choice(_PRIMES_MEDIUM)
    multiplier = rng.randrange(2, modulus - 1)
    remainder = rng.randrange(1, modulus)
    expected = (remainder * pow(multiplier, -1, modulus)) % modulus
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Find the unique integer x in 0 <= x < {modulus} "
            f"such that ({multiplier} * x) mod {modulus} = {remainder}."
        ),
        checker=IntegerChecker(expected),
    )
    return (multiplier, remainder, modulus), task


def _sample_harmonic_partial_sum(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    start = rng.randrange(1, 12)
    length = rng.randrange(4, 14)
    end = start + length - 1
    expected = sum((Fraction(1, k) for k in range(start, end + 1)), Fraction(0))
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Compute the exact fraction sum(1/k for k from {start} to {end}) "
            "as <numerator>/<denominator>."
        ),
        checker=RationalChecker(expected),
        answer_format="<numerator>/<denominator>",
    )
    return (start, end), task


def _sample_recurrence_prefix(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    modulus = rng.choice(_RECURRENCE_MODULI)
    x0 = rng.randrange(1, modulus)
    a = rng.randrange(2, 500)
    c = rng.randrange(1, 500)
    length = rng.randrange(5, 9)
    terms = [x0]
    for _ in range(length - 1):
        terms.append((a * terms[-1] + c) % modulus)
    expected = tuple(terms)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Let x_0 = {x0} and x_(t+1) = ({a} * x_t + {c}) mod {modulus}. "
            f"List the first {length} terms x_0 through x_{length - 1} separated by commas."
        ),
        checker=IntegerSequenceChecker(expected),
        answer_format="<n1>, <n2>, ...",
    )
    return (x0, a, c, modulus, length), task


def _sample_gcd_lcm_pair(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    common = rng.randrange(12, 500)
    left_factor = rng.randrange(101, 4000)
    right_factor = rng.randrange(101, 4000)
    a = common * left_factor
    b = common * right_factor
    expected = math.lcm(a, b)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Compute the least common multiple lcm({a}, {b}).",
        checker=IntegerChecker(expected),
    )
    return (a, b), task


def _fib_mod(n: int, modulus: int) -> int:
    def pair(k: int) -> tuple[int, int]:
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = (a * ((2 * b - a) % modulus)) % modulus
        d = (a * a + b * b) % modulus
        if k & 1:
            return d, (c + d) % modulus
        return c, d

    return pair(n)[0]


def _sample_fibonacci_mod(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    modulus = rng.choice(_PRIMES_LARGE)
    index = rng.randrange(10**6, 10**8)
    expected = _fib_mod(index, modulus)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"With F_0 = 0, F_1 = 1, and F_(k+2) = F_(k+1) + F_k, "
            f"compute F_{index} modulo {modulus}."
        ),
        checker=IntegerChecker(expected),
    )
    return (index, modulus), task


def _sample_polynomial_eval_mod(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    modulus = rng.choice(_PRIMES_LARGE)
    degree = rng.randrange(4, 8)
    coeffs = tuple(rng.randrange(1, 5000) for _ in range(degree + 1))
    x = rng.randrange(100, 10000)
    acc = 0
    for coeff in reversed(coeffs):
        acc = (acc * x + coeff) % modulus
    terms = " + ".join(
        f"{coeff}*x^{power}" if power > 0 else str(coeff)
        for power, coeff in enumerate(coeffs)
    )
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Evaluate P(x) = {terms} at x = {x}, modulo {modulus}.",
        checker=IntegerChecker(acc),
    )
    return (*coeffs, x, modulus), task


def _divisor_sum(n: int) -> int:
    total = 0
    limit = math.isqrt(n)
    for d in range(1, limit + 1):
        if n % d == 0:
            total += d
            other = n // d
            if other != d:
                total += other
    return total


def _sample_divisor_sum(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(100_000, 2_000_000)
    expected = _divisor_sum(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Compute the sum of all positive divisors of {n}.",
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _sample_continued_fraction(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    length = rng.randrange(4, 7)
    terms = (rng.randrange(1, 15),) + tuple(
        rng.randrange(1, 12) for _ in range(length - 1)
    )
    value = Fraction(terms[-1], 1)
    for term in reversed(terms[:-1]):
        value = Fraction(term, 1) + Fraction(1, value)
    formatted = ", ".join(str(term) for term in terms)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Evaluate the finite continued fraction [{formatted}] "
            "as a simplified fraction <numerator>/<denominator>."
        ),
        checker=RationalChecker(value),
        answer_format="<numerator>/<denominator>",
    )
    return terms, task


def _prime_sum_sieve(n: int) -> int:
    """Exact sum of all primes <= n using an odd-only bytearray slice sieve."""
    if n < 2:
        return 0
    if n == 2:
        return 2
    size = (n - 1) // 2
    sieve = bytearray(b"\x01") * size
    limit = math.isqrt(n)
    for i in range((limit - 3) // 2 + 1):
        if sieve[i]:
            p = 2 * i + 3
            start = (p * p - 3) // 2
            sieve[start::p] = bytearray(((size - 1 - start) // p) + 1)
    return 2 + sum(compress(range(3, n + 1, 2), sieve))


def _sample_prime_sum_sieve(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(2_000_000, 5_000_001)
    expected = _prime_sum_sieve(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=f"Compute the sum of all prime numbers less than or equal to {n}.",
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _totient_sum(n: int) -> int:
    """Exact sum_{k=1}^n phi(k) via sublinear Dirichlet hyperbola recursion."""
    cache: dict[int, int] = {0: 0, 1: 1}

    def _solve(m: int) -> int:
        cached = cache.get(m)
        if cached is not None:
            return cached
        total = m * (m + 1) // 2
        d = 2
        while d <= m:
            q = m // d
            r = m // q
            total -= (r - d + 1) * _solve(q)
            d = r + 1
        cache[m] = total
        return total

    return _solve(n)


def _sample_totient_sum(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(1_000_000, 3_000_001)
    expected = _totient_sum(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Compute the sum of Euler's totient function sum_(k=1..{n}) phi(k)."
        ),
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _divisor_sum_prefix_mod(n: int, modulus: int) -> int:
    """Exact (sum_{k=1}^n sigma(k)) mod modulus via O(sqrt(n)) quotient grouping."""
    total = 0
    left = 1
    while left <= n:
        q = n // left
        right = n // q
        range_sum = (left + right) * (right - left + 1) // 2
        total = (total + (q % modulus) * (range_sum % modulus)) % modulus
        left = right + 1
    return total


def _sample_divisor_sum_prefix(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(5_000_000, 20_000_001)
    modulus = rng.choice(_PRIMES_LARGE[:3])
    expected = _divisor_sum_prefix_mod(n, modulus)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"With sigma(k) denoting the sum of all positive divisors of k, "
            f"compute sum_(k=1..{n}) sigma(k) modulo {modulus}."
        ),
        checker=IntegerChecker(expected),
    )
    return (n, modulus), task


def _mobius_sum(n: int) -> int:
    """Exact Mertens function sum_{k=1}^n mu(k) via linear sieve + Dirichlet hyperbola."""
    if n <= 0:
        return 0
    if n == 1:
        return 1
    limit = min(n, max(4096, int(round(n ** (2.0 / 3.0)))))
    mu = [0] * (limit + 1)
    is_comp = bytearray(limit + 1)
    primes: list[int] = []
    mu[1] = 1
    for i in range(2, limit + 1):
        if not is_comp[i]:
            primes.append(i)
            mu[i] = -1
        for p in primes:
            ip = i * p
            if ip > limit:
                break
            is_comp[ip] = 1
            if i % p == 0:
                mu[ip] = 0
                break
            mu[ip] = -mu[i]
    prefix = [0] * (limit + 1)
    running = 0
    for i in range(1, limit + 1):
        running += mu[i]
        prefix[i] = running
    if n <= limit:
        return prefix[n]

    cache: dict[int, int] = {}

    def _solve(m: int) -> int:
        if m <= limit:
            return prefix[m]
        cached = cache.get(m)
        if cached is not None:
            return cached
        total = 1
        d = 2
        while d <= m:
            q = m // d
            r = m // q
            total -= (r - d + 1) * _solve(q)
            d = r + 1
        cache[m] = total
        return total

    return _solve(n)


def _sample_mobius_sum(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(1_000_000, 3_000_001)
    expected = _mobius_sum(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"With mu(k) denoting the Mobius function, compute the Mertens sum "
            f"sum_(k=1..{n}) mu(k)."
        ),
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _divisor_count_prefix(n: int) -> int:
    """Exact sum_{k=1}^n d(k) via Dirichlet hyperbola identity."""
    if n <= 0:
        return 0
    s = math.isqrt(n)
    return 2 * sum(n // k for k in range(1, s + 1)) - s * s


def _sample_divisor_count_prefix(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(5_000_000, 20_000_001)
    expected = _divisor_count_prefix(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"With d(k) denoting the number of positive divisors of k, "
            f"compute sum_(k=1..{n}) d(k)."
        ),
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _prime_factor_count_sum(n: int) -> int:
    """Exact sum_{k=2}^n omega(k) = sum_{p <= n} floor(n / p) via odd bytearray sieve."""
    if n < 2:
        return 0
    if n == 2:
        return 1
    size = (n - 1) // 2
    sieve = bytearray(b"\x01") * size
    limit = math.isqrt(n)
    for i in range((limit - 3) // 2 + 1):
        if sieve[i]:
            p = 2 * i + 3
            start = (p * p - 3) // 2
            sieve[start::p] = bytearray(((size - 1 - start) // p) + 1)
    return (n // 2) + sum(n // p for p in compress(range(3, n + 1, 2), sieve))


def _sample_prime_factor_count_sum(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(2_000_000, 6_000_001)
    expected = _prime_factor_count_sum(n)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"With omega(k) denoting the number of distinct prime factors of k, "
            f"compute sum_(k=2..{n}) omega(k)."
        ),
        checker=IntegerChecker(expected),
    )
    return (n,), task


def _tribonacci_mod(n: int, a: int, b: int, c: int, modulus: int) -> int:
    """Exact T_n mod modulus for T_0=0, T_1=1, T_2=1, T_(k+3)=a*T_(k+2)+b*T_(k+1)+c*T_k."""
    if n <= 0:
        return 0
    if n <= 2:
        return 1 % modulus

    def _mat_mul(
        left: list[list[int]], right: list[list[int]]
    ) -> list[list[int]]:
        return [
            [
                (
                    left[row][0] * right[0][col]
                    + left[row][1] * right[1][col]
                    + left[row][2] * right[2][col]
                )
                % modulus
                for col in range(3)
            ]
            for row in range(3)
        ]

    base = [
        [a % modulus, b % modulus, c % modulus],
        [1, 0, 0],
        [0, 1, 0],
    ]
    result = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]
    exp = n - 2
    while exp > 0:
        if exp & 1:
            result = _mat_mul(result, base)
        exp >>= 1
        if exp > 0:
            base = _mat_mul(base, base)
    return (result[0][0] + result[0][1]) % modulus


def _sample_tribonacci_mod(
    rng: random.Random, case_id: str, family: str
) -> tuple[tuple[int, ...], Task]:
    n = rng.randrange(10_000_000, 50_000_001)
    a = rng.randrange(1, 7)
    b = rng.randrange(1, 7)
    c = rng.randrange(1, 7)
    modulus = rng.choice(_PRIMES_LARGE[:3])
    expected = _tribonacci_mod(n, a, b, c, modulus)
    task = Task(
        case_id=case_id,
        family=family,
        prompt=(
            f"Let T_0 = 0, T_1 = 1, T_2 = 1, and "
            f"T_(k+3) = ({a} * T_(k+2) + {b} * T_(k+1) + {c} * T_k) mod {modulus}. "
            f"Compute T_{n}."
        ),
        checker=IntegerChecker(expected),
    )
    return (n, a, b, c, modulus), task


_CORE_GENERATORS: dict[
    str, Callable[[random.Random, str, str], tuple[tuple[int, ...], Task]]
] = {
    "modular_exponentiation": _sample_modular_exponentiation,
    "binomial_coefficient": _sample_binomial_coefficient,
    "linear_congruence": _sample_linear_congruence,
    "harmonic_partial_sum": _sample_harmonic_partial_sum,
    "recurrence_prefix": _sample_recurrence_prefix,
}

_HELD_OUT_GENERATORS: dict[
    str, Callable[[random.Random, str, str], tuple[tuple[int, ...], Task]]
] = {
    "gcd_lcm_pair": _sample_gcd_lcm_pair,
    "fibonacci_mod": _sample_fibonacci_mod,
    "polynomial_eval_mod": _sample_polynomial_eval_mod,
    "divisor_sum": _sample_divisor_sum,
    "continued_fraction": _sample_continued_fraction,
}

_COMPUTE_BOUND_GENERATORS: dict[
    str, Callable[[random.Random, str, str], tuple[tuple[int, ...], Task]]
] = {
    "prime_sum_sieve": _sample_prime_sum_sieve,
    "totient_sum": _sample_totient_sum,
    "divisor_sum_prefix": _sample_divisor_sum_prefix,
}

_COMPUTE_BOUND_EXTRA_DEV_GENERATORS: dict[
    str, Callable[[random.Random, str, str], tuple[tuple[int, ...], Task]]
] = {
    "mobius_sum": _sample_mobius_sum,
    "divisor_count_prefix": _sample_divisor_count_prefix,
    "prime_factor_count_sum": _sample_prime_factor_count_sum,
    "tribonacci_mod": _sample_tribonacci_mod,
}

_GENERATORS: dict[
    str, Callable[[random.Random, str, str], tuple[tuple[int, ...], Task]]
] = {
    **_CORE_GENERATORS,
    **_HELD_OUT_GENERATORS,
    **_COMPUTE_BOUND_GENERATORS,
    **_COMPUTE_BOUND_EXTRA_DEV_GENERATORS,
}

SYNTHETIC_FAMILIES: tuple[str, ...] = tuple(_CORE_GENERATORS)
HELD_OUT_FAMILIES: tuple[str, ...] = tuple(_HELD_OUT_GENERATORS)
COMPUTE_BOUND_FAMILIES: tuple[str, ...] = tuple(_COMPUTE_BOUND_GENERATORS)
COMPUTE_BOUND_DEV_FAMILIES: tuple[str, ...] = (
    "prime_sum_sieve",
    "divisor_sum_prefix",
    "mobius_sum",
    "divisor_count_prefix",
    "prime_factor_count_sum",
    "tribonacci_mod",
)
ALL_SYNTHETIC_FAMILIES: tuple[str, ...] = SYNTHETIC_FAMILIES + HELD_OUT_FAMILIES


def resolve_family_selection(selection: str) -> tuple[str, ...]:
    """Resolve a preset (`core`, `held_out`, `compute_bound`, `compute_bound_dev`, `all`) or comma-separated mix of presets and family names."""
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError("Family selection must be a nonempty string")
    token = selection.strip()
    presets = {
        "core": SYNTHETIC_FAMILIES,
        "held_out": HELD_OUT_FAMILIES,
        "compute_bound": COMPUTE_BOUND_FAMILIES,
        "compute_bound_dev": COMPUTE_BOUND_DEV_FAMILIES,
        "all": ALL_SYNTHETIC_FAMILIES,
    }
    if token in presets:
        return presets[token]
    raw_parts = tuple(part.strip() for part in token.split(","))
    if any(not part for part in raw_parts):
        raise ValueError("Family selection must not contain empty entries")
    if len(set(raw_parts)) != len(raw_parts):
        raise ValueError("Family selection must not contain duplicate families")
    expanded: list[str] = []
    unknown: list[str] = []
    for part in raw_parts:
        if part in presets:
            expanded.extend(presets[part])
        elif part in _GENERATORS:
            expanded.append(part)
        else:
            unknown.append(part)
    if unknown:
        raise ValueError(f"Unknown synthetic task family: {', '.join(unknown)}")
    if len(set(expanded)) != len(expanded):
        raise ValueError("Family selection must not contain duplicate families")
    return tuple(expanded)


def generate_family_tasks(family: str, count: int, seed: int = 0) -> tuple[Task, ...]:
    """Generate `count` distinct, deterministic tasks for one synthetic family."""
    if family not in _GENERATORS:
        raise ValueError(f"Unknown synthetic task family: {family}")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    sampler = _GENERATORS[family]
    seen: set[tuple[int, ...]] = set()
    tasks: list[Task] = []
    max_attempts = count * 25
    attempts = 0
    while len(tasks) < count:
        if attempts >= max_attempts:
            raise ValueError(
                f"Cannot sample {count} distinct tasks for family {family!r}"
            )
        attempts += 1
        case_id = f"{family}-s{seed}-{len(tasks)}"
        params, task = sampler(rng, case_id, family)
        if params in seen:
            continue
        seen.add(params)
        tasks.append(task)
    return tuple(tasks)


def generate_matched_suite(
    families: Sequence[str] | None = None,
    per_family: int = 3,
    seed: int = 0,
) -> tuple[Task, ...]:
    """Generate a balanced deterministic suite across multiple synthetic families."""
    selected = SYNTHETIC_FAMILIES if families is None else tuple(families)
    if not selected:
        raise ValueError("families must not be empty")
    if len(set(selected)) != len(selected):
        raise ValueError("families must be unique")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    suite: list[Task] = []
    for index, family in enumerate(selected):
        suite.extend(
            generate_family_tasks(family, per_family, seed=seed + index * 1009)
        )
    return tuple(suite)
