"""Admissibility, Hardy-Littlewood singular series, and empirical prime k-tuple counting."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np
from scipy import integrate


def primes_up_to(limit: int) -> np.ndarray:
    """Return a sorted 1D numpy array of all primes <= limit."""
    if limit < 2:
        return np.empty(0, dtype=np.int64)
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    root = int(math.isqrt(limit))
    for p in range(2, root + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = False
    return np.flatnonzero(sieve)


def prime_mask_up_to(limit: int) -> np.ndarray:
    """Return a boolean mask where mask[n] is True iff n is prime, for 0 <= n <= limit."""
    if limit < 0:
        return np.empty(0, dtype=bool)
    mask = np.ones(limit + 1, dtype=bool)
    mask[: min(2, limit + 1)] = False
    root = int(math.isqrt(limit))
    for p in range(2, root + 1):
        if mask[p]:
            mask[p * p : limit + 1 : p] = False
    return mask


def is_admissible(h_tuple: Sequence[int]) -> tuple[bool, list[int]]:
    """Check whether a k-tuple H = {h_1, ..., h_k} is admissible.

    A tuple is admissible iff for every prime p, the set {h mod p : h in H}
    does not cover all p residue classes. Only primes p <= |H| can block admissibility.
    """
    unique_h = sorted(set(int(h) for h in h_tuple))
    k = len(unique_h)
    if k == 0:
        return False, []
    blocking: list[int] = []
    for p in primes_up_to(k):
        p_int = int(p)
        residues = {h % p_int for h in unique_h}
        if len(residues) == p_int:
            blocking.append(p_int)
    return len(blocking) == 0, blocking


def singular_series(h_tuple: Sequence[int], prime_bound: int = 100_000) -> float:
    """Compute the First Hardy-Littlewood singular series S(H).

    S(H) = prod_p (1 - nu_H(p) / p) / (1 - 1 / p)^k
    where nu_H(p) = |{h mod p : h in H}|.
    Returns 0.0 if H is inadmissible.
    """
    unique_h = sorted(set(int(h) for h in h_tuple))
    k = len(unique_h)
    if k == 0:
        return 0.0
    admissible, _ = is_admissible(unique_h)
    if not admissible:
        return 0.0

    # Above max_diff, all h_i are distinct mod p, so nu_H(p) == k.
    max_diff = unique_h[-1] - unique_h[0] if k > 1 else 0
    primes = primes_up_to(max(prime_bound, max_diff + 10, k + 10))

    log_prod = 0.0
    for p in primes:
        p_int = int(p)
        if p_int <= max_diff:
            nu = len({h % p_int for h in unique_h})
        else:
            nu = k
        if nu == p_int:
            return 0.0
        log_prod += math.log1p(-nu / p_int) - k * math.log1p(-1.0 / p_int)
    return math.exp(log_prod)


def hl1_li_prediction(h_tuple: Sequence[int], x: int, s_val: float | None = None) -> float:
    """Compute the logarithmic-integral HL1 prediction: S(H) * int_2^x dt / (log t)^k."""
    unique_h = sorted(set(int(h) for h in h_tuple))
    k = len(unique_h)
    if k == 0 or x < 2:
        return 0.0
    if s_val is None:
        s_val = singular_series(unique_h)
    if s_val == 0.0:
        return 0.0
    val, _ = integrate.quad(lambda t: 1.0 / (math.log(t) ** k), 2.0, float(x), limit=200)
    return s_val * val


def hl1_leading_prediction(h_tuple: Sequence[int], x: int, s_val: float | None = None) -> float:
    """Compute the leading-order HL1 prediction: S(H) * x / (log x)^k."""
    unique_h = sorted(set(int(h) for h in h_tuple))
    k = len(unique_h)
    if k == 0 or x < 3:
        return 0.0
    if s_val is None:
        s_val = singular_series(unique_h)
    return s_val * x / (math.log(x) ** k)


def count_prime_tuples(h_tuple: Sequence[int], x: int) -> int:
    """Count integers n with 1 <= n <= x such that n + h is prime for all h in h_tuple."""
    unique_h = sorted(set(int(h) for h in h_tuple))
    if not unique_h or x < 1:
        return 0
    min_h = unique_h[0]
    max_h = unique_h[-1]
    n_start = max(1, 2 - min_h)
    if n_start > x:
        return 0

    mask = prime_mask_up_to(x + max_h)
    length = x - n_start + 1
    combined = np.ones(length, dtype=bool)
    for h in unique_h:
        combined &= mask[n_start + h : n_start + h + length]
    return int(np.count_nonzero(combined))


@dataclass
class TupleAnalysis:
    h_tuple: list[int]
    k: int
    diameter: int
    admissible: bool
    blocking_primes: list[int]
    singular_series: float
    x: int
    empirical_count: int
    li_prediction: float
    leading_prediction: float
    empirical_to_li_ratio: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_tuple(
    h_tuple: Sequence[int], x: int = 1_000_000, prime_bound: int = 100_000
) -> TupleAnalysis:
    """Run full admissibility, singular series, and empirical HL1 comparison for a k-tuple."""
    unique_h = sorted(set(int(h) for h in h_tuple))
    k = len(unique_h)
    diameter = (unique_h[-1] - unique_h[0]) if k > 0 else 0
    admissible, blocking = is_admissible(unique_h)
    s_val = singular_series(unique_h, prime_bound=prime_bound) if admissible else 0.0
    emp = count_prime_tuples(unique_h, x)
    li_pred = hl1_li_prediction(unique_h, x, s_val=s_val) if admissible else 0.0
    lead_pred = hl1_leading_prediction(unique_h, x, s_val=s_val) if admissible else 0.0
    ratio = (emp / li_pred) if li_pred > 0 else None
    return TupleAnalysis(
        h_tuple=unique_h,
        k=k,
        diameter=diameter,
        admissible=admissible,
        blocking_primes=blocking,
        singular_series=s_val,
        x=x,
        empirical_count=emp,
        li_prediction=li_pred,
        leading_prediction=lead_pred,
        empirical_to_li_ratio=ratio,
    )
