"""Phase 13 Workstream 2: Rigorous Pair-Penalty & Short-Subcluster Sieve Engine.

Implements the Polymath8b (§6–§7, Theorem 23 / Theorem 26) and Kapila (2610.00419v2)
pair-penalty / short-subcluster sieve mechanism that bypasses the standard-simplex
full-tuple 20,232 barrier for H_2 = liminf_{n -> infty} (p_{n+2} - p_n):

1. **Long-Pair Indicator Lemma (`verify_long_pair_lemma_z3` & exhaustive check)**:
   For any sorted tuple H = (h_1 < ... < h_k), target diameter D >= 0, and subset
   P subset {1, ..., k} containing NO 3 elements within diameter D (no i < j < l in P
   with h_l - h_i <= D), the set of long pairs
       E_D(P) = {(i, j) in P x P : i < j and h_j - h_i > D}
   satisfies:
       |E_D(P)| >= max(0, |P| - 2)   (and in fact |E_D(P)| >= C(max(1, |P|-1), 2)),
   so |P| - 2 - |E_D(P)| <= 0.
   Contrapositively, if a nonnegative-weight sieve certifies
       sum_n w_n ( sum_i 1_P(n + h_i) - 2 - sum_{(i,j) in E_D(H)} 1_P(n + h_i) 1_P(n + h_j) ) > 0
   for arbitrarily large x, then infinitely many translates contain 3 primes within
   diameter <= D, proving H_2 <= D.

2. **Rigorous Two-Variable Pair-Penalty Upper Bound (`certify_pair_penalty_bound_iv`)**:
   Under the Maynard-Tao / Polymath8b W-trick (w = log log log x) with sieve level
   R = x^{alpha/2 - delta} (where 0 < alpha <= theta and alpha*(1 + eps) < 1; eps = 0
   for the standard simplex, eps > 0 for the Polymath8b Theorem 26(i) enlarged simplex):
     - Single-prime sum:
           (sum_{m=1}^k S_2^{(m)}) / S_1 = (1 + o(1)) * (alpha / 2) * M_k(F).
     - Two-prime pair upper bound (2D Selberg upper-bound sieve of level
       Q_2 = x^{(1 - alpha*(1+eps))/2 - delta}, so R^{2*(1+eps)} * Q_2^2 < x^{1 - eps'}
       requires NO extra distribution hypothesis beyond elementary divisor counting):
           S_3^{(i, j)} / S_1 <= (1 + o(1)) * C_pair(alpha, eps) * (K_k(F) / I_k(F)),
       where
           C_pair(alpha, eps) = 2 * alpha^2 / (1 - alpha * (1 + eps))^2.
       Note: Because the W-trick already fixes v_0 (mod W) coprime to all p <= w, and
       every prime p | (h_j - h_i) divides W for large x, the W-tricked pair bound is
       uniform across all (i, j) with weight 1. We ALSO compute the exact un-W-tricked
       singular-series pair-factor sum
           sum_{(i,j) in E_D(H)} prod_{p | (h_j - h_i), p > 2} (p - 1) / (p - 2) >= |E_D(H)|
       as an even more conservative diagnostic.
     - For a separable product trial F(t) = (prod_{i=1}^k g(t_i)) * 1_{sum t_i <= 1} with
       g(t) = exp(-B_1 * t) * (1 + A_1 * t)^{-beta_1} on [0, T]:
           K_k(F) / I_k(F) <= (gamma_1^4 / gamma_2^2) * P(S_{k-2} <= 1) / P(S_k <= 1),
       certified 100% rigorously in outward-rounded `mpmath.iv` using exact closed-form
       power integrals, linear-secant/midpoint-tangent exponential enclosures, and
       Shevtsova's (2011) proven Berry-Esseen constant C_BE = 0.4748.

3. **Exact Pair-Penalty Tradeoff Sweeper (`sweep_pair_penalty_h2`)**:
   Given (k, H, theta, M_k_lo, K_over_I_hi, epsilon), optimizes the sieve level alpha
   in (4 / M_k_lo, min(theta, 1/(1+eps))), computes the certified absorbable long-pair
   budget N_max in outward-rounded `mpmath.iv`, and finds the sharpest certified
   H_2 <= D* (both W-tricked and singular-series-weighted).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import mpmath
import numpy as np
import z3
from mpmath import iv

from hl1_harness.denom_tight_h2 import (
    SHEVTSOVA_C_BE_FRAC,
    DenomTightCertResult,
    DenomTightLayerCakeSieve,
    _precompute_power_moments_iv,
    _tilted_moments_iv,
    norm_cdf_iv,
)
from hl1_harness.interval_certifier import _exact_to_iv
from hl1_harness.multipole_interval_sieve import _iv_endpoint_str
from hl1_harness.piecewise_h2_pusher import _build_hybrid_grid_fractions, _to_fraction
from hl1_harness.tuple_records import scan_prime_window_tuple


# ---------------------------------------------------------------------------
# 1. Long-Pair Indicator Lemma Verifier (Z3 + Exhaustive)
# ---------------------------------------------------------------------------


@dataclass
class LongPairLemmaResult:
    """Verification outcome for the Long-Pair Indicator Lemma."""

    z3_verified_ks: list[int]
    z3_quadratic_verified_ks: list[int]
    exhaustive_max_k: int
    exhaustive_cases_checked: int
    all_passed: bool
    elapsed_seconds: float
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_long_pair_lemma_z3(
    k_values: Sequence[int] = (3, 4, 5, 6, 7, 8, 9, 10),
    *,
    verify_quadratic: bool = True,
    exhaustive_max_k: int = 6,
) -> LongPairLemmaResult:
    """Verify the Long-Pair Indicator Lemma via Z3 SMT and exhaustive small-k checks.

    Theorem verified for each k in `k_values`:
      For any strictly increasing integer tuple h_0 < h_1 < ... < h_{k-1}, any integer
      D >= 0, and any subset P subset {0, ..., k-1} containing no triple i < j < l
      with h_l - h_i <= D:
        1. Linear form:    |E_D(P)| >= max(0, |P| - 2), i.e., |P| - 2 - |E_D(P)| <= 0.
        2. Quadratic form: 2 * |E_D(P)| >= (|P| - 1) * (|P| - 2) whenever |P| >= 2.
    """
    t0 = time.perf_counter()
    z3_ok: list[int] = []
    z3_quad_ok: list[int] = []
    diags: list[str] = []
    all_passed = True

    for k in k_values:
        if k < 3:
            raise ValueError("k must be >= 3 for the 3-prime long-pair lemma.")

        # Linear lemma check: prove negation is UNSAT
        s = z3.Solver()
        h = [z3.Int(f"h_{i}") for i in range(k)]
        p = [z3.Bool(f"p_{i}") for i in range(k)]
        D = z3.Int("D")
        s.add(D >= 0)
        for i in range(k - 1):
            s.add(h[i] < h[i + 1])

        # Hypothesis: no 3 selected elements within diameter D
        for i in range(k):
            for j in range(i + 1, k):
                for l in range(j + 1, k):
                    s.add(z3.Implies(z3.And(p[i], p[j], p[l]), h[l] - h[i] > D))

        card_p = z3.Sum([z3.If(p[i], 1, 0) for i in range(k)])
        long_pairs = z3.Sum(
            [
                z3.If(z3.And(p[i], p[j], h[j] - h[i] > D), 1, 0)
                for i in range(k)
                for j in range(i + 1, k)
            ]
        )

        # Check linear inequality: |P| - 2 - |E_D(P)| <= 0  <=>  negation (> 0) is UNSAT
        s.push()
        s.add(card_p - 2 - long_pairs > 0)
        res_lin = s.check()
        s.pop()
        if res_lin == z3.unsat:
            z3_ok.append(k)
        else:
            all_passed = False
            diags.append(f"Z3 linear lemma FAILED at k={k}: {res_lin}")

        if verify_quadratic:
            s.push()
            s.add(card_p >= 2)
            s.add(2 * long_pairs < (card_p - 1) * (card_p - 2))
            res_quad = s.check()
            s.pop()
            if res_quad == z3.unsat:
                z3_quad_ok.append(k)
            else:
                all_passed = False
                diags.append(f"Z3 quadratic lemma FAILED at k={k}: {res_quad}")

    # Exhaustive combinatorial verification on small k <= exhaustive_max_k:
    # A pair-threshold relation E_D on sorted h_0 < ... < h_{k-1} is uniquely determined
    # by the non-decreasing map f(i) = min {j > i : h_j - h_i > D} (or k if none).
    # We enumerate ALL non-decreasing functions f: {0..k-1} -> {0..k} with f(i) > i,
    # and ALL 2^k subsets P subset {0..k-1}.
    cases_checked = 0
    for k in range(3, exhaustive_max_k + 1):
        # Generate all monotone threshold maps f(0) <= f(1) <= ... <= f(k-1) with i < f(i) <= k
        def _gen_maps(idx: int, prev_val: int) -> list[tuple[int, ...]]:
            if idx == k:
                return [()]
            lo = max(idx + 1, prev_val)
            out: list[tuple[int, ...]] = []
            for v in range(lo, k + 1):
                for rest in _gen_maps(idx + 1, v):
                    out.append((v,) + rest)
            return out

        maps = _gen_maps(0, 1)
        all_subsets = [
            [i for i in range(k) if (mask >> i) & 1] for mask in range(1 << k)
        ]
        for f_map in maps:
            for P in all_subsets:
                cases_checked += 1
                r = len(P)
                # Check if P has any 3 elements within diameter D:
                # since H is sorted, that holds iff some P[a+2] < f_map[P[a]].
                has_triple = any(P[a + 2] < f_map[P[a]] for a in range(r - 2))
                if has_triple:
                    continue
                e_cnt = sum(
                    1
                    for a in range(r)
                    for b in range(a + 1, r)
                    if P[b] >= f_map[P[a]]
                )
                if r - 2 - e_cnt > 0:
                    all_passed = False
                    diags.append(
                        f"Exhaustive linear failure at k={k}, f={f_map}, P={P}, |E|={e_cnt}"
                    )
                if r >= 2 and 2 * e_cnt < (r - 1) * (r - 2):
                    all_passed = False
                    diags.append(
                        f"Exhaustive quadratic failure at k={k}, f={f_map}, P={P}, |E|={e_cnt}"
                    )

    elapsed = time.perf_counter() - t0
    diags.append(
        f"Z3 verified linear lemma UNSAT for k={z3_ok}; "
        f"quadratic lemma UNSAT for k={z3_quad_ok}; "
        f"exhaustive checked {cases_checked} (map, subset) cases up to k={exhaustive_max_k} "
        f"in {elapsed:.3f}s."
    )
    return LongPairLemmaResult(
        z3_verified_ks=z3_ok,
        z3_quadratic_verified_ks=z3_quad_ok,
        exhaustive_max_k=exhaustive_max_k,
        exhaustive_cases_checked=cases_checked,
        all_passed=all_passed,
        elapsed_seconds=elapsed,
        diagnostics=diags,
    )


# ---------------------------------------------------------------------------
# 2. Exact Long-Pair Counter & Singular-Series Pair-Factor Calculator
# ---------------------------------------------------------------------------


@lru_cache(maxsize=65536)
def singular_series_pair_factor(d: int) -> float:
    """Exact Hardy-Littlewood pair singular-series local factor:
        f(d) = prod_{p | d, p > 2} (p - 1) / (p - 2)
    for any positive integer d. Always >= 1.0 (equals 1.0 iff d is a power of 2).
    """
    if d <= 0:
        raise ValueError("d must be positive.")
    n = d
    while (n & 1) == 0:
        n >>= 1
    prod = 1.0
    p = 3
    while p * p <= n:
        if n % p == 0:
            prod *= (p - 1.0) / (p - 2.0)
            while n % p == 0:
                n //= p
        p += 2
    if n > 1:
        prod *= (n - 1.0) / (n - 2.0)
    return prod


def count_long_pairs(H: Sequence[int], D: int) -> int:
    """Exact O(k) two-pointer count of long pairs |E_D(H)| = |{(i, j) : i < j, H[j] - H[i] > D}|.

    Assumes H is sorted in strictly increasing order.
    """
    k = len(H)
    if k < 2:
        return 0
    if D >= H[-1] - H[0]:
        return 0
    total = 0
    j = 0
    for i in range(k):
        limit = H[i] + D
        while j < k and H[j] <= limit:
            j += 1
        if j >= k:
            break
        total += k - j
    return total


@dataclass
class LongPairStats:
    """Exact long-pair statistics for a sorted tuple H at target diameter D."""

    k: int
    diameter: int
    D: int
    diameter_saved: int
    long_pair_count: int
    singular_series_pair_sum: float
    max_pair_factor: float
    avg_pair_factor: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_long_pair_stats(H: Sequence[int], D: int) -> LongPairStats:
    """Compute exact |E_D(H)| and exact singular-series pair-factor sum on H at diameter D.

    For sorted H = (h_0 < ... < h_{k-1}):
      - long_pair_count = |{(i, j) : i < j, h_j - h_i > D}|
      - singular_series_pair_sum = sum_{(i, j) in E_D(H)} prod_{p | (h_j - h_i), p > 2} (p - 1)/(p - 2)
    """
    k = len(H)
    if k < 2:
        raise ValueError("H must have at least 2 elements.")
    diam = int(H[-1] - H[0])
    if D >= diam:
        return LongPairStats(
            k=k,
            diameter=diam,
            D=int(D),
            diameter_saved=max(0, diam - int(D)),
            long_pair_count=0,
            singular_series_pair_sum=0.0,
            max_pair_factor=1.0,
            avg_pair_factor=1.0,
        )

    cnt = 0
    ss_sum = 0.0
    max_fac = 1.0
    j_start = 0
    for i in range(k):
        hi = int(H[i])
        limit = hi + D
        while j_start < k and H[j_start] <= limit:
            j_start += 1
        if j_start >= k:
            break
        for j in range(j_start, k):
            d = int(H[j]) - hi
            fac = singular_series_pair_factor(d)
            cnt += 1
            ss_sum += fac
            if fac > max_fac:
                max_fac = fac

    return LongPairStats(
        k=k,
        diameter=diam,
        D=int(D),
        diameter_saved=diam - int(D),
        long_pair_count=cnt,
        singular_series_pair_sum=ss_sum,
        max_pair_factor=max_fac,
        avg_pair_factor=(ss_sum / cnt) if cnt > 0 else 1.0,
    )


def sweep_long_pairs_on_tuple(H: Sequence[int], D_values: Sequence[int]) -> list[LongPairStats]:
    """Compute exact LongPairStats across a sequence of target diameters D."""
    return [compute_long_pair_stats(H, int(D)) for D in D_values]


def load_tuple_3409(
    path: str | Path = "results/classical-bv-30634/tuple-3409.txt",
) -> list[int]:
    """Load the verified admissible 3,409-tuple (diameter 30,634)."""
    p = Path(path)
    vals = [int(tok) for tok in p.read_text(encoding="utf-8").split()]
    if len(vals) != 3409:
        raise ValueError(f"Expected 3409 offsets in {p}, got {len(vals)}")
    return vals


def best_subtuple_from_base(H: Sequence[int], k: int) -> list[int]:
    """Extract the narrowest contiguous k-subtuple of an admissible tuple H.

    Every subset of an admissible tuple is automatically admissible.
    """
    n = len(H)
    if k > n or k < 2:
        raise ValueError(f"Require 2 <= k <= {n}, got {k}")
    best_i = 0
    best_d = int(H[k - 1] - H[0])
    for i in range(1, n - k + 1):
        d = int(H[i + k - 1] - H[i])
        if d < best_d:
            best_d = d
            best_i = i
    base = int(H[best_i])
    return [int(H[best_i + j]) - base for j in range(k)]


def get_admissible_tuple_for_k(
    k: int,
    *,
    base_3409: Sequence[int] | None = None,
    max_prime_windows: int = 2000,
) -> tuple[list[int], str]:
    """Return a narrow admissible k-tuple and its provenance string.

    For k <= 3409, takes the minimum of the narrowest contiguous sub-window of
    `tuple-3409.txt` (always admissible) and `scan_prime_window_tuple(k)`.
    For k > 3409, uses `scan_prime_window_tuple(k)`.
    """
    diam_pw, tup_pw, _, _ = scan_prime_window_tuple(
        k, max_windows=max_prime_windows, materialize_tuple=True
    )
    assert tup_pw is not None
    if k <= 3409:
        if base_3409 is None:
            p = Path("results/classical-bv-30634/tuple-3409.txt")
            if p.exists():
                base_3409 = load_tuple_3409(p)
        if base_3409 is not None:
            sub = best_subtuple_from_base(base_3409, k)
            diam_sub = sub[-1] - sub[0]
            if diam_sub <= diam_pw:
                src = "tuple-3409.txt" if k == 3409 else f"subtuple(tuple-3409.txt, k={k})"
                return sub, src
    return tup_pw, f"prime_window(k={k}, windows={max_prime_windows})"


# ---------------------------------------------------------------------------
# 3. Rigorous Outward-Rounded Two-Variable Pair-Penalty Bound (mpmath.iv)
# ---------------------------------------------------------------------------


def pair_sieve_constant_iv(alpha_f: Fraction, epsilon_f: Fraction = Fraction(0)) -> Any:
    """Rigorous outward-rounded `mpmath.iv` enclosure of the 2D Selberg pair constant:
        C_pair(alpha, eps) = 2 * alpha^2 / (1 - alpha * (1 + eps))^2.

    Derivation (Polymath8b §6, 2D Selberg upper-bound sieve):
      - Sieve level R = x^{alpha/2 - delta} with support sum t_i <= 1 + eps, so
        prod_{l != i, j} d_l <= R^{1 + eps} and lcm(d, d') <= R^{2*(1+eps)} = x^{alpha*(1+eps) - 2*delta}.
      - Choose 2D Selberg upper-bound sieve level Q_2 = x^{(1 - alpha*(1+eps))/2 - delta}
        on (n + h_i, n + h_j). Then R^{2*(1+eps)} * Q_2^2 < x^{1 - eps'}, requiring
        NO Bombieri-Vinogradov hypothesis on the pair term.
      - The 2D Selberg sum satisfies G_2(Q_2) ~ B^2 * (log Q_2)^2 / 2, giving
            S_3^{(i,j)} / S_1 <= (1 + o(1)) * [2 * (log R)^2 / (log Q_2)^2] * (K_k / I_k)
                               = (1 + o(1)) * [2 * alpha^2 / (1 - alpha*(1+eps))^2] * (K_k / I_k).
    """
    if alpha_f <= 0:
        raise ValueError("alpha must be > 0.")
    if epsilon_f < 0:
        raise ValueError("epsilon must be >= 0.")
    denom_f = Fraction(1) - alpha_f * (Fraction(1) + epsilon_f)
    if denom_f <= 0:
        raise ValueError(
            f"Require alpha * (1 + epsilon) < 1, got alpha={alpha_f}, epsilon={epsilon_f}"
        )
    c_exact = Fraction(2) * (alpha_f * alpha_f) / (denom_f * denom_f)
    return _exact_to_iv(c_exact)


@dataclass
class PairPenaltyBoundResult:
    """Outward-rounded `mpmath.iv` certificate for K_k(F)/I_k(F) and pair-penalty budget."""

    k: int
    A1_str: str
    B1_str: str
    beta1_str: str
    T_str: str
    theta: float
    alpha: float
    epsilon: float
    dps: int
    gamma1_hi_str: str
    gamma2_lo_str: str
    gamma2_hi_str: str
    P_k_lo: float
    P_km2_hi: float
    K_over_I_hi: float
    K_over_I_hi_str: str
    C_pair_hi: float
    single_pair_penalty_hi: float
    single_pair_penalty_hi_str: str
    M_k_lo: float | None = None
    excess_margin_lo: float | None = None
    max_long_pairs_certified: int | None = None
    elapsed_seconds: float = 0.0
    diagnostics: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def certify_pair_penalty_bound_iv(
    k: int,
    A1: Fraction | str | float,
    B1: Fraction | str | float,
    beta1: Fraction | str | float,
    T: Fraction | str | float,
    *,
    theta: Fraction | str | float = Fraction(1, 2),
    alpha: Fraction | str | float | None = None,
    epsilon: Fraction | str | float = 0,
    M_k_lo: Fraction | str | float | None = None,
    n_lin: int = 256,
    n_log: int = 48,
    dps: int = 45,
) -> PairPenaltyBoundResult:
    """100% rigorous outward-rounded `mpmath.iv` upper bound on K_k(F)/I_k(F) and
    single-pair penalty C_pair(alpha, eps) * (K_k(F)/I_k(F)) for the separable product trial:
        F(t_1, ..., t_k) = (prod_{i=1}^k g(t_i)) * 1_{sum t_i <= 1},
        g(t) = exp(-B_1 * t) * (1 + A_1 * t)^{-beta_1}   on [0, T].

    Rigorous inequality:
        K_k(F) / gamma_2^{k-2}
          = E[ (iint_{u+v <= 1 - S_{k-2}} g(u) g(v) du dv)^2 * 1_{S_{k-2} <= 1} ]
          <= (int_0^T g(t) dt)^4 * P(S_{k-2} <= 1)
          = gamma_1^4 * P(S_{k-2} <= 1),
    while
        I_k(F) / gamma_2^k = P(S_k <= 1),
    hence
        K_k(F) / I_k(F) <= (gamma_1^4 / gamma_2^2) * P(S_{k-2} <= 1) / P(S_k <= 1).

    Here:
      - gamma_1 <= gamma1_hi via exact closed-form power integrals + linear secant on exp(-B_1 t).
      - gamma_2 >= gamma2_lo via midpoint tangent on exp(-2 B_1 t).
      - P(S_{k-2} <= 1) <= min(1, Phi((1 - (k-2)*mu)/(sigma*sqrt(k-2))) + C_BE*rho_3/(sigma^3*sqrt(k-2))).
      - P(S_k <= 1) >= max(0, Phi((1 - k*mu)/(sigma*sqrt(k))) - C_BE*rho_3/(sigma^3*sqrt(k)),
                           1 - exp(-th) * M_X(th)^k)  for tested right-tail Chernoff tilt th > 0.
    """
    t_start = time.perf_counter()
    if k < 4:
        raise ValueError("k must be >= 4.")

    A1_f = _to_fraction(A1)
    B1_f = _to_fraction(B1)
    beta1_f = _to_fraction(beta1)
    T_f = _to_fraction(T)
    theta_f = _to_fraction(theta)
    eps_f = _to_fraction(epsilon)
    alpha_f = _to_fraction(alpha) if alpha is not None else theta_f

    if alpha_f > theta_f:
        raise ValueError(f"Sieve level alpha={alpha_f} cannot exceed distribution level theta={theta_f}.")
    if alpha_f <= 0 or alpha_f * (Fraction(1) + eps_f) >= 1:
        raise ValueError(f"Require 0 < alpha*(1+eps) < 1, got alpha={alpha_f}, eps={eps_f}.")

    grid_fracs, _ = _build_hybrid_grid_fractions(T_f, float(A1_f), [T_f], n_lin, n_log)
    N = len(grid_fracs) - 1

    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        two = iv.mpf(2)
        c_be_iv = _exact_to_iv(SHEVTSOVA_C_BE_FRAC)

        A1_iv = _exact_to_iv(A1_f)
        B1_iv = _exact_to_iv(B1_f)
        beta1_iv = _exact_to_iv(beta1_f)
        pre = _precompute_power_moments_iv(grid_fracs, A1_iv, beta1_f, beta1_iv)

        # 1. Rigorous upper bound on gamma_1 = int_0^T exp(-B1*t)*(1+A1*t)^{-beta1} dt
        # Since exp(-B1*t) is convex on [t_j, t_{j+1}], it lies below its linear secant:
        #   exp(-B1*t) <= e0 + ((e1 - e0)/h) * (t - t0).
        b1_zero = B1_f == 0
        gamma1_hi = iv.mpf(0)
        if b1_zero:
            for j in range(N):
                gamma1_hi = gamma1_hi + iv.mpf(pre["pb1"][j].b)
        else:
            ts = pre["ts"]
            hs = pre["hs"]
            e_nodes = [iv.exp(-B1_iv * t) for t in ts]
            for j in range(N):
                t0 = ts[j]
                h = hs[j]
                e0 = e_nodes[j]
                e1 = e_nodes[j + 1]
                slope = (e1 - e0) / h
                pb1 = pre["pb1"][j]
                qb1 = pre["qb1"][j]
                seg_u = e0 * pb1 + slope * (qb1 - t0 * pb1)
                gamma1_hi = gamma1_hi + iv.mpf(seg_u.b)

        # 2. Base moments of X ~ g(t)^2 / gamma_2
        base_mom = _tilted_moments_iv(-two * B1_iv, pre, is_zero_exp=b1_zero)
        if not base_mom["valid"]:
            raise RuntimeError("Failed to enclose base moments of g^2; increase n_lin or dps.")

        gamma2_iv = base_mom["Z_iv"]
        gamma2_lo = iv.mpf(gamma2_iv.a)
        mu_iv = base_mom["mu_iv"]
        sigma_iv = base_mom["sigma_iv"]
        rho3_hi = base_mom["rho3_hi_iv"]
        sig_lo_cubed = iv.mpf(sigma_iv.a) ** 3

        # 3. Rigorous lower bound on P(S_k <= 1) via Berry-Esseen (+ optional right Chernoff)
        k_iv = iv.mpf(k)
        sqrt_k = iv.sqrt(k_iv)
        z_k = (one - k_iv * mu_iv) / (sigma_iv * sqrt_k)
        eps_be_k = iv.mpf((c_be_iv * rho3_hi / (sig_lo_cubed * sqrt_k)).b)
        p_k_be = norm_cdf_iv(z_k) - eps_be_k
        p_k_lo_mpf = p_k_be.a if p_k_be.a > 0 else iv.mpf(0).a

        # Also try a few right-tail Chernoff tilts if k*mu < 1 (tightens P(S_k <= 1) when close to 1)
        if float((k_iv * mu_iv).b) < 1.0:
            for th_cand in (Fraction(5, 1), Fraction(15, 1), Fraction(35, 1)):
                th_iv = _exact_to_iv(th_cand)
                tmom = _tilted_moments_iv(th_iv - two * B1_iv, pre, is_zero_exp=(th_cand == 2 * B1_f))
                if not tmom["valid"]:
                    continue
                mgf_hi = iv.mpf((iv.mpf(tmom["Z_iv"].b) / gamma2_lo).b)
                log_tail = -th_iv + k_iv * iv.log(mgf_hi)
                if log_tail.b < 0:
                    p_ch_lo = one - iv.exp(iv.mpf(log_tail.b))
                    if p_ch_lo.a > p_k_lo_mpf:
                        p_k_lo_mpf = p_ch_lo.a

        if p_k_lo_mpf <= 0:
            raise RuntimeError(
                f"Certified P(S_{k} <= 1) lower bound is <= 0 (k*mu in "
                f"[{float((k_iv*mu_iv).a):.4f}, {float((k_iv*mu_iv).b):.4f}]). "
                "Cannot upper-bound K_k/I_k without positive denominator floor."
            )
        p_k_lo_iv = iv.mpf(p_k_lo_mpf)

        # 4. Rigorous upper bound on P(S_{k-2} <= 1) via Berry-Esseen (clamped at 1)
        km2_iv = iv.mpf(k - 2)
        sqrt_km2 = iv.sqrt(km2_iv)
        z_km2 = (one - km2_iv * mu_iv) / (sigma_iv * sqrt_km2)
        eps_be_km2 = iv.mpf((c_be_iv * rho3_hi / (sig_lo_cubed * sqrt_km2)).b)
        p_km2_be = norm_cdf_iv(z_km2) + eps_be_km2
        p_km2_hi_mpf = p_km2_be.b if p_km2_be.b < 1 else one.b
        p_km2_hi_iv = iv.mpf(p_km2_hi_mpf)

        # 5. K_k(F) / I_k(F) <= (gamma1_hi^4 / gamma2_lo^2) * (P_km2_hi / P_k_lo)
        k_over_i_iv = ((gamma1_hi ** 4) / (gamma2_lo ** 2)) * (p_km2_hi_iv / p_k_lo_iv)
        k_over_i_hi_iv = iv.mpf(k_over_i_iv.b)

        # 6. Pair constant C_pair(alpha, eps) and single-pair penalty
        c_pair_iv = pair_sieve_constant_iv(alpha_f, eps_f)
        single_pen_iv = c_pair_iv * k_over_i_hi_iv
        single_pen_hi_iv = iv.mpf(single_pen_iv.b)

        mk_lo_val: float | None = None
        excess_lo_val: float | None = None
        max_pairs_val: int | None = None
        if M_k_lo is not None:
            mk_f = _to_fraction(M_k_lo)
            mk_iv = _exact_to_iv(mk_f)
            alpha_iv = _exact_to_iv(alpha_f)
            excess_iv = (alpha_iv / two) * mk_iv - two
            mk_lo_val = float(mk_iv.a)
            excess_lo_val = float(excess_iv.a)
            if excess_iv.a > 0:
                ratio_iv = iv.mpf(excess_iv.a) / single_pen_hi_iv
                max_pairs_val = int(mpmath.floor(ratio_iv.a))
            else:
                max_pairs_val = 0

        elapsed = time.perf_counter() - t_start
        diags = [
            f"Pair-penalty iv cert (k={k}, theta={float(theta_f):.4f}, alpha={float(alpha_f):.4f}, eps={float(eps_f):.6f}):",
            f"gamma1_hi = {_iv_endpoint_str(gamma1_hi, upper=True, digits=14)}, "
            f"gamma2 in [{_iv_endpoint_str(gamma2_iv, upper=False, digits=14)}, "
            f"{_iv_endpoint_str(gamma2_iv, upper=True, digits=14)}]",
            f"P(S_k <= 1) >= {float(p_k_lo_mpf):.8f}, P(S_{{k-2}} <= 1) <= {float(p_km2_hi_mpf):.8f}",
            f"K_k/I_k <= {_iv_endpoint_str(k_over_i_hi_iv, upper=True, digits=14)}, "
            f"C_pair = {float(c_pair_iv.b):.6f}, "
            f"penalty/pair <= {_iv_endpoint_str(single_pen_hi_iv, upper=True, digits=14)}",
        ]
        if max_pairs_val is not None:
            diags.append(
                f"M_k_lo = {mk_lo_val:.8f}, excess_margin_lo = {excess_lo_val:.8e}, "
                f"certified max long pairs |E_D| <= {max_pairs_val}"
            )

        return PairPenaltyBoundResult(
            k=k,
            A1_str=str(A1_f),
            B1_str=str(B1_f),
            beta1_str=str(beta1_f),
            T_str=str(T_f),
            theta=float(theta_f),
            alpha=float(alpha_f),
            epsilon=float(eps_f),
            dps=dps,
            gamma1_hi_str=_iv_endpoint_str(gamma1_hi, upper=True, digits=16),
            gamma2_lo_str=_iv_endpoint_str(gamma2_iv, upper=False, digits=16),
            gamma2_hi_str=_iv_endpoint_str(gamma2_iv, upper=True, digits=16),
            P_k_lo=float(p_k_lo_mpf),
            P_km2_hi=float(p_km2_hi_mpf),
            K_over_I_hi=float(k_over_i_hi_iv.b),
            K_over_I_hi_str=_iv_endpoint_str(k_over_i_hi_iv, upper=True, digits=16),
            C_pair_hi=float(c_pair_iv.b),
            single_pair_penalty_hi=float(single_pen_hi_iv.b),
            single_pair_penalty_hi_str=_iv_endpoint_str(single_pen_hi_iv, upper=True, digits=16),
            M_k_lo=mk_lo_val,
            excess_margin_lo=excess_lo_val,
            max_long_pairs_certified=max_pairs_val,
            elapsed_seconds=elapsed,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_dps


def optimize_and_certify_separable_pair_penalty(
    k: int,
    *,
    theta: float = 0.5,
    alpha: float | None = None,
    n_layers: int = 128,
    n_lin: int = 256,
    n_log: int = 48,
    dps: int = 45,
    maxiter: int = 250,
) -> tuple[DenomTightCertResult, PairPenaltyBoundResult]:
    """Optimize a separable product trial g(t) = exp(-B1*t)*(1+A1*t)^{-beta1} on [0, T]
    for dimension k, certify M_k_lo via `DenomTightLayerCakeSieve`, and certify the
    two-variable pair-penalty bound `K_k / I_k` in outward-rounded `mpmath.iv`.

    When optimizing for pair-penalty, we ensure P(S_k <= 1) stays safely bounded away
    from 0 (which is automatic for the optimal separable trial when k*mu ~ 0.92..0.98).
    """
    sieve = DenomTightLayerCakeSieve()
    opt = sieve.optimize_params(k, n_layers=min(n_layers, 128), maxiter=maxiter)
    mk_res = sieve.certify_from_params(
        k,
        opt["A1"],
        opt["B1"],
        opt["beta1"],
        opt["T"],
        threshold=4.0 / theta,
        n_layers=n_layers,
        n_lin=n_lin,
        n_log=n_log,
        dps=dps,
    )
    eff_alpha = alpha if alpha is not None else min(theta, 0.95)
    pp_res = certify_pair_penalty_bound_iv(
        k,
        mk_res.A1_str,
        mk_res.B1_str,
        mk_res.beta1_str,
        mk_res.T_str,
        theta=theta,
        alpha=eff_alpha,
        epsilon=0,
        M_k_lo=mk_res.M_k_lower_bound_str,
        n_lin=n_lin,
        n_log=n_log,
        dps=dps,
    )
    return mk_res, pp_res


# ---------------------------------------------------------------------------
# 4. Exact Pair-Penalty Tradeoff Sweeper (sweep_pair_penalty_h2)
# ---------------------------------------------------------------------------


def optimal_sieve_alpha(
    M_k_lo: float,
    theta: float,
    epsilon: float = 0.0,
) -> Fraction:
    """Choose the rational sieve level alpha in (4/M_k_lo, min(theta, 1/(1+eps)))
    maximizing the absorbable long-pair budget:
        B(alpha) = ((alpha/2) * M_k_lo - 2) / (2 * alpha^2 / (1 - alpha*(1+eps))^2).

    Returns a clean Fraction (denominator 10000) strictly inside the valid domain.
    """
    alpha_min = 4.0 / M_k_lo
    alpha_cap = min(theta, (1.0 - 1e-4) / (1.0 + epsilon))
    if alpha_min >= alpha_cap:
        # Cannot achieve positive excess margin; return midpoint or cap
        return Fraction(max(1, int(math.floor(alpha_cap * 10000))), 10000)

    # Dense grid search + local refinement on (alpha_min, alpha_cap)
    grid = np.linspace(alpha_min + 1e-6 * (alpha_cap - alpha_min), alpha_cap, 2000)
    num = 0.5 * grid * M_k_lo - 2.0
    c_pair = 2.0 * (grid**2) / ((1.0 - grid * (1.0 + epsilon)) ** 2)
    score = np.where(num > 0, num / c_pair, -1.0)
    best_a = float(grid[int(np.argmax(score))])
    # Snap to clean 4-decimal Fraction <= alpha_cap and > alpha_min
    a_int = int(round(best_a * 10000))
    a_hi = int(math.floor(alpha_cap * 10000))
    a_lo = int(math.floor(alpha_min * 10000)) + 1
    a_int = max(a_lo, min(a_hi, a_int))
    if a_int <= 0 or a_int > a_hi:
        a_int = max(1, a_hi)
    return Fraction(a_int, 10000)


@dataclass
class PairPenaltySweepResult:
    """Sharpest certified H_2 <= D* achieved by pair-penalty on a given (k, H, theta)."""

    k: int
    tuple_diameter: int
    theta: float
    alpha: float
    epsilon: float
    M_k_lo: float
    K_over_I_hi: float
    C_pair_hi: float
    single_pair_penalty_hi: float
    excess_margin_lo: float
    max_long_pairs_certified: int
    certified_H2_wtrick: int
    diameter_saved_wtrick: int
    long_pairs_at_H2_wtrick: int
    net_margin_wtrick: float
    certified_H2_singular_series: int
    diameter_saved_singular_series: int
    ss_pair_sum_at_H2_ss: float
    net_margin_ss: float
    certified: bool
    tuple_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sweep_pair_penalty_h2(
    k: int,
    H: Sequence[int],
    theta: float,
    M_k_lo: float | str | Fraction,
    K_over_I_hi: float | str | Fraction,
    *,
    epsilon: float | str | Fraction = 0.0,
    alpha: float | str | Fraction | None = None,
    dps: int = 45,
    tuple_source: str = "",
) -> PairPenaltySweepResult:
    """Compute the exact sharpest certified H_2 <= D* achievable by pair-penalty on H.

    Uses outward-rounded `mpmath.iv` arithmetic for the pair budget:
        N_max = floor( ((alpha/2) * M_k_lo - 2) / (C_pair(alpha, eps) * K_over_I_hi) ),
    then binary-searches for:
      1. `certified_H2_wtrick`: smallest D >= 0 such that |E_D(H)| <= N_max (exact under W-trick).
      2. `certified_H2_singular_series`: smallest D >= 0 such that
         sum_{(i,j) in E_D(H)} prod_{p | (h_j - h_i), p > 2} (p-1)/(p-2) <= N_max
         (conservative un-W-tricked bound).
    """
    if len(H) != k:
        raise ValueError(f"Expected tuple of length k={k}, got {len(H)}.")
    diam = int(H[-1] - H[0])
    mk_f = _to_fraction(M_k_lo)
    ki_f = _to_fraction(K_over_I_hi)
    eps_f = _to_fraction(epsilon)
    theta_f = _to_fraction(theta)
    if alpha is None:
        alpha_f = optimal_sieve_alpha(float(mk_f), float(theta_f), float(eps_f))
    else:
        alpha_f = _to_fraction(alpha)

    if alpha_f > theta_f:
        raise ValueError(f"alpha={alpha_f} exceeds theta={theta_f}.")

    old_dps = iv.dps
    iv.dps = dps
    try:
        two = iv.mpf(2)
        mk_iv = _exact_to_iv(mk_f)
        ki_iv = _exact_to_iv(ki_f)
        alpha_iv = _exact_to_iv(alpha_f)
        c_pair_iv = pair_sieve_constant_iv(alpha_f, eps_f)
        single_pen_hi = iv.mpf((c_pair_iv * ki_iv).b)
        excess_iv = (alpha_iv / two) * mk_iv - two
        excess_lo = float(excess_iv.a)

        if excess_iv.a <= 0:
            return PairPenaltySweepResult(
                k=k,
                tuple_diameter=diam,
                theta=float(theta_f),
                alpha=float(alpha_f),
                epsilon=float(eps_f),
                M_k_lo=float(mk_iv.a),
                K_over_I_hi=float(ki_iv.b),
                C_pair_hi=float(c_pair_iv.b),
                single_pair_penalty_hi=float(single_pen_hi.b),
                excess_margin_lo=excess_lo,
                max_long_pairs_certified=0,
                certified_H2_wtrick=diam,
                diameter_saved_wtrick=0,
                long_pairs_at_H2_wtrick=0,
                net_margin_wtrick=excess_lo,
                certified_H2_singular_series=diam,
                diameter_saved_singular_series=0,
                ss_pair_sum_at_H2_ss=0.0,
                net_margin_ss=excess_lo,
                certified=False,
                tuple_source=tuple_source,
            )

        # Rigorous outward-rounded floor of absorbable long pairs
        budget_iv = iv.mpf(excess_iv.a) / single_pen_hi
        n_max = max(0, int(mpmath.floor(budget_iv.a)))
        budget_float_lo = float(budget_iv.a)
    finally:
        iv.dps = old_dps

    # Binary search smallest D in [0, diam] with count_long_pairs(H, D) <= n_max
    lo, hi = 0, diam
    while lo < hi:
        mid = (lo + hi) // 2
        if count_long_pairs(H, mid) <= n_max:
            hi = mid
        else:
            lo = mid + 1
    d_wtrick = lo
    lp_wtrick = count_long_pairs(H, d_wtrick)
    net_margin_wtrick = excess_lo - lp_wtrick * float(single_pen_hi.b)

    # Binary search smallest D in [d_wtrick, diam] with singular-series pair sum <= budget_float_lo
    # (note: ss_sum >= count_long_pairs, so d_ss >= d_wtrick always!)
    lo_ss, hi_ss = d_wtrick, diam
    while lo_ss < hi_ss:
        mid = (lo_ss + hi_ss) // 2
        st = compute_long_pair_stats(H, mid)
        if st.singular_series_pair_sum <= budget_float_lo:
            hi_ss = mid
        else:
            lo_ss = mid + 1
    d_ss = lo_ss
    st_ss = compute_long_pair_stats(H, d_ss)
    net_margin_ss = excess_lo - st_ss.singular_series_pair_sum * float(single_pen_hi.b)

    return PairPenaltySweepResult(
        k=k,
        tuple_diameter=diam,
        theta=float(theta_f),
        alpha=float(alpha_f),
        epsilon=float(eps_f),
        M_k_lo=float(mk_f),
        K_over_I_hi=float(ki_f),
        C_pair_hi=float(c_pair_iv.b),
        single_pair_penalty_hi=float(single_pen_hi.b),
        excess_margin_lo=excess_lo,
        max_long_pairs_certified=n_max,
        certified_H2_wtrick=d_wtrick,
        diameter_saved_wtrick=diam - d_wtrick,
        long_pairs_at_H2_wtrick=lp_wtrick,
        net_margin_wtrick=net_margin_wtrick,
        certified_H2_singular_series=d_ss,
        diameter_saved_singular_series=diam - d_ss,
        ss_pair_sum_at_H2_ss=st_ss.singular_series_pair_sum,
        net_margin_ss=net_margin_ss,
        certified=bool(net_margin_wtrick > 0.0),
        tuple_source=tuple_source,
    )


__all__ = [
    "LongPairLemmaResult",
    "LongPairStats",
    "PairPenaltyBoundResult",
    "PairPenaltySweepResult",
    "best_subtuple_from_base",
    "certify_pair_penalty_bound_iv",
    "compute_long_pair_stats",
    "count_long_pairs",
    "get_admissible_tuple_for_k",
    "load_tuple_3409",
    "optimal_sieve_alpha",
    "optimize_and_certify_separable_pair_penalty",
    "pair_sieve_constant_iv",
    "singular_series_pair_factor",
    "sweep_long_pairs_on_tuple",
    "sweep_pair_penalty_h2",
    "verify_long_pair_lemma_z3",
]
