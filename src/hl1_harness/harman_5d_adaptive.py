"""Phase 14 Workstream 2: Vectorized 5D Buchstab Quadrature & Adaptive Boundary-Refining Octree Engine.

Implements:
1. Vectorized 5D Buchstab Quadrature (`integrate_buchstab_5d`, `integrate_5prime_density_4d`):
   Computes the ordered 5-prime-factor Buchstab density integral over
   a1 <= a2 <= a3 <= a4 <= a5, a1 + a2 + a3 + a4 + 2*a5 <= 1:

       I_5(R) = int_R omega((1 - a1 - a2 - a3 - a4 - a5) / a5) / (a1 * a2 * a3 * a4 * a5^2) da5 da4 da3 da2 da1

   Normalized identically to `integrate_buchstab_1d`..`4d` so the exact 4D -> 5D Buchstab
   recursion identity holds:

       I_4(R_1234) == I_{4, 5-prime}(R_1234) + I_5(R_1234 x [a4, (1 - a1 - a2 - a3 - a4)/2]).

   Uses vectorized Gauss-Legendre quadrature with progressive active-cell compaction and
   automatic 2-panel splitting at the u = 2 derivative discontinuity a5* = (1 - s1234) / 3.
2. All-31 Subproduct Legality Auditor (`check_5d_subproduct_legality`, `check_5d_box_legality`,
   `SUBPRODUCT_NAMES_5D`):
   Enumerates all 2^5 - 1 = 31 non-empty subset sums of {a1, a2, a3, a4, a5} against a
   Type II window [t_min, t_max], plus optional custom pointwise `asymptotic_oracle(tuple)`
   (e.g., Guth-Maynard / Watt asymptotic formula oracles).
3. Adaptive Boundary-Refining Octree Mesh (`AdaptiveBuchstabOctree`):
   Recursively bisects ONLY boundary cells (straddling the asymptotic-formula boundary)
   using priority-guided refinement up to `max_depth` and `max_cells`. Classifies every leaf
   as `FULLY_LEGAL`, `FULLY_ILLEGAL`, or `BOUNDARY`, producing an automatic discretization
   error bracket `[octree_lo, octree_hi]` and supporting multi-level Role-Reversal Recovery
   (discarded 2D -> 3D -> 4D -> 5D cells with zero double-counting).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import heapq
from itertools import combinations, product
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from hl1_harness.harman_3d_trees import (
    _box2d_overlaps,
    _box3d_overlaps,
    _leggauss_cached,
    buchstab_omega_vec,
    integrate_buchstab_3d,
)
from hl1_harness.harman_lp_4d import (
    _box4d_overlaps,
    integrate_buchstab_4d,
)
from hl1_harness.harman_sieve import (
    _uncovered_subintervals,
    buchstab_omega,
    integrate_buchstab_1d,
    integrate_buchstab_2d,
)
from hl1_harness.short_interval_primes import (
    SHORT_INTERVAL_REGIMES,
    ShortIntervalZ3Checker,
)

# ---------------------------------------------------------------------------
# Constants & All-31 Subproduct Enumeration
# ---------------------------------------------------------------------------

SUBPRODUCT_MASKS_5D: tuple[tuple[int, ...], ...] = tuple(
    combo for r in range(1, 6) for combo in combinations(range(5), r)
)

SUBPRODUCT_NAMES_5D: tuple[str, ...] = tuple(
    "+".join(f"a{idx + 1}" for idx in combo) for combo in SUBPRODUCT_MASKS_5D
)

_SUBPRODUCT_MASKS_BY_DIM: dict[int, tuple[tuple[int, ...], ...]] = {
    d: tuple(combo for r in range(1, d + 1) for combo in combinations(range(d), r))
    for d in (1, 2, 3, 4, 5)
}

_SUBPRODUCT_NAMES_BY_DIM: dict[int, tuple[str, ...]] = {
    d: tuple("+".join(f"a{idx + 1}" for idx in combo) for combo in masks)
    for d, masks in _SUBPRODUCT_MASKS_BY_DIM.items()
}

CELL_FULLY_LEGAL: str = "FULLY_LEGAL"
CELL_FULLY_ILLEGAL: str = "FULLY_ILLEGAL"
CELL_BOUNDARY: str = "BOUNDARY"

AsymptoticOracle = Callable[[tuple[float, ...]], bool]


# ---------------------------------------------------------------------------
# 1. Vectorized 5D Buchstab Quadrature & 4D -> 5D Recursion Counterpart
# ---------------------------------------------------------------------------


def integrate_buchstab_5d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    a4_min: float,
    a4_max: float,
    a5_min: float,
    a5_max: float,
    *,
    sum_min: float = 0.0,
    sum_max: float = 1.0,
    n_nodes: int = 8,
) -> float:
    """Compute the 5D Buchstab density integral over ordered variables a1 <= a2 <= a3 <= a4 <= a5.

    Computes:
        I_5 = int omega((1 - a1 - a2 - a3 - a4 - a5) / a5)
              / (a1 * a2 * a3 * a4 * a5^2) da5 da4 da3 da2 da1

    Subject to:
        a1_min <= a1 <= min(a1_max, 1/6),
        max(a2_min, a1) <= a2 <= min(a2_max, (1 - a1) / 5),
        max(a3_min, a2) <= a3 <= min(a3_max, (1 - a1 - a2) / 4),
        max(a4_min, a3) <= a4 <= min(a4_max, (1 - a1 - a2 - a3) / 3),
        max(a5_min, a4, sum_min - s1234) <= a5 <= min(a5_max, (1 - s1234) / 2, sum_max - s1234),
    where s1234 = a1 + a2 + a3 + a4.

    Uses vectorized Gauss-Legendre quadrature with progressive active-cell compaction at
    each dimension and automatic 2-panel splitting of the innermost a5 integral at the
    u = 2 derivative discontinuity a5* = (1 - s1234) / 3.
    """
    if (
        a1_max <= a1_min
        or a2_max <= a2_min
        or a3_max <= a3_min
        or a4_max <= a4_min
        or a5_max <= a5_min
        or sum_max <= sum_min
    ):
        return 0.0

    a1_lo_f, a1_hi_f = float(a1_min), float(a1_max)
    a2_lo_f, a2_hi_f = float(a2_min), float(a2_max)
    a3_lo_f, a3_hi_f = float(a3_min), float(a3_max)
    a4_lo_f, a4_hi_f = float(a4_min), float(a4_max)
    a5_lo_f, a5_hi_f = float(a5_min), float(a5_max)

    lo1 = max(1e-9, a1_lo_f)
    hi1 = min(1.0 / 6.0, a1_hi_f, a2_hi_f, a3_hi_f, a4_hi_f, a5_hi_f)
    if hi1 <= lo1 + 1e-15:
        return 0.0

    t, w = _leggauss_cached(n_nodes)

    # Dimension 1: shape (N,)
    da1 = hi1 - lo1
    a1 = lo1 + da1 * t
    w1 = da1 * w

    # Dimension 2: a2 in [max(a2_min, a1), min(a2_max..a5_max, (1 - a1) / 5)]
    a2_cap = min(a2_hi_f, a3_hi_f, a4_hi_f, a5_hi_f)
    lo2 = np.maximum(a2_lo_f, a1)
    hi2 = np.minimum(a2_cap, 0.2 * (1.0 - a1))
    da2 = hi2 - lo2
    m2 = da2 > 1e-15
    if not np.any(m2):
        return 0.0

    a1_m2 = a1[m2]
    w1_m2 = w1[m2]
    lo2_m2 = lo2[m2]
    da2_m2 = da2[m2]

    # Expand (M1_act, N) and flatten to (M2,)
    a1_2 = np.repeat(a1_m2, n_nodes)
    a2_2 = (lo2_m2[:, None] + da2_m2[:, None] * t[None, :]).ravel()
    w12_2 = ((w1_m2 * da2_m2)[:, None] * w[None, :]).ravel()

    # Dimension 3: a3 in [max(a3_min, a2), min(a3_max..a5_max, (1 - a1 - a2) / 4)]
    s12 = a1_2 + a2_2
    a3_cap = min(a3_hi_f, a4_hi_f, a5_hi_f)
    lo3 = np.maximum(a3_lo_f, a2_2)
    hi3 = np.minimum(a3_cap, 0.25 * (1.0 - s12))
    da3 = hi3 - lo3
    m3 = da3 > 1e-15
    if not np.any(m3):
        return 0.0

    a1_m3 = a1_2[m3]
    a2_m3 = a2_2[m3]
    w12_m3 = w12_2[m3]
    lo3_m3 = lo3[m3]
    da3_m3 = da3[m3]

    # Expand (M2_act, N) and flatten to (M3,)
    a1_3 = np.repeat(a1_m3, n_nodes)
    a2_3 = np.repeat(a2_m3, n_nodes)
    a3_3 = (lo3_m3[:, None] + da3_m3[:, None] * t[None, :]).ravel()
    w123_3 = ((w12_m3 * da3_m3)[:, None] * w[None, :]).ravel()

    # Dimension 4: a4 in [max(a4_min, a3), min(a4_max, a5_max, (1 - s123) / 3)]
    s123 = a1_3 + a2_3 + a3_3
    a4_cap = min(a4_hi_f, a5_hi_f)
    lo4 = np.maximum(a4_lo_f, a3_3)
    hi4 = np.minimum(a4_cap, (1.0 - s123) / 3.0)
    da4 = hi4 - lo4
    m4 = da4 > 1e-15
    if not np.any(m4):
        return 0.0

    a1_m4 = a1_3[m4]
    a2_m4 = a2_3[m4]
    a3_m4 = a3_3[m4]
    w123_m4 = w123_3[m4]
    lo4_m4 = lo4[m4]
    da4_m4 = da4[m4]

    # Expand (M3_act, N) and flatten to (M4,)
    a1_4 = np.repeat(a1_m4, n_nodes)
    a2_4 = np.repeat(a2_m4, n_nodes)
    a3_4 = np.repeat(a3_m4, n_nodes)
    a4_4 = (lo4_m4[:, None] + da4_m4[:, None] * t[None, :]).ravel()
    w1234_4 = ((w123_m4 * da4_m4)[:, None] * w[None, :]).ravel()

    # Dimension 5: a5 in [max(a5_min, a4, sum_min - s1234), min(a5_max, (1 - s1234)/2, sum_max - s1234)]
    s1234 = a1_4 + a2_4 + a3_4 + a4_4
    lo5 = np.maximum(np.maximum(a5_lo_f, a4_4), float(sum_min) - s1234)
    hi5 = np.minimum(
        np.minimum(a5_hi_f, 0.5 * (1.0 - s1234)),
        float(sum_max) - s1234,
    )
    m5 = hi5 > lo5 + 1e-15
    if not np.any(m5):
        return 0.0

    s1234_act = s1234[m5]
    inv_a1234 = 1.0 / (a1_4[m5] * a2_4[m5] * a3_4[m5] * a4_4[m5])
    w1234_act = w1234_4[m5]
    lo5_act = lo5[m5]
    hi5_act = hi5[m5]

    # Split innermost a5 interval at u = 2 derivative discontinuity: a5* = (1 - s1234) / 3
    a5_split = (1.0 - s1234_act) / 3.0
    mid5_act = np.clip(a5_split, lo5_act, hi5_act)

    total = 0.0
    for p_lo, p_hi in ((lo5_act, mid5_act), (mid5_act, hi5_act)):
        dp = p_hi - p_lo
        pmask = dp > 1e-15
        if not np.any(pmask):
            continue
        p_lo_m = p_lo[pmask]
        dp_m = dp[pmask]
        s1234_m = s1234_act[pmask]
        w_base_m = (w1234_act[pmask] * dp_m * inv_a1234[pmask])[:, None]

        # Expand to (M5_active, N)
        a5 = p_lo_m[:, None] + dp_m[:, None] * t[None, :]
        u = (1.0 - s1234_m[:, None] - a5) / a5
        om = buchstab_omega_vec(u)
        integrand = om / (a5 * a5)
        total += float(np.sum(integrand * w_base_m * w[None, :]))

    return float(total)


def integrate_5prime_density_4d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    a4_min: float,
    a4_max: float,
    *,
    sum_max: float = 1.0,
    n_nodes: int = 12,
) -> float:
    """Compute the 5-prime density integral iiiint da4 da3 da2 da1 / (a1 * a2 * a3 * a4 * (1 - a1 - a2 - a3 - a4)).

    Satisfies the exact 4D -> 5D Buchstab recursion identity on any 4D box R_1234:
        integrate_buchstab_4d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a4_min, a4_max)
        == integrate_5prime_density_4d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a4_min, a4_max)
           + integrate_buchstab_5d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a4_min, a4_max, a4_min, 0.5)
    """
    if (
        a1_max <= a1_min
        or a2_max <= a2_min
        or a3_max <= a3_min
        or a4_max <= a4_min
    ):
        return 0.0

    a1_lo_f, a1_hi_f = float(a1_min), float(a1_max)
    a2_lo_f, a2_hi_f = float(a2_min), float(a2_max)
    a3_lo_f, a3_hi_f = float(a3_min), float(a3_max)
    a4_lo_f, a4_hi_f = float(a4_min), float(a4_max)

    lo1 = max(1e-9, a1_lo_f)
    hi1 = min(0.2, a1_hi_f, a2_hi_f, a3_hi_f, a4_hi_f)
    if hi1 <= lo1 + 1e-15:
        return 0.0

    t, w = _leggauss_cached(n_nodes)

    da1 = hi1 - lo1
    a1 = lo1 + da1 * t
    w1 = da1 * w

    # Dimension 2
    a2_cap = min(a2_hi_f, a3_hi_f, a4_hi_f)
    lo2 = np.maximum(a2_lo_f, a1)
    hi2 = np.minimum(a2_cap, 0.25 * (1.0 - a1))
    da2 = hi2 - lo2
    m2 = da2 > 1e-15
    if not np.any(m2):
        return 0.0

    a1_2 = np.repeat(a1[m2], n_nodes)
    a2_2 = (lo2[m2, None] + da2[m2, None] * t[None, :]).ravel()
    w12_2 = ((w1[m2] * da2[m2])[:, None] * w[None, :]).ravel()

    # Dimension 3
    s12 = a1_2 + a2_2
    a3_cap = min(a3_hi_f, a4_hi_f)
    lo3 = np.maximum(a3_lo_f, a2_2)
    hi3 = np.minimum(a3_cap, (1.0 - s12) / 3.0)
    da3 = hi3 - lo3
    m3 = da3 > 1e-15
    if not np.any(m3):
        return 0.0

    a1_3 = np.repeat(a1_2[m3], n_nodes)
    a2_3 = np.repeat(a2_2[m3], n_nodes)
    a3_3 = (lo3[m3, None] + da3[m3, None] * t[None, :]).ravel()
    w123_3 = ((w12_2[m3] * da3[m3])[:, None] * w[None, :]).ravel()

    # Dimension 4
    s123 = a1_3 + a2_3 + a3_3
    lo4 = np.maximum(a4_lo_f, a3_3)
    hi4 = np.minimum(np.minimum(a4_hi_f, 0.5 * (1.0 - s123)), float(sum_max) - s123)
    da4 = hi4 - lo4
    m4 = da4 > 1e-15
    if not np.any(m4):
        return 0.0

    a1_act = a1_3[m4]
    a2_act = a2_3[m4]
    a3_act = a3_3[m4]
    s123_act = s123[m4]
    w123_act = w123_3[m4]
    lo4_act = lo4[m4]
    da4_act = da4[m4]

    inv_a123 = 1.0 / (a1_act * a2_act * a3_act)
    a4 = lo4_act[:, None] + da4_act[:, None] * t[None, :]
    rem = 1.0 - s123_act[:, None] - a4
    valid = (rem > 1e-12) & (a4 > 1e-12)
    safe_denom = np.where(valid, a4 * rem, 1.0)
    integrand = np.where(valid, 1.0 / safe_denom, 0.0)
    w_base = (w123_act * da4_act * inv_a123)[:, None]
    return float(np.sum(integrand * w_base * w[None, :]))


def verify_4d_to_5d_recursion_identity(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    a4_min: float,
    a4_max: float,
    *,
    n_nodes_4d: int = 10,
    n_nodes_5d: int = 10,
) -> dict[str, float]:
    """Verify I_4(R_1234) == I_{4, 5-prime}(R_1234) + I_5(R_1234 x [a4_min, 0.5])."""
    i4 = integrate_buchstab_4d(
        a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a4_min, a4_max, n_nodes=n_nodes_4d
    )
    i4_5p = integrate_5prime_density_4d(
        a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a4_min, a4_max, n_nodes=n_nodes_4d
    )
    i5 = integrate_buchstab_5d(
        a1_min,
        a1_max,
        a2_min,
        a2_max,
        a3_min,
        a3_max,
        a4_min,
        a4_max,
        a4_min,
        0.5,
        n_nodes=n_nodes_5d,
    )
    rhs = i4_5p + i5
    abs_err = abs(i4 - rhs)
    rel_err = abs_err / max(abs(i4), 1e-15)
    return {
        "i4": i4,
        "i4_5prime": i4_5p,
        "i5": i5,
        "rhs": rhs,
        "abs_err": abs_err,
        "rel_err": rel_err,
    }


def integrate_buchstab_nd(
    bounds: tuple[tuple[float, float], ...],
    *,
    n_nodes: int | None = None,
) -> float:
    """Unified Buchstab density integrator for dimensions d in {1, 2, 3, 4, 5}."""
    d = len(bounds)
    if d == 1:
        return float(integrate_buchstab_1d(bounds[0][0], bounds[0][1]))
    if d == 2:
        return float(
            integrate_buchstab_2d(
                bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1], sum_max=1.0
            )
        )
    if d == 3:
        return float(
            integrate_buchstab_3d(
                bounds[0][0],
                bounds[0][1],
                bounds[1][0],
                bounds[1][1],
                bounds[2][0],
                bounds[2][1],
                n_nodes=12 if n_nodes is None else n_nodes,
            )
        )
    if d == 4:
        return float(
            integrate_buchstab_4d(
                bounds[0][0],
                bounds[0][1],
                bounds[1][0],
                bounds[1][1],
                bounds[2][0],
                bounds[2][1],
                bounds[3][0],
                bounds[3][1],
                n_nodes=10 if n_nodes is None else n_nodes,
            )
        )
    if d == 5:
        return float(
            integrate_buchstab_5d(
                bounds[0][0],
                bounds[0][1],
                bounds[1][0],
                bounds[1][1],
                bounds[2][0],
                bounds[2][1],
                bounds[3][0],
                bounds[3][1],
                bounds[4][0],
                bounds[4][1],
                n_nodes=8 if n_nodes is None else n_nodes,
            )
        )
    raise ValueError(f"Unsupported Buchstab dimension d={d}; expected 1..5.")


# ---------------------------------------------------------------------------
# 2. All-31 Subproduct Legality Auditor & Optional Pointwise Oracle
# ---------------------------------------------------------------------------


def make_subproduct_oracle(
    t_min: float,
    t_max: float,
    *,
    tol: float = 1e-9,
) -> AsymptoticOracle:
    """Construct a pointwise asymptotic oracle checking all 2^d - 1 subset sums in [t_min, t_max]."""
    lo_bound = float(t_min) - tol
    hi_bound = float(t_max) + tol

    def _oracle(pt: tuple[float, ...]) -> bool:
        d = len(pt)
        masks = _SUBPRODUCT_MASKS_BY_DIM.get(d)
        if masks is None:
            masks = tuple(combo for r in range(1, d + 1) for combo in combinations(range(d), r))
        for mask in masks:
            s = sum(pt[i] for i in mask)
            if lo_bound <= s <= hi_bound:
                return True
        return False

    return _oracle


def _box5d_overlaps(
    a: tuple[float, float, float, float, float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float, float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    """Return True if two 5D axis-aligned boxes have positive-measure overlap."""
    for idx in range(0, 10, 2):
        if min(a[idx + 1], b[idx + 1]) - max(a[idx], b[idx]) <= tol:
            return False
    return True


def _sample_box_corners_and_center(
    bounds: tuple[tuple[float, float], ...],
) -> list[tuple[float, ...]]:
    """Return all 2^d corners plus the center point of an axis-aligned d-box."""
    pts = list(product(*bounds))
    center = tuple(0.5 * (lo + hi) for lo, hi in bounds)
    pts.append(center)
    return pts


def check_5d_subproduct_legality(
    bounds: dict[str, float],
    t_min: float,
    t_max: float,
    *,
    tol: float = 1e-6,
    asymptotic_oracle: AsymptoticOracle | None = None,
) -> tuple[bool, list[str], dict[str, tuple[float, float]]]:
    """Check whether at least one of the 31 non-empty subproducts of (a1..a5) lies in [t_min, t_max],
    or whether an optional pointwise `asymptotic_oracle` certifies all corners + midpoint.

    Enumerates all 2^5 - 1 = 31 non-empty subset sums of {a1, a2, a3, a4, a5}.
    Optional `sum_min` / `sum_max` in `bounds` tighten the full 5-sum `a1+a2+a3+a4+a5`.
    """
    lo_vals = (
        float(bounds["a1_min"]),
        float(bounds["a2_min"]),
        float(bounds["a3_min"]),
        float(bounds["a4_min"]),
        float(bounds["a5_min"]),
    )
    hi_vals = (
        float(bounds["a1_max"]),
        float(bounds["a2_max"]),
        float(bounds["a3_max"]),
        float(bounds["a4_max"]),
        float(bounds["a5_max"]),
    )

    ranges: dict[str, tuple[float, float]] = {}
    for mask, name in zip(SUBPRODUCT_MASKS_5D, SUBPRODUCT_NAMES_5D):
        s_lo = sum(lo_vals[i] for i in mask)
        s_hi = sum(hi_vals[i] for i in mask)
        if len(mask) == 5:
            s_lo = max(s_lo, float(bounds.get("sum_min", 0.0)))
            s_hi = min(s_hi, float(bounds.get("sum_max", 1.0)))
        ranges[name] = (s_lo, s_hi)

    matching: list[str] = []
    if t_max > t_min + 1e-9:
        for name in SUBPRODUCT_NAMES_5D:
            lo, hi = ranges[name]
            if hi >= lo - tol and lo >= t_min - tol and hi <= t_max + tol:
                matching.append(name)

    if asymptotic_oracle is not None:
        box_tuple = tuple((lo_vals[i], hi_vals[i]) for i in range(5))
        samples = _sample_box_corners_and_center(box_tuple)
        if all(bool(asymptotic_oracle(pt)) for pt in samples):
            matching.append("asymptotic_oracle")

    return len(matching) > 0, matching, ranges


@dataclass
class Box5DLegalityResult:
    """Result of auditing a 5D role-reversal box against all-31 subproducts and disjointness."""

    legal: bool
    matching_subproducts: list[str]
    subproduct_ranges: dict[str, tuple[float, float]]
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "legal": self.legal,
            "matching_subproducts": list(self.matching_subproducts),
            "subproduct_ranges": {k: [v[0], v[1]] for k, v in self.subproduct_ranges.items()},
            "violations": list(self.violations),
        }


def check_5d_box_legality(
    bounds: dict[str, float],
    t_min: float,
    t_max: float,
    *,
    active_2d_gains: list[tuple[float, float, float, float]] | None = None,
    active_3d_gains: list[tuple[float, float, float, float, float, float]] | None = None,
    active_4d_gains: list[tuple[float, float, float, float, float, float, float, float]] | None = None,
    active_5d_gains: list[tuple[float, float, float, float, float, float, float, float, float, float]] | None = None,
    asymptotic_oracle: AsymptoticOracle | None = None,
    weight_factor: float = 1.0,
    sieve_alpha: float = 0.0,
    tol: float = 1e-6,
) -> Box5DLegalityResult:
    """Audit a 5D role-reversal gain box for all-31 subproduct legality and strict disjointness."""
    violations: list[str] = []
    required_keys = (
        "a1_min", "a1_max",
        "a2_min", "a2_max",
        "a3_min", "a3_max",
        "a4_min", "a4_max",
        "a5_min", "a5_max",
    )
    missing = [k for k in required_keys if k not in bounds]
    if missing:
        return Box5DLegalityResult(
            legal=False,
            matching_subproducts=[],
            subproduct_ranges={},
            violations=[f"Missing 5D bound keys: {missing}."],
        )

    coords = [
        (float(bounds[f"a{i}_min"]), float(bounds[f"a{i}_max"])) for i in range(1, 6)
    ]
    for idx, (lo, hi) in enumerate(coords, start=1):
        if lo < -tol or hi > 0.5 + tol or hi <= lo + 1e-12:
            violations.append(f"Invalid a{idx} bounds [{lo:.6f}, {hi:.6f}].")
        if sieve_alpha > 0.0 and lo < sieve_alpha - tol:
            violations.append(
                f"ILLEGAL 5D BOUND: a{idx}_min={lo:.6f} extends below sieve_alpha={sieve_alpha:.6f}."
            )

    if weight_factor <= 0.0 or weight_factor > 1.0 + tol:
        violations.append(
            f"ILLEGAL 5D GAIN WEIGHT: weight_factor={weight_factor:.6f} must lie in (0, 1.0]."
        )

    ok_sub, matching, ranges = check_5d_subproduct_legality(
        bounds, t_min, t_max, tol=tol, asymptotic_oracle=asymptotic_oracle
    )
    if not ok_sub:
        violations.append(
            f"ILLEGAL 5D ROLE-REVERSAL OUTSIDE TYPE II: none of the 31 subproducts lie "
            f"completely inside [{t_min:.4f}, {t_max:.4f}]."
        )

    proj_2d = (coords[0][0], coords[0][1], coords[1][0], coords[1][1])
    proj_3d = (*proj_2d, coords[2][0], coords[2][1])
    proj_4d = (*proj_3d, coords[3][0], coords[3][1])
    box_5d = (*proj_4d, coords[4][0], coords[4][1])

    if active_2d_gains:
        for idx, b2 in enumerate(active_2d_gains):
            if _box2d_overlaps(proj_2d, b2, tol=tol):
                violations.append(
                    f"OVERLAPPING 5D-VS-2D GAIN: (a1, a2) projection overlaps active 2D gain #{idx}."
                )

    if active_3d_gains:
        for idx, b3 in enumerate(active_3d_gains):
            if _box3d_overlaps(proj_3d, b3, tol=tol):
                violations.append(
                    f"OVERLAPPING 5D-VS-3D GAIN: (a1, a2, a3) projection overlaps active 3D gain #{idx}."
                )

    if active_4d_gains:
        for idx, b4 in enumerate(active_4d_gains):
            if _box4d_overlaps(proj_4d, b4, tol=tol):
                violations.append(
                    f"OVERLAPPING 5D-VS-4D GAIN: (a1..a4) projection overlaps active 4D gain #{idx}."
                )

    if active_5d_gains:
        for idx, b5 in enumerate(active_5d_gains):
            if _box5d_overlaps(box_5d, b5, tol=tol):
                violations.append(
                    f"OVERLAPPING 5D-VS-5D GAIN: 5D box overlaps active 5D gain #{idx}."
                )

    return Box5DLegalityResult(
        legal=len(violations) == 0,
        matching_subproducts=matching,
        subproduct_ranges=ranges,
        violations=violations,
    )


# ---------------------------------------------------------------------------
# 3. Adaptive Boundary-Refining Octree Mesh & Multi-Level Role-Reversal
# ---------------------------------------------------------------------------


@dataclass
class OctreeCell:
    """A single leaf cell in an adaptive Buchstab octree partition."""

    dim: int
    bounds: tuple[tuple[float, float], ...]
    depth: int
    status: str  # CELL_FULLY_LEGAL | CELL_FULLY_ILLEGAL | CELL_BOUNDARY
    matching_subproducts: list[str] = field(default_factory=list)
    integral: float = 0.0

    def to_bounds_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i, (lo, hi) in enumerate(self.bounds, start=1):
            out[f"a{i}_min"] = lo
            out[f"a{i}_max"] = hi
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "bounds": [[lo, hi] for lo, hi in self.bounds],
            "depth": self.depth,
            "status": self.status,
            "matching_subproducts": list(self.matching_subproducts),
            "integral": round(self.integral, 10),
        }


@dataclass
class OctreeRefineResult:
    """Structured output of adaptive boundary-refining octree quadrature in dimension d."""

    dim: int
    root_bounds: tuple[tuple[float, float], ...]
    octree_lo: float
    octree_hi: float
    boundary_mass: float
    illegal_mass: float
    n_leaves: int
    n_fully_legal: int
    n_fully_illegal: int
    n_boundary: int
    n_pruned_infeasible: int
    max_depth_reached: int
    uniform_equiv_cells: int
    cell_savings_ratio: float
    elapsed_seconds: float
    legal_cells: list[OctreeCell] = field(default_factory=list)
    illegal_cells: list[OctreeCell] = field(default_factory=list)
    boundary_cells: list[OctreeCell] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "root_bounds": [[lo, hi] for lo, hi in self.root_bounds],
            "octree_lo": self.octree_lo,
            "octree_hi": self.octree_hi,
            "boundary_mass": self.boundary_mass,
            "illegal_mass": self.illegal_mass,
            "n_leaves": self.n_leaves,
            "n_fully_legal": self.n_fully_legal,
            "n_fully_illegal": self.n_fully_illegal,
            "n_boundary": self.n_boundary,
            "n_pruned_infeasible": self.n_pruned_infeasible,
            "max_depth_reached": self.max_depth_reached,
            "uniform_equiv_cells": self.uniform_equiv_cells,
            "cell_savings_ratio": self.cell_savings_ratio,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass
class RoleReversalRecoveryResult:
    """Multi-level 2D -> 3D -> 4D -> 5D adaptive octree role-reversal recovery result."""

    regime: str
    theta: float
    sieve_alpha: float
    type_i_max: float
    type_ii_window: tuple[float, float]
    main_term_density: float
    base_loss: float
    gain_2d_lo: float
    gain_3d_lo: float
    gain_4d_lo: float
    gain_5d_lo: float
    gain_5d_hi: float
    boundary_mass_5d: float
    net_2d_lo: float
    net_3d_lo: float
    net_4d_lo: float
    net_5d_lo: float
    net_5d_hi: float
    lift_3d_over_2d: float
    lift_4d_over_3d: float
    lift_5d_over_4d: float
    lift_5d_over_3d: float
    leaves_by_dim: dict[int, int]
    legal_leaves_by_dim: dict[int, int]
    boundary_leaves_by_dim: dict[int, int]
    uniform_equiv_by_dim: dict[int, int]
    savings_ratio_by_dim: dict[int, float]
    total_adaptive_leaves: int
    total_uniform_equiv_cells: int
    overall_cell_savings_ratio: float
    elapsed_seconds: float
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["type_ii_window"] = list(self.type_ii_window)
        return data


class AdaptiveBuchstabOctree:
    """Priority-guided adaptive boundary-refining octree for 2D..5D Buchstab regions.

    Bisects ONLY `BOUNDARY` cells (cells straddling the asymptotic-formula boundary),
    pruning simplex-infeasible regions immediately and never splitting `FULLY_LEGAL`
    or `FULLY_ILLEGAL` cells. Produces a certified discretization bracket
    `[octree_lo, octree_hi]` and supports recursive multi-dimension role-reversal recovery.
    """

    def __init__(
        self,
        *,
        t_min: float = 0.0,
        t_max: float = 0.0,
        asymptotic_oracle: AsymptoticOracle | None = None,
        tol: float = 1e-9,
        n_nodes_by_dim: dict[int, int] | None = None,
    ) -> None:
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.asymptotic_oracle = asymptotic_oracle
        self.tol = float(tol)
        self.n_nodes_by_dim: dict[int, int] = {
            2: 12,
            3: 10,
            4: 8,
            5: 7,
        }
        if n_nodes_by_dim:
            self.n_nodes_by_dim.update(n_nodes_by_dim)

    @staticmethod
    def _tighten_simplex_bounds(
        bounds: tuple[tuple[float, float], ...],
        eps: float = 1e-12,
    ) -> tuple[tuple[float, float], ...] | None:
        """Tighten box bounds against the ordered Buchstab simplex:
            a1 <= a2 <= ... <= ad,  a1 + ... + a_{d-1} + 2*ad <= 1.

        Returns tightened bounds or None if the intersection has zero measure.
        """
        d = len(bounds)
        lo = [max(1e-9, float(b[0])) for b in bounds]
        hi = [min(0.5, float(b[1])) for b in bounds]

        # Monotone ordering propagation: a_i >= a_{i-1} and a_i <= a_{i+1}
        for i in range(1, d):
            if lo[i] < lo[i - 1]:
                lo[i] = lo[i - 1]
        for i in range(d - 2, -1, -1):
            if hi[i] > hi[i + 1]:
                hi[i] = hi[i + 1]

        # Simplex sum constraint: sum_{j < d} a_j + 2*a_d <= 1
        # Implies a_k <= (1 - sum_{j < k} lo[j]) / (d - k + 1)
        prefix_lo = 0.0
        for k in range(d):
            rem_count = d - k + 1
            cap = (1.0 - prefix_lo) / rem_count
            if hi[k] > cap:
                hi[k] = cap
            prefix_lo += lo[k]

        # Re-propagate upper caps backward
        for i in range(d - 2, -1, -1):
            if hi[i] > hi[i + 1]:
                hi[i] = hi[i + 1]

        # Check positive measure and minimum simplex sum
        for i in range(d):
            if hi[i] <= lo[i] + eps:
                return None

        min_simplex_sum = sum(lo[:-1]) + 2.0 * lo[-1]
        if min_simplex_sum >= 1.0 - eps:
            return None

        return tuple((lo[i], hi[i]) for i in range(d))

    @staticmethod
    def _estimate_priority(bounds: tuple[tuple[float, float], ...]) -> float:
        """Fast O(d) density-mass proxy for prioritizing high-weight boundary cells."""
        vol = 1.0
        denom = 1.0
        d = len(bounds)
        for i, (lo, hi) in enumerate(bounds):
            w = max(0.0, hi - lo)
            vol *= w
            mid = max(1e-6, 0.5 * (lo + hi))
            denom *= mid * mid if i == d - 1 else mid
        return vol / denom

    def _classify_cell(
        self,
        bounds: tuple[tuple[float, float], ...],
    ) -> tuple[str, list[str]]:
        """Classify a simplex-tightened d-box as FULLY_LEGAL, FULLY_ILLEGAL, or BOUNDARY."""
        d = len(bounds)
        masks = _SUBPRODUCT_MASKS_BY_DIM[d]
        names = _SUBPRODUCT_NAMES_BY_DIM[d]
        tol = self.tol

        # 1. Exact interval arithmetic on Type II window [t_min, t_max]
        has_window = self.t_max > self.t_min + 1e-9
        matching: list[str] = []
        any_overlap = False

        if has_window:
            for mask, name in zip(masks, names):
                s_lo = sum(bounds[i][0] for i in mask)
                s_hi = sum(bounds[i][1] for i in mask)
                if s_lo >= self.t_min - tol and s_hi <= self.t_max + tol:
                    matching.append(name)
                elif s_hi >= self.t_min - tol and s_lo <= self.t_max + tol:
                    any_overlap = True

        if matching:
            return CELL_FULLY_LEGAL, matching

        # 2. Optional custom pointwise asymptotic oracle (e.g. Guth-Maynard / Watt)
        oracle_all_true = False
        oracle_any_true = False
        if self.asymptotic_oracle is not None:
            samples = _sample_box_corners_and_center(bounds)
            n_true = 0
            for pt in samples:
                if self.asymptotic_oracle(pt):
                    n_true += 1
            if n_true == len(samples):
                oracle_all_true = True
            elif n_true > 0:
                oracle_any_true = True

        if oracle_all_true:
            return CELL_FULLY_LEGAL, ["asymptotic_oracle"]

        if any_overlap or oracle_any_true:
            return CELL_BOUNDARY, []

        return CELL_FULLY_ILLEGAL, []

    @staticmethod
    def _choose_split_axis(bounds: tuple[tuple[float, float], ...]) -> int:
        """Choose the widest axis of the tightened box for balanced boundary refinement."""
        best_axis = 0
        best_width = -1.0
        for i, (lo, hi) in enumerate(bounds):
            w = hi - lo
            if w > best_width:
                best_width = w
                best_axis = i
        return best_axis

    def refine(
        self,
        root_bounds: tuple[tuple[float, float], ...],
        *,
        max_depth: int = 12,
        max_cells: int = 512,
        integrate_illegal: bool = False,
    ) -> OctreeRefineResult:
        """Adaptively bisect ONLY boundary cells inside `root_bounds` up to `max_depth`/`max_cells`.

        Returns an `OctreeRefineResult` with strictly safe lower bound `octree_lo`
        (from `FULLY_LEGAL` leaves), upper bound `octree_hi = octree_lo + boundary_mass`,
        and uniform-grid equivalence savings metrics.
        """
        t0 = time.perf_counter()
        d = len(root_bounds)
        n_nodes = self.n_nodes_by_dim.get(d, 8)

        tight_root = self._tighten_simplex_bounds(root_bounds)
        if tight_root is None:
            return OctreeRefineResult(
                dim=d,
                root_bounds=root_bounds,
                octree_lo=0.0,
                octree_hi=0.0,
                boundary_mass=0.0,
                illegal_mass=0.0,
                n_leaves=0,
                n_fully_legal=0,
                n_fully_illegal=0,
                n_boundary=0,
                n_pruned_infeasible=1,
                max_depth_reached=0,
                uniform_equiv_cells=1,
                cell_savings_ratio=1.0,
                elapsed_seconds=time.perf_counter() - t0,
            )

        legal_cells: list[OctreeCell] = []
        illegal_cells: list[OctreeCell] = []
        terminal_boundary: list[OctreeCell] = []
        n_pruned = 0
        max_depth_seen = 0

        # Priority queue of refinable BOUNDARY cells: (-priority, tie_id, depth, tight_bounds)
        pq: list[tuple[float, int, int, tuple[tuple[float, float], ...]]] = []
        counter = 0

        root_status, root_match = self._classify_cell(tight_root)
        if root_status == CELL_FULLY_LEGAL:
            legal_cells.append(
                OctreeCell(dim=d, bounds=tight_root, depth=0, status=CELL_FULLY_LEGAL, matching_subproducts=root_match)
            )
        elif root_status == CELL_FULLY_ILLEGAL:
            illegal_cells.append(
                OctreeCell(dim=d, bounds=tight_root, depth=0, status=CELL_FULLY_ILLEGAL)
            )
        else:
            if max_depth <= 0 or max_cells <= 1:
                terminal_boundary.append(
                    OctreeCell(dim=d, bounds=tight_root, depth=0, status=CELL_BOUNDARY)
                )
            else:
                heapq.heappush(pq, (-self._estimate_priority(tight_root), counter, 0, tight_root))
                counter += 1

        while pq:
            current_leaves = len(legal_cells) + len(illegal_cells) + len(terminal_boundary) + len(pq)
            if current_leaves >= max_cells:
                break

            _, _, depth, cell_bounds = heapq.heappop(pq)
            if depth >= max_depth:
                terminal_boundary.append(
                    OctreeCell(dim=d, bounds=cell_bounds, depth=depth, status=CELL_BOUNDARY)
                )
                continue

            axis = self._choose_split_axis(cell_bounds)
            lo_a, hi_a = cell_bounds[axis]
            mid_a = 0.5 * (lo_a + hi_a)
            if mid_a <= lo_a + 1e-12 or hi_a <= mid_a + 1e-12:
                terminal_boundary.append(
                    OctreeCell(dim=d, bounds=cell_bounds, depth=depth, status=CELL_BOUNDARY)
                )
                continue

            child_depth = depth + 1
            if child_depth > max_depth_seen:
                max_depth_seen = child_depth

            left_raw = cell_bounds[:axis] + ((lo_a, mid_a),) + cell_bounds[axis + 1 :]
            right_raw = cell_bounds[:axis] + ((mid_a, hi_a),) + cell_bounds[axis + 1 :]

            for child_raw in (left_raw, right_raw):
                tight_child = self._tighten_simplex_bounds(child_raw)
                if tight_child is None:
                    n_pruned += 1
                    continue
                status, match = self._classify_cell(tight_child)
                if status == CELL_FULLY_LEGAL:
                    legal_cells.append(
                        OctreeCell(
                            dim=d,
                            bounds=tight_child,
                            depth=child_depth,
                            status=CELL_FULLY_LEGAL,
                            matching_subproducts=match,
                        )
                    )
                elif status == CELL_FULLY_ILLEGAL:
                    illegal_cells.append(
                        OctreeCell(
                            dim=d,
                            bounds=tight_child,
                            depth=child_depth,
                            status=CELL_FULLY_ILLEGAL,
                        )
                    )
                else:
                    if child_depth >= max_depth:
                        terminal_boundary.append(
                            OctreeCell(
                                dim=d,
                                bounds=tight_child,
                                depth=child_depth,
                                status=CELL_BOUNDARY,
                            )
                        )
                    else:
                        heapq.heappush(
                            pq,
                            (-self._estimate_priority(tight_child), counter, child_depth, tight_child),
                        )
                        counter += 1

        # Drain any remaining boundary cells in priority queue
        while pq:
            _, _, depth, cell_bounds = heapq.heappop(pq)
            terminal_boundary.append(
                OctreeCell(dim=d, bounds=cell_bounds, depth=depth, status=CELL_BOUNDARY)
            )

        # Integrate FULLY_LEGAL and BOUNDARY leaves (and optionally FULLY_ILLEGAL)
        octree_lo = 0.0
        for cell in legal_cells:
            val = integrate_buchstab_nd(cell.bounds, n_nodes=n_nodes)
            cell.integral = val
            octree_lo += val

        boundary_mass = 0.0
        for cell in terminal_boundary:
            val = integrate_buchstab_nd(cell.bounds, n_nodes=n_nodes)
            cell.integral = val
            boundary_mass += val

        illegal_mass = 0.0
        if integrate_illegal:
            for cell in illegal_cells:
                val = integrate_buchstab_nd(cell.bounds, n_nodes=n_nodes)
                cell.integral = val
                illegal_mass += val

        octree_hi = octree_lo + boundary_mass
        all_leaves = legal_cells + illegal_cells + terminal_boundary
        n_leaves = len(all_leaves)

        # Compute equivalent uniform-grid cell count needed to match finest leaf resolution
        root_widths = [max(1e-9, hi - lo) for lo, hi in tight_root]
        min_widths = list(root_widths)
        for cell in all_leaves:
            for i, (lo, hi) in enumerate(cell.bounds):
                w = hi - lo
                if 1e-9 < w < min_widths[i]:
                    min_widths[i] = w

        uniform_equiv = 1
        for rw, mw in zip(root_widths, min_widths):
            uniform_equiv *= max(1, int(math.ceil(rw / mw - 1e-9)))

        savings_ratio = float(uniform_equiv) / max(1, n_leaves)

        return OctreeRefineResult(
            dim=d,
            root_bounds=tight_root,
            octree_lo=octree_lo,
            octree_hi=octree_hi,
            boundary_mass=boundary_mass,
            illegal_mass=illegal_mass,
            n_leaves=n_leaves,
            n_fully_legal=len(legal_cells),
            n_fully_illegal=len(illegal_cells),
            n_boundary=len(terminal_boundary),
            n_pruned_infeasible=n_pruned,
            max_depth_reached=max_depth_seen,
            uniform_equiv_cells=uniform_equiv,
            cell_savings_ratio=savings_ratio,
            elapsed_seconds=time.perf_counter() - t0,
            legal_cells=legal_cells,
            illegal_cells=illegal_cells,
            boundary_cells=terminal_boundary,
        )

    def recover_role_reversal(
        self,
        *,
        regime: str,
        theta: float,
        sieve_alpha: float,
        type_i_max: float,
        max_dim: int = 5,
        max_depth_by_dim: dict[int, int] | None = None,
        max_cells_by_dim: dict[int, int] | None = None,
        max_parent_cells_per_dim: int = 64,
    ) -> RoleReversalRecoveryResult:
        """Run hierarchical 2D -> 3D -> 4D -> 5D adaptive octree role-reversal recovery.

        At each dimension d, ONLY discarded cells (`FULLY_ILLEGAL` + uncertified `BOUNDARY`,
        which contribute 0 to the safe lower bound at dimension d) are expanded to dimension d+1.
        This guarantees strict pairwise disjointness across all dimensions 2..5 and zero
        double-counting!
        """
        t0 = time.perf_counter()
        if max_dim not in (2, 3, 4, 5):
            raise ValueError(f"max_dim must be in {{2, 3, 4, 5}}, got {max_dim}.")

        depths = {2: 10, 3: 10, 4: 10, 5: 10}
        if max_depth_by_dim:
            depths.update(max_depth_by_dim)
        budgets = {2: 128, 3: 128, 4: 128, 5: 128}
        if max_cells_by_dim:
            budgets.update(max_cells_by_dim)

        # 1D Buchstab baseline
        s_alpha0 = buchstab_omega(1.0 / sieve_alpha) / sieve_alpha
        i1_full = integrate_buchstab_1d(sieve_alpha, 0.5)
        main_term_density = s_alpha0 - i1_full

        asymptotic_1d: list[tuple[float, float]] = []
        if type_i_max > 1e-9:
            asymptotic_1d.append((0.0, min(0.5, type_i_max)))
        if self.t_max > self.t_min + 1e-9:
            asymptotic_1d.append((self.t_min, self.t_max))
        gaps_1d = _uncovered_subintervals(sieve_alpha, 0.5, asymptotic_1d, tol=1e-7)
        base_loss = sum(integrate_buchstab_1d(lo, hi) for lo, hi in gaps_1d)

        gains_lo: dict[int, float] = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
        bndry_mass: dict[int, float] = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
        leaves_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
        legal_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
        bndry_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
        unif_by_dim: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}

        # Seed dimension 2 roots from uncovered 1D gaps
        current_roots: list[tuple[tuple[float, float], ...]] = [
            ((g_lo, g_hi), (max(sieve_alpha, g_lo), 0.5))
            for g_lo, g_hi in gaps_1d
            if g_hi > g_lo + 1e-7
        ]

        for dim in range(2, max_dim + 1):
            if not current_roots:
                break

            # Cap parent count by estimated priority so runtime stays tight
            if len(current_roots) > max_parent_cells_per_dim:
                current_roots.sort(key=self._estimate_priority, reverse=True)
                current_roots = current_roots[:max_parent_cells_per_dim]

            per_root_budget = max(16, budgets[dim] // max(1, len(current_roots)))
            next_roots: list[tuple[tuple[float, float], ...]] = []

            for root in current_roots:
                res = self.refine(
                    root,
                    max_depth=depths[dim],
                    max_cells=per_root_budget,
                    integrate_illegal=False,
                )
                gains_lo[dim] += res.octree_lo
                bndry_mass[dim] += res.boundary_mass
                leaves_by_dim[dim] += res.n_leaves
                legal_by_dim[dim] += res.n_fully_legal
                bndry_by_dim[dim] += res.n_boundary
                unif_by_dim[dim] += res.uniform_equiv_cells

                # Pass ONLY discarded cells (FULLY_ILLEGAL + BOUNDARY) to dimension d + 1
                if dim < max_dim:
                    for disc in (*res.illegal_cells, *res.boundary_cells):
                        last_lo = disc.bounds[-1][0]
                        next_root = disc.bounds + ((last_lo, 0.5),)
                        if self._tighten_simplex_bounds(next_root) is not None:
                            next_roots.append(next_root)

            current_roots = next_roots

        net_2d = main_term_density - base_loss + gains_lo[2]
        net_3d = net_2d + gains_lo[3]
        net_4d = net_3d + gains_lo[4]
        net_5d_lo = net_4d + gains_lo[5]
        net_5d_hi = net_5d_lo + bndry_mass[5]

        savings_by_dim = {
            dim: (float(unif_by_dim[dim]) / leaves_by_dim[dim] if leaves_by_dim[dim] > 0 else 1.0)
            for dim in (2, 3, 4, 5)
        }
        total_leaves = sum(leaves_by_dim.values())
        total_unif = sum(unif_by_dim.values())
        overall_savings = float(total_unif) / max(1, total_leaves)

        elapsed = time.perf_counter() - t0
        diagnostics = [
            f"Adaptive 2D..{max_dim}D Octree ({elapsed:.3f}s): "
            f"main={main_term_density:.6f}, loss={base_loss:.6f}, "
            f"gains=(2D:{gains_lo[2]:.6f}, 3D:{gains_lo[3]:.6f}, "
            f"4D:{gains_lo[4]:.6f}, 5D:[{gains_lo[5]:.6f}, {gains_lo[5] + bndry_mass[5]:.6f}]).",
            f"Net lower bounds: 2D={net_2d:.6f}, 3D={net_3d:.6f}, 4D={net_4d:.6f}, "
            f"5D=[{net_5d_lo:.6f}, {net_5d_hi:.6f}].",
            f"Cells: adaptive={total_leaves} vs uniform_equiv={total_unif} "
            f"({overall_savings:.1f}x cell savings).",
        ]

        return RoleReversalRecoveryResult(
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=type_i_max,
            type_ii_window=(self.t_min, self.t_max),
            main_term_density=main_term_density,
            base_loss=base_loss,
            gain_2d_lo=gains_lo[2],
            gain_3d_lo=gains_lo[3],
            gain_4d_lo=gains_lo[4],
            gain_5d_lo=gains_lo[5],
            gain_5d_hi=gains_lo[5] + bndry_mass[5],
            boundary_mass_5d=bndry_mass[5],
            net_2d_lo=net_2d,
            net_3d_lo=net_3d,
            net_4d_lo=net_4d,
            net_5d_lo=net_5d_lo,
            net_5d_hi=net_5d_hi,
            lift_3d_over_2d=gains_lo[3],
            lift_4d_over_3d=gains_lo[4],
            lift_5d_over_4d=gains_lo[5],
            lift_5d_over_3d=gains_lo[4] + gains_lo[5],
            leaves_by_dim=leaves_by_dim,
            legal_leaves_by_dim=legal_by_dim,
            boundary_leaves_by_dim=bndry_by_dim,
            uniform_equiv_by_dim=unif_by_dim,
            savings_ratio_by_dim=savings_by_dim,
            total_adaptive_leaves=total_leaves,
            total_uniform_equiv_cells=total_unif,
            overall_cell_savings_ratio=overall_savings,
            elapsed_seconds=elapsed,
            diagnostics=diagnostics,
        )


def run_uniform_grid_4d_baseline(
    *,
    sieve_alpha: float,
    type_i_max: float,
    t_min: float,
    t_max: float,
    n_per_axis: int = 4,
    n_nodes_4d: int = 8,
) -> dict[str, Any]:
    """Compute a uniform-grid 4D baseline (no adaptive refinement, no 5D) for comparison."""
    t0 = time.perf_counter()
    s_alpha0 = buchstab_omega(1.0 / sieve_alpha) / sieve_alpha
    i1_full = integrate_buchstab_1d(sieve_alpha, 0.5)
    main_term_density = s_alpha0 - i1_full

    asymptotic_1d: list[tuple[float, float]] = []
    if type_i_max > 1e-9:
        asymptotic_1d.append((0.0, min(0.5, type_i_max)))
    if t_max > t_min + 1e-9:
        asymptotic_1d.append((t_min, t_max))
    gaps_1d = _uncovered_subintervals(sieve_alpha, 0.5, asymptotic_1d, tol=1e-7)
    base_loss = sum(integrate_buchstab_1d(lo, hi) for lo, hi in gaps_1d)

    octree_checker = AdaptiveBuchstabOctree(t_min=t_min, t_max=t_max)
    gain_2d = 0.0
    gain_3d = 0.0
    gain_4d = 0.0
    total_cells = 0

    for g_lo, g_hi in gaps_1d:
        xs = np.linspace(g_lo, g_hi, n_per_axis + 1)
        for i in range(n_per_axis):
            x0, x1 = float(xs[i]), float(xs[i + 1])
            y_hi_all = min(0.5, 0.5 * (1.0 - x0))
            if y_hi_all <= max(sieve_alpha, x0) + 1e-7:
                continue
            ys = np.linspace(max(sieve_alpha, x0), y_hi_all, n_per_axis + 1)
            for j in range(n_per_axis):
                y0, y1 = float(ys[j]), float(ys[j + 1])
                b2 = octree_checker._tighten_simplex_bounds(((x0, x1), (y0, y1)))
                if b2 is None:
                    continue
                total_cells += 1
                st2, _ = octree_checker._classify_cell(b2)
                if st2 == CELL_FULLY_LEGAL:
                    gain_2d += integrate_buchstab_nd(b2)
                    continue
                z_hi_all = min(0.5, 0.5 * (1.0 - b2[0][0] - b2[1][0]))
                if z_hi_all <= b2[1][0] + 1e-7:
                    continue
                zs = np.linspace(b2[1][0], z_hi_all, n_per_axis + 1)
                for k in range(n_per_axis):
                    z0, z1 = float(zs[k]), float(zs[k + 1])
                    b3 = octree_checker._tighten_simplex_bounds((b2[0], b2[1], (z0, z1)))
                    if b3 is None:
                        continue
                    total_cells += 1
                    st3, _ = octree_checker._classify_cell(b3)
                    if st3 == CELL_FULLY_LEGAL:
                        gain_3d += integrate_buchstab_nd(b3, n_nodes=10)
                        continue
                    v_hi_all = min(0.5, 0.5 * (1.0 - b3[0][0] - b3[1][0] - b3[2][0]))
                    if v_hi_all <= b3[2][0] + 1e-7:
                        continue
                    vs = np.linspace(b3[2][0], v_hi_all, n_per_axis + 1)
                    for m in range(n_per_axis):
                        v0, v1 = float(vs[m]), float(vs[m + 1])
                        b4 = octree_checker._tighten_simplex_bounds((b3[0], b3[1], b3[2], (v0, v1)))
                        if b4 is None:
                            continue
                        total_cells += 1
                        st4, _ = octree_checker._classify_cell(b4)
                        if st4 == CELL_FULLY_LEGAL:
                            gain_4d += integrate_buchstab_nd(b4, n_nodes=n_nodes_4d)

    net_4d = main_term_density - base_loss + gain_2d + gain_3d + gain_4d
    return {
        "main_term_density": main_term_density,
        "base_loss": base_loss,
        "gain_2d": gain_2d,
        "gain_3d": gain_3d,
        "gain_4d": gain_4d,
        "net_4d_uniform": net_4d,
        "total_cells": total_cells,
        "elapsed_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 4. Phase 14 Benchmark & Markdown Report Generator
# ---------------------------------------------------------------------------


BHP_5PRIME_BENCHMARK_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "label": "BHP_5prime_theta_0.525",
        "regime": "Baker_Harman_Pintz_2001 (5-prime narrow Type II)",
        "theta": 0.525,
        "sieve_alpha": 0.075,
        "type_i_max": 0.075,
        "t_min": 0.365,
        "t_max": 0.635,
    },
    {
        "label": "BHP_5prime_theta_0.524",
        "regime": "Baker_Harman_Pintz_2001 (5-prime narrow Type II)",
        "theta": 0.524,
        "sieve_alpha": 0.074,
        "type_i_max": 0.074,
        "t_min": 0.372,
        "t_max": 0.628,
    },
    {
        "label": "BHP_5prime_theta_0.520",
        "regime": "Baker_Harman_Pintz_2001 (5-prime narrow Type II)",
        "theta": 0.520,
        "sieve_alpha": 0.070,
        "type_i_max": 0.070,
        "t_min": 0.390,
        "t_max": 0.610,
    },
)


def run_phase14_benchmark(
    *,
    max_depth: int = 10,
    max_cells: int = 192,
) -> dict[str, Any]:
    """Run the full Phase 14 Workstream 2 verification and benchmark suite."""
    # 1. Verify 4D -> 5D Buchstab recursion identity on 5 diverse boxes
    recursion_boxes = [
        ("Box A (small 5-prime)", (0.06, 0.09, 0.08, 0.11, 0.09, 0.13, 0.10, 0.16), 10, 10),
        ("Box B (mid 5-prime)", (0.08, 0.12, 0.09, 0.14, 0.10, 0.15, 0.11, 0.18), 10, 10),
        ("Box C (crosses u=2 kink)", (0.05, 0.08, 0.07, 0.10, 0.08, 0.12, 0.09, 0.28), 10, 10),
        ("Box D (BHP deep 5-prime)", (0.075, 0.095, 0.075, 0.10, 0.075, 0.105, 0.075, 0.11), 10, 10),
        ("Box E (ordered-disjoint 12/8)", (0.06, 0.08, 0.08, 0.10, 0.10, 0.12, 0.12, 0.16), 12, 8),
    ]
    recursion_checks: list[dict[str, Any]] = []
    for name, b, n4, n5 in recursion_boxes:
        chk = verify_4d_to_5d_recursion_identity(*b, n_nodes_4d=n4, n_nodes_5d=n5)
        chk["name"] = name
        chk["bounds"] = list(b)
        recursion_checks.append(chk)

    # 2. BHP 5-prime adaptive octree vs 4D uniform grid vs 3D tree
    bhp_rows: list[dict[str, Any]] = []
    for cfg in BHP_5PRIME_BENCHMARK_CONFIGS:
        octree = AdaptiveBuchstabOctree(t_min=cfg["t_min"], t_max=cfg["t_max"])
        rec = octree.recover_role_reversal(
            regime=cfg["regime"],
            theta=cfg["theta"],
            sieve_alpha=cfg["sieve_alpha"],
            type_i_max=cfg["type_i_max"],
            max_dim=5,
            max_depth_by_dim={2: max_depth, 3: max_depth, 4: max_depth, 5: max_depth},
            max_cells_by_dim={2: max_cells, 3: max_cells, 4: max_cells, 5: max_cells},
        )
        unif4 = run_uniform_grid_4d_baseline(
            sieve_alpha=cfg["sieve_alpha"],
            type_i_max=cfg["type_i_max"],
            t_min=cfg["t_min"],
            t_max=cfg["t_max"],
            n_per_axis=4,
        )
        bhp_rows.append(
            {
                "label": cfg["label"],
                "theta": cfg["theta"],
                "sieve_alpha": cfg["sieve_alpha"],
                "type_ii_window": [cfg["t_min"], cfg["t_max"]],
                "adaptive": rec.to_dict(),
                "uniform_4d": unif4,
                "gain_5d_over_uniform_4d": rec.net_5d_lo - unif4["net_4d_uniform"],
                "gain_5d_over_3d_tree": rec.net_5d_lo - rec.net_3d_lo,
            }
        )

    # 3. Standard Z3-certified Short-Interval Regimes at theta = 0.525, 0.524, 0.520
    checker = ShortIntervalZ3Checker()
    z3_rows: list[dict[str, Any]] = []
    for regime in ("Baker_Harman_Pintz_2001", "HeathBrown_Iwaniec_1979"):
        if regime not in SHORT_INTERVAL_REGIMES:
            continue
        for theta in (0.525, 0.524, 0.520):
            zb = checker.check_bounds(regime, theta)
            t_min = zb.type_ii_min if zb.type_ii_feasible else 0.0
            t_max = zb.type_ii_max if zb.type_ii_feasible else 0.0
            octree = AdaptiveBuchstabOctree(t_min=t_min, t_max=t_max)
            rec = octree.recover_role_reversal(
                regime=regime,
                theta=theta,
                sieve_alpha=zb.type_i_max,
                type_i_max=zb.type_i_max,
                max_dim=5,
                max_depth_by_dim={2: 8, 3: 8, 4: 8, 5: 8},
                max_cells_by_dim={2: 96, 3: 96, 4: 96, 5: 96},
            )
            z3_rows.append(rec.to_dict())

    return {
        "recursion_checks": recursion_checks,
        "bhp_5prime_benchmarks": bhp_rows,
        "z3_standard_benchmarks": z3_rows,
    }


def generate_phase14_report(
    output_path: str | Path = "results/phase14/harman_5d_adaptive_report.md",
    *,
    max_depth: int = 10,
    max_cells: int = 192,
) -> dict[str, Any]:
    """Run benchmarks and write `results/phase14/harman_5d_adaptive_report.md`."""
    data = run_phase14_benchmark(max_depth=max_depth, max_cells=max_cells)

    lines: list[str] = [
        "# Phase 14 Workstream 2: 5D Adaptive Buchstab Octree & Role-Reversal Engine Report",
        "",
        "## 1. Exact 4D -> 5D Buchstab Recursion Identity Verification",
        "",
        "Verifies `I_4(R_1234) == I_{4, 5-prime}(R_1234) + I_5(R_1234 x [a4_min, 0.5])` to `< 1e-5`:",
        "",
        "| Test Box | `I_4` | `I_{4, 5-prime}` | `I_5` | `I_{4, 5p} + I_5` | Abs Error | Rel Error | Pass (<1e-5)? |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for chk in data["recursion_checks"]:
        passed = "PASS" if chk["abs_err"] < 1e-5 else "FAIL"
        lines.append(
            f"| {chk['name']} | {chk['i4']:.8f} | {chk['i4_5prime']:.8f} | {chk['i5']:.8f} "
            f"| {chk['rhs']:.8f} | {chk['abs_err']:.2e} | {chk['rel_err']:.2e} | {passed} |"
        )

    lines.extend(
        [
            "",
            "## 2. 5D Adaptive Octree Recovery vs 4D Uniform Grid & 3D Trees (BHP Narrow Type II)",
            "",
            "Evaluates BHP (`theta = 0.525`), `theta = 0.524`, and `theta = 0.520` with all "
            "`2^5 - 1 = 31` subproduct legality checks and recursive role-reversal recovery on discarded cells:",
            "",
            "| theta | Type II Window | 3D Tree Net | 4D Uniform Net | 4D Adaptive Net | 5D Adaptive `[lo, hi]` | 5D Gain vs 4D Unif | 5D Gain vs 3D | Adaptive Leaves | Uniform Equiv | Cell Savings |",
            "| ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in data["bhp_5prime_benchmarks"]:
        ad = row["adaptive"]
        u4 = row["uniform_4d"]
        tw = row["type_ii_window"]
        lines.append(
            f"| {row['theta']:.3f} | [{tw[0]:.3f}, {tw[1]:.3f}] "
            f"| {ad['net_3d_lo']:.6f} | {u4['net_4d_uniform']:.6f} | {ad['net_4d_lo']:.6f} "
            f"| [{ad['net_5d_lo']:.6f}, {ad['net_5d_hi']:.6f}] "
            f"| +{row['gain_5d_over_uniform_4d']:.6f} | +{row['gain_5d_over_3d_tree']:.6f} "
            f"| {ad['total_adaptive_leaves']} | {ad['total_uniform_equiv_cells']:,} "
            f"| {ad['overall_cell_savings_ratio']:.1f}x |"
        )

    lines.extend(
        [
            "",
            "### Per-Dimension Adaptive Recovery Breakdown (BHP 5-Prime Regime)",
            "",
            "| theta | 2D Gain | 3D Gain | 4D Gain | 5D Gain `[lo, hi]` | 5D Leaves | 5D Uniform Equiv | 5D Savings |",
            "| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for row in data["bhp_5prime_benchmarks"]:
        ad = row["adaptive"]
        lines.append(
            f"| {row['theta']:.3f} | +{ad['gain_2d_lo']:.6f} | +{ad['gain_3d_lo']:.6f} "
            f"| +{ad['gain_4d_lo']:.6f} | [+{ad['gain_5d_lo']:.6f}, +{ad['gain_5d_hi']:.6f}] "
            f"| {ad['leaves_by_dim'][5]} | {ad['uniform_equiv_by_dim'][5]:,} "
            f"| {ad['savings_ratio_by_dim'][5]:.1f}x |"
        )

    lines.extend(
        [
            "",
            "## 3. Standard Z3-Certified Short-Interval Regimes (`ShortIntervalZ3Checker`)",
            "",
            "| Regime | theta | `alpha_I` | Type II Window | 2D Net | 3D Net | 4D Net | 5D Net `[lo, hi]` | Adaptive Leaves | Cell Savings |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for ad in data["z3_standard_benchmarks"]:
        tw = ad["type_ii_window"]
        lines.append(
            f"| `{ad['regime']}` | {ad['theta']:.3f} | {ad['type_i_max']:.3f} "
            f"| [{tw[0]:.3f}, {tw[1]:.3f}] | {ad['net_2d_lo']:.6f} | {ad['net_3d_lo']:.6f} "
            f"| {ad['net_4d_lo']:.6f} | [{ad['net_5d_lo']:.6f}, {ad['net_5d_hi']:.6f}] "
            f"| {ad['total_adaptive_leaves']} | {ad['overall_cell_savings_ratio']:.1f}x |"
        )

    lines.append("")
    report_text = "\n".join(lines)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    data["report_path"] = str(out)
    data["markdown"] = report_text
    return data


if __name__ == "__main__":
    result = generate_phase14_report()
    print(result["markdown"])
