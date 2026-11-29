"""Phase 11 Workstream 2: Continuous LP & 4D Adaptive Harman Buchstab Solver.

Implements:
1. Fast Vectorized 4D Buchstab Quadrature (`integrate_buchstab_4d`, `integrate_4prime_density_3d`):
   Computes the ordered 4-prime-factor Buchstab density integral over
   a1 <= a2 <= a3 <= a4, a1 + a2 + a3 + 2*a4 <= 1:

       I_4(R) = iiiint_R omega((1 - a1 - a2 - a3 - a4) / a4) / (a1 * a2 * a3 * a4^2) da4 da3 da2 da1

   normalized identically to `integrate_buchstab_1d`, `integrate_buchstab_2d`, and
   `integrate_buchstab_3d` so that the exact 3D -> 4D Buchstab recursion identity holds:

       I_3(R_123) == I_{3,4-prime}(R_123) + I_4(R_123 x [a3, (1 - a1 - a2 - a3)/2]).

   Uses vectorized Gauss-Legendre quadrature with active-cell filtering and automatic
   2-panel splitting at the u = 2 derivative discontinuity a4 = (1 - a1 - a2 - a3) / 3.
2. 4D Role-Reversal Legality Auditor (`check_4d_subproduct_legality`, `check_4d_box_legality`):
   Checks all 2^4 - 1 = 15 non-empty subset sums of {a1, a2, a3, a4} against the
   Z3-certified Type II window [t_min, t_max], and enforces strict disjointness from
   all active 2D, 3D, and 4D gain projections.
3. Global Harman Buchstab Linear Program Solver (`HarmanLPSolver`, `HarmanLPResult`):
   Uses `scipy.optimize.linprog(..., method="highs")` to jointly optimize continuous
   cell weights w_c in [0, 1] across a hierarchical adaptive partition of legal 2D, 3D,
   and 4D cells subject to exact nested packing constraints w_{c2} + w_{c3} + w_{c4} <= 1
   and strict parity-honesty. Evaluates Short-Interval Primes (with minimum theta* search),
   Chen p + 2 = P_2, and Twin Primes (coupled to `DispersionToHarmanBridge`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from hl1_harness.coupled_harman import CertifiedTypeIIWindow, DispersionToHarmanBridge
from hl1_harness.harman_3d_trees import (
    _box2d_overlaps,
    _box3d_overlaps,
    _leggauss_cached,
    buchstab_omega_vec,
    check_3d_subproduct_legality,
    integrate_buchstab_3d,
)
from hl1_harness.harman_sieve import (
    E_NEG_GAMMA,
    _uncovered_subintervals,
    buchstab_omega,
    integrate_buchstab_1d,
    integrate_buchstab_2d,
    linear_sieve_f,
)
from hl1_harness.short_interval_primes import (
    SHORT_INTERVAL_REGIMES,
    ShortIntervalZ3Checker,
)

SUBPRODUCT_NAMES_4D: tuple[str, ...] = (
    "a1",
    "a2",
    "a3",
    "a4",
    "a1+a2",
    "a1+a3",
    "a1+a4",
    "a2+a3",
    "a2+a4",
    "a3+a4",
    "a1+a2+a3",
    "a1+a2+a4",
    "a1+a3+a4",
    "a2+a3+a4",
    "a1+a2+a3+a4",
)

DEFAULT_SHORT_INTERVAL_REGIMES: tuple[str, ...] = (
    "HeathBrown_Iwaniec_1979",
    "Watt_Harman_1995",
    "Baker_Harman_Pintz_2001",
)

DEFAULT_SHORT_INTERVAL_THETAS: tuple[float, ...] = (0.520, 0.525, 0.535)


# ---------------------------------------------------------------------------
# 1. Fast Vectorized 4D Buchstab Quadrature & 3D->4D Recursion Counterpart
# ---------------------------------------------------------------------------


def integrate_buchstab_4d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    a4_min: float,
    a4_max: float,
    *,
    sum_min: float = 0.0,
    sum_max: float = 1.0,
    n_nodes: int = 10,
) -> float:
    """Compute the 4D Buchstab density integral over ordered variables a1 <= a2 <= a3 <= a4.

    Computes:
        I_4 = iiiint omega((1 - a1 - a2 - a3 - a4) / a4) / (a1 * a2 * a3 * a4^2) da4 da3 da2 da1

    Subject to:
        a1_min <= a1 <= min(a1_max, 1/5),
        max(a2_min, a1) <= a2 <= min(a2_max, (1 - a1) / 4),
        max(a3_min, a2) <= a3 <= min(a3_max, (1 - a1 - a2) / 3),
        max(a4_min, a3, sum_min - s123) <= a4 <= min(a4_max, (1 - s123) / 2, sum_max - s123),
    where s123 = a1 + a2 + a3.

    Uses vectorized Gauss-Legendre quadrature with active-cell compaction before expanding
    the 4th dimension and automatic 2-panel splitting at the u = 2 derivative discontinuity
    a4* = (1 - a1 - a2 - a3) / 3.
    """
    if (
        a1_max <= a1_min
        or a2_max <= a2_min
        or a3_max <= a3_min
        or a4_max <= a4_min
        or sum_max <= sum_min
    ):
        return 0.0

    lo1 = max(1e-9, float(a1_min))
    hi1 = min(0.2, float(a1_max), float(a2_max), float(a3_max), float(a4_max))
    if hi1 <= lo1 + 1e-15:
        return 0.0

    t, w = _leggauss_cached(n_nodes)

    # Dimension 1: a1 shape (N,)
    da1 = hi1 - lo1
    a1 = lo1 + da1 * t
    w1 = da1 * w

    # Dimension 2: a2 in [max(a2_min, a1), min(a2_max, a3_max, a4_max, (1 - a1) / 4)]
    a2_cap = min(float(a2_max), float(a3_max), float(a4_max))
    lo2 = np.maximum(float(a2_min), a1)
    hi2 = np.minimum(a2_cap, 0.25 * (1.0 - a1))
    da2 = np.maximum(0.0, hi2 - lo2)
    if not np.any(da2 > 1e-15):
        return 0.0

    a1_2d = a1[:, None]  # (N, 1)
    a2_2d = lo2[:, None] + da2[:, None] * t[None, :]  # (N, N)
    w12 = (w1 * da2)[:, None] * w[None, :]  # (N, N)

    # Dimension 3: a3 in [max(a3_min, a2), min(a3_max, a4_max, (1 - a1 - a2) / 3)]
    s12 = a1_2d + a2_2d
    a3_cap = min(float(a3_max), float(a4_max))
    lo3 = np.maximum(float(a3_min), a2_2d)
    hi3 = np.minimum(a3_cap, (1.0 - s12) / 3.0)
    da3 = np.where(da2[:, None] > 1e-15, np.maximum(0.0, hi3 - lo3), 0.0)
    if not np.any(da3 > 1e-15):
        return 0.0

    # Broadcast to (N, N, N)
    a1_3d = np.broadcast_to(a1_2d[:, :, None], (n_nodes, n_nodes, n_nodes))
    a2_3d = np.broadcast_to(a2_2d[:, :, None], (n_nodes, n_nodes, n_nodes))
    a3_3d = lo3[:, :, None] + da3[:, :, None] * t[None, None, :]
    w123 = (w12 * da3)[:, :, None] * w[None, None, :]

    # Dimension 4 bounds on (N, N, N)
    s123 = a1_3d + a2_3d + a3_3d
    lo4 = np.maximum(np.maximum(float(a4_min), a3_3d), float(sum_min) - s123)
    hi4 = np.minimum(
        np.minimum(float(a4_max), 0.5 * (1.0 - s123)),
        float(sum_max) - s123,
    )
    active = (hi4 > lo4 + 1e-15) & (da3[:, :, None] > 1e-15)
    if not np.any(active):
        return 0.0

    # Compact active 3D quadrature points to 1D (M,) before expanding 4th dimension (M, N)
    a1_act = a1_3d[active]
    a2_act = a2_3d[active]
    a3_act = a3_3d[active]
    s123_act = s123[active]
    w123_act = w123[active]
    lo4_act = lo4[active]
    hi4_act = hi4[active]

    # Split innermost a4 interval at u = 2 derivative discontinuity: a4* = (1 - s123) / 3
    a4_split = (1.0 - s123_act) / 3.0
    mid4_act = np.clip(a4_split, lo4_act, hi4_act)

    inv_a123 = 1.0 / (a1_act * a2_act * a3_act)
    total = 0.0

    for p_lo, p_hi in ((lo4_act, mid4_act), (mid4_act, hi4_act)):
        dp = p_hi - p_lo
        pmask = dp > 1e-15
        if not np.any(pmask):
            continue
        p_lo_m = p_lo[pmask]
        dp_m = dp[pmask]
        s123_m = s123_act[pmask]
        w_base_m = (w123_act[pmask] * dp_m * inv_a123[pmask])[:, None]

        # Expand to (M_active, N)
        a4 = p_lo_m[:, None] + dp_m[:, None] * t[None, :]
        u = (1.0 - s123_m[:, None] - a4) / a4
        om = buchstab_omega_vec(u)
        integrand = om / (a4 * a4)
        total += float(np.sum(integrand * w_base_m * w[None, :]))

    return float(total)


def integrate_4prime_density_3d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    *,
    sum_max: float = 1.0,
    n_nodes: int = 16,
) -> float:
    """Compute the 4-prime density integral iiint da3 da2 da1 / (a1 * a2 * a3 * (1 - a1 - a2 - a3)).

    Satisfies the exact 3D -> 4D Buchstab recursion identity on any 3D box R_123:
        integrate_buchstab_3d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max)
        == integrate_4prime_density_3d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max)
           + integrate_buchstab_4d(a1_min, a1_max, a2_min, a2_max, a3_min, a3_max, a3_min, 0.5)
    """
    if a1_max <= a1_min or a2_max <= a2_min or a3_max <= a3_min:
        return 0.0
    lo1 = max(1e-9, float(a1_min))
    hi1 = min(0.25, float(a1_max), float(a2_max), float(a3_max))
    if hi1 <= lo1 + 1e-15:
        return 0.0

    t, w = _leggauss_cached(n_nodes)
    da1 = hi1 - lo1
    a1 = lo1 + da1 * t
    w1 = da1 * w

    lo2 = np.maximum(float(a2_min), a1)
    hi2 = np.minimum(np.minimum(float(a2_max), float(a3_max)), (1.0 - a1) / 3.0)
    da2 = np.maximum(0.0, hi2 - lo2)
    if not np.any(da2 > 1e-15):
        return 0.0

    a1_2d = a1[:, None]
    a2_2d = lo2[:, None] + da2[:, None] * t[None, :]
    w12 = (w1 * da2)[:, None] * w[None, :]

    s12 = a1_2d + a2_2d
    lo3 = np.maximum(float(a3_min), a2_2d)
    hi3 = np.minimum(np.minimum(float(a3_max), 0.5 * (1.0 - s12)), float(sum_max) - s12)
    da3 = np.where(da2[:, None] > 1e-15, np.maximum(0.0, hi3 - lo3), 0.0)
    if not np.any(da3 > 1e-15):
        return 0.0

    a3 = lo3[:, :, None] + da3[:, :, None] * t[None, None, :]
    rem = 1.0 - s12[:, :, None] - a3
    safe_rem = np.where(rem > 1e-12, rem, 1.0)
    denom = a1_2d[:, :, None] * a2_2d[:, :, None] * np.where(a3 > 1e-12, a3, 1.0) * safe_rem
    integrand = np.where((da3[:, :, None] > 1e-15) & (rem > 1e-12), 1.0 / denom, 0.0)
    weights = (w12 * da3)[:, :, None] * w[None, None, :]
    return float(np.sum(integrand * weights))


# ---------------------------------------------------------------------------
# 2. 4D Role-Reversal Legality Auditor (15 Subproducts + Disjointness)
# ---------------------------------------------------------------------------


@dataclass
class Box4DLegalityResult:
    """Result of auditing a 4D role-reversal box against Type II and disjointness rules."""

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


def _box4d_overlaps(
    a: tuple[float, float, float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    """Return True if two 4D axis-aligned boxes have positive-measure overlap."""
    ov1 = min(a[1], b[1]) - max(a[0], b[0])
    ov2 = min(a[3], b[3]) - max(a[2], b[2])
    ov3 = min(a[5], b[5]) - max(a[4], b[4])
    ov4 = min(a[7], b[7]) - max(a[6], b[6])
    return ov1 > tol and ov2 > tol and ov3 > tol and ov4 > tol


def check_4d_subproduct_legality(
    bounds: dict[str, float],
    t_min: float,
    t_max: float,
    *,
    tol: float = 1e-6,
) -> tuple[bool, list[str], dict[str, tuple[float, float]]]:
    """Check whether at least one of the 15 non-empty subproducts of (a1, a2, a3, a4) lies in [t_min, t_max].

    The 15 non-empty subproducts are all non-empty subset sums of {a1, a2, a3, a4}:
        a1, a2, a3, a4,
        a1+a2, a1+a3, a1+a4, a2+a3, a2+a4, a3+a4,
        a1+a2+a3, a1+a2+a4, a1+a3+a4, a2+a3+a4,
        a1+a2+a3+a4.

    Optional `sum_min` / `sum_max` in `bounds` tighten the full 4-sum `a1+a2+a3+a4`.
    """
    a1_lo, a1_hi = float(bounds["a1_min"]), float(bounds["a1_max"])
    a2_lo, a2_hi = float(bounds["a2_min"]), float(bounds["a2_max"])
    a3_lo, a3_hi = float(bounds["a3_min"]), float(bounds["a3_max"])
    a4_lo, a4_hi = float(bounds["a4_min"]), float(bounds["a4_max"])

    raw_s4_lo = a1_lo + a2_lo + a3_lo + a4_lo
    raw_s4_hi = a1_hi + a2_hi + a3_hi + a4_hi
    eff_s4_lo = max(raw_s4_lo, float(bounds.get("sum_min", 0.0)))
    eff_s4_hi = min(raw_s4_hi, float(bounds.get("sum_max", 1.0)))

    ranges: dict[str, tuple[float, float]] = {
        "a1": (a1_lo, a1_hi),
        "a2": (a2_lo, a2_hi),
        "a3": (a3_lo, a3_hi),
        "a4": (a4_lo, a4_hi),
        "a1+a2": (a1_lo + a2_lo, a1_hi + a2_hi),
        "a1+a3": (a1_lo + a3_lo, a1_hi + a3_hi),
        "a1+a4": (a1_lo + a4_lo, a1_hi + a4_hi),
        "a2+a3": (a2_lo + a3_lo, a2_hi + a3_hi),
        "a2+a4": (a2_lo + a4_lo, a2_hi + a4_hi),
        "a3+a4": (a3_lo + a4_lo, a3_hi + a4_hi),
        "a1+a2+a3": (a1_lo + a2_lo + a3_lo, a1_hi + a2_hi + a3_hi),
        "a1+a2+a4": (a1_lo + a2_lo + a4_lo, a1_hi + a2_hi + a4_hi),
        "a1+a3+a4": (a1_lo + a3_lo + a4_lo, a1_hi + a3_hi + a4_hi),
        "a2+a3+a4": (a2_lo + a3_lo + a4_lo, a2_hi + a3_hi + a4_hi),
        "a1+a2+a3+a4": (eff_s4_lo, eff_s4_hi),
    }

    if t_max <= t_min + 1e-9:
        return False, [], ranges

    matching: list[str] = []
    for name in SUBPRODUCT_NAMES_4D:
        lo, hi = ranges[name]
        if hi >= lo - tol and lo >= t_min - tol and hi <= t_max + tol:
            matching.append(name)

    return len(matching) > 0, matching, ranges


def check_4d_box_legality(
    bounds: dict[str, float],
    t_min: float,
    t_max: float,
    *,
    active_2d_gains: list[tuple[float, float, float, float]] | None = None,
    active_3d_gains: list[tuple[float, float, float, float, float, float]] | None = None,
    active_4d_gains: list[tuple[float, float, float, float, float, float, float, float]] | None = None,
    weight_factor: float = 1.0,
    sieve_alpha: float = 0.0,
    tol: float = 1e-6,
) -> Box4DLegalityResult:
    """Audit a 4D role-reversal gain box for Type II subproduct legality and strict disjointness.

    A 4D box is legally eligible for `role_reversal_gain` iff:
    1. Bounds are valid, inside [sieve_alpha, 0.5], and weight_factor in (0, 1.0].
    2. At least one of the 15 non-empty subproducts of {a1, a2, a3, a4} lies completely
       inside the Z3-certified Type II window [t_min, t_max].
    3. The box is strictly disjoint from all active 2D gain boxes (in (a1, a2) projection),
       all active 3D gain boxes (in (a1, a2, a3) projection), and all active 4D gain boxes
       (in (a1, a2, a3, a4) space).
    """
    violations: list[str] = []
    required_keys = (
        "a1_min", "a1_max",
        "a2_min", "a2_max",
        "a3_min", "a3_max",
        "a4_min", "a4_max",
    )
    missing = [k for k in required_keys if k not in bounds]
    if missing:
        return Box4DLegalityResult(
            legal=False,
            matching_subproducts=[],
            subproduct_ranges={},
            violations=[f"Missing 4D bound keys: {missing}."],
        )

    a1_lo, a1_hi = float(bounds["a1_min"]), float(bounds["a1_max"])
    a2_lo, a2_hi = float(bounds["a2_min"]), float(bounds["a2_max"])
    a3_lo, a3_hi = float(bounds["a3_min"]), float(bounds["a3_max"])
    a4_lo, a4_hi = float(bounds["a4_min"]), float(bounds["a4_max"])

    for idx, (lo, hi) in enumerate(
        ((a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi), (a4_lo, a4_hi)), start=1
    ):
        if lo < -tol or hi > 0.5 + tol or hi <= lo + 1e-12:
            violations.append(f"Invalid a{idx} bounds [{lo:.6f}, {hi:.6f}].")
        if sieve_alpha > 0.0 and lo < sieve_alpha - tol:
            violations.append(
                f"ILLEGAL 4D BOUND: a{idx}_min={lo:.6f} extends below sieve_alpha={sieve_alpha:.6f}."
            )

    if weight_factor <= 0.0 or weight_factor > 1.0 + tol:
        violations.append(
            f"ILLEGAL 4D GAIN WEIGHT: weight_factor={weight_factor:.6f} must lie in (0, 1.0]."
        )

    ok_sub, matching, ranges = check_4d_subproduct_legality(bounds, t_min, t_max, tol=tol)
    if not ok_sub:
        violations.append(
            f"ILLEGAL 4D ROLE-REVERSAL OUTSIDE TYPE II: none of the 15 subproducts lie "
            f"completely inside [{t_min:.4f}, {t_max:.4f}]."
        )

    proj_2d = (a1_lo, a1_hi, a2_lo, a2_hi)
    proj_3d = (a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi)
    box_4d = (a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi, a4_lo, a4_hi)

    if active_2d_gains:
        for idx, b2 in enumerate(active_2d_gains):
            if _box2d_overlaps(proj_2d, b2, tol=tol):
                violations.append(
                    f"OVERLAPPING 4D-VS-2D GAIN: (a1, a2) projection overlaps active 2D gain #{idx}."
                )

    if active_3d_gains:
        for idx, b3 in enumerate(active_3d_gains):
            if _box3d_overlaps(proj_3d, b3, tol=tol):
                violations.append(
                    f"OVERLAPPING 4D-VS-3D GAIN: (a1, a2, a3) projection overlaps active 3D gain #{idx}."
                )

    if active_4d_gains:
        for idx, b4 in enumerate(active_4d_gains):
            if _box4d_overlaps(box_4d, b4, tol=tol):
                violations.append(
                    f"OVERLAPPING 4D-VS-4D GAIN: 4D box overlaps active 4D gain #{idx}."
                )

    return Box4DLegalityResult(
        legal=len(violations) == 0,
        matching_subproducts=matching,
        subproduct_ranges=ranges,
        violations=violations,
    )


# ---------------------------------------------------------------------------
# 3. Global Harman Buchstab Linear Program Solver (2D + 3D + 4D)
# ---------------------------------------------------------------------------


@dataclass
class LPCell:
    """A single legal 2D, 3D, or 4D role-reversal cell in the hierarchical Harman LP."""

    cell_id: int
    dim: int
    bounds: dict[str, float]
    integral: float
    matching_subproducts: list[str]
    parent_2d_id: int | None = None
    parent_3d_id: int | None = None
    weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "dim": self.dim,
            "bounds": dict(self.bounds),
            "integral": round(self.integral, 8),
            "weight": round(self.weight, 6),
            "contribution": round(self.weight * self.integral, 8),
            "matching_subproducts": list(self.matching_subproducts),
            "parent_2d_id": self.parent_2d_id,
            "parent_3d_id": self.parent_3d_id,
        }


@dataclass
class HarmanLPResult:
    """Structured result of the global 2D+3D+4D Harman Buchstab LP optimization."""

    mode: str
    regime: str
    theta: float
    sieve_alpha: float
    type_i_max: float
    type_ii_window: tuple[float, float]
    main_term_density: float
    base_loss: float
    best_2d_gain: float
    best_3d_gain: float
    best_4d_gain: float
    best_2d_net_lower_bound: float
    best_3d_net_lower_bound: float
    lp_net_lower_bound: float
    lift_2d_to_3d: float
    lift_3d_to_4d: float
    prime_detected: bool
    parity_honest: bool
    packing_violations: int
    max_chain_weight: float
    n_cells_2d: int
    n_cells_3d: int
    n_cells_4d: int
    n_active_2d: int
    n_active_3d: int
    n_active_4d: int
    n_packing_constraints: int
    solver_status: str
    elapsed_seconds: float
    active_cells: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["type_ii_window"] = list(self.type_ii_window)
        return data

    def render_markdown(self) -> str:
        """Render a concise GFM Markdown summary of this LP solve."""
        t_min, t_max = self.type_ii_window
        lines = [
            f"### Harman 4D Buchstab LP Result: `{self.mode}` / `{self.regime}` (theta={self.theta:.4f})",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Mode / Regime | `{self.mode}` / `{self.regime}` |",
            f"| Exponent theta | {self.theta:.6f} |",
            f"| Sieve alpha | {self.sieve_alpha:.6f} |",
            f"| Type II Window | [{t_min:.4f}, {t_max:.4f}] |",
            f"| Main Term Density | {self.main_term_density:.6f} |",
            f"| Base Loss | {self.base_loss:.6f} |",
            f"| 2D-only Net Lower Bound | {self.best_2d_net_lower_bound:.6f} |",
            f"| 2D+3D Net Lower Bound | {self.best_3d_net_lower_bound:.6f} |",
            f"| Full 2D+3D+4D LP Net Lower Bound | {self.lp_net_lower_bound:.6f} |",
            f"| Lift (2D -> 3D) | +{self.lift_2d_to_3d:.6f} |",
            f"| Lift (3D -> 4D) | +{self.lift_3d_to_4d:.6f} |",
            f"| Prime Detected | `{self.prime_detected}` |",
            f"| Parity Honest | `{self.parity_honest}` |",
            f"| Packing Violations | {self.packing_violations} (max chain weight={self.max_chain_weight:.6f}) |",
            f"| Active Cells (2D / 3D / 4D) | {self.n_active_2d} / {self.n_active_3d} / {self.n_active_4d} |",
            f"| Candidate Cells (2D / 3D / 4D) | {self.n_cells_2d} / {self.n_cells_3d} / {self.n_cells_4d} |",
            f"| Solver Status / Time | `{self.solver_status}` ({self.elapsed_seconds:.3f}s) |",
        ]
        if self.diagnostics:
            lines.append("")
            lines.append("**Diagnostics:**")
            for msg in self.diagnostics:
                lines.append(f"- {msg}")
        return "\n".join(lines)


def _merge_sorted_breakpoints(points: list[float], lo: float, hi: float, eps: float = 1e-5) -> list[float]:
    """Return sorted deduplicated breakpoints strictly spanning [lo, hi]."""
    cleaned = [lo, hi]
    for p in points:
        if lo + eps < p < hi - eps:
            cleaned.append(float(p))
    cleaned.sort()
    out = [cleaned[0]]
    for p in cleaned[1:]:
        if p - out[-1] > eps:
            out.append(p)
    if out[-1] < hi - 1e-12:
        out[-1] = hi
    return out


def _check_2d_subproduct_legality(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    t_min: float,
    t_max: float,
    tol: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Check whether any of {a1, a2, a1+a2} lies completely inside [t_min, t_max]."""
    if t_max <= t_min + 1e-9:
        return False, []
    matching: list[str] = []
    if x0 >= t_min - tol and x1 <= t_max + tol:
        matching.append("a1")
    if y0 >= t_min - tol and y1 <= t_max + tol:
        matching.append("a2")
    if x0 + y0 >= t_min - tol and x1 + y1 <= t_max + tol:
        matching.append("a1+a2")
    return len(matching) > 0, matching


class HarmanLPSolver:
    """Global continuous LP solver over adaptive hierarchical 2D + 3D + 4D Harman Buchstab partitions.

    Uses `scipy.optimize.linprog(..., method="highs")` to maximize total role-reversal gain
    sum_c g_c * w_c over w_c in [0, 1] subject to exact nested packing constraints
    w_{c2} + w_{c3} + w_{c4} <= 1 on every nested chain c4 subset c3 subset c2.
    """

    def __init__(
        self,
        *,
        short_interval_checker: ShortIntervalZ3Checker | None = None,
        dispersion_bridge: DispersionToHarmanBridge | None = None,
        n_a1: int = 6,
        n_a2: int = 4,
        n_a3: int = 4,
        n_a4: int = 3,
        n_nodes_3d: int = 12,
        n_nodes_4d: int = 8,
    ) -> None:
        self.short_interval_checker = short_interval_checker or ShortIntervalZ3Checker()
        self.dispersion_bridge = dispersion_bridge or DispersionToHarmanBridge()
        self.n_a1 = n_a1
        self.n_a2 = n_a2
        self.n_a3 = n_a3
        self.n_a4 = n_a4
        self.n_nodes_3d = n_nodes_3d
        self.n_nodes_4d = n_nodes_4d

    def _build_hierarchical_cells(
        self,
        *,
        gaps_1d: list[tuple[float, float]],
        a2_lo_floor: float,
        t_min: float,
        t_max: float,
        max_nested_probe_2d: int = 3,
    ) -> tuple[list[LPCell], list[tuple[int, ...]]]:
        """Construct an adaptive hierarchical partition of legal 2D, 3D, and 4D cells.

        Returns:
            (cells, packing_chains) where each chain in `packing_chains` is a tuple of
            cell_ids whose weights must satisfy sum(w_i) <= 1.0.
        """
        cells: list[LPCell] = []
        chains: list[tuple[int, ...]] = []
        if t_max <= t_min + 1e-9:
            return cells, chains

        probed_legal_2d = 0

        for g_lo, g_hi in gaps_1d:
            if g_hi <= g_lo + 1e-7:
                continue

            # Adaptive a1 grid including key subproduct transition breakpoints
            a1_cands = [
                t_min,
                t_max,
                0.5 * t_min,
                t_min / 3.0,
                0.25 * t_min,
                0.25,
                0.20,
            ]
            a1_cands.extend(np.linspace(g_lo, g_hi, self.n_a1 + 1).tolist())
            xs = _merge_sorted_breakpoints(a1_cands, g_lo, g_hi, eps=1e-4)

            for i in range(len(xs) - 1):
                x0, x1 = xs[i], xs[i + 1]
                y_lo_all = max(a2_lo_floor, x0)
                y_hi_all = min(0.5, 0.5 * (1.0 - x0))
                if y_hi_all <= y_lo_all + 1e-6:
                    continue

                a2_cands = [
                    t_min,
                    t_max,
                    t_min - x0,
                    t_min - x1,
                    t_max - x0,
                    t_max - x1,
                    0.5 * (t_min - x0),
                    (t_min - x0) / 3.0,
                    (1.0 - x0) / 3.0,
                    0.25 * (1.0 - x0),
                ]
                a2_cands.extend(np.linspace(y_lo_all, y_hi_all, self.n_a2 + 1).tolist())
                ys = _merge_sorted_breakpoints(a2_cands, y_lo_all, y_hi_all, eps=1e-4)

                for j in range(len(ys) - 1):
                    y0, y1 = ys[j], ys[j + 1]
                    if y0 + x0 >= 1.0 - y0 + 1e-9:
                        continue

                    ok_2d, subs_2d = _check_2d_subproduct_legality(
                        x0, x1, y0, y1, t_min, t_max
                    )
                    parent_2d_id: int | None = None
                    if ok_2d:
                        i2 = integrate_buchstab_2d(x0, x1, y0, y1, sum_max=1.0)
                        if i2 > 1e-12:
                            parent_2d_id = len(cells)
                            cells.append(
                                LPCell(
                                    cell_id=parent_2d_id,
                                    dim=2,
                                    bounds={
                                        "a1_min": x0,
                                        "a1_max": x1,
                                        "a2_min": y0,
                                        "a2_max": y1,
                                    },
                                    integral=i2,
                                    matching_subproducts=subs_2d,
                                )
                            )

                    # Expand 3D children for all 2D-uncovered cells, plus a few legal 2D
                    # cells so the LP explicitly exercises multi-level packing constraints.
                    expand_3d = parent_2d_id is None
                    if parent_2d_id is not None and probed_legal_2d < max_nested_probe_2d:
                        expand_3d = True
                        probed_legal_2d += 1

                    if not expand_3d:
                        continue

                    z_lo_all = y0
                    z_hi_all = min(0.5, 0.5 * (1.0 - x0 - y0))
                    if z_hi_all <= z_lo_all + 1e-6:
                        continue

                    a3_cands = [
                        t_min,
                        t_max,
                        t_min - x0,
                        t_min - y0,
                        t_min - x0 - y0,
                        t_min - x1 - y1,
                        t_max - x1 - y1,
                        0.5 * (t_min - x0 - y0),
                        (1.0 - x0 - y0) / 3.0,
                    ]
                    a3_cands.extend(np.linspace(z_lo_all, z_hi_all, self.n_a3 + 1).tolist())
                    zs = _merge_sorted_breakpoints(a3_cands, z_lo_all, z_hi_all, eps=1e-4)

                    for k in range(len(zs) - 1):
                        z0, z1 = zs[k], zs[k + 1]
                        b3 = {
                            "a1_min": x0,
                            "a1_max": x1,
                            "a2_min": y0,
                            "a2_max": y1,
                            "a3_min": z0,
                            "a3_max": z1,
                        }
                        ok_3d, subs_3d, _ = check_3d_subproduct_legality(b3, t_min, t_max)
                        parent_3d_id: int | None = None
                        if ok_3d:
                            i3 = integrate_buchstab_3d(
                                x0, x1, y0, y1, z0, z1, n_nodes=self.n_nodes_3d
                            )
                            if i3 > 1e-12:
                                parent_3d_id = len(cells)
                                cells.append(
                                    LPCell(
                                        cell_id=parent_3d_id,
                                        dim=3,
                                        bounds=b3,
                                        integral=i3,
                                        matching_subproducts=subs_3d,
                                        parent_2d_id=parent_2d_id,
                                    )
                                )

                        # Expand 4D children on 3D-uncovered cells (where 4D gives genuine lift)
                        # and on the nested-probe cells to enforce 3-level chains w2 + w3 + w4 <= 1.
                        expand_4d = (parent_3d_id is None) or (parent_2d_id is not None)
                        has_4d_children = False

                        if expand_4d:
                            v_lo_all = z0
                            v_hi_all = min(0.5, 0.5 * (1.0 - x0 - y0 - z0))
                            if v_hi_all > v_lo_all + 1e-6:
                                a4_cands = [
                                    t_min,
                                    t_max,
                                    t_min - x0 - y0 - z0,
                                    t_min - x1 - y1 - z1,
                                    t_max - x1 - y1 - z1,
                                    t_min - y0 - z0,
                                    t_min - x0 - z0,
                                    t_min - z0,
                                    (1.0 - x0 - y0 - z0) / 3.0,
                                ]
                                a4_cands.extend(
                                    np.linspace(v_lo_all, v_hi_all, self.n_a4 + 1).tolist()
                                )
                                vs = _merge_sorted_breakpoints(
                                    a4_cands, v_lo_all, v_hi_all, eps=1e-4
                                )

                                for m in range(len(vs) - 1):
                                    v0, v1 = vs[m], vs[m + 1]
                                    b4 = {
                                        "a1_min": x0,
                                        "a1_max": x1,
                                        "a2_min": y0,
                                        "a2_max": y1,
                                        "a3_min": z0,
                                        "a3_max": z1,
                                        "a4_min": v0,
                                        "a4_max": v1,
                                    }
                                    ok_4d, subs_4d, _ = check_4d_subproduct_legality(
                                        b4, t_min, t_max
                                    )
                                    if not ok_4d:
                                        continue
                                    i4 = integrate_buchstab_4d(
                                        x0,
                                        x1,
                                        y0,
                                        y1,
                                        z0,
                                        z1,
                                        v0,
                                        v1,
                                        n_nodes=self.n_nodes_4d,
                                    )
                                    if i4 <= 1e-12:
                                        continue
                                    c4_id = len(cells)
                                    cells.append(
                                        LPCell(
                                            cell_id=c4_id,
                                            dim=4,
                                            bounds=b4,
                                            integral=i4,
                                            matching_subproducts=subs_4d,
                                            parent_2d_id=parent_2d_id,
                                            parent_3d_id=parent_3d_id,
                                        )
                                    )
                                    has_4d_children = True
                                    chain: list[int] = []
                                    if parent_2d_id is not None:
                                        chain.append(parent_2d_id)
                                    if parent_3d_id is not None:
                                        chain.append(parent_3d_id)
                                    chain.append(c4_id)
                                    if len(chain) >= 2:
                                        chains.append(tuple(chain))

                        if not has_4d_children and parent_2d_id is not None and parent_3d_id is not None:
                            chains.append((parent_2d_id, parent_3d_id))

        return cells, chains

    def _solve_lp_hierarchy(
        self,
        *,
        mode: str,
        regime: str,
        theta: float,
        sieve_alpha: float,
        type_i_max: float,
        t_min: float,
        t_max: float,
        main_term_density: float,
        base_loss: float,
        gaps_1d: list[tuple[float, float]],
        a2_lo_floor: float,
        diagnostics: list[str],
    ) -> HarmanLPResult:
        """Build the hierarchical cell LP and solve 2D, 2D+3D, and 2D+3D+4D via HiGHS."""
        t0 = time.perf_counter()

        cells, chains = self._build_hierarchical_cells(
            gaps_1d=gaps_1d,
            a2_lo_floor=a2_lo_floor,
            t_min=t_min,
            t_max=t_max,
        )

        n_vars = len(cells)
        n_2d = sum(1 for c in cells if c.dim == 2)
        n_3d = sum(1 for c in cells if c.dim == 3)
        n_4d = sum(1 for c in cells if c.dim == 4)

        if n_vars == 0:
            elapsed = time.perf_counter() - t0
            net = main_term_density - base_loss
            parity_ok = (net < 0.0) if mode == "twin_primes" else True
            return HarmanLPResult(
                mode=mode,
                regime=regime,
                theta=theta,
                sieve_alpha=sieve_alpha,
                type_i_max=type_i_max,
                type_ii_window=(t_min, t_max),
                main_term_density=main_term_density,
                base_loss=base_loss,
                best_2d_gain=0.0,
                best_3d_gain=0.0,
                best_4d_gain=0.0,
                best_2d_net_lower_bound=net,
                best_3d_net_lower_bound=net,
                lp_net_lower_bound=net,
                lift_2d_to_3d=0.0,
                lift_3d_to_4d=0.0,
                prime_detected=bool(net > 0.0 and parity_ok),
                parity_honest=parity_ok,
                packing_violations=0,
                max_chain_weight=0.0,
                n_cells_2d=0,
                n_cells_3d=0,
                n_cells_4d=0,
                n_active_2d=0,
                n_active_3d=0,
                n_active_4d=0,
                n_packing_constraints=0,
                solver_status="no_legal_cells",
                elapsed_seconds=elapsed,
                active_cells=[],
                diagnostics=list(diagnostics),
            )

        # Objective: maximize sum_i integral_i * w_i <=> minimize -sum_i integral_i * w_i
        c_vec = -np.array([c.integral for c in cells], dtype=np.float64)

        # Build sparse packing matrix A_ub @ w <= 1
        if chains:
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            for r_idx, chain in enumerate(chains):
                for cid in chain:
                    rows.append(r_idx)
                    cols.append(cid)
                    vals.append(1.0)
            a_ub = sparse.csc_matrix(
                (vals, (rows, cols)),
                shape=(len(chains), n_vars),
                dtype=np.float64,
            )
            b_ub = np.ones(len(chains), dtype=np.float64)
        else:
            a_ub = None
            b_ub = None

        def _solve_max_dim(max_dim: int) -> tuple[float, np.ndarray, str]:
            bounds = [(0.0, 1.0 if cell.dim <= max_dim else 0.0) for cell in cells]
            res = linprog(
                c_vec,
                A_ub=a_ub,
                b_ub=b_ub,
                bounds=bounds,
                method="highs",
            )
            if not res.success or res.x is None:
                return 0.0, np.zeros(n_vars, dtype=np.float64), f"failed:{res.message}"
            gain = float(-res.fun)
            return max(0.0, gain), np.asarray(res.x, dtype=np.float64), "optimal"

        gain_2d, _, _ = _solve_max_dim(2)
        gain_3d, _, _ = _solve_max_dim(3)
        gain_4d, w_opt, status = _solve_max_dim(4)

        # Enforce exact numerical monotonicity floor against 1e-13 floating noise
        gain_3d = max(gain_3d, gain_2d)
        gain_4d = max(gain_4d, gain_3d)

        # Audit packing constraints independently
        packing_violations = 0
        max_chain_weight = 0.0
        for chain in chains:
            chain_w = float(sum(w_opt[cid] for cid in chain))
            if chain_w > max_chain_weight:
                max_chain_weight = chain_w
            if chain_w > 1.0 + 1e-6:
                packing_violations += 1
        if not chains and n_vars > 0:
            max_chain_weight = float(np.max(w_opt))

        active_cells: list[dict[str, Any]] = []
        n_act_2d = 0
        n_act_3d = 0
        n_act_4d = 0
        for idx, cell in enumerate(cells):
            cell.weight = float(w_opt[idx])
            if cell.weight > 1e-6:
                if cell.dim == 2:
                    n_act_2d += 1
                elif cell.dim == 3:
                    n_act_3d += 1
                elif cell.dim == 4:
                    n_act_4d += 1
                active_cells.append(cell.to_dict())

        net_2d = main_term_density - base_loss + gain_2d
        net_3d = main_term_density - base_loss + gain_3d
        net_4d = main_term_density - base_loss + gain_4d
        lift_23 = net_3d - net_2d
        lift_34 = net_4d - net_3d

        parity_honest = (
            packing_violations == 0
            and ((net_4d < 0.0) if mode == "twin_primes" else True)
        )
        prime_detected = bool(parity_honest and net_4d > 0.0)
        elapsed = time.perf_counter() - t0

        diag = list(diagnostics)
        diag.append(
            f"HiGHS LP ({status}, {elapsed:.3f}s): "
            f"2D={net_2d:.6f}, 3D={net_3d:.6f} (+{lift_23:.6f}), "
            f"4D={net_4d:.6f} (+{lift_34:.6f}); "
            f"active={n_act_2d}/{n_act_3d}/{n_act_4d}, packing_violations={packing_violations}."
        )

        return HarmanLPResult(
            mode=mode,
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=type_i_max,
            type_ii_window=(t_min, t_max),
            main_term_density=main_term_density,
            base_loss=base_loss,
            best_2d_gain=gain_2d,
            best_3d_gain=gain_3d,
            best_4d_gain=gain_4d,
            best_2d_net_lower_bound=net_2d,
            best_3d_net_lower_bound=net_3d,
            lp_net_lower_bound=net_4d,
            lift_2d_to_3d=lift_23,
            lift_3d_to_4d=lift_34,
            prime_detected=prime_detected,
            parity_honest=parity_honest,
            packing_violations=packing_violations,
            max_chain_weight=max_chain_weight,
            n_cells_2d=n_2d,
            n_cells_3d=n_3d,
            n_cells_4d=n_4d,
            n_active_2d=n_act_2d,
            n_active_3d=n_act_3d,
            n_active_4d=n_act_4d,
            n_packing_constraints=len(chains),
            solver_status=status,
            elapsed_seconds=elapsed,
            active_cells=active_cells,
            diagnostics=diag,
        )

    def solve_short_interval(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float | None = None,
        custom_bounds: tuple[float, float, float] | None = None,
    ) -> HarmanLPResult:
        """Solve the 2D+3D+4D Harman Buchstab LP for primes in short intervals [x, x + x^theta].

        If `custom_bounds=(alpha_I, t_min, t_max)` is provided, uses those explicit Type I / II
        parameters (useful for synthetic regime studies where 3*alpha_I < t_min); otherwise
        queries `ShortIntervalZ3Checker` for Z3-verified bounds.
        """
        diagnostics: list[str] = []
        if custom_bounds is not None:
            alpha_i, t_min, t_max = (float(custom_bounds[0]), float(custom_bounds[1]), float(custom_bounds[2]))
            diagnostics.append(
                f"Custom short-interval bounds: alpha_I={alpha_i:.6f}, Type II=[{t_min:.6f}, {t_max:.6f}]."
            )
        else:
            if regime not in SHORT_INTERVAL_REGIMES:
                raise ValueError(
                    f"Unknown short-interval regime {regime!r}. "
                    f"Choose from {sorted(SHORT_INTERVAL_REGIMES)}."
                )
            z3_bounds = self.short_interval_checker.check_bounds(regime, theta)
            alpha_i = z3_bounds.type_i_max
            t_min = z3_bounds.type_ii_min if z3_bounds.type_ii_feasible else 0.0
            t_max = z3_bounds.type_ii_max if z3_bounds.type_ii_feasible else 0.0
            diagnostics.extend(z3_bounds.diagnostics)

        eff_alpha = (
            min(max(alpha_i, 1e-4), 0.5 - 1e-6)
            if sieve_alpha is None
            else float(sieve_alpha)
        )
        if eff_alpha > alpha_i + 1e-6:
            raise ValueError(
                f"sieve_alpha={eff_alpha:.6f} exceeds Type I max {alpha_i:.6f}."
            )

        s_alpha0 = buchstab_omega(1.0 / eff_alpha) / eff_alpha
        i1_full = integrate_buchstab_1d(eff_alpha, 0.5)
        main_term_density = s_alpha0 - i1_full

        asymptotic_intervals: list[tuple[float, float]] = []
        if alpha_i > 1e-9:
            asymptotic_intervals.append((0.0, min(0.5, alpha_i)))
        if t_max > t_min + 1e-9:
            asymptotic_intervals.append((t_min, t_max))

        uncovered = _uncovered_subintervals(eff_alpha, 0.5, asymptotic_intervals, tol=1e-7)
        base_loss = sum(integrate_buchstab_1d(u_lo, u_hi) for u_lo, u_hi in uncovered)

        return self._solve_lp_hierarchy(
            mode="short_interval",
            regime=regime,
            theta=theta,
            sieve_alpha=eff_alpha,
            type_i_max=alpha_i,
            t_min=t_min,
            t_max=t_max,
            main_term_density=main_term_density,
            base_loss=base_loss,
            gaps_1d=uncovered,
            a2_lo_floor=eff_alpha,
            diagnostics=diagnostics,
        )

    def find_min_theta_short_interval(
        self,
        regime: str,
        *,
        theta_lo: float = 0.505,
        theta_hi: float = 0.575,
        tol: float = 5e-4,
    ) -> dict[str, Any]:
        """Find the minimum short-interval exponent theta* where the 4D LP achieves net_lower_bound > 0."""
        lo = float(theta_lo)
        hi = float(theta_hi)
        res_hi = self.solve_short_interval(regime, hi)
        if not res_hi.prime_detected:
            return {
                "regime": regime,
                "theta_star": None,
                "detected_at_upper": False,
                "upper_bound_result": res_hi.to_dict(),
            }

        res_lo = self.solve_short_interval(regime, lo)
        if res_lo.prime_detected:
            return {
                "regime": regime,
                "theta_star": lo,
                "detected_at_upper": True,
                "result_at_theta_star": res_lo.to_dict(),
            }

        best_res = res_hi
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            res_mid = self.solve_short_interval(regime, mid)
            if res_mid.prime_detected:
                hi = mid
                best_res = res_mid
            else:
                lo = mid

        return {
            "regime": regime,
            "theta_star": round(hi, 6),
            "detected_at_upper": True,
            "result_at_theta_star": best_res.to_dict(),
        }

    def solve_chen_p2(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.08,
        split_beta: float = 0.08,
    ) -> HarmanLPResult:
        """Solve the 2D+3D+4D Harman Buchstab LP for Chen p + 2 = P_2 coupled to Z3 dispersion."""
        window: CertifiedTypeIIWindow = self.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max
        one_third = 1.0 / 3.0
        beta = max(sieve_alpha, min(one_third, split_beta))

        s_ratio = theta / sieve_alpha
        main_term_density = (E_NEG_GAMMA / sieve_alpha) * linear_sieve_f(s_ratio)
        loss_1d = 0.5 * integrate_buchstab_1d(sieve_alpha, one_third)
        loss_2d = 2.0 * integrate_buchstab_2d(sieve_alpha, one_third, beta, 0.5, sum_max=1.0)
        base_loss = loss_1d + loss_2d

        diagnostics = [
            f"Z3 certified '{regime}' at theta={theta:.4f}: Type II=[{t_min:.4f}, {t_max:.4f}].",
            f"Chen P_2 baseline: main={main_term_density:.6f}, loss_1d={loss_1d:.6f}, loss_2d={loss_2d:.6f}.",
        ]
        return self._solve_lp_hierarchy(
            mode="chen_P2",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=0.0,
            t_min=t_min,
            t_max=t_max,
            main_term_density=main_term_density,
            base_loss=base_loss,
            gaps_1d=[(sieve_alpha, one_third)],
            a2_lo_floor=beta,
            diagnostics=diagnostics,
        )

    def solve_twin_primes(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.08,
    ) -> HarmanLPResult:
        """Solve the parity-honest 2D+3D+4D Harman Buchstab LP for Twin Primes."""
        window: CertifiedTypeIIWindow = self.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max

        s_ratio = theta / sieve_alpha
        main_term_density = (E_NEG_GAMMA / sieve_alpha) * linear_sieve_f(s_ratio)
        # Selberg/linear-sieve upper bound on 1D subtracted semiprime/almost-prime terms carries weight 2.0.
        base_loss = 2.0 * integrate_buchstab_1d(sieve_alpha, 0.5)

        diagnostics = [
            f"Z3 certified '{regime}' at theta={theta:.4f}: Type II=[{t_min:.4f}, {t_max:.4f}].",
            f"Twin Primes parity-honest baseline: main={main_term_density:.6f}, loss_1d(2x)={base_loss:.6f}.",
        ]
        return self._solve_lp_hierarchy(
            mode="twin_primes",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=0.0,
            t_min=t_min,
            t_max=t_max,
            main_term_density=main_term_density,
            base_loss=base_loss,
            gaps_1d=[(sieve_alpha, 1.0 / 3.0)],
            a2_lo_floor=sieve_alpha,
            diagnostics=diagnostics,
        )

    def run_short_interval_benchmark(
        self,
        *,
        regimes: tuple[str, ...] = DEFAULT_SHORT_INTERVAL_REGIMES,
        thetas: tuple[float, ...] = DEFAULT_SHORT_INTERVAL_THETAS,
        find_thresholds: bool = True,
    ) -> dict[str, Any]:
        """Evaluate short-interval regimes across thetas and optionally compute minimum theta*."""
        results: list[dict[str, Any]] = []
        thresholds: dict[str, Any] = {}

        for regime in regimes:
            for theta in thetas:
                res = self.solve_short_interval(regime, theta)
                results.append(res.to_dict())
            if find_thresholds:
                thresholds[regime] = self.find_min_theta_short_interval(regime)

        lines = [
            "## Phase 11 Workstream 2: Short-Interval 4D Harman Buchstab LP Benchmark",
            "",
            "| Regime | theta | Type II Window | 2D Net | 3D Net | 4D LP Net | Lift 2D->3D | Lift 3D->4D | Prime? |",
            "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for r in results:
            tw = r["type_ii_window"]
            lines.append(
                f"| `{r['regime']}` | {r['theta']:.3f} | [{tw[0]:.3f}, {tw[1]:.3f}] "
                f"| {r['best_2d_net_lower_bound']:.5f} | {r['best_3d_net_lower_bound']:.5f} "
                f"| {r['lp_net_lower_bound']:.5f} | +{r['lift_2d_to_3d']:.5f} "
                f"| +{r['lift_3d_to_4d']:.5f} | {'YES' if r['prime_detected'] else 'NO'} |"
            )

        if thresholds:
            lines.append("")
            lines.append("### Minimum Prime-Detection Thresholds (theta*)")
            lines.append("")
            for regime, info in thresholds.items():
                t_star = info.get("theta_star")
                t_str = f"{t_star:.5f}" if t_star is not None else "N/A"
                lines.append(f"- **`{regime}`**: theta* = `{t_str}`")

        return {
            "results": results,
            "thresholds": thresholds,
            "markdown": "\n".join(lines),
        }
