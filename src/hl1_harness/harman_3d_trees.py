"""Phase 9 Workstream 5: 3D Harman Buchstab Trees & Obstruction-Driven Discovery Loop.

Implements:
1. Fast Vectorized 3D Buchstab Integrator (`integrate_buchstab_3d`):
   Computes the 3D Buchstab density integral over ordered 3-prime-factor regions
   a1 <= a2 <= a3, a1 + a2 + 2*a3 <= 1:

       I_3(R) = iiint_R omega((1 - a1 - a2 - a3) / a3) / (a1 * a2 * a3^2) da3 da2 da1

   in the exact same density units as `integrate_buchstab_1d` and `integrate_buchstab_2d`
   (satisfying the exact Buchstab recursion identity I_2 = I_{2,3-prime} + I_3), using
   vectorized Gauss-Legendre quadrature (`np.polynomial.legendre.leggauss`) with automatic
   panel splitting at the u = 2 derivative discontinuity a3 = (1 - a1 - a2) / 3.
2. `Harman3DRegion`, `Harman3DSpec`, `Harman3DEvalResult`, and `Harman3DEvaluator`:
   Evaluates 1D + 2D + 3D Harman Buchstab decomposition trees with strict parity-honest
   legality auditing for:
   - Chen p + 2 = P_2 and Twin Primes (coupled to Z3 `DispersionToHarmanBridge` Type II
     windows [t_min, t_max]): a 3D box is legally eligible for `role_reversal_gain`
     (weight_factor <= 1.0) iff at least one of the 7 non-empty subproducts
     {a1, a2, a3, a1+a2, a1+a3, a2+a3, a1+a2+a3} lies completely inside [t_min, t_max],
     and the 3D box is disjoint from all 2D gains (in (a1, a2)-projection) and all other
     3D gains (in (a1, a2, a3)-space).
   - Primes in Short Intervals [x, x + x^theta] (coupled to `ShortIntervalZ3Checker`):
     unlocks 3D role-reversal gains on triple-factor regions where 2D subproducts miss
     the Z3-verified Type II strip, while rejecting illegal or overlapping gains.
3. `Harman3DDiscoveryLoop`:
   Connects to `ObstructionGraph` (`campaign_runner.py`), searches over legal 3D Buchstab
   partitions across Chen/Twin Primes (`BFI_bilinear`, `Polymath8a_TypeI_II_III`,
   `Maynard_trilinear_AP`) and Short Intervals (theta = 0.525, 0.535, 0.550), logs every
   illegal or suboptimal attempt as an obstruction node, records every legal improvement as
   a witness node, and generates `results/phase9/harman_3d_report.md`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import integrate

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.coupled_harman import CertifiedTypeIIWindow, DispersionToHarmanBridge
from hl1_harness.harman_sieve import (
    E_NEG_GAMMA,
    VALID_REGION_KINDS,
    _OMEGA_MAX_K,
    _build_buchstab_splines,
    _uncovered_subintervals,
    buchstab_omega,
    integrate_buchstab_1d,
    integrate_buchstab_2d,
    linear_sieve_f,
)
from hl1_harness.short_interval_primes import (
    SHORT_INTERVAL_REGIMES,
    ShortIntervalHarmanEvaluator,
    ShortIntervalZ3Checker,
)

VALID_3D_MODES: tuple[str, ...] = ("chen_P2", "twin_primes", "short_interval")

SUBPRODUCT_NAMES: tuple[str, ...] = (
    "a1",
    "a2",
    "a3",
    "a1+a2",
    "a1+a3",
    "a2+a3",
    "a1+a2+a3",
)


# ---------------------------------------------------------------------------
# 1. Vectorized Buchstab omega(u) & Fast 3D Gauss-Legendre Integrator
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _leggauss_cached(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre nodes and weights mapped to [0, 1]."""
    xi, wi = np.polynomial.legendre.leggauss(n_nodes)
    t = 0.5 * (xi + 1.0)
    w = 0.5 * wi
    return t, w


def buchstab_omega_vec(u: np.ndarray) -> np.ndarray:
    """Vectorized high-precision evaluation of Buchstab's omega(u) matching `buchstab_omega`."""
    arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)

    mask_12 = (arr >= 1.0) & (arr <= 2.0)
    if np.any(mask_12):
        out[mask_12] = 1.0 / arr[mask_12]

    mask_23 = (arr > 2.0) & (arr <= 3.0)
    if np.any(mask_23):
        u23 = arr[mask_23]
        out[mask_23] = (1.0 + np.log(u23 - 1.0)) / u23

    mask_gt3 = arr > 3.0
    if np.any(mask_gt3):
        splines = _build_buchstab_splines()
        mask_hi = arr >= float(_OMEGA_MAX_K)
        if np.any(mask_hi):
            out[mask_hi] = E_NEG_GAMMA
        mask_sp = mask_gt3 & (~mask_hi)
        if np.any(mask_sp):
            u_sp = arr[mask_sp]
            ks = np.floor(u_sp).astype(np.int64)
            sp_vals = np.empty_like(u_sp)
            for k in np.unique(ks):
                k_int = int(k)
                kmask = ks == k_int
                if k_int in splines:
                    sp_vals[kmask] = splines[k_int](u_sp[kmask])
                else:
                    sp_vals[kmask] = E_NEG_GAMMA
            out[mask_sp] = sp_vals

    return out


def integrate_buchstab_3d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    *,
    sum_min: float = 0.0,
    sum_max: float = 1.0,
    n_nodes: int = 16,
) -> float:
    """Compute the 3D Buchstab density integral over ordered variables a1 <= a2 <= a3.

    Computes:
        I_3 = iiint omega((1 - a1 - a2 - a3) / a3) / (a1 * a2 * a3^2) da3 da2 da1

    Subject to:
        a1_min <= a1 <= min(a1_max, 1/4),
        max(a2_min, a1) <= a2 <= min(a2_max, (1 - a1) / 3),
        max(a3_min, a2, sum_min - a1 - a2) <= a3 <= min(a3_max, (1 - a1 - a2) / 2, sum_max - a1 - a2).

    Normalized identically to `integrate_buchstab_1d` and `integrate_buchstab_2d` so that
    on any 2D region R_12, the exact Buchstab recursion identity holds:
        I_2(R_12) = I_{2,3-prime}(R_12) + I_3(R_12 x [a2_min, 0.5]).

    Uses vectorized Gauss-Legendre quadrature with automatic 2-panel splitting of the
    innermost a3 integral at a3* = (1 - a1 - a2) / 3 (where u = 2, the derivative
    discontinuity of omega(u)).
    """
    if a1_max <= a1_min or a2_max <= a2_min or a3_max <= a3_min:
        return 0.0
    if sum_max <= sum_min:
        return 0.0

    lo1 = max(1e-9, float(a1_min))
    hi1 = min(0.25, float(a1_max), float(a2_max), float(a3_max))
    if hi1 <= lo1 + 1e-15:
        return 0.0

    t, w = _leggauss_cached(n_nodes)

    # Dimension 1: a1 shape (N,)
    da1 = hi1 - lo1
    a1 = lo1 + da1 * t  # (N,)
    w1 = da1 * w  # (N,)

    # Dimension 2: a2 in [max(a2_min, a1), min(a2_max, a3_max, (1 - a1) / 3)]
    lo2 = np.maximum(float(a2_min), a1)  # (N,)
    hi2 = np.minimum(np.minimum(float(a2_max), float(a3_max)), (1.0 - a1) / 3.0)  # (N,)
    da2 = np.maximum(0.0, hi2 - lo2)  # (N,)
    if not np.any(da2 > 1e-15):
        return 0.0

    # Broadcast to (N, N)
    a1_2d = a1[:, None]  # (N, 1)
    a2_2d = lo2[:, None] + da2[:, None] * t[None, :]  # (N, N)
    w12 = (w1 * da2)[:, None] * w[None, :]  # (N, N)

    # Dimension 3 bounds: shape (N, N)
    s12 = a1_2d + a2_2d
    lo3 = np.maximum(np.maximum(float(a3_min), a2_2d), float(sum_min) - s12)
    hi3 = np.minimum(
        np.minimum(float(a3_max), 0.5 * (1.0 - s12)),
        float(sum_max) - s12,
    )
    active = (hi3 > lo3 + 1e-15) & (da2[:, None] > 1e-15)
    if not np.any(active):
        return 0.0

    # Split innermost a3 interval at u = 2 discontinuity: a3_split = (1 - a1 - a2) / 3
    a3_split = (1.0 - s12) / 3.0
    mid3 = np.clip(a3_split, lo3, hi3)

    total = 0.0
    for p_lo, p_hi in ((lo3, mid3), (mid3, hi3)):
        dp = np.where(active, np.maximum(0.0, p_hi - p_lo), 0.0)
        if not np.any(dp > 1e-15):
            continue
        # Broadcast to (N, N, N)
        a3 = p_lo[:, :, None] + dp[:, :, None] * t[None, None, :]
        rem = 1.0 - s12[:, :, None] - a3
        # Guard against division by zero on inactive cells
        safe_a3 = np.where(a3 > 1e-12, a3, 1.0)
        u = np.where(dp[:, :, None] > 1e-15, rem / safe_a3, 0.0)
        om = buchstab_omega_vec(u)
        denom = a1_2d[:, :, None] * a2_2d[:, :, None] * (safe_a3 * safe_a3)
        integrand = np.where(dp[:, :, None] > 1e-15, om / denom, 0.0)
        weights = (w12 * dp)[:, :, None] * w[None, None, :]
        total += float(np.sum(integrand * weights))

    return float(total)


def integrate_buchstab_3d_scipy(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    a3_min: float,
    a3_max: float,
    *,
    sum_min: float = 0.0,
    sum_max: float = 1.0,
    epsabs: float = 1e-5,
    epsrel: float = 1e-5,
) -> float:
    """Reference `scipy.integrate.tplquad` 3D Buchstab integrator for accuracy cross-checks."""
    if a1_max <= a1_min or a2_max <= a2_min or a3_max <= a3_min or sum_max <= sum_min:
        return 0.0
    lo1 = max(1e-9, float(a1_min))
    hi1 = min(0.25, float(a1_max), float(a2_max), float(a3_max))
    if hi1 <= lo1:
        return 0.0

    def gfun(a1: float) -> float:
        return max(a2_min, a1)

    def hfun(a1: float) -> float:
        lo2 = gfun(a1)
        hi2 = min(a2_max, a3_max, (1.0 - a1) / 3.0)
        return max(lo2, hi2)

    def qfun(a1: float, a2: float) -> float:
        return max(a3_min, a2, sum_min - a1 - a2)

    def rfun(a1: float, a2: float) -> float:
        lo3 = qfun(a1, a2)
        hi3 = min(a3_max, 0.5 * (1.0 - a1 - a2), sum_max - a1 - a2)
        return max(lo3, hi3)

    def integrand(a3: float, a2: float, a1: float) -> float:
        u = (1.0 - a1 - a2 - a3) / a3
        if u < 1.0:
            return 0.0
        return buchstab_omega(u) / (a1 * a2 * a3 * a3)

    val, _ = integrate.tplquad(
        integrand,
        lo1,
        hi1,
        gfun,
        hfun,
        qfun,
        rfun,
        epsabs=epsabs,
        epsrel=epsrel,
    )
    return float(val)


def integrate_3prime_density_2d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    *,
    sum_max: float = 1.0,
    n_nodes: int = 24,
) -> float:
    """Compute the 3-prime density integral iint da2 da1 / (a1 * a2 * (1 - a1 - a2)).

    Satisfies the exact Buchstab recursion identity:
        integrate_buchstab_2d(a1_min, a1_max, a2_min, a2_max)
        == integrate_3prime_density_2d(a1_min, a1_max, a2_min, a2_max)
           + integrate_buchstab_3d(a1_min, a1_max, a2_min, a2_max, a2_min, 0.5)
    """
    if a1_max <= a1_min or a2_max <= a2_min:
        return 0.0
    lo1 = max(1e-9, float(a1_min))
    hi1 = min(1.0 / 3.0, float(a1_max))
    if hi1 <= lo1:
        return 0.0

    t, w = _leggauss_cached(n_nodes)
    da1 = hi1 - lo1
    a1 = lo1 + da1 * t
    w1 = da1 * w

    lo2 = np.maximum(float(a2_min), a1)
    hi2 = np.minimum(np.minimum(float(a2_max), 0.5 * (1.0 - a1)), float(sum_max) - a1)
    da2 = np.maximum(0.0, hi2 - lo2)
    if not np.any(da2 > 1e-15):
        return 0.0

    a1_2d = a1[:, None]
    a2_2d = lo2[:, None] + da2[:, None] * t[None, :]
    w12 = (w1 * da2)[:, None] * w[None, :]
    denom = a1_2d * a2_2d * (1.0 - a1_2d - a2_2d)
    integrand = np.where(da2[:, None] > 1e-15, 1.0 / denom, 0.0)
    return float(np.sum(integrand * w12))


# ---------------------------------------------------------------------------
# 2. Data Structures & 7-Subproduct Legality Checker
# ---------------------------------------------------------------------------


@dataclass
class Harman3DRegion:
    """A 1D, 2D, or 3D logarithmic prime-factor polytope in a Harman Buchstab tree."""

    name: str
    kind: str
    dim: int
    bounds: dict[str, float]
    sign: int
    weight_factor: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Harman3DSpec:
    """Specification of a 1D + 2D + 3D Harman Buchstab decomposition tree."""

    name: str
    mode: str  # "chen_P2", "twin_primes", or "short_interval"
    theta: float
    sieve_alpha: float
    type_ii_min: float
    type_ii_max: float
    type_i_max: float = 0.0
    regime: str = ""
    regions: list[Harman3DRegion] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Harman3DEvalResult:
    """Structured numerical evaluation and strict legality audit of a 3D Harman tree."""

    spec_name: str
    mode: str
    regime: str
    theta: float
    legal: bool
    violations: list[str]
    main_term_density: float
    total_loss: float
    total_gain_1d: float
    total_gain_2d: float
    total_gain_3d: float
    total_gain: float
    net_lower_bound: float
    deficit_to_zero: float
    prime_detected: bool
    region_contributions: list[dict[str, Any]]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_3d_subproduct_legality(
    bounds: dict[str, float],
    t_min: float,
    t_max: float,
    *,
    tol: float = 1e-6,
) -> tuple[bool, list[str], dict[str, tuple[float, float]]]:
    """Check whether at least one of the 7 non-empty subproducts of (a1, a2, a3) lies in [t_min, t_max].

    The 7 non-empty subproducts are:
        {a1, a2, a3, a1+a2, a1+a3, a2+a3, a1+a2+a3}.

    For a1+a2+a3, optional `sum_min` and `sum_max` bounds (enforced directly inside
    `integrate_buchstab_3d`) tighten the effective sum range to
    [max(a1_min + a2_min + a3_min, sum_min), min(a1_max + a2_max + a3_max, sum_max)].

    Returns:
        (is_legal, matching_subproduct_names, subproduct_ranges)
    """
    a1_lo = float(bounds["a1_min"])
    a1_hi = float(bounds["a1_max"])
    a2_lo = float(bounds["a2_min"])
    a2_hi = float(bounds["a2_max"])
    a3_lo = float(bounds["a3_min"])
    a3_hi = float(bounds["a3_max"])

    raw_sum_lo = a1_lo + a2_lo + a3_lo
    raw_sum_hi = a1_hi + a2_hi + a3_hi
    eff_sum_lo = max(raw_sum_lo, float(bounds.get("sum_min", 0.0)))
    eff_sum_hi = min(raw_sum_hi, float(bounds.get("sum_max", 1.0)))

    ranges: dict[str, tuple[float, float]] = {
        "a1": (a1_lo, a1_hi),
        "a2": (a2_lo, a2_hi),
        "a3": (a3_lo, a3_hi),
        "a1+a2": (a1_lo + a2_lo, a1_hi + a2_hi),
        "a1+a3": (a1_lo + a3_lo, a1_hi + a3_hi),
        "a2+a3": (a2_lo + a3_lo, a2_hi + a3_hi),
        "a1+a2+a3": (eff_sum_lo, eff_sum_hi),
    }

    if t_max <= t_min + 1e-9:
        return False, [], ranges

    matching: list[str] = []
    for name in SUBPRODUCT_NAMES:
        lo, hi = ranges[name]
        if hi >= lo - tol and lo >= t_min - tol and hi <= t_max + tol:
            matching.append(name)

    return len(matching) > 0, matching, ranges


def _box2d_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    """Return True if two 2D axis-aligned boxes have positive-measure overlap."""
    ov1 = min(a[1], b[1]) - max(a[0], b[0])
    ov2 = min(a[3], b[3]) - max(a[2], b[2])
    return ov1 > tol and ov2 > tol


def _box3d_overlaps(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    """Return True if two 3D axis-aligned boxes have positive-measure overlap."""
    ov1 = min(a[1], b[1]) - max(a[0], b[0])
    ov2 = min(a[3], b[3]) - max(a[2], b[2])
    ov3 = min(a[5], b[5]) - max(a[4], b[4])
    return ov1 > tol and ov2 > tol and ov3 > tol


def _box2d_strictly_contained_in_any(
    box: tuple[float, float, float, float],
    containers: list[tuple[float, float, float, float]],
    tol: float = 1e-6,
) -> bool:
    """Return True if 2D box (a1_lo, a1_hi, a2_lo, a2_hi) is contained in at least one container."""
    a1_lo, a1_hi, a2_lo, a2_hi = box
    for c1_lo, c1_hi, c2_lo, c2_hi in containers:
        if (
            a1_lo >= c1_lo - tol
            and a1_hi <= c1_hi + tol
            and a2_lo >= c2_lo - tol
            and a2_hi <= c2_hi + tol
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# 3. Harman3DEvaluator
# ---------------------------------------------------------------------------


class Harman3DEvaluator:
    """Strict parity-honest evaluator for 1D + 2D + 3D Harman Buchstab decomposition trees."""

    _TOL: float = 1e-9

    def __init__(
        self,
        short_interval_checker: ShortIntervalZ3Checker | None = None,
        *,
        n_nodes_3d: int = 16,
    ) -> None:
        self.short_interval_checker = short_interval_checker or ShortIntervalZ3Checker()
        self.n_nodes_3d = n_nodes_3d

    def evaluate(self, spec: Harman3DSpec) -> Harman3DEvalResult:
        """Validate 1D/2D/3D legality and compute exact Buchstab integrals."""
        violations: list[str] = []
        diagnostics: list[str] = []
        tol = self._TOL

        if spec.mode not in VALID_3D_MODES:
            violations.append(
                f"Invalid mode {spec.mode!r}; expected one of {VALID_3D_MODES}."
            )
        if not (0.0 < spec.theta <= 1.0):
            violations.append(f"theta={spec.theta} must lie in (0, 1].")
        if not (0.0 < spec.sieve_alpha < 0.5):
            violations.append(f"sieve_alpha={spec.sieve_alpha} must lie in (0, 0.5).")
        if spec.type_ii_min < 0.0 or spec.type_ii_max > 1.0 or spec.type_ii_min > spec.type_ii_max + tol:
            violations.append(
                f"Invalid Type II range [{spec.type_ii_min}, {spec.type_ii_max}]."
            )

        # Short-interval Z3 cross-verification when a registered regime is supplied.
        eff_type_i_max = spec.type_i_max
        eff_t2_min = spec.type_ii_min
        eff_t2_max = spec.type_ii_max

        if spec.mode == "short_interval" and spec.regime in SHORT_INTERVAL_REGIMES:
            z3_bounds = self.short_interval_checker.check_bounds(spec.regime, spec.theta)
            diagnostics.extend(z3_bounds.diagnostics)
            if spec.sieve_alpha > z3_bounds.type_i_max + 1e-6:
                violations.append(
                    f"ILLEGAL SIEVE ALPHA: sieve_alpha={spec.sieve_alpha:.6f} exceeds "
                    f"Z3 Type I max {z3_bounds.type_i_max:.6f} for '{spec.regime}' at theta={spec.theta:.6f}."
                )
            if spec.type_ii_max > spec.type_ii_min + tol:
                if not z3_bounds.type_ii_feasible:
                    violations.append(
                        f"ILLEGAL TYPE II WINDOW: '{spec.regime}' at theta={spec.theta:.6f} "
                        f"has no Z3-feasible Type II strip."
                    )
                elif (
                    spec.type_ii_min < z3_bounds.type_ii_min - 1e-6
                    or spec.type_ii_max > z3_bounds.type_ii_max + 1e-6
                ):
                    violations.append(
                        f"ILLEGAL TYPE II SPOOFING: claimed [{spec.type_ii_min:.4f}, {spec.type_ii_max:.4f}] "
                        f"exceeds Z3-certified [{z3_bounds.type_ii_min:.4f}, {z3_bounds.type_ii_max:.4f}]."
                    )
            eff_type_i_max = z3_bounds.type_i_max
            eff_t2_min = z3_bounds.type_ii_min
            eff_t2_max = z3_bounds.type_ii_max

        # Compute main term density.
        if 0.0 < spec.sieve_alpha < 0.5 and spec.theta > 0.0:
            if spec.mode == "short_interval":
                s_alpha0 = buchstab_omega(1.0 / spec.sieve_alpha) / spec.sieve_alpha
                i1_full = integrate_buchstab_1d(spec.sieve_alpha, 0.5)
                main_term_density = s_alpha0 - i1_full
                diagnostics.append(
                    f"Short-interval Buchstab baseline at alpha_0={spec.sieve_alpha:.4f}: "
                    f"{main_term_density:.6f}."
                )
            else:
                s_ratio = spec.theta / spec.sieve_alpha
                f_val = linear_sieve_f(s_ratio)
                main_term_density = (E_NEG_GAMMA / spec.sieve_alpha) * f_val
                diagnostics.append(
                    f"Linear sieve S(A, x^{spec.sieve_alpha:.4f}) at theta={spec.theta:.4f}: "
                    f"s={s_ratio:.4f}, f(s)={f_val:.6f}, main_term={main_term_density:.6f}."
                )
        else:
            main_term_density = 0.0

        # Validate & integrate regions.
        region_contributions: list[dict[str, Any]] = []
        covered_1d_subtractions: list[tuple[float, float]] = []
        loss_2d_boxes: list[tuple[float, float, float, float]] = []
        gain_1d_intervals: list[tuple[float, float, str]] = []
        gain_2d_boxes: list[tuple[float, float, float, float, str]] = []
        gain_3d_boxes: list[tuple[float, float, float, float, float, float, str]] = []

        total_loss = 0.0
        total_gain_1d = 0.0
        total_gain_2d = 0.0
        total_gain_3d = 0.0

        for region in spec.regions:
            reg_violations, matching_subs = self._validate_region(
                region,
                spec=spec,
                type_i_max=eff_type_i_max,
                t_min=eff_t2_min,
                t_max=eff_t2_max,
            )
            violations.extend(reg_violations)

            raw_integral = self._integrate_region(region)
            if spec.mode == "short_interval" and region.kind in ("type_i", "type_ii"):
                signed_contribution = 0.0
            else:
                signed_contribution = region.sign * region.weight_factor * raw_integral

            if signed_contribution < 0.0:
                total_loss += -signed_contribution
            elif signed_contribution > 0.0:
                if region.dim == 1:
                    total_gain_1d += signed_contribution
                elif region.dim == 2:
                    total_gain_2d += signed_contribution
                elif region.dim == 3:
                    total_gain_3d += signed_contribution

            # Track coverage & disjointness bookkeeping.
            if region.dim == 1 and region.sign == -1:
                a1_min = region.bounds.get("a1_min", 0.0)
                a1_max = region.bounds.get("a1_max", 0.0)
                if a1_max > a1_min:
                    if spec.mode != "short_interval" or (
                        region.kind == "discarded_loss" and region.weight_factor >= 1.0 - tol
                    ):
                        covered_1d_subtractions.append((a1_min, a1_max))
            elif region.dim == 2 and region.sign == -1 and region.weight_factor >= 2.0 - tol:
                loss_2d_boxes.append(
                    (
                        region.bounds.get("a1_min", 0.0),
                        region.bounds.get("a1_max", 0.0),
                        region.bounds.get("a2_min", 0.0),
                        region.bounds.get("a2_max", 0.0),
                    )
                )
            elif region.sign == 1 and region.kind == "role_reversal_gain":
                if region.dim == 1:
                    a1_min = region.bounds.get("a1_min", 0.0)
                    a1_max = region.bounds.get("a1_max", 0.0)
                    if a1_max > a1_min:
                        gain_1d_intervals.append((a1_min, a1_max, region.name))
                elif region.dim == 2:
                    gain_2d_boxes.append(
                        (
                            region.bounds.get("a1_min", 0.0),
                            region.bounds.get("a1_max", 0.0),
                            region.bounds.get("a2_min", 0.0),
                            region.bounds.get("a2_max", 0.0),
                            region.name,
                        )
                    )
                elif region.dim == 3:
                    gain_3d_boxes.append(
                        (
                            region.bounds.get("a1_min", 0.0),
                            region.bounds.get("a1_max", 0.0),
                            region.bounds.get("a2_min", 0.0),
                            region.bounds.get("a2_max", 0.0),
                            region.bounds.get("a3_min", 0.0),
                            region.bounds.get("a3_max", 0.0),
                            region.name,
                        )
                    )

            entry: dict[str, Any] = {
                "name": region.name,
                "kind": region.kind,
                "dim": region.dim,
                "bounds": dict(region.bounds),
                "sign": region.sign,
                "weight_factor": region.weight_factor,
                "raw_integral": raw_integral,
                "contribution": signed_contribution,
            }
            if matching_subs:
                entry["matching_subproducts"] = matching_subs
            region_contributions.append(entry)

        # Disjointness & containment checks across 1D, 2D, and 3D gains.
        sorted_1d_gains = sorted(gain_1d_intervals, key=lambda x: (x[0], x[1]))
        for idx in range(len(sorted_1d_gains) - 1):
            a_lo, a_hi, a_name = sorted_1d_gains[idx]
            b_lo, b_hi, b_name = sorted_1d_gains[idx + 1]
            if b_lo < a_hi - tol:
                violations.append(
                    f"OVERLAPPING 1D GAINS: {a_name!r} and {b_name!r} overlap."
                )
        for g_lo, g_hi, g_name in sorted_1d_gains:
            if _uncovered_subintervals(g_lo, g_hi, covered_1d_subtractions):
                violations.append(
                    f"UNCONTAINED 1D GAIN: {g_name!r} [{g_lo:.4f}, {g_hi:.4f}] is not contained "
                    f"within subtracted 1D regions."
                )

        for i in range(len(gain_2d_boxes)):
            bi = gain_2d_boxes[i]
            for j in range(i + 1, len(gain_2d_boxes)):
                bj = gain_2d_boxes[j]
                if _box2d_overlaps(bi[:4], bj[:4]):
                    violations.append(
                        f"OVERLAPPING 2D GAINS: {bi[4]!r} and {bj[4]!r} overlap."
                    )

        # 3D vs 3D disjointness.
        for i in range(len(gain_3d_boxes)):
            bi = gain_3d_boxes[i]
            for j in range(i + 1, len(gain_3d_boxes)):
                bj = gain_3d_boxes[j]
                if _box3d_overlaps(bi[:6], bj[:6]):
                    violations.append(
                        f"OVERLAPPING 3D GAINS: {bi[6]!r} and {bj[6]!r} overlap in (a1, a2, a3)-space."
                    )

        # 3D vs 2D disjointness (no double-counting 3D descendants of recovered 2D boxes).
        for b3 in gain_3d_boxes:
            proj_12 = (b3[0], b3[1], b3[2], b3[3])
            for b2 in gain_2d_boxes:
                if _box2d_overlaps(proj_12, b2[:4]):
                    violations.append(
                        f"OVERLAPPING 3D-VS-2D GAIN: 3D region {b3[6]!r} has (a1, a2) projection "
                        f"[{b3[0]:.4f}, {b3[1]:.4f}] x [{b3[2]:.4f}, {b3[3]:.4f}] overlapping "
                        f"2D gain {b2[4]!r} (cannot double-count 3D descendants of 2D gains)."
                    )
            # Containment check: a1 range must be covered by subtracted 1D loss.
            if _uncovered_subintervals(b3[0], b3[1], covered_1d_subtractions):
                violations.append(
                    f"UNCONTAINED 3D GAIN: {b3[6]!r} a1=[{b3[0]:.4f}, {b3[1]:.4f}] is not "
                    f"contained within subtracted 1D loss regions."
                )
            # For chen_P2, 3D gain must be contained within a -2.0-weighted 2D loss box.
            if spec.mode == "chen_P2" and not _box2d_strictly_contained_in_any(proj_12, loss_2d_boxes):
                violations.append(
                    f"UNCONTAINED CHEN 3D GAIN: {b3[6]!r} (a1, a2) projection is not contained "
                    f"within a -2.0-weighted 2D switching loss box."
                )

        # Parity-barrier 1D mandatory coverage checks.
        if 0.0 < spec.sieve_alpha < 0.5:
            if spec.mode == "twin_primes":
                gaps = _uncovered_subintervals(spec.sieve_alpha, 0.5, covered_1d_subtractions)
                if gaps:
                    gap_str = ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in gaps)
                    violations.append(
                        f"PARITY BARRIER CHEATING: twin_primes spec omits mandatory 1D "
                        f"subtraction on {gap_str} within [{spec.sieve_alpha:.4f}, 0.5000]."
                    )
            elif spec.mode == "chen_P2" and spec.sieve_alpha < 1.0 / 3.0:
                gaps = _uncovered_subintervals(spec.sieve_alpha, 1.0 / 3.0, covered_1d_subtractions)
                if gaps:
                    gap_str = ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in gaps)
                    violations.append(
                        f"CHEN COVERAGE VIOLATION: chen_P2 spec omits mandatory 1D "
                        f"subtraction on {gap_str} within [{spec.sieve_alpha:.4f}, 0.3333]."
                    )
            elif spec.mode == "short_interval":
                asymptotic_intervals: list[tuple[float, float]] = []
                if eff_type_i_max > tol:
                    asymptotic_intervals.append((0.0, min(0.5, eff_type_i_max)))
                if eff_t2_max > eff_t2_min + tol:
                    asymptotic_intervals.append((eff_t2_min, eff_t2_max))
                mandatory = _uncovered_subintervals(
                    spec.sieve_alpha, 0.5, asymptotic_intervals, tol=1e-6
                )
                for u_lo, u_hi in mandatory:
                    missing = _uncovered_subintervals(u_lo, u_hi, covered_1d_subtractions, tol=1e-6)
                    if missing:
                        gap_str = ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in missing)
                        violations.append(
                            f"PARITY BARRIER CHEATING: short_interval spec omits mandatory 1D "
                            f"discarded_loss on {gap_str}."
                        )

        total_gain = total_gain_1d + total_gain_2d + total_gain_3d
        net_lower_bound = main_term_density + total_gain - total_loss
        deficit_to_zero = max(0.0, -net_lower_bound)
        legal = len(violations) == 0
        prime_detected = bool(legal and net_lower_bound > 0.0)

        if legal:
            diagnostics.append(
                f"LEGAL 3D HARMAN TREE: net_lower_bound={net_lower_bound:.6f} "
                f"(main={main_term_density:.6f}, loss={total_loss:.6f}, "
                f"gain_2d={total_gain_2d:.6f}, gain_3d={total_gain_3d:.6f})."
            )
        else:
            diagnostics.append(f"SPEC REJECTED with {len(violations)} legality violation(s).")

        return Harman3DEvalResult(
            spec_name=spec.name,
            mode=spec.mode,
            regime=spec.regime,
            theta=spec.theta,
            legal=legal,
            violations=violations,
            main_term_density=main_term_density,
            total_loss=total_loss,
            total_gain_1d=total_gain_1d,
            total_gain_2d=total_gain_2d,
            total_gain_3d=total_gain_3d,
            total_gain=total_gain,
            net_lower_bound=net_lower_bound,
            deficit_to_zero=deficit_to_zero,
            prime_detected=prime_detected,
            region_contributions=region_contributions,
            diagnostics=diagnostics,
        )

    def _validate_region(
        self,
        region: Harman3DRegion,
        *,
        spec: Harman3DSpec,
        type_i_max: float,
        t_min: float,
        t_max: float,
    ) -> tuple[list[str], list[str]]:
        violations: list[str] = []
        matching_subs: list[str] = []
        tol = self._TOL

        if region.kind not in VALID_REGION_KINDS:
            violations.append(f"Region {region.name!r}: invalid kind {region.kind!r}.")
        if region.dim not in (1, 2, 3):
            violations.append(f"Region {region.name!r}: dim must be 1, 2, or 3, got {region.dim}.")
        if region.sign not in (-1, 1):
            violations.append(f"Region {region.name!r}: sign must be +1 or -1, got {region.sign}.")
        if region.sign == 1 and region.kind != "role_reversal_gain":
            violations.append(
                f"ILLEGAL POSITIVE REGION: {region.name!r} (kind={region.kind!r}) has sign=+1."
            )
        if region.weight_factor < 0.0:
            violations.append(f"Region {region.name!r}: negative weight_factor {region.weight_factor}.")
        if region.kind == "role_reversal_gain" and region.weight_factor > 1.0 + tol:
            violations.append(
                f"ILLEGAL GAIN WEIGHT: {region.name!r} has weight_factor={region.weight_factor:.4f} > 1.0."
            )

        # Twin primes / short interval parity anti-cheating on 1D subtractions.
        if (
            spec.mode == "twin_primes"
            and region.dim == 1
            and region.sign == -1
            and region.weight_factor < 1.0 - tol
        ):
            violations.append(
                f"PARITY BARRIER CHEATING: twin_primes 1D subtraction {region.name!r} has "
                f"weight_factor={region.weight_factor:.4f} < 1.0."
            )
        if spec.mode == "short_interval" and region.kind == "discarded_loss":
            if region.sign != -1:
                violations.append(
                    f"PARITY BARRIER CHEATING: discarded_loss {region.name!r} must have sign=-1."
                )
            if region.dim == 1 and region.weight_factor < 1.0 - tol:
                violations.append(
                    f"PARITY BARRIER CHEATING: 1D discarded_loss {region.name!r} has "
                    f"weight_factor={region.weight_factor:.4f} < 1.0."
                )

        a1_min = region.bounds.get("a1_min")
        a1_max = region.bounds.get("a1_max")
        if a1_min is None or a1_max is None:
            violations.append(f"Region {region.name!r}: missing 'a1_min'/'a1_max'.")
            return violations, matching_subs
        if a1_min < 0.0 or a1_max > 0.5 + tol or a1_min > a1_max + tol:
            violations.append(f"Region {region.name!r}: invalid a1 bounds [{a1_min}, {a1_max}].")

        if region.dim >= 2:
            a2_min = region.bounds.get("a2_min")
            a2_max = region.bounds.get("a2_max")
            if a2_min is None or a2_max is None:
                violations.append(f"Region {region.name!r}: missing 'a2_min'/'a2_max'.")
                return violations, matching_subs
            if a2_min < 0.0 or a2_max > 0.5 + tol or a2_min > a2_max + tol:
                violations.append(f"Region {region.name!r}: invalid a2 bounds [{a2_min}, {a2_max}].")

        if region.dim == 3:
            a3_min = region.bounds.get("a3_min")
            a3_max = region.bounds.get("a3_max")
            if a3_min is None or a3_max is None:
                violations.append(f"Region {region.name!r}: missing 'a3_min'/'a3_max'.")
                return violations, matching_subs
            if a3_min < 0.0 or a3_max > 0.5 + tol or a3_min > a3_max + tol:
                violations.append(f"Region {region.name!r}: invalid a3 bounds [{a3_min}, {a3_max}].")

        if spec.mode == "short_interval" and region.kind == "type_i" and a1_max > type_i_max + 1e-6:
            violations.append(
                f"ILLEGAL TYPE I REGION: {region.name!r} upper bound {a1_max:.4f} > {type_i_max:.4f}."
            )

        # Type II / role-reversal legality checks across 1D, 2D, and 3D.
        if region.kind in ("type_ii", "role_reversal_gain"):
            has_t2 = t_max > t_min + tol
            if not has_t2:
                violations.append(
                    f"ILLEGAL ROLE-REVERSAL: {region.name!r} requires a non-empty Type II window, "
                    f"got [{t_min:.4f}, {t_max:.4f}]."
                )
            elif region.dim == 1:
                if a1_min < t_min - 1e-6 or a1_max > t_max + 1e-6:
                    violations.append(
                        f"ILLEGAL 1D ROLE-REVERSAL: {region.name!r} [{a1_min:.4f}, {a1_max:.4f}] "
                        f"lies outside Type II window [{t_min:.4f}, {t_max:.4f}]."
                    )
                else:
                    matching_subs = ["a1"]
            elif region.dim == 2:
                a2_min = region.bounds["a2_min"]
                a2_max = region.bounds["a2_max"]
                if a1_min < spec.sieve_alpha - 1e-6 or a2_min < spec.sieve_alpha - 1e-6:
                    violations.append(
                        f"ILLEGAL 2D REGION: {region.name!r} extends below sieve_alpha={spec.sieve_alpha:.4f}."
                    )
                a1_ok = a1_min >= t_min - 1e-6 and a1_max <= t_max + 1e-6
                a2_ok = a2_min >= t_min - 1e-6 and a2_max <= t_max + 1e-6
                eff_sum_min = max(a1_min + a2_min, region.bounds.get("sum_min", 0.0))
                eff_sum_max = min(a1_max + a2_max, region.bounds.get("sum_max", 1.0))
                sum_ok = (
                    a1_min + a2_min >= t_min - 1e-6
                    and eff_sum_min >= t_min - 1e-6
                    and eff_sum_max <= t_max + 1e-6
                )
                if a1_ok:
                    matching_subs.append("a1")
                if a2_ok:
                    matching_subs.append("a2")
                if sum_ok:
                    matching_subs.append("a1+a2")
                if not matching_subs:
                    violations.append(
                        f"ILLEGAL 2D ROLE-REVERSAL OUTSIDE TYPE II: {region.name!r} has no "
                        f"2D subproduct inside [{t_min:.4f}, {t_max:.4f}]."
                    )
            else:  # region.dim == 3
                a2_min = region.bounds["a2_min"]
                a3_min = region.bounds["a3_min"]
                if (
                    a1_min < spec.sieve_alpha - 1e-6
                    or a2_min < spec.sieve_alpha - 1e-6
                    or a3_min < spec.sieve_alpha - 1e-6
                ):
                    violations.append(
                        f"ILLEGAL 3D REGION: {region.name!r} extends below sieve_alpha={spec.sieve_alpha:.4f}."
                    )
                ok_3d, subs_3d, ranges_3d = check_3d_subproduct_legality(
                    region.bounds, t_min, t_max, tol=1e-6
                )
                if ok_3d:
                    matching_subs = subs_3d
                else:
                    summary = ", ".join(
                        f"{k}=[{v[0]:.4f},{v[1]:.4f}]" for k, v in ranges_3d.items()
                    )
                    violations.append(
                        f"ILLEGAL 3D ROLE-REVERSAL OUTSIDE TYPE II: {region.name!r} has NONE "
                        f"of its 7 subproducts contained in [{t_min:.4f}, {t_max:.4f}] ({summary})."
                    )

        return violations, matching_subs

    def _integrate_region(self, region: Harman3DRegion) -> float:
        a1_min = region.bounds.get("a1_min", 0.0)
        a1_max = region.bounds.get("a1_max", 0.0)
        if region.dim == 1:
            return integrate_buchstab_1d(a1_min, a1_max)
        if region.dim == 2:
            a2_min = region.bounds.get("a2_min", a1_min)
            a2_max = region.bounds.get("a2_max", 0.5)
            sum_max = region.bounds.get("sum_max", 1.0)
            return integrate_buchstab_2d(a1_min, a1_max, a2_min, a2_max, sum_max=sum_max)
        if region.dim == 3:
            a2_min = region.bounds.get("a2_min", a1_min)
            a2_max = region.bounds.get("a2_max", 0.5)
            a3_min = region.bounds.get("a3_min", a2_min)
            a3_max = region.bounds.get("a3_max", 0.5)
            sum_min = region.bounds.get("sum_min", 0.0)
            sum_max = region.bounds.get("sum_max", 1.0)
            return integrate_buchstab_3d(
                a1_min,
                a1_max,
                a2_min,
                a2_max,
                a3_min,
                a3_max,
                sum_min=sum_min,
                sum_max=sum_max,
                n_nodes=self.n_nodes_3d,
            )
        return 0.0


# ---------------------------------------------------------------------------
# 4. Optimal Disjoint 2D & 3D Buchstab Partition Builders
# ---------------------------------------------------------------------------


def build_disjoint_2d_gain_regions(
    *,
    a1_lo: float,
    a1_hi: float,
    a2_lo_floor: float,
    a2_hi_cap: float,
    t_min: float,
    t_max: float,
    n_sum_strips: int = 8,
    weight_factor: float = 1.0,
    prefix: str = "rr2d",
) -> tuple[list[Harman3DRegion], list[tuple[float, float, float, float]]]:
    """Construct pairwise-disjoint legal 2D role-reversal gain boxes inside [a1_lo, a1_hi] x [a2_lo_floor, a2_hi_cap].

    Covers all three legal 2D subproduct families without overlap:
    1. a1 in [t_min, t_max]
    2. a1 outside [t_min, t_max], a2 in [t_min, t_max]
    3. a1 < t_min, a2 < t_min, and a1 + a2 in [t_min, t_max] (tiled into `n_sum_strips` disjoint strips)

    Returns:
        (regions, covered_2d_boxes)
    """
    if t_max <= t_min + 1e-7 or a1_hi <= a1_lo + 1e-7 or a2_hi_cap <= a2_lo_floor + 1e-7:
        return [], []

    regions: list[Harman3DRegion] = []
    boxes: list[tuple[float, float, float, float]] = []

    def _add(name: str, x0: float, x1: float, y0: float, y1: float, sum_max: float = 1.0) -> None:
        if x1 <= x0 + 1e-7 or y1 <= y0 + 1e-7:
            return
        if y1 <= x0 + 1e-7:
            return
        regions.append(
            Harman3DRegion(
                name=name,
                kind="role_reversal_gain",
                dim=2,
                bounds={
                    "a1_min": x0,
                    "a1_max": x1,
                    "a2_min": y0,
                    "a2_max": y1,
                    "sum_max": sum_max,
                },
                sign=1,
                weight_factor=weight_factor,
            )
        )
        boxes.append((x0, x1, y0, y1))

    # Family 1: a1 inside [t_min, t_max].
    f1_lo = max(a1_lo, t_min)
    f1_hi = min(a1_hi, t_max)
    if f1_hi > f1_lo + 1e-7:
        _add(f"{prefix}_a1", f1_lo, f1_hi, max(a2_lo_floor, f1_lo), a2_hi_cap)

    # Family 2a: a1 < t_min, a2 inside [t_min, t_max].
    left_a1_hi = min(a1_hi, t_min)
    f2_a2_lo = max(a2_lo_floor, t_min)
    f2_a2_hi = min(a2_hi_cap, t_max)
    if left_a1_hi > a1_lo + 1e-7 and f2_a2_hi > f2_a2_lo + 1e-7:
        _add(f"{prefix}_a2_left", a1_lo, left_a1_hi, f2_a2_lo, f2_a2_hi)

    # Family 2b: a1 > t_max, a2 inside [t_min, t_max] (only possible if a2 >= a1 > t_max -> empty).

    # Family 3: a1 < t_min, a2 < t_min, and a1 + a2 in [t_min, t_max].
    if left_a1_hi > a1_lo + 1e-7 and t_min > a2_lo_floor + 1e-7:
        y_cap = min(a2_hi_cap, t_min)
        # On a1 in [x0, x1], a2 in [y0, y1]: need x0 + y0 >= t_min and x1 + y1 <= t_max.
        xs = np.linspace(a1_lo, left_a1_hi, n_sum_strips + 1)
        for i in range(n_sum_strips):
            x0 = float(xs[i])
            x1 = float(xs[i + 1])
            y0 = max(a2_lo_floor, x0, t_min - x0)
            y1 = min(y_cap, t_max - x1)
            if y1 > y0 + 1e-7:
                _add(f"{prefix}_sum_{i}", x0, x1, y0, y1, sum_max=t_max)

    return regions, boxes


def build_disjoint_3d_gain_regions(
    *,
    a1_lo: float,
    a1_hi: float,
    a2_lo_floor: float,
    t_min: float,
    t_max: float,
    existing_2d_boxes: list[tuple[float, float, float, float]],
    n_a1_strips: int = 6,
    n_a2_strips: int = 4,
    n_a3_strips: int = 8,
    weight_factor: float = 1.0,
    prefix: str = "rr3d",
) -> list[Harman3DRegion]:
    """Construct pairwise-disjoint legal 3D role-reversal gain boxes on the 2D-uncovered region.

    Targets the 2D-inaccessible triangle:
        a1_lo <= a1 <= a2,  a1 + a2 < t_min  (so a1, a2, and a1+a2 ALL miss [t_min, t_max]).

    Tiles (a1, a2) strictly inside this uncovered triangle (verified disjoint from every
    box in `existing_2d_boxes`), and for each (a1, a2) cell tiles a3 into disjoint sub-boxes
    keeping every 3D box where at least one of the 7 subproducts
    {a1, a2, a3, a1+a2, a1+a3, a2+a3, a1+a2+a3} lies completely inside [t_min, t_max].
    """
    if t_max <= t_min + 1e-7:
        return []

    # Uncovered triangle has a1 in [a1_lo, min(a1_hi, 0.25, t_min / 2)].
    tri_a1_hi = min(a1_hi, 0.25, 0.5 * t_min)
    if tri_a1_hi <= a1_lo + 1e-7:
        return []

    regions: list[Harman3DRegion] = []
    xs = np.linspace(a1_lo, tri_a1_hi, n_a1_strips + 1)
    idx = 0

    for i in range(n_a1_strips):
        x0 = float(xs[i])
        x1 = float(xs[i + 1])
        # Keep a1 + a2 <= t_min across the whole rectangle: a2_max <= t_min - x1.
        cell_a2_lo = max(a2_lo_floor, x0)
        cell_a2_hi = min(t_min - x1, (1.0 - x0) / 3.0)
        if cell_a2_hi <= cell_a2_lo + 1e-7:
            continue

        ys = np.linspace(cell_a2_lo, cell_a2_hi, n_a2_strips + 1)
        for j in range(n_a2_strips):
            y0 = float(ys[j])
            y1 = float(ys[j + 1])
            if y1 <= y0 + 1e-7:
                continue

            # Guarantee strict disjointness from all existing 2D gain boxes.
            if any(_box2d_overlaps((x0, x1, y0, y1), b2) for b2 in existing_2d_boxes):
                continue

            # Now tile a3 in [y0, (1 - x0 - y0) / 2] into disjoint sub-intervals.
            z_lo_all = y0
            z_hi_all = min(0.5, 0.5 * (1.0 - x0 - y0))
            if z_hi_all <= z_lo_all + 1e-7:
                continue

            # Collect canonical breakpoints in a3 where subproduct legality transitions occur.
            bps = {z_lo_all, z_hi_all}
            for cand in (
                t_min,
                t_max,
                t_min - y0,
                t_max - y1,
                t_min - x0,
                t_max - x1,
                t_min - x0 - y0,
                t_max - x1 - y1,
            ):
                if z_lo_all + 1e-7 < cand < z_hi_all - 1e-7:
                    bps.add(float(cand))
            # Also subdivide uniformly to capture diagonal sum bands cleanly.
            for z_u in np.linspace(z_lo_all, z_hi_all, n_a3_strips + 1):
                if z_lo_all + 1e-7 < float(z_u) < z_hi_all - 1e-7:
                    bps.add(float(z_u))

            sorted_bps = sorted(bps)
            for k in range(len(sorted_bps) - 1):
                z0 = sorted_bps[k]
                z1 = sorted_bps[k + 1]
                if z1 <= z0 + 1e-7:
                    continue
                box_bounds: dict[str, float] = {
                    "a1_min": x0,
                    "a1_max": x1,
                    "a2_min": y0,
                    "a2_max": y1,
                    "a3_min": z0,
                    "a3_max": z1,
                }
                ok, _subs, _ = check_3d_subproduct_legality(box_bounds, t_min, t_max, tol=1e-6)
                if not ok:
                    # Check if restricting sum_min/sum_max to [t_min, t_max] yields a legal
                    # a1+a2+a3 subproduct slice with positive volume.
                    eff_lo = max(x0 + y0 + z0, t_min)
                    eff_hi = min(x1 + y1 + z1, t_max)
                    if eff_hi > eff_lo + 1e-7:
                        cand_bounds = dict(box_bounds)
                        cand_bounds["sum_min"] = t_min
                        cand_bounds["sum_max"] = t_max
                        ok2, _, _ = check_3d_subproduct_legality(
                            cand_bounds, t_min, t_max, tol=1e-6
                        )
                        if ok2:
                            box_bounds = cand_bounds
                            ok = True
                if ok:
                    regions.append(
                        Harman3DRegion(
                            name=f"{prefix}_{idx}",
                            kind="role_reversal_gain",
                            dim=3,
                            bounds=box_bounds,
                            sign=1,
                            weight_factor=weight_factor,
                        )
                    )
                    idx += 1

    return regions


# ---------------------------------------------------------------------------
# 5. Obstruction-Driven 3D Harman Discovery Loop
# ---------------------------------------------------------------------------


@dataclass
class DiscoveryCaseResult:
    """Comparison of 2D baseline vs 3D Harman tree for a single (mode, regime, theta) benchmark."""

    mode: str
    regime: str
    theta: float
    sieve_alpha: float
    type_ii_window: tuple[float, float]
    baseline_2d_lower_bound: float
    canonical_2d_lower_bound: float | None
    best_3d_lower_bound: float
    lift_over_optimal_2d: float
    lift_over_canonical_2d: float | None
    gain_2d: float
    gain_3d: float
    n_3d_regions: int
    legal: bool
    obstructions_logged: int
    witness_recorded: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["type_ii_window"] = list(self.type_ii_window)
        return data


@dataclass
class Harman3DDiscoveryReport:
    """Full Phase 9 Workstream 5 discovery report across Chen/Twin Primes and Short Intervals."""

    quadrature_benchmark: dict[str, Any]
    twin_primes_results: list[DiscoveryCaseResult]
    chen_p2_results: list[DiscoveryCaseResult]
    short_interval_results: list[DiscoveryCaseResult]
    graph_summary: dict[str, Any]
    markdown_report: str
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "quadrature_benchmark": self.quadrature_benchmark,
            "twin_primes_results": [r.to_dict() for r in self.twin_primes_results],
            "chen_p2_results": [r.to_dict() for r in self.chen_p2_results],
            "short_interval_results": [r.to_dict() for r in self.short_interval_results],
            "graph_summary": self.graph_summary,
            "output_path": self.output_path,
        }


class Harman3DDiscoveryLoop:
    """Obstruction-driven search over legal 3D Harman Buchstab trees backed by ObstructionGraph."""

    def __init__(
        self,
        graph: ObstructionGraph | None = None,
        evaluator: Harman3DEvaluator | None = None,
        dispersion_bridge: DispersionToHarmanBridge | None = None,
        short_interval_checker: ShortIntervalZ3Checker | None = None,
    ) -> None:
        self.graph = graph if graph is not None else ObstructionGraph()
        self.short_interval_checker = short_interval_checker or ShortIntervalZ3Checker()
        self.evaluator = evaluator or Harman3DEvaluator(
            short_interval_checker=self.short_interval_checker
        )
        self.dispersion_bridge = dispersion_bridge or DispersionToHarmanBridge()

    def _log_obstruction(
        self,
        goal_node_id: str,
        *,
        mode: str,
        regime: str,
        theta: float,
        attempt_name: str,
        category: str,
        reason: str,
        details: dict[str, Any],
    ) -> str:
        claim_payload = {
            "route": "harman_3d",
            "mode": mode,
            "regime": regime,
            "theta": round(theta, 6),
            "attempt_name": attempt_name,
            "category": category,
            "variables": ["theta", "a1", "a2", "a3"],
            "constraints": [
                f"mode == {mode}",
                f"theta == {round(theta, 6)}",
                f"attempt == {attempt_name}",
                f"category == {category}",
            ],
        }
        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload=claim_payload,
            status="failed",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"mode": mode})
        obs_node = self.graph.add_node(
            node_type="obstruction",
            payload={
                "route": "harman_3d",
                "mode": mode,
                "regime": regime,
                "theta": round(theta, 6),
                "attempt_name": attempt_name,
                "category": category,
                "reason": reason,
                **details,
            },
            status="recorded",
        )
        self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"category": category})
        self.graph.mark_claim_failed(
            claim_payload,
            category=category,
            obstruction=reason,
            node_id=obs_node["id"],
        )
        return obs_node["id"]

    def _log_witness(
        self,
        goal_node_id: str,
        *,
        mode: str,
        regime: str,
        theta: float,
        spec_name: str,
        baseline_2d: float,
        best_3d: float,
        gain_3d: float,
        n_3d_regions: int,
    ) -> str:
        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "harman_3d",
                "mode": mode,
                "regime": regime,
                "theta": round(theta, 6),
                "spec_name": spec_name,
            },
            status="certified",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"mode": mode})
        wit_node = self.graph.add_node(
            node_type="witness",
            payload={
                "route": "harman_3d",
                "mode": mode,
                "regime": regime,
                "theta": round(theta, 6),
                "spec_name": spec_name,
                "baseline_2d_lower_bound": round(baseline_2d, 6),
                "best_3d_lower_bound": round(best_3d, 6),
                "lift_3d": round(best_3d - baseline_2d, 6),
                "gain_3d": round(gain_3d, 6),
                "n_3d_regions": n_3d_regions,
            },
            status="certified",
        )
        self.graph.add_edge(hyp_node["id"], wit_node["id"], "certified_by", {"mode": mode})
        return wit_node["id"]

    def _probe_illegal_3d_attempts(
        self,
        goal_node_id: str,
        *,
        base_spec: Harman3DSpec,
        existing_2d_boxes: list[tuple[float, float, float, float]],
    ) -> int:
        """Probe illegal 3D attempts (outside Type II and overlapping 2D) and log obstructions."""
        logged = 0
        t_min = base_spec.type_ii_min
        t_max = base_spec.type_ii_max
        alpha = base_spec.sieve_alpha

        # Probe 1: Illegal 3D box whose 7 subproducts all miss [t_min, t_max] (if t_min > 3*alpha).
        if t_min > 3.0 * alpha + 0.01:
            hi_bad = min(0.24, (t_min - 0.005) / 3.0)
            if hi_bad > alpha + 1e-4:
                bad_region = Harman3DRegion(
                    name="probe_illegal_subproduct_3d",
                    kind="role_reversal_gain",
                    dim=3,
                    bounds={
                        "a1_min": alpha,
                        "a1_max": hi_bad,
                        "a2_min": alpha,
                        "a2_max": hi_bad,
                        "a3_min": alpha,
                        "a3_max": hi_bad,
                    },
                    sign=1,
                    weight_factor=1.0,
                )
                bad_spec = Harman3DSpec(
                    name=f"{base_spec.name}_probe_illegal_subproduct",
                    mode=base_spec.mode,
                    theta=base_spec.theta,
                    sieve_alpha=base_spec.sieve_alpha,
                    type_ii_min=t_min,
                    type_ii_max=t_max,
                    type_i_max=base_spec.type_i_max,
                    regime=base_spec.regime,
                    regions=list(base_spec.regions) + [bad_region],
                )
                res = self.evaluator.evaluate(bad_spec)
                if not res.legal:
                    self._log_obstruction(
                        goal_node_id,
                        mode=base_spec.mode,
                        regime=base_spec.regime,
                        theta=base_spec.theta,
                        attempt_name=bad_spec.name,
                        category="harman_3d_illegal_subproduct",
                        reason=res.violations[0],
                        details={"violations": list(res.violations)},
                    )
                    logged += 1

        # Probe 2: Illegal 3D box overlapping an existing 2D role-reversal gain.
        if existing_2d_boxes:
            b2 = existing_2d_boxes[0]
            ov_a1_hi = min(b2[1], 0.24)
            ov_a2_hi = min(b2[3], 0.30)
            if ov_a1_hi > b2[0] + 1e-4 and ov_a2_hi > b2[2] + 1e-4:
                overlap_region = Harman3DRegion(
                    name="probe_overlap_2d_3d",
                    kind="role_reversal_gain",
                    dim=3,
                    bounds={
                        "a1_min": b2[0],
                        "a1_max": ov_a1_hi,
                        "a2_min": b2[2],
                        "a2_max": ov_a2_hi,
                        "a3_min": max(ov_a2_hi, t_min),
                        "a3_max": min(0.45, max(ov_a2_hi + 0.01, t_max)),
                    },
                    sign=1,
                    weight_factor=1.0,
                )
                ov_spec = Harman3DSpec(
                    name=f"{base_spec.name}_probe_overlap_2d",
                    mode=base_spec.mode,
                    theta=base_spec.theta,
                    sieve_alpha=base_spec.sieve_alpha,
                    type_ii_min=t_min,
                    type_ii_max=t_max,
                    type_i_max=base_spec.type_i_max,
                    regime=base_spec.regime,
                    regions=list(base_spec.regions) + [overlap_region],
                )
                res_ov = self.evaluator.evaluate(ov_spec)
                if not res_ov.legal:
                    self._log_obstruction(
                        goal_node_id,
                        mode=base_spec.mode,
                        regime=base_spec.regime,
                        theta=base_spec.theta,
                        attempt_name=ov_spec.name,
                        category="harman_3d_overlap_2d",
                        reason=res_ov.violations[0],
                        details={"violations": list(res_ov.violations)},
                    )
                    logged += 1

        return logged

    def explore_twin_primes_regime(
        self,
        goal_node_id: str,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.08,
    ) -> DiscoveryCaseResult:
        """Search 3D Buchstab partitions for Twin Primes under a Z3-certified dispersion regime."""
        window: CertifiedTypeIIWindow = self.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max

        base_1d = [
            Harman3DRegion(
                name="semiprime_and_buchstab_loss",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": sieve_alpha, "a1_max": 0.5},
                sign=-1,
                weight_factor=2.0,
            )
        ]

        # 2D optimal baseline.
        rr2d, boxes_2d = build_disjoint_2d_gain_regions(
            a1_lo=sieve_alpha,
            a1_hi=1.0 / 3.0,
            a2_lo_floor=sieve_alpha,
            a2_hi_cap=0.5,
            t_min=t_min,
            t_max=t_max,
            n_sum_strips=8,
            weight_factor=1.0,
        )
        spec_2d = Harman3DSpec(
            name=f"twin_2d_{regime}_th{theta:.4f}",
            mode="twin_primes",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=t_min,
            type_ii_max=t_max,
            regime=regime,
            regions=base_1d + rr2d,
        )
        res_2d = self.evaluator.evaluate(spec_2d)

        # Probe illegal 3D attempts and record obstructions.
        obs_count = self._probe_illegal_3d_attempts(
            goal_node_id, base_spec=spec_2d, existing_2d_boxes=boxes_2d
        )

        # Search over coarse vs refined 3D partition resolutions (logging suboptimal as obstruction).
        best_res = res_2d
        best_n3d = 0
        best_spec_name = spec_2d.name
        candidate_grids = [(3, 2, 4), (6, 4, 8)]

        for n1, n2, n3 in candidate_grids:
            rr3d = build_disjoint_3d_gain_regions(
                a1_lo=sieve_alpha,
                a1_hi=1.0 / 3.0,
                a2_lo_floor=sieve_alpha,
                t_min=t_min,
                t_max=t_max,
                existing_2d_boxes=boxes_2d,
                n_a1_strips=n1,
                n_a2_strips=n2,
                n_a3_strips=n3,
                weight_factor=1.0,
            )
            cand_spec = Harman3DSpec(
                name=f"twin_3d_{regime}_th{theta:.4f}_g{n1}x{n2}x{n3}",
                mode="twin_primes",
                theta=theta,
                sieve_alpha=sieve_alpha,
                type_ii_min=t_min,
                type_ii_max=t_max,
                regime=regime,
                regions=base_1d + rr2d + rr3d,
            )
            cand_res = self.evaluator.evaluate(cand_spec)
            if not cand_res.legal:
                self._log_obstruction(
                    goal_node_id,
                    mode="twin_primes",
                    regime=regime,
                    theta=theta,
                    attempt_name=cand_spec.name,
                    category="harman_3d_illegal_partition",
                    reason=cand_res.violations[0],
                    details={"violations": list(cand_res.violations)},
                )
                obs_count += 1
            elif cand_res.net_lower_bound > best_res.net_lower_bound + 1e-9:
                if best_n3d > 0:
                    # Previous coarser partition is now strictly suboptimal.
                    self._log_obstruction(
                        goal_node_id,
                        mode="twin_primes",
                        regime=regime,
                        theta=theta,
                        attempt_name=best_spec_name,
                        category="harman_3d_suboptimal_partition",
                        reason=(
                            f"Coarser 3D partition {best_spec_name} ({best_res.net_lower_bound:.6f}) "
                            f"dominated by {cand_spec.name} ({cand_res.net_lower_bound:.6f})."
                        ),
                        details={"lower_bound": best_res.net_lower_bound},
                    )
                    obs_count += 1
                best_res = cand_res
                best_n3d = len(rr3d)
                best_spec_name = cand_spec.name
            else:
                self._log_obstruction(
                    goal_node_id,
                    mode="twin_primes",
                    regime=regime,
                    theta=theta,
                    attempt_name=cand_spec.name,
                    category="harman_3d_saturated_by_2d",
                    reason=(
                        f"No uncovered 3D region outside 2D Type II window [{t_min:.4f}, {t_max:.4f}] "
                        f"at sieve_alpha={sieve_alpha:.4f}."
                    ),
                    details={"type_ii_window": [t_min, t_max], "n_3d_regions": len(rr3d)},
                )
                obs_count += 1

        lift = best_res.net_lower_bound - res_2d.net_lower_bound
        witness_recorded = False
        if best_res.legal and lift > 1e-9:
            self._log_witness(
                goal_node_id,
                mode="twin_primes",
                regime=regime,
                theta=theta,
                spec_name=best_spec_name,
                baseline_2d=res_2d.net_lower_bound,
                best_3d=best_res.net_lower_bound,
                gain_3d=best_res.total_gain_3d,
                n_3d_regions=best_n3d,
            )
            witness_recorded = True

        notes = (
            f"3D unlocks +{lift:.6f} over 2D across {best_n3d} disjoint 3D boxes (parity-honest deficit={best_res.deficit_to_zero:.6f})"
            if lift > 1e-9
            else f"2D already saturates all a1 <= 1/4 for Type II [{t_min:.4f}, {t_max:.4f}]"
        )
        return DiscoveryCaseResult(
            mode="twin_primes",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_window=(t_min, t_max),
            baseline_2d_lower_bound=res_2d.net_lower_bound,
            canonical_2d_lower_bound=None,
            best_3d_lower_bound=best_res.net_lower_bound,
            lift_over_optimal_2d=lift,
            lift_over_canonical_2d=None,
            gain_2d=best_res.total_gain_2d,
            gain_3d=best_res.total_gain_3d,
            n_3d_regions=best_n3d,
            legal=best_res.legal,
            obstructions_logged=obs_count,
            witness_recorded=witness_recorded,
            notes=notes,
        )

    def explore_chen_p2_regime(
        self,
        goal_node_id: str,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.08,
        split_beta: float = 0.08,
    ) -> DiscoveryCaseResult:
        """Search 3D Buchstab partitions for Chen p + 2 = P_2 under a Z3-certified dispersion regime.

        Uses the extended 2D switching loss box [sieve_alpha, 1/3] x [split_beta, 0.5] (weight -2.0)
        so that 3D role-reversal gains legally recover 4-almost-prime terms whose (a1, a2) miss the
        2D Type II window [t_min, t_max].
        """
        window: CertifiedTypeIIWindow = self.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max
        one_third = 1.0 / 3.0
        beta = max(sieve_alpha, min(one_third, split_beta))

        base_regions = [
            Harman3DRegion(
                name="chen_1d_weighted_sift",
                kind="discarded_loss",
                dim=1,
                bounds={"a1_min": sieve_alpha, "a1_max": one_third},
                sign=-1,
                weight_factor=0.5,
            ),
            Harman3DRegion(
                name="chen_3prime_switching_loss",
                kind="discarded_loss",
                dim=2,
                bounds={
                    "a1_min": sieve_alpha,
                    "a1_max": one_third,
                    "a2_min": beta,
                    "a2_max": 0.5,
                    "sum_max": 1.0,
                },
                sign=-1,
                weight_factor=2.0,
            ),
        ]

        rr2d, boxes_2d = build_disjoint_2d_gain_regions(
            a1_lo=sieve_alpha,
            a1_hi=one_third,
            a2_lo_floor=beta,
            a2_hi_cap=0.5,
            t_min=t_min,
            t_max=t_max,
            n_sum_strips=8,
            weight_factor=1.0,
        )
        spec_2d = Harman3DSpec(
            name=f"chen_2d_{regime}_th{theta:.4f}",
            mode="chen_P2",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=t_min,
            type_ii_max=t_max,
            regime=regime,
            regions=base_regions + rr2d,
        )
        res_2d = self.evaluator.evaluate(spec_2d)

        obs_count = self._probe_illegal_3d_attempts(
            goal_node_id, base_spec=spec_2d, existing_2d_boxes=boxes_2d
        )

        rr3d = build_disjoint_3d_gain_regions(
            a1_lo=sieve_alpha,
            a1_hi=one_third,
            a2_lo_floor=beta,
            t_min=t_min,
            t_max=t_max,
            existing_2d_boxes=boxes_2d,
            n_a1_strips=6,
            n_a2_strips=4,
            n_a3_strips=8,
            weight_factor=1.0,
        )
        spec_3d = Harman3DSpec(
            name=f"chen_3d_{regime}_th{theta:.4f}",
            mode="chen_P2",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=t_min,
            type_ii_max=t_max,
            regime=regime,
            regions=base_regions + rr2d + rr3d,
        )
        res_3d = self.evaluator.evaluate(spec_3d)
        lift = res_3d.net_lower_bound - res_2d.net_lower_bound

        witness_recorded = False
        if res_3d.legal and lift > 1e-9:
            self._log_witness(
                goal_node_id,
                mode="chen_P2",
                regime=regime,
                theta=theta,
                spec_name=spec_3d.name,
                baseline_2d=res_2d.net_lower_bound,
                best_3d=res_3d.net_lower_bound,
                gain_3d=res_3d.total_gain_3d,
                n_3d_regions=len(rr3d),
            )
            witness_recorded = True
        else:
            self._log_obstruction(
                goal_node_id,
                mode="chen_P2",
                regime=regime,
                theta=theta,
                attempt_name=spec_3d.name,
                category="harman_3d_saturated_by_2d" if res_3d.legal else "harman_3d_illegal_partition",
                reason=(
                    f"2D already saturates all 3D subproducts for [{t_min:.4f}, {t_max:.4f}]."
                    if res_3d.legal
                    else res_3d.violations[0]
                ),
                details={"type_ii_window": [t_min, t_max], "n_3d_regions": len(rr3d)},
            )
            obs_count += 1

        notes = (
            f"3D unlocks +{lift:.6f} over 2D across {len(rr3d)} disjoint 3D boxes"
            if lift > 1e-9
            else f"2D already saturates all a1 <= 1/4 for Type II [{t_min:.4f}, {t_max:.4f}]"
        )
        return DiscoveryCaseResult(
            mode="chen_P2",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_window=(t_min, t_max),
            baseline_2d_lower_bound=res_2d.net_lower_bound,
            canonical_2d_lower_bound=None,
            best_3d_lower_bound=res_3d.net_lower_bound if res_3d.legal else res_2d.net_lower_bound,
            lift_over_optimal_2d=max(0.0, lift) if res_3d.legal else 0.0,
            lift_over_canonical_2d=None,
            gain_2d=res_3d.total_gain_2d if res_3d.legal else res_2d.total_gain_2d,
            gain_3d=res_3d.total_gain_3d if res_3d.legal else 0.0,
            n_3d_regions=len(rr3d) if res_3d.legal else 0,
            legal=res_3d.legal,
            obstructions_logged=obs_count,
            witness_recorded=witness_recorded,
            notes=notes,
        )

    def explore_short_interval(
        self,
        goal_node_id: str,
        regime: str,
        theta: float,
    ) -> DiscoveryCaseResult:
        """Search 2D + 3D Buchstab partitions for primes in short intervals [x, x + x^theta]."""
        z3_bounds = self.short_interval_checker.check_bounds(regime, theta)
        a_i = z3_bounds.type_i_max
        m1, m2 = z3_bounds.type_ii_min, z3_bounds.type_ii_max
        has_t2 = z3_bounds.type_ii_feasible and m2 > m1 + 1e-9
        sieve_alpha = min(max(a_i, 1e-4), 0.5 - 1e-6)

        # Canonical 2D baseline from Phase 8 `ShortIntervalHarmanEvaluator`.
        si_eval = ShortIntervalHarmanEvaluator(self.short_interval_checker)
        canon_spec = si_eval.build_canonical_spec(regime, theta, include_role_reversal=True)
        canon_res = si_eval.evaluate(canon_spec)

        asymptotic: list[tuple[float, float]] = []
        if a_i > 1e-9:
            asymptotic.append((0.0, min(0.5, a_i)))
        if has_t2:
            asymptotic.append((m1, m2))
        uncovered = _uncovered_subintervals(sieve_alpha, 0.5, asymptotic, tol=1e-7)

        base_1d: list[Harman3DRegion] = []
        rr2d_all: list[Harman3DRegion] = []
        boxes_2d_all: list[tuple[float, float, float, float]] = []
        rr3d_all: list[Harman3DRegion] = []

        for g_idx, (u_lo, u_hi) in enumerate(uncovered):
            base_1d.append(
                Harman3DRegion(
                    name=f"discarded_1d_gap_{g_idx}",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": u_lo, "a1_max": u_hi},
                    sign=-1,
                    weight_factor=1.0,
                )
            )
            if has_t2:
                rr2d_g, boxes_g = build_disjoint_2d_gain_regions(
                    a1_lo=u_lo,
                    a1_hi=min(u_hi, 1.0 / 3.0),
                    a2_lo_floor=u_lo,
                    a2_hi_cap=0.5,
                    t_min=m1,
                    t_max=m2,
                    n_sum_strips=8,
                    weight_factor=1.0,
                    prefix=f"si_rr2d_g{g_idx}",
                )
                rr2d_all.extend(rr2d_g)
                boxes_2d_all.extend(boxes_g)

                rr3d_g = build_disjoint_3d_gain_regions(
                    a1_lo=u_lo,
                    a1_hi=min(u_hi, 0.25),
                    a2_lo_floor=u_lo,
                    t_min=m1,
                    t_max=m2,
                    existing_2d_boxes=boxes_g,
                    n_a1_strips=6,
                    n_a2_strips=4,
                    n_a3_strips=8,
                    weight_factor=1.0,
                    prefix=f"si_rr3d_g{g_idx}",
                )
                rr3d_all.extend(rr3d_g)

        spec_2d = Harman3DSpec(
            name=f"si_2d_{regime}_th{theta:.3f}",
            mode="short_interval",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=m1,
            type_ii_max=m2,
            type_i_max=a_i,
            regime=regime,
            regions=base_1d + rr2d_all,
        )
        res_2d = self.evaluator.evaluate(spec_2d)

        obs_count = self._probe_illegal_3d_attempts(
            goal_node_id, base_spec=spec_2d, existing_2d_boxes=boxes_2d_all
        )

        spec_3d = Harman3DSpec(
            name=f"si_3d_{regime}_th{theta:.3f}",
            mode="short_interval",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=m1,
            type_ii_max=m2,
            type_i_max=a_i,
            regime=regime,
            regions=base_1d + rr2d_all + rr3d_all,
        )
        res_3d = self.evaluator.evaluate(spec_3d)

        lift_opt2d = res_3d.net_lower_bound - res_2d.net_lower_bound
        lift_canon2d = res_3d.net_lower_bound - canon_res.lower_bound_density

        witness_recorded = False
        if res_3d.legal and (lift_opt2d > 1e-9 or lift_canon2d > 1e-9):
            self._log_witness(
                goal_node_id,
                mode="short_interval",
                regime=regime,
                theta=theta,
                spec_name=spec_3d.name,
                baseline_2d=res_2d.net_lower_bound,
                best_3d=res_3d.net_lower_bound,
                gain_3d=res_3d.total_gain_3d,
                n_3d_regions=len(rr3d_all),
            )
            witness_recorded = True
        else:
            self._log_obstruction(
                goal_node_id,
                mode="short_interval",
                regime=regime,
                theta=theta,
                attempt_name=spec_3d.name,
                category="harman_3d_saturated_by_2d" if res_3d.legal else "harman_3d_illegal_partition",
                reason=(
                    f"2*a_I={2*a_i:.4f} >= m1={m1:.4f}: 2D already covers all pairs in uncovered gap."
                    if res_3d.legal
                    else res_3d.violations[0]
                ),
                details={"a_i": a_i, "type_ii_window": [m1, m2]},
            )
            obs_count += 1

        if lift_opt2d > 1e-9:
            notes = (
                f"2*a_I={2*a_i:.4f} < m1={m1:.4f}: strictly 3D-only lift +{lift_opt2d:.6f} "
                f"over optimal 2D (+{lift_canon2d:.6f} over canonical 2D)"
            )
        elif lift_canon2d > 1e-9:
            notes = (
                f"2*a_I={2*a_i:.4f} >= m1={m1:.4f}: optimal 2D saturates 3D "
                f"(+{lift_canon2d:.6f} over canonical Phase-8 2D)"
            )
        else:
            notes = f"Zero uncovered gap (a_I={a_i:.4f} >= m1={m1:.4f}): full asymptotic 1.0"

        return DiscoveryCaseResult(
            mode="short_interval",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_window=(m1, m2),
            baseline_2d_lower_bound=res_2d.net_lower_bound,
            canonical_2d_lower_bound=canon_res.lower_bound_density,
            best_3d_lower_bound=res_3d.net_lower_bound,
            lift_over_optimal_2d=lift_opt2d,
            lift_over_canonical_2d=lift_canon2d,
            gain_2d=res_3d.total_gain_2d,
            gain_3d=res_3d.total_gain_3d,
            n_3d_regions=len(rr3d_all),
            legal=res_3d.legal,
            obstructions_logged=obs_count,
            witness_recorded=witness_recorded,
            notes=notes,
        )

    def benchmark_quadrature(self) -> dict[str, Any]:
        """Cross-check `integrate_buchstab_3d` against `scipy.integrate.tplquad` and Buchstab recursion."""
        # Test box 1: Buchstab recursion identity I_2 == I_{2,3-prime} + I_3
        a1_lo, a1_hi = 0.10, 0.14
        a2_lo, a2_hi = 0.15, 0.22
        t0 = time.perf_counter()
        i3_gl = integrate_buchstab_3d(a1_lo, a1_hi, a2_lo, a2_hi, a2_lo, 0.5, n_nodes=16)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        i2_ref = integrate_buchstab_2d(a1_lo, a1_hi, a2_lo, a2_hi)
        i2_3p = integrate_3prime_density_2d(a1_lo, a1_hi, a2_lo, a2_hi)
        i3_recursion = i2_ref - i2_3p
        recursion_err = abs(i3_gl - i3_recursion)

        # Test box 2: Direct comparison against scipy.integrate.tplquad on a sub-box
        b_args = (0.10, 0.13, 0.14, 0.18, 0.19, 0.28)
        t1 = time.perf_counter()
        i3_sub_gl = integrate_buchstab_3d(*b_args, n_nodes=16)
        sub_elapsed_ms = (time.perf_counter() - t1) * 1000.0
        i3_sub_scipy = integrate_buchstab_3d_scipy(*b_args, epsabs=1e-5, epsrel=1e-5)
        scipy_err = abs(i3_sub_gl - i3_sub_scipy)

        return {
            "recursion_box": [a1_lo, a1_hi, a2_lo, a2_hi],
            "i2_exact": i2_ref,
            "i2_3prime": i2_3p,
            "i3_from_recursion": i3_recursion,
            "i3_gauss_legendre": i3_gl,
            "recursion_abs_error": recursion_err,
            "recursion_elapsed_ms": elapsed_ms,
            "scipy_box": list(b_args),
            "i3_sub_gauss_legendre": i3_sub_gl,
            "i3_sub_scipy_tplquad": i3_sub_scipy,
            "scipy_abs_error": scipy_err,
            "sub_elapsed_ms": sub_elapsed_ms,
        }

    def run_campaign(
        self,
        *,
        output_report_path: str | Path | None = None,
    ) -> Harman3DDiscoveryReport:
        """Run the full Phase 9 Workstream 5 3D Harman discovery campaign and write Markdown report."""
        goal_node = self.graph.add_node(
            node_type="goal",
            payload={
                "route": "harman_3d",
                "goal": "Discover legal 3D Harman Buchstab role-reversal lifts over 2D baselines",
            },
            status="active",
        )
        goal_id = goal_node["id"]

        quad_bench = self.benchmark_quadrature()

        # 1. Twin Primes across BFI_bilinear, Polymath8a_TypeI_II_III, Maynard_trilinear_AP
        twin_specs: list[tuple[str, float, float]] = [
            ("BFI_bilinear", 0.55, 0.08),
            ("BFI_bilinear", 0.56, 0.08),
            ("Polymath8a_TypeI_II_III", 157.0 / 300.0, 0.08),
            ("Maynard_trilinear_AP", 0.60, 0.08),
        ]
        twin_results = [
            self.explore_twin_primes_regime(goal_id, reg, th, sieve_alpha=alpha)
            for reg, th, alpha in twin_specs
        ]

        # 2. Chen p + 2 = P_2 across the same three Z3 dispersion regimes
        chen_results = [
            self.explore_chen_p2_regime(goal_id, reg, th, sieve_alpha=alpha, split_beta=alpha)
            for reg, th, alpha in twin_specs
        ]

        # 3. Short Intervals at theta = 0.525, 0.535, 0.550 across BHP, Watt-Harman, HBI
        si_specs: list[tuple[str, float]] = [
            ("Baker_Harman_Pintz_2001", 0.525),
            ("Baker_Harman_Pintz_2001", 0.535),
            ("Baker_Harman_Pintz_2001", 0.550),
            ("Watt_Harman_1995", 0.525),
            ("Watt_Harman_1995", 0.535),
            ("Watt_Harman_1995", 0.550),
            ("HeathBrown_Iwaniec_1979", 0.525),
            ("HeathBrown_Iwaniec_1979", 0.535),
            ("HeathBrown_Iwaniec_1979", 0.550),
        ]
        si_results = [
            self.explore_short_interval(goal_id, reg, th) for reg, th in si_specs
        ]

        graph_summary = self.graph.summary()
        md = _render_markdown_report(
            quad_bench=quad_bench,
            twin_results=twin_results,
            chen_results=chen_results,
            si_results=si_results,
            graph_summary=graph_summary,
        )

        out_str: str | None = None
        if output_report_path is not None:
            out_path = Path(output_report_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")
            out_str = str(out_path)

        return Harman3DDiscoveryReport(
            quadrature_benchmark=quad_bench,
            twin_primes_results=twin_results,
            chen_p2_results=chen_results,
            short_interval_results=si_results,
            graph_summary=graph_summary,
            markdown_report=md,
            output_path=out_str,
        )


def _render_markdown_report(
    *,
    quad_bench: dict[str, Any],
    twin_results: list[DiscoveryCaseResult],
    chen_results: list[DiscoveryCaseResult],
    si_results: list[DiscoveryCaseResult],
    graph_summary: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Phase 9 Workstream 5: 3D Harman Buchstab Trees & Obstruction-Driven Discovery Report",
        "",
        "## 1. Fast Vectorized 3D Buchstab Quadrature Verification",
        "",
        "The 3D Buchstab density integral over ordered triple-factor regions $a_1 \\le a_2 \\le a_3$, $a_1 + a_2 + 2a_3 \\le 1$ is:",
        "",
        "$$I_3(R) = \\iiint_{R} \\frac{\\omega\\!\\left(\\frac{1 - a_1 - a_2 - a_3}{a_3}\\right)}{a_1 \\, a_2 \\, a_3^2} \\, da_3 \\, da_2 \\, da_1$$",
        "",
        "Normalized identically to `integrate_buchstab_1d` and `integrate_buchstab_2d` so that the exact Buchstab recursion identity $I_2(R_{12}) = I_{2,\\text{3-prime}}(R_{12}) + I_3(R_{12} \\times [a_2, (1-a_1-a_2)/2])$ holds.",
        "",
        "| Check | Gauss-Legendre (`n=16`) | Reference Value | Absolute Error | Elapsed (ms) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        (
            f"| Buchstab Recursion (`[0.10, 0.14] x [0.15, 0.22]`) | "
            f"{quad_bench['i3_gauss_legendre']:.8f} | {quad_bench['i3_from_recursion']:.8f} | "
            f"{quad_bench['recursion_abs_error']:.2e} | {quad_bench['recursion_elapsed_ms']:.2f} |"
        ),
        (
            f"| `scipy.integrate.tplquad` (`[0.10,0.13]x[0.14,0.18]x[0.19,0.28]`) | "
            f"{quad_bench['i3_sub_gauss_legendre']:.8f} | {quad_bench['i3_sub_scipy_tplquad']:.8f} | "
            f"{quad_bench['scipy_abs_error']:.2e} | {quad_bench['sub_elapsed_ms']:.2f} |"
        ),
        "",
        "## 2. Twin Primes (Parity-Honest Buchstab Deficit): 3D Lift over 2D",
        "",
        "Every 3D `role_reversal_gain` box is strictly disjoint from all 2D gains in $(a_1, a_2)$-projection and has at least one of the 7 non-empty subproducts $\\{a_1, a_2, a_3, a_1+a_2, a_1+a_3, a_2+a_3, a_1+a_2+a_3\\}$ contained inside the Z3-certified Type II window $[t_{\\min}, t_{\\max}]$. All results respect Selberg's parity barrier (`net_lower_bound < 0`).",
        "",
        "| Dispersion Regime | $\\theta$ | $\\alpha_0$ | Z3 Type II Window | 2D Baseline LB | 3D Tree LB | **3D Lift** | 3D Boxes | Legal |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in twin_results:
        win = f"[{r.type_ii_window[0]:.4f}, {r.type_ii_window[1]:.4f}]"
        lines.append(
            f"| `{r.regime}` | {r.theta:.5f} | {r.sieve_alpha:.2f} | {win} | "
            f"{r.baseline_2d_lower_bound:.6f} | {r.best_3d_lower_bound:.6f} | "
            f"**+{r.lift_over_optimal_2d:.6f}** | {r.n_3d_regions} | {r.legal} |"
        )

    lines.extend(
        [
            "",
            "## 3. Chen $p + 2 = P_2$: 3D Role-Reversal Lift over 2D",
            "",
            "Evaluated on the extended 2D switching-loss box $[\\alpha_0, 1/3] \\times [\\alpha_0, 0.5]$ (weight $-2.0$) with strictly disjoint 2D and 3D role-reversal gains (weight $\\le +1.0$).",
            "",
            "| Dispersion Regime | $\\theta$ | $\\alpha_0$ | Z3 Type II Window | 2D Baseline LB | 3D Tree LB | **3D Lift** | 3D Boxes | Legal |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for r in chen_results:
        win = f"[{r.type_ii_window[0]:.4f}, {r.type_ii_window[1]:.4f}]"
        lines.append(
            f"| `{r.regime}` | {r.theta:.5f} | {r.sieve_alpha:.2f} | {win} | "
            f"{r.baseline_2d_lower_bound:.6f} | {r.best_3d_lower_bound:.6f} | "
            f"**+{r.lift_over_optimal_2d:.6f}** | {r.n_3d_regions} | {r.legal} |"
        )

    lines.extend(
        [
            "",
            "## 4. Primes in Short Intervals $[x, x + x^\\theta]$ ($\\theta = 0.525, 0.535, 0.550$)",
            "",
            "Coupled to `ShortIntervalZ3Checker`. Strictly 3D-only lift over the *optimal* 2D baseline occurs whenever $2 \\alpha_I < m_1$ (where pairs $(a_1, a_2)$ with $a_1 + a_2 < m_1$ miss every 2D subproduct, yet triple-factor subproducts $a_1+a_2+a_3$, $a_2+a_3$, $a_3$ land inside $[m_1, m_2]$). Lift over the Phase-8 *canonical* 2D baseline is also shown.",
            "",
            "| Regime | $\\theta$ | $\\alpha_I$ | Z3 Type II Strip | Canonical 2D LB | Optimal 2D LB | 3D Tree LB | **3D Lift (vs Opt 2D)** | Lift (vs Canon 2D) | 3D Boxes |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in si_results:
        win = f"[{r.type_ii_window[0]:.4f}, {r.type_ii_window[1]:.4f}]"
        canon_s = f"{r.canonical_2d_lower_bound:.6f}" if r.canonical_2d_lower_bound is not None else "N/A"
        lift_c = f"+{r.lift_over_canonical_2d:.6f}" if r.lift_over_canonical_2d is not None else "N/A"
        lines.append(
            f"| `{r.regime}` | {r.theta:.3f} | {r.sieve_alpha:.4f} | {win} | {canon_s} | "
            f"{r.baseline_2d_lower_bound:.6f} | {r.best_3d_lower_bound:.6f} | "
            f"**+{r.lift_over_optimal_2d:.6f}** | {lift_c} | {r.n_3d_regions} |"
        )

    lines.extend(
        [
            "",
            "## 5. `ObstructionGraph` Discovery Loop Telemetry",
            "",
            f"- **Total Nodes**: {graph_summary['total_nodes']} (`goal`: {graph_summary['node_counts']['goal']}, `hypothesis`: {graph_summary['node_counts']['hypothesis']}, `obstruction`: {graph_summary['node_counts']['obstruction']}, `witness`: {graph_summary['node_counts']['witness']})",
            f"- **Total Edges**: {graph_summary['total_edges']} (`decomposed_to`: {graph_summary['edge_counts']['decomposed_to']}, `blocked_by`: {graph_summary['edge_counts']['blocked_by']}, `certified_by`: {graph_summary['edge_counts']['certified_by']})",
            f"- **Failed Claim Fingerprints Cached**: {graph_summary['failed_fingerprints_count']}",
            "- **Obstruction Categories**:",
        ]
    )
    for cat, count in graph_summary.get("obstruction_categories", {}).items():
        lines.append(f"  - `{cat}`: {count}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    loop = Harman3DDiscoveryLoop()
    report = loop.run_campaign(
        output_report_path=Path("results/phase9/harman_3d_report.md")
    )
    print(report.markdown_report)
