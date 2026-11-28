"""High-precision Buchstab/Dickman/linear-sieve functions and Harman-sieve decomposition evaluator.

Implements:
1. Exact/high-precision delay-differential equation (DDE) solvers for:
   - Buchstab function omega(u)
   - Dickman function rho(u)
   - Iwaniec / Jurkat-Richert linear sieve functions F(s) and f(s)
2. Harman-sieve / Chen-sieve Buchstab decomposition engine normalized to the
   Hardy-Littlewood twin-prime singular-series density 2 * C_2 * x / (log x)^2:
   - Legality checks for Type II bilinear ranges and parity-barrier anti-cheating
   - 1D and 2D Buchstab numerical integration via scipy.integrate.quad / dblquad
   - Built-in presets for Chen's P_2 theorem, honest Twin Primes Buchstab deficit,
     and hypothetical Type II bilinear widening experiments.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline

EULER_GAMMA: float = 0.5772156649015328606
E_GAMMA: float = math.exp(EULER_GAMMA)
E_NEG_GAMMA: float = math.exp(-EULER_GAMMA)
TWIN_PRIME_CONSTANT: float = 0.6601618158468695739

VALID_REGION_KINDS: tuple[str, ...] = (
    "type_i",
    "type_ii",
    "semiprime_loss",
    "role_reversal_gain",
    "discarded_loss",
)
VALID_TARGETS: tuple[str, ...] = ("chen_P2", "twin_primes")

_GRID_POINTS_PER_UNIT: int = 200
_OMEGA_MAX_K: int = 18
_RHO_MAX_K: int = 25
_LINEAR_SIEVE_MAX_K: int = 18


@lru_cache(maxsize=1)
def _build_buchstab_splines() -> dict[int, CubicSpline]:
    """Precompute C^infinity piecewise cubic splines for omega(u) on [k, k+1]."""
    n = _GRID_POINTS_PER_UNIT
    splines: dict[int, CubicSpline] = {}

    t1 = np.linspace(1.0, 2.0, n + 1)
    splines[1] = CubicSpline(t1, 1.0 / t1)

    t2 = np.linspace(2.0, 3.0, n + 1)
    splines[2] = CubicSpline(t2, (1.0 + np.log(t2 - 1.0)) / t2)

    for k in range(3, _OMEGA_MAX_K):
        prev = splines[k - 1]
        anti = prev.antiderivative()
        tk = np.linspace(float(k), float(k + 1), n + 1)
        base = float(k) * float(prev(float(k)))
        vals = (base + (anti(tk - 1.0) - anti(float(k - 1)))) / tk
        splines[k] = CubicSpline(tk, vals)

    return splines


@lru_cache(maxsize=1)
def _build_dickman_splines() -> dict[int, CubicSpline]:
    """Precompute piecewise cubic splines for Dickman's rho(u) on [k, k+1]."""
    n = _GRID_POINTS_PER_UNIT
    splines: dict[int, CubicSpline] = {}

    t0 = np.linspace(0.0, 1.0, n + 1)
    splines[0] = CubicSpline(t0, np.ones_like(t0))

    t1 = np.linspace(1.0, 2.0, n + 1)
    splines[1] = CubicSpline(t1, 1.0 - np.log(t1))

    for k in range(2, _RHO_MAX_K):
        prev = splines[k - 1]
        tk = np.linspace(float(k), float(k + 1), n + 1)
        # u * rho'(u) = -rho(u - 1)  =>  rho'(u) = -rho(u - 1) / u
        deriv_vals = -prev(tk - 1.0) / tk
        deriv_spline = CubicSpline(tk, deriv_vals)
        anti = deriv_spline.antiderivative()
        base = float(prev(float(k)))
        vals = np.maximum(0.0, base + (anti(tk) - anti(float(k))))
        splines[k] = CubicSpline(tk, vals)

    return splines


@lru_cache(maxsize=1)
def _build_linear_sieve_splines() -> tuple[dict[int, CubicSpline], dict[int, CubicSpline]]:
    """Precompute piecewise cubic splines for linear sieve functions F(s) and f(s)."""
    n = _GRID_POINTS_PER_UNIT
    f_upper: dict[int, CubicSpline] = {}
    f_lower: dict[int, CubicSpline] = {}

    t1 = np.linspace(1.0, 2.0, n + 1)
    f_upper[1] = CubicSpline(t1, 2.0 * E_GAMMA / t1)
    f_lower[1] = CubicSpline(t1, np.zeros_like(t1))

    t2 = np.linspace(2.0, 3.0, n + 1)
    f_upper[2] = CubicSpline(t2, 2.0 * E_GAMMA / t2)
    f_lower[2] = CubicSpline(t2, 2.0 * E_GAMMA * np.log(t2 - 1.0) / t2)

    t3 = np.linspace(3.0, 4.0, n + 1)
    f_lower[3] = CubicSpline(t3, 2.0 * E_GAMMA * np.log(t3 - 1.0) / t3)
    anti_fl2 = f_lower[2].antiderivative()
    fu3_vals = (3.0 * float(f_upper[2](3.0)) + (anti_fl2(t3 - 1.0) - anti_fl2(2.0))) / t3
    f_upper[3] = CubicSpline(t3, fu3_vals)

    for k in range(4, _LINEAR_SIEVE_MAX_K):
        tk = np.linspace(float(k), float(k + 1), n + 1)
        anti_fl = f_lower[k - 1].antiderivative()
        fu_vals = (
            float(k) * float(f_upper[k - 1](float(k)))
            + (anti_fl(tk - 1.0) - anti_fl(float(k - 1)))
        ) / tk
        f_upper[k] = CubicSpline(tk, fu_vals)

        anti_fu = f_upper[k - 1].antiderivative()
        fl_vals = (
            float(k) * float(f_lower[k - 1](float(k)))
            + (anti_fu(tk - 1.0) - anti_fu(float(k - 1)))
        ) / tk
        f_lower[k] = CubicSpline(tk, fl_vals)

    return f_upper, f_lower


def buchstab_omega(u: float) -> float:
    """Evaluate Buchstab's function omega(u) to high precision (< 1e-10 error).

    Satisfies:
    - omega(u) = 0 for u < 1
    - omega(u) = 1 / u for 1 <= u <= 2
    - omega(u) = (1 + log(u - 1)) / u for 2 <= u <= 3
    - d/du (u * omega(u)) = omega(u - 1) for u > 3
    - lim_{u -> inf} omega(u) = e^{-gamma} = 0.56145948...
    """
    if u < 1.0:
        return 0.0
    if u <= 2.0:
        return 1.0 / u
    if u <= 3.0:
        return (1.0 + math.log(u - 1.0)) / u
    k = int(math.floor(u))
    splines = _build_buchstab_splines()
    if k in splines:
        return float(splines[k](u))
    return E_NEG_GAMMA


def dickman_rho(u: float) -> float:
    """Evaluate Dickman's function rho(u) to high precision.

    Satisfies:
    - rho(u) = 0 for u < 0
    - rho(u) = 1 for 0 <= u <= 1
    - rho(u) = 1 - log(u) for 1 < u <= 2
    - u * rho'(u) = -rho(u - 1) for u > 2
    """
    if u < 0.0:
        return 0.0
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    k = int(math.floor(u))
    splines = _build_dickman_splines()
    if k in splines:
        return max(0.0, float(splines[k](u)))
    return 0.0


def linear_sieve_F(s: float) -> float:
    """Evaluate the Iwaniec / Jurkat-Richert linear sieve upper function F(s).

    Satisfies:
    - F(s) = 2 * e^gamma / s for 0 < s <= 3
    - (s * F(s))' = f(s - 1) for s > 3
    - lim_{s -> inf} F(s) = 1
    """
    if s <= 0.0:
        raise ValueError(f"linear_sieve_F requires s > 0, got {s}")
    if s <= 3.0:
        return 2.0 * E_GAMMA / s
    k = int(math.floor(s))
    f_upper, _ = _build_linear_sieve_splines()
    if k in f_upper:
        return float(f_upper[k](s))
    return 1.0


def linear_sieve_f(s: float) -> float:
    """Evaluate the Iwaniec / Jurkat-Richert linear sieve lower function f(s).

    Satisfies:
    - f(s) = 0 for s <= 2
    - f(s) = 2 * e^gamma * log(s - 1) / s for 2 <= s <= 4
    - (s * f(s))' = F(s - 1) for s > 4
    - lim_{s -> inf} f(s) = 1
    """
    if s <= 2.0:
        return 0.0
    if s <= 4.0:
        return 2.0 * E_GAMMA * math.log(s - 1.0) / s
    k = int(math.floor(s))
    _, f_lower = _build_linear_sieve_splines()
    if k in f_lower:
        return float(f_lower[k](s))
    return 1.0


@dataclass
class DecompositionRegion:
    """A 1D or 2D logarithmic prime-factor polytope in a Harman/Chen Buchstab decomposition."""

    name: str
    kind: str
    dim: int
    bounds: dict[str, float]
    sign: int
    weight_factor: float = 1.0


@dataclass
class HarmanDecompositionSpec:
    """Specification of a Harman/Chen sieve Buchstab decomposition."""

    name: str
    target: str
    theta: float
    sieve_alpha: float
    type_ii_min: float
    type_ii_max: float
    regions: list[DecompositionRegion] = field(default_factory=list)


@dataclass
class HarmanEvaluationResult:
    """Structured numerical evaluation and legality audit of a Buchstab decomposition."""

    spec_name: str
    target: str
    legal: bool
    violations: list[str]
    main_term_density: float
    region_contributions: list[dict[str, Any]]
    total_loss: float
    total_gain: float
    net_lower_bound: float
    deficit_to_zero: float
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def integrate_buchstab_1d(a1_min: float, a1_max: float) -> float:
    """Compute the 1D Buchstab density integral over [a1_min, a1_max].

    Normalized to the Hardy-Littlewood density 2 * C_2 * x / (log x)^2:
        I_1(a, b) = int_a^b omega((1 - alpha_1) / alpha_1) / alpha_1^2 d alpha_1

    This satisfies the exact Buchstab identity:
        omega(1 / alpha) / alpha - I_1(alpha, 1/2) = 1.0
    for all alpha in (0, 1/2].
    """
    if a1_max <= a1_min:
        return 0.0
    lo = max(1e-9, a1_min)
    hi = min(0.5, a1_max)
    if hi <= lo:
        return 0.0

    # Split at 1/3 where (1 - a)/a = 2 (derivative discontinuity of omega)
    points = [p for p in (1.0 / 3.0, 0.25, 0.2) if lo < p < hi]
    val, _ = integrate.quad(
        lambda a1: buchstab_omega((1.0 - a1) / a1) / (a1 * a1),
        lo,
        hi,
        points=points,
        epsabs=1e-8,
        epsrel=1e-8,
    )
    return float(val)


def integrate_buchstab_2d(
    a1_min: float,
    a1_max: float,
    a2_min: float,
    a2_max: float,
    sum_max: float = 1.0,
) -> float:
    """Compute the 2D Buchstab density integral over ordered variables alpha_1 <= alpha_2.

    Normalized to the Hardy-Littlewood density 2 * C_2 * x / (log x)^2:
        I_2 = iint omega((1 - a1 - a2) / a2) / (a1 * a2^2) da2 da1

    Subject to:
        a1_min <= a1 <= a1_max,
        max(a2_min, a1) <= a2 <= min(a2_max, (1 - a1) / 2, sum_max - a1).

    On the 3-prime region where (1 - a1 - a2) / a2 in [1, 2], the integrand simplifies
    identically to 1 / (a1 * a2 * (1 - a1 - a2)).
    """
    if a1_max <= a1_min or a2_max <= a2_min:
        return 0.0
    lo1 = max(1e-9, a1_min)
    hi1 = min(1.0 / 3.0, a1_max)
    if hi1 <= lo1:
        return 0.0

    def gfun(a1: float) -> float:
        return max(a2_min, a1)

    def hfun(a1: float) -> float:
        lo2 = gfun(a1)
        hi2 = min(a2_max, (1.0 - a1) / 2.0, sum_max - a1)
        return max(lo2, hi2)

    def integrand(a2: float, a1: float) -> float:
        u = (1.0 - a1 - a2) / a2
        if u < 1.0:
            return 0.0
        return buchstab_omega(u) / (a1 * a2 * a2)

    val, _ = integrate.dblquad(
        integrand,
        lo1,
        hi1,
        gfun,
        hfun,
        epsabs=1e-6,
        epsrel=1e-6,
    )
    return float(val)


def _merge_intervals(intervals: list[tuple[float, float]], tol: float = 1e-9) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent closed intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + tol:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _uncovered_subintervals(
    target_lo: float,
    target_hi: float,
    covered: list[tuple[float, float]],
    tol: float = 1e-6,
) -> list[tuple[float, float]]:
    """Return subintervals of [target_lo, target_hi] not covered by the given intervals."""
    clipped = [
        (max(target_lo, a), min(target_hi, b))
        for a, b in covered
        if b > target_lo + tol and a < target_hi - tol
    ]
    merged = _merge_intervals(clipped, tol=tol)
    gaps: list[tuple[float, float]] = []
    cursor = target_lo
    for start, end in merged:
        if start > cursor + tol:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if target_hi > cursor + tol:
        gaps.append((cursor, target_hi))
    return gaps


class HarmanSieveEvaluator:
    """Validates and evaluates Harman-sieve / Chen-sieve Buchstab decompositions."""

    _TOL: float = 1e-9

    def evaluate(self, spec: HarmanDecompositionSpec) -> HarmanEvaluationResult:
        """Validate legality and compute exact Buchstab integrals for a decomposition."""
        violations: list[str] = []
        diagnostics: list[str] = []

        # 1. Validate top-level spec parameters.
        if spec.target not in VALID_TARGETS:
            violations.append(
                f"Invalid target {spec.target!r}; expected one of {VALID_TARGETS}."
            )
        if not (0.0 < spec.theta <= 1.0):
            violations.append(
                f"Level of distribution theta={spec.theta} must lie in (0, 1]."
            )
        if not (0.0 < spec.sieve_alpha < 0.5):
            violations.append(
                f"Initial sifting exponent sieve_alpha={spec.sieve_alpha} must lie in (0, 0.5)."
            )
        if spec.type_ii_min < 0.0 or spec.type_ii_max > 1.0 or spec.type_ii_min > spec.type_ii_max:
            violations.append(
                f"Invalid Type II range [{spec.type_ii_min}, {spec.type_ii_max}]."
            )

        # 2. Compute main term density from linear sieve lower bound f(theta / sieve_alpha).
        if spec.sieve_alpha > 0.0 and spec.theta > 0.0:
            s_ratio = spec.theta / spec.sieve_alpha
            f_val = linear_sieve_f(s_ratio)
            main_term_density = (E_NEG_GAMMA / spec.sieve_alpha) * f_val
            diagnostics.append(
                f"Initial linear sieve S(A, x^{spec.sieve_alpha:.4f}) with theta={spec.theta:.4f}: "
                f"s={s_ratio:.4f}, f(s)={f_val:.6f}, main_term_density={main_term_density:.6f}."
            )
        else:
            main_term_density = 0.0

        # 3. Validate and evaluate each region.
        region_contributions: list[dict[str, Any]] = []
        covered_1d_subtractions: list[tuple[float, float]] = []
        gain_1d_intervals: list[tuple[float, float, str]] = []
        total_loss = 0.0
        total_gain = 0.0

        for region in spec.regions:
            reg_violations = self._validate_region(region, spec)
            violations.extend(reg_violations)

            raw_integral = self._integrate_region(region)
            signed_contribution = region.sign * region.weight_factor * raw_integral

            if signed_contribution < 0.0:
                total_loss += -signed_contribution
            else:
                total_gain += signed_contribution

            if region.dim == 1 and region.sign == -1:
                a1_min = region.bounds.get("a1_min", 0.0)
                a1_max = region.bounds.get("a1_max", 0.0)
                if a1_max > a1_min:
                    covered_1d_subtractions.append((a1_min, a1_max))
            elif region.dim == 1 and region.sign == 1:
                a1_min = region.bounds.get("a1_min", 0.0)
                a1_max = region.bounds.get("a1_max", 0.0)
                if a1_max > a1_min:
                    gain_1d_intervals.append((a1_min, a1_max, region.name))

            region_contributions.append(
                {
                    "name": region.name,
                    "kind": region.kind,
                    "dim": region.dim,
                    "bounds": dict(region.bounds),
                    "sign": region.sign,
                    "weight_factor": region.weight_factor,
                    "raw_integral": raw_integral,
                    "contribution": signed_contribution,
                }
            )

        # 3b. Enforce disjointness and containment for 1D positive role-reversal gain regions.
        tol = self._TOL
        sorted_gains = sorted(gain_1d_intervals, key=lambda x: (x[0], x[1]))
        for idx in range(len(sorted_gains) - 1):
            a_lo, a_hi, a_name = sorted_gains[idx]
            b_lo, b_hi, b_name = sorted_gains[idx + 1]
            if b_lo < a_hi - tol:
                violations.append(
                    f"OVERLAPPING ROLE-REVERSAL GAINS: {a_name!r} [{a_lo:.4f}, {a_hi:.4f}] and "
                    f"{b_name!r} [{b_lo:.4f}, {b_hi:.4f}] overlap (cannot double-count gains)."
                )
        for g_lo, g_hi, g_name in sorted_gains:
            uncovered = _uncovered_subintervals(g_lo, g_hi, covered_1d_subtractions)
            if uncovered:
                violations.append(
                    f"UNCONTAINED ROLE-REVERSAL GAIN: {g_name!r} [{g_lo:.4f}, {g_hi:.4f}] is not "
                    f"contained within subtracted 1D semiprime/Buchstab regions."
                )

        # 4. Parity-barrier coverage check for twin_primes and chen_P2 specs.
        if spec.target == "twin_primes" and 0.0 < spec.sieve_alpha < 0.5:
            gaps = _uncovered_subintervals(spec.sieve_alpha, 0.5, covered_1d_subtractions)
            if gaps:
                gap_str = ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in gaps)
                violations.append(
                    f"PARITY BARRIER CHEATING: twin_primes spec omits mandatory 1D Buchstab/"
                    f"semiprime subtraction on {gap_str} within [{spec.sieve_alpha:.4f}, 0.5000]."
                )
        elif spec.target == "chen_P2" and 0.0 < spec.sieve_alpha < 1.0 / 3.0:
            gaps = _uncovered_subintervals(spec.sieve_alpha, 1.0 / 3.0, covered_1d_subtractions)
            if gaps:
                gap_str = ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in gaps)
                violations.append(
                    f"CHEN COVERAGE VIOLATION: chen_P2 spec omits mandatory 1D Buchstab "
                    f"subtraction on {gap_str} within [{spec.sieve_alpha:.4f}, 0.3333]."
                )

        net_lower_bound = main_term_density + total_gain - total_loss
        deficit_to_zero = max(0.0, -net_lower_bound)
        legal = len(violations) == 0

        if legal:
            if net_lower_bound > 0.0:
                diagnostics.append(
                    f"POSITIVE LOWER BOUND ACHIEVED: net_lower_bound={net_lower_bound:.6f} "
                    f"(in units of 2*C_2*x/(log x)^2)."
                )
            else:
                diagnostics.append(
                    f"BUCHSTAB DEFICIT: net_lower_bound={net_lower_bound:.6f}, "
                    f"deficit_to_zero={deficit_to_zero:.6f}."
                )
        else:
            diagnostics.append(
                f"SPEC REJECTED with {len(violations)} legality violation(s)."
            )

        return HarmanEvaluationResult(
            spec_name=spec.name,
            target=spec.target,
            legal=legal,
            violations=violations,
            main_term_density=main_term_density,
            region_contributions=region_contributions,
            total_loss=total_loss,
            total_gain=total_gain,
            net_lower_bound=net_lower_bound,
            deficit_to_zero=deficit_to_zero,
            diagnostics=diagnostics,
        )

    def _validate_region(
        self, region: DecompositionRegion, spec: HarmanDecompositionSpec
    ) -> list[str]:
        violations: list[str] = []
        tol = self._TOL

        if region.kind not in VALID_REGION_KINDS:
            violations.append(
                f"Region {region.name!r}: invalid kind {region.kind!r}."
            )
        if region.dim not in (1, 2):
            violations.append(
                f"Region {region.name!r}: dim must be 1 or 2, got {region.dim}."
            )
        if region.sign not in (-1, 1):
            violations.append(
                f"Region {region.name!r}: sign must be +1 or -1, got {region.sign}."
            )
        if region.sign == 1 and region.kind != "role_reversal_gain":
            violations.append(
                f"ILLEGAL POSITIVE REGION: Region {region.name!r} (kind={region.kind!r}) has "
                f"sign=+1; only legal 'role_reversal_gain' regions may add positive contributions."
            )
        if region.weight_factor < 0.0:
            violations.append(
                f"Region {region.name!r}: weight_factor must be non-negative, got {region.weight_factor}."
            )
        if region.kind == "role_reversal_gain" and region.weight_factor > 1.0 + tol:
            violations.append(
                f"ILLEGAL GAIN WEIGHT: Region {region.name!r} (role_reversal_gain) has "
                f"weight_factor={region.weight_factor:.4f} > 1.0."
            )

        a1_min = region.bounds.get("a1_min")
        a1_max = region.bounds.get("a1_max")
        if a1_min is None or a1_max is None:
            violations.append(
                f"Region {region.name!r}: bounds must include 'a1_min' and 'a1_max'."
            )
            return violations

        if a1_min < 0.0 or a1_max > 0.5 + tol or a1_min > a1_max + tol:
            violations.append(
                f"Region {region.name!r}: invalid 1D bounds [{a1_min}, {a1_max}]."
            )

        if region.dim == 2:
            a2_min = region.bounds.get("a2_min")
            a2_max = region.bounds.get("a2_max")
            if a2_min is None or a2_max is None:
                violations.append(
                    f"Region {region.name!r}: 2D bounds must include 'a2_min' and 'a2_max'."
                )
                return violations
            if a2_min < 0.0 or a2_max > 0.5 + tol or a2_min > a2_max + tol:
                violations.append(
                    f"Region {region.name!r}: invalid a2 bounds [{a2_min}, {a2_max}]."
                )

        # Type II / role-reversal exponent range legality check.
        if region.kind in ("type_ii", "role_reversal_gain"):
            has_type_ii_range = spec.type_ii_max > spec.type_ii_min + tol
            if not has_type_ii_range:
                violations.append(
                    f"Region {region.name!r} ({region.kind}): no legal Type II range available "
                    f"[{spec.type_ii_min:.4f}, {spec.type_ii_max:.4f}]."
                )
            elif region.dim == 1:
                if a1_min < spec.type_ii_min - tol or a1_max > spec.type_ii_max + tol:
                    violations.append(
                        f"Region {region.name!r} ({region.kind}): 1D range "
                        f"[{a1_min:.4f}, {a1_max:.4f}] exceeds legal Type II range "
                        f"[{spec.type_ii_min:.4f}, {spec.type_ii_max:.4f}]."
                    )
            else:
                a2_min = region.bounds["a2_min"]
                a2_max = region.bounds["a2_max"]
                a1_ok = (a1_min >= spec.type_ii_min - tol) and (a1_max <= spec.type_ii_max + tol)
                a2_ok = (a2_min >= spec.type_ii_min - tol) and (a2_max <= spec.type_ii_max + tol)
                sum_ok = (
                    (a1_min + a2_min >= spec.type_ii_min - tol)
                    and (a1_max + a2_max <= spec.type_ii_max + tol)
                )
                if not (a1_ok or a2_ok or sum_ok):
                    violations.append(
                        f"Region {region.name!r} ({region.kind}): 2D prime-factor ranges "
                        f"a1=[{a1_min:.4f}, {a1_max:.4f}], a2=[{a2_min:.4f}, {a2_max:.4f}] "
                        f"have no subproduct inside legal Type II range "
                        f"[{spec.type_ii_min:.4f}, {spec.type_ii_max:.4f}]."
                    )

        # Twin primes anti-cheating: cannot under-weight 1D semiprime/Buchstab subtractions.
        if (
            spec.target == "twin_primes"
            and region.dim == 1
            and region.sign == -1
            and region.weight_factor < 1.0 - tol
        ):
            violations.append(
                f"PARITY BARRIER CHEATING: twin_primes 1D subtraction {region.name!r} has "
                f"weight_factor={region.weight_factor:.4f} < 1.0 (Chen-style half-weighting "
                f"is illegal when targeting primes P_1 instead of P_2)."
            )

        return violations

    def _integrate_region(self, region: DecompositionRegion) -> float:
        a1_min = region.bounds.get("a1_min", 0.0)
        a1_max = region.bounds.get("a1_max", 0.0)
        if region.dim == 1:
            return integrate_buchstab_1d(a1_min, a1_max)
        if region.dim == 2:
            a2_min = region.bounds.get("a2_min", a1_min)
            a2_max = region.bounds.get("a2_max", 0.5)
            sum_max = region.bounds.get("sum_max", 1.0)
            return integrate_buchstab_2d(a1_min, a1_max, a2_min, a2_max, sum_max=sum_max)
        return 0.0

    # ------------------------------------------------------------------
    # Built-in Presets
    # ------------------------------------------------------------------

    @staticmethod
    def chen_baseline_spec() -> HarmanDecompositionSpec:
        """Chen's classic p + 2 = P_2 weighted-sieve + switching decomposition under BV (theta=0.5).

        Starts from S(A, x^{1/10}) (s = 5), subtracts 1/2 of the 1D Buchstab sum on [1/10, 1/3],
        and subtracts the Chen role-reversal upper bound for 3-almost-primes p_1 p_2 p_3 with
        1/10 <= a1 < 1/3 <= a2 < (1 - a1)/2 (weight 1/2 * upper-sieve factor 4 = 2.0).
        Evaluates to a strictly positive net_lower_bound > 0.
        """
        return HarmanDecompositionSpec(
            name="chen_P2_baseline_BV",
            target="chen_P2",
            theta=0.5,
            sieve_alpha=0.1,
            type_ii_min=0.1,
            type_ii_max=1.0 / 3.0,
            regions=[
                DecompositionRegion(
                    name="chen_1d_weighted_sift",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": 0.1, "a1_max": 1.0 / 3.0},
                    sign=-1,
                    weight_factor=0.5,
                ),
                DecompositionRegion(
                    name="chen_3prime_switching_loss",
                    kind="discarded_loss",
                    dim=2,
                    bounds={
                        "a1_min": 0.1,
                        "a1_max": 1.0 / 3.0,
                        "a2_min": 1.0 / 3.0,
                        "a2_max": 0.5,
                        "sum_max": 1.0,
                    },
                    sign=-1,
                    weight_factor=2.0,
                ),
            ],
        )

    @staticmethod
    def twin_primes_naive_spec() -> HarmanDecompositionSpec:
        """Honest Twin Primes Buchstab decomposition under BV (theta=0.5) with no Type II input.

        Sifts by z = x^{1/10} and subtracts the full 1D Buchstab/semiprime range [0.1, 0.5]
        using the upper-bound sieve factor 2.0 (parity barrier). Evaluates to a strictly
        negative net_lower_bound < 0, quantifying the exact Buchstab deficit.
        """
        return HarmanDecompositionSpec(
            name="twin_primes_naive_BV",
            target="twin_primes",
            theta=0.5,
            sieve_alpha=0.1,
            type_ii_min=0.0,
            type_ii_max=0.0,
            regions=[
                DecompositionRegion(
                    name="semiprime_and_buchstab_loss",
                    kind="semiprime_loss",
                    dim=1,
                    bounds={"a1_min": 0.1, "a1_max": 0.5},
                    sign=-1,
                    weight_factor=2.0,
                ),
            ],
        )

    @staticmethod
    def twin_primes_hypothetical_type_ii_spec(
        type_ii_min: float,
        type_ii_max: float,
        *,
        theta: float = 0.5,
        sieve_alpha: float = 0.1,
    ) -> HarmanDecompositionSpec:
        """Hypothetical Twin Primes decomposition with Type II bilinear coverage [type_ii_min, type_ii_max].

        Partitions [sieve_alpha, 0.5] into:
        - exact-asymptotic Type II subtraction (weight_factor = 1.0) on the overlap with
          [type_ii_min, type_ii_max], and
        - upper-sieve semiprime_loss subtraction (weight_factor = 2.0) on the uncovered flanks.

        Widening [type_ii_min, type_ii_max] shrinks the Buchstab deficit monotonically.
        """
        regions: list[DecompositionRegion] = []
        ov_lo = max(sieve_alpha, type_ii_min)
        ov_hi = min(0.5, type_ii_max)

        if ov_hi > ov_lo + 1e-9:
            if ov_lo > sieve_alpha + 1e-9:
                regions.append(
                    DecompositionRegion(
                        name="left_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": sieve_alpha, "a1_max": ov_lo},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )
            regions.append(
                DecompositionRegion(
                    name="type_ii_asymptotic_subtraction",
                    kind="type_ii",
                    dim=1,
                    bounds={"a1_min": ov_lo, "a1_max": ov_hi},
                    sign=-1,
                    weight_factor=1.0,
                )
            )
            if ov_hi < 0.5 - 1e-9:
                regions.append(
                    DecompositionRegion(
                        name="right_semiprime_loss",
                        kind="semiprime_loss",
                        dim=1,
                        bounds={"a1_min": ov_hi, "a1_max": 0.5},
                        sign=-1,
                        weight_factor=2.0,
                    )
                )
        else:
            regions.append(
                DecompositionRegion(
                    name="full_semiprime_loss",
                    kind="semiprime_loss",
                    dim=1,
                    bounds={"a1_min": sieve_alpha, "a1_max": 0.5},
                    sign=-1,
                    weight_factor=2.0,
                )
            )

        return HarmanDecompositionSpec(
            name=f"twin_primes_type_ii_{type_ii_min:.3f}_{type_ii_max:.3f}",
            target="twin_primes",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=type_ii_min,
            type_ii_max=type_ii_max,
            regions=regions,
        )
