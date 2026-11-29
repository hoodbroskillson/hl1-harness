"""Phase 12 Workstream 3: Interval-Certified & Rational-Dual-Verified 4D Harman LP + Exponent-Pair Coupling Engine.

Implements:
1. Outward-Rounded Interval Buchstab & Linear-Sieve Enclosures (`omega_iv`, `linear_sieve_f_iv`,
   `certify_buchstab_cell_iv`, `BuchstabIntervalEnclosure`):
   - Uses `mpmath.iv` outward-rounded interval arithmetic with exact analytical formulas on
     u in [1, 2] (`1/u`, strictly decreasing), u in [2, 3] (`(1 + log(u-1))/u`, unimodal with
     exact maximum Omega = W(1) at u* = 1 + 1/Omega), and rigorous DDE Riemann-integral
     propagation on u >= 3 with invariant trapping intervals.
   - Certifies rigorous outward-rounded `[lo, hi]` enclosures for 1D, 2D, 3D, and 4D Buchstab
     cell integrals, converting `mpmath.iv` endpoints to exact outward-rounded `Fraction`s
     (`c_lo` lower bound on gain cells, `c_hi` upper bound on gain/loss cells).
2. Exponent-Pair -> Short-Interval / Harman Bridge (`ExponentPairToHarmanBridge`,
   `ExactBilinearRegime`):
   - Couples `ExponentPairEngine.generate_pareto_hull` + `verify_composite_regime`
     (e.g., Bourgain `(13/84, 55/84)` + Kim-Sarnak `7/64` vs Selberg `0`) to derive exact
     rational `Fraction` Type I / Type II bilinear ranges and feed them directly into
     `HarmanLPSolver`.
3. Exact Rational (`Fraction`) LP Primal & Dual Farkas Verifier (`RationalLPDualVerifier`,
   `CertifiedHarmanLPResult`, `CertifiedHarmanLPSolver`):
   - Takes the floating-point HiGHS primal/dual solution `(x, y)` for the hierarchical 2D+3D+4D
     Harman Buchstab LP.
   - Projects/rounds `x` to an exact `Fraction` vector `x_rat` that is 100% strictly
     primal-feasible (`0 <= x_rat <= 1`, `A_pack x_rat <= 1`), certifying a rigorous lower
     bound `c_lo . x_rat` on the Harman sieve gain.
   - Repairs the dual vector `y` to an exact `Fraction` vector `y_rat >= 0` satisfying
     `A^T y_rat >= c_hi` in exact `Fraction` arithmetic, certifying a rigorous upper bound
     `b . y_rat` on the discretized LP gain via weak duality (`c . x <= b . y`).
   - Computes exact rational `certified_net_lo`, `certified_net_hi`, and `duality_gap`.
4. Certified Sweeps (`run_certified_harman_sweeps`):
   - Short-interval primes (`HeathBrown_Iwaniec_1979`, `Baker_Harman_Pintz_2001` at theta=0.525,
     and Bourgain `(13/84, 55/84)` + Kim-Sarnak `7/64` vs Selberg `0` coupled regimes).
   - Chen's `p + 2 = P_2` (certifying strictly positive `certified_net_lo > 0`).
   - Twin Primes (certifying the parity-barrier upper bound `certified_net_hi < 0` via the
     exact rational dual certificate).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import lru_cache
import math
import time
from typing import Any

from mpmath import iv, mp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from hl1_harness.coupled_harman import CertifiedTypeIIWindow, DispersionToHarmanBridge
from hl1_harness.exponent_pair_engine import (
    BASE_EXPONENT_PAIRS,
    SPECTRAL_ASSUMPTIONS,
    CompositeZ3Result,
    ExponentPair,
    ExponentPairEngine,
    _frac_str,
    _to_fraction,
)
from hl1_harness.harman_lp_4d import (
    HarmanLPResult,
    HarmanLPSolver,
    LPCell,
)
from hl1_harness.harman_sieve import _uncovered_subintervals
from hl1_harness.short_interval_primes import (
    SHORT_INTERVAL_REGIMES,
    ShortIntervalZ3Checker,
)

# Configure mpmath interval precision (25 decimal digits is fast and leaves huge safety margin).
iv.dps = 25


# ---------------------------------------------------------------------------
# Exact Outward-Rounded Conversion between mpmath.iv and fractions.Fraction
# ---------------------------------------------------------------------------


def _mpf_tuple_to_exact_fraction(mpf_tuple: tuple[int, int, int, int]) -> Fraction:
    """Convert an mpmath internal 4-tuple `(sign, man, exp, bc)` to an exact dyadic Fraction."""
    sign, man, exp, _bc = mpf_tuple
    if man == 0:
        return Fraction(0, 1)
    signed_man = -man if sign else man
    if exp >= 0:
        return Fraction(signed_man << exp, 1)
    return Fraction(signed_man, 1 << (-exp))


def iv_to_outward_fractions(
    interval: Any,
    *,
    denom: int = 10**9,
) -> tuple[Fraction, Fraction]:
    """Convert an `mpmath.iv.mpf` to compact outward-rounded exact Fractions `(lo, hi)`.

    Guarantees mathematically:
        lo <= exact(interval.a) <= true_value <= exact(interval.b) <= hi.
    """
    a_tuple, b_tuple = interval._mpi_
    exact_lo = _mpf_tuple_to_exact_fraction(a_tuple)
    exact_hi = _mpf_tuple_to_exact_fraction(b_tuple)
    if denom <= 0:
        return exact_lo, exact_hi
    # floor(exact_lo * denom) / denom <= exact_lo
    lo_num = math.floor(exact_lo * denom)
    # ceil(exact_hi * denom) / denom >= exact_hi
    hi_num = math.ceil(exact_hi * denom)
    return Fraction(lo_num, denom), Fraction(hi_num, denom)


def _frac_to_iv(val: Fraction | float | int) -> Any:
    """Convert a Fraction, int, or float to an outward-rounded `mpmath.iv.mpf`."""
    if isinstance(val, Fraction):
        return iv.mpf(val.numerator) / iv.mpf(val.denominator)
    if isinstance(val, int):
        return iv.mpf(val)
    # Exact dyadic conversion for Python float
    f = Fraction(float(val))
    return iv.mpf(f.numerator) / iv.mpf(f.denominator)


def _iv_hull(a: Any, b: Any) -> Any:
    """Return the interval hull [min(a.a, b.a), max(a.b, b.b)] of two `mpmath.iv.mpf` values."""
    lo = a.a if a.a <= b.a else b.a
    hi = a.b if a.b >= b.b else b.b
    return iv.mpf([lo, hi])


# ---------------------------------------------------------------------------
# 1. Rigorous Outward-Rounded Interval Enclosures for omega(u) and f(s)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _omega_peak_constants() -> tuple[Any, Any]:
    """Compute rigorous outward-rounded intervals for the Omega constant W(1) and u* = 1 + 1/W(1).

    On [2, 3], omega(u) = (1 + log(u - 1)) / u has a unique local maximum at u* = 1 + t*
    where t* * log(t*) = 1, i.e., log(t*) = W(1) = Omega, t* = 1/Omega, and omega(u*) = Omega.
    We verify the enclosure using the strictly increasing function h(w) = w * exp(w) - 1
    via sign change at endpoints in `mpmath.iv`.
    """
    with mp.workdps(35):
        w_approx = mp.lambertw(1)
        w_lo = w_approx - mp.mpf("1e-20")
        w_hi = w_approx + mp.mpf("1e-20")
    # Rigorously verify sign change of h(w) = w * exp(w) - 1 in mpmath.iv
    iv_lo = iv.mpf(w_lo)
    iv_hi = iv.mpf(w_hi)
    h_lo = iv_lo * iv.exp(iv_lo) - 1
    h_hi = iv_hi * iv.exp(iv_hi) - 1
    assert h_lo.b < 0 and h_hi.a > 0, "Failed to bracket Omega = W(1)"
    omega_star = iv.mpf([iv_lo.a, iv_hi.b])
    u_star = iv.mpf(1) + iv.mpf(1) / omega_star
    return omega_star, u_star


def _omega_exact_on_1_3(u_lo: Any, u_hi: Any) -> Any:
    """Rigorous outward-rounded enclosure of omega(u) for [u_lo, u_hi] subset [1, 3]."""
    one = iv.mpf(1)
    two = iv.mpf(2)
    res: Any | None = None

    # Piece 1: [1, 2], omega(u) = 1/u (strictly decreasing)
    if u_lo <= two.b and u_hi >= one.a:
        a = u_lo if u_lo >= one.a else one.a
        b = u_hi if u_hi <= two.b else two.b
        if a <= b:
            # 1/b <= omega(u) <= 1/a
            val_hi = one / iv.mpf(a)
            val_lo = one / iv.mpf(b)
            piece1 = iv.mpf([val_lo.a, val_hi.b])
            res = piece1 if res is None else _iv_hull(res, piece1)

    # Piece 2: [2, 3], omega(u) = (1 + log(u - 1)) / u, unimodal with unique peak at u*
    three = iv.mpf(3)
    if u_hi >= two.a and u_lo <= three.b:
        a = u_lo if u_lo >= two.a else two.a
        b = u_hi if u_hi <= three.b else three.b
        if a <= b:
            omega_star, u_star = _omega_peak_constants()
            iv_a = iv.mpf(a)
            iv_b = iv.mpf(b)
            fa = (one + iv.log(iv_a - one)) / iv_a if a > two.a else iv.mpf([0.5, 0.5])
            fb = (one + iv.log(iv_b - one)) / iv_b if b > two.a else iv.mpf([0.5, 0.5])
            min_end = fa.a if fa.a <= fb.a else fb.a
            if b <= u_star.a:
                max_val = fb.b
            elif a >= u_star.b:
                max_val = fa.b
            else:
                # Peak u* lies inside [a, b]
                max_val = omega_star.b
                if fa.b > max_val:
                    max_val = fa.b
                if fb.b > max_val:
                    max_val = fb.b
            piece2 = iv.mpf([min_end, max_val])
            res = piece2 if res is None else _iv_hull(res, piece2)

    assert res is not None
    return res


@lru_cache(maxsize=1)
def _build_omega_iv_table(
    steps_per_unit: int = 20,
    max_k: int = 12,
) -> tuple[int, int, list[Any], Any]:
    """Build a rigorous `mpmath.iv` piecewise enclosure table for omega(u) on [3, max_k].

    Uses the exact Buchstab DDE integral identity:
        u * omega(u) = u0 * omega(u0) + int_{u0 - 1}^{u - 1} omega(t) dt
    propagated step-by-step over uniform subintervals of width h = 1 / steps_per_unit.

    Also computes a rigorous invariant trapping interval `tail_iv` valid for ALL u >= max_k:
    by the DDE, if omega(t) in [m, M] for all t in [max_k - 1, max_k], then omega(u) in [m, M]
    for all u >= max_k by induction!
    """
    h = iv.mpf(1) / iv.mpf(steps_per_unit)
    # table[idx] encloses omega(u) for u in [1 + idx/steps, 1 + (idx+1)/steps]
    n_total = (max_k - 1) * steps_per_unit
    table: list[Any] = [iv.mpf(0)] * n_total

    # Exact enclosures on [1, 3] (first 2 * steps_per_unit cells)
    for idx in range(2 * steps_per_unit):
        u0 = iv.mpf(1) + iv.mpf(idx) * h
        u1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        table[idx] = _omega_exact_on_1_3(u0.a, u1.b)

    # Exact point value of 3 * omega(3) = 1 + log(2)
    cur_u_omega = iv.mpf(1) + iv.log(iv.mpf(2))

    # Propagate on [3, max_k] using u * omega(u) = cur_u_omega + int_{u0-1}^{u-1} omega(t) dt
    for idx in range(2 * steps_per_unit, n_total):
        u0 = iv.mpf(1) + iv.mpf(idx) * h
        u1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        u_cell = iv.mpf([u0.a, u1.b])
        prev_cell_omega = table[idx - steps_per_unit]  # encloses omega on [u0-1, u1-1]
        # For any u in [u0, u1], int_{u0-1}^{u-1} omega(t) dt in [0, h] * prev_cell_omega
        partial_int = iv.mpf([0, h.b]) * prev_cell_omega
        u_omega_cell = cur_u_omega + partial_int
        table[idx] = u_omega_cell / u_cell
        # Advance exact right endpoint u1 * omega(u1) = cur_u_omega + int_{u0-1}^{u1-1} omega(t) dt
        cur_u_omega = cur_u_omega + h * prev_cell_omega

    # Invariant trapping interval for all u >= max_k: hull over [max_k - 1, max_k]
    last_unit = table[(max_k - 2) * steps_per_unit : (max_k - 1) * steps_per_unit]
    tail_iv = last_unit[0]
    for cell_iv in last_unit[1:]:
        tail_iv = _iv_hull(tail_iv, cell_iv)

    return steps_per_unit, max_k, table, tail_iv


def omega_iv(u_interval: Any) -> Any:
    """Return a rigorous outward-rounded `mpmath.iv.mpf` enclosure of `buchstab_omega(u)` on `u_interval`."""
    if not isinstance(u_interval, iv.mpf):
        u_interval = _frac_to_iv(u_interval)

    u_lo = u_interval.a
    u_hi = u_interval.b

    # Purely below 1 -> identically 0
    if u_hi < 1:
        return iv.mpf([0, 0])

    res: Any | None = None
    if u_lo < 1:
        res = iv.mpf([0, 0])

    # Overlap with [1, 3]
    if u_hi >= 1 and u_lo <= 3:
        a = u_lo if u_lo >= 1 else iv.mpf(1).a
        b = u_hi if u_hi <= 3 else iv.mpf(3).b
        if a <= b:
            part_13 = _omega_exact_on_1_3(a, b)
            res = part_13 if res is None else _iv_hull(res, part_13)

    # Overlap with [3, inf)
    if u_hi > 3:
        steps_per_unit, max_k, table, tail_iv = _build_omega_iv_table()
        if u_lo < max_k:
            a_f = max(3.0, float(u_lo))
            b_f = min(float(max_k), float(u_hi))
            idx_lo = max(2 * steps_per_unit, int(math.floor((a_f - 1.0) * steps_per_unit)))
            idx_hi = min(len(table) - 1, int(math.ceil((b_f - 1.0) * steps_per_unit)))
            for idx in range(idx_lo, idx_hi + 1):
                res = table[idx] if res is None else _iv_hull(res, table[idx])
        if u_hi >= max_k:
            res = tail_iv if res is None else _iv_hull(res, tail_iv)

    assert res is not None
    return res


@lru_cache(maxsize=1)
def _build_linear_sieve_iv_table(
    steps_per_unit: int = 20,
    max_k: int = 12,
) -> tuple[int, int, list[Any], list[Any], Any, Any]:
    """Build rigorous `mpmath.iv` tables for linear sieve functions F(s) and f(s) on [1, max_k].

    Uses exact closed forms on [1, 3] (for F) and [1, 4] (for f), and DDE propagation:
        (s * F(s))' = f(s - 1)  for s > 3,
        (s * f(s))' = F(s - 1)  for s > 4,
    plus the exact monotonicity trapping bounds f(max_k) <= f(s) <= 1 <= F(s) <= F(max_k)
    for all s >= max_k.
    """
    h = iv.mpf(1) / iv.mpf(steps_per_unit)
    e_gamma = iv.exp(iv.euler)
    two_eg = iv.mpf(2) * e_gamma
    n_total = (max_k - 1) * steps_per_unit
    f_up: list[Any] = [iv.mpf(0)] * n_total
    f_lo: list[Any] = [iv.mpf(0)] * n_total

    # F(s) = 2 e^gamma / s on [1, 3] (strictly decreasing)
    for idx in range(2 * steps_per_unit):
        s0 = iv.mpf(1) + iv.mpf(idx) * h
        s1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        f_up[idx] = iv.mpf([(two_eg / s1).a, (two_eg / s0).b])

    # f(s) = 0 on [1, 2]; f(s) = 2 e^gamma log(s - 1) / s on [2, 4] (strictly increasing)
    for idx in range(steps_per_unit):
        f_lo[idx] = iv.mpf([0, 0])
    for idx in range(steps_per_unit, 3 * steps_per_unit):
        s0 = iv.mpf(1) + iv.mpf(idx) * h
        s1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        v0 = iv.mpf([0, 0]) if idx == steps_per_unit else two_eg * iv.log(s0 - 1) / s0
        v1 = two_eg * iv.log(s1 - 1) / s1
        f_lo[idx] = iv.mpf([v0.a, v1.b])

    # Exact values at s = 3 (for s*F(s)) and s = 4 (for s*f(s))
    cur_sF = two_eg  # 3 * F(3) = 2 e^gamma
    cur_sf = two_eg * iv.log(iv.mpf(3))  # 4 * f(4) = 2 e^gamma log(3)

    # Propagate F on [3, 4] using f on [2, 3]
    for idx in range(2 * steps_per_unit, 3 * steps_per_unit):
        s0 = iv.mpf(1) + iv.mpf(idx) * h
        s1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        s_cell = iv.mpf([s0.a, s1.b])
        prev_f = f_lo[idx - steps_per_unit]
        f_up[idx] = (cur_sF + iv.mpf([0, h.b]) * prev_f) / s_cell
        cur_sF = cur_sF + h * prev_f

    # Propagate both F and f on [4, max_k]
    for idx in range(3 * steps_per_unit, n_total):
        s0 = iv.mpf(1) + iv.mpf(idx) * h
        s1 = iv.mpf(1) + iv.mpf(idx + 1) * h
        s_cell = iv.mpf([s0.a, s1.b])

        prev_f = f_lo[idx - steps_per_unit]
        f_up[idx] = (cur_sF + iv.mpf([0, h.b]) * prev_f) / s_cell
        cur_sF = cur_sF + h * prev_f

        prev_F = f_up[idx - steps_per_unit]
        f_lo[idx] = (cur_sf + iv.mpf([0, h.b]) * prev_F) / s_cell
        cur_sf = cur_sf + h * prev_F

    tail_F = iv.mpf([1, f_up[-1].b])
    tail_f = iv.mpf([f_lo[-1].a, 1])
    return steps_per_unit, max_k, f_up, f_lo, tail_F, tail_f


def linear_sieve_f_iv(s_val: Fraction | float | Any) -> Any:
    """Return a rigorous outward-rounded `mpmath.iv.mpf` enclosure of `linear_sieve_f(s)`."""
    s_iv = s_val if isinstance(s_val, iv.mpf) else _frac_to_iv(s_val)
    if s_iv.b <= 2:
        return iv.mpf([0, 0])
    e_gamma = iv.exp(iv.euler)
    two_eg = iv.mpf(2) * e_gamma
    if s_iv.a >= 2 and s_iv.b <= 4:
        # Strictly increasing on [2, 4]
        v0 = iv.mpf([0, 0]) if s_iv.a <= 2 else two_eg * iv.log(iv.mpf(s_iv.a) - 1) / iv.mpf(s_iv.a)
        v1 = two_eg * iv.log(iv.mpf(s_iv.b) - 1) / iv.mpf(s_iv.b)
        return iv.mpf([v0.a, v1.b])

    steps_per_unit, max_k, _f_up, f_lo, _tail_F, tail_f = _build_linear_sieve_iv_table()
    res: Any | None = None
    if s_iv.a < 2:
        res = iv.mpf([0, 0])
    if s_iv.a < max_k and s_iv.b >= 1:
        a_f = max(1.0, float(s_iv.a))
        b_f = min(float(max_k), float(s_iv.b))
        idx_lo = max(0, int(math.floor((a_f - 1.0) * steps_per_unit)))
        idx_hi = min(len(f_lo) - 1, int(math.ceil((b_f - 1.0) * steps_per_unit)))
        for idx in range(idx_lo, idx_hi + 1):
            res = f_lo[idx] if res is None else _iv_hull(res, f_lo[idx])
    if s_iv.b >= max_k:
        res = tail_f if res is None else _iv_hull(res, tail_f)
    assert res is not None
    return res


# ---------------------------------------------------------------------------
# 2. Outward-Rounded Interval Buchstab Cell Enclosures (1D / 2D / 3D / 4D)
# ---------------------------------------------------------------------------


@dataclass
class BuchstabIntervalEnclosure:
    """Rigorous outward-rounded interval enclosure of a 1D/2D/3D/4D Buchstab integral."""

    dim: int
    bounds: dict[str, float]
    lo: Fraction
    hi: Fraction
    width: Fraction
    subdivisions: tuple[int, ...]
    n_interior_boxes: int
    n_boundary_boxes: int

    @property
    def lo_float(self) -> float:
        return float(self.lo)

    @property
    def hi_float(self) -> float:
        return float(self.hi)

    @property
    def mid_float(self) -> float:
        return 0.5 * (float(self.lo) + float(self.hi))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "bounds": dict(self.bounds),
            "lo": _frac_str(self.lo),
            "hi": _frac_str(self.hi),
            "lo_float": float(self.lo),
            "hi_float": float(self.hi),
            "width_float": float(self.width),
            "subdivisions": list(self.subdivisions),
            "n_interior_boxes": self.n_interior_boxes,
            "n_boundary_boxes": self.n_boundary_boxes,
        }


def _iv_grid(lo: float, hi: float, n: int, *, geometric: bool = False) -> list[tuple[Any, Any]]:
    """Partition [lo, hi] into `n` exact adjacent `mpmath.iv` subintervals."""
    lo_iv = _frac_to_iv(lo)
    hi_iv = _frac_to_iv(hi)
    if n <= 1:
        return [(lo_iv, hi_iv)]
    pts: list[Any] = [lo_iv]
    if geometric and lo > 0.0 and hi > lo:
        ratio = (hi / lo) ** (1.0 / n)
        cur = lo
        for _ in range(1, n):
            cur *= ratio
            pts.append(_frac_to_iv(cur))
    else:
        step = (hi_iv - lo_iv) / iv.mpf(n)
        for i in range(1, n):
            pts.append(lo_iv + iv.mpf(i) * step)
    pts.append(hi_iv)
    return [(pts[i], pts[i + 1]) for i in range(n)]


def certify_buchstab_cell_iv(
    dim: int,
    bounds: dict[str, float],
    *,
    sum_min: float = 0.0,
    sum_max: float = 1.0,
    subdivisions: tuple[int, ...] | None = None,
    denom: int = 10**9,
) -> BuchstabIntervalEnclosure:
    """Compute a rigorous outward-rounded `[lo, hi]` enclosure for a 1D, 2D, 3D, or 4D Buchstab integral.

    Every sub-box is evaluated in `mpmath.iv` outward-rounded interval arithmetic using
    `omega_iv(u)`. Sub-boxes strictly inside the ordered simplex contribute `[f_lo * vol, f_hi * vol]`;
    sub-boxes straddling a simplex boundary contribute `[0, f_hi * vol]`; exterior boxes contribute `[0, 0]`.
    Endpoints are converted to exact outward-rounded `Fraction`s guaranteeing `lo <= I_true <= hi`.
    """
    if dim not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported Buchstab dimension dim={dim}; expected 1, 2, 3, or 4.")

    zero = Fraction(0, 1)
    one_iv = iv.mpf(1)
    two_iv = iv.mpf(2)
    sum_min_iv = _frac_to_iv(sum_min)
    sum_max_iv = _frac_to_iv(sum_max)

    if dim == 1:
        n1 = subdivisions[0] if subdivisions else 24
        lo1 = max(1e-9, float(bounds["a1_min"]))
        hi1 = min(0.5, float(bounds["a1_max"]))
        if hi1 <= lo1 + 1e-15:
            return BuchstabIntervalEnclosure(1, dict(bounds), zero, zero, zero, (n1,), 0, 0)
        # Split at exact derivative discontinuities 1/3 and 1/4 if inside
        splits = [lo1]
        for pt in (0.25, 1.0 / 3.0):
            if lo1 + 1e-12 < pt < hi1 - 1e-12:
                splits.append(pt)
        splits.append(hi1)
        total_lo = iv.mpf(0)
        total_hi = iv.mpf(0)
        n_int = 0
        for s_lo, s_hi in zip(splits[:-1], splits[1:]):
            n_seg = max(6, int(round(n1 * math.log(s_hi / s_lo) / math.log(hi1 / lo1))))
            for x0, x1 in _iv_grid(s_lo, s_hi, n_seg, geometric=True):
                x_iv = iv.mpf([x0.a, x1.b])
                # Exact integral of 1/x^2 over [x0, x1] is (1/x0 - 1/x1)
                w_x = one_iv / x0 - one_iv / x1
                u_iv = (one_iv - x_iv) / x_iv
                contrib = omega_iv(u_iv) * w_x
                total_lo = total_lo + iv.mpf(contrib.a)
                total_hi = total_hi + iv.mpf(contrib.b)
                n_int += 1
        lo_rat, hi_rat = iv_to_outward_fractions(iv.mpf([total_lo.a, total_hi.b]), denom=denom)
        lo_rat = max(zero, lo_rat)
        return BuchstabIntervalEnclosure(1, dict(bounds), lo_rat, hi_rat, hi_rat - lo_rat, (n1,), n_int, 0)

    if dim == 2:
        n1, n2 = subdivisions if subdivisions else (6, 5)
        lo1 = max(1e-9, float(bounds["a1_min"]))
        hi1 = min(1.0 / 3.0, float(bounds["a1_max"]))
        a2_min = float(bounds["a2_min"])
        a2_max = float(bounds["a2_max"])
        if hi1 <= lo1 + 1e-15 or a2_max <= a2_min + 1e-15:
            return BuchstabIntervalEnclosure(2, dict(bounds), zero, zero, zero, (n1, n2), 0, 0)

        a2_min_iv = _frac_to_iv(a2_min)
        a2_max_iv = _frac_to_iv(a2_max)
        total_lo = iv.mpf(0)
        total_hi = iv.mpf(0)
        n_int = 0
        n_bnd = 0

        # For each a1-panel [x0, x1], integrate guaranteed-interior y-slice for lo and enclosing y-slice for hi.
        for x0, x1 in _iv_grid(lo1, hi1, n1):
            x_iv = iv.mpf([x0.a, x1.b])
            w_x = iv.log(x1 / x0)  # exact int_{x0}^{x1} da1 / a1

            # Enclosing y-range for a1 in [x0, x1] (for rigorous upper bound)
            y_lo_out_a = max(a2_min_iv.a, x0.a)
            y_hi_out_b = min(a2_max_iv.b, ((one_iv - x0) / two_iv).b, (sum_max_iv - x0).b)
            if y_hi_out_b <= y_lo_out_a:
                continue

            # Guaranteed interior y-range for all a1 in [x0, x1] (for rigorous lower bound)
            y_lo_in_b = max(a2_min_iv.b, x1.b)
            y_hi_in_a = min(a2_max_iv.a, ((one_iv - x1) / two_iv).a, (sum_max_iv - x1).a)

            # Evaluate enclosing y-grid for upper bound (and interior sub-boxes for lower bound)
            y_lo_f = float(y_lo_out_a)
            y_hi_f = float(y_hi_out_b)
            if y_hi_f <= y_lo_f + 1e-15:
                continue
            for y0, y1 in _iv_grid(y_lo_f, y_hi_f, n2):
                y_iv = iv.mpf([y0.a, y1.b])
                w_y = one_iv / y0 - one_iv / y1  # exact int_{y0}^{y1} da2 / a2^2
                u_iv = (one_iv - x_iv - y_iv) / y_iv
                contrib = omega_iv(u_iv) * w_x * w_y
                total_hi = total_hi + iv.mpf(contrib.b)

                # Strict interior check: x1 <= y0, x1 + 2*y1 <= 1, x1 + y1 <= sum_max, y0 >= a2_min, y1 <= a2_max
                if (
                    y0.a >= y_lo_in_b
                    and y1.b <= y_hi_in_a
                    and (x1 + two_iv * y1).b <= 1
                    and (x1 + y1).b <= sum_max_iv.a
                ):
                    total_lo = total_lo + iv.mpf(contrib.a)
                    n_int += 1
                else:
                    n_bnd += 1

        lo_rat, hi_rat = iv_to_outward_fractions(iv.mpf([total_lo.a, total_hi.b]), denom=denom)
        lo_rat = max(zero, lo_rat)
        return BuchstabIntervalEnclosure(
            2, dict(bounds), lo_rat, hi_rat, hi_rat - lo_rat, (n1, n2), n_int, n_bnd
        )

    if dim == 3:
        n1, n2, n3 = subdivisions if subdivisions else (3, 3, 3)
        lo1 = max(1e-9, float(bounds["a1_min"]))
        hi1 = min(0.25, float(bounds["a1_max"]), float(bounds["a2_max"]), float(bounds["a3_max"]))
        a2_min, a2_max = float(bounds["a2_min"]), float(bounds["a2_max"])
        a3_min, a3_max = float(bounds["a3_min"]), float(bounds["a3_max"])
        if hi1 <= lo1 + 1e-15 or a2_max <= a2_min + 1e-15 or a3_max <= a3_min + 1e-15:
            return BuchstabIntervalEnclosure(3, dict(bounds), zero, zero, zero, (n1, n2, n3), 0, 0)

        total_lo = iv.mpf(0)
        total_hi = iv.mpf(0)
        n_int = 0
        n_bnd = 0

        for x0, x1 in _iv_grid(lo1, hi1, n1):
            x_iv = iv.mpf([x0.a, x1.b])
            w_x = iv.log(x1 / x0)
            y_lo = max(a2_min, float(x0.a))
            y_hi = min(a2_max, a3_max, (1.0 - float(x0.a)) / 3.0)
            if y_hi <= y_lo + 1e-15:
                continue
            for y0, y1 in _iv_grid(y_lo, y_hi, n2):
                y_iv = iv.mpf([y0.a, y1.b])
                w_xy = w_x * iv.log(y1 / y0)
                z_lo = max(a3_min, float(y0.a), sum_min - float(x1.b) - float(y1.b))
                z_hi = min(a3_max, 0.5 * (1.0 - float(x0.a) - float(y0.a)), sum_max - float(x0.a) - float(y0.a))
                if z_hi <= z_lo + 1e-15:
                    continue
                for z0, z1 in _iv_grid(z_lo, z_hi, n3):
                    # Exterior check
                    if (
                        y1.b <= x0.a
                        or z1.b <= y0.a
                        or (x0 + y0 + two_iv * z0).a >= 1
                        or (x0 + y0 + z0).a >= sum_max_iv.b
                        or (x1 + y1 + z1).b <= sum_min_iv.a
                    ):
                        continue
                    z_iv = iv.mpf([z0.a, z1.b])
                    w_z = one_iv / z0 - one_iv / z1
                    u_iv = (one_iv - x_iv - y_iv - z_iv) / z_iv
                    contrib = omega_iv(u_iv) * w_xy * w_z
                    total_hi = total_hi + iv.mpf(contrib.b)

                    is_interior = (
                        x1.b <= y0.a
                        and y1.b <= z0.a
                        and (x1 + y1 + two_iv * z1).b <= 1
                        and (x1 + y1 + z1).b <= sum_max_iv.a
                        and (x0 + y0 + z0).a >= sum_min_iv.b
                    )
                    if is_interior:
                        total_lo = total_lo + iv.mpf(contrib.a)
                        n_int += 1
                    else:
                        n_bnd += 1

        lo_rat, hi_rat = iv_to_outward_fractions(iv.mpf([total_lo.a, total_hi.b]), denom=denom)
        lo_rat = max(zero, lo_rat)
        return BuchstabIntervalEnclosure(
            3, dict(bounds), lo_rat, hi_rat, hi_rat - lo_rat, (n1, n2, n3), n_int, n_bnd
        )

    # dim == 4
    n1, n2, n3, n4 = subdivisions if subdivisions else (2, 2, 2, 2)
    lo1 = max(1e-9, float(bounds["a1_min"]))
    hi1 = min(
        0.2,
        float(bounds["a1_max"]),
        float(bounds["a2_max"]),
        float(bounds["a3_max"]),
        float(bounds["a4_max"]),
    )
    a2_min, a2_max = float(bounds["a2_min"]), float(bounds["a2_max"])
    a3_min, a3_max = float(bounds["a3_min"]), float(bounds["a3_max"])
    a4_min, a4_max = float(bounds["a4_min"]), float(bounds["a4_max"])
    if (
        hi1 <= lo1 + 1e-15
        or a2_max <= a2_min + 1e-15
        or a3_max <= a3_min + 1e-15
        or a4_max <= a4_min + 1e-15
    ):
        return BuchstabIntervalEnclosure(4, dict(bounds), zero, zero, zero, (n1, n2, n3, n4), 0, 0)

    total_lo = iv.mpf(0)
    total_hi = iv.mpf(0)
    n_int = 0
    n_bnd = 0

    for x0, x1 in _iv_grid(lo1, hi1, n1):
        x_iv = iv.mpf([x0.a, x1.b])
        w_x = iv.log(x1 / x0)
        y_lo = max(a2_min, float(x0.a))
        y_hi = min(a2_max, a3_max, a4_max, 0.25 * (1.0 - float(x0.a)))
        if y_hi <= y_lo + 1e-15:
            continue
        for y0, y1 in _iv_grid(y_lo, y_hi, n2):
            y_iv = iv.mpf([y0.a, y1.b])
            w_xy = w_x * iv.log(y1 / y0)
            z_lo = max(a3_min, float(y0.a))
            z_hi = min(a3_max, a4_max, (1.0 - float(x0.a) - float(y0.a)) / 3.0)
            if z_hi <= z_lo + 1e-15:
                continue
            for z0, z1 in _iv_grid(z_lo, z_hi, n3):
                z_iv = iv.mpf([z0.a, z1.b])
                w_xyz = w_xy * iv.log(z1 / z0)
                s123_lo_f = float(x0.a) + float(y0.a) + float(z0.a)
                s123_hi_f = float(x1.b) + float(y1.b) + float(z1.b)
                v_lo = max(a4_min, float(z0.a), sum_min - s123_hi_f)
                v_hi = min(a4_max, 0.5 * (1.0 - s123_lo_f), sum_max - s123_lo_f)
                if v_hi <= v_lo + 1e-15:
                    continue
                for v0, v1 in _iv_grid(v_lo, v_hi, n4):
                    if (
                        y1.b <= x0.a
                        or z1.b <= y0.a
                        or v1.b <= z0.a
                        or (x0 + y0 + z0 + two_iv * v0).a >= 1
                        or (x0 + y0 + z0 + v0).a >= sum_max_iv.b
                        or (x1 + y1 + z1 + v1).b <= sum_min_iv.a
                    ):
                        continue
                    v_iv = iv.mpf([v0.a, v1.b])
                    w_v = one_iv / v0 - one_iv / v1
                    u_iv = (one_iv - x_iv - y_iv - z_iv - v_iv) / v_iv
                    contrib = omega_iv(u_iv) * w_xyz * w_v
                    total_hi = total_hi + iv.mpf(contrib.b)

                    is_interior = (
                        x1.b <= y0.a
                        and y1.b <= z0.a
                        and z1.b <= v0.a
                        and (x1 + y1 + z1 + two_iv * v1).b <= 1
                        and (x1 + y1 + z1 + v1).b <= sum_max_iv.a
                        and (x0 + y0 + z0 + v0).a >= sum_min_iv.b
                    )
                    if is_interior:
                        total_lo = total_lo + iv.mpf(contrib.a)
                        n_int += 1
                    else:
                        n_bnd += 1

    lo_rat, hi_rat = iv_to_outward_fractions(iv.mpf([total_lo.a, total_hi.b]), denom=denom)
    lo_rat = max(zero, lo_rat)
    return BuchstabIntervalEnclosure(
        4, dict(bounds), lo_rat, hi_rat, hi_rat - lo_rat, (n1, n2, n3, n4), n_int, n_bnd
    )


# ---------------------------------------------------------------------------
# 3. Exponent-Pair -> Short-Interval / Harman Bridge
# ---------------------------------------------------------------------------


@dataclass
class ExactBilinearRegime:
    """Exact rational Type I / Type II bilinear ranges derived from an ExponentPair + spectral axiom."""

    label: str
    mode: str  # "short_interval" | "ap_dispersion"
    pair_name: str
    pair_k: Fraction
    pair_l: Fraction
    spectral_assumption: str
    theta_spec: Fraction
    assume_rh: bool
    theta: Fraction
    type_i_max: Fraction
    type_ii_min: Fraction
    type_ii_max: Fraction
    type_ii_feasible: bool
    proved_mu_half: Fraction
    proved_divisor_delta: Fraction
    optimal_theta_ap: Fraction | None
    derivation_verified: bool
    z3_feasible: bool
    diagnostics: list[str] = field(default_factory=list)

    @property
    def custom_bounds_float(self) -> tuple[float, float, float]:
        """Return `(type_i_max, type_ii_min, type_ii_max)` as floats for `HarmanLPSolver`."""
        return (
            float(self.type_i_max),
            float(self.type_ii_min) if self.type_ii_feasible else 0.0,
            float(self.type_ii_max) if self.type_ii_feasible else 0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "mode": self.mode,
            "pair_name": self.pair_name,
            "pair_k": _frac_str(self.pair_k),
            "pair_l": _frac_str(self.pair_l),
            "spectral_assumption": self.spectral_assumption,
            "theta_spec": _frac_str(self.theta_spec),
            "assume_rh": self.assume_rh,
            "theta": _frac_str(self.theta),
            "theta_float": float(self.theta),
            "type_i_max": _frac_str(self.type_i_max),
            "type_i_max_float": float(self.type_i_max),
            "type_ii_min": _frac_str(self.type_ii_min),
            "type_ii_max": _frac_str(self.type_ii_max),
            "type_ii_window_float": [float(self.type_ii_min), float(self.type_ii_max)],
            "type_ii_feasible": self.type_ii_feasible,
            "proved_mu_half": _frac_str(self.proved_mu_half),
            "proved_divisor_delta": _frac_str(self.proved_divisor_delta),
            "optimal_theta_ap": (
                _frac_str(self.optimal_theta_ap) if self.optimal_theta_ap is not None else None
            ),
            "derivation_verified": self.derivation_verified,
            "z3_feasible": self.z3_feasible,
            "diagnostics": list(self.diagnostics),
        }


class ExponentPairToHarmanBridge:
    """Bridges `ExponentPairEngine` Pareto-hull & Z3 spectral regimes into `HarmanLPSolver`."""

    def __init__(
        self,
        *,
        engine: ExponentPairEngine | None = None,
        harman_solver: HarmanLPSolver | None = None,
        max_hull_depth: int = 4,
    ) -> None:
        self.engine = engine or ExponentPairEngine()
        self.harman_solver = harman_solver or HarmanLPSolver()
        self.max_hull_depth = max_hull_depth
        self._pareto_hull: list[ExponentPair] | None = None

    def get_pareto_hull(self, max_depth: int | None = None) -> list[ExponentPair]:
        """Return (and cache) the exact rational Pareto convex hull of exponent pairs."""
        depth = self.max_hull_depth if max_depth is None else max_depth
        if self._pareto_hull is None or depth != self.max_hull_depth:
            hull = self.engine.generate_pareto_hull(max_depth=depth)
            if depth == self.max_hull_depth:
                self._pareto_hull = hull
            return hull
        return self._pareto_hull

    def select_best_pair(
        self,
        *,
        objective: str = "mu_half",
        max_depth: int | None = None,
    ) -> ExponentPair:
        """Select the Pareto-optimal exponent pair minimizing `mu_half` or `divisor_delta`."""
        hull = self.get_pareto_hull(max_depth=max_depth)
        if objective == "mu_half":
            return min(hull, key=lambda p: (p.mu_half_bound, p.depth, p.name))
        if objective == "divisor_delta":
            return min(hull, key=lambda p: (p.divisor_delta_bound, p.depth, p.name))
        raise ValueError(f"Unknown objective {objective!r}; choose 'mu_half' or 'divisor_delta'.")

    def derive_short_interval_regime(
        self,
        pair: ExponentPair | str,
        theta: Fraction | float | str,
        *,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
    ) -> ExactBilinearRegime:
        """Derive exact rational Type I & Type II ranges for short-interval primes `[x, x + x^theta]`.

        Uses `ExponentPairEngine.verify_composite_regime` to obtain Z3-verified exact rational
        `mu = proved_mu_half` and spectral gap `theta_spec` (`7/64` Kim-Sarnak or `0` Selberg):
            type_i_max = clamp(2*theta - 1 + (1/4 - mu) + (7/64 - theta_spec)/4, 0, 1/2)
            t_min_raw  = 11/10 + mu + theta_spec/2 - 2*theta
            type_ii    = [max(0, t_min_raw), 1 - max(0, t_min_raw)]  (feasible iff t_min_raw < 1/2).
        """
        ep = self._resolve_pair(pair)
        theta_f = _to_fraction(theta)
        theta_spec = SPECTRAL_ASSUMPTIONS[spectral_assumption]
        z3_res: CompositeZ3Result = self.engine.verify_composite_regime(
            ep,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
        )
        verified = self.engine.verify_derivation(ep)
        mu = z3_res.proved_mu_half

        # Exact rational Type I upper bound (monotone improving as mu and theta_spec decrease)
        alpha_i_raw = (
            2 * theta_f
            - Fraction(1, 1)
            + (Fraction(1, 4) - mu)
            + (Fraction(7, 64) - theta_spec) * Fraction(1, 4)
        )
        alpha_i = max(Fraction(0, 1), min(Fraction(1, 2), alpha_i_raw))

        # Exact rational symmetric Type II window [t_min, 1 - t_min]
        t_min_raw = Fraction(11, 10) + mu + theta_spec * Fraction(1, 2) - 2 * theta_f
        if t_min_raw < Fraction(1, 2):
            t_min = max(Fraction(0, 1), t_min_raw)
            t_max = Fraction(1, 1) - t_min
            feasible = True
        else:
            t_min = Fraction(0, 1)
            t_max = Fraction(0, 1)
            feasible = False

        label = f"{ep.word}+{spectral_assumption}" + ("+RH" if assume_rh else "")
        diag = list(z3_res.diagnostics)
        diag.append(
            f"Exact rational short-interval bridge at theta={_frac_str(theta_f)}: "
            f"mu(1/2)<={_frac_str(mu)}, theta_spec={_frac_str(theta_spec)} -> "
            f"Type I<={_frac_str(alpha_i)} ({float(alpha_i):.5f}), "
            f"Type II=[{_frac_str(t_min)}, {_frac_str(t_max)}] "
            f"([{float(t_min):.5f}, {float(t_max):.5f}])."
        )
        return ExactBilinearRegime(
            label=label,
            mode="short_interval",
            pair_name=ep.word,
            pair_k=ep.k,
            pair_l=ep.l,
            spectral_assumption=spectral_assumption,
            theta_spec=theta_spec,
            assume_rh=assume_rh,
            theta=theta_f,
            type_i_max=alpha_i,
            type_ii_min=t_min,
            type_ii_max=t_max,
            type_ii_feasible=feasible,
            proved_mu_half=mu,
            proved_divisor_delta=z3_res.proved_divisor_delta,
            optimal_theta_ap=z3_res.optimal_theta_ap,
            derivation_verified=verified,
            z3_feasible=z3_res.feasible,
            diagnostics=diag,
        )

    def derive_ap_dispersion_regime(
        self,
        pair: ExponentPair | str,
        theta_ap: Fraction | float | str,
        *,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
    ) -> ExactBilinearRegime:
        """Derive exact rational BFI + Deshouillers-Iwaniec Type II window for AP level `theta_ap`.

        Directly extracts the exact Z3 inequalities from `verify_composite_regime`:
            4*theta_ap - 2 <= alpha <= 2 - 3*theta_ap - theta_spec.
        """
        ep = self._resolve_pair(pair)
        theta_f = _to_fraction(theta_ap)
        theta_spec = SPECTRAL_ASSUMPTIONS[spectral_assumption]
        z3_res = self.engine.verify_composite_regime(
            ep,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
        )
        verified = self.engine.verify_derivation(ep)

        t_min = max(Fraction(0, 1), 4 * theta_f - Fraction(2, 1))
        t_max = min(Fraction(1, 1), Fraction(2, 1) - 3 * theta_f - theta_spec)
        feasible = bool(z3_res.feasible and t_max > t_min)
        if not feasible:
            t_min = Fraction(0, 1)
            t_max = Fraction(0, 1)

        label = f"AP_{ep.word}+{spectral_assumption}" + ("+RH" if assume_rh else "")
        diag = list(z3_res.diagnostics)
        diag.append(
            f"Exact rational AP dispersion bridge at theta={_frac_str(theta_f)}: "
            f"Type II=[{_frac_str(t_min)}, {_frac_str(t_max)}] (feasible={feasible})."
        )
        return ExactBilinearRegime(
            label=label,
            mode="ap_dispersion",
            pair_name=ep.word,
            pair_k=ep.k,
            pair_l=ep.l,
            spectral_assumption=spectral_assumption,
            theta_spec=theta_spec,
            assume_rh=assume_rh,
            theta=theta_f,
            type_i_max=Fraction(0, 1),
            type_ii_min=t_min,
            type_ii_max=t_max,
            type_ii_feasible=feasible,
            proved_mu_half=z3_res.proved_mu_half,
            proved_divisor_delta=z3_res.proved_divisor_delta,
            optimal_theta_ap=z3_res.optimal_theta_ap,
            derivation_verified=verified,
            z3_feasible=z3_res.feasible,
            diagnostics=diag,
        )

    def solve_short_interval_coupled(
        self,
        pair: ExponentPair | str,
        theta: Fraction | float | str,
        *,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
        sieve_alpha: float | None = None,
    ) -> tuple[ExactBilinearRegime, HarmanLPResult]:
        """Derive exact rational bilinear ranges and feed them directly into `HarmanLPSolver`."""
        regime = self.derive_short_interval_regime(
            pair,
            theta,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
        )
        lp_res = self.harman_solver.solve_short_interval(
            regime.label,
            float(regime.theta),
            sieve_alpha=sieve_alpha,
            custom_bounds=regime.custom_bounds_float,
        )
        return regime, lp_res

    def _resolve_pair(self, pair: ExponentPair | str) -> ExponentPair:
        if isinstance(pair, ExponentPair):
            return pair
        if pair in BASE_EXPONENT_PAIRS:
            return BASE_EXPONENT_PAIRS[pair]
        for p in self.get_pareto_hull():
            if p.word == pair or p.name == pair:
                return p
        raise ValueError(f"Unknown exponent pair {pair!r}.")


# ---------------------------------------------------------------------------
# 4. Exact Rational (Fraction) LP Primal & Dual Farkas Verifier
# ---------------------------------------------------------------------------


@dataclass
class CertifiedHarmanLPResult:
    """Interval-certified & exact-rational primal/dual verified 4D Harman LP result."""

    mode: str
    regime: str
    theta: float
    sieve_alpha: float
    type_i_max: float
    type_ii_window: tuple[float, float]
    primal_verified: bool
    dual_verified: bool
    weak_duality_verified: bool
    certified_main_lo: Fraction
    certified_main_hi: Fraction
    certified_loss_lo: Fraction
    certified_loss_hi: Fraction
    certified_gain_lo: Fraction
    certified_gain_hi: Fraction
    certified_net_lo: Fraction
    certified_net_hi: Fraction
    duality_gap: Fraction
    net_interval_width: Fraction
    float_lp_net: float
    prime_certified: bool
    parity_barrier_certified: bool
    n_vars: int
    n_packing_constraints: int
    n_active_rat: int
    max_primal_chain_sum: Fraction
    min_dual_slack: Fraction
    solver_status: str
    elapsed_seconds: float
    diagnostics: list[str] = field(default_factory=list)

    @property
    def certified_net_lo_float(self) -> float:
        return float(self.certified_net_lo)

    @property
    def certified_net_hi_float(self) -> float:
        return float(self.certified_net_hi)

    @property
    def duality_gap_float(self) -> float:
        return float(self.duality_gap)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "regime": self.regime,
            "theta": self.theta,
            "sieve_alpha": self.sieve_alpha,
            "type_i_max": self.type_i_max,
            "type_ii_window": list(self.type_ii_window),
            "primal_verified": self.primal_verified,
            "dual_verified": self.dual_verified,
            "weak_duality_verified": self.weak_duality_verified,
            "certified_main_lo": _frac_str(self.certified_main_lo),
            "certified_main_hi": _frac_str(self.certified_main_hi),
            "certified_loss_lo": _frac_str(self.certified_loss_lo),
            "certified_loss_hi": _frac_str(self.certified_loss_hi),
            "certified_gain_lo": _frac_str(self.certified_gain_lo),
            "certified_gain_hi": _frac_str(self.certified_gain_hi),
            "certified_net_lo": _frac_str(self.certified_net_lo),
            "certified_net_hi": _frac_str(self.certified_net_hi),
            "certified_net_lo_float": float(self.certified_net_lo),
            "certified_net_hi_float": float(self.certified_net_hi),
            "duality_gap": _frac_str(self.duality_gap),
            "duality_gap_float": float(self.duality_gap),
            "net_interval_width_float": float(self.net_interval_width),
            "float_lp_net": self.float_lp_net,
            "prime_certified": self.prime_certified,
            "parity_barrier_certified": self.parity_barrier_certified,
            "n_vars": self.n_vars,
            "n_packing_constraints": self.n_packing_constraints,
            "n_active_rat": self.n_active_rat,
            "max_primal_chain_sum": _frac_str(self.max_primal_chain_sum),
            "min_dual_slack": _frac_str(self.min_dual_slack),
            "solver_status": self.solver_status,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "diagnostics": list(self.diagnostics),
        }


@dataclass
class RationalVerificationCertificate:
    """Low-level exact-rational primal/dual Farkas certificate for `max c^T x s.t. A_pack x <= 1, 0 <= x <= 1`."""

    primal_verified: bool
    dual_verified: bool
    weak_duality_verified: bool
    x_rat: list[Fraction]
    y_pack_rat: list[Fraction]
    u_box_rat: list[Fraction]
    primal_obj_lo: Fraction
    dual_obj_hi: Fraction
    duality_gap: Fraction
    max_chain_sum: Fraction
    min_dual_slack: Fraction
    n_active_rat: int


class RationalLPDualVerifier:
    """Exact rational (`Fraction`) primal feasibility and dual Farkas verifier for Harman packing LPs.

    Problem structure:
        Primal:  max  c^T x
                 s.t. A_pack x <= 1_m  (nested packing chains)
                      0 <= x <= 1_n    (cell weights)
        Dual:    min  1_m^T y_pack + 1_n^T u_box
                 s.t. A_pack^T y_pack + u_box >= c_hi
                      y_pack >= 0, u_box >= 0.

    In unified matrix form `A = [A_pack; I_n]`, `b = [1_m; 1_n]`, `y = [y_pack; u_box]`:
        - Primal feasibility: `0 <= x_rat <= 1` and `A x_rat <= b` (exact `Fraction`).
        - Dual feasibility:   `y_rat >= 0` and `A^T y_rat >= c_hi` (exact `Fraction`).
        - Weak duality:       `c_lo . x_rat <= c_true . x_rat <= OPT(c_true) <= b . y_rat`.
    """

    def __init__(self, *, max_denom: int = 10**6) -> None:
        self.max_denom = max_denom

    def project_and_verify(
        self,
        *,
        c_lo: list[Fraction],
        c_hi: list[Fraction],
        chains: list[tuple[int, ...]],
        x_fp: np.ndarray,
        y_pack_fp: np.ndarray | None = None,
    ) -> RationalVerificationCertificate:
        """Project floating-point `(x_fp, y_pack_fp)` to exact `Fraction`s and verify primal & dual."""
        n_vars = len(c_lo)
        n_chains = len(chains)
        zero = Fraction(0, 1)
        one = Fraction(1, 1)

        if n_vars == 0:
            return RationalVerificationCertificate(
                primal_verified=True,
                dual_verified=True,
                weak_duality_verified=True,
                x_rat=[],
                y_pack_rat=[],
                u_box_rat=[],
                primal_obj_lo=zero,
                dual_obj_hi=zero,
                duality_gap=zero,
                max_chain_sum=zero,
                min_dual_slack=zero,
                n_active_rat=0,
            )

        # 1. Primal projection: convert x_fp to exact Fractions in [0, 1] and enforce A_pack x <= 1.
        x_rat: list[Fraction] = []
        for j in range(n_vars):
            val = float(x_fp[j])
            if val <= 1e-12:
                x_rat.append(zero)
            elif val >= 1.0 - 1e-12:
                x_rat.append(one)
            else:
                x_rat.append(Fraction(val).limit_denominator(self.max_denom))

        # Repair any packing chain with sum > 1 by exact rational scaling (monotone non-increasing).
        for chain in chains:
            s_chain = sum((x_rat[j] for j in chain), zero)
            if s_chain > one:
                scale = one / s_chain
                for j in chain:
                    x_rat[j] = x_rat[j] * scale

        # Independent exact primal verification
        primal_ok = all(zero <= x <= one for x in x_rat)
        max_chain = zero
        for chain in chains:
            s_chain = sum((x_rat[j] for j in chain), zero)
            if s_chain > max_chain:
                max_chain = s_chain
            if s_chain > one:
                primal_ok = False
        if n_chains == 0 and x_rat:
            max_chain = max(x_rat)

        # 2. Dual projection & exact Farkas repair:
        #    y_pack_rat >= 0, u_box_rat[j] = max(0, c_hi[j] - (A_pack^T y_pack_rat)[j]) >= 0.
        y_pack_rat: list[Fraction] = []
        if y_pack_fp is not None and len(y_pack_fp) == n_chains:
            for i in range(n_chains):
                val = float(y_pack_fp[i])
                if val <= 1e-12:
                    y_pack_rat.append(zero)
                else:
                    y_pack_rat.append(Fraction(val).limit_denominator(self.max_denom))
        else:
            y_pack_rat = [zero] * n_chains

        # Compute exact A_pack^T y_pack_rat
        at_y: list[Fraction] = [zero] * n_vars
        for i, chain in enumerate(chains):
            yi = y_pack_rat[i]
            if yi != zero:
                for j in chain:
                    at_y[j] = at_y[j] + yi

        # Optimal exact rational repair of box-upper-bound multipliers u_box_rat
        u_box_rat: list[Fraction] = [
            max(zero, c_hi[j] - at_y[j]) for j in range(n_vars)
        ]

        # Independent exact dual verification: y_pack >= 0, u_box >= 0, A_pack^T y_pack + u_box >= c_hi
        dual_ok = all(y >= zero for y in y_pack_rat) and all(u >= zero for u in u_box_rat)
        min_slack: Fraction | None = None
        for j in range(n_vars):
            slack = at_y[j] + u_box_rat[j] - c_hi[j]
            if min_slack is None or slack < min_slack:
                min_slack = slack
            if slack < zero:
                dual_ok = False
        if min_slack is None:
            min_slack = zero

        # Exact primal lower bound and dual upper bound
        primal_obj_lo = sum((c_lo[j] * x_rat[j] for j in range(n_vars)), zero)
        dual_obj_hi = sum(y_pack_rat, zero) + sum(u_box_rat, zero)
        duality_gap = dual_obj_hi - primal_obj_lo
        weak_ok = bool(primal_ok and dual_ok and primal_obj_lo <= dual_obj_hi)
        n_active = sum(1 for x in x_rat if x > zero)

        return RationalVerificationCertificate(
            primal_verified=primal_ok,
            dual_verified=dual_ok,
            weak_duality_verified=weak_ok,
            x_rat=x_rat,
            y_pack_rat=y_pack_rat,
            u_box_rat=u_box_rat,
            primal_obj_lo=primal_obj_lo,
            dual_obj_hi=dual_obj_hi,
            duality_gap=duality_gap,
            max_chain_sum=max_chain,
            min_dual_slack=min_slack,
            n_active_rat=n_active,
        )


# ---------------------------------------------------------------------------
# 5. Certified 4D Harman LP Solver (Interval Enclosures + Exact Rational Dual)
# ---------------------------------------------------------------------------


class CertifiedHarmanLPSolver:
    """Combines `HarmanLPSolver` + `certify_buchstab_cell_iv` + `RationalLPDualVerifier`."""

    def __init__(
        self,
        *,
        lp_solver: HarmanLPSolver | None = None,
        dual_verifier: RationalLPDualVerifier | None = None,
        bridge: ExponentPairToHarmanBridge | None = None,
        cell_subdivisions: dict[int, tuple[int, ...]] | None = None,
        loss_subdivisions: dict[int, tuple[int, ...]] | None = None,
    ) -> None:
        self.lp_solver = lp_solver or HarmanLPSolver()
        self.dual_verifier = dual_verifier or RationalLPDualVerifier()
        self.bridge = bridge or ExponentPairToHarmanBridge(harman_solver=self.lp_solver)
        self.cell_subdivisions = cell_subdivisions or {
            1: (48,),
            2: (10, 8),
            3: (4, 4, 4),
            4: (2, 2, 2, 2),
        }
        self.loss_subdivisions = loss_subdivisions or {
            1: (128,),
            2: (28, 24),
        }

    def _certify_lp_hierarchy(
        self,
        *,
        mode: str,
        regime: str,
        theta: float,
        sieve_alpha: float,
        type_i_max: float,
        t_min: float,
        t_max: float,
        main_lo: Fraction,
        main_hi: Fraction,
        loss_lo: Fraction,
        loss_hi: Fraction,
        gaps_1d: list[tuple[float, float]],
        a2_lo_floor: float,
        diagnostics: list[str],
    ) -> CertifiedHarmanLPResult:
        """Build hierarchical cells, certify each cell in `mpmath.iv`, solve via HiGHS, and verify in `Fraction`."""
        t0 = time.perf_counter()
        zero = Fraction(0, 1)

        cells, chains = self.lp_solver._build_hierarchical_cells(
            gaps_1d=gaps_1d,
            a2_lo_floor=a2_lo_floor,
            t_min=t_min,
            t_max=t_max,
        )
        n_vars = len(cells)
        n_chains = len(chains)

        if n_vars == 0:
            elapsed = time.perf_counter() - t0
            net_lo = main_lo - loss_hi
            net_hi = main_hi - loss_lo
            float_net = 0.5 * (float(main_lo + main_hi) - float(loss_lo + loss_hi))
            return CertifiedHarmanLPResult(
                mode=mode,
                regime=regime,
                theta=theta,
                sieve_alpha=sieve_alpha,
                type_i_max=type_i_max,
                type_ii_window=(t_min, t_max),
                primal_verified=True,
                dual_verified=True,
                weak_duality_verified=True,
                certified_main_lo=main_lo,
                certified_main_hi=main_hi,
                certified_loss_lo=loss_lo,
                certified_loss_hi=loss_hi,
                certified_gain_lo=zero,
                certified_gain_hi=zero,
                certified_net_lo=net_lo,
                certified_net_hi=net_hi,
                duality_gap=zero,
                net_interval_width=net_hi - net_lo,
                float_lp_net=float_net,
                prime_certified=bool(net_lo > zero and mode != "twin_primes"),
                parity_barrier_certified=bool(net_hi < zero) if mode == "twin_primes" else True,
                n_vars=0,
                n_packing_constraints=0,
                n_active_rat=0,
                max_primal_chain_sum=zero,
                min_dual_slack=zero,
                solver_status="no_legal_cells",
                elapsed_seconds=elapsed,
                diagnostics=list(diagnostics),
            )

        # Outward-rounded mpmath.iv enclosure for every candidate cell
        c_lo: list[Fraction] = []
        c_hi: list[Fraction] = []
        for cell in cells:
            enc = certify_buchstab_cell_iv(
                cell.dim,
                cell.bounds,
                subdivisions=self.cell_subdivisions[cell.dim],
            )
            c_lo.append(enc.lo)
            c_hi.append(enc.hi)

        # Solve floating-point LP using c_lo for strong primal and c_hi for tight dual
        c_lo_np = np.array([float(v) for v in c_lo], dtype=np.float64)
        c_hi_np = np.array([float(v) for v in c_hi], dtype=np.float64)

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
                shape=(n_chains, n_vars),
                dtype=np.float64,
            )
            b_ub = np.ones(n_chains, dtype=np.float64)
        else:
            a_ub = None
            b_ub = None

        bounds = [(0.0, 1.0)] * n_vars

        # Primal LP on c_lo (maximizes guaranteed lower-bound objective)
        res_primal = linprog(-c_lo_np, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        # Dual LP on c_hi (yields tightest dual multipliers for c_hi upper bound)
        res_dual = linprog(-c_hi_np, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if res_primal.success and res_primal.x is not None:
            x_fp = np.asarray(res_primal.x, dtype=np.float64)
            status = "optimal"
        else:
            x_fp = np.zeros(n_vars, dtype=np.float64)
            status = f"failed:{res_primal.message}"

        y_pack_fp: np.ndarray | None = None
        if chains and res_dual.success and getattr(res_dual, "ineqlin", None) is not None:
            marginals = res_dual.ineqlin.marginals
            if marginals is not None:
                # For min (-c^T x) s.t. A x <= b, HiGHS returns marginals <= 0; dual y = -marginals >= 0.
                y_pack_fp = np.maximum(0.0, -np.asarray(marginals, dtype=np.float64))

        cert = self.dual_verifier.project_and_verify(
            c_lo=c_lo,
            c_hi=c_hi,
            chains=chains,
            x_fp=x_fp,
            y_pack_fp=y_pack_fp,
        )

        net_lo = main_lo - loss_hi + cert.primal_obj_lo
        net_hi = main_hi - loss_lo + cert.dual_obj_hi

        # Reference floating-point LP net using midpoints
        c_mid_np = np.array([c.integral for c in cells], dtype=np.float64)
        res_mid = linprog(-c_mid_np, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        float_gain = float(-res_mid.fun) if res_mid.success and res_mid.fun is not None else 0.0
        float_net = 0.5 * float(main_lo + main_hi) - 0.5 * float(loss_lo + loss_hi) + float_gain

        all_verified = bool(cert.primal_verified and cert.dual_verified and cert.weak_duality_verified)
        prime_certified = bool(all_verified and net_lo > zero and mode != "twin_primes")
        parity_certified = (
            bool(all_verified and net_hi < zero) if mode == "twin_primes" else all_verified
        )

        elapsed = time.perf_counter() - t0
        diag = list(diagnostics)
        diag.append(
            f"Certified 4D LP ({status}, {elapsed:.3f}s): "
            f"net in [{float(net_lo):.6f}, {float(net_hi):.6f}], "
            f"gain in [{float(cert.primal_obj_lo):.6f}, {float(cert.dual_obj_hi):.6f}], "
            f"duality_gap={float(cert.duality_gap):.6f}, "
            f"primal_ok={cert.primal_verified}, dual_ok={cert.dual_verified}."
        )

        return CertifiedHarmanLPResult(
            mode=mode,
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=type_i_max,
            type_ii_window=(t_min, t_max),
            primal_verified=cert.primal_verified,
            dual_verified=cert.dual_verified,
            weak_duality_verified=cert.weak_duality_verified,
            certified_main_lo=main_lo,
            certified_main_hi=main_hi,
            certified_loss_lo=loss_lo,
            certified_loss_hi=loss_hi,
            certified_gain_lo=cert.primal_obj_lo,
            certified_gain_hi=cert.dual_obj_hi,
            certified_net_lo=net_lo,
            certified_net_hi=net_hi,
            duality_gap=cert.duality_gap,
            net_interval_width=net_hi - net_lo,
            float_lp_net=float_net,
            prime_certified=prime_certified,
            parity_barrier_certified=parity_certified,
            n_vars=n_vars,
            n_packing_constraints=n_chains,
            n_active_rat=cert.n_active_rat,
            max_primal_chain_sum=cert.max_chain_sum,
            min_dual_slack=cert.min_dual_slack,
            solver_status=status,
            elapsed_seconds=elapsed,
            diagnostics=diag,
        )

    def certify_short_interval(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float | None = None,
        custom_bounds: tuple[float, float, float] | None = None,
    ) -> CertifiedHarmanLPResult:
        """Run interval-certified & rational-dual-verified 4D Harman LP for short-interval primes."""
        diagnostics: list[str] = []
        if custom_bounds is not None:
            alpha_i, t_min, t_max = (
                float(custom_bounds[0]),
                float(custom_bounds[1]),
                float(custom_bounds[2]),
            )
            diagnostics.append(
                f"Exact/custom short-interval bounds: alpha_I={alpha_i:.6f}, "
                f"Type II=[{t_min:.6f}, {t_max:.6f}]."
            )
        else:
            if regime not in SHORT_INTERVAL_REGIMES:
                raise ValueError(f"Unknown short-interval regime {regime!r}.")
            z3_bounds = self.lp_solver.short_interval_checker.check_bounds(regime, theta)
            alpha_i = z3_bounds.type_i_max
            t_min = z3_bounds.type_ii_min if z3_bounds.type_ii_feasible else 0.0
            t_max = z3_bounds.type_ii_max if z3_bounds.type_ii_feasible else 0.0
            diagnostics.extend(z3_bounds.diagnostics)

        eff_alpha = (
            min(max(alpha_i, 1e-4), 0.5 - 1e-6)
            if sieve_alpha is None
            else float(sieve_alpha)
        )
        # Exact Buchstab identity: omega(1/alpha)/alpha - I_1(alpha, 1/2) == 1 identically!
        main_lo = Fraction(1, 1)
        main_hi = Fraction(1, 1)

        asymptotic_intervals: list[tuple[float, float]] = []
        if alpha_i > 1e-9:
            asymptotic_intervals.append((0.0, min(0.5, alpha_i)))
        if t_max > t_min + 1e-9:
            asymptotic_intervals.append((t_min, t_max))
        uncovered = _uncovered_subintervals(eff_alpha, 0.5, asymptotic_intervals, tol=1e-7)

        loss_lo = Fraction(0, 1)
        loss_hi = Fraction(0, 1)
        for u_lo, u_hi in uncovered:
            enc = certify_buchstab_cell_iv(
                1,
                {"a1_min": u_lo, "a1_max": u_hi},
                subdivisions=self.loss_subdivisions[1],
            )
            loss_lo += enc.lo
            loss_hi += enc.hi

        return self._certify_lp_hierarchy(
            mode="short_interval",
            regime=regime,
            theta=theta,
            sieve_alpha=eff_alpha,
            type_i_max=alpha_i,
            t_min=t_min,
            t_max=t_max,
            main_lo=main_lo,
            main_hi=main_hi,
            loss_lo=loss_lo,
            loss_hi=loss_hi,
            gaps_1d=uncovered,
            a2_lo_floor=eff_alpha,
            diagnostics=diagnostics,
        )

    def certify_exponent_pair_short_interval(
        self,
        pair: ExponentPair | str,
        theta: Fraction | float | str,
        *,
        spectral_assumption: str = "kim_sarnak",
        assume_rh: bool = False,
        sieve_alpha: float | None = None,
    ) -> tuple[ExactBilinearRegime, CertifiedHarmanLPResult]:
        """Couple `ExponentPairEngine` -> exact rational ranges -> interval & rational-dual certified LP."""
        regime = self.bridge.derive_short_interval_regime(
            pair,
            theta,
            spectral_assumption=spectral_assumption,
            assume_rh=assume_rh,
        )
        res = self.certify_short_interval(
            regime.label,
            float(regime.theta),
            sieve_alpha=sieve_alpha,
            custom_bounds=regime.custom_bounds_float,
        )
        return regime, res

    def certify_chen_p2(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.125,
        split_beta: float | None = None,
    ) -> CertifiedHarmanLPResult:
        """Run interval-certified & rational-dual-verified 4D Harman LP for Chen `p + 2 = P_2`."""
        window: CertifiedTypeIIWindow = self.lp_solver.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max
        one_third = 1.0 / 3.0
        beta = max(sieve_alpha, min(one_third, sieve_alpha if split_beta is None else split_beta))

        # Rigorous main term enclosure: (e^{-gamma} / alpha) * f(theta / alpha)
        alpha_iv = _frac_to_iv(sieve_alpha)
        theta_iv = _frac_to_iv(theta)
        e_neg_gamma_iv = iv.exp(-iv.euler)
        main_iv = (e_neg_gamma_iv / alpha_iv) * linear_sieve_f_iv(theta_iv / alpha_iv)
        main_lo, main_hi = iv_to_outward_fractions(main_iv)

        # Rigorous 1D + 2D Chen loss enclosures
        enc_1d = certify_buchstab_cell_iv(
            1,
            {"a1_min": sieve_alpha, "a1_max": one_third},
            subdivisions=self.loss_subdivisions[1],
        )
        enc_2d = certify_buchstab_cell_iv(
            2,
            {"a1_min": sieve_alpha, "a1_max": one_third, "a2_min": beta, "a2_max": 0.5},
            sum_max=1.0,
            subdivisions=self.loss_subdivisions[2],
        )
        loss_lo = Fraction(1, 2) * enc_1d.lo + Fraction(2, 1) * enc_2d.lo
        loss_hi = Fraction(1, 2) * enc_1d.hi + Fraction(2, 1) * enc_2d.hi

        diagnostics = [
            f"Z3 certified '{regime}' at theta={theta:.4f}: Type II=[{t_min:.4f}, {t_max:.4f}].",
            f"Chen P_2 certified baseline: main in [{float(main_lo):.5f}, {float(main_hi):.5f}], "
            f"loss in [{float(loss_lo):.5f}, {float(loss_hi):.5f}].",
        ]
        return self._certify_lp_hierarchy(
            mode="chen_P2",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=0.0,
            t_min=t_min,
            t_max=t_max,
            main_lo=main_lo,
            main_hi=main_hi,
            loss_lo=loss_lo,
            loss_hi=loss_hi,
            gaps_1d=[(sieve_alpha, one_third)],
            a2_lo_floor=beta,
            diagnostics=diagnostics,
        )

    def certify_twin_primes(
        self,
        regime: str,
        theta: float,
        *,
        sieve_alpha: float = 0.08,
    ) -> CertifiedHarmanLPResult:
        """Run interval-certified & rational-dual-verified 4D Harman LP for Twin Primes.

        Certifies the parity-barrier upper bound `certified_net_hi < 0` via the exact rational
        dual certificate `b . y_rat`.
        """
        window: CertifiedTypeIIWindow = self.lp_solver.dispersion_bridge.certify_window(regime, theta)
        t_min, t_max = window.type_ii_min, window.type_ii_max

        alpha_iv = _frac_to_iv(sieve_alpha)
        theta_iv = _frac_to_iv(theta)
        e_neg_gamma_iv = iv.exp(-iv.euler)
        main_iv = (e_neg_gamma_iv / alpha_iv) * linear_sieve_f_iv(theta_iv / alpha_iv)
        main_lo, main_hi = iv_to_outward_fractions(main_iv)

        enc_1d = certify_buchstab_cell_iv(
            1,
            {"a1_min": sieve_alpha, "a1_max": 0.5},
            subdivisions=self.loss_subdivisions[1],
        )
        loss_lo = Fraction(2, 1) * enc_1d.lo
        loss_hi = Fraction(2, 1) * enc_1d.hi

        diagnostics = [
            f"Z3 certified '{regime}' at theta={theta:.4f}: Type II=[{t_min:.4f}, {t_max:.4f}].",
            f"Twin Primes parity-honest baseline: main in [{float(main_lo):.5f}, {float(main_hi):.5f}], "
            f"2x loss_1d in [{float(loss_lo):.5f}, {float(loss_hi):.5f}].",
        ]
        return self._certify_lp_hierarchy(
            mode="twin_primes",
            regime=regime,
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_i_max=0.0,
            t_min=t_min,
            t_max=t_max,
            main_lo=main_lo,
            main_hi=main_hi,
            loss_lo=loss_lo,
            loss_hi=loss_hi,
            gaps_1d=[(sieve_alpha, 1.0 / 3.0)],
            a2_lo_floor=sieve_alpha,
            diagnostics=diagnostics,
        )


# ---------------------------------------------------------------------------
# 6. Certified Benchmark Sweep & Markdown Report Generator
# ---------------------------------------------------------------------------


def run_certified_harman_sweeps(
    solver: CertifiedHarmanLPSolver | None = None,
) -> dict[str, Any]:
    """Run the full Phase 12 Workstream 3 certified sweeps (short-interval, Chen P_2, Twin Primes)."""
    cert_solver = solver or CertifiedHarmanLPSolver()

    short_interval_results: list[CertifiedHarmanLPResult] = []
    coupled_regimes: list[ExactBilinearRegime] = []

    # Literature short-interval regimes
    short_interval_results.append(
        cert_solver.certify_short_interval("HeathBrown_Iwaniec_1979", 0.55)
    )
    short_interval_results.append(
        cert_solver.certify_short_interval("Baker_Harman_Pintz_2001", 0.525)
    )

    # Exponent-pair coupled regimes: Bourgain (13/84, 55/84) + Kim-Sarnak (7/64) vs Selberg (0)
    for pair_name, th_str, spec in (
        ("Bourgain_2017", "21/40", "kim_sarnak"),
        ("Bourgain_2017", "21/40", "selberg"),
        ("Bourgain_2017", "11/20", "kim_sarnak"),
    ):
        reg, res = cert_solver.certify_exponent_pair_short_interval(
            pair_name,
            th_str,
            spectral_assumption=spec,
        )
        coupled_regimes.append(reg)
        short_interval_results.append(res)

    # Chen's p + 2 = P_2 (certifying strictly positive certified_net_lo > 0)
    chen_results: list[CertifiedHarmanLPResult] = [
        cert_solver.certify_chen_p2("unconditional_BV", 0.50, sieve_alpha=0.15),
        cert_solver.certify_chen_p2("BFI_bilinear", 0.52, sieve_alpha=0.125),
        cert_solver.certify_chen_p2("Maynard_trilinear_AP", 0.55, sieve_alpha=0.125),
    ]

    # Twin Primes (certifying parity-barrier upper bound certified_net_hi < 0 via dual certificate)
    twin_results: list[CertifiedHarmanLPResult] = [
        cert_solver.certify_twin_primes("unconditional_BV", 0.50, sieve_alpha=0.08),
        cert_solver.certify_twin_primes("BFI_bilinear", 0.52, sieve_alpha=0.08),
        cert_solver.certify_twin_primes("Maynard_trilinear_AP", 0.55, sieve_alpha=0.08),
    ]

    md = render_certified_sweep_markdown(
        short_interval_results=short_interval_results,
        coupled_regimes=coupled_regimes,
        chen_results=chen_results,
        twin_results=twin_results,
    )
    return {
        "short_interval": [r.to_dict() for r in short_interval_results],
        "coupled_regimes": [r.to_dict() for r in coupled_regimes],
        "chen_P2": [r.to_dict() for r in chen_results],
        "twin_primes": [r.to_dict() for r in twin_results],
        "markdown": md,
    }


def render_certified_sweep_markdown(
    *,
    short_interval_results: list[CertifiedHarmanLPResult],
    coupled_regimes: list[ExactBilinearRegime],
    chen_results: list[CertifiedHarmanLPResult],
    twin_results: list[CertifiedHarmanLPResult],
) -> str:
    """Render a publication-grade GFM Markdown report for the certified 4D Harman LP sweeps."""
    lines: list[str] = [
        "# Phase 12 Workstream 3: Interval-Certified & Rational-Dual-Verified 4D Harman LP Report",
        "",
        "Every bound below is doubly certified:",
        "1. **Outward-Rounded Interval Arithmetic (`mpmath.iv`)**: Every 1D/2D/3D/4D Buchstab integral",
        "   is enclosed in `[c_lo, c_hi]` using exact analytic monotonicity on `u in [1, 3]` and",
        "   rigorous DDE Riemann-integral propagation on `u >= 3`, converted to exact outward-rounded",
        "   `Fraction`s.",
        "2. **Exact Rational (`Fraction`) Primal & Dual Farkas Verification**: HiGHS primal weights",
        "   are projected to strictly feasible `x_rat` (`0 <= x_rat <= 1`, `A_pack x_rat <= 1`),",
        "   certifying `certified_net_lo`; HiGHS duals are repaired to exact `y_rat >= 0` with",
        "   `A^T y_rat >= c_hi`, certifying `certified_net_hi` via weak duality (`c . x <= b . y`).",
        "",
        "## 1. Exponent-Pair -> Short-Interval Exact Rational Bridge",
        "",
        "| Coupled Regime | Pair $(k, \\ell)$ | $\\theta_{\\mathrm{spec}}$ | $\\theta$ | $\\mu(1/2) \\le$ | Type I $\\le$ | Type II Window | Z3 / Deriv OK |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in coupled_regimes:
        lines.append(
            f"| `{reg.label}` | `({_frac_str(reg.pair_k)}, {_frac_str(reg.pair_l)})` "
            f"| `{_frac_str(reg.theta_spec)}` | `{_frac_str(reg.theta)}` ({float(reg.theta):.3f}) "
            f"| `{_frac_str(reg.proved_mu_half)}` | `{_frac_str(reg.type_i_max)}` ({float(reg.type_i_max):.4f}) "
            f"| `[{float(reg.type_ii_min):.4f}, {float(reg.type_ii_max):.4f}]` "
            f"| `{'PASS' if (reg.z3_feasible and reg.derivation_verified) else 'FAIL'}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Certified Short-Interval Primes 4D Harman LP Sweep",
            "",
            "| Regime | $\\theta$ | Type II Window | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | Prime Certified? |",
            "| :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for r in short_interval_results:
        tw = r.type_ii_window
        ver = "PASS / PASS" if (r.primal_verified and r.dual_verified) else "FAIL"
        lines.append(
            f"| `{r.regime}` | {r.theta:.3f} | `[{tw[0]:.4f}, {tw[1]:.4f}]` "
            f"| `[{r.certified_net_lo_float:.5f}, {r.certified_net_hi_float:.5f}]` "
            f"| {r.duality_gap_float:.5f} | {r.float_lp_net:.5f} | `{ver}` "
            f"| **{'YES' if r.prime_certified else 'NO'}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Certified Chen's $p + 2 = P_2$ Sweep (Rigorous `certified_net_lo > 0`)",
            "",
            "| Dispersion Regime | $\\theta$ | $\\alpha$ | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | $P_2$ Certified? |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for r in chen_results:
        ver = "PASS / PASS" if (r.primal_verified and r.dual_verified) else "FAIL"
        lines.append(
            f"| `{r.regime}` | {r.theta:.3f} | {r.sieve_alpha:.3f} "
            f"| `[{r.certified_net_lo_float:.5f}, {r.certified_net_hi_float:.5f}]` "
            f"| {r.duality_gap_float:.5f} | {r.float_lp_net:.5f} | `{ver}` "
            f"| **{'YES' if r.prime_certified else 'NO'}** |"
        )

    lines.extend(
        [
            "",
            "## 4. Certified Twin Primes Parity-Barrier Sweep (Rigorous Dual Upper Bound `certified_net_hi < 0`)",
            "",
            "| Dispersion Regime | $\\theta$ | $\\alpha$ | Certified Net `[lo, hi]` | Duality Gap | Float LP | Primal / Dual | Parity Barrier Certified? |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for r in twin_results:
        ver = "PASS / PASS" if (r.primal_verified and r.dual_verified) else "FAIL"
        lines.append(
            f"| `{r.regime}` | {r.theta:.3f} | {r.sieve_alpha:.3f} "
            f"| `[{r.certified_net_lo_float:.5f}, {r.certified_net_hi_float:.5f}]` "
            f"| {r.duality_gap_float:.5f} | {r.float_lp_net:.5f} | `{ver}` "
            f"| **{'YES (net_hi < 0)' if r.parity_barrier_certified else 'NO'}** |"
        )

    return "\n".join(lines) + "\n"
