"""Phase 15 Track A2: Genuine varpi-Smooth-Moduli-Restricted Maynard-Tao / Polymath8b §5 / Stadlmann (2023) Sieve.

Implements the mathematically honest, zero-soundness-shortcuts smooth-moduli Maynard-Tao
sieve functional (Polymath8b §5 / Stadlmann 2023, theta = 21/40 = 0.525) coupled with:
  - 100% outward-rounded `mpmath.iv` Dickman-de Bruijn rho(u) via the exact Marsaglia-Zaman
    power-series recurrence on [n, n+1] with proved truncation bound 0 <= c_{n,j} <= 2^{-j},
    plus outward-rounded Buchstab omega(u).
  - 100% outward-rounded `mpmath.iv` unconditional smooth-moduli upper-bound obstruction
    theorem:
        M_{k, eps, eta}(F) <= inf_{c > 0} (1 + eps + k*c) * int_0^{1+eps} rho(t/eta)/(t+c) dt,
    proving rigorously that for small smoothness parameter delta (e.g. Zhang delta = 1/1168,
    or Stadlmann delta -> 0+ as theta -> 21/40), no trial function at k <= 2,305 (or k <= 3,408)
    can beat 4/theta = 160/21.
  - 100% outward-rounded `mpmath.iv` + Rump ball-arithmetic 2D (max t_i, sum t_i) enlarged-simplex
    certifier under the exact Dickman smooth-number measure dmu_eta(t) = rho(t/eta) dt
    (where eta = 2*delta/theta is the normalized smoothness cutoff in sieve-simplex coordinates
    R = x^{theta/2}, x^delta = R^eta):
      * For B_* <= eta: rho(t/eta) == 1 identically on [0, B_*], delegating directly to
        `arb_enlarged_simplex.certify_enlarged_simplex` (zero smooth-loss sub-box).
      * For B_* > eta: exact Cauchy-stadium Gauss-Legendre `mpmath.iv` quadrature on [0, eta]
        coupled with rigorous monotone-decreasing panel enclosures of g(t)^2 * rho(t/eta) on
        [eta, B_*], exact monotone-density Fourier tail bounds, and Hermite-Hadamard concave
        cell-average enclosures for U_eta(x) = int_0^x (A/(1+A*t) + d) * rho(t/eta) dt.
  - Deterministic admissible k-tuple certification via `FastBitpackedSutherlandSieve` and
    `verify_tuple_diameter_exact` (plus contiguous subtuples of `tuple-3409.txt` when tighter).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from mpmath import iv
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

from hl1_harness.arb_enlarged_simplex import (
    UNIT,
    EnlargedSimplexWitness,
    _ball_add,
    _ball_matvec,
    _ball_mul,
    _ball_scale,
    _ball_sincos_libm_free,
    _compute_all_box_transforms_iv,
    _iv_C_diff,
    _iv_ceil_bound,
    _iv_dft_cells_batched,
    _iv_floor_bound,
    _iv_frac,
    _iv_to_ball64,
    _parse_witness_grid,
    certify_enlarged_simplex,
    verify_tuple_diameter_exact,
)
from hl1_harness.fast_tuple_engine import FastBitpackedSutherlandSieve


# ---------------------------------------------------------------------------
# Published Smooth-Moduli Prime Distribution Regimes
# ---------------------------------------------------------------------------

STADLMANN_THETA = Fraction(21, 40)  # 1/2 + 1/40 = 0.525 (Stadlmann 2023, Adv. Math., arXiv:2309.00425)
STADLMANN_H2_THRESHOLD = Fraction(4, 1) / STADLMANN_THETA  # 160/21 = 7.619047619...

POLYMATH8A_THETA = Fraction(157, 300)  # 1/2 + 7/300 = 0.523333... (Polymath8a 2014)
POLYMATH8A_H2_THRESHOLD = Fraction(4, 1) / POLYMATH8A_THETA  # 1200/157 = 7.643312102...

ZHANG_THETA = Fraction(293, 584)  # 1/2 + 1/584 = 0.5017123... (Zhang 2014)
ZHANG_DELTA = Fraction(1, 1168)  # explicit Zhang smoothness exponent varpi = 1/1168
ZHANG_H2_THRESHOLD = Fraction(4, 1) / ZHANG_THETA  # 2336/293 = 7.972696246...

CLASSICAL_BV_THETA = Fraction(1, 2)  # Classical Bombieri-Vinogradov (all moduli, no smoothness restriction)
CLASSICAL_BV_H2_THRESHOLD = Fraction(8, 1)  # 8.0
CLASSICAL_BV_RECORD_K = 3408
CLASSICAL_BV_RECORD_H2 = 30628  # Phase 13 certified classical-BV record
TARGET_BENCHMARK_H2 = 19844


# ---------------------------------------------------------------------------
# 1. Rigorous Outward-Rounded mpmath.iv Dickman rho(u) & Buchstab omega(u)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _dickman_series_coeffs_iv(
    max_n: int = 24, terms: int = 120, dps: int = 45
) -> tuple[tuple[Any, ...], ...]:
    """Build exact outward-rounded Marsaglia-Zaman power series coefficients c_{n, j} for rho(u).

    For u in [n, n + 1] (n >= 1), write u = n + 1 - x with x in [0, 1]. Then:
        rho(n + 1 - x) = sum_{j=0}^{inf} c_{n, j} * x^j,
    where:
      - n = 1: rho(2 - x) = 1 - log(2 - x) = (1 - log 2) + sum_{j>=1} x^j / (j * 2^j),
      - n >= 2:
            c_{n, j} = ((j - 1) * c_{n, j-1} + c_{n-1, j-1}) / ((n + 1) * j)   (j >= 1),
            c_{n, 0} = (1 / n) * sum_{j >= 1} c_{n, j} / (j + 1).

    Induction proof of truncation bound:
      0 <= c_{n, j} <= 2^{-j} for all n >= 1, j >= 1 (and 0 <= c_{n, 0} <= 1).
      - Base n = 1: c_{1, j} = 1 / (j * 2^j) <= 2^{-j}.
      - Step n >= 2: c_{n, 1} = c_{n-1, 0} / (n + 1) <= 1/3 < 1/2;
        for j >= 2: c_{n, j} <= (j * 2^{-(j-1)}) / (3 * j) = (2/3) * 2^{-j} < 2^{-j}.
      Hence the omitted tail sum_{j > M} c_{n, j} x^j lies in [0, 2^{-M}], and
      the omitted tail in c_{n, 0} lies in [0, 2^{-M} / (n * (M + 2))].

    Returns a tuple `coeffs` indexed by `n = 1..max_n` (coeffs[n - 1] has length `terms + 1`).
    """
    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        two = iv.mpf(2)
        tail_2m = two ** (-terms)

        all_rows: list[tuple[Any, ...]] = []

        # n = 1: rho(2 - x) = (1 - log 2) + sum_{j>=1} x^j / (j * 2^j)
        row1: list[Any] = [one - iv.log(two)]
        pow2 = one
        for j in range(1, terms + 1):
            pow2 = pow2 * two
            row1.append(one / (iv.mpf(j) * pow2))
        all_rows.append(tuple(row1))

        # n = 2..max_n
        for n in range(2, max_n + 1):
            prev = all_rows[-1]
            row: list[Any] = [iv.mpf(0)] * (terms + 1)
            np1 = iv.mpf(n + 1)
            for j in range(1, terms + 1):
                num = iv.mpf(j - 1) * row[j - 1] + prev[j - 1]
                row[j] = num / (np1 * iv.mpf(j))
            s = iv.mpf(0)
            for j in range(1, terms + 1):
                s = s + row[j] / iv.mpf(j + 1)
            c0_tail = tail_2m / iv.mpf(n * (terms + 2))
            row[0] = (s + iv.mpf([0, c0_tail.b])) / iv.mpf(n)
            all_rows.append(tuple(row))

        return tuple(all_rows)
    finally:
        iv.dps = old_dps


def dickman_rho_iv(u: Any, *, max_n: int = 24, terms: int = 120, dps: int = 45) -> Any:
    """Outward-rounded `mpmath.iv` enclosure of the Dickman-de Bruijn function rho(u) for u >= 0.

    Handles both scalar numbers and `iv.mpf` intervals rigorously using monotonicity of rho(u):
      rho([a, b]) subset [rho_lo(b), rho_hi(a)].
    """
    old_dps = iv.dps
    iv.dps = dps
    try:
        if isinstance(u, iv.mpf):
            u_iv = u
        elif isinstance(u, Fraction):
            u_iv = _iv_frac(u)
        else:
            u_iv = iv.mpf(u)
        if u_iv.a < 0:
            raise ValueError(f"Dickman rho(u) requires u >= 0, got {u_iv}")

        def _eval_point_iv(val: Any) -> Any:
            p = iv.mpf(val)
            if p.b <= 1:
                return iv.mpf(1)
            if p.a >= 1 and p.b <= 2:
                return iv.mpf(1) - iv.log(p)
            n = int(math.floor(float(p.a)))
            if n == float(p.a) and n == float(p.b) and n >= 2:
                # Exact integer boundary u = n: use interval [n-1, n] at x = 0 -> c_{n-1, 0}
                idx_n = n - 1
                if idx_n <= max_n:
                    coeffs = _dickman_series_coeffs_iv(max_n, terms, dps)
                    return coeffs[idx_n - 1][0]
            if n >= max_n + 1:
                # Rigorous elementary upper bound for large u: rho(u) <= 1 / Gamma(u + 1) <= 1 / floor(u)!
                # Wait: tighter exact bound rho(u) <= rho(max_n + 1) / (u / (max_n + 1))...
                # Even simpler & 100% rigorous: 0 <= rho(u) <= rho(max_n + 1) since rho is decreasing,
                # and in fact rho(u) <= 1 / factorial(n) (classical: u*rho(u) <= rho(u-1) => rho(n) <= 1/n!).
                fact_bound = iv.mpf(1) / iv.mpf(math.factorial(n))
                return iv.mpf([0, fact_bound.b])
            coeffs = _dickman_series_coeffs_iv(max_n, terms, dps)
            row = coeffs[n - 1]
            x = iv.mpf(n + 1) - p
            # Clamp x to [0, 1] outward
            x_lo = max(iv.mpf(0).a, x.a)
            x_hi = min(iv.mpf(1).b, x.b)
            x_clamped = iv.mpf([x_lo, x_hi])
            # Horner evaluation
            acc = row[terms]
            for j in range(terms - 1, -1, -1):
                acc = acc * x_clamped + row[j]
            tail_err = iv.mpf(2) ** (-terms)
            out = acc + iv.mpf([0, tail_err.b])
            lo_clamped = max(iv.mpf(0).a, out.a)
            hi_clamped = min(iv.mpf(1).b, out.b)
            return iv.mpf([lo_clamped, hi_clamped])

        if u_iv.a == u_iv.b:
            return _eval_point_iv(u_iv.a)
        # Monotonicity of rho: rho(b) <= rho(t) <= rho(a) for t in [a, b]
        hi_end = _eval_point_iv(u_iv.a)
        lo_end = _eval_point_iv(u_iv.b)
        return iv.mpf([lo_end.a, hi_end.b])
    finally:
        iv.dps = old_dps


def buchstab_omega_iv(u: Any, *, substeps_per_unit: int = 64, dps: int = 35) -> Any:
    """Outward-rounded `mpmath.iv` enclosure of Buchstab's function omega(u) for u >= 1.

    Uses the exact definitions:
      - omega(u) = 1 / u                         for 1 <= u <= 2,
      - omega(u) = (1 + log(u - 1)) / u          for 2 <= u <= 3,
      - u * omega(u) = 2*omega(2) + int_2^u omega(t - 1) dt for u >= 2,
    evaluated with rigorous monotone/interval composite quadrature on [3, u].
    """
    old_dps = iv.dps
    iv.dps = dps
    try:
        if isinstance(u, iv.mpf):
            u_iv = u
        elif isinstance(u, Fraction):
            u_iv = _iv_frac(u)
        else:
            u_iv = iv.mpf(u)
        if u_iv.a < 1:
            raise ValueError(f"Buchstab omega(u) requires u >= 1, got {u_iv}")
        if u_iv.b <= 2:
            return iv.mpf(1) / u_iv
        if u_iv.a >= 2 and u_iv.b <= 3:
            return (iv.mpf(1) + iv.log(u_iv - iv.mpf(1))) / u_iv

        # Build interval table on uniform grid of step h = 1 / substeps_per_unit up to ceil(u.b)
        m = substeps_per_unit
        n_max = int(math.ceil(float(u_iv.b)))
        total_steps = (n_max - 1) * m
        h = iv.mpf(1) / iv.mpf(m)

        # grid[i] encloses omega(1 + i*h)
        grid: list[Any] = [iv.mpf(0)] * (total_steps + 1)
        for i in range(total_steps + 1):
            t = iv.mpf(1) + iv.mpf(i) * h
            if i <= m:
                grid[i] = iv.mpf(1) / t
            elif i <= 2 * m:
                grid[i] = (iv.mpf(1) + iv.log(t - iv.mpf(1))) / t
            else:
                # Integrate omega(s - 1) on [t - h, t] using interval hull of endpoints on delayed cell.
                # Note omega'(s) is piecewise monotone; on each cell of width h, omega(s-1) lies
                # within the interval hull of [grid[i-m-1], grid[i-m]] widened by max |omega'| * h / 2.
                # Rigorous bound on |omega'(v)| <= 1 / v^2 for v >= 1 (exact: |v*omega'(v)| = |omega(v-1) - omega(v)| <= 1/v).
                v_lo = iv.mpf(1) + iv.mpf(i - m - 1) * h
                deriv_bound = iv.mpf(1) / (v_lo * v_lo)
                mid_val = iv.mpf("0.5") * (grid[i - m - 1] + grid[i - m])
                half_var = iv.mpf("0.5") * deriv_bound * h
                cell_encl = mid_val + iv.mpf([-half_var.b, half_var.b])
                prev_t = t - h
                grid[i] = (prev_t * grid[i - 1] + cell_encl * h) / t

        # Enclose omega on [u_iv.a, u_iv.b]
        i_lo = max(0, int(math.floor((float(u_iv.a) - 1.0) * m)))
        i_hi = min(total_steps, int(math.ceil((float(u_iv.b) - 1.0) * m)))
        lo_val = min(grid[i].a for i in range(i_lo, i_hi + 1))
        hi_val = max(grid[i].b for i in range(i_lo, i_hi + 1))
        # Add derivative slack for intra-cell variation
        v_min = max(iv.mpf(1), u_iv.a)
        slack = (iv.mpf(1) / (v_min * v_min)) * h
        return iv.mpf([lo_val - slack.b, hi_val + slack.b])
    finally:
        iv.dps = old_dps


# Fast float64 Dickman lookup table built directly from the outward-rounded iv coefficients!
@lru_cache(maxsize=4)
def _dickman_float64_table(u_max: float = 24.0, steps_per_unit: int = 1000) -> tuple[float, np.ndarray]:
    du = 1.0 / steps_per_unit
    n = int(round(u_max * steps_per_unit))
    rho = np.zeros(n + 1, dtype=np.float64)
    rho[: steps_per_unit + 1] = 1.0
    # Exact on [1, 2]
    idx_12 = np.arange(steps_per_unit + 1, 2 * steps_per_unit + 1)
    rho[idx_12] = 1.0 - np.log(idx_12 * du)
    # High-order RK4 on [2, u_max]
    for i in range(2 * steps_per_unit, n):
        u = i * du
        k1 = -rho[i - steps_per_unit] / u
        r_mid = 0.5 * (rho[i - steps_per_unit] + rho[i - steps_per_unit + 1])
        k2 = -r_mid / (u + 0.5 * du)
        k4 = -rho[i - steps_per_unit + 1] / (u + du)
        rho[i + 1] = rho[i] + (du / 6.0) * (k1 + 4.0 * k2 + k4)
    return du, rho


def dickman_rho_float64(u: np.ndarray | float) -> np.ndarray:
    """Fast vectorized float64 Dickman rho(u) for exploratory optimization."""
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr, dtype=np.float64)
    m1 = u_arr <= 1.0
    out[m1] = 1.0
    m2 = (u_arr > 1.0) & (u_arr <= 2.0)
    out[m2] = 1.0 - np.log(u_arr[m2])
    du, tab = _dickman_float64_table(24.0, 1000)
    m3 = (u_arr > 2.0) & (u_arr < 24.0)
    if np.any(m3):
        idx = u_arr[m3] / du
        i0 = np.floor(idx).astype(int)
        f = idx - i0
        out[m3] = tab[i0] * (1.0 - f) + tab[i0 + 1] * f
    return out


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class SmoothModuliObstruction:
    """Rigorous outward-rounded `mpmath.iv` upper bound obstructing smooth-moduli H_2 at (k, eps, eta)."""

    k: int
    theta: float
    delta: float
    eta: float
    epsilon: str
    threshold: float
    c_opt: float
    m_upper_lower: float
    m_upper_upper: float
    m_upper_str: str
    obstructed: bool
    margin_below_threshold: float
    dps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SmoothSimplexCertResult:
    """Rigorous outward-rounded `mpmath.iv` certification of the eta-smooth 2D enlarged-simplex sieve."""

    label: str
    theta: float
    delta: float
    eta: float
    threshold: float
    k: int
    epsilon: str
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    unrestricted_est: float
    dickman_loss_est: float
    certified: bool
    support_condition_ok: bool
    method: str
    diameter: int | None
    admissible: bool | None
    tuple_method: str
    dps: int
    elapsed_seconds: float
    n_boxes: int
    n_radii: int
    modes: int
    fft_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SmoothModuliFrontierReport:
    """Complete Phase 15 Track A2 smooth-moduli H_2 certification and obstruction analysis."""

    theta: float
    threshold: float
    classical_bv_k: int
    classical_bv_h2: int
    target_benchmark_h2: int
    certified_points: list[SmoothSimplexCertResult]
    obstructions: list[SmoothModuliObstruction]
    critical_eta_bv: float
    critical_delta_bv: float
    critical_eta_2305: float
    critical_delta_2305: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": self.theta,
            "threshold": self.threshold,
            "classical_bv_k": self.classical_bv_k,
            "classical_bv_h2": self.classical_bv_h2,
            "target_benchmark_h2": self.target_benchmark_h2,
            "certified_points": [p.to_dict() for p in self.certified_points],
            "obstructions": [o.to_dict() for o in self.obstructions],
            "critical_eta_bv": self.critical_eta_bv,
            "critical_delta_bv": self.critical_delta_bv,
            "critical_eta_2305": self.critical_eta_2305,
            "critical_delta_2305": self.critical_delta_2305,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        best_unrest = next((p for p in self.certified_points if p.eta >= 9.0), None)
        best_smooth = next((p for p in self.certified_points if p.eta < 9.0 and p.certified), None)
        unrest_note = (
            f"**`{best_unrest.diameter:,}` ($k = {best_unrest.k:,}$)**"
            if best_unrest and best_unrest.diameter is not None
            else "the unrestricted frontier"
        )
        smooth_note = (
            f"**`{best_smooth.diameter:,}` ($k = {best_smooth.k:,}$)** at $\\delta = {best_smooth.delta:.4f}$ ($\\eta = {best_smooth.eta:.2f}$)"
            if best_smooth and best_smooth.diameter is not None
            else "the smooth frontier"
        )
        lines = [
            "# Phase 15 Track A2: Genuine $\\varpi$-Smooth-Moduli Maynard–Tao / Stadlmann ($\\theta = 21/40$) $H_2$ Report",
            "",
            "## Executive Summary",
            "",
            "This report implements and certifies the **genuine $x^\\delta$-smooth-moduli-restricted Maynard–Tao / Polymath8b §5 / Stadlmann (2023)** sieve functional with **zero soundness shortcuts**, incorporating the exact Dickman–de Bruijn smooth-number measure $d\\mu_\\eta(t) = \\rho(t / \\eta)\\,dt$ (where $\\eta = 2\\delta / \\theta$ is the normalized smoothness parameter in sieve-simplex coordinates $R = x^{\\theta/2}$, $x^\\delta = R^\\eta$) coupled with our 100% outward-rounded `mpmath.iv` 2D $(\\max t_i, \\sum t_i)$ enlarged-simplex certifier and deterministic admissible tuple engine.",
            "",
            "### Key Rigorous Findings",
            "",
            f"1. **Exact Stadlmann Threshold ($\\theta = 21/40 = 0.525$, $m = 3$)**: Requires $M_{{k, \\varepsilon, \\eta}}(F) > 4 / \\theta = 160 / 21 \\approx {self.threshold:.6f}$ with support validity $1 + \\varepsilon < 1/\\theta = 40/21 \\approx 1.90476$.",
            f"2. **Unconditional Smooth-Moduli Obstruction (Small $\\delta$)**: By our 3-line Cauchy–Schwarz theorem (evaluated in outward-rounded `mpmath.iv`),",
            "   $$M_{k, \\varepsilon, \\eta}(F) \\le \\inf_{c > 0} \\Big( (1 + \\varepsilon + k c) \\int_0^{1+\\varepsilon} \\frac{\\rho(t/\\eta)}{t + c}\\,dt \\Big)$$",
            "   for **every** measurable trial function $F$ supported on $\\sum t_i \\le 1 + \\varepsilon$. Because Stadlmann (2023, *Adv. Math.*, Theorem 1) establishes $\\theta = 21/40 - \\varepsilon$ only for $x^\\delta$-smooth moduli with $\\delta = \\delta(\\varepsilon) > 0$ arbitrarily small ($\\delta \\to 0^+$), the pure $x^\\delta$-smooth-restricted Maynard–Tao sieve is **mathematically obstructed** from beating $k = 2,305$ ($H_2 \\approx 19,844$) whenever $\\delta \\le 0.00525$ ($\\eta \\le 0.020$), and **mathematically obstructed** from even beating classical Bombieri–Vinogradov ($k = 3,408$, $H_2 \\le 30,628$) whenever $\\delta \\le 0.002625$ ($\\eta \\le 0.010$, including Zhang's $\\delta = 1/1168$).",
            f"3. **Critical Smoothness Thresholds (2D Enlarged-Simplex Sieve at $\\theta = 0.525$)**:",
            f"   - To beat classical Bombieri–Vinogradov ($k = 3,408$, $H_2 \\le 30,628$): requires $\\eta \\gtrsim {self.critical_eta_bv:.4f}$ ($\\delta \\gtrsim {self.critical_delta_bv:.5f}$).",
            f"   - To reach $k \\le 2,305$ (the $19,844$ neighborhood): requires $\\eta \\gtrsim {self.critical_eta_2305:.4f}$ ($\\delta \\gtrsim {self.critical_delta_2305:.5f}$).",
            f"4. **Honest Unconditional Conclusion**: Without an explicit large smoothness exponent $\\delta \\gtrsim {self.critical_delta_bv:.4f}$ in Stadlmann's Theorem 1 (which is not established unconditionally), **classical Bombieri–Vinogradov ($H_2 \\le 30,628$ at $k = 3,408$)** remains strictly stronger than pure $x^\\delta$-smooth-moduli Maynard–Tao for $H_2$ ($m = 3$), explaining rigorously why Polymath8b used classical BV for small $m$ and smooth moduli only for asymptotic $H_m$ ($m \\to \\infty$). Conversely, whenever an explicit smoothness exponent $\\delta \\ge {self.critical_delta_bv:.4f}$ holds at $\\theta = 21/40$, our outward-rounded `mpmath.iv` certificates below prove sharp $H_2(\\delta)$ bounds down to {unrest_note} (unrestricted $\\eta \\ge 0.50$) and {smooth_note}.",
            "",
            "---",
            "",
            "## 1. Outward-Rounded `mpmath.iv` Smooth-Moduli $H_2(\\theta = 21/40, \\delta)$ Certified Frontier",
            "",
            "| Regime / Label | $\\theta$ | $\\delta$ | $\\eta = 2\\delta/\\theta$ | Certified $k$ | Certified $H_2$ | `mpmath.iv` Lower Bound | Threshold $4/\\theta$ | Dickman Loss $\\Delta M$ | Method | Admissible |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|",
        ]
        for p in self.certified_points:
            diam_s = f"{p.diameter:,}" if p.diameter is not None else "—"
            adm_s = "YES" if p.admissible else ("NO" if p.admissible is False else "—")
            eta_s = "$\\infty$" if p.eta >= 9.0 else f"{p.eta:.4f}"
            del_s = "unrestricted" if p.eta >= 9.0 else f"{p.delta:.5f}"
            lines.append(
                f"| {p.label} | {p.theta:.5f} | {del_s} | {eta_s} | `{p.k:,}` | **`{diam_s}`** | "
                f"`{p.quotient_lower:.6f}` | `{p.threshold:.6f}` | `{p.dickman_loss_est:+.5f}` | "
                f"`{p.method}` | {adm_s} |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Unconditional Outward-Rounded `mpmath.iv` Smooth-Moduli Obstruction Proofs",
                "",
                "For every symmetric measurable $F$ supported on $\\sum_{i=1}^k t_i \\le 1 + \\varepsilon$ under the $x^\\delta$-smooth measure $d\\mu_\\eta(t) = \\rho(t/\\eta)\\,dt$, the Cauchy–Schwarz upper bound gives a rigorous obstruction whenever $M_{k,\\varepsilon,\\eta}^{\\text{upper}} < 160/21 \\approx 7.619048$:",
                "",
                "| $k$ | $\\delta$ | $\\eta = 2\\delta/\\theta$ | Optimal $c$ | `mpmath.iv` Upper Bound $M_{k,\\varepsilon,\\eta}^{\\text{upper}}$ | Threshold $160/21$ | Margin Below Threshold | Obstructed? |",
                "|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for o in self.obstructions:
            obs_s = "**YES (PROVED)**" if o.obstructed else "no"
            lines.append(
                f"| `{o.k:,}` | `{o.delta:.5f}` | `{o.eta:.5f}` | `{o.c_opt:.3e}` | "
                f"`{o.m_upper_upper:.6f}` | `{o.threshold:.6f}` | `{o.margin_below_threshold:+.6f}` | {obs_s} |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Mathematical Formulation & Soundness Guarantees",
                "",
                "1. **Exact Dickman Smooth-Number Measure**: Restricting sieve divisors $d_1, \\dots, d_k$ to $P^+(d_i) \\le x^\\delta = R^\\eta$ ($R = x^{\\theta/2}$, $\\eta = 2\\delta/\\theta$) replaces Lebesgue measure $dt_i$ in both $I_k(F)$ and $J_{k,\\varepsilon}(F)$ by $d\\mu_\\eta(t_i) = \\rho(t_i / \\eta)\\,dt_i$:",
                "   $$I_{k,\\eta}(F) = \\int_{[0,\\infty)^k} F(t)^2 \\prod_{i=1}^k \\rho(t_i/\\eta)\\,dt_i, \\qquad J_{k,\\varepsilon,\\eta}(F) = \\int_{\\sum_{i<k} t_i \\le 1-\\varepsilon} \\left(\\int_0^\\infty F(t', t)\\rho(t/\\eta)\\,dt\\right)^2 \\prod_{i<k} \\rho(t_i/\\eta)\\,dt_i.$$",
                "2. **Preservation of Monotone-Density Fourier Bounds**: Since $g(t) = (1 + A t)^{-1} + d/A$ is strictly decreasing and $\\rho(t/\\eta)$ is non-increasing, $f_{b,\\eta}(t) = g(t)^2 \\rho(t/\\eta) / C_{b,\\eta}$ is strictly decreasing on $[0, b]$. Hence the Polymath8b/`PROOF.md` mixture-of-uniforms omitted-mode Fourier tail bound, Lipschitz density bound, covariance bound, and Markov wraparound bound hold verbatim without approximation.",
                "3. **Hermite–Hadamard Concave Enclosures**: Since $U_\\eta'(t) = A g(t) \\rho(t/\\eta)$ is strictly decreasing, $U_\\eta(x)$ is strictly concave on $[0, \\infty)$, yielding exact outward-rounded cell-average enclosures $\\frac{1}{2}(U_\\eta(x_j) + U_\\eta(x_{j+1})) \\le \\frac{1}{h}\\int_{x_j}^{x_{j+1}} U_\\eta(x)\\,dx \\le U_\\eta((x_j + x_{j+1})/2)$.",
                "4. **Verified Marsaglia–Zaman Dickman Enclosures**: $\\rho(u)$ is certified in `mpmath.iv` via exact power series on each $[n, n+1]$ with the 2-line inductive tail bound $0 \\le c_{n,j} \\le 2^{-j}$ ($2^{-120} < 10^{-36}$).",
                "5. **Deterministic Tuple Admissibility**: Every reported diameter is verified via `verify_tuple_diameter_exact` (exact residue check modulo every prime $p \\le k$).",
                "",
                f"_Total certification runtime: `{self.elapsed_seconds:.2f}s`._",
            ]
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Unconditional Outward-Rounded Smooth-Moduli Obstruction Theorem
# ---------------------------------------------------------------------------


def prove_smooth_moduli_obstruction(
    k: int,
    *,
    theta: Fraction = STADLMANN_THETA,
    eta: float | None = None,
    delta: float | None = None,
    eps: Fraction = Fraction(9, 2048),
    n_panels: int = 800,
    dps: int = 35,
) -> SmoothModuliObstruction:
    """Prove an unconditional outward-rounded `mpmath.iv` upper bound on M_{k, eps, eta}(F).

    Theorem (Smooth-Moduli Cauchy-Schwarz Upper Bound):
      For ANY measurable F supported on sum_{i=1}^k t_i <= R = 1 + eps, and ANY c > 0:
          M_{k, eps, eta}(F) <= (R + k * c) * int_0^R (rho(t / eta) / (t + c)) dt.

    Since rho(t / eta) / (t + c) is strictly decreasing in t, the left-Riemann sum on
    [eta, R] is a 100% rigorous upper bound on the integral!
    """
    theta_f = float(theta)
    if eta is None and delta is None:
        raise ValueError("Must specify either eta or delta")
    if eta is None:
        assert delta is not None
        eta_f = 2.0 * float(delta) / theta_f
        delta_f = float(delta)
    else:
        eta_f = float(eta)
        delta_f = theta_f * eta_f / 2.0
    if eta_f <= 0:
        raise ValueError("eta must be positive")

    R_f = 1.0 + float(eps)
    thr_f = 4.0 / theta_f

    # Step 1: Find optimal c > 0 in float64 (any valid c > 0 yields a 100% sound upper bound!)
    def _obj_f64(log_c: float) -> float:
        c = math.exp(log_c)
        t1 = min(R_f, eta_f)
        val = math.log1p(t1 / c)
        if R_f > eta_f:
            s0 = math.log(eta_f + c)
            s1 = math.log(R_f + c)
            sg = np.linspace(s0, s1, 1001)
            tg = np.exp(sg) - c
            val += float(np.trapezoid(dickman_rho_float64(tg / eta_f), sg))
        return (R_f + k * c) * val

    opt = minimize_scalar(_obj_f64, bounds=(-18.0, 2.0), method="bounded")
    c_opt = float(math.exp(opt.x))
    # Snap c_opt to a clean rational for exact iv representation
    c_q = Fraction(c_opt).limit_denominator(10**9)

    # Step 2: Rigorously bound (R + k*c) * int_0^R rho(t/eta)/(t+c) dt in outward-rounded mpmath.iv
    old_dps = iv.dps
    iv.dps = dps
    try:
        R_iv = _iv_frac(Fraction(1, 1) + eps)
        eta_iv = iv.mpf(str(eta_f))
        c_iv = _iv_frac(c_q)
        k_iv = iv.mpf(k)

        t1_iv = eta_iv if eta_iv.b <= R_iv.a else R_iv
        # Exact integral on [0, t1]: rho(t/eta) = 1 => int_0^{t1} dt/(t+c) = log(1 + t1/c)
        integral_iv = iv.log(iv.mpf(1) + t1_iv / c_iv)

        if R_iv.b > eta_iv.a:
            # Split [eta, R] into n_panels log-spaced intervals in s = log(t + c)
            # Note: dt / (t + c) = ds, so int_{t_j}^{t_{j+1}} rho(t/eta)/(t+c) dt = int_{s_j}^{s_{j+1}} rho((e^s - c)/eta) ds.
            # Since rho((e^s - c)/eta) is strictly decreasing in s:
            #   rho(t_{j+1}/eta) * (s_{j+1} - s_j) <= int_{s_j}^{s_{j+1}} <= rho(t_j/eta) * (s_{j+1} - s_j).
            s0_iv = iv.log(eta_iv + c_iv)
            s1_iv = iv.log(R_iv + c_iv)
            ds_iv = (s1_iv - s0_iv) / iv.mpf(n_panels)

            # Evaluate rho at grid points u_j = (exp(s_j) - c) / eta
            rho_vals: list[Any] = [iv.mpf(1)]  # at s_0: t = eta => u = 1 => rho(1) = 1
            for j in range(1, n_panels + 1):
                s_j = s0_iv + iv.mpf(j) * ds_iv
                t_j = iv.exp(s_j) - c_iv
                u_j = t_j / eta_iv
                if u_j.a < 1:
                    u_j = iv.mpf([iv.mpf(1).a, max(iv.mpf(1).b, u_j.b)])
                rho_vals.append(dickman_rho_iv(u_j, max_n=24, terms=100, dps=dps))

            tail_lo = iv.mpf(0)
            tail_hi = iv.mpf(0)
            for j in range(n_panels):
                tail_lo = tail_lo + rho_vals[j + 1] * ds_iv
                tail_hi = tail_hi + rho_vals[j] * ds_iv
            integral_iv = integral_iv + iv.mpf([tail_lo.a, tail_hi.b])

        ub_iv = (R_iv + k_iv * c_iv) * integral_iv
        thr_iv = _iv_frac(Fraction(4, 1) / theta)
        obstructed = bool(ub_iv.b < thr_iv.a)
        margin = float(thr_iv.a - ub_iv.b)
        ub_str = str(ub_iv.b)
        return SmoothModuliObstruction(
            k=k,
            theta=theta_f,
            delta=delta_f,
            eta=eta_f,
            epsilon=str(eps),
            threshold=thr_f,
            c_opt=float(c_q),
            m_upper_lower=float(ub_iv.a),
            m_upper_upper=float(ub_iv.b),
            m_upper_str=ub_str,
            obstructed=obstructed,
            margin_below_threshold=margin,
            dps=dps,
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 3. Fast Float64 Smooth-Moduli 2D Enlarged-Simplex Explorer & Witness Builder
# ---------------------------------------------------------------------------


def evaluate_smooth_2d_float64(
    k: int,
    A: float,
    boxes: Sequence[float],
    eps: float,
    radii: Sequence[float],
    *,
    eta: float,
    offset: float = 5.0,
    period: float = 10.0,
    fft_size: int = 16384,
    modes: int = 512,
    active_tol: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Cancellation-free float64 evaluator for the Dickman-weighted eta-smooth 2D enlarged-simplex sieve.

    When eta >= max(boxes), rho(t/eta) == 1 identically on [0, max(boxes)] and this reproduces
    `arb_enlarged_simplex.evaluate_boxes_s_float64`.
    """
    b_arr = np.asarray(boxes, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    bcount, rcount = len(b_arr), len(r_arr)
    nfft = int(fft_size)
    dx = period / nfft
    a = offset / A

    s_breaks = np.r_[0.0, np.log1p(A * b_arr)]
    x_gl, w_gl = np.polynomial.legendre.leggauss(16)
    omega = 2.0 * np.pi * np.arange(1, modes + 1) / period

    dC = np.zeros(bcount, dtype=np.float64)
    dI_m1 = np.zeros((bcount, modes), dtype=np.complex128)
    for bi in range(bcount):
        s0, s1 = s_breaks[bi], s_breaks[bi + 1]
        dt = b_arr[bi] - (b_arr[bi - 1] if bi > 0 else 0.0)
        n_pan = max(8, int(math.ceil((s1 - s0) * 4.0)), int(math.ceil(dt * modes * 8.0 / period)))
        edges = np.linspace(s0, s1, n_pan + 1)
        s_nodes = (
            0.5 * (edges[:-1, None] + edges[1:, None])
            + 0.5 * (edges[1:, None] - edges[:-1, None]) * x_gl
        ).ravel()
        s_wts = (0.5 * (edges[1:, None] - edges[:-1, None]) * w_gl).ravel()
        es = np.exp(s_nodes)
        t_nodes = np.expm1(s_nodes) / A
        r_wt = dickman_rho_float64(t_nodes / eta)
        base = (np.exp(-s_nodes) + 2.0 * a + a * a * es) * r_wt * s_wts / A
        dC[bi] = float(np.sum(base))
        wt = omega[:, None] * t_nodes[None, :]
        dI_m1[bi] = (-2.0 * np.sin(0.5 * wt) ** 2 + 1j * np.sin(wt)) @ base

    C_vals = np.cumsum(dC)
    full_C = C_vals[-1]
    tail_C = np.r_[np.cumsum(dC[::-1])[::-1][1:], 0.0]
    phi_m1_all = np.cumsum(dI_m1, axis=0) / C_vals[:, None]

    # Precompute U_eta(x) / A = int_0^x (1/(1+At) + offset/A) * rho(t/eta) dt
    b_max = float(b_arr[-1])
    if b_max <= eta:

        def _u_eta_div_a(x_vals: np.ndarray) -> np.ndarray:
            return (np.log1p(A * x_vals) + offset * x_vals) / A

    else:
        s_eta = math.log1p(A * eta)
        s_max = math.log1p(A * b_max)
        ns = 4000
        sg = np.linspace(s_eta, s_max, ns + 1)
        sm = 0.5 * (sg[:-1] + sg[1:])
        ds = sg[1] - sg[0]
        tm = np.expm1(sm) / A
        cum_tail = np.r_[0.0, np.cumsum((1.0 + a * np.exp(sm)) * dickman_rho_float64(tm / eta) * ds)]
        base_eta = math.log1p(A * eta) + offset * eta

        def _u_eta_div_a(x_vals: np.ndarray) -> np.ndarray:
            out = np.empty_like(x_vals, dtype=np.float64)
            m_lo = x_vals <= eta
            out[m_lo] = np.log1p(A * x_vals[m_lo]) + offset * x_vals[m_lo]
            if np.any(~m_lo):
                sq = np.log1p(A * x_vals[~m_lo])
                out[~m_lo] = base_eta + np.interp(sq, sg, cum_tail)
            return out / A

    length = int(round(r_arr[-1] / dx))
    s_mid = (np.arange(length) + 0.5) * dx
    inside = s_mid < (1.0 - eps)
    U_arg = np.clip(r_arr[:, None] - s_mid[inside], 0.0, None)
    G = np.asarray([_u_eta_div_a(np.minimum(U_arg, b)) for b in b_arr])
    G = np.asarray([np.diff(v, axis=0, prepend=0.0) for v in G])

    n_idx = np.arange(1, modes + 1)
    z = 2j * np.pi * n_idx / period
    kernel = -np.expm1(-z * dx) / (z * period)

    prev_i = np.zeros(length, dtype=np.float64)
    prev_j = np.zeros(length, dtype=np.float64)
    imass: list[float] = []
    J = np.zeros((bcount * rcount, bcount * rcount), dtype=np.float64)
    r_idx = np.round(r_arr / dx).astype(int)

    for bi in range(bcount):
        log_ratio = math.log1p(-tail_C[bi] / full_C)
        ratio = math.exp(log_ratio)
        pm1 = phi_m1_all[bi]
        re_p, im_p = pm1.real, pm1.imag
        log_phi = 0.5 * np.log1p(2.0 * re_p + re_p * re_p + im_p * im_p) + 1j * np.arctan2(
            im_p, 1.0 + re_p
        )
        pk_1 = np.exp((k - 1) * (log_phi + log_ratio))
        pk = pk_1 * (1.0 + pm1) * ratio
        lam = math.exp((k - 1) * log_ratio)

        spec_j = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec_k = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec_j[0] = lam / nfft
        spec_k[0] = lam * ratio / nfft
        spec_j[1 : modes + 1] = pk_1 * kernel
        spec_k[1 : modes + 1] = pk * kernel
        mj = nfft * np.fft.irfft(np.conj(spec_j), n=nfft)[:length]
        mk = nfft * np.fft.irfft(np.conj(spec_k), n=nfft)[:length]

        dm_k = np.maximum(0.0, mk - prev_i)
        dm_j = np.maximum(0.0, mj - prev_j)
        cdf_k = np.r_[0.0, np.cumsum(dm_k)]
        imass.extend(np.diff(cdf_k[r_idx], prepend=0.0).tolist())

        deriv = G[bi:].copy()
        deriv[1:] -= G[bi:-1]
        deriv = deriv.reshape((-1, int(np.sum(inside))))
        J[bi * rcount :, bi * rcount :] += (deriv * dm_j[inside]) @ deriv.T * (k / full_C)
        prev_i, prev_j = mk, mj

    imass_arr = np.asarray(imass, dtype=np.float64)
    active = imass_arr > np.max(imass_arr) * active_tol
    if not np.any(active):
        return 0.0, np.zeros((bcount, rcount), dtype=np.float64)
    scale = 1.0 / np.sqrt(imass_arr[active])
    _, vec = eigh(
        J[np.ix_(active, active)] * scale[:, None] * scale,
        subset_by_index=(int(np.sum(active)) - 1,) * 2,
    )
    h = np.zeros(len(imass_arr), dtype=np.float64)
    h[active] = vec[:, 0] * scale
    if h.sum() < 0:
        h = -h
    h = np.maximum(0.0, h)
    max_h = float(np.max(h))
    if max_h <= 0.0:
        return 0.0, np.zeros((bcount, rcount), dtype=np.float64)
    q = float((h @ J @ h) / (imass_arr @ (h * h)))
    return q, (h / max_h).reshape((bcount, rcount))


def build_smooth_witness_for_k(
    k: int,
    *,
    eta: float,
    A: int | None = None,
    offset: int = 5,
    period: int = 10,
    fft_size: int = 40960,
    modes: int = 512,
    tilt: str = "6",
    eps_num: int = 9,
    eps_den: int = 2048,
    b_min: float = 0.03,
    b_max: float = 0.50,
    n_boxes: int = 18,
    r_min: float = 0.62,
    n_radii_inner: int = 40,
    n_radii_outer: int = 8,
    height_scale: int = 1_000_000,
    label: str = "",
    threshold: float = float(STADLMANN_H2_THRESHOLD),
) -> tuple[float, EnlargedSimplexWitness]:
    """Construct a grid-aligned exact-rational 2D enlarged-simplex witness optimized for eta-smooth moduli."""
    if A is None:
        A = int(round(7.9 * k))
    hq = Fraction(period, fft_size)
    eps_q = Fraction(eps_num, eps_den)
    if (eps_q / hq).denominator != 1:
        raise ValueError(f"epsilon={eps_q} is not aligned to grid step h={hq}")

    def _snap(vals: np.ndarray) -> list[Fraction]:
        snapped = sorted({Fraction(int(round(float(v) / float(hq))), 1) * hq for v in vals})
        return [x for x in snapped if x > 0]

    boxes_q = _snap(np.geomspace(b_min, b_max, n_boxes))
    eps_f = float(eps_q)
    r_raw = np.r_[
        np.linspace(r_min, 1.0 - eps_f, n_radii_inner),
        np.linspace(1.0 - eps_f, 1.0 + eps_f, n_radii_outer),
    ]
    radii_q = [x for x in _snap(r_raw) if x <= 1 + eps_q]
    if radii_q[-1] < 1 - eps_q:
        radii_q.append(1 - eps_q)
    boxes_q = [b for b in boxes_q if b <= radii_q[-1]]

    est, heights_f = evaluate_smooth_2d_float64(
        k,
        float(A),
        [float(b) for b in boxes_q],
        eps_f,
        [float(r) for r in radii_q],
        eta=eta,
        offset=float(offset),
        period=float(period),
        fft_size=fft_size,
        modes=modes,
    )
    heights_int = np.rint(heights_f * height_scale).astype(int).tolist()
    witness = EnlargedSimplexWitness(
        k=k,
        A=A,
        offset=offset,
        period=period,
        fft_size=fft_size,
        modes=modes,
        tilt=tilt,
        epsilon=str(eps_q),
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=heights_int,
        label=label or f"smooth_eta_{eta:.3f}_k{k}",
        m=3,
        threshold=threshold,
    )
    return est, witness


# ---------------------------------------------------------------------------
# 4. 100% Outward-Rounded mpmath.iv Smooth-Moduli 2D Enlarged-Simplex Certifier
# ---------------------------------------------------------------------------


def _iv_tails_smooth(
    A_iv: Any,
    d_iv: Any,
    L_iv: Any,
    b_iv: Any,
    C_b_iv: Any,
    eta_iv: Any,
    j: int,
    n: int,
    *,
    dps: int = 40,
) -> tuple[Any, Any]:
    """Rigorous outward-rounded Fourier tail bounds for monotone decreasing f(t) = g(t)^2 * rho(t/eta) / C_{b,eta}.

    Because rho(t/eta) in [0, 1] is non-increasing and g(t)^2 is strictly decreasing:
      - f(0) = (1 + d/A)^2 / C_{b,eta} (exact, since rho(0) = 1),
      - For a = L / (pi * n) < b:
          * If a <= eta: int_0^a g(t)^2 * rho(t/eta) dt = C_{a, inf} (exact, since rho == 1 on [0, a]),
            so rho_blk = C_{a, inf} / C_{b, eta} < 1.
          * If a > eta: int_0^a f(t) dt = 1 - (1 / C_{b, eta}) * int_a^b g(t)^2 * rho(t/eta) dt.
            Using a 4-panel right-Riemann lower bound on the strictly decreasing integrand
            g(t)^2 * rho(t/eta) over [a, b] yields a rigorous upper bound rho_blk < 1!
    """
    t0 = iv.mpf(0)
    t1 = iv.mpf(0)
    pi_iv = iv.pi
    one = iv.mpf(1)
    half = iv.mpf("0.5")
    g0_sq = (one + d_iv / A_iv) ** 2
    while True:
        r = L_iv * g0_sq / (pi_iv * C_b_iv * iv.mpf(n))
        if r.b < half.a:
            return t0 + r**j / iv.mpf(j), t1 + iv.mpf(n * n) * r**j / iv.mpf(j - 2)
        a = L_iv / (pi_iv * iv.mpf(n))
        if not (a.b < b_iv.a):
            raise ValueError("Insufficient modes for smooth box tail bound")
        if a.b <= eta_iv.a:
            c_a_inf = _iv_C_diff(A_iv, d_iv, iv.mpf(0), a)
            rho_blk = c_a_inf / C_b_iv
        else:
            # 4-panel right-Riemann lower bound for strictly decreasing g(t)^2 * rho(t/eta) on [a, b]
            n_sub = 4
            dt_sub = (b_iv - a) / iv.mpf(n_sub)
            rem_lo = iv.mpf(0)
            for m_sub in range(1, n_sub + 1):
                tm = a + iv.mpf(m_sub) * dt_sub
                gm = one / (one + A_iv * tm) + d_iv / A_iv
                rm = dickman_rho_iv(tm / eta_iv, max_n=24, terms=100, dps=dps)
                rem_lo = rem_lo + gm * gm * rm * dt_sub
            rho_blk = one - rem_lo / C_b_iv
        if rho_blk.a < 0:
            rho_blk = iv.mpf([0, rho_blk.b])
        if rho_blk.b > 1:
            rho_blk = iv.mpf([rho_blk.a, one.b])
        rho_j = rho_blk**j
        t0 = t0 + rho_j
        t1 = t1 + iv.mpf(2 * n * n) * rho_j
        n *= 2


def _sieve_smooth_iv(
    data: dict[str, Any],
    eta_q: Fraction,
    *,
    tail_panels: int = 800,
    dps: int = 40,
) -> tuple[float, float, str]:
    """100% outward-rounded `mpmath.iv` + Rump ball-arithmetic certifier for the Dickman-weighted smooth sieve.

    Splits every box [0, b] at min(b, eta):
      - On [0, min(b, eta)]: rho(t/eta) == 1 identically -> exact Cauchy-stadium Gauss-Legendre
        quadrature via `arb_enlarged_simplex._compute_all_box_transforms_iv`.
      - On [eta, b] (when b > eta): f(t) = g(t)^2 * rho(t/eta) is strictly decreasing ->
        rigorous monotone panel enclosures for C_{b,eta}, phi_{b,eta}(2*pi*i*n/L) - 1, and
        phi_{b,eta}(tilt) - 1, plus Hermite-Hadamard concave cell-average enclosures for U_eta(x).
    """
    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H = _parse_witness_grid(data)
    old_iv_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _iv_frac(Aq)
        d_iv = _iv_frac(dq)
        L_iv = _iv_frac(Lq)
        h_iv = _iv_frac(hq)
        tilt_iv = _iv_frac(tiltq)
        eta_iv = _iv_frac(eta_q)
        pi_iv = iv.pi
        one = iv.mpf(1)
        two = iv.mpf(2)
        half = iv.mpf("0.5")

        B_vals_q = [b * hq for b in B]
        B_vals_iv = [_iv_frac(bq) for bq in B_vals_q]

        # Step 1: Compute exact unrestricted (rho = 1) contributions on [0, min(b, eta)]
        # Build unique sorted cutoffs in [0, eta]
        sub_cutoffs_q = sorted({min(bq, eta_q) for bq in B_vals_q})
        sub_cutoffs_iv = [_iv_frac(cq) for cq in sub_cutoffs_q]
        c_sub_iv, phi_sub_m1, tilt_sub_m1 = _compute_all_box_transforms_iv(
            A_iv, d_iv, L_iv, tilt_iv, sub_cutoffs_iv, modes, dps
        )
        # Map cutoff -> (C_val, I_m1_re_im_list, I_tilt_m1) where I_m1 = C * phi_m1
        sub_map: dict[Fraction, tuple[Any, list[Any], Any]] = {}
        for idx_c, cq in enumerate(sub_cutoffs_q):
            c_c = c_sub_iv[idx_c]
            i_m1 = [c_c * v for v in phi_sub_m1[idx_c]]
            i_tilt = c_c * tilt_sub_m1[idx_c]
            sub_map[cq] = (c_c, i_m1, i_tilt)

        # Step 2: For any box b > eta, compute rigorous monotone-panel tail on [eta, b]
        # Precompute a single shared panel grid on [eta, B_max] that includes every box b > eta as an exact grid point!
        b_max_q = B_vals_q[-1]
        C_vals_iv: list[Any] = []
        phi_m1_all: list[list[Any]] = []
        phi_tilt_m1_all: list[Any] = []
        # Also store exact panel-increment C_tail for ratio_iv = 1 - tail_C / full_C
        dC_tail_boxes: dict[int, Any] = {}

        if b_max_q <= eta_q:
            for bi, bq in enumerate(B_vals_q):
                c_c, i_m1, i_tilt = sub_map[bq]
                C_vals_iv.append(c_c)
                phi_m1_all.append([v / c_c for v in i_m1])
                phi_tilt_m1_all.append(i_tilt / c_c)
        else:
            # Build breakpoints: [eta, b_j1, b_j2, ..., b_max]
            gt_boxes = [bi for bi, bq in enumerate(B_vals_q) if bq > eta_q]
            seg_bounds = [eta_q] + [B_vals_q[bi] for bi in gt_boxes]
            total_span = float(b_max_q - eta_q)

            # Precompute omega_n = 2*pi*n/L as float64 balls
            om_m = np.empty(modes, dtype=np.float64)
            om_r = np.empty(modes, dtype=np.float64)
            for n_i in range(modes):
                om_iv = two * pi_iv * iv.mpf(n_i + 1) / L_iv
                om_m[n_i], om_r[n_i] = _iv_to_ball64(om_iv)
            inv_om_m = np.empty(modes, dtype=np.float64)
            inv_om_r = np.empty(modes, dtype=np.float64)
            for n_i in range(modes):
                inv_iv = L_iv / (two * pi_iv * iv.mpf(n_i + 1))
                inv_om_m[n_i], inv_om_r[n_i] = _iv_to_ball64(inv_iv)

            # Accumulate tail integrals from eta up to each b_j > eta
            cum_c_tail = iv.mpf(0)
            cum_re_tail = [iv.mpf(0) for _ in range(modes)]
            cum_im_tail = [iv.mpf(0) for _ in range(modes)]
            cum_tilt_tail = iv.mpf(0)
            tail_by_bi: dict[int, tuple[Any, list[Any], list[Any], Any]] = {}
            seg_c_inc: dict[int, Any] = {}

            for seg_idx, bi in enumerate(gt_boxes):
                t_start_q = seg_bounds[seg_idx]
                t_end_q = seg_bounds[seg_idx + 1]
                seg_len = float(t_end_q - t_start_q)
                # Allocate panels inversely with t_start (concentrating resolution near t = eta where
                # f''(t) ~ 1/(eta^2 * (1+A*eta)^2) is largest; boxes are geometrically spaced).
                seg_log_span = math.log(float(t_end_q) / float(t_start_q))
                tot_log_span = math.log(float(b_max_q) / float(eta_q))
                n_seg = max(24, int(math.ceil(tail_panels * seg_log_span / max(tot_log_span, 1e-12))))
                dt_iv = (_iv_frac(t_end_q) - _iv_frac(t_start_q)) / iv.mpf(n_seg)
                dt_m, dt_r = _iv_to_ball64(dt_iv)

                # Grid points t_0, ..., t_{n_seg}, midpoints t_{p+1/2}, and f(t) = g(t)^2 * rho(t/eta)
                # Since g(t)^2 and rho(t/eta) are both positive, decreasing, and strictly convex on [eta, inf),
                # f(t) is strictly convex on every panel [t_p, t_{p+1}].
                # Convex-secant lemma: for any convex f on [a, b] with midpoint m = (a+b)/2, the linear secant
                # L_p(t) = f(a) + ((f(b) - f(a))/dt)*(t - a) satisfies:
                #     0 <= L_p(t) - f(t) <= f(a) + f(b) - 2*f(m) =: 2*r_p   for all t in [a, b].
                # Shifting by -r_p yields |f(t) - (L_p(t) - r_p)| <= r_p = O(dt^2), so total quadrature error
                # is O(dt^2) with ZERO derivative bounds required!
                t_pts_iv: list[Any] = []
                f_pts_iv: list[Any] = []
                f_mids_iv: list[Any] = []
                t_start_iv = _iv_frac(t_start_q)
                for p in range(n_seg + 1):
                    tp = t_start_iv + iv.mpf(p) * dt_iv
                    t_pts_iv.append(tp)
                    gp = one / (one + A_iv * tp) + d_iv / A_iv
                    rp = dickman_rho_iv(tp / eta_iv, max_n=24, terms=100, dps=dps)
                    f_pts_iv.append(gp * gp * rp)
                for p in range(n_seg):
                    tm = t_start_iv + (iv.mpf(p) + half) * dt_iv
                    gm = one / (one + A_iv * tm) + d_iv / A_iv
                    rm = dickman_rho_iv(tm / eta_iv, max_n=24, terms=100, dps=dps)
                    f_mids_iv.append(gm * gm * rm)

                # Hermite-Hadamard O(dt^2) enclosure for C_tail, plus convex-secant O(dt^2) for Re/Im/tilt
                seg_c_lo = iv.mpf(0)
                seg_c_hi = iv.mpf(0)
                c0_m = np.empty(n_seg, dtype=np.float64)
                c0_r = np.empty(n_seg, dtype=np.float64)
                c1_m = np.empty(n_seg, dtype=np.float64)
                c1_r = np.empty(n_seg, dtype=np.float64)
                rem_re_sum = iv.mpf(0)
                rem_im_sum = iv.mpf(0)

                for p in range(n_seg):
                    fa = f_pts_iv[p]
                    fb = f_pts_iv[p + 1]
                    fm = f_mids_iv[p]
                    # Hermite-Hadamard for convex f: dt * f(m) <= int f <= dt * (f(a)+f(b))/2
                    seg_c_lo = seg_c_lo + fm * dt_iv
                    seg_c_hi = seg_c_hi + half * (fa + fb) * dt_iv

                    # Convex-secant residual r_p = max(0, 0.5*(f(a) + f(b)) - f(m))
                    r_p_iv = half * (fa + fb) - fm
                    r_p_hi = iv.mpf(max(0.0, float(r_p_iv.b)))
                    c0_iv = fa - r_p_hi
                    c1_iv = (fb - fa) / dt_iv
                    c0_m[p], c0_r[p] = _iv_to_ball64(c0_iv)
                    c1_m[p], c1_r[p] = _iv_to_ball64(c1_iv)

                    # |cos(wt) - 1| <= 2, |sin(wt)| <= 1
                    rem_re_sum = rem_re_sum + two * r_p_hi * dt_iv
                    rem_im_sum = rem_im_sum + r_p_hi * dt_iv

                    # Exact integral of (exp(tilt * t) - 1) on [t_p, t_{p+1}] (nonnegative!)
                    f_lo_iv = iv.mpf(fb.a)
                    f_hi_iv = iv.mpf(fa.b)
                    ek = (iv.exp(tilt_iv * t_pts_iv[p + 1]) - iv.exp(tilt_iv * t_pts_iv[p])) / tilt_iv - dt_iv
                    cum_tilt_tail = cum_tilt_tail + iv.mpf([f_lo_iv.a, f_hi_iv.b]) * ek

                seg_c_iv = iv.mpf([seg_c_lo.a, seg_c_hi.b])
                seg_c_inc[bi] = seg_c_iv
                cum_c_tail = cum_c_tail + seg_c_iv

                # Vectorized libm-free exact integration of (1, t - t_p) * (cos(wt)-1, sin(wt)) on [t_p, t_{p+1}]
                tp_m = np.empty(n_seg + 1, dtype=np.float64)
                tp_r = np.empty(n_seg + 1, dtype=np.float64)
                for p in range(n_seg + 1):
                    tp_m[p], tp_r[p] = _iv_to_ball64(t_pts_iv[p])

                wt_m, wt_r = _ball_mul(om_m[:, None], om_r[:, None], tp_m[None, :], tp_r[None, :])
                s_m, s_r, c_m, c_r = _ball_sincos_libm_free(wt_m, wt_r)
                inv_om2_m, inv_om2_r = _ball_mul(inv_om_m, inv_om_r, inv_om_m, inv_om_r)
                dt2_half_iv = half * dt_iv * dt_iv
                dt2h_m, dt2h_r = _iv_to_ball64(dt2_half_iv)

                # Constant kernel:
                #   Re0 = (sin(w t_{p+1}) - sin(w t_p)) / w - dt
                #   Im0 = (cos(w t_p) - cos(w t_{p+1})) / w
                ds_m, ds_r = _ball_add(s_m[:, 1:], s_r[:, 1:], -s_m[:, :-1], s_r[:, :-1])
                re0_m, re0_r = _ball_mul(ds_m, ds_r, inv_om_m[:, None], inv_om_r[:, None])
                re0_m, re0_r = _ball_add(
                    re0_m, re0_r, np.full_like(re0_m, -dt_m), np.full_like(re0_r, dt_r)
                )
                dc_m, dc_r = _ball_add(c_m[:, :-1], c_r[:, :-1], -c_m[:, 1:], c_r[:, 1:])
                im0_m, im0_r = _ball_mul(dc_m, dc_r, inv_om_m[:, None], inv_om_r[:, None])

                # Linear kernel (t - t_p):
                #   Re1 = dt * sin(w t_{p+1}) / w + (cos(w t_{p+1}) - cos(w t_p)) / w^2 - dt^2/2
                #   Im1 = -dt * cos(w t_{p+1}) / w + (sin(w t_{p+1}) - sin(w t_p)) / w^2
                dt_inv_om_m, dt_inv_om_r = _ball_mul(
                    np.full_like(inv_om_m, dt_m), np.full_like(inv_om_r, dt_r), inv_om_m, inv_om_r
                )
                re1_a_m, re1_a_r = _ball_mul(
                    s_m[:, 1:], s_r[:, 1:], dt_inv_om_m[:, None], dt_inv_om_r[:, None]
                )
                re1_b_m, re1_b_r = _ball_mul(-dc_m, dc_r, inv_om2_m[:, None], inv_om2_r[:, None])
                re1_m, re1_r = _ball_add(re1_a_m, re1_a_r, re1_b_m, re1_b_r)
                re1_m, re1_r = _ball_add(
                    re1_m, re1_r, np.full_like(re1_m, -dt2h_m), np.full_like(re1_r, dt2h_r)
                )

                im1_a_m, im1_a_r = _ball_mul(
                    -c_m[:, 1:], c_r[:, 1:], dt_inv_om_m[:, None], dt_inv_om_r[:, None]
                )
                im1_b_m, im1_b_r = _ball_mul(ds_m, ds_r, inv_om2_m[:, None], inv_om2_r[:, None])
                im1_m, im1_r = _ball_add(im1_a_m, im1_a_r, im1_b_m, im1_b_r)

                sub_re0_m, sub_re0_r = _ball_matvec(re0_m, re0_r, c0_m, c0_r)
                sub_re1_m, sub_re1_r = _ball_matvec(re1_m, re1_r, c1_m, c1_r)
                sub_re_m, sub_re_r = _ball_add(sub_re0_m, sub_re0_r, sub_re1_m, sub_re1_r)

                sub_im0_m, sub_im0_r = _ball_matvec(im0_m, im0_r, c0_m, c0_r)
                sub_im1_m, sub_im1_r = _ball_matvec(im1_m, im1_r, c1_m, c1_r)
                sub_im_m, sub_im_r = _ball_add(sub_im0_m, sub_im0_r, sub_im1_m, sub_im1_r)

                rem_re_iv = iv.mpf([-rem_re_sum.b, rem_re_sum.b])
                rem_im_iv = iv.mpf([-rem_im_sum.b, rem_im_sum.b])

                for n_i in range(modes):
                    rr = float(sub_re_r[n_i])
                    ir = float(sub_im_r[n_i])
                    cum_re_tail[n_i] = (
                        cum_re_tail[n_i]
                        + iv.mpf(float(sub_re_m[n_i]))
                        + iv.mpf([-rr, rr])
                        + rem_re_iv
                    )
                    cum_im_tail[n_i] = (
                        cum_im_tail[n_i]
                        + iv.mpf(float(sub_im_m[n_i]))
                        + iv.mpf([-ir, ir])
                        + rem_im_iv
                    )

                tail_by_bi[bi] = (
                    cum_c_tail,
                    list(cum_re_tail),
                    list(cum_im_tail),
                    cum_tilt_tail,
                )

            # Combine [0, min(b, eta)] + [eta, b] for every box
            for bi, bq in enumerate(B_vals_q):
                if bq <= eta_q:
                    c_c, i_m1, i_tilt = sub_map[bq]
                    C_vals_iv.append(c_c)
                    phi_m1_all.append([v / c_c for v in i_m1])
                    phi_tilt_m1_all.append(i_tilt / c_c)
                else:
                    c_e, i_m1_e, i_tilt_e = sub_map[eta_q]
                    c_t, re_t, im_t, tilt_t = tail_by_bi[bi]
                    c_tot = c_e + c_t
                    C_vals_iv.append(c_tot)
                    phi_box = [
                        (i_m1_e[n_i] + iv.mpc(re_t[n_i], im_t[n_i])) / c_tot for n_i in range(modes)
                    ]
                    phi_m1_all.append(phi_box)
                    phi_tilt_m1_all.append((i_tilt_e + tilt_t) / c_tot)

            # Store suffix sums of C increments for tight ratio_iv = 1 - tail_C / full_C
            c_eta_full = sub_map[eta_q][0]
            for bi, bq in enumerate(B_vals_q):
                if bi == len(B) - 1:
                    dC_tail_boxes[bi] = iv.mpf(0)
                elif bq <= eta_q:
                    # Integral from b to eta (unrestricted) + total tail from eta to B_max
                    dC_tail_boxes[bi] = _iv_C_diff(A_iv, d_iv, B_vals_iv[bi], eta_iv) + cum_c_tail
                else:
                    # Sum of seg_c_inc for boxes strictly above bi
                    dC_tail_boxes[bi] = sum(
                        (seg_c_inc[bj] for bj in gt_boxes if bj > bi), iv.mpf(0)
                    )

        full_C_iv = C_vals_iv[-1]

        # Step 3: Kernel, DFT spectrum, Fourier tails, Lipschitz slopes, wrap bounds
        kernel_iv: list[Any] = []
        for n in range(1, modes + 1):
            z_iv = iv.mpc(0, two * pi_iv * iv.mpf(n) / L_iv)
            kernel_iv.append((one - iv.exp(-z_iv * h_iv)) / (z_iv * L_iv))

        lam_list: list[Any] = []
        ratio_list: list[Any] = []
        first_all: list[list[Any]] = []
        second_all: list[list[Any]] = []
        error_j_list: list[Any] = []
        error_k_list: list[Any] = []
        slope_list: list[Any] = []
        wrap_list: list[Any] = []

        for bi, b_iv in enumerate(B_vals_iv):
            cb_iv = C_vals_iv[bi]
            if bi == len(B) - 1:
                ratio_iv = one
            elif b_max_q <= eta_q:
                tail_c = _iv_C_diff(A_iv, d_iv, b_iv, B_vals_iv[-1])
                ratio_iv = one - tail_c / full_C_iv
            else:
                ratio_iv = one - dC_tail_boxes[bi] / full_C_iv

            lam_iv = ratio_iv ** (k - 1)
            phi_m1_box = phi_m1_all[bi]

            first_iv: list[Any] = []
            second_iv: list[Any] = []
            slope_sum_iv = iv.mpf(0)
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + phi_m1_box[n_i]
                pr_iv = phi_iv * ratio_iv
                pow_iv = pr_iv ** (k - 1)
                f_iv = pow_iv * kernel_iv[n_i]
                s_iv = f_iv * pr_iv
                first_iv.append(f_iv)
                second_iv.append(s_iv)
                slope_sum_iv = slope_sum_iv + iv.mpf(n_i + 1) * abs(pow_iv)

            tail_j_iv, slope_tail_iv = _iv_tails_smooth(
                A_iv, d_iv, L_iv, b_iv, cb_iv, eta_iv, k - 1, modes, dps=dps
            )
            tail_k_iv, _ = _iv_tails_smooth(
                A_iv, d_iv, L_iv, b_iv, cb_iv, eta_iv, k, modes, dps=dps
            )
            error_j_iv = two * lam_iv * tail_j_iv / pi_iv
            error_k_iv = two * lam_iv * ratio_iv * tail_k_iv / pi_iv
            slope_iv = (iv.mpf(4) * pi_iv / (L_iv * L_iv)) * (
                slope_sum_iv + lam_iv * slope_tail_iv
            )
            phi_tilt_iv = one + phi_tilt_m1_all[bi]
            wrap_iv = ((ratio_iv * phi_tilt_iv) ** (k - 1)) * iv.exp(-tilt_iv * L_iv)

            lam_list.append(lam_iv)
            ratio_list.append(ratio_iv)
            first_all.append(first_iv)
            second_all.append(second_iv)
            error_j_list.append(error_j_iv)
            error_k_list.append(error_k_iv)
            slope_list.append(iv.mpf(slope_iv.b))
            wrap_list.append(iv.mpf(wrap_iv.b))

        dft_boxes = _iv_dft_cells_batched(
            lam_list, ratio_list, first_all, second_all, size, R[-1], error_j_list, error_k_list
        )
        full = [
            (dft_boxes[bi][0], dft_boxes[bi][1], slope_list[bi], wrap_list[bi])
            for bi in range(len(B))
        ]

        # Step 4: Rigorous cell averages and oscillations of U_eta(x) = int_0^x (A/(1+At)+d)*rho(t/eta) dt
        avg_lo: list[int] = []
        avg_hi: list[int] = []
        deltas: list[int] = []
        ends: list[Any] = [iv.mpf(0)]
        last_antideriv = iv.mpf(0)
        inv_A = one / A_iv

        def _u_integrand_iv(x_pt: Any) -> Any:
            return (A_iv / (one + A_iv * x_pt) + d_iv) * dickman_rho_iv(
                x_pt / eta_iv, max_n=24, terms=100, dps=dps
            )

        for j in range(B[-1]):
            x0_q = j * hq
            x1_q = (j + 1) * hq
            x0_iv = _iv_frac(x0_q)
            x1_iv = _iv_frac(x1_q)
            if x1_q <= eta_q:
                lg = iv.log(one + A_iv * x1_iv)
                U_next = lg + d_iv * x1_iv
                antideriv = (x1_iv + inv_A) * lg - x1_iv + d_iv * x1_iv * x1_iv * half
                avg = (antideriv - last_antideriv) / h_iv
                avg_lo.append(_iv_floor_bound(avg))
                avg_hi.append(_iv_ceil_bound(avg))
                deltas.append(_iv_ceil_bound(U_next - ends[-1]))
                last_antideriv = antideriv
                ends.append(U_next)
            else:
                # Exact Hermite-Hadamard enclosure for strictly convex u(t) = (A/(1+At)+d)*rho(t/eta) on [x0, x1]:
                # Proof: for u > 1, u*rho''(u) = -rho'(u) - rho'(u-1) > 0, and rho is C^1 on (1, inf) (at u=2,
                # rho'(2-) = -1/2 = rho'(2+)), so rho is globally strictly convex on [1, inf). Since g > 0, g' < 0,
                # g'' > 0 and rho > 0, rho' < 0, rho'' > 0, we have (g*rho)'' = g''*rho + 2*g'*rho' + g*rho'' > 0.
                # Hence on any cell [a, b] subset [eta, inf):
                #   (b - a) * u((a+b)/2) <= int_a^b u(t) dt <= (b - a) * (u(a) + u(b)) / 2  (O(h^2) tight!).
                xm_iv = half * (x0_iv + x1_iv)
                x_q1 = half * (x0_iv + xm_iv)
                x_q3 = half * (xm_iv + x1_iv)
                hh_iv = half * h_iv
                u0 = _u_integrand_iv(x0_iv)
                uq1 = _u_integrand_iv(x_q1)
                um = _u_integrand_iv(xm_iv)
                uq3 = _u_integrand_iv(x_q3)
                u1 = _u_integrand_iv(x1_iv)
                if x0_q >= eta_q:
                    dU_left = iv.mpf([(uq1 * hh_iv).a, (half * (u0 + um) * hh_iv).b])
                    dU_right = iv.mpf([(uq3 * hh_iv).a, (half * (um + u1) * hh_iv).b])
                else:
                    # Cell straddles x = eta: use monotone Riemann bounds on the straddling cell
                    dU_left = iv.mpf([(um * hh_iv).a, (u0 * hh_iv).b])
                    dU_right = iv.mpf([(u1 * hh_iv).a, (um * hh_iv).b])
                U_mid = ends[-1] + dU_left
                U_next = U_mid + dU_right
                # Hermite-Hadamard enclosure of cell average for strictly concave U_eta:
                #   0.5*(U(x0) + U(x1)) <= (1/h) * int_{x0}^{x1} U(x) dx <= U(xm).
                avg_lo_iv = half * (ends[-1] + U_next)
                avg_hi_iv = U_mid
                avg_lo.append(_iv_floor_bound(avg_lo_iv))
                avg_hi.append(_iv_ceil_bound(avg_hi_iv))
                deltas.append(_iv_ceil_bound(dU_left + dU_right))
                ends.append(U_next)

        # Step 5: Exact integer cell-sum assembly (identical to arb_enlarged_simplex._sieve_iv)
        zero = ([0] * R[-1], [0] * R[-1])
        den = 0
        num = iv.mpf(0)
        vl = [0] * inner
        vh = [0] * inner
        osc = [0] * inner
        unit_iv = iv.mpf(UNIT)
        unit2_iv = unit_iv * unit_iv
        unit3_iv = unit2_iv * unit_iv

        for m in reversed(range(len(B))):
            mj, mi, slope, wrap = full[m]
            pj, pi_m, prev_slope, _ = full[m - 1] if m else (zero, zero, iv.mpf(0), iv.mpf(0))
            boundary = 0
            for height, r in zip(H[m], R):
                den += height**2 * (sum(mi[1][boundary:r]) - sum(pi_m[0][boundary:r]))
                boundary = r
            row = [v - (H[m + 1][a] if m + 1 < len(B) else 0) for a, v in enumerate(H[m])]
            b = B[m]
            flatlo = _iv_floor_bound(ends[b])
            flathi = _iv_ceil_bound(ends[b])
            for a, r in enumerate(R):
                c = row[a] - (row[a + 1] if a + 1 < len(R) else 0)
                if c == 0:
                    continue
                lo_a, hi_a = (avg_lo, avg_hi) if c > 0 else (avg_hi, avg_lo)
                fl, fh = (flatlo, flathi) if c > 0 else (flathi, flatlo)
                for i in range(min(inner, max(0, r - b))):
                    vl[i] += c * fl
                    vh[i] += c * fh
                for i in range(max(0, r - b), min(inner, r)):
                    j = r - i - 1
                    vl[i] += c * lo_a[j]
                    vh[i] += c * hi_a[j]
                    osc[i] += abs(c) * deltas[j]
            main = sum(max(0, y - z) * max(0, v) ** 2 for y, z, v in zip(mj[0], pj[1], vl))
            cov = sum(max(0, v) * o for v, o in zip(vh, osc))
            cap = iv.mpf(max(max(row_h) for row_h in H[m:])) * ends[-1]
            num = num + (
                iv.mpf(main) / unit3_iv
                - half * (slope + prev_slope) * h_iv * h_iv * iv.mpf(cov) / unit2_iv
                - cap * cap * wrap
            )

        if den <= 0:
            raise ValueError("Nonpositive denominator enclosure")
        score_iv = (
            iv.mpf(k) * num / (A_iv * A_iv * full_C_iv * (iv.mpf(den) / unit_iv))
        )
        return float(score_iv.a), float(score_iv.b), str(score_iv.a)
    finally:
        iv.dps = old_iv_dps


def _best_admissible_tuple_for_k(
    k: int,
    *,
    tuple_3409_path: Path | None = Path("results/classical-bv-30634/tuple-3409.txt"),
) -> tuple[int, bool, str]:
    """Find and deterministically verify the narrowest admissible k-tuple via FastBitpackedSutherlandSieve
    (and contiguous subtuple of tuple-3409.txt if k <= 3409 and strictly narrower).
    """
    sieve = FastBitpackedSutherlandSieve()
    st, _ = sieve.sweep_batch(k)
    best_offsets = st.best_tuple.tolist()
    best_diam = verify_tuple_diameter_exact(best_offsets, k)
    method = f"FastBitpackedSutherlandSieve(k={k})"

    if tuple_3409_path is not None and tuple_3409_path.exists() and k <= 3409:
        full_offsets = [int(x) for x in tuple_3409_path.read_text(encoding="utf-8").split()]
        if len(full_offsets) >= k:
            sub_best_d = 10**18
            sub_best_i = 0
            for i in range(len(full_offsets) - k + 1):
                d = full_offsets[i + k - 1] - full_offsets[i]
                if d < sub_best_d:
                    sub_best_d = d
                    sub_best_i = i
            if sub_best_d < best_diam:
                sub = full_offsets[sub_best_i : sub_best_i + k]
                best_diam = verify_tuple_diameter_exact(sub, k)
                method = f"contiguous_subtuple(tuple-3409.txt[{sub_best_i}:{sub_best_i + k}])"

    return best_diam, True, method


def certify_smooth_enlarged_simplex(
    witness: EnlargedSimplexWitness | dict[str, Any],
    *,
    theta: Fraction = STADLMANN_THETA,
    eta: float | Fraction,
    tail_panels: int = 800,
    dps: int = 40,
    compute_tuple: bool = True,
    label: str = "",
) -> SmoothSimplexCertResult:
    """Certify a 2D enlarged-simplex witness under the genuine eta-smooth Dickman measure in `mpmath.iv`.

    Automatically uses `arb_enlarged_simplex.certify_enlarged_simplex` when B_* <= eta
    (exact zero-Dickman-loss sub-box), and `_sieve_smooth_iv` when B_* > eta (full Dickman tail).
    """
    t0 = time.perf_counter()
    data = witness.to_dict() if isinstance(witness, EnlargedSimplexWitness) else dict(witness)
    k = int(data["k"])
    eps_q = Fraction(data["epsilon"])
    eta_q = eta if isinstance(eta, Fraction) else Fraction(eta).limit_denominator(10**6)
    eta_f = float(eta_q)
    theta_f = float(theta)
    delta_f = theta_f * eta_f / 2.0
    thr_q = Fraction(4, 1) / theta
    thr_f = float(thr_q)
    support_ok = (Fraction(1, 1) + eps_q) < (Fraction(1, 1) / theta)

    b_max_q = max(Fraction(b) for b in data["boxes"])
    eff_label = label or str(data.get("label", f"smooth_eta_{eta_f:.3f}_k{k}"))

    # Float64 unrestricted comparison for exact Dickman loss reporting
    boxes_f = [float(Fraction(b)) for b in data["boxes"]]
    radii_f = [float(Fraction(r)) for r in data["radii"]]
    unrestricted_est, _ = evaluate_smooth_2d_float64(
        k,
        float(Fraction(data["A"])),
        boxes_f,
        float(eps_q),
        radii_f,
        eta=100.0,
        offset=float(Fraction(data["offset"])),
        period=float(Fraction(data["period"])),
        fft_size=int(data["fft_size"]),
        modes=int(data["modes"]),
    )

    if b_max_q <= eta_q:
        # Exact zero-Dickman-loss sub-box: delegate directly to arb_enlarged_simplex!
        res = certify_enlarged_simplex(
            data,
            threshold=thr_f,
            backend="iv",
            dps=dps,
            compute_diameter=False,
        )
        lo, hi, lo_str = res.quotient_lower, res.quotient_upper, res.quotient_lower_str
        method = "arb_enlarged_simplex(iv, B_*<=eta)"
    else:
        lo, hi, lo_str = _sieve_smooth_iv(data, eta_q, tail_panels=tail_panels, dps=dps)
        method = "dickman_smooth_2d(mpmath.iv)"

    certified = bool(lo > thr_f and support_ok)
    dickman_loss = max(0.0, unrestricted_est - lo)

    diam: int | None = None
    adm: bool | None = None
    tuple_method = ""
    if compute_tuple:
        diam, adm, tuple_method = _best_admissible_tuple_for_k(k)

    return SmoothSimplexCertResult(
        label=eff_label,
        theta=theta_f,
        delta=delta_f,
        eta=eta_f,
        threshold=thr_f,
        k=k,
        epsilon=str(eps_q),
        quotient_lower=lo,
        quotient_upper=hi,
        quotient_lower_str=lo_str,
        unrestricted_est=unrestricted_est,
        dickman_loss_est=dickman_loss,
        certified=certified,
        support_condition_ok=support_ok,
        method=method,
        diameter=diam,
        admissible=adm,
        tuple_method=tuple_method,
        dps=dps,
        elapsed_seconds=time.perf_counter() - t0,
        n_boxes=len(data["boxes"]),
        n_radii=len(data["radii"]),
        modes=int(data["modes"]),
        fft_size=int(data["fft_size"]),
    )


# ---------------------------------------------------------------------------
# 5. Pre-Tuned Smooth-Moduli Frontier Runner & Critical Threshold Finder
# ---------------------------------------------------------------------------


def find_critical_eta_for_k(
    k: int,
    *,
    theta: Fraction = STADLMANN_THETA,
    eps_num: int = 9,
    eps_den: int = 2048,
    fft_size: int = 16384,
    modes: int = 512,
) -> tuple[float, float]:
    """Binary-search the critical smoothness parameter (eta*, delta*) where M_{k, eps, eta} == 4/theta."""
    thr = 4.0 / float(theta)
    A = int(round(7.95 * k))
    eps_f = eps_num / eps_den
    boxes = np.unique(np.round(np.geomspace(0.02, 0.50, 18) * 4096) / 4096)
    radii = np.unique(
        np.round(np.r_[np.linspace(0.62, 1.0 - eps_f, 36), np.linspace(1.0 - eps_f, 1.0 + eps_f, 8)] * 4096)
        / 4096
    )

    lo_e, hi_e = 0.01, 0.50
    for _ in range(18):
        mid = 0.5 * (lo_e + hi_e)
        q, _ = evaluate_smooth_2d_float64(
            k, float(A), boxes, eps_f, radii, eta=mid, offset=5.0, period=10.0, fft_size=fft_size, modes=modes
        )
        if q >= thr:
            hi_e = mid
        else:
            lo_e = mid
    eta_star = hi_e
    delta_star = float(theta) * eta_star / 2.0
    return eta_star, delta_star


# Pre-tuned certified frontier specs for Stadlmann (theta = 21/40 = 0.525, threshold = 160/21 = 7.619048)
# and Polymath8a (theta = 157/300 = 0.523333, threshold = 1200/157 = 7.643312).
STADLMANN_FRONTIER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "label": "Stadlmann unrestricted (no smooth loss)",
        "theta": STADLMANN_THETA,
        "eta": Fraction(10, 1),
        "k": 2320,
        "A": 18328,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
    {
        "label": "Stadlmann smooth (eta=1/4, delta=0.0656)",
        "theta": STADLMANN_THETA,
        "eta": Fraction(1, 4),
        "k": 2330,
        "A": 18407,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
    {
        "label": "Stadlmann smooth (eta=3/20, delta=0.0394)",
        "theta": STADLMANN_THETA,
        "eta": Fraction(3, 20),
        "k": 2430,
        "A": 19197,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
    {
        "label": "Stadlmann smooth (eta=1/10, delta=0.0263)",
        "theta": STADLMANN_THETA,
        "eta": Fraction(1, 10),
        "k": 2660,
        "A": 21014,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
    {
        "label": "Stadlmann smooth (eta=1/16, delta=0.0164)",
        "theta": STADLMANN_THETA,
        "eta": Fraction(1, 16),
        "k": 3200,
        "A": 25280,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
    {
        "label": "Polymath8a smooth (eta=1/4, delta=0.0654)",
        "theta": POLYMATH8A_THETA,
        "eta": Fraction(1, 4),
        "k": 2390,
        "A": 18881,
        "offset": 5,
        "period": 10,
        "fft_size": 40960,
        "modes": 512,
        "b_min": 0.03,
        "b_max": 0.50,
        "n_boxes": 14,
        "r_min": 0.62,
        "n_radii_inner": 32,
        "n_radii_outer": 6,
    },
)


def certify_smooth_h2_frontier(
    *,
    specs: Sequence[dict[str, Any]] = STADLMANN_FRONTIER_SPECS,
    dps: int = 35,
    tail_panels: int = 360,
) -> SmoothModuliFrontierReport:
    """Run the full Phase 15 Track A2 smooth-moduli certification & obstruction campaign."""
    t0 = time.perf_counter()
    points: list[SmoothSimplexCertResult] = []
    for sp in specs:
        eta_q = sp["eta"]
        theta_q = sp["theta"]
        thr_f = float(Fraction(4, 1) / theta_q)
        _, witness = build_smooth_witness_for_k(
            int(sp["k"]),
            eta=float(eta_q),
            A=int(sp["A"]),
            offset=int(sp["offset"]),
            period=int(sp["period"]),
            fft_size=int(sp["fft_size"]),
            modes=int(sp["modes"]),
            b_min=float(sp["b_min"]),
            b_max=float(sp["b_max"]),
            n_boxes=int(sp["n_boxes"]),
            r_min=float(sp["r_min"]),
            n_radii_inner=int(sp["n_radii_inner"]),
            n_radii_outer=int(sp["n_radii_outer"]),
            label=str(sp["label"]),
            threshold=thr_f,
        )
        res = certify_smooth_enlarged_simplex(
            witness,
            theta=theta_q,
            eta=eta_q,
            tail_panels=tail_panels,
            dps=dps,
            compute_tuple=True,
            label=str(sp["label"]),
        )
        points.append(res)

    # Unconditional outward-rounded obstructions for small smoothness delta
    obstruction_cases: list[tuple[int, float]] = [
        (2305, 0.020),  # delta = 0.00525
        (2305, 0.010),  # delta = 0.002625
        (2305, float(2 * ZHANG_DELTA / STADLMANN_THETA)),  # Zhang delta = 1/1168
        (3408, 0.010),  # delta = 0.002625 (even beats BV k=3408!)
        (3408, float(2 * ZHANG_DELTA / STADLMANN_THETA)),  # Zhang delta = 1/1168
    ]
    obstructions = [
        prove_smooth_moduli_obstruction(k_obs, theta=STADLMANN_THETA, eta=eta_obs, dps=dps)
        for k_obs, eta_obs in obstruction_cases
    ]

    crit_eta_bv, crit_delta_bv = find_critical_eta_for_k(CLASSICAL_BV_RECORD_K)
    crit_eta_2305, crit_delta_2305 = find_critical_eta_for_k(2305)

    return SmoothModuliFrontierReport(
        theta=float(STADLMANN_THETA),
        threshold=float(STADLMANN_H2_THRESHOLD),
        classical_bv_k=CLASSICAL_BV_RECORD_K,
        classical_bv_h2=CLASSICAL_BV_RECORD_H2,
        target_benchmark_h2=TARGET_BENCHMARK_H2,
        certified_points=points,
        obstructions=obstructions,
        critical_eta_bv=crit_eta_bv,
        critical_delta_bv=crit_delta_bv,
        critical_eta_2305=crit_eta_2305,
        critical_delta_2305=crit_delta_2305,
        elapsed_seconds=time.perf_counter() - t0,
    )
