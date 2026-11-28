"""Phase 7: Cubic-Taylor outward-rounded mpmath.iv certifier and generalized separable product sieve.

Provides two 100% rigorous outward-rounded interval-arithmetic (mpmath.iv) certifiers:
1. `certify_single_pole_cubic_iv`:
   Upgrades the O(1/N^2) linear secant bound in `interval_certifier.py` to an O(1/N^4)
   cubic Taylor + Lagrange remainder upper bound on exp(theta*t) over each subinterval
   [t_j, t_{j+1}], integrating I_p = int_0^h s^p / (u_0 + A*s)^2 ds (p = 0..4) in exact
   closed form using only elementary operations and log.
2. `MultiPoleSeparableSieve` & `certify_generalized_separable_iv`:
   Generalizes Maynard's single-pole separable ansatz g(t) = 1 / (1 + A*t) to the
   four-parameter family
       g(t) = exp(-B*t) / (1 + A*t)^beta   on [0, T]  (A > 0, B >= 0, beta > 0, 0 < T < 1),
   certifying M_k(F) > threshold in outward-rounded mpmath.iv via exact closed-form
   integration of (1 + A*t)^{-alpha} and t*(1 + A*t)^{-alpha} combined with provable
   convexity upper bounds (linear secant) and lower bounds (midpoint tangent) on exp(c*t).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np
from mpmath import iv
from scipy.optimize import minimize

from hl1_harness.interval_certifier import IntervalCertResult, _exact_to_iv


def _iv_endpoint_str(x_iv: Any, *, upper: bool = False, digits: int = 16) -> str:
    """Format the lower (.a) or upper (.b) endpoint of an mpmath.iv interval as a clean decimal string."""
    raw = x_iv._mpi_[1 if upper else 0]
    return mpmath.nstr(mpmath.mpf(raw), digits)


# ---------------------------------------------------------------------------
# 1. Single-Pole O(1/N^4) Cubic-Taylor Outward-Rounded Interval Certifier
# ---------------------------------------------------------------------------


def certify_single_pole_cubic_iv(
    k: int,
    A: Fraction | str | float,
    T: Fraction | str | float,
    theta: Fraction | str | float,
    threshold: float,
    *,
    n_subintervals: int = 512,
    dps: int = 60,
) -> IntervalCertResult:
    """Rigorously certify M_k(F) > threshold using an O(1/N^4) cubic Taylor + Lagrange bound.

    For s = t - t_j in [0, h] and theta > 0, Taylor's theorem with Lagrange remainder gives:
        exp(theta*(t_j + s)) <= exp(theta*t_j) * (
            1 + theta*s + (theta^2/2)*s^2 + (theta^3/6)*s^3 + (theta^4*exp(theta*h)/24)*s^4
        ).
    Each weighted moment I_p = int_0^h s^p / (u_0 + A*s)^2 ds (p = 0, 1, 2, 3, 4) is
    evaluated in exact closed form via u = u_0 + A*s in outward-rounded mpmath.iv.
    """
    if k < 2:
        raise ValueError("k must be >= 2.")
    if n_subintervals < 4:
        raise ValueError("n_subintervals must be >= 4.")
    if dps < 25:
        raise ValueError("dps must be >= 25.")

    A_frac = A if isinstance(A, Fraction) else Fraction(str(A))
    T_frac = T if isinstance(T, Fraction) else Fraction(str(T))
    th_frac = theta if isinstance(theta, Fraction) else Fraction(str(theta))

    if A_frac <= 0 or T_frac <= 0 or T_frac >= 1 or th_frac <= 0:
        raise ValueError("Require A > 0, 0 < T < 1, and theta > 0.")

    old_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _exact_to_iv(A_frac)
        T_iv = _exact_to_iv(T_frac)
        th_iv = _exact_to_iv(th_frac)
        one = iv.mpf(1)
        two = iv.mpf(2)
        three = iv.mpf(3)
        four = iv.mpf(4)
        six = iv.mpf(6)
        twenty_four = iv.mpf(24)

        # Exact closed-form gamma_1 = log(1 + A*T) / A and gamma_2 = T / (1 + A*T).
        one_plus_AT = one + A_iv * T_iv
        gamma1_iv = iv.log(one_plus_AT) / A_iv
        gamma2_iv = T_iv / one_plus_AT
        base_iv = iv.mpf(k) * (gamma1_iv ** 2) / gamma2_iv

        N = n_subintervals
        N_iv = iv.mpf(N)
        h_iv = T_iv / N_iv
        d_iv = A_iv * h_iv
        d2_iv = d_iv * d_iv
        d3_iv = d2_iv * d_iv
        half_d2 = d2_iv / two
        third_d3 = d3_iv / three

        # Precompute loop-invariant powers of A^{-1} and cubic Taylor + Lagrange coefficients.
        inv_A = one / A_iv
        inv_A2 = inv_A * inv_A
        inv_A3 = inv_A2 * inv_A
        inv_A4 = inv_A3 * inv_A
        inv_A5 = inv_A4 * inv_A

        th2 = th_iv * th_iv
        th3 = th2 * th_iv
        th4 = th3 * th_iv
        c1 = th_iv * inv_A2
        c2 = (th2 / two) * inv_A3
        c3 = (th3 / six) * inv_A4
        c4 = (th4 * iv.exp(th_iv * h_iv) / twenty_four) * inv_A5

        int_iv = iv.mpf(0)
        for j in range(N):
            t_j = h_iv * iv.mpf(j)
            u0 = one + A_iv * t_j
            u1 = u0 + d_iv
            e_j = iv.exp(th_iv * t_j)

            # Exact closed-form J_p = int_{u0}^{u1} (u - u0)^p / u^2 du, with I_p = J_p / A^{p+1}:
            #   J_0 = d / (u0 * u1)
            #   J_1 = L - d / u1
            #   J_2 = d - 2*u0*L + u0*d / u1
            #   J_3 = d^2/2 - 2*u0*d + 3*u0^2*L - u0^2*d / u1
            #   J_4 = d^3/3 - u0*d^2 + 3*u0^2*d - 4*u0^3*L + u0^3*d / u1
            L = iv.log(u1 / u0)
            d_over_u1 = d_iv / u1
            u0_2 = u0 * u0
            u0_3 = u0_2 * u0

            i0 = h_iv / (u0 * u1)
            j1 = L - d_over_u1
            j2 = d_iv - two * u0 * L + u0 * d_over_u1
            j3 = half_d2 - two * u0 * d_iv + three * u0_2 * L - u0_2 * d_over_u1
            j4 = third_d3 - u0 * d2_iv + three * u0_2 * d_iv - four * u0_3 * L + u0_3 * d_over_u1

            sub_upper = e_j * (i0 + c1 * j1 + c2 * j2 + c3 * j3 + c4 * j4)
            int_iv = int_iv + sub_upper

        mgf_iv = int_iv / gamma2_iv
        log_tail_iv = -th_iv * (one - T_iv) + iv.mpf(k - 1) * iv.log(mgf_iv)
        tail_iv = iv.exp(log_tail_iv)

        one_minus_tail_iv = one - tail_iv
        mk_iv = base_iv * one_minus_tail_iv

        mk_lo_mpf = mk_iv.a
        tail_hi_mpf = tail_iv.b
        gamma1_lo_mpf = gamma1_iv.a
        gamma2_hi_mpf = gamma2_iv.b
        base_lo_mpf = base_iv.a
        mgf_hi_mpf = mgf_iv.b

        thresh_iv = _exact_to_iv(Fraction(str(threshold)))
        certified = bool(mk_lo_mpf > thresh_iv.b)
        mk_lo_float = float(mk_lo_mpf)

        diags = [
            f"Outward-rounded iv cubic-Taylor+Lagrange O(1/N^4) (dps={dps}, N={N}):",
            f"base_lo = {_iv_endpoint_str(base_iv, upper=False, digits=14)}, "
            f"tail_hi = {_iv_endpoint_str(tail_iv, upper=True, digits=10)}",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {threshold}).",
        ]

        return IntervalCertResult(
            k=k,
            A_str=str(A_frac),
            T_str=str(T_frac),
            theta_str=str(th_frac),
            n_subintervals=N,
            dps=dps,
            threshold=threshold,
            gamma1_lo=_iv_endpoint_str(gamma1_iv, upper=False, digits=16),
            gamma2_hi=_iv_endpoint_str(gamma2_iv, upper=True, digits=16),
            base_lo=_iv_endpoint_str(base_iv, upper=False, digits=16),
            mgf_hi=_iv_endpoint_str(mgf_iv, upper=True, digits=16),
            tail_hi=_iv_endpoint_str(tail_iv, upper=True, digits=16),
            M_k_lower_bound=mk_lo_float,
            M_k_lower_bound_str=_iv_endpoint_str(mk_iv, upper=False, digits=16),
            certified_above_threshold=certified,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 2. Generalized Separable Product Sieve: g(t) = exp(-B*t) / (1 + A*t)^beta
# ---------------------------------------------------------------------------


@dataclass
class GeneralizedIntervalCertResult:
    k: int
    A_str: str
    B_str: str
    beta_str: str
    T_str: str
    theta_str: str
    n_subintervals: int
    dps: int
    threshold: float
    gamma1_lo: str
    gamma2_lo: str
    gamma2_hi: str
    base_lo: str
    mgf_hi: str
    tail_hi: str
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_above_threshold: bool
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _power_integral_iv(
    alpha_frac: Fraction,
    alpha_iv: Any,
    A_iv: Any,
    u0: Any,
    u1: Any,
) -> Any:
    """Exact closed-form int_{t0}^{t1} (1 + A*t)^{-alpha} dt in outward-rounded mpmath.iv."""
    if alpha_frac == 1:
        return iv.log(u1 / u0) / A_iv
    one_minus_a = iv.mpf(1) - alpha_iv
    # Use iv.exp(one_minus_a * iv.log(u)) for arbitrary real exponents in mpmath.iv.
    p0 = iv.exp(one_minus_a * iv.log(u0))
    p1 = iv.exp(one_minus_a * iv.log(u1))
    return (p1 - p0) / (A_iv * one_minus_a)


def _t_power_integral_iv(
    alpha_frac: Fraction,
    alpha_iv: Any,
    A_iv: Any,
    u0: Any,
    u1: Any,
    p_alpha: Any,
) -> Any:
    """Exact closed-form int_{t0}^{t1} t * (1 + A*t)^{-alpha} dt = (P(alpha - 1) - P(alpha)) / A."""
    alpha_m1_frac = alpha_frac - 1
    alpha_m1_iv = alpha_iv - iv.mpf(1)
    p_alpha_m1 = _power_integral_iv(alpha_m1_frac, alpha_m1_iv, A_iv, u0, u1)
    return (p_alpha_m1 - p_alpha) / A_iv


def certify_generalized_separable_iv(
    k: int,
    A: Fraction | str | float,
    B: Fraction | str | float,
    beta: Fraction | str | float,
    T: Fraction | str | float,
    theta: Fraction | str | float,
    threshold: float,
    *,
    n_subintervals: int = 2048,
    dps: int = 50,
) -> GeneralizedIntervalCertResult:
    """100% rigorous outward-rounded mpmath.iv certifier for g(t) = exp(-B*t) / (1 + A*t)^beta.

    For any real c and alpha > 0, on each uniform subinterval [t_j, t_{j+1}] of length h = T/N:
      - exp(c*t) is convex, so:
          * Lower bound (midpoint tangent): exp(c*t) >= exp(c*t_m) * (1 + c*(t - t_m))
          * Upper bound (linear secant):    exp(c*t) <= exp(c*t_j) + ((exp(c*t_{j+1}) - exp(c*t_j))/h)*(t - t_j)
      - Both (1 + A*t)^{-alpha} and t*(1 + A*t)^{-alpha} are integrated in EXACT closed form.
    This yields O(1/N^2) two-sided provable enclosures on gamma_1, gamma_2, and int_0^T exp(theta*t)*g(t)^2 dt,
    with zero boundary-layer error near t = 0 regardless of how large A is.
    """
    if k < 2:
        raise ValueError("k must be >= 2.")
    if n_subintervals < 16:
        raise ValueError("n_subintervals must be >= 16.")
    if dps < 25:
        raise ValueError("dps must be >= 25.")

    A_frac = A if isinstance(A, Fraction) else Fraction(str(A))
    B_frac = B if isinstance(B, Fraction) else Fraction(str(B))
    beta_frac = beta if isinstance(beta, Fraction) else Fraction(str(beta))
    T_frac = T if isinstance(T, Fraction) else Fraction(str(T))
    th_frac = theta if isinstance(theta, Fraction) else Fraction(str(theta))

    if A_frac <= 0 or B_frac < 0 or beta_frac <= 0 or T_frac <= 0 or T_frac >= 1 or th_frac <= 0:
        raise ValueError("Require A > 0, B >= 0, beta > 0, 0 < T < 1, and theta > 0.")

    old_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _exact_to_iv(A_frac)
        B_iv = _exact_to_iv(B_frac)
        beta_iv = _exact_to_iv(beta_frac)
        two_beta_frac = 2 * beta_frac
        two_beta_iv = iv.mpf(2) * beta_iv
        T_iv = _exact_to_iv(T_frac)
        th_iv = _exact_to_iv(th_frac)

        one = iv.mpf(1)
        half = iv.mpf(1) / iv.mpf(2)
        N = n_subintervals
        N_iv = iv.mpf(N)
        h_iv = T_iv / N_iv
        d_iv = A_iv * h_iv

        c_g1 = -B_iv
        c_g2 = -iv.mpf(2) * B_iv
        c_num = th_iv - iv.mpf(2) * B_iv
        b_is_zero = (B_frac == 0)

        gamma1_lo_sum = iv.mpf(0)
        gamma2_lo_sum = iv.mpf(0)
        gamma2_hi_sum = iv.mpf(0)
        num_hi_sum = iv.mpf(0)

        if b_is_zero:
            # When B == 0, gamma_1 and gamma_2 are exact closed-form integrals over [0, T].
            u_end = one + A_iv * T_iv
            gamma1_exact = _power_integral_iv(beta_frac, beta_iv, A_iv, one, u_end)
            gamma2_exact = _power_integral_iv(two_beta_frac, two_beta_iv, A_iv, one, u_end)
            gamma1_lo_sum = gamma1_exact
            gamma2_lo_sum = gamma2_exact
            gamma2_hi_sum = gamma2_exact

        for j in range(N):
            t0 = h_iv * iv.mpf(j)
            t1 = (h_iv * iv.mpf(j + 1)) if j + 1 < N else T_iv
            tm = t0 + half * h_iv
            u0 = one + A_iv * t0
            u1 = u0 + d_iv

            p2b = _power_integral_iv(two_beta_frac, two_beta_iv, A_iv, u0, u1)
            q2b = _t_power_integral_iv(two_beta_frac, two_beta_iv, A_iv, u0, u1, p2b)

            if not b_is_zero:
                # 1. Lower bound on gamma_1 via midpoint tangent of exp(-B*t).
                pb = _power_integral_iv(beta_frac, beta_iv, A_iv, u0, u1)
                qb = _t_power_integral_iv(beta_frac, beta_iv, A_iv, u0, u1, pb)
                e_g1_m = iv.exp(c_g1 * tm)
                gamma1_lo_sum = gamma1_lo_sum + e_g1_m * (pb + c_g1 * (qb - tm * pb))

                # 2. Lower & upper bounds on gamma_2 via midpoint tangent & linear secant of exp(-2B*t).
                e_g2_m = iv.exp(c_g2 * tm)
                gamma2_lo_sum = gamma2_lo_sum + e_g2_m * (p2b + c_g2 * (q2b - tm * p2b))

                e_g2_0 = iv.exp(c_g2 * t0)
                e_g2_1 = iv.exp(c_g2 * t1)
                slope_g2 = (e_g2_1 - e_g2_0) / h_iv
                gamma2_hi_sum = gamma2_hi_sum + e_g2_0 * p2b + slope_g2 * (q2b - t0 * p2b)

            # 3. Upper bound on int exp((theta - 2B)*t) * (1 + A*t)^{-2*beta} dt via linear secant.
            e_num_0 = iv.exp(c_num * t0)
            e_num_1 = iv.exp(c_num * t1)
            slope_num = (e_num_1 - e_num_0) / h_iv
            num_hi_sum = num_hi_sum + e_num_0 * p2b + slope_num * (q2b - t0 * p2b)

        gamma1_lo_mpf = gamma1_lo_sum.a
        gamma2_lo_mpf = gamma2_lo_sum.a
        gamma2_hi_mpf = gamma2_hi_sum.b
        num_hi_mpf = num_hi_sum.b

        if gamma1_lo_mpf <= 0 or gamma2_lo_mpf <= 0 or gamma2_hi_mpf <= 0 or num_hi_mpf <= 0:
            return GeneralizedIntervalCertResult(
                k=k,
                A_str=str(A_frac),
                B_str=str(B_frac),
                beta_str=str(beta_frac),
                T_str=str(T_frac),
                theta_str=str(th_frac),
                n_subintervals=N,
                dps=dps,
                threshold=threshold,
                gamma1_lo=mpmath.nstr(gamma1_lo_mpf, 16),
                gamma2_lo=mpmath.nstr(gamma2_lo_mpf, 16),
                gamma2_hi=mpmath.nstr(gamma2_hi_mpf, 16),
                base_lo="0",
                mgf_hi="inf",
                tail_hi="1",
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                diagnostics=["Non-positive enclosure endpoint; increase n_subintervals or dps."],
            )

        # Combine provable endpoints outward-rounded:
        gamma1_lo_iv = iv.mpf(gamma1_lo_mpf)
        gamma2_lo_iv = iv.mpf(gamma2_lo_mpf)
        gamma2_hi_iv = iv.mpf(gamma2_hi_mpf)
        num_hi_iv = iv.mpf(num_hi_mpf)

        base_lo_iv = iv.mpf(k) * (gamma1_lo_iv ** 2) / gamma2_hi_iv
        mgf_hi_iv = num_hi_iv / gamma2_lo_iv
        log_tail_iv = -th_iv * (one - T_iv) + iv.mpf(k - 1) * iv.log(iv.mpf(mgf_hi_iv.b))
        tail_hi_iv = iv.exp(log_tail_iv)

        mk_lo_iv = iv.mpf(base_lo_iv.a) * (one - iv.mpf(tail_hi_iv.b))

        mk_lo_mpf = mk_lo_iv.a
        base_lo_mpf = base_lo_iv.a
        mgf_hi_mpf = mgf_hi_iv.b
        tail_hi_mpf = tail_hi_iv.b

        thresh_iv = _exact_to_iv(Fraction(str(threshold)))
        certified = bool(mk_lo_mpf > thresh_iv.b)
        mk_lo_float = float(mk_lo_mpf)

        diags = [
            f"Generalized separable iv (dps={dps}, N={N}, B={B_frac}, beta={beta_frac}):",
            f"base_lo = {_iv_endpoint_str(base_lo_iv, upper=False, digits=14)}, "
            f"tail_hi = {_iv_endpoint_str(tail_hi_iv, upper=True, digits=10)}",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_lo_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {threshold}).",
        ]

        return GeneralizedIntervalCertResult(
            k=k,
            A_str=str(A_frac),
            B_str=str(B_frac),
            beta_str=str(beta_frac),
            T_str=str(T_frac),
            theta_str=str(th_frac),
            n_subintervals=N,
            dps=dps,
            threshold=threshold,
            gamma1_lo=_iv_endpoint_str(gamma1_lo_sum, upper=False, digits=16),
            gamma2_lo=_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=16),
            gamma2_hi=_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=16),
            base_lo=_iv_endpoint_str(base_lo_iv, upper=False, digits=16),
            mgf_hi=_iv_endpoint_str(mgf_hi_iv, upper=True, digits=16),
            tail_hi=_iv_endpoint_str(tail_hi_iv, upper=True, digits=16),
            M_k_lower_bound=mk_lo_float,
            M_k_lower_bound_str=_iv_endpoint_str(mk_lo_iv, upper=False, digits=16),
            certified_above_threshold=certified,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 3. Fast Float64 Optimizer + MultiPoleSeparableSieve Class
# ---------------------------------------------------------------------------


@dataclass
class GeneralizedSearchResult:
    threshold: float
    k_upper: int
    best_certified_k: int
    improved_over_k_upper: bool
    cert_result: GeneralizedIntervalCertResult
    tried_k_history: list[tuple[int, float, bool]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cert_result"] = self.cert_result.to_dict()
        return d


def _log_weighted_sum_exp(z: np.ndarray, w: np.ndarray) -> float:
    """Numerically stable log(sum_i w_i * exp(z_i)) for positive weights w."""
    m = float(np.max(z))
    if not math.isfinite(m):
        return float("nan")
    s = float(np.sum(w * np.exp(z - m)))
    if s <= 0.0 or not math.isfinite(s):
        return float("nan")
    return m + math.log(s)


def _format_decimal_param(val: float, sig_figs: int = 10) -> str:
    """Format a positive float cleanly as a decimal string suitable for Fraction(str)."""
    if val == 0.0:
        return "0"
    return f"{val:.{sig_figs}g}"


class MultiPoleSeparableSieve:
    """Generalized separable product sieve g(t) = exp(-B*t) / (1 + A*t)^beta on [0, T].

    Combines fast float64 log-substituted Gauss-Legendre Chernoff evaluation and
    Nelder-Mead optimization over (alpha, B, beta, T, theta) with 100% rigorous
    outward-rounded mpmath.iv certification.
    """

    def __init__(self, quad_nodes: int = 64):
        if quad_nodes < 16:
            raise ValueError("quad_nodes must be >= 16.")
        self.quad_nodes = quad_nodes
        nodes, weights = np.polynomial.legendre.leggauss(quad_nodes)
        self._gl_u01 = 0.5 * (nodes + 1.0)
        self._gl_w01 = 0.5 * weights

    def evaluate_chernoff_float64(
        self,
        k: int,
        alpha: float,
        B: float,
        beta: float,
        T: float,
        theta: float,
    ) -> float:
        """Fast float64 log-substituted Gauss-Legendre Chernoff lower bound estimate."""
        if (
            alpha <= 0.2
            or alpha > 40.0
            or B < 0.0
            or beta <= 0.05
            or beta > 5.0
            or T <= 1e-12
            or T >= 0.999
            or theta <= 1e-9
        ):
            return 0.0

        A = math.expm1(alpha) / T
        if A <= 0.0 or not math.isfinite(A):
            return 0.0

        us = alpha * self._gl_u01
        ws = alpha * self._gl_w01
        ts = np.expm1(us) / A

        log_A = math.log(A)
        log_g1 = -log_A + _log_weighted_sum_exp(-B * ts + (1.0 - beta) * us, ws)
        log_g2 = -log_A + _log_weighted_sum_exp(-2.0 * B * ts + (1.0 - 2.0 * beta) * us, ws)
        log_num = -log_A + _log_weighted_sum_exp((theta - 2.0 * B) * ts + (1.0 - 2.0 * beta) * us, ws)

        if not (math.isfinite(log_g1) and math.isfinite(log_g2) and math.isfinite(log_num)):
            return 0.0

        log_mgf = log_num - log_g2
        log_tail = -theta * (1.0 - T) + (k - 1) * log_mgf
        if log_tail >= 0.0:
            return 0.0

        log_base = math.log(k) + 2.0 * log_g1 - log_g2
        if log_base > 100.0:
            return 0.0
        tail = math.exp(log_tail)
        return math.exp(log_base) * max(0.0, 1.0 - tail)

    def optimize_single_pole_params(self, k: int) -> tuple[float, float, float, float]:
        """Fast Nelder-Mead search for optimal single-pole (A, T, theta) and float64 M_k estimate."""
        log_k = math.log(k)
        # Asymptotic Maynard starting point: alpha ~ log(k) + log(log(k)) - 1.5, T ~ 0.12
        best_val = -1.0
        best_x = (max(2.0, log_k), 0.15, 10.0)

        for a_off in (-1.5, -0.5, 0.5, 1.5, 2.5):
            alpha0 = max(1.5, log_k + a_off)
            ea = math.exp(alpha0)
            c_mu = (ea / ((ea - 1.0) ** 2)) * (alpha0 - 1.0 + 1.0 / ea)
            T_max = 1.0 / (1.0 + (k - 1) * c_mu)
            for frac in (0.65, 0.80, 0.90):
                T0 = min(0.6, max(1e-6, T_max * frac))
                for th0 in (4.0, 12.0, 30.0, 80.0):
                    val = self.evaluate_chernoff_float64(k, alpha0, 0.0, 1.0, T0, th0)
                    if val > best_val:
                        best_val = val
                        best_x = (alpha0, T0, th0)

        def neg_obj(x: np.ndarray) -> float:
            alpha_v, log_T, log_th = float(x[0]), float(x[1]), float(x[2])
            if log_T > -1e-4 or log_T < -25.0 or log_th < -10.0 or log_th > 12.0:
                return 0.0
            val = self.evaluate_chernoff_float64(
                k, alpha_v, 0.0, 1.0, math.exp(log_T), math.exp(log_th)
            )
            return -val

        x0 = np.array([best_x[0], math.log(best_x[1]), math.log(best_x[2])], dtype=np.float64)
        res = minimize(
            neg_obj,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-6, "fatol": 1e-8},
        )
        alpha_opt = float(res.x[0])
        T_opt = math.exp(float(res.x[1]))
        th_opt = math.exp(float(res.x[2]))
        A_opt = math.expm1(alpha_opt) / T_opt
        val_opt = -float(res.fun)
        return A_opt, T_opt, th_opt, val_opt

    def optimize_generalized_params(
        self,
        k: int,
        initial_single_pole: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float, float, float, float]:
        """Optimize (A, B, beta, T, theta) via Nelder-Mead to maximize the float64 Chernoff bound.

        Returns (A, B, beta, T, theta, estimated_M_k).
        """
        if initial_single_pole is None:
            A0, T0, th0, base_est = self.optimize_single_pole_params(k)
        else:
            A0, T0, th0 = initial_single_pole
            alpha0_tmp = math.log1p(A0 * T0)
            base_est = self.evaluate_chernoff_float64(k, alpha0_tmp, 0.0, 1.0, T0, th0)

        alpha0 = math.log1p(A0 * T0)
        best_val = base_est
        best_params = (A0, 0.0, 1.0, T0, th0)

        def neg_obj(x: np.ndarray) -> float:
            alpha_v = float(x[0])
            B_v = float(x[1])
            beta_v = float(x[2])
            log_T = float(x[3])
            log_th = float(x[4])
            if (
                B_v < 0.0
                or beta_v <= 0.15
                or beta_v > 3.5
                or log_T > -1e-4
                or log_T < -25.0
                or log_th < -10.0
                or log_th > 12.0
            ):
                return 0.0
            return -self.evaluate_chernoff_float64(
                k, alpha_v, B_v, beta_v, math.exp(log_T), math.exp(log_th)
            )

        # Multi-start around single-pole optimum exploring both B > 0 and beta != 1.
        starts = [
            (alpha0, 0.0, 1.0, math.log(T0), math.log(th0)),
            (alpha0, 0.5 / max(T0, 1e-4), 0.95, math.log(T0), math.log(th0)),
            (alpha0, 1.0 / max(T0, 1e-4), 0.90, math.log(T0), math.log(th0)),
            (alpha0 * 1.05, 0.2 / max(T0, 1e-4), 1.05, math.log(T0), math.log(th0)),
            (alpha0 * 0.95, 2.0 / max(T0, 1e-4), 0.80, math.log(T0), math.log(th0)),
        ]

        for s in starts:
            res = minimize(
                neg_obj,
                np.array(s, dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 900, "xatol": 1e-6, "fatol": 1e-8},
            )
            val = -float(res.fun)
            if val > best_val:
                alpha_v, B_v, beta_v, log_T, log_th = (float(v) for v in res.x)
                T_v = math.exp(log_T)
                th_v = math.exp(log_th)
                A_v = math.expm1(alpha_v) / T_v
                best_val = val
                best_params = (A_v, max(0.0, B_v), beta_v, T_v, th_v)

        return (*best_params, best_val)

    def certify(
        self,
        k: int,
        A: Fraction | str | float,
        B: Fraction | str | float,
        beta: Fraction | str | float,
        T: Fraction | str | float,
        theta: Fraction | str | float,
        threshold: float,
        *,
        n_subintervals: int = 2048,
        dps: int = 50,
    ) -> GeneralizedIntervalCertResult:
        """Certify M_k(F) > threshold in outward-rounded mpmath.iv."""
        return certify_generalized_separable_iv(
            k=k,
            A=A,
            B=B,
            beta=beta,
            T=T,
            theta=theta,
            threshold=threshold,
            n_subintervals=n_subintervals,
            dps=dps,
        )

    def search_best_k_for_threshold(
        self,
        threshold: float = 8.0,
        k_upper: int = 29158,
        *,
        n_subintervals: int = 2048,
        dps: int = 50,
    ) -> GeneralizedSearchResult:
        """Search for the smallest k <= k_upper certifiable above `threshold` via generalized g(t).

        Uses fast float64 Nelder-Mead optimization over (A, B, beta, T, theta) with binary search
        on k, then rigorously certifies the candidate k in outward-rounded mpmath.iv (stepping up
        if interval slack causes a borderline candidate to fall below threshold).
        """
        if k_upper < 2:
            raise ValueError("k_upper must be >= 2.")

        tried_history: list[tuple[int, float, bool]] = []

        def _try_certify(k_cand: int) -> GeneralizedIntervalCertResult:
            A, B, beta, T, theta, _ = self.optimize_generalized_params(k_cand)
            cert = self.certify(
                k=k_cand,
                A=_format_decimal_param(A, 10),
                B=_format_decimal_param(B, 10),
                beta=_format_decimal_param(beta, 10),
                T=_format_decimal_param(T, 10),
                theta=_format_decimal_param(theta, 10),
                threshold=threshold,
                n_subintervals=n_subintervals,
                dps=dps,
            )
            tried_history.append((k_cand, cert.M_k_lower_bound, cert.certified_above_threshold))
            return cert

        # First verify k_upper itself is certifiable.
        best_cert = _try_certify(k_upper)
        best_k = k_upper
        if not best_cert.certified_above_threshold:
            return GeneralizedSearchResult(
                threshold=threshold,
                k_upper=k_upper,
                best_certified_k=k_upper,
                improved_over_k_upper=False,
                cert_result=best_cert,
                tried_k_history=tried_history,
            )

        # Fast float64 binary search to locate the approximate minimal k.
        lo = 2
        hi = k_upper
        while hi - lo > max(1, int(0.002 * hi)):
            mid = (lo + hi) // 2
            _, _, _, _, _, est = self.optimize_generalized_params(mid)
            if est > threshold + 1e-4:
                hi = mid
            else:
                lo = mid + 1

        # Rigorous outward-rounded binary search refinement between lo and best_k.
        cert_lo = lo
        cert_hi = best_k
        # Try hi first from float64 search.
        if hi < best_k:
            cand_cert = _try_certify(hi)
            if cand_cert.certified_above_threshold:
                best_k = hi
                best_cert = cand_cert
                cert_hi = hi
            else:
                cert_lo = hi + 1

        # Refine with up to 6 rigorous binary search probes.
        for _ in range(6):
            if cert_hi - cert_lo <= 1:
                break
            mid = (cert_lo + cert_hi) // 2
            cand_cert = _try_certify(mid)
            if cand_cert.certified_above_threshold:
                best_k = mid
                best_cert = cand_cert
                cert_hi = mid
            else:
                cert_lo = mid + 1

        return GeneralizedSearchResult(
            threshold=threshold,
            k_upper=k_upper,
            best_certified_k=best_k,
            improved_over_k_upper=(best_k < k_upper),
            cert_result=best_cert,
            tried_k_history=tried_history,
        )


def search_best_k_for_threshold(
    threshold: float = 8.0,
    k_upper: int = 29158,
    *,
    n_subintervals: int = 2048,
    dps: int = 50,
) -> GeneralizedSearchResult:
    """Module-level convenience wrapper for `MultiPoleSeparableSieve.search_best_k_for_threshold`."""
    return MultiPoleSeparableSieve().search_best_k_for_threshold(
        threshold=threshold,
        k_upper=k_upper,
        n_subintervals=n_subintervals,
        dps=dps,
    )
