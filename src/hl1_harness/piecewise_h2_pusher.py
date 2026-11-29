"""Phase 8 Workstream 2: Pushing H_2 = liminf(p_{n+2} - p_n) well below 266,024.

Provides:
1. `certify_two_pole_separable_iv` & `TwoPoleLayerCakeSieve`:
   100% rigorous outward-rounded `mpmath.iv` certifier for the generalized 2-pole
   positive decreasing log-convex separable ansatz on [0, T]:
       g(t) = exp(-B_1 * t) * (1 + A_1 * t)^{-beta_1}
            + c * exp(-B_2 * t) * (1 + A_2 * t)^{-beta_2}
   (c >= 0, A_i > 0, B_i >= 0, beta_i > 0, 0 < T < 1),
   combined with an exact **multi-layer layer-cake Chernoff lower bound** on the
   Maynard-Tao functional M_k(F) = k * J_k(F) / I_k(F):
       J_k(F) = gamma_2^{k-1} * E[G(1 - S_{k-1})^2 * 1_{S_{k-1} <= 1}]
             >= gamma_2^{k-1} * (G(u_M)^2 * q_M + sum_{m=1}^{M-1} G(u_m)^2 * (q_m - q_{m+1}))
   where 0 < u_1 < ... < u_M = T, G(u) = int_0^u g(t) dt, and q_m <= P(S_{k-1} <= 1 - u_m)
   is a provable monotonically non-increasing lower bound obtained via per-layer
   Chernoff exponents theta_m > 0.

   Integration uses exact closed-form power integrals `_power_integral_iv` and
   `_t_power_integral_iv` paired with provable convexity bounds on exp(c*t) for each
   pure component, plus midpoint (lower) and trapezoidal (upper) convexity bounds on
   the strictly log-convex cross-term 2*g_1(t)*g_2(t) on a log-adapted hybrid grid
   (eliminating boundary-layer error near t = 0).

2. `polish_large_k_tuple`:
   Upgraded Sutherland / Schinzel-Sierpinski admissible tuple compressor building on
   `LargeKTupleCompressor` with wider `(W, cutoff, center_shift)` sweeps and exact
   `hit_count`-based **post-sieve residue-swap polishing** over primes near `cutoff`,
   always verified 100% deterministically via `verify_admissible_large_k`.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import mpmath
import numpy as np
from mpmath import iv
from scipy.optimize import minimize

from hl1_harness.interval_certifier import _exact_to_iv
from hl1_harness.large_k_tuples import (
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.multipole_interval_sieve import (
    _format_decimal_param,
    _iv_endpoint_str,
    _power_integral_iv,
    _t_power_integral_iv,
)


# ---------------------------------------------------------------------------
# 1. Outward-Rounded mpmath.iv 2-Pole + Layer-Cake Certifier
# ---------------------------------------------------------------------------


@dataclass
class TwoPoleIntervalCertResult:
    """Certified outward-rounded mpmath.iv lower bound for 2-pole separable sieve."""

    k: int
    A1_str: str
    B1_str: str
    beta1_str: str
    c_str: str
    A2_str: str
    B2_str: str
    beta2_str: str
    T_str: str
    n_layers: int
    n_subintervals: int
    dps: int
    threshold: float
    gamma1_lo: str
    gamma2_lo: str
    gamma2_hi: str
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_above_threshold: bool
    elapsed_seconds: float
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_fraction(val: Fraction | str | float) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    return Fraction(str(val))


def _build_hybrid_grid_fractions(
    T_frac: Fraction,
    A_ref: float,
    layer_u_fracs: list[Fraction],
    n_lin: int,
    n_log: int,
) -> tuple[list[Fraction], list[int]]:
    """Build an exact rational grid 0 = t_0 < ... < t_N = T containing all layer_u_fracs.

    Combines uniform linear nodes (bounding max step h_j <= T / n_lin for O(h^2)
    exponential secant/tangent tightness) with log-adapted nodes near t = 0
    (eliminating boundary-layer error for the 2-pole cross-term).
    Returns (grid_fracs, layer_indices).
    """
    pts: set[Fraction] = {Fraction(0), T_frac}
    for j in range(1, n_lin):
        pts.add(T_frac * Fraction(j, n_lin))

    if n_log > 0 and A_ref > 0.0:
        T_f = float(T_frac)
        alpha_ref = math.log1p(A_ref * T_f)
        for j in range(1, n_log):
            s = alpha_ref * j / n_log
            t_val = math.expm1(s) / A_ref
            if 0.0 < t_val < T_f:
                # Exact rational representation with 10 significant digits.
                t_frac = Fraction(_format_decimal_param(t_val, 10))
                if Fraction(0) < t_frac < T_frac:
                    pts.add(t_frac)

    for u_f in layer_u_fracs:
        if Fraction(0) < u_f <= T_frac:
            pts.add(u_f)

    grid = sorted(pts)
    pos_map = {v: idx for idx, v in enumerate(grid)}
    layer_indices = [pos_map[u_f] for u_f in layer_u_fracs]
    return grid, layer_indices


def _eval_cross_term_iv(
    t_iv: Any,
    two_c_iv: Any,
    exp_coeff_iv: Any,
    A1_iv: Any,
    neg_b1_iv: Any,
    A2_iv: Any,
    neg_b2_iv: Any,
) -> Any:
    """Evaluate 2*c * exp(exp_coeff * t) * (1 + A1*t)^{-beta1} * (1 + A2*t)^{-beta2}."""
    one = iv.mpf(1)
    log_val = (
        exp_coeff_iv * t_iv
        + neg_b1_iv * iv.log(one + A1_iv * t_iv)
        + neg_b2_iv * iv.log(one + A2_iv * t_iv)
    )
    return two_c_iv * iv.exp(log_val)


def certify_two_pole_separable_iv(
    k: int,
    A1: Fraction | str | float,
    B1: Fraction | str | float,
    beta1: Fraction | str | float,
    T: Fraction | str | float,
    layer_u: Sequence[Fraction | str | float],
    layer_theta: Sequence[Fraction | str | float],
    threshold: float = 8.0,
    *,
    c: Fraction | str | float = 0,
    A2: Fraction | str | float = 1,
    B2: Fraction | str | float = 0,
    beta2: Fraction | str | float = 1,
    n_lin: int = 256,
    n_log: int = 64,
    dps: int = 45,
) -> TwoPoleIntervalCertResult:
    """100% rigorous outward-rounded mpmath.iv certifier for 2-pole layer-cake sieve.

    Certifies M_k(F) > threshold for the positive decreasing separable weight
        g(t) = exp(-B1*t)*(1 + A1*t)^{-beta1} + c*exp(-B2*t)*(1 + A2*t)^{-beta2}
    supported on [0, T], using the exact layer-cake Chernoff decomposition over
    0 < u_1 < ... < u_M = T with per-layer Chernoff exponents theta_1, ..., theta_M > 0.
    """
    t_start = time.perf_counter()
    if k < 2:
        raise ValueError("k must be >= 2.")
    if n_lin < 16:
        raise ValueError("n_lin must be >= 16.")
    if dps < 25:
        raise ValueError("dps must be >= 25.")
    if len(layer_u) == 0 or len(layer_u) != len(layer_theta):
        raise ValueError("layer_u and layer_theta must be non-empty and have equal length.")

    A1_f = _to_fraction(A1)
    B1_f = _to_fraction(B1)
    beta1_f = _to_fraction(beta1)
    c_f = _to_fraction(c)
    A2_f = _to_fraction(A2)
    B2_f = _to_fraction(B2)
    beta2_f = _to_fraction(beta2)
    T_f = _to_fraction(T)

    if A1_f <= 0 or B1_f < 0 or beta1_f <= 0 or T_f <= 0 or T_f >= 1:
        raise ValueError("Require A1 > 0, B1 >= 0, beta1 > 0, 0 < T < 1.")
    if c_f < 0:
        raise ValueError("Require c >= 0.")
    if c_f > 0 and (A2_f <= 0 or B2_f < 0 or beta2_f <= 0):
        raise ValueError("Require A2 > 0, B2 >= 0, beta2 > 0 when c > 0.")

    u_fracs = [_to_fraction(u) for u in layer_u]
    th_fracs = [_to_fraction(th) for th in layer_theta]
    if u_fracs[-1] != T_f:
        raise ValueError("Final layer_u[-1] must equal T.")
    for idx in range(len(u_fracs)):
        if u_fracs[idx] <= 0 or u_fracs[idx] > T_f:
            raise ValueError("All layer_u must lie in (0, T].")
        if idx > 0 and u_fracs[idx] <= u_fracs[idx - 1]:
            raise ValueError("layer_u must be strictly increasing.")
        if th_fracs[idx] < 0:
            raise ValueError("All layer_theta must be >= 0.")

    has_second = c_f > 0
    A_ref = max(float(A1_f), float(A2_f)) if has_second else float(A1_f)
    effective_n_log = n_log if has_second else 0

    grid_fracs, layer_indices = _build_hybrid_grid_fractions(
        T_frac=T_f,
        A_ref=A_ref,
        layer_u_fracs=u_fracs,
        n_lin=n_lin,
        n_log=effective_n_log,
    )
    N = len(grid_fracs) - 1

    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        two = iv.mpf(2)
        half = one / two

        A1_iv = _exact_to_iv(A1_f)
        B1_iv = _exact_to_iv(B1_f)
        beta1_iv = _exact_to_iv(beta1_f)
        two_beta1_f = 2 * beta1_f
        two_beta1_iv = two * beta1_iv

        c_iv = _exact_to_iv(c_f)
        c2_iv = c_iv * c_iv
        two_c_iv = two * c_iv
        A2_iv = _exact_to_iv(A2_f)
        B2_iv = _exact_to_iv(B2_f)
        beta2_iv = _exact_to_iv(beta2_f)
        two_beta2_f = 2 * beta2_f
        two_beta2_iv = two * beta2_iv

        ts_iv = [_exact_to_iv(tf) for tf in grid_fracs]
        hs_iv = [ts_iv[j + 1] - ts_iv[j] for j in range(N)]
        tms_iv = [ts_iv[j] + half * hs_iv[j] for j in range(N)]

        # Precompute exact power integrals for component 1 (and component 2 if c > 0).
        p2b1_list: list[Any] = []
        r2b1_list: list[Any] = []  # q2b1 - t_j * p2b1
        p2b2_list: list[Any] = []
        r2b2_list: list[Any] = []

        G_lo_prefix: list[Any] = [iv.mpf(0)] * (N + 1)
        gamma2_lo_sum = iv.mpf(0)
        gamma2_hi_sum = iv.mpf(0)

        c1_g1 = -B1_iv
        c1_g2 = -two * B1_iv
        b1_zero = B1_f == 0

        c2_g1 = -B2_iv
        c2_g2 = -two * B2_iv
        b2_zero = B2_f == 0

        neg_b1_iv = -beta1_iv
        neg_b2_iv = -beta2_iv
        neg_Bsum_iv = -(B1_iv + B2_iv)

        # Precompute cross-term endpoint & midpoint values for gamma_2 and MGF when c > 0.
        cross_g2_end: list[Any] = []
        if has_second:
            for j in range(N + 1):
                cross_g2_end.append(
                    _eval_cross_term_iv(
                        ts_iv[j], two_c_iv, neg_Bsum_iv, A1_iv, neg_b1_iv, A2_iv, neg_b2_iv
                    )
                )

        for j in range(N):
            t0 = ts_iv[j]
            t1 = ts_iv[j + 1]
            tm = tms_iv[j]
            h = hs_iv[j]

            # --- Component 1 ---
            u0_1 = one + A1_iv * t0
            u1_1 = one + A1_iv * t1
            pb1 = _power_integral_iv(beta1_f, beta1_iv, A1_iv, u0_1, u1_1)
            p2b1 = _power_integral_iv(two_beta1_f, two_beta1_iv, A1_iv, u0_1, u1_1)
            q2b1 = _t_power_integral_iv(two_beta1_f, two_beta1_iv, A1_iv, u0_1, u1_1, p2b1)
            p2b1_list.append(p2b1)
            r2b1_list.append(q2b1 - t0 * p2b1)

            if b1_zero:
                g1_seg_lo = pb1
                g2_seg_lo = p2b1
                g2_seg_hi = p2b1
            else:
                qb1 = _t_power_integral_iv(beta1_f, beta1_iv, A1_iv, u0_1, u1_1, pb1)
                e1_m = iv.exp(c1_g1 * tm)
                g1_seg_lo = e1_m * (pb1 + c1_g1 * (qb1 - tm * pb1))

                e2_m = iv.exp(c1_g2 * tm)
                g2_seg_lo = e2_m * (p2b1 + c1_g2 * (q2b1 - tm * p2b1))

                e2_0 = iv.exp(c1_g2 * t0)
                e2_1 = iv.exp(c1_g2 * t1)
                slope2 = (e2_1 - e2_0) / h
                g2_seg_hi = e2_0 * p2b1 + slope2 * (q2b1 - t0 * p2b1)

            # --- Component 2 + Cross-term (when c > 0) ---
            if has_second:
                u0_2 = one + A2_iv * t0
                u1_2 = one + A2_iv * t1
                pb2 = _power_integral_iv(beta2_f, beta2_iv, A2_iv, u0_2, u1_2)
                p2b2 = _power_integral_iv(two_beta2_f, two_beta2_iv, A2_iv, u0_2, u1_2)
                q2b2 = _t_power_integral_iv(two_beta2_f, two_beta2_iv, A2_iv, u0_2, u1_2, p2b2)
                p2b2_list.append(p2b2)
                r2b2_list.append(q2b2 - t0 * p2b2)

                if b2_zero:
                    g1_seg_lo = g1_seg_lo + c_iv * pb2
                    g2_seg_lo = g2_seg_lo + c2_iv * p2b2
                    g2_seg_hi = g2_seg_hi + c2_iv * p2b2
                else:
                    qb2 = _t_power_integral_iv(beta2_f, beta2_iv, A2_iv, u0_2, u1_2, pb2)
                    e1_2m = iv.exp(c2_g1 * tm)
                    g1_seg_lo = g1_seg_lo + c_iv * e1_2m * (pb2 + c2_g1 * (qb2 - tm * pb2))

                    e2_2m = iv.exp(c2_g2 * tm)
                    g2_seg_lo = g2_seg_lo + c2_iv * e2_2m * (p2b2 + c2_g2 * (q2b2 - tm * p2b2))

                    e2_20 = iv.exp(c2_g2 * t0)
                    e2_21 = iv.exp(c2_g2 * t1)
                    slope2_2 = (e2_21 - e2_20) / h
                    g2_seg_hi = g2_seg_hi + c2_iv * (e2_20 * p2b2 + slope2_2 * (q2b2 - t0 * p2b2))

                # Strictly log-convex cross term: midpoint <= exact <= trapezoid.
                cross_mid = _eval_cross_term_iv(
                    tm, two_c_iv, neg_Bsum_iv, A1_iv, neg_b1_iv, A2_iv, neg_b2_iv
                )
                g2_seg_lo = g2_seg_lo + h * cross_mid
                g2_seg_hi = g2_seg_hi + half * h * (cross_g2_end[j] + cross_g2_end[j + 1])

            G_lo_prefix[j + 1] = G_lo_prefix[j] + iv.mpf(g1_seg_lo.a)
            gamma2_lo_sum = gamma2_lo_sum + g2_seg_lo
            gamma2_hi_sum = gamma2_hi_sum + g2_seg_hi

        gamma1_lo_mpf = G_lo_prefix[N].a
        gamma2_lo_mpf = gamma2_lo_sum.a
        gamma2_hi_mpf = gamma2_hi_sum.b

        if gamma1_lo_mpf <= 0 or gamma2_lo_mpf <= 0 or gamma2_hi_mpf <= 0:
            elapsed = time.perf_counter() - t_start
            return TwoPoleIntervalCertResult(
                k=k,
                A1_str=str(A1_f),
                B1_str=str(B1_f),
                beta1_str=str(beta1_f),
                c_str=str(c_f),
                A2_str=str(A2_f),
                B2_str=str(B2_f),
                beta2_str=str(beta2_f),
                T_str=str(T_f),
                n_layers=len(u_fracs),
                n_subintervals=N,
                dps=dps,
                threshold=threshold,
                gamma1_lo=mpmath.nstr(gamma1_lo_mpf, 16),
                gamma2_lo=mpmath.nstr(gamma2_lo_mpf, 16),
                gamma2_hi=mpmath.nstr(gamma2_hi_mpf, 16),
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                elapsed_seconds=elapsed,
                diagnostics=["Non-positive enclosure endpoint; increase n_lin or dps."],
            )

        gamma2_lo_iv = iv.mpf(gamma2_lo_mpf)
        gamma2_hi_iv = iv.mpf(gamma2_hi_mpf)
        km1_iv = iv.mpf(k - 1)

        # Compute provable lower bound q_m <= P(S_{k-1} <= 1 - u_m) for each layer m.
        # Cache repeated theta values to avoid redundant work.
        mgf_hi_cache: dict[Fraction, Any] = {}
        q_lo_list: list[Any] = []
        G_layer_lo_list: list[Any] = []

        for m, (u_f, th_f, g_idx) in enumerate(zip(u_fracs, th_fracs, layer_indices)):
            G_layer_lo_list.append(iv.mpf(G_lo_prefix[g_idx].a))
            if th_f == 0:
                q_lo_list.append(iv.mpf(0))
                continue

            if th_f not in mgf_hi_cache:
                th_iv = _exact_to_iv(th_f)
                c1_num = th_iv - two * B1_iv
                e1_vals = [iv.exp(c1_num * tj) for tj in ts_iv]
                num_hi_sum = iv.mpf(0)
                for j in range(N):
                    slope = (e1_vals[j + 1] - e1_vals[j]) / hs_iv[j]
                    num_hi_sum = num_hi_sum + e1_vals[j] * p2b1_list[j] + slope * r2b1_list[j]

                if has_second:
                    c2_num = th_iv - two * B2_iv
                    e2_vals = [iv.exp(c2_num * tj) for tj in ts_iv]
                    for j in range(N):
                        slope2 = (e2_vals[j + 1] - e2_vals[j]) / hs_iv[j]
                        num_hi_sum = num_hi_sum + c2_iv * (
                            e2_vals[j] * p2b2_list[j] + slope2 * r2b2_list[j]
                        )
                    # Cross-term * exp(theta * t) is strictly log-convex -> trapezoid upper bound.
                    eth_vals = [iv.exp(th_iv * tj) for tj in ts_iv]
                    for j in range(N):
                        f0 = eth_vals[j] * cross_g2_end[j]
                        f1 = eth_vals[j + 1] * cross_g2_end[j + 1]
                        num_hi_sum = num_hi_sum + half * hs_iv[j] * (f0 + f1)

                mgf_iv = iv.mpf(num_hi_sum.b) / gamma2_lo_iv
                mgf_hi_cache[th_f] = iv.mpf(mgf_iv.b)

            th_iv = _exact_to_iv(th_f)
            u_iv = _exact_to_iv(u_f)
            mgf_hi_iv = mgf_hi_cache[th_f]
            log_p_iv = -th_iv * (one - u_iv) + km1_iv * iv.log(mgf_hi_iv)
            if log_p_iv.b >= 0:
                q_lo = iv.mpf(0)
            else:
                p_hi_iv = iv.exp(iv.mpf(log_p_iv.b))
                q_cand = one - iv.mpf(p_hi_iv.b)
                q_lo = iv.mpf(q_cand.a) if q_cand.a > 0 else iv.mpf(0)
            q_lo_list.append(q_lo)

        # Enforce monotone non-increasing q_lo (since P(S_{k-1} <= 1 - u_m) is non-increasing,
        # taking running min from left to right preserves q_m <= P(S_{k-1} <= 1 - u_m) and
        # guarantees q_m - q_{m+1} >= 0 for summation by parts).
        M = len(q_lo_list)
        q_mono: list[Any] = [q_lo_list[0]]
        for m in range(1, M):
            if q_lo_list[m].a < q_mono[-1].a:
                q_mono.append(iv.mpf(q_lo_list[m].a))
            else:
                q_mono.append(q_mono[-1])

        # Exact summation by parts:
        #   E[G(1 - S_{k-1})^2 1_{S_{k-1} <= 1}]
        #     >= G(u_M)^2 * q_M + sum_{m=0}^{M-2} G(u_m)^2 * (q_m - q_{m+1})
        eff_lo_iv = (G_layer_lo_list[-1] ** 2) * q_mono[-1]
        for m in range(M - 1):
            dq_iv = q_mono[m] - q_mono[m + 1]
            # dq_iv.a >= 0 by construction (clamp to 0 defensively for outward rounding).
            if dq_iv.a > 0:
                eff_lo_iv = eff_lo_iv + (G_layer_lo_list[m] ** 2) * iv.mpf(dq_iv.a)

        mk_lo_iv = iv.mpf(k) * iv.mpf(eff_lo_iv.a) / gamma2_hi_iv
        mk_lo_mpf = mk_lo_iv.a
        thresh_iv = _exact_to_iv(_to_fraction(threshold))
        certified = bool(mk_lo_mpf > thresh_iv.b)
        elapsed = time.perf_counter() - t_start

        diags = [
            f"Two-pole layer-cake iv (dps={dps}, N={N}, layers={M}, two_pole={has_second}):",
            f"gamma1_lo = {_iv_endpoint_str(G_lo_prefix[N], upper=False, digits=14)}, "
            f"gamma2 in [{_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=14)}, "
            f"{_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=14)}]",
            f"q_1 = {mpmath.nstr(q_mono[0].a, 10)}, q_M = {mpmath.nstr(q_mono[-1].a, 10)}",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_lo_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {threshold}) in {elapsed:.3f}s.",
        ]

        return TwoPoleIntervalCertResult(
            k=k,
            A1_str=str(A1_f),
            B1_str=str(B1_f),
            beta1_str=str(beta1_f),
            c_str=str(c_f),
            A2_str=str(A2_f),
            B2_str=str(B2_f),
            beta2_str=str(beta2_f),
            T_str=str(T_f),
            n_layers=M,
            n_subintervals=N,
            dps=dps,
            threshold=threshold,
            gamma1_lo=_iv_endpoint_str(G_lo_prefix[N], upper=False, digits=16),
            gamma2_lo=_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=16),
            gamma2_hi=_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=16),
            M_k_lower_bound=float(mk_lo_mpf),
            M_k_lower_bound_str=_iv_endpoint_str(mk_lo_iv, upper=False, digits=16),
            certified_above_threshold=certified,
            elapsed_seconds=elapsed,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 2. Fast Float64 Layer-Cake Optimizer + Minimal-k Searcher
# ---------------------------------------------------------------------------


class TwoPoleLayerCakeSieve:
    """Fast float64 optimizer + outward-rounded mpmath.iv certifier for layer-cake sieve."""

    def __init__(self, quad_nodes: int = 12):
        nodes, weights = np.polynomial.legendre.leggauss(quad_nodes)
        self._gl_u01 = 0.5 * (nodes + 1.0)
        self._gl_w01 = 0.5 * weights

    def compute_layers_and_thetas(
        self,
        k: int,
        A1: float,
        B1: float,
        beta1: float,
        T: float,
        *,
        c: float = 0.0,
        A2: float = 1.0,
        B2: float = 0.0,
        beta2: float = 1.0,
        n_layers: int = 96,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate float64 layer-cake Chernoff bound and return (M_k_est, u_grid[1:], thetas)."""
        if (
            A1 <= 0.0
            or B1 < 0.0
            or beta1 <= 0.05
            or beta1 > 5.0
            or c < 0.0
            or (c > 0.0 and (A2 <= 0.0 or B2 < 0.0 or beta2 <= 0.05 or beta2 > 5.0))
            or T <= 1e-6
            or T >= 0.999
        ):
            return 0.0, np.array([T]), np.array([0.0])

        alpha1 = math.log1p(A1 * T)
        half_m = max(4, n_layers // 2)
        u_log = np.expm1(np.linspace(0.0, alpha1, half_m + 1)) / A1
        u_lin = np.linspace(0.0, T, n_layers - half_m + 1)
        u_grid = np.unique(np.concatenate((u_log, u_lin)))
        u_grid[0] = 0.0
        u_grid[-1] = T
        n_seg = len(u_grid) - 1

        G_vals = np.zeros(n_seg + 1, dtype=np.float64)
        all_ts: list[np.ndarray] = []
        all_g2: list[np.ndarray] = []

        for m in range(n_seg):
            s0 = math.log1p(A1 * u_grid[m])
            s1 = math.log1p(A1 * u_grid[m + 1])
            ds = s1 - s0
            s = s0 + ds * self._gl_u01
            dt_w = (ds * self._gl_w01) * np.exp(s) / A1
            t = np.expm1(s) / A1
            g = np.exp(-B1 * t) * ((1.0 + A1 * t) ** (-beta1))
            if c > 0.0:
                g = g + c * np.exp(-B2 * t) * ((1.0 + A2 * t) ** (-beta2))
            G_vals[m + 1] = G_vals[m] + float(np.sum(dt_w * g))
            all_ts.append(t)
            all_g2.append(dt_w * (g * g))

        gamma1 = float(G_vals[-1])
        ts = np.concatenate(all_ts)
        g2_raw = np.concatenate(all_g2)
        gamma2 = float(np.sum(g2_raw))
        if gamma1 <= 0.0 or gamma2 <= 0.0 or not math.isfinite(gamma1) or not math.isfinite(gamma2):
            return 0.0, u_grid[1:], np.zeros(n_seg, dtype=np.float64)

        g2_w = g2_raw / gamma2
        mean_X = float(np.sum(ts * g2_w))

        thetas = np.zeros(n_seg, dtype=np.float64)
        qs = np.zeros(n_seg, dtype=np.float64)

        for m in range(1, n_seg + 1):
            thresh = 1.0 - float(u_grid[m])
            if thresh <= (k - 1) * mean_X:
                thetas[m - 1] = 0.0
                qs[m - 1] = 0.0
                continue
            target_mean = thresh / (k - 1)
            th_lo, th_hi = 0.0, 1.0
            while True:
                mx = th_hi * T
                ez = np.exp(th_hi * ts - mx)
                w_ez = g2_w * ez
                if float(np.sum(ts * w_ez) / np.sum(w_ez)) >= target_mean or th_hi > 1e5:
                    break
                th_hi *= 2.0
            for _ in range(24):
                th_mid = 0.5 * (th_lo + th_hi)
                mx = th_mid * T
                ez = np.exp(th_mid * ts - mx)
                w_ez = g2_w * ez
                if float(np.sum(ts * w_ez) / np.sum(w_ez)) < target_mean:
                    th_lo = th_mid
                else:
                    th_hi = th_mid
            th = 0.5 * (th_lo + th_hi)
            thetas[m - 1] = th
            mx = th * T
            log_mgf = mx + math.log(float(np.sum(g2_w * np.exp(th * ts - mx))))
            log_p = -th * thresh + (k - 1) * log_mgf
            p_tail = 1.0 if log_p >= 0.0 else math.exp(log_p)
            qs[m - 1] = max(0.0, 1.0 - p_tail)

        # Enforce monotone non-increasing qs and sum by parts.
        for i in range(1, n_seg):
            if qs[i] > qs[i - 1]:
                qs[i] = qs[i - 1]

        G_pos = G_vals[1:]
        eff = float((G_pos[-1] ** 2) * qs[-1])
        if n_seg > 1:
            eff += float(np.sum((G_pos[:-1] ** 2) * (qs[:-1] - qs[1:])))
        mk_est = 0.0 if eff <= 0.0 else k * eff / gamma2
        return mk_est, u_grid[1:], thetas

    def optimize_params(
        self,
        k: int,
        *,
        n_layers: int = 96,
        two_pole: bool = False,
        maxiter: int = 350,
    ) -> dict[str, Any]:
        """Optimize (A1, B1, beta1, T) [and optionally (c, A2, B2, beta2)] via Nelder-Mead."""
        log_k = math.log(k)
        x0_1 = np.array([max(4.0, log_k), 23.0, 0.986, math.log(0.12)], dtype=np.float64)

        def neg_obj_1(x: np.ndarray) -> float:
            alpha1, B1, beta1, log_T = (float(v) for v in x)
            if (
                alpha1 <= 1.0
                or alpha1 > 30.0
                or B1 < 0.0
                or beta1 <= 0.15
                or beta1 > 3.5
                or log_T < -10.0
                or log_T > -0.02
            ):
                return 0.0
            T = math.exp(log_T)
            A1 = math.expm1(alpha1) / T
            val, _, _ = self.compute_layers_and_thetas(
                k, A1, B1, beta1, T, n_layers=n_layers
            )
            return -val

        res1 = minimize(
            neg_obj_1,
            x0_1,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7},
        )
        alpha1, B1, beta1, log_T = (float(v) for v in res1.x)
        T = math.exp(log_T)
        A1 = math.expm1(alpha1) / T
        best_val = -float(res1.fun)
        best = {
            "A1": A1,
            "B1": max(0.0, B1),
            "beta1": beta1,
            "c": 0.0,
            "A2": 1.0,
            "B2": 0.0,
            "beta2": 1.0,
            "T": T,
            "estimated_M_k": best_val,
        }

        if two_pole:
            x0_2 = np.array(
                [alpha1, max(0.0, B1), beta1, 0.025, max(2.0, alpha1 - 0.5), 11.0, 1.2, log_T],
                dtype=np.float64,
            )

            def neg_obj_2(x: np.ndarray) -> float:
                a1, b1, bt1, c_v, a2, b2, bt2, lT = (float(v) for v in x)
                if (
                    a1 <= 1.0
                    or a1 > 30.0
                    or b1 < 0.0
                    or bt1 <= 0.15
                    or bt1 > 3.5
                    or c_v < 0.0
                    or c_v > 5.0
                    or a2 <= 1.0
                    or a2 > 30.0
                    or b2 < 0.0
                    or bt2 <= 0.15
                    or bt2 > 3.5
                    or lT < -10.0
                    or lT > -0.02
                ):
                    return 0.0
                T_v = math.exp(lT)
                val, _, _ = self.compute_layers_and_thetas(
                    k,
                    math.expm1(a1) / T_v,
                    b1,
                    bt1,
                    T_v,
                    c=c_v,
                    A2=math.expm1(a2) / T_v,
                    B2=b2,
                    beta2=bt2,
                    n_layers=n_layers,
                )
                return -val

            res2 = minimize(
                neg_obj_2,
                x0_2,
                method="Nelder-Mead",
                options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7},
            )
            if -float(res2.fun) > best_val:
                a1, b1, bt1, c_v, a2, b2, bt2, lT = (float(v) for v in res2.x)
                T_v = math.exp(lT)
                best = {
                    "A1": math.expm1(a1) / T_v,
                    "B1": max(0.0, b1),
                    "beta1": bt1,
                    "c": max(0.0, c_v),
                    "A2": math.expm1(a2) / T_v,
                    "B2": max(0.0, b2),
                    "beta2": bt2,
                    "T": T_v,
                    "estimated_M_k": -float(res2.fun),
                }

        return best

    def certify_from_params(
        self,
        k: int,
        A1: float | str | Fraction,
        B1: float | str | Fraction,
        beta1: float | str | Fraction,
        T: float | str | Fraction,
        *,
        c: float | str | Fraction = 0,
        A2: float | str | Fraction = 1,
        B2: float | str | Fraction = 0,
        beta2: float | str | Fraction = 1,
        threshold: float = 8.0,
        n_layers: int = 96,
        n_lin: int = 256,
        n_log: int = 64,
        dps: int = 45,
    ) -> TwoPoleIntervalCertResult:
        """Compute optimal per-layer (u_m, theta_m) and certify in outward-rounded mpmath.iv."""
        A1_s = str(A1) if isinstance(A1, (str, Fraction)) else _format_decimal_param(A1, 10)
        B1_s = str(B1) if isinstance(B1, (str, Fraction)) else _format_decimal_param(B1, 10)
        beta1_s = str(beta1) if isinstance(beta1, (str, Fraction)) else _format_decimal_param(beta1, 10)
        T_s = str(T) if isinstance(T, (str, Fraction)) else _format_decimal_param(T, 10)
        c_s = str(c) if isinstance(c, (str, Fraction)) else _format_decimal_param(c, 10)
        A2_s = str(A2) if isinstance(A2, (str, Fraction)) else _format_decimal_param(A2, 10)
        B2_s = str(B2) if isinstance(B2, (str, Fraction)) else _format_decimal_param(B2, 10)
        beta2_s = str(beta2) if isinstance(beta2, (str, Fraction)) else _format_decimal_param(beta2, 10)

        T_frac = _to_fraction(T_s)
        _, u_arr, th_arr = self.compute_layers_and_thetas(
            k,
            float(_to_fraction(A1_s)),
            float(_to_fraction(B1_s)),
            float(_to_fraction(beta1_s)),
            float(T_frac),
            c=float(_to_fraction(c_s)),
            A2=float(_to_fraction(A2_s)),
            B2=float(_to_fraction(B2_s)),
            beta2=float(_to_fraction(beta2_s)),
            n_layers=n_layers,
        )

        # Convert layer_u and layer_theta to clean strictly increasing rational strings,
        # ensuring layer_u[-1] == T_frac exactly.
        u_clean: list[Fraction] = []
        th_clean: list[Fraction] = []
        for idx in range(len(u_arr)):
            u_f = T_frac if idx == len(u_arr) - 1 else _to_fraction(_format_decimal_param(float(u_arr[idx]), 8))
            if u_f <= 0 or (idx < len(u_arr) - 1 and u_f >= T_frac):
                continue
            if u_clean and u_f <= u_clean[-1]:
                continue
            th_val = float(th_arr[idx])
            th_f = Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
            u_clean.append(u_f)
            th_clean.append(th_f)

        if not u_clean or u_clean[-1] != T_frac:
            u_clean.append(T_frac)
            th_val = float(th_arr[-1])
            th_clean.append(
                Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
            )

        return certify_two_pole_separable_iv(
            k=k,
            A1=A1_s,
            B1=B1_s,
            beta1=beta1_s,
            T=T_s,
            layer_u=u_clean,
            layer_theta=th_clean,
            threshold=threshold,
            c=c_s,
            A2=A2_s,
            B2=B2_s,
            beta2=beta2_s,
            n_lin=n_lin,
            n_log=n_log,
            dps=dps,
        )


# ---------------------------------------------------------------------------
# 3. Upgraded Sutherland + Multi-Offset + Residue-Swap Polishing Compressor
# ---------------------------------------------------------------------------


@dataclass
class PolishedTupleResult:
    """Deterministically verified admissible k-tuple from `polish_large_k_tuple`."""

    k: int
    diameter: int
    admissible: bool
    blocking_primes: list[int]
    best_tuple: list[int]
    baseline_sutherland_diameter: int
    improvement_over_sutherland: int
    swaps_accepted: int
    strategy: str
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_sutherland_with_residues(
    k: int,
    width: int,
    x_min: int,
    prime_cutoff: int,
    primes_le_k: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, int, int] | None:
    """Run one Sutherland sieve pass and also return the exact avoided residue r_p for every p <= k.

    Returns (diameter, best_tuple_normalized, avoided_residues, best_window_start_val, best_window_end_val)
    or None if fewer than k survivors remain.
    """
    mask = np.ones(width + 1, dtype=bool)
    n_primes = int(primes_le_k.size)
    avoided = np.zeros(n_primes, dtype=np.int32)
    cutoff_idx = int(np.searchsorted(primes_le_k, prime_cutoff, side="right"))

    # Phase 1: Fixed residue 0 (mod p) for p <= prime_cutoff.
    for i in range(cutoff_idx):
        p = int(primes_le_k[i])
        avoided[i] = 0
        start = (-x_min) % p
        mask[start::p] = False

    if abs(x_min) + width + 1 <= np.iinfo(np.int32).max:
        arr = np.flatnonzero(mask).astype(np.int32) + np.int32(x_min)
    else:
        arr = np.flatnonzero(mask).astype(np.int64) + np.int64(x_min)

    if arr.size < k:
        return None

    # Phase 2: Vectorized greedy minimum-hit residue removal for p > prime_cutoff.
    for i in range(cutoff_idx, n_primes):
        p = int(primes_le_k[i])
        rem = arr % p
        counts = np.bincount(rem, minlength=p)
        best_r = int(np.argmin(counts))
        avoided[i] = best_r
        if int(counts[best_r]) == 0:
            continue
        arr = arr[rem != best_r]
        if arr.size < k:
            return None

    diffs = arr[k - 1 :] - arr[: arr.size - k + 1]
    best_idx = int(np.argmin(diffs))
    best_win = arr[best_idx : best_idx + k]
    normalized = (best_win - best_win[0]).astype(np.int64)
    diam = int(normalized[-1])
    return diam, normalized, avoided, int(best_win[0]), int(best_win[-1])


def _residue_swap_polish(
    k: int,
    width: int,
    x_min: int,
    primes_le_k: np.ndarray,
    avoided: np.ndarray,
    current_diam: int,
    current_tuple: np.ndarray,
    win_start: int,
    win_end: int,
    *,
    polish_prime_indices: Sequence[int],
    max_rounds: int = 2,
    top_alt_residues: int = 4,
) -> tuple[int, np.ndarray, int]:
    """Post-sieve residue-swap polishing using an exact hit-count array on [x_min, x_min + width].

    For each target prime p in `polish_prime_indices`, temporarily removes p's sieve constraint
    from `hit_count`, finds the alternative residues r' with the fewest hits inside the current
    best window [win_start, win_end], and accepts any r' that strictly reduces the minimum
    k-window diameter over all survivors.
    """
    n_primes = int(primes_le_k.size)
    hit_count = np.zeros(width + 1, dtype=np.uint16)
    for i in range(n_primes):
        p = int(primes_le_k[i])
        r = int(avoided[i])
        start = (r - x_min) % p
        hit_count[start::p] += 1

    best_diam = current_diam
    best_tuple = current_tuple.copy()
    cur_win_start = win_start
    cur_win_end = win_end
    swaps_accepted = 0

    for _round in range(max_rounds):
        round_improved = False
        for idx in polish_prime_indices:
            if idx < 0 or idx >= n_primes:
                continue
            p = int(primes_le_k[idx])
            old_r = int(avoided[idx])
            old_start = (old_r - x_min) % p

            # Temporarily lift prime p's constraint.
            hit_count[old_start::p] -= 1
            cand_offsets = np.flatnonzero(hit_count == 0)
            if cand_offsets.size < k:
                hit_count[old_start::p] += 1
                continue

            cand_vals = cand_offsets.astype(np.int64) + int(x_min)
            rem_all = (cand_vals % p).astype(np.int32)

            # Focus residue scoring on candidates inside the active best window.
            in_win = (cand_vals >= cur_win_start) & (cand_vals <= cur_win_end)
            win_counts = np.bincount(rem_all[in_win], minlength=p)

            # Evaluate the top alternative residues with the fewest hits inside [cur_win_start, cur_win_end].
            order = np.argsort(win_counts, kind="stable")
            best_r_cand = old_r
            best_d_cand = best_diam
            best_win_cand: np.ndarray | None = None

            tested = 0
            for r_try_np in order:
                r_try = int(r_try_np)
                if r_try == old_r:
                    continue
                tested += 1
                if tested > top_alt_residues:
                    break
                surv = cand_vals[rem_all != r_try]
                if surv.size < k:
                    continue
                diffs = surv[k - 1 :] - surv[: surv.size - k + 1]
                pos = int(np.argmin(diffs))
                d_try = int(diffs[pos])
                if d_try < best_d_cand:
                    best_d_cand = d_try
                    best_r_cand = r_try
                    best_win_cand = surv[pos : pos + k]

            if best_r_cand != old_r and best_win_cand is not None:
                avoided[idx] = best_r_cand
                new_start = (best_r_cand - x_min) % p
                hit_count[new_start::p] += 1
                best_diam = best_d_cand
                best_tuple = (best_win_cand - best_win_cand[0]).astype(np.int64)
                cur_win_start = int(best_win_cand[0])
                cur_win_end = int(best_win_cand[-1])
                swaps_accepted += 1
                round_improved = True
            else:
                hit_count[old_start::p] += 1

        if not round_improved:
            break

    return best_diam, best_tuple, swaps_accepted


def polish_large_k_tuple(
    k: int,
    *,
    n_polish_primes: int = 30,
    max_polish_rounds: int = 2,
    extra_shifts: Sequence[float] = (-0.015, -0.005, 0.0, 0.005, 0.015),
) -> PolishedTupleResult:
    """Compress and polish an admissible k-tuple beyond `LargeKTupleCompressor.compress(k)`.

    1. Runs `LargeKTupleCompressor().compress(k)` as the baseline.
    2. Sweeps a wider `(W, cutoff, center_shift)` grid around the baseline Sutherland
       configuration to capture asymmetric dense clusters.
    3. Applies exact `hit_count` post-sieve residue-swap polishing over the top
       `n_polish_primes` primes near `cutoff` (plus small primes) to shrink
       `survivors[i + k - 1] - survivors[i]`.
    4. Verifies the final tuple 100% deterministically with `verify_admissible_large_k`.
    """
    if k < 2:
        raise ValueError("k must be >= 2.")

    t0 = time.perf_counter()
    comp = LargeKTupleCompressor()
    base_res = comp.compress(k)
    primes_le_k = comp._get_primes_up_to(k)

    best_diam = base_res.diameter
    best_tuple = np.asarray(base_res.best_tuple, dtype=np.int64)
    best_strategy = base_res.strategy

    # Track the best Sutherland state (width, x_min, cutoff, avoided, win_start, win_end) for polishing.
    best_state: tuple[int, int, int, np.ndarray, int, int] | None = None

    scale = k / max(1.0, math.log(k + 2.0))
    cutoff_grid = sorted(
        {
            0,
            max(2, int(scale * 0.12)),
            max(2, int(scale * 0.18)),
            max(2, int(scale * 0.25)),
            max(2, int(scale * 0.35)),
            max(2, int(scale * 0.50)),
            max(2, int(scale * 0.70)),
            max(2, int(scale * 0.95)),
        }
    )
    width_mults = (0.985, 1.00, 1.015, 1.035)

    for w_mult in width_mults:
        width = max(2 * k, int(base_res.diameter * w_mult))
        for cutoff in cutoff_grid:
            for shift_frac in extra_shifts:
                x_min = -(width // 2) + int(width * shift_frac)
                res = _run_sutherland_with_residues(
                    k=k,
                    width=width,
                    x_min=x_min,
                    prime_cutoff=cutoff,
                    primes_le_k=primes_le_k,
                )
                if res is None:
                    continue
                d, norm_arr, avoided, w_start, w_end = res
                if d < best_diam or (best_state is None and d <= best_diam):
                    if d < best_diam:
                        best_diam = d
                        best_tuple = norm_arr
                        best_strategy = (
                            f"sutherland_multi_offset(W={width}, x_min={x_min}, cutoff={cutoff})"
                        )
                    best_state = (width, x_min, cutoff, avoided, w_start, w_end)

    swaps_accepted = 0
    if best_state is not None and n_polish_primes > 0:
        width, x_min, cutoff, avoided, w_start, w_end = best_state
        cutoff_idx = int(np.searchsorted(primes_le_k, cutoff, side="right"))
        # Select primes surrounding `cutoff` (where fixed-0 transitions to greedy) plus a few
        # top primes right below cutoff.
        lo_i = max(0, cutoff_idx - n_polish_primes // 2)
        hi_i = min(int(primes_le_k.size), lo_i + n_polish_primes)
        polish_indices = list(range(lo_i, hi_i))

        p_diam, p_tuple, swaps_accepted = _residue_swap_polish(
            k=k,
            width=width,
            x_min=x_min,
            primes_le_k=primes_le_k,
            avoided=avoided.copy(),
            current_diam=best_diam,
            current_tuple=best_tuple,
            win_start=w_start,
            win_end=w_end,
            polish_prime_indices=polish_indices,
            max_rounds=max_polish_rounds,
        )
        if p_diam < best_diam:
            best_diam = p_diam
            best_tuple = p_tuple
            best_strategy = f"{best_strategy}+residue_swap_polish(swaps={swaps_accepted})"

    admissible, blocking = verify_admissible_large_k(best_tuple)
    elapsed = time.perf_counter() - t0
    return PolishedTupleResult(
        k=k,
        diameter=best_diam,
        admissible=admissible,
        blocking_primes=blocking,
        best_tuple=best_tuple.tolist(),
        baseline_sutherland_diameter=base_res.diameter,
        improvement_over_sutherland=base_res.diameter - best_diam,
        swaps_accepted=swaps_accepted,
        strategy=best_strategy,
        elapsed_seconds=elapsed,
    )
