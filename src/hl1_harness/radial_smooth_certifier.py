"""Phase 11 Workstream 1 ("KAIOKEN x100"): Radial-Tilted Non-Separable Large-k Sieve
+ Smooth-Moduli (theta = 0.525) Outward-Rounded Certifier.

Provides 100% rigorous outward-rounded `mpmath.iv` certification for the non-separable
radial-weighted Maynard-Tao sieve functional M_k(F) = k * J_k(F) / I_k(F) on the simplex
sum_{i=1}^k t_i <= 1, paired with a Smooth-Moduli Level-of-Distribution Registry
(BV, Zhang 2014, Polymath8a 2014, Stadlmann 2023 theta = 21/40 = 0.525, EH) and a
certified H_2 = liminf_{n -> infty} (p_{n+2} - p_n) record pusher.

Mathematical Framework
----------------------
Consider the non-separable radial-weighted ansatz on [0, T]^k:
    F(t_1, ..., t_k) = (1 + rho * (1 - sum_{i=1}^k t_i))
                       * (prod_{i=1}^k g(t_i)) * 1_{sum_{i=1}^k t_i <= 1},
where rho >= 0 and g(t) = exp(-B * t) * (1 + A * t)^{-beta} * 1_{[0, T]}(t) with exact
rational `Fraction` parameters A > 0, B >= 0, beta > 0, 0 < T < 1.

Let X_1, ..., X_k be i.i.d. random variables on [0, T] with density
    p(t) = g(t)^2 / gamma_2,    gamma_2 = int_0^T g(t)^2 dt,
and let S_n = sum_{i=1}^n X_i.

1. **Numerator J_k(F) via Radialized Inner Integral W_rho(u) and Lemma 1 (Layer-Cake)**:
   For fixed s = S_{k-1} <= 1 with u = 1 - s in [0, 1], the inner integral is:
       W_rho(u) := int_0^{min(T, u)} (1 + rho * (u - t)) * g(t) dt
                 = (1 + rho * u) * G(min(u, T)) - rho * H(min(u, T)),
   where G(x) = int_0^x g(t) dt and H(x) = int_0^x t * g(t) dt.
   Because
       W_rho'(u) = g(u) * 1_{u < T} + rho * G(min(u, T)) > 0   for u in (0, 1),
   W_rho(u) is **strictly increasing** and positive on (0, 1]. Hence Pointwise Layer-Cake
   Monotonicity (Lemma 1) holds verbatim on W_rho(u)^2: for any 0 < u_1 < ... < u_M <= 1
   and valid monotone non-increasing lower bounds q_m <= P(S_{k-1} <= 1 - u_m),
       J_k(F) / gamma_2^{k-1} = E[W_rho(1 - S_{k-1})^2 * 1_{S_{k-1} <= 1}]
                              >= W_lo(u_M)^2 * q_M + sum_{m=1}^{M-1} W_lo(u_m)^2 * (q_m - q_{m+1}),
   where each W_lo(u_m) <= W_rho(u_m) is certified in outward-rounded `mpmath.iv` using
   exact closed-form `_power_integral_iv` / `_t_power_integral_iv` primitives and provable
   convexity tangent/secant bounds on exp(-B * t).

2. **Denominator I_k(F) via Exact Radial Layer-Cake Upper Bound**:
   We have:
       I_k(F) / gamma_2^k = E[(1 + rho * (1 - S_k))^2 * 1_{S_k <= 1}].
   For rho = 0, this equals P(S_k <= 1) <= P_denom_hi, reducing identically to
   `certify_denom_tight_layercake_iv`.
   For rho > 0, let 0 = v_0 < v_1 < ... < v_L = 1 be an exact rational partition of [0, 1]
   and set a_l = (1 + rho * v_l)^2 (strictly increasing from a_0 = 1 to a_L = (1 + rho)^2).
   Pointwise for every s >= 0 (with v = 1 - s on [0, 1]):
       (1 + rho * (1 - s))^2 * 1_{s <= 1}
           <= a_1 * 1_{s <= 1} + sum_{l=1}^{L-1} (a_{l+1} - a_l) * 1_{s <= 1 - v_l}.
   Since a_1 > 0 and a_{l+1} - a_l > 0, taking expectations and substituting provable
   outward-rounded upper bounds P_hi(1 - v_l) >= P(S_k <= 1 - v_l) (from Shevtsova's
   Berry-Esseen C_BE = 0.4748 and tilted left-Chernoff bounds) gives the tight rigorous
   upper bound:
       D_{rho, hi} = a_1 * P_hi(1) + sum_{l=1}^{L-1} (a_{l+1} - a_l) * P_hi(1 - v_l).

3. **Smooth-Moduli Level-of-Distribution Thresholds & Soundness Caveat**:
   Under an unrestricted level of distribution theta, an admissible k-tuple yields infinitely
   many m-tuples of primes (hence H_{m-1} <= diam(H)) whenever:
       M_k(F) > 2 * (m - 1) / theta.
   - Classical Bombieri-Vinogradov (`BV`, theta = 1/2, threshold 8 for m = 3) applies
     unconditionally to ALL moduli and therefore has ZERO smooth-support caveat when applied
     to an unrestricted Maynard-Tao functional M_k(F).
   - By contrast, Zhang (2014), Polymath8a (2014), and Stadlmann (2023, theta = 21/40 = 0.525,
     arXiv:2309.00425) prove theta > 1/2 ONLY for varpi-smooth moduli. Applying the threshold
     2*(m-1)/theta (= 160/21 ~= 7.619048 for m = 3) directly to an unrestricted Maynard-Tao
     functional M_k(F) does NOT yield an unconditional full-moduli theorem unless the sieve
     weights are restricted to smooth moduli (incurring a smooth-support efficiency loss).
     Every certification output carries explicit `soundness_classification` and
     `smooth_support_caveat` metadata so smooth-moduli results are never mislabeled.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from mpmath import iv
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri

from hl1_harness.denom_tight_h2 import (
    SHEVTSOVA_C_BE_FLOAT,
    SHEVTSOVA_C_BE_FRAC,
    _exp_mills_upper_iv,
    _tilted_moments_iv,
    norm_cdf_iv,
)
from hl1_harness.interval_certifier import _exact_to_iv
from hl1_harness.large_k_tuples import (
    LargeKCompressionResult,
    LargeKTupleCompressor,
    verify_admissible_large_k,
)
from hl1_harness.multipole_interval_sieve import (
    _format_decimal_param,
    _iv_endpoint_str,
    _power_integral_iv,
    _t_power_integral_iv,
)
from hl1_harness.piecewise_h2_pusher import (
    _build_hybrid_grid_fractions,
    _to_fraction,
)


# ---------------------------------------------------------------------------
# 1. Smooth-Moduli (theta) Level-of-Distribution Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SmoothModuliRegime:
    """Level-of-distribution regime for Maynard-Tao / smooth-moduli prime-gap bounds."""

    name: str
    theta: Fraction
    unconditional: bool
    citation: str
    notes: str
    requires_smooth_sieve_support: bool = False

    @property
    def theta_float(self) -> float:
        return float(self.theta)

    @property
    def soundness_classification(self) -> str:
        """Classify the soundness of applying this regime's threshold to an unrestricted M_k(F)."""
        if self.unconditional and not self.requires_smooth_sieve_support:
            return "unconditional_classical_BV"
        if self.unconditional and self.requires_smooth_sieve_support:
            return "unconditional_requires_smooth_support_sieve"
        if self.name == "EH":
            return "conditional_EH"
        return "conditional_unrestricted_level_of_distribution"

    @property
    def smooth_support_caveat(self) -> str | None:
        """Explicit soundness caveat when theta > 1/2 holds only for smooth moduli.

        Returns None for classical Bombieri-Vinogradov (`BV`, theta = 1/2, threshold 8)
        and other regimes that do not restrict to smooth moduli.
        """
        if not self.requires_smooth_sieve_support:
            return None
        return (
            f"Smooth-moduli soundness caveat ({self.name}, theta={self.theta}): "
            "this level-of-distribution bound is proved unconditionally ONLY for "
            "varpi-smooth moduli, not all moduli. Applying 2*(m-1)/theta directly to an "
            "unrestricted Maynard-Tao sieve functional M_k(F) is NOT an unconditional "
            "full-moduli theorem unless either (a) the sieve weights are restricted to "
            "smooth moduli (incurring a smooth-support efficiency loss) or (b) an "
            "unrestricted level-of-distribution hypothesis at theta is assumed."
        )

    def threshold_fraction(self, m: int = 3) -> Fraction:
        """Exact Maynard-Tao threshold 2*(m - 1)/theta required for H_{m-1}."""
        if m < 2:
            raise ValueError("m must be >= 2.")
        return Fraction(2 * (m - 1), 1) / self.theta

    def threshold_float(self, m: int = 3) -> float:
        return float(self.threshold_fraction(m))

    def to_dict(self, m: int = 3) -> dict[str, Any]:
        tf = self.threshold_fraction(m)
        return {
            "name": self.name,
            "theta": str(self.theta),
            "theta_float": self.theta_float,
            "unconditional": self.unconditional,
            "requires_smooth_sieve_support": self.requires_smooth_sieve_support,
            "soundness_classification": self.soundness_classification,
            "smooth_support_caveat": self.smooth_support_caveat,
            "citation": self.citation,
            "notes": self.notes,
            "m": m,
            "threshold_fraction": str(tf),
            "threshold_float": float(tf),
        }


SMOOTH_MODULI_REGIMES: dict[str, SmoothModuliRegime] = {
    "BV": SmoothModuliRegime(
        name="BV",
        theta=Fraction(1, 2),
        unconditional=True,
        citation="Bombieri (1965), Vinogradov (1965)",
        notes=(
            "Classical Bombieri-Vinogradov theorem for ALL moduli; threshold 4*(m-1) "
            "(= 8 for m=3). Zero smooth-support caveat."
        ),
        requires_smooth_sieve_support=False,
    ),
    "Zhang_2014": SmoothModuliRegime(
        name="Zhang_2014",
        theta=Fraction(293, 584),
        unconditional=True,
        citation="Zhang (2014), Annals of Mathematics 179(3), 1121-1174",
        notes=(
            "First unconditional breakthrough beyond theta = 1/2 (1/2 + 1/584) for "
            "varpi-smooth moduli only; requires smooth-support sieve weights."
        ),
        requires_smooth_sieve_support=True,
    ),
    "Polymath8a_2014": SmoothModuliRegime(
        name="Polymath8a_2014",
        theta=Fraction(157, 300),
        unconditional=True,
        citation="Polymath8a (2014), Algebra & Number Theory 8(9), 2067-2199",
        notes=(
            "Optimized smooth-moduli exponent 1/2 + 7/300 = 157/300 (~0.523333) for "
            "varpi-smooth moduli only; requires smooth-support sieve weights."
        ),
        requires_smooth_sieve_support=True,
    ),
    "Stadlmann_2023": SmoothModuliRegime(
        name="Stadlmann_2023",
        theta=Fraction(21, 40),
        unconditional=True,
        citation="Stadlmann (2023), arXiv:2309.00425",
        notes=(
            "Unconditional smooth-moduli level of distribution theta = 0.525 = 21/40 "
            "for varpi-smooth moduli only (requires smooth-support sieve weights); "
            "nominal threshold 2*(m-1)/theta = 80*(m-1)/21 (= 160/21 ~= 7.619048 for m=3)."
        ),
        requires_smooth_sieve_support=True,
    ),
    "EH": SmoothModuliRegime(
        name="EH",
        theta=Fraction(1, 1),
        unconditional=False,
        citation="Elliott-Halberstam Conjecture (1968)",
        notes="Conjectural full level of distribution theta = 1 for all moduli; threshold 2*(m-1) (= 4 for m=3).",
        requires_smooth_sieve_support=False,
    ),
}


def get_smooth_moduli_regime(name: str) -> SmoothModuliRegime:
    """Look up a registered smooth-moduli regime by name."""
    if name not in SMOOTH_MODULI_REGIMES:
        valid = ", ".join(SMOOTH_MODULI_REGIMES.keys())
        raise KeyError(f"Unknown smooth-moduli regime '{name}'. Valid regimes: {valid}")
    return SMOOTH_MODULI_REGIMES[name]


def effective_smooth_threshold(
    regime: str | SmoothModuliRegime,
    m: int = 3,
    smooth_loss_factor: Fraction | str | float = Fraction(1, 1),
) -> Fraction:
    """Compute the effective unrestricted-functional threshold accounting for smooth-support loss.

    For classical Bombieri-Vinogradov (`BV`, theta = 1/2, threshold 8 for m = 3) and other
    regimes with `requires_smooth_sieve_support=False`, there is ZERO smooth-support caveat
    or efficiency loss, so this returns the exact base threshold `2*(m - 1)/theta` unchanged.

    For smooth-moduli regimes (`Zhang_2014`, `Polymath8a_2014`, `Stadlmann_2023`), restricting
    Maynard-Tao sieve weights to varpi-smooth moduli incurs a smooth-support efficiency factor
    `smooth_loss_factor` in (0, 1] relative to the unrestricted functional M_k(F). Clearing the
    smooth-moduli threshold therefore requires:
        M_k(F) > (2 * (m - 1) / theta) / smooth_loss_factor.
    For example, at Stadlmann's theta = 21/40 (base threshold 160/21), any smooth-support loss
    exceeding 1/21 (~4.76%, i.e. smooth_loss_factor <= 20/21) raises the effective threshold
    to >= 8, eliminating the advantage over classical BV.
    """
    reg = get_smooth_moduli_regime(regime) if isinstance(regime, str) else regime
    loss_f = _to_fraction(smooth_loss_factor)
    if loss_f <= 0 or loss_f > 1:
        raise ValueError("smooth_loss_factor must lie in (0, 1].")
    base = reg.threshold_fraction(m)
    if not reg.requires_smooth_sieve_support:
        return base
    return base / loss_f


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Power Integrals & Radialized Inner Integral W_rho(u)
# ---------------------------------------------------------------------------


def _precompute_radial_power_moments_iv(
    grid_fracs: list[Fraction],
    A_iv: Any,
    beta_f: Fraction,
    beta_iv: Any,
) -> dict[str, Any]:
    """Precompute exact closed-form integrals on each subinterval [t_j, t_{j+1}]:
        pb1(j) = int (1 + A*t)^{-beta} dt
        qb1(j) = int t * (1 + A*t)^{-beta} dt
        rb1(j) = int t^2 * (1 + A*t)^{-beta} dt    (for exact secant/tangent on H(u) = int t*g(t) dt)
        I_p(j) = int t^p * (1 + A*t)^{-2*beta} dt  for p = 0, 1, 2, 3.
    """
    N = len(grid_fracs) - 1
    one = iv.mpf(1)
    two = iv.mpf(2)
    half = one / two
    inv_A = one / A_iv

    two_beta_f = 2 * beta_f
    two_beta_iv = two * beta_iv
    tb_m1_f = two_beta_f - 1
    tb_m1_iv = two_beta_iv - one
    tb_m2_f = two_beta_f - 2
    tb_m2_iv = two_beta_iv - two
    tb_m3_f = two_beta_f - 3
    tb_m3_iv = two_beta_iv - iv.mpf(3)

    b_m1_f = beta_f - 1
    b_m1_iv = beta_iv - one

    ts_iv = [_exact_to_iv(tf) for tf in grid_fracs]
    hs_iv = [ts_iv[j + 1] - ts_iv[j] for j in range(N)]
    tms_iv = [ts_iv[j] + half * hs_iv[j] for j in range(N)]

    pb1_list: list[Any] = []
    qb1_list: list[Any] = []
    rb1_list: list[Any] = []
    I0_list: list[Any] = []
    I1_list: list[Any] = []
    I2_list: list[Any] = []
    I3_list: list[Any] = []

    for j in range(N):
        u0 = one + A_iv * ts_iv[j]
        u1 = one + A_iv * ts_iv[j + 1]

        pb1 = _power_integral_iv(beta_f, beta_iv, A_iv, u0, u1)
        qb1 = _t_power_integral_iv(beta_f, beta_iv, A_iv, u0, u1, pb1)
        pb1_m1 = _power_integral_iv(b_m1_f, b_m1_iv, A_iv, u0, u1)
        qb1_m1 = _t_power_integral_iv(b_m1_f, b_m1_iv, A_iv, u0, u1, pb1_m1)
        rb1 = (qb1_m1 - qb1) * inv_A

        pb1_list.append(pb1)
        qb1_list.append(qb1)
        rb1_list.append(rb1)

        p0 = _power_integral_iv(two_beta_f, two_beta_iv, A_iv, u0, u1)
        p1 = _power_integral_iv(tb_m1_f, tb_m1_iv, A_iv, u0, u1)
        p2 = _power_integral_iv(tb_m2_f, tb_m2_iv, A_iv, u0, u1)
        p3 = _power_integral_iv(tb_m3_f, tb_m3_iv, A_iv, u0, u1)

        i1_a = (p1 - p0) * inv_A
        i1_am1 = (p2 - p1) * inv_A
        i1_am2 = (p3 - p2) * inv_A

        i2_a = (i1_am1 - i1_a) * inv_A
        i2_am1 = (i1_am2 - i1_am1) * inv_A

        i3_a = (i2_am1 - i2_a) * inv_A

        I0_list.append(p0)
        I1_list.append(i1_a)
        I2_list.append(i2_a)
        I3_list.append(i3_a)

    return {
        "N": N,
        "ts": ts_iv,
        "hs": hs_iv,
        "tms": tms_iv,
        "pb1": pb1_list,
        "qb1": qb1_list,
        "rb1": rb1_list,
        "I0": I0_list,
        "I1": I1_list,
        "I2": I2_list,
        "I3": I3_list,
    }


def _compute_G_H_prefixes_iv(
    pre: dict[str, Any],
    B_f: Fraction,
    B_iv: Any,
    *,
    need_upper: bool = True,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Compute provable outward-rounded prefix enclosures at every grid node t_j:
        G_lo[j] <= int_0^{t_j} g(t) dt <= G_hi[j],
        H_lo[j] <= int_0^{t_j} t * g(t) dt <= H_hi[j],
    using midpoint tangent (lower) and linear secant (upper) on convex exp(-B * t).
    """
    N = pre["N"]
    ts = pre["ts"]
    hs = pre["hs"]
    tms = pre["tms"]
    pb1 = pre["pb1"]
    qb1 = pre["qb1"]
    rb1 = pre["rb1"]

    G_lo = [iv.mpf(0)] * (N + 1)
    G_hi = [iv.mpf(0)] * (N + 1)
    H_lo = [iv.mpf(0)] * (N + 1)
    H_hi = [iv.mpf(0)] * (N + 1)

    b_zero = B_f == 0
    c_neg_B = -B_iv
    e_nodes = None if b_zero else [iv.exp(c_neg_B * t) for t in ts]

    for j in range(N):
        p = pb1[j]
        q = qb1[j]
        r = rb1[j]
        if b_zero:
            g_l = p
            g_u = p
            h_l = q
            h_u = q
        else:
            t0 = ts[j]
            tm = tms[j]
            h = hs[j]
            em = iv.exp(c_neg_B * tm)
            # Midpoint tangent lower bound: exp(-B*t) >= exp(-B*tm)*(1 - B*(t - tm))
            g_l = em * (p + c_neg_B * (q - tm * p))
            h_l = em * (q + c_neg_B * (r - tm * q))
            if need_upper:
                assert e_nodes is not None
                e0 = e_nodes[j]
                e1 = e_nodes[j + 1]
                slope = (e1 - e0) / h
                # Linear secant upper bound: exp(-B*t) <= e0 + slope*(t - t0)
                g_u = e0 * p + slope * (q - t0 * p)
                h_u = e0 * q + slope * (r - t0 * q)
            else:
                g_u = g_l
                h_u = h_l

        G_lo[j + 1] = G_lo[j] + iv.mpf(g_l.a)
        G_hi[j + 1] = G_hi[j] + iv.mpf(g_u.b)
        H_lo[j + 1] = H_lo[j] + iv.mpf(h_l.a)
        H_hi[j + 1] = H_hi[j] + iv.mpf(h_u.b)

    return G_lo, G_hi, H_lo, H_hi


def radial_inner_integral_iv(
    u_values: Sequence[Fraction | str | float],
    A: Fraction | str | float,
    B: Fraction | str | float,
    beta: Fraction | str | float,
    T: Fraction | str | float,
    rho: Fraction | str | float,
    *,
    n_lin: int = 256,
    n_log: int = 48,
    dps: int = 45,
) -> list[dict[str, float]]:
    """Evaluate provable outward-rounded mpmath.iv enclosures [W_lo, W_hi] of
        W_rho(u) = int_0^{min(T, u)} (1 + rho * (u - t)) * g(t) dt
                 = (1 + rho * u) * G(min(u, T)) - rho * H(min(u, T))
    at a sequence of points u in (0, 1].
    """
    A_f = _to_fraction(A)
    B_f = _to_fraction(B)
    beta_f = _to_fraction(beta)
    T_f = _to_fraction(T)
    rho_f = _to_fraction(rho)
    if A_f <= 0 or B_f < 0 or beta_f <= 0 or T_f <= 0 or T_f >= 1 or rho_f < 0:
        raise ValueError("Require A > 0, B >= 0, beta > 0, 0 < T < 1, rho >= 0.")

    u_fracs = [_to_fraction(u) for u in u_values]
    for u_f in u_fracs:
        if u_f <= 0 or u_f > 1:
            raise ValueError("All u_values must lie in (0, 1].")

    grid_u = sorted({u_f for u_f in u_fracs if u_f < T_f} | {T_f})
    grid_fracs, _ = _build_hybrid_grid_fractions(T_f, float(A_f), grid_u, n_lin, n_log)
    node_map = {gf: idx for idx, gf in enumerate(grid_fracs)}
    N = len(grid_fracs) - 1

    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        A_iv = _exact_to_iv(A_f)
        B_iv = _exact_to_iv(B_f)
        beta_iv = _exact_to_iv(beta_f)
        rho_iv = _exact_to_iv(rho_f)

        pre = _precompute_radial_power_moments_iv(grid_fracs, A_iv, beta_f, beta_iv)
        G_lo, G_hi, H_lo, H_hi = _compute_G_H_prefixes_iv(pre, B_f, B_iv, need_upper=True)

        out: list[dict[str, float]] = []
        for u_f in u_fracs:
            u_iv = _exact_to_iv(u_f)
            g_idx = N if u_f >= T_f else node_map[u_f]
            g_l = G_lo[g_idx]
            g_u = G_hi[g_idx]
            h_l = H_lo[g_idx]
            h_u = H_hi[g_idx]

            if rho_f == 0:
                w_l = g_l
                w_u = g_u
            else:
                one_plus_ru = one + rho_iv * u_iv
                w_l_raw = one_plus_ru * g_l - rho_iv * h_u
                # W_rho(u) >= G(min(u, T)) always for rho >= 0
                w_l = iv.mpf(max(w_l_raw.a, g_l.a))
                w_u = iv.mpf((one_plus_ru * g_u - rho_iv * h_l).b)

            out.append(
                {
                    "u": float(u_f),
                    "G_lo": float(g_l.a),
                    "G_hi": float(g_u.b),
                    "H_lo": float(h_l.a),
                    "H_hi": float(h_u.b),
                    "W_lo": float(w_l.a),
                    "W_hi": float(w_u.b),
                }
            )
        return out
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 3. Radial-Tilted Non-Separable Outward-Rounded Certifier
# ---------------------------------------------------------------------------


@dataclass
class RadialSmoothCertResult:
    """Certified outward-rounded mpmath.iv lower bound for the radial-tilted sieve."""

    k: int
    regime: str
    theta_str: str
    m: int
    A_str: str
    B_str: str
    beta_str: str
    T_str: str
    rho_str: str
    eta_denom_str: str
    n_layers: int
    n_denom_layers: int
    n_unique_thetas: int
    n_subintervals: int
    dps: int
    threshold_str: str
    threshold: float
    gamma1_lo: str
    H_T_hi: str
    W_T_lo: str
    gamma2_lo: str
    gamma2_hi: str
    k_mu_lo: float
    k_mu_hi: float
    be_err_k_hi: float
    P_denom_be_hi: float
    P_denom_chernoff_hi: float
    P_denom_hi: float
    D_rho_naive_hi: float
    D_rho_hi: float
    D_rho_hi_str: str
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_above_threshold: bool
    elapsed_seconds: float
    diagnostics: list[str]
    soundness_classification: str = "unconditional_classical_BV"
    smooth_support_caveat: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_denom_v_grid_fractions(
    n_denom_layers: int,
    T_f: Fraction,
) -> list[Fraction]:
    """Build exact rational partition 0 = v_0 < v_1 < ... < v_L = 1 for the radial denominator.

    Concentrates resolution in [0, min(0.5, 4*T)] where 1 - S_k has almost all its mass,
    plus coarse tail steps out to v_L = 1.
    """
    if n_denom_layers < 4:
        n_denom_layers = 4
    v_mid_float = min(0.5, max(0.05, 4.0 * float(T_f)))
    n_dense = max(4, (3 * n_denom_layers) // 4)
    n_tail = max(2, n_denom_layers - n_dense)

    pts: set[Fraction] = {Fraction(0), Fraction(1)}
    for i in range(1, n_dense + 1):
        val = v_mid_float * (i / n_dense)
        f = _to_fraction(_format_decimal_param(val, 6))
        if Fraction(0) < f < Fraction(1):
            pts.add(f)
    for i in range(1, n_tail):
        val = v_mid_float + (1.0 - v_mid_float) * (i / n_tail)
        f = _to_fraction(_format_decimal_param(val, 6))
        if Fraction(0) < f < Fraction(1):
            pts.add(f)
    return sorted(pts)


def certify_radial_tilted_iv(
    k: int,
    A: Fraction | str | float,
    B: Fraction | str | float,
    beta: Fraction | str | float,
    T: Fraction | str | float,
    layer_u: Sequence[Fraction | str | float],
    layer_theta: Sequence[Fraction | str | float],
    *,
    rho: Fraction | str | float = 0,
    regime: str = "Stadlmann_2023",
    m: int = 3,
    threshold: Fraction | str | float | None = None,
    eta_denom: Fraction | str | float = 0,
    denom_v_grid: Sequence[Fraction | str | float] | None = None,
    denom_etas: Sequence[Fraction | str | float] | None = None,
    n_denom_layers: int = 24,
    use_tilted_be: bool = True,
    use_be_num_floor: bool = True,
    n_lin: int = 384,
    n_log: int = 48,
    dps: int = 45,
) -> RadialSmoothCertResult:
    """100% rigorous outward-rounded mpmath.iv certifier for the radial-tilted ansatz:
        F(t_1, ..., t_k) = (1 + rho * (1 - sum t_i)) * (prod g(t_i)) * 1_{sum t_i <= 1},
        g(t) = exp(-B * t) * (1 + A * t)^{-beta} * 1_{[0, T]}(t).

    - When rho = 0 and layer_u[-1] = T, reduces identically to
      `certify_denom_tight_layercake_iv`.
    - When rho > 0, bounds BOTH the radialized numerator inner integral
      W_rho(u) = (1 + rho*u)*G(min(u, T)) - rho*H(min(u, T)) (strictly increasing in u)
      and the radialized denominator E[(1 + rho*(1 - S_k))^2 1_{S_k <= 1}] via exact
      layer-cake summation by parts in outward-rounded `mpmath.iv`.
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

    reg_obj = get_smooth_moduli_regime(regime)
    thresh_f = reg_obj.threshold_fraction(m) if threshold is None else _to_fraction(threshold)
    thresh_float = float(thresh_f)

    A_f = _to_fraction(A)
    B_f = _to_fraction(B)
    beta_f = _to_fraction(beta)
    T_f = _to_fraction(T)
    rho_f = _to_fraction(rho)
    eta_f = _to_fraction(eta_denom)

    if A_f <= 0 or B_f < 0 or beta_f <= 0 or T_f <= 0 or T_f >= 1:
        raise ValueError("Require A > 0, B >= 0, beta > 0, 0 < T < 1.")
    if rho_f < 0:
        raise ValueError("Require rho >= 0.")
    if eta_f < 0:
        raise ValueError("Require eta_denom >= 0.")

    u_fracs = [_to_fraction(u) for u in layer_u]
    th_fracs = [_to_fraction(th) for th in layer_theta]
    for idx in range(len(u_fracs)):
        if u_fracs[idx] <= 0 or u_fracs[idx] > 1:
            raise ValueError("All layer_u must lie in (0, 1].")
        if rho_f == 0 and u_fracs[idx] > T_f:
            raise ValueError("When rho = 0, all layer_u must lie in (0, T].")
        if idx > 0 and u_fracs[idx] <= u_fracs[idx - 1]:
            raise ValueError("layer_u must be strictly increasing.")
        if th_fracs[idx] < 0:
            raise ValueError("All layer_theta must be >= 0.")

    # Build hybrid grid on [0, T] containing every layer node u_m <= T plus T itself.
    grid_u_inside = sorted({u_f for u_f in u_fracs if u_f < T_f} | {T_f})
    grid_fracs, _ = _build_hybrid_grid_fractions(
        T_frac=T_f,
        A_ref=float(A_f),
        layer_u_fracs=grid_u_inside,
        n_lin=n_lin,
        n_log=n_log,
    )
    node_map = {gf: idx for idx, gf in enumerate(grid_fracs)}
    N = len(grid_fracs) - 1

    # Radial denominator partition 0 = v_0 < v_1 < ... < v_L = 1 (only needed if rho > 0).
    if rho_f > 0:
        if denom_v_grid is None:
            v_fracs = _build_denom_v_grid_fractions(n_denom_layers, T_f)
        else:
            v_fracs = [_to_fraction(v) for v in denom_v_grid]
            if len(v_fracs) < 2 or v_fracs[0] != 0 or v_fracs[-1] != 1:
                raise ValueError("denom_v_grid must start at 0, end at 1, and have >= 2 points.")
            for i in range(1, len(v_fracs)):
                if v_fracs[i] <= v_fracs[i - 1]:
                    raise ValueError("denom_v_grid must be strictly increasing.")
        n_den_layers = len(v_fracs) - 1
    else:
        v_fracs = [Fraction(0), Fraction(1)]
        n_den_layers = 1

    old_dps = iv.dps
    iv.dps = dps
    try:
        one = iv.mpf(1)
        two = iv.mpf(2)
        c_be_iv = _exact_to_iv(SHEVTSOVA_C_BE_FRAC)

        A_iv = _exact_to_iv(A_f)
        B_iv = _exact_to_iv(B_f)
        beta_iv = _exact_to_iv(beta_f)
        T_iv = _exact_to_iv(T_f)
        rho_iv = _exact_to_iv(rho_f)
        k_iv = iv.mpf(k)
        km1_iv = iv.mpf(k - 1)
        sqrt_k = iv.sqrt(k_iv)
        sqrt_km1 = iv.sqrt(km1_iv)

        pre = _precompute_radial_power_moments_iv(grid_fracs, A_iv, beta_f, beta_iv)
        G_lo, _, _, H_hi = _compute_G_H_prefixes_iv(pre, B_f, B_iv, need_upper=(rho_f > 0))

        # Base (un-tilted) moments of X ~ g(t)^2 / gamma_2
        b_zero = B_f == 0
        base_mom = _tilted_moments_iv(-two * B_iv, pre, is_zero_exp=b_zero)
        if not base_mom["valid"] or G_lo[N].a <= 0:
            elapsed = time.perf_counter() - t_start
            return RadialSmoothCertResult(
                k=k,
                regime=regime,
                theta_str=str(reg_obj.theta),
                m=m,
                A_str=str(A_f),
                B_str=str(B_f),
                beta_str=str(beta_f),
                T_str=str(T_f),
                rho_str=str(rho_f),
                eta_denom_str=str(eta_f),
                n_layers=len(u_fracs),
                n_denom_layers=n_den_layers,
                n_unique_thetas=len({th for th in th_fracs if th > 0}),
                n_subintervals=N,
                dps=dps,
                threshold_str=str(thresh_f),
                threshold=thresh_float,
                gamma1_lo="0",
                H_T_hi="0",
                W_T_lo="0",
                gamma2_lo="0",
                gamma2_hi="0",
                k_mu_lo=0.0,
                k_mu_hi=0.0,
                be_err_k_hi=1.0,
                P_denom_be_hi=1.0,
                P_denom_chernoff_hi=1.0,
                P_denom_hi=1.0,
                D_rho_naive_hi=float((1 + rho_f) ** 2),
                D_rho_hi=float((1 + rho_f) ** 2),
                D_rho_hi_str=str(float((1 + rho_f) ** 2)),
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                elapsed_seconds=elapsed,
                diagnostics=["Non-positive enclosure endpoint; increase n_lin or dps."],
                soundness_classification=reg_obj.soundness_classification,
                smooth_support_caveat=reg_obj.smooth_support_caveat,
            )

        gamma2_iv = base_mom["Z_iv"]
        gamma2_lo_iv = iv.mpf(gamma2_iv.a)
        gamma2_hi_iv = iv.mpf(gamma2_iv.b)
        mu_iv = base_mom["mu_iv"]
        sigma_iv = base_mom["sigma_iv"]
        rho3_hi_iv = base_mom["rho3_hi_iv"]

        # Un-tilted Berry-Esseen errors for n = k and n = k - 1
        sig_lo_cubed = iv.mpf(sigma_iv.a) ** 3
        eps_be_k_iv = iv.mpf((c_be_iv * rho3_hi_iv / (sig_lo_cubed * sqrt_k)).b)
        eps_be_km1_iv = iv.mpf((c_be_iv * rho3_hi_iv / (sig_lo_cubed * sqrt_km1)).b)

        # Helper for left-tilted moments cache (shared across all denominator layers!)
        left_cache: dict[Fraction, dict[str, Any]] = {}

        def _get_left_tilt(e_f: Fraction) -> dict[str, Any]:
            if e_f not in left_cache:
                e_iv = _exact_to_iv(e_f)
                lm = _tilted_moments_iv(-e_iv - two * B_iv, pre, is_zero_exp=False)
                if lm["valid"]:
                    mgf_l_hi = iv.mpf((iv.mpf(lm["Z_iv"].b) / gamma2_lo_iv).b)
                    eps_lt = iv.mpf(
                        (
                            c_be_iv
                            * lm["rho3_hi_iv"]
                            / ((iv.mpf(lm["sigma_iv"].a) ** 3) * sqrt_k)
                        ).b
                    )
                    left_cache[e_f] = {
                        "valid": True,
                        "e_iv": e_iv,
                        "log_mgf_hi": iv.mpf(iv.log(mgf_l_hi).b),
                        "mu_iv": lm["mu_iv"],
                        "sigma_iv": lm["sigma_iv"],
                        "eps_lt": eps_lt,
                        "a_lt": e_iv * lm["sigma_iv"] * sqrt_k,
                    }
                else:
                    left_cache[e_f] = {"valid": False}
            return left_cache[e_f]

        def _p_sk_le_upper(x_iv: Any, cand_etas: Sequence[Fraction]) -> tuple[Any, Any, Any]:
            """Provable outward-rounded upper bound on P(S_k <= x) using BE + left-Chernoff."""
            z_d = (x_iv - k_iv * mu_iv) / (sigma_iv * sqrt_k)
            p_be = norm_cdf_iv(z_d) + eps_be_k_iv
            p_be_mpf = p_be.b if p_be.b < 1 else one.b

            p_ch_mpf = one.b
            for e_f in cand_etas:
                if e_f <= 0:
                    continue
                lt = _get_left_tilt(e_f)
                if not lt["valid"]:
                    continue
                e_iv = lt["e_iv"]
                log_p_l = e_iv * x_iv + k_iv * lt["log_mgf_hi"]
                if log_p_l.b < 0:
                    fac_l = one
                    if use_tilted_be:
                        z0_l = (x_iv - k_iv * lt["mu_iv"]) / (lt["sigma_iv"] * sqrt_k)
                        mills_l = _exp_mills_upper_iv(lt["a_lt"], -z0_l, None)
                        cand_l = mills_l + two * lt["eps_lt"]
                        if cand_l.b < 1:
                            fac_l = iv.mpf(cand_l.b)
                    p_l_iv = iv.exp(iv.mpf(log_p_l.b)) * fac_l
                    if p_l_iv.b < p_ch_mpf:
                        p_ch_mpf = p_l_iv.b

            return min(one.b, p_be_mpf, p_ch_mpf), p_be_mpf, p_ch_mpf

        # --- Denominator Upper Bound D_rho_hi >= E[(1 + rho*(1 - S_k))^2 1_{S_k <= 1}] ---
        base_eta_list: list[Fraction] = [eta_f] if eta_f > 0 else []
        p_denom_hi_mpf, p_den_be_hi_mpf, p_den_ch_hi_mpf = _p_sk_le_upper(one, base_eta_list)
        p_denom_hi_iv = iv.mpf(p_denom_hi_mpf)

        d_rho_naive_iv = ((one + rho_iv) ** 2) * p_denom_hi_iv
        if rho_f == 0:
            d_rho_hi_iv = p_denom_hi_iv
        else:
            # Candidate left-tilt etas for tighter tail decay on P(S_k <= 1 - v_l)
            if denom_etas is not None:
                rad_etas = sorted({_to_fraction(e) for e in denom_etas if _to_fraction(e) > 0})
            else:
                rad_etas = sorted(
                    {
                        *(base_eta_list),
                        Fraction(5),
                        Fraction(15),
                        Fraction(35),
                        Fraction(80),
                    }
                )
            # Compute P_hi(1 - v_l) for l = 0, ..., L - 1, enforcing monotone non-increasing
            # (valid because 1 - v_l is strictly decreasing in l, so P(S_k <= 1 - v_l) decreases).
            p_v_hi: list[Any] = [p_denom_hi_iv]
            for l_idx in range(1, n_den_layers):
                x_l_iv = one - _exact_to_iv(v_fracs[l_idx])
                p_l_mpf, _, _ = _p_sk_le_upper(x_l_iv, rad_etas)
                prev_mpf = p_v_hi[-1].b
                p_v_hi.append(iv.mpf(min(prev_mpf, p_l_mpf)))

            # Exact radial layer-cake upper bound:
            #   a_l = (1 + rho * v_l)^2,  l = 0..L
            #   E[(1 + rho*(1 - S_k))^2 1_{S_k <= 1}]
            #     <= a_1 * P_hi(1) + sum_{l=1}^{L-1} (a_{l+1} - a_l) * P_hi(1 - v_l)
            a_vals = [(one + rho_iv * _exact_to_iv(vf)) ** 2 for vf in v_fracs]
            d_sum = iv.mpf(a_vals[1].b) * p_v_hi[0]
            for l_idx in range(1, n_den_layers):
                da_iv = a_vals[l_idx + 1] - a_vals[l_idx]
                if da_iv.b > 0:
                    d_sum = d_sum + iv.mpf(da_iv.b) * p_v_hi[l_idx]
            d_rho_hi_iv = iv.mpf(min(d_sum.b, d_rho_naive_iv.b))

        # --- Numerator Layer-Cake Lower Bound on W_rho(1 - S_{k-1})^2 ---
        tilt_cache: dict[Fraction, dict[str, Any]] = {}
        q_lo_list: list[Any] = []
        W_layer_lo_list: list[Any] = []

        for u_f, th_f in zip(u_fracs, th_fracs):
            u_iv = _exact_to_iv(u_f)
            g_idx = N if u_f >= T_f else node_map[u_f]
            g_l = G_lo[g_idx]
            if rho_f == 0:
                w_l = iv.mpf(g_l.a)
            else:
                h_u = H_hi[g_idx]
                w_l_raw = (one + rho_iv * u_iv) * g_l - rho_iv * h_u
                # W_rho(u) >= G(min(u, T)) always for rho >= 0
                w_l = iv.mpf(max(w_l_raw.a, g_l.a))
            # Enforce monotone non-decreasing W_lo across increasing u_m
            # (valid since W_rho(u) is strictly increasing: max_{j<=m} w_j <= W_rho(u_m)).
            if W_layer_lo_list and w_l.a < W_layer_lo_list[-1].a:
                w_l = W_layer_lo_list[-1]
            W_layer_lo_list.append(w_l)

            thresh_iv = one - u_iv

            # Candidate 1: un-tilted Berry-Esseen floor
            q_best = iv.mpf(0)
            if use_be_num_floor:
                z_m = (thresh_iv - km1_iv * mu_iv) / (sigma_iv * sqrt_km1)
                q_be_cand = norm_cdf_iv(z_m) - eps_be_km1_iv
                if q_be_cand.a > q_best.a:
                    q_best = iv.mpf(q_be_cand.a)

            # Candidate 2: Chernoff / Tilted Berry-Esseen (Bahadur-Rao) bound
            if th_f > 0:
                if th_f not in tilt_cache:
                    th_iv = _exact_to_iv(th_f)
                    c_tilt = th_iv - two * B_iv
                    tmom = _tilted_moments_iv(c_tilt, pre, is_zero_exp=(th_f == 2 * B_f))
                    if tmom["valid"]:
                        mgf_hi = iv.mpf((iv.mpf(tmom["Z_iv"].b) / gamma2_lo_iv).b)
                        eps_t = iv.mpf(
                            (
                                c_be_iv
                                * tmom["rho3_hi_iv"]
                                / ((iv.mpf(tmom["sigma_iv"].a) ** 3) * sqrt_km1)
                            ).b
                        )
                        a_iv = th_iv * tmom["sigma_iv"] * sqrt_km1
                        tilt_cache[th_f] = {
                            "valid": True,
                            "th_iv": th_iv,
                            "log_mgf_hi": iv.mpf(iv.log(mgf_hi).b),
                            "mu_iv": tmom["mu_iv"],
                            "sigma_iv": tmom["sigma_iv"],
                            "eps_t": eps_t,
                            "a_iv": a_iv,
                        }
                    else:
                        tilt_cache[th_f] = {"valid": False}

                tc = tilt_cache[th_f]
                if tc["valid"]:
                    th_iv = tc["th_iv"]
                    log_p_base = -th_iv * thresh_iv + km1_iv * tc["log_mgf_hi"]
                    fac_hi = one

                    if use_tilted_be:
                        a_iv = tc["a_iv"]
                        eps_t = tc["eps_t"]
                        z0_iv = (thresh_iv - km1_iv * tc["mu_iv"]) / (tc["sigma_iv"] * sqrt_km1)
                        eps_f = float(eps_t.b)
                        if eps_f < 0.49:
                            z1_float = max(float(z0_iv.b), float(ndtri(1.0 - eps_f)))
                            z1_scaled = math.ceil(z1_float * 10000.0) / 10000.0
                            z1_f = Fraction(round(z1_scaled * 10000), 10000)
                            z1_iv = _exact_to_iv(z1_f)
                            if z1_iv.a < z0_iv.b:
                                z1_iv = iv.mpf(z0_iv.b)

                            mills_trunc = _exp_mills_upper_iv(a_iv, z0_iv, z1_iv)
                            dz_iv = z1_iv - z0_iv
                            dz_nonneg = iv.mpf(
                                [max(dz_iv.a, iv.mpf(0).a), max(dz_iv.b, iv.mpf(0).b)]
                            )
                            exp_neg_adz = iv.exp(-a_iv * dz_nonneg)
                            tail_z1 = one - norm_cdf_iv(z1_iv)
                            cand_fac = (
                                mills_trunc
                                + exp_neg_adz * tail_z1
                                + eps_t * (two - exp_neg_adz)
                            )
                            if cand_fac.b < 1:
                                fac_hi = iv.mpf(cand_fac.b)
                        else:
                            mills_inf = _exp_mills_upper_iv(a_iv, z0_iv, None)
                            cand_fac = mills_inf + two * eps_t
                            if cand_fac.b < 1:
                                fac_hi = iv.mpf(cand_fac.b)

                    if log_p_base.b < 50:
                        p_tail_iv = iv.exp(iv.mpf(log_p_base.b)) * fac_hi
                        if p_tail_iv.b < 1:
                            q_tilt_cand = one - iv.mpf(p_tail_iv.b)
                            if q_tilt_cand.a > q_best.a:
                                q_best = iv.mpf(q_tilt_cand.a)

            q_lo_list.append(q_best)

        # Enforce monotone non-increasing q_mono (running minimum from left to right)
        M = len(q_lo_list)
        q_mono: list[Any] = [q_lo_list[0]]
        for idx_m in range(1, M):
            if q_lo_list[idx_m].a < q_mono[-1].a:
                q_mono.append(iv.mpf(q_lo_list[idx_m].a))
            else:
                q_mono.append(q_mono[-1])

        # Exact summation by parts on W_rho(u_m)^2:
        #   E[W_rho(1 - S_{k-1})^2 1_{S_{k-1} <= 1}]
        #     >= W_lo(u_M)^2 * q_M + sum_{m=0}^{M-2} W_lo(u_m)^2 * (q_m - q_{m+1})
        eff_lo_iv = (W_layer_lo_list[-1] ** 2) * q_mono[-1]
        for idx_m in range(M - 1):
            dq_iv = q_mono[idx_m] - q_mono[idx_m + 1]
            if dq_iv.a > 0:
                eff_lo_iv = eff_lo_iv + (W_layer_lo_list[idx_m] ** 2) * iv.mpf(dq_iv.a)

        mk_lo_iv = k_iv * iv.mpf(eff_lo_iv.a) / (gamma2_hi_iv * d_rho_hi_iv)
        mk_lo_mpf = mk_lo_iv.a
        thresh_iv_check = _exact_to_iv(thresh_f)
        certified = bool(mk_lo_mpf > thresh_iv_check.b)
        elapsed = time.perf_counter() - t_start

        # Diagnostic value W_rho(T) lower bound
        w_T_lo_iv = (
            G_lo[N]
            if rho_f == 0
            else iv.mpf(max(((one + rho_iv * T_iv) * G_lo[N] - rho_iv * H_hi[N]).a, G_lo[N].a))
        )
        k_mu_iv = k_iv * mu_iv
        n_uniq_th = len({th for th in th_fracs if th > 0})
        diags = [
            f"Radial-tilted smooth-moduli iv ({regime}, theta={reg_obj.theta}, m={m}, "
            f"rho={rho_f}, dps={dps}, N={N}, layers={M}, denom_layers={n_den_layers}):",
            f"gamma1_lo = {_iv_endpoint_str(G_lo[N], upper=False, digits=14)}, "
            f"W_rho(T)_lo = {_iv_endpoint_str(w_T_lo_iv, upper=False, digits=14)}, "
            f"gamma2 in [{_iv_endpoint_str(gamma2_iv, upper=False, digits=14)}, "
            f"{_iv_endpoint_str(gamma2_iv, upper=True, digits=14)}]",
            f"k*mu in [{float(k_mu_iv.a):.6f}, {float(k_mu_iv.b):.6f}], "
            f"BE_err(k) <= {float(eps_be_k_iv.b):.6f}",
            f"P_denom_hi = {float(p_denom_hi_mpf):.8f}, "
            f"D_rho_hi = {float(d_rho_hi_iv.b):.8f} "
            f"(naive (1+rho)^2*P = {float(d_rho_naive_iv.b):.8f})",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_lo_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {thresh_f} ~= {thresh_float:.6f}) in {elapsed:.3f}s.",
        ]
        if reg_obj.smooth_support_caveat is not None:
            diags.append(f"SOUNDNESS CAVEAT: {reg_obj.smooth_support_caveat}")

        return RadialSmoothCertResult(
            k=k,
            regime=regime,
            theta_str=str(reg_obj.theta),
            m=m,
            A_str=str(A_f),
            B_str=str(B_f),
            beta_str=str(beta_f),
            T_str=str(T_f),
            rho_str=str(rho_f),
            eta_denom_str=str(eta_f),
            n_layers=M,
            n_denom_layers=n_den_layers,
            n_unique_thetas=n_uniq_th,
            n_subintervals=N,
            dps=dps,
            threshold_str=str(thresh_f),
            threshold=thresh_float,
            gamma1_lo=_iv_endpoint_str(G_lo[N], upper=False, digits=16),
            H_T_hi=_iv_endpoint_str(H_hi[N], upper=True, digits=16),
            W_T_lo=_iv_endpoint_str(w_T_lo_iv, upper=False, digits=16),
            gamma2_lo=_iv_endpoint_str(gamma2_iv, upper=False, digits=16),
            gamma2_hi=_iv_endpoint_str(gamma2_iv, upper=True, digits=16),
            k_mu_lo=float(k_mu_iv.a),
            k_mu_hi=float(k_mu_iv.b),
            be_err_k_hi=float(eps_be_k_iv.b),
            P_denom_be_hi=float(p_den_be_hi_mpf),
            P_denom_chernoff_hi=float(p_den_ch_hi_mpf),
            P_denom_hi=float(p_denom_hi_mpf),
            D_rho_naive_hi=float(d_rho_naive_iv.b),
            D_rho_hi=float(d_rho_hi_iv.b),
            D_rho_hi_str=_iv_endpoint_str(d_rho_hi_iv, upper=True, digits=16),
            M_k_lower_bound=float(mk_lo_mpf),
            M_k_lower_bound_str=_iv_endpoint_str(mk_lo_iv, upper=False, digits=16),
            certified_above_threshold=certified,
            elapsed_seconds=elapsed,
            diagnostics=diags,
            soundness_classification=reg_obj.soundness_classification,
            smooth_support_caveat=reg_obj.smooth_support_caveat,
        )
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# 4. Fast Vectorized Float64 Optimizer + Outward-Rounded Certifier Wrapper
# ---------------------------------------------------------------------------


class RadialTiltedSieve:
    """Fast vectorized float64 optimizer + outward-rounded mpmath.iv certifier
    for the radial-tilted non-separable ansatz F = (1 + rho*(1 - sum t_i)) * prod g(t_i).
    """

    def __init__(self, quad_nodes: int = 12, n_theta_grid: int = 36):
        nodes, weights = np.polynomial.legendre.leggauss(quad_nodes)
        self._gl_u01 = 0.5 * (nodes + 1.0)
        self._gl_w01 = 0.5 * weights
        self._n_theta_grid = n_theta_grid

    def evaluate_fast(
        self,
        k: int,
        A: float,
        B: float,
        beta: float,
        T: float,
        rho: float = 0.0,
        *,
        n_layers: int = 128,
        n_denom_layers: int = 24,
        use_tilted_be: bool = True,
        use_be_num_floor: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray, float, dict[str, float]]:
        """Evaluate vectorized float64 lower bound for M_k(F) and return
        (M_k, u_layers, layer_thetas, eta_denom, info).
        """
        if (
            A <= 0.0
            or B < 0.0
            or beta <= 0.05
            or beta > 5.0
            or T <= 1e-6
            or T >= 0.999
            or rho < 0.0
        ):
            return 0.0, np.array([T]), np.array([0.0]), 0.0, {}

        alpha1 = math.log1p(A * T)
        half_m = max(4, n_layers // 2)
        u_log = np.expm1(np.linspace(0.0, alpha1, half_m + 1)) / A
        u_lin = np.linspace(0.0, T, n_layers - half_m + 1)
        u_grid = np.unique(np.concatenate((u_log, u_lin)))
        u_grid[0] = 0.0
        u_grid[-1] = T
        n_seg = len(u_grid) - 1

        s_grid = np.log1p(A * u_grid)
        s0 = s_grid[:-1, None]
        ds = (s_grid[1:] - s_grid[:-1])[:, None]
        s = s0 + ds * self._gl_u01[None, :]
        dt_w = (ds * self._gl_w01[None, :]) * np.exp(s) / A
        t = np.expm1(s) / A
        g = np.exp(-B * t) * ((1.0 + A * t) ** (-beta))

        G_seg = np.sum(dt_w * g, axis=1)
        G_vals = np.empty(n_seg + 1, dtype=np.float64)
        G_vals[0] = 0.0
        np.cumsum(G_seg, out=G_vals[1:])

        H_seg = np.sum(dt_w * t * g, axis=1)
        H_vals = np.empty(n_seg + 1, dtype=np.float64)
        H_vals[0] = 0.0
        np.cumsum(H_seg, out=H_vals[1:])

        ts = t.ravel()
        g2_raw = (dt_w * (g * g)).ravel()
        gamma2 = float(np.sum(g2_raw))
        if gamma2 <= 0.0 or not math.isfinite(gamma2):
            return 0.0, u_grid[1:], np.zeros(n_seg), 0.0, {}

        w = g2_raw / gamma2
        mu = float(np.sum(ts * w))
        diff = ts - mu
        var = float(np.sum((diff * diff) * w))
        if var <= 0.0:
            return 0.0, u_grid[1:], np.zeros(n_seg), 0.0, {}
        sigma = math.sqrt(var)
        rho3 = float(np.sum((np.abs(diff) ** 3) * w))
        be_err_k = SHEVTSOVA_C_BE_FLOAT * rho3 / (sigma**3 * math.sqrt(k))
        be_err_km1 = SHEVTSOVA_C_BE_FLOAT * rho3 / (sigma**3 * math.sqrt(k - 1))

        # --- Denominator upper bound ---
        z_den = (1.0 - k * mu) / (sigma * math.sqrt(k))
        p_den_be = min(1.0, float(ndtr(z_den)) + be_err_k)
        p_den_ch = 1.0
        best_eta = 0.0
        if k * mu > 1.0:
            etas = np.geomspace(1e-2, 400.0, 48)
            ex = np.exp(-etas[:, None] * ts[None, :])
            we_m = ex * w[None, :]
            mgf_s = np.sum(we_m, axis=1)
            wt_m = we_m / mgf_s[:, None]
            mut_v = wt_m @ ts
            dt_m = ts[None, :] - mut_v[:, None]
            sigt_v = np.sqrt(np.maximum(1e-30, np.sum(wt_m * (dt_m ** 2), axis=1)))
            r3t_v = np.sum(wt_m * (np.abs(dt_m) ** 3), axis=1)
            epst_v = SHEVTSOVA_C_BE_FLOAT * r3t_v / (sigt_v**3 * math.sqrt(k))
            a_v = etas * sigt_v * math.sqrt(k)
            z0_v = (1.0 - k * mut_v) / (sigt_v * math.sqrt(k))
            if use_tilted_be:
                y_v = (a_v - z0_v) / math.sqrt(2.0)
                fac_v = np.where(
                    y_v > -5.0,
                    np.minimum(
                        1.0,
                        0.5 * np.exp(-0.5 * z0_v**2) * erfcx(np.maximum(y_v, -5.0))
                        + 2.0 * epst_v,
                    ),
                    1.0,
                )
            else:
                fac_v = np.ones_like(etas)
            log_ps = etas + k * np.log(np.maximum(mgf_s, 1e-300)) + np.log(np.maximum(fac_v, 1e-300))
            idx_e = int(np.argmin(log_ps))
            if log_ps[idx_e] < 0.0:
                p_den_ch = float(math.exp(max(-700.0, float(log_ps[idx_e]))))
                best_eta = float(etas[idx_e])
        p_den = min(1.0, p_den_be, p_den_ch)
        if p_den <= 1e-300:
            return 0.0, u_grid[1:], np.zeros(n_seg), 0.0, {}

        if rho == 0.0:
            d_rho = p_den
        else:
            v_mid = min(0.5, max(0.05, 4.0 * T))
            n_dense = max(4, (3 * n_denom_layers) // 4)
            n_tail = max(2, n_denom_layers - n_dense)
            v_grid = np.unique(
                np.concatenate(
                    (
                        np.linspace(0.0, v_mid, n_dense + 1),
                        np.linspace(v_mid, 1.0, n_tail + 1),
                    )
                )
            )
            x_grid = 1.0 - v_grid[:-1]
            p_v = np.minimum(1.0, ndtr((x_grid - k * mu) / (sigma * math.sqrt(k))) + be_err_k)
            p_v[0] = min(p_v[0], p_den)
            # Tight left-Chernoff on a small fixed grid of etas
            etas_r = np.array([5.0, 15.0, 35.0, 80.0], dtype=np.float64)
            ex_r = np.exp(-etas_r[:, None] * ts[None, :])
            we_r = ex_r * w[None, :]
            mgf_r = np.sum(we_r, axis=1)
            log_mgf_r = np.log(np.maximum(mgf_r, 1e-300))
            log_p_r = etas_r[:, None] * x_grid[None, :] + k * log_mgf_r[:, None]
            p_r = np.exp(np.minimum(0.0, np.min(log_p_r, axis=0)))
            p_v = np.minimum.accumulate(np.minimum(p_v, p_r))
            a_v_grid = (1.0 + rho * v_grid) ** 2
            d_rho = float(a_v_grid[1] * p_v[0] + np.sum((a_v_grid[2:] - a_v_grid[1:-1]) * p_v[1:]))
            d_rho = min(d_rho, ((1.0 + rho) ** 2) * p_den)

        # --- Numerator layers (extend beyond T when rho > 0 to capture radial growth) ---
        if rho > 0.0:
            u_ext_max = min(0.95, max(T + 0.02, 1.0 - max(0.0, k * mu - 4.0 * sigma * math.sqrt(k))))
            if u_ext_max > T + 1e-4:
                u_extra = np.linspace(T, u_ext_max, 17)[1:]
                u_layers = np.concatenate((u_grid[1:], u_extra))
                G_layers = np.concatenate((G_vals[1:], np.full(len(u_extra), G_vals[-1])))
                H_layers = np.concatenate((H_vals[1:], np.full(len(u_extra), H_vals[-1])))
            else:
                u_layers = u_grid[1:]
                G_layers = G_vals[1:]
                H_layers = H_vals[1:]
        else:
            u_layers = u_grid[1:]
            G_layers = G_vals[1:]
            H_layers = H_vals[1:]

        W_layers = (1.0 + rho * u_layers) * G_layers - rho * H_layers
        n_lay = len(u_layers)

        thetas = np.geomspace(0.5, 350.0, self._n_theta_grid)
        mx = thetas[:, None] * T
        ex = np.exp(thetas[:, None] * ts[None, :] - mx)
        we_mat = ex * w[None, :]
        mgf_s = np.sum(we_mat, axis=1)
        log_mgfs = mx[:, 0] + np.log(np.maximum(mgf_s, 1e-300))

        thresh = 1.0 - u_layers
        if use_tilted_be:
            wt_mat = we_mat / mgf_s[:, None]
            mut_vec = wt_mat @ ts
            dt_mat = ts[None, :] - mut_vec[:, None]
            sigt_vec = np.sqrt(np.maximum(1e-30, np.sum(wt_mat * (dt_mat ** 2), axis=1)))
            r3t_vec = np.sum(wt_mat * (np.abs(dt_mat) ** 3), axis=1)
            epst_vec = SHEVTSOVA_C_BE_FLOAT * r3t_vec / (sigt_vec**3 * math.sqrt(k - 1))
            a_vec = thetas * sigt_vec * math.sqrt(k - 1)
            z0_mat = (thresh[None, :] - (k - 1) * mut_vec[:, None]) / (
                sigt_vec[:, None] * math.sqrt(k - 1)
            )
            y_mat = (z0_mat + a_vec[:, None]) / math.sqrt(2.0)
            base_fac = np.where(
                y_mat > -5.0,
                0.5 * np.exp(-0.5 * z0_mat**2) * erfcx(np.maximum(y_mat, -5.0)),
                1.0,
            )
            z1_vec = np.where(
                epst_vec < 0.49,
                ndtri(np.clip(1.0 - epst_vec, 0.51, 1.0 - 1e-12)),
                0.0,
            )
            z1_mat = np.maximum(z0_mat, z1_vec[:, None])
            y1_mat = (z1_mat + a_vec[:, None]) / math.sqrt(2.0)
            sub_term = np.where(
                y1_mat > -5.0,
                0.5
                * np.exp(a_vec[:, None] * (z0_mat - z1_mat) - 0.5 * z1_mat**2)
                * erfcx(np.maximum(y1_mat, -5.0)),
                0.0,
            )
            exp_neg = np.exp(-a_vec[:, None] * (z1_mat - z0_mat))
            fac_mat = np.minimum(
                1.0,
                np.maximum(
                    0.0,
                    base_fac
                    - sub_term
                    + exp_neg * ndtr(-z1_mat)
                    + epst_vec[:, None] * (2.0 - exp_neg),
                ),
            )
            log_p_mat = (
                -thetas[:, None] * thresh[None, :]
                + (k - 1) * log_mgfs[:, None]
                + np.log(np.maximum(fac_mat, 1e-300))
            )
        else:
            log_p_mat = -thetas[:, None] * thresh[None, :] + (k - 1) * log_mgfs[:, None]

        best_th_idx = np.argmin(log_p_mat, axis=0)
        min_log_p = log_p_mat[best_th_idx, np.arange(n_lay)]
        chosen_thetas = np.where(min_log_p < 0.0, thetas[best_th_idx], 0.0)
        q_tilt = np.where(
            min_log_p < 0.0,
            np.maximum(0.0, 1.0 - np.exp(np.minimum(0.0, min_log_p))),
            0.0,
        )

        if use_be_num_floor:
            z_m = (thresh - (k - 1) * mu) / (sigma * math.sqrt(k - 1))
            q_be = np.maximum(0.0, ndtr(z_m) - be_err_km1)
            qs = np.maximum(q_tilt, q_be)
        else:
            qs = q_tilt

        qs = np.minimum.accumulate(qs)
        eff = float(
            (W_layers[-1] ** 2) * qs[-1]
            + (np.sum((W_layers[:-1] ** 2) * (qs[:-1] - qs[1:])) if n_lay > 1 else 0.0)
        )
        mk = 0.0 if (eff <= 0.0 or d_rho <= 1e-300) else k * eff / (gamma2 * d_rho)
        info = {
            "k_mu": k * mu,
            "sigma_sqrt_k": sigma * math.sqrt(k),
            "be_err_k": be_err_k,
            "P_denom": p_den,
            "D_rho": d_rho,
            "rho": rho,
        }
        return mk, u_layers, chosen_thetas, best_eta, info

    def optimize_params(
        self,
        k: int,
        *,
        rho: float = 0.0,
        optimize_rho: bool = False,
        n_layers: int = 128,
        maxiter: int = 300,
    ) -> dict[str, Any]:
        """Optimize (A, B, beta, T[, rho]) for the radial-tilted sieve."""
        if optimize_rho:
            x0 = np.array(
                [math.log(k), 20.6, 0.968, math.log(0.108), max(0.0, rho)],
                dtype=np.float64,
            )

            def neg_obj(x: np.ndarray) -> float:
                alpha1, B, beta, log_T, r = (float(v) for v in x)
                if (
                    alpha1 <= 1.0
                    or alpha1 > 28.0
                    or B < 0.0
                    or B > 120.0
                    or beta <= 0.15
                    or beta > 3.0
                    or log_T < -8.0
                    or log_T > -0.02
                    or r < 0.0
                    or r > 5.0
                ):
                    return 0.0
                T_val = math.exp(log_T)
                A_val = math.expm1(alpha1) / T_val
                val, _, _, _, _ = self.evaluate_fast(
                    k, A_val, B, beta, T_val, r, n_layers=n_layers
                )
                return -val

            res = minimize(
                neg_obj,
                x0,
                method="Nelder-Mead",
                options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7},
            )
            alpha1, B_opt, beta_opt, log_T, rho_opt = (float(v) for v in res.x)
            rho_opt = max(0.0, rho_opt)
        else:
            x0 = np.array([math.log(k), 20.6, 0.968, math.log(0.108)], dtype=np.float64)

            def neg_obj(x: np.ndarray) -> float:
                alpha1, B, beta, log_T = (float(v) for v in x)
                if (
                    alpha1 <= 1.0
                    or alpha1 > 28.0
                    or B < 0.0
                    or B > 120.0
                    or beta <= 0.15
                    or beta > 3.0
                    or log_T < -8.0
                    or log_T > -0.02
                ):
                    return 0.0
                T_val = math.exp(log_T)
                A_val = math.expm1(alpha1) / T_val
                val, _, _, _, _ = self.evaluate_fast(
                    k, A_val, B, beta, T_val, rho, n_layers=n_layers
                )
                return -val

            res = minimize(
                neg_obj,
                x0,
                method="Nelder-Mead",
                options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7},
            )
            alpha1, B_opt, beta_opt, log_T = (float(v) for v in res.x)
            rho_opt = max(0.0, rho)

        T_opt = math.exp(log_T)
        A_opt = math.expm1(alpha1) / T_opt
        B_opt = max(0.0, B_opt)
        mk, _, _, eta, info = self.evaluate_fast(
            k, A_opt, B_opt, beta_opt, T_opt, rho_opt, n_layers=160
        )
        return {
            "A": A_opt,
            "B": B_opt,
            "beta": beta_opt,
            "T": T_opt,
            "rho": rho_opt,
            "eta_denom": eta,
            "estimated_M_k": mk,
            "info": info,
        }

    def certify_from_params(
        self,
        k: int,
        A: float | str | Fraction,
        B: float | str | Fraction,
        beta: float | str | Fraction,
        T: float | str | Fraction,
        *,
        rho: float | str | Fraction = 0,
        regime: str = "Stadlmann_2023",
        m: int = 3,
        threshold: Fraction | str | float | None = None,
        n_layers: int = 160,
        n_denom_layers: int = 24,
        n_lin: int = 320,
        n_log: int = 48,
        dps: int = 45,
        use_tilted_be: bool = True,
        use_be_num_floor: bool = True,
    ) -> RadialSmoothCertResult:
        """Compute optimal shared per-layer (u_m, theta_m) + eta_denom and certify in mpmath.iv."""
        A_s = str(A) if isinstance(A, (str, Fraction)) else _format_decimal_param(A, 10)
        B_s = str(B) if isinstance(B, (str, Fraction)) else _format_decimal_param(B, 10)
        beta_s = str(beta) if isinstance(beta, (str, Fraction)) else _format_decimal_param(beta, 10)
        T_s = str(T) if isinstance(T, (str, Fraction)) else _format_decimal_param(T, 10)
        rho_s = (
            str(rho)
            if isinstance(rho, (str, Fraction))
            else ("0" if rho == 0 else _format_decimal_param(rho, 8))
        )
        T_frac = _to_fraction(T_s)
        rho_frac = _to_fraction(rho_s)

        _, u_arr, th_arr, eta_val, _ = self.evaluate_fast(
            k,
            float(_to_fraction(A_s)),
            float(_to_fraction(B_s)),
            float(_to_fraction(beta_s)),
            float(T_frac),
            float(rho_frac),
            n_layers=n_layers,
            n_denom_layers=n_denom_layers,
            use_tilted_be=use_tilted_be,
            use_be_num_floor=use_be_num_floor,
        )

        u_clean: list[Fraction] = []
        th_clean: list[Fraction] = []
        for idx in range(len(u_arr)):
            u_val = float(u_arr[idx])
            if abs(u_val - float(T_frac)) < 1e-12:
                u_f = T_frac
            else:
                u_f = _to_fraction(_format_decimal_param(u_val, 8))
            if u_f <= 0 or u_f > 1:
                continue
            if rho_frac == 0 and u_f > T_frac:
                continue
            if u_clean and u_f <= u_clean[-1]:
                continue
            th_val = float(th_arr[idx])
            th_f = Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 6))
            u_clean.append(u_f)
            th_clean.append(th_f)

        if rho_frac == 0 and (not u_clean or u_clean[-1] != T_frac):
            u_clean.append(T_frac)
            th_val = float(th_arr[-1])
            th_clean.append(
                Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 6))
            )

        eta_s = "0" if eta_val <= 1e-12 else _format_decimal_param(eta_val, 6)
        return certify_radial_tilted_iv(
            k=k,
            A=A_s,
            B=B_s,
            beta=beta_s,
            T=T_s,
            layer_u=u_clean,
            layer_theta=th_clean,
            rho=rho_s,
            regime=regime,
            m=m,
            threshold=threshold,
            eta_denom=eta_s,
            n_denom_layers=n_denom_layers,
            use_tilted_be=use_tilted_be,
            use_be_num_floor=use_be_num_floor,
            n_lin=n_lin,
            n_log=n_log,
            dps=dps,
        )


# ---------------------------------------------------------------------------
# 5. Smooth-Moduli H_2 Record Pusher & Structured Report
# ---------------------------------------------------------------------------


# Curated high-precision parameter seeds for fast unconditional certification
# under Stadlmann (2023) theta = 21/40 = 0.525 (threshold 160/21 ~= 7.6190476).
_STADLMANN_DEFAULT_K = 9150
_STADLMANN_DEFAULT_PARAMS = {
    "A": "83200",
    "B": "20.6",
    "beta": "0.9684",
    "T": "0.1082",
    "rho": "0",
}

# Published / prior benchmark diameters for H_2 comparison
PRIOR_H2_BENCHMARKS: dict[str, int] = {
    "Polymath8b_2014_BV": 398130,
    "Stadlmann_2023_published": 396506,
    "Phase9_BV_certified": 142464,
}


@dataclass
class RadialSmoothReport:
    """End-to-end certified smooth-moduli H_2 report with regime comparison."""

    regime: str
    theta_str: str
    m: int
    threshold_str: str
    threshold: float
    certified_k: int
    H_2_bound: int
    admissible: bool
    blocking_primes: list[int]
    tuple_strategy: str
    cert_result: RadialSmoothCertResult
    tuple_result_summary: dict[str, Any]
    regime_comparisons: list[dict[str, Any]]
    improvement_vs_stadlmann_2023: int
    improvement_vs_phase9_bv: int
    elapsed_seconds: float
    soundness_classification: str = "unconditional_classical_BV"
    smooth_support_caveat: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "theta_str": self.theta_str,
            "m": self.m,
            "threshold_str": self.threshold_str,
            "threshold": self.threshold,
            "certified_k": self.certified_k,
            "H_2_bound": self.H_2_bound,
            "admissible": self.admissible,
            "blocking_primes": self.blocking_primes,
            "tuple_strategy": self.tuple_strategy,
            "soundness_classification": self.soundness_classification,
            "smooth_support_caveat": self.smooth_support_caveat,
            "cert_result": self.cert_result.to_dict(),
            "tuple_result_summary": self.tuple_result_summary,
            "regime_comparisons": self.regime_comparisons,
            "improvement_vs_stadlmann_2023": self.improvement_vs_stadlmann_2023,
            "improvement_vs_phase9_bv": self.improvement_vs_phase9_bv,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        """Render a clean human-readable Markdown summary of the certified H_2 record."""
        pct_stad = (
            100.0
            * self.improvement_vs_stadlmann_2023
            / PRIOR_H2_BENCHMARKS["Stadlmann_2023_published"]
        )
        pct_p9 = (
            100.0
            * self.improvement_vs_phase9_bv
            / PRIOR_H2_BENCHMARKS["Phase9_BV_certified"]
        )
        bound_label = (
            "Certified Unconditional Classical-BV $H_2$ Bound"
            if self.smooth_support_caveat is None
            and self.soundness_classification == "unconditional_classical_BV"
            else "Smooth-Moduli $H_2$ Bound (Requires Smooth-Support Sieve)"
        )
        lines = [
            "# Phase 11 Smooth-Moduli & Radial-Tilted $H_2$ Certification Report",
            "",
            f"- **Regime**: `{self.regime}` ($\\theta = {self.theta_str}$, $m = {self.m}$, threshold ${self.threshold_str} \\approx {self.threshold:.6f}$)",
            f"- **Soundness Classification**: `{self.soundness_classification}`",
            f"- **Certified $k$**: `{self.certified_k:,}`",
            f"- **Outward-Rounded Lower Bound**: $M_{{{self.certified_k}}}(F) \\ge {self.cert_result.M_k_lower_bound_str}$ (certified: `{self.cert_result.certified_above_threshold}`)",
            f"- **{bound_label}**: **`{self.H_2_bound:,}`** (admissible: `{self.admissible}`, strategy: `{self.tuple_strategy}`)",
            f"- **Improvement vs. Stadlmann (2023) published ({PRIOR_H2_BENCHMARKS['Stadlmann_2023_published']:,})**: `-{self.improvement_vs_stadlmann_2023:,}` (`{pct_stad:.1f}%` reduction)",
            f"- **Improvement vs. Phase 9 BV ({PRIOR_H2_BENCHMARKS['Phase9_BV_certified']:,})**: `-{self.improvement_vs_phase9_bv:,}` (`{pct_p9:.1f}%` reduction)",
            f"- **Total Wall Time**: `{self.elapsed_seconds:.2f}s`",
            "",
        ]
        if self.smooth_support_caveat is not None:
            lines.extend(
                [
                    f"> **Soundness Caveat**: {self.smooth_support_caveat}",
                    "",
                ]
            )
        if self.regime_comparisons:
            lines.extend(
                [
                    "## Regime Comparison ($m = 3$)",
                    "",
                    "| Regime | $\\theta$ | Threshold $4/\\theta$ | $k$ | $M_k$ Lower Bound | Certified? |",
                    "| --- | --- | --- | ---: | ---: | :---: |",
                ]
            )
            for row in self.regime_comparisons:
                lines.append(
                    f"| `{row['regime']}` | `{row['theta_str']}` | "
                    f"`{row['threshold_str']}` ({row['threshold']:.6f}) | "
                    f"{row['k']:,} | {row['M_k_lower_bound']:.6f} | "
                    f"{'YES' if row['certified'] else 'NO'} |"
                )
            lines.append("")
        return "\n".join(lines)


def certify_stadlmann_h2_record(
    *,
    k: int = _STADLMANN_DEFAULT_K,
    rho: Fraction | str | float = 0,
    optimize: bool = False,
    include_regime_comparisons: bool = True,
    n_layers: int = 128,
    n_lin: int = 256,
    n_log: int = 40,
    dps: int = 45,
) -> RadialSmoothReport:
    """Certify an unconditional smooth-moduli H_2 < 115,000 record under Stadlmann (2023)
    (theta = 21/40 = 0.525, threshold 160/21 ~= 7.619048 for m = 3).

    Steps:
      1. Optimize (optional) or use curated high-precision sieve parameters at `k`.
      2. Rigorously certify M_k(F) > 160/21 in outward-rounded `mpmath.iv`.
      3. Compress an admissible k-tuple via `LargeKTupleCompressor` and deterministically
         verify admissibility against all primes p <= k via `verify_admissible_large_k`.
      4. Optionally compare against `BV` (theta = 1/2) and `Polymath8a_2014` (theta = 157/300).
    """
    t0 = time.perf_counter()
    sieve = RadialTiltedSieve()
    reg = get_smooth_moduli_regime("Stadlmann_2023")
    rho_f = _to_fraction(rho)

    if optimize or k != _STADLMANN_DEFAULT_K:
        opt = sieve.optimize_params(k, rho=float(rho_f), n_layers=n_layers, maxiter=220)
        A_p: Any = opt["A"]
        B_p: Any = opt["B"]
        beta_p: Any = opt["beta"]
        T_p: Any = opt["T"]
    else:
        A_p = _STADLMANN_DEFAULT_PARAMS["A"]
        B_p = _STADLMANN_DEFAULT_PARAMS["B"]
        beta_p = _STADLMANN_DEFAULT_PARAMS["beta"]
        T_p = _STADLMANN_DEFAULT_PARAMS["T"]

    cert = sieve.certify_from_params(
        k=k,
        A=A_p,
        B=B_p,
        beta=beta_p,
        T=T_p,
        rho=rho_f,
        regime="Stadlmann_2023",
        m=3,
        n_layers=n_layers,
        n_lin=n_lin,
        n_log=n_log,
        dps=dps,
    )
    if not cert.certified_above_threshold:
        raise RuntimeError(
            f"Stadlmann_2023 certification failed at k={k}: "
            f"M_k_lo={cert.M_k_lower_bound_str} <= {cert.threshold_str}."
        )

    compressor = LargeKTupleCompressor()
    comp_res: LargeKCompressionResult = compressor.compress(k)
    admissible, blocking = verify_admissible_large_k(comp_res.best_tuple)
    if not admissible:
        raise RuntimeError(
            f"Compressed tuple of size k={k} failed deterministic admissibility: "
            f"blocking_primes={blocking[:10]}"
        )

    comparisons: list[dict[str, Any]] = []
    if include_regime_comparisons:
        for reg_name in ("BV", "Polymath8a_2014", "Stadlmann_2023"):
            r_obj = get_smooth_moduli_regime(reg_name)
            r_thresh_f = r_obj.threshold_fraction(3)
            r_thresh_iv = _exact_to_iv(r_thresh_f)
            # Same outward-rounded M_k_lower_bound at k, checked against each regime's threshold
            mk_lo_iv = _exact_to_iv(_to_fraction(cert.M_k_lower_bound_str))
            comparisons.append(
                {
                    "regime": reg_name,
                    "theta_str": str(r_obj.theta),
                    "threshold_str": str(r_thresh_f),
                    "threshold": float(r_thresh_f),
                    "k": k,
                    "M_k_lower_bound": cert.M_k_lower_bound,
                    "certified": bool(mk_lo_iv.a > r_thresh_iv.b),
                    "requires_smooth_sieve_support": r_obj.requires_smooth_sieve_support,
                    "soundness_classification": r_obj.soundness_classification,
                    "smooth_support_caveat": r_obj.smooth_support_caveat,
                }
            )

    elapsed = time.perf_counter() - t0
    tuple_summary = {
        "k": comp_res.k,
        "diameter": comp_res.diameter,
        "admissible": admissible,
        "strategy": comp_res.strategy,
        "baseline_prime_window_diameter": comp_res.baseline_prime_window_diameter,
        "improvement_over_baseline": comp_res.improvement_over_baseline,
        "elapsed_seconds": comp_res.elapsed_seconds,
    }
    return RadialSmoothReport(
        regime="Stadlmann_2023",
        theta_str=str(reg.theta),
        m=3,
        threshold_str=str(reg.threshold_fraction(3)),
        threshold=reg.threshold_float(3),
        certified_k=k,
        H_2_bound=comp_res.diameter,
        admissible=admissible,
        blocking_primes=blocking,
        tuple_strategy=comp_res.strategy,
        cert_result=cert,
        tuple_result_summary=tuple_summary,
        regime_comparisons=comparisons,
        improvement_vs_stadlmann_2023=PRIOR_H2_BENCHMARKS["Stadlmann_2023_published"] - comp_res.diameter,
        improvement_vs_phase9_bv=PRIOR_H2_BENCHMARKS["Phase9_BV_certified"] - comp_res.diameter,
        elapsed_seconds=elapsed,
        soundness_classification=reg.soundness_classification,
        smooth_support_caveat=reg.smooth_support_caveat,
    )
