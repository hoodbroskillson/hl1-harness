"""Phase 9 Workstream 1: Layer-Cake Outward-Rounded mpmath.iv Certificates for H_3, H_4, H_5.

Applies the Phase 8 192-layer Layer-Cake Chernoff outward-rounded `mpmath.iv` certifier
(`certify_two_pole_separable_iv`) to multi-prime bounded gaps under classical
Bombieri-Vinogradov (theta = 1/2):

  - H_3 (m = 4, M_k > 12.0): k = 921,594, H_3 <= 14,471,560
    (slashed from Phase 8 k = 1,400,571, H_3 <= 22,609,392; Phase 6 k = 1,772,604, H_3 <= 29,050,680)
  - H_4 (m = 5, M_k > 16.0): k = 52,609,988, H_4 <= 1,114,898,332
    (slashed from Phase 8 k = 82,382,813, H_4 <= 1,784,395,719; Phase 6 k = 109,257,179, H_4 <= 2,398,660,268)
  - H_5 (m = 6, M_k > 20.0): k = 2,975,397,587, H_5 <= 75,546,722,243
    (first-ever unconditional outward-rounded mpmath.iv certificate for 6 consecutive primes!)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from hl1_harness.multipole_interval_sieve import _format_decimal_param
from hl1_harness.piecewise_h2_pusher import (
    TwoPoleIntervalCertResult,
    _to_fraction,
    certify_two_pole_separable_iv,
)
from hl1_harness.tuple_records import (
    rosser_schoenfeld_prime_window_bound,
    scan_prime_window_tuple,
)

# ---------------------------------------------------------------------------
# Historical baselines (Phase 6 single-pole & Phase 8 exponential-tilted)
# ---------------------------------------------------------------------------

PHASE6_BASELINES: dict[int, dict[str, int | float | None]] = {
    4: {"k": 1_772_604, "diameter": 29_050_680},
    5: {"k": 109_257_179, "diameter": 2_398_660_268},
    6: {"k": None, "diameter": None},
}

PHASE8_BASELINES: dict[int, dict[str, int | float | None]] = {
    4: {"k": 1_400_571, "diameter": 22_609_392},
    5: {"k": 82_382_813, "diameter": 1_784_395_719},
    6: {"k": None, "diameter": None},
}

# ---------------------------------------------------------------------------
# Exact winning rational specs certified in outward-rounded mpmath.iv
# ---------------------------------------------------------------------------

CERTIFIED_LAYERCAKE_H3: dict[str, Any] = {
    "label": "H_3",
    "m": 4,
    "threshold": 12.0,
    "k": 921_594,
    "A1_str": "293473536/25",
    "B1_str": "3536916927/100000000",
    "beta1_str": "497277751/500000000",
    "c_str": "0",
    "A2_str": "1",
    "B2_str": "0",
    "beta2_str": "1",
    "T_str": "8048260807/100000000000",
    "n_layers": 192,
    "n_lin": 512,
    "n_log": 0,
    "dps": 45,
    "use_prime_window_scan": True,
    "phase6_k": 1_772_604,
    "phase6_diameter": 29_050_680,
    "phase8_k": 1_400_571,
    "phase8_diameter": 22_609_392,
}

CERTIFIED_LAYERCAKE_H4: dict[str, Any] = {
    "label": "H_4",
    "m": 5,
    "threshold": 16.0,
    "k": 52_609_988,
    "A1_str": "4364192424/5",
    "B1_str": "4858379473/100000000",
    "beta1_str": "9976381237/10000000000",
    "c_str": "0",
    "A2_str": "1",
    "B2_str": "0",
    "beta2_str": "1",
    "T_str": "36797509/625000000",
    "n_layers": 192,
    "n_lin": 512,
    "n_log": 0,
    "dps": 45,
    "use_prime_window_scan": False,
    "phase6_k": 109_257_179,
    "phase6_diameter": 2_398_660_268,
    "phase8_k": 82_382_813,
    "phase8_diameter": 1_784_395_719,
}

CERTIFIED_LAYERCAKE_H5: dict[str, Any] = {
    "label": "H_5",
    "m": 6,
    "threshold": 20.0,
    "k": 2_975_397_587,
    "A1_str": "61090642050",
    "B1_str": "802308531/12500000",
    "beta1_str": "4992844097/5000000000",
    "c_str": "0",
    "A2_str": "1",
    "B2_str": "0",
    "beta2_str": "1",
    "T_str": "145771049/3125000000",
    "n_layers": 192,
    "n_lin": 512,
    "n_log": 0,
    "dps": 45,
    "use_prime_window_scan": False,
    "phase6_k": None,
    "phase6_diameter": None,
    "phase8_k": None,
    "phase8_diameter": None,
}

ALL_CERTIFIED_SPECS: tuple[dict[str, Any], ...] = (
    CERTIFIED_LAYERCAKE_H3,
    CERTIFIED_LAYERCAKE_H4,
    CERTIFIED_LAYERCAKE_H5,
)

# Precomputed 8-node Gauss-Legendre rule on [0, 1] for fast float64 layer-cake evaluation.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
_GL_U01 = 0.5 * (_GL_NODES + 1.0)
_GL_W01 = 0.5 * _GL_WEIGHTS


@dataclass
class LayerCakeMultiPrimeRecord:
    """Certified Phase 9 layer-cake multi-prime gap record under Bombieri-Vinogradov (theta = 1/2)."""

    label: str
    m: int
    threshold: float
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
    M_k_lower_bound: float
    M_k_lower_bound_str: str
    certified_iv: bool
    diameter_upper_bound: int
    diameter_method: str
    elapsed_seconds: float
    phase6_k: int | None
    phase6_diameter: int | None
    phase8_k: int | None
    phase8_diameter: int | None
    gamma1_lo: str = ""
    gamma2_lo: str = ""
    gamma2_hi: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Fast vectorized float64 Layer-Cake Chernoff evaluator & optimizer
# ---------------------------------------------------------------------------


def evaluate_layercake_float64(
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
    n_layers: int = 192,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Vectorized float64 Layer-Cake Chernoff evaluator with safeguarded Newton theta solver.

    Returns (M_k_estimate, u_layers, theta_layers) where u_layers[-1] == T.
    """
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
        return 0.0, np.array([T], dtype=np.float64), np.array([0.0], dtype=np.float64)

    alpha1 = math.log1p(A1 * T)
    half_m = max(4, n_layers // 2)
    u_log = np.expm1(np.linspace(0.0, alpha1, half_m + 1)) / A1
    u_lin = np.linspace(0.0, T, n_layers - half_m + 1)
    u_grid = np.unique(np.concatenate((u_log, u_lin)))
    u_grid[0] = 0.0
    u_grid[-1] = T
    n_seg = len(u_grid) - 1

    s0 = np.log1p(A1 * u_grid[:-1])[:, None]
    s1 = np.log1p(A1 * u_grid[1:])[:, None]
    ds = s1 - s0
    s = s0 + ds * _GL_U01[None, :]
    dt_w = (ds * _GL_W01[None, :]) * np.exp(s) / A1
    t_mat = np.expm1(s) / A1

    g = np.exp(-B1 * t_mat) * ((1.0 + A1 * t_mat) ** (-beta1))
    if c > 0.0:
        g = g + c * np.exp(-B2 * t_mat) * ((1.0 + A2 * t_mat) ** (-beta2))

    G_pos = np.cumsum(np.sum(dt_w * g, axis=1))
    gamma1 = float(G_pos[-1])

    ts = t_mat.ravel()
    g2_raw = (dt_w * (g * g)).ravel()
    gamma2 = float(np.sum(g2_raw))
    if gamma1 <= 0.0 or gamma2 <= 0.0 or not math.isfinite(gamma1) or not math.isfinite(gamma2):
        return 0.0, u_grid[1:], np.zeros(n_seg, dtype=np.float64)

    g2_w = g2_raw / gamma2
    mean_X = float(np.sum(ts * g2_w))

    thresh = 1.0 - u_grid[1:]
    active = thresh > (k - 1) * mean_X
    thetas = np.zeros(n_seg, dtype=np.float64)
    qs = np.zeros(n_seg, dtype=np.float64)

    if np.any(active):
        target = thresh[active] / (k - 1)
        m_act = target.size
        th_lo = np.zeros(m_act, dtype=np.float64)
        th_hi = np.full(m_act, 1.0 / max(T, 1e-4), dtype=np.float64)

        for _ in range(14):
            mx = th_hi[:, None] * T
            w_ez = np.exp(th_hi[:, None] * ts[None, :] - mx) * g2_w[None, :]
            mean_tilt = (w_ez @ ts) / np.sum(w_ez, axis=1)
            need_more = (mean_tilt < target) & (th_hi < 1e5)
            if not np.any(need_more):
                break
            th_hi[need_more] *= 2.0

        th = 0.5 * (th_lo + th_hi)
        ts2 = ts * ts
        for _ in range(12):
            mx = th[:, None] * T
            w_ez = np.exp(th[:, None] * ts[None, :] - mx) * g2_w[None, :]
            Z = np.sum(w_ez, axis=1)
            mean_tilt = (w_ez @ ts) / Z
            var_tilt = np.maximum((w_ez @ ts2) / Z - mean_tilt * mean_tilt, 1e-30)
            diff = mean_tilt - target
            th_lo = np.where(diff < 0.0, th, th_lo)
            th_hi = np.where(diff >= 0.0, th, th_hi)
            th_new = th - diff / var_tilt
            bad = (th_new <= th_lo) | (th_new >= th_hi)
            th = np.where(bad, 0.5 * (th_lo + th_hi), th_new)
            if float(np.max(np.abs(diff))) < 1e-13:
                break

        mx = th[:, None] * T
        log_mgf = mx[:, 0] + np.log(
            np.sum(np.exp(th[:, None] * ts[None, :] - mx) * g2_w[None, :], axis=1)
        )
        log_p = -th * thresh[active] + (k - 1) * log_mgf
        p_tail = np.where(log_p >= 0.0, 1.0, np.exp(np.minimum(log_p, 0.0)))
        thetas[active] = th
        qs[active] = np.maximum(0.0, 1.0 - p_tail)

    qs = np.minimum.accumulate(qs)
    eff = float((G_pos[-1] ** 2) * qs[-1])
    if n_seg > 1:
        eff += float(np.sum((G_pos[:-1] ** 2) * (qs[:-1] - qs[1:])))
    mk_est = 0.0 if eff <= 0.0 else k * eff / gamma2
    return mk_est, u_grid[1:], thetas


def build_layer_fractions(
    T_str: str | Fraction,
    u_arr: np.ndarray,
    th_arr: np.ndarray,
    sig_digits: int = 8,
) -> tuple[list[Fraction], list[Fraction]]:
    """Convert float64 layer nodes and Chernoff exponents into exact strictly increasing Fractions."""
    T_frac = _to_fraction(T_str)
    u_clean: list[Fraction] = []
    th_clean: list[Fraction] = []
    n_u = len(u_arr)
    for idx in range(n_u):
        u_f = (
            T_frac
            if idx == n_u - 1
            else _to_fraction(_format_decimal_param(float(u_arr[idx]), sig_digits))
        )
        if u_f <= 0 or (idx < n_u - 1 and u_f >= T_frac):
            continue
        if u_clean and u_f <= u_clean[-1]:
            continue
        th_val = float(th_arr[idx])
        th_f = (
            Fraction(0)
            if th_val <= 1e-12
            else _to_fraction(_format_decimal_param(th_val, sig_digits))
        )
        u_clean.append(u_f)
        th_clean.append(th_f)

    if not u_clean or u_clean[-1] != T_frac:
        u_clean.append(T_frac)
        th_val = float(th_arr[-1])
        th_clean.append(
            Fraction(0)
            if th_val <= 1e-12
            else _to_fraction(_format_decimal_param(th_val, sig_digits))
        )
    return u_clean, th_clean


def optimize_layercake_params(
    k: int,
    *,
    n_layers: int = 192,
    two_pole: bool = False,
    maxiter: int = 250,
    x0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Optimize (A1, B1, beta1, T) [and optionally 2-pole terms] via Nelder-Mead."""
    log_k = math.log(k)
    init_1 = (
        np.asarray(x0, dtype=np.float64)
        if x0 is not None
        else np.array([log_k + 0.1, 2.7 * log_k, 0.996, math.log(0.06)], dtype=np.float64)
    )

    def neg_obj_1(x: np.ndarray) -> float:
        a1, b1, bt1, lT = (float(v) for v in x)
        if (
            a1 <= 1.0
            or a1 > 32.0
            or b1 < 0.0
            or bt1 <= 0.2
            or bt1 > 3.0
            or lT < -10.0
            or lT > -0.02
        ):
            return 0.0
        T = math.exp(lT)
        val, _, _ = evaluate_layercake_float64(
            k, math.expm1(a1) / T, b1, bt1, T, n_layers=n_layers
        )
        return -val

    res1 = minimize(
        neg_obj_1,
        init_1,
        method="Nelder-Mead",
        options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-8},
    )
    a1, b1, bt1, lT = (float(v) for v in res1.x)
    T = math.exp(lT)
    best: dict[str, Any] = {
        "A1": math.expm1(a1) / T,
        "B1": max(0.0, b1),
        "beta1": bt1,
        "c": 0.0,
        "A2": 1.0,
        "B2": 0.0,
        "beta2": 1.0,
        "T": T,
        "estimated_M_k": -float(res1.fun),
        "x_opt": res1.x.copy(),
    }

    if two_pole:
        x0_2 = np.array(
            [a1, max(0.0, b1), bt1, 0.02, max(2.0, a1 - 0.5), max(0.0, b1) * 0.5, 1.2, lT],
            dtype=np.float64,
        )

        def neg_obj_2(x: np.ndarray) -> float:
            va1, vb1, vbt1, cv, va2, vb2, vbt2, vlT = (float(v) for v in x)
            if (
                va1 <= 1.0
                or va1 > 32.0
                or vb1 < 0.0
                or vbt1 <= 0.2
                or vbt1 > 3.0
                or cv < 0.0
                or cv > 3.0
                or va2 <= 1.0
                or va2 > 32.0
                or vb2 < 0.0
                or vbt2 <= 0.2
                or vbt2 > 3.0
                or vlT < -10.0
                or vlT > -0.02
            ):
                return 0.0
            Tv = math.exp(vlT)
            val, _, _ = evaluate_layercake_float64(
                k,
                math.expm1(va1) / Tv,
                vb1,
                vbt1,
                Tv,
                c=cv,
                A2=math.expm1(va2) / Tv,
                B2=vb2,
                beta2=vbt2,
                n_layers=n_layers,
            )
            return -val

        res2 = minimize(
            neg_obj_2,
            x0_2,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-8},
        )
        if -float(res2.fun) > best["estimated_M_k"]:
            va1, vb1, vbt1, cv, va2, vb2, vbt2, vlT = (float(v) for v in res2.x)
            Tv = math.exp(vlT)
            best = {
                "A1": math.expm1(va1) / Tv,
                "B1": max(0.0, vb1),
                "beta1": vbt1,
                "c": max(0.0, cv),
                "A2": math.expm1(va2) / Tv,
                "B2": max(0.0, vb2),
                "beta2": vbt2,
                "T": Tv,
                "estimated_M_k": -float(res2.fun),
                "x_opt": res2.x.copy(),
            }

    return best


def _compute_diameter_bound(
    k: int,
    *,
    use_prime_window_scan: bool,
    max_windows: int = 2_000,
) -> tuple[int, str]:
    """Compute rigorous diameter upper bound via exact prime-window scan or Rosser-Schoenfeld."""
    if use_prime_window_scan:
        diam, _, p_first, p_last = scan_prime_window_tuple(
            k, max_windows=max_windows, materialize_tuple=False
        )
        return diam, f"prime_window[{p_first:,}..{p_last:,}] ({k:,} consecutive primes > {k:,})"
    rs_diam = rosser_schoenfeld_prime_window_bound(k)
    return rs_diam, f"rosser_schoenfeld_prime_window_bound (all {k:,} consecutive primes > {k:,})"


def _record_from_cert(
    spec: dict[str, Any],
    cert: TwoPoleIntervalCertResult,
    *,
    max_windows: int = 2_000,
) -> LayerCakeMultiPrimeRecord:
    diam, method = _compute_diameter_bound(
        cert.k,
        use_prime_window_scan=bool(spec.get("use_prime_window_scan", False)),
        max_windows=max_windows,
    )
    return LayerCakeMultiPrimeRecord(
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
        k=cert.k,
        A1_str=cert.A1_str,
        B1_str=cert.B1_str,
        beta1_str=cert.beta1_str,
        c_str=cert.c_str,
        A2_str=cert.A2_str,
        B2_str=cert.B2_str,
        beta2_str=cert.beta2_str,
        T_str=cert.T_str,
        n_layers=cert.n_layers,
        n_subintervals=cert.n_subintervals,
        dps=cert.dps,
        M_k_lower_bound=cert.M_k_lower_bound,
        M_k_lower_bound_str=cert.M_k_lower_bound_str,
        certified_iv=cert.certified_above_threshold,
        diameter_upper_bound=diam,
        diameter_method=method,
        elapsed_seconds=cert.elapsed_seconds,
        phase6_k=spec.get("phase6_k"),
        phase6_diameter=spec.get("phase6_diameter"),
        phase8_k=spec.get("phase8_k"),
        phase8_diameter=spec.get("phase8_diameter"),
        gamma1_lo=cert.gamma1_lo,
        gamma2_lo=cert.gamma2_lo,
        gamma2_hi=cert.gamma2_hi,
    )


def verify_layercake_spec(
    spec: dict[str, Any],
    *,
    dps: int | None = None,
    prime_window_max_windows: int = 2_000,
) -> LayerCakeMultiPrimeRecord:
    """Directly verify one exact rational Layer-Cake spec in outward-rounded mpmath.iv."""
    k = int(spec["k"])
    A1_s = str(spec["A1_str"])
    B1_s = str(spec["B1_str"])
    beta1_s = str(spec["beta1_str"])
    c_s = str(spec.get("c_str", "0"))
    A2_s = str(spec.get("A2_str", "1"))
    B2_s = str(spec.get("B2_str", "0"))
    beta2_s = str(spec.get("beta2_str", "1"))
    T_s = str(spec["T_str"])
    n_layers = int(spec.get("n_layers", 192))
    n_lin = int(spec.get("n_lin", 512))
    n_log = int(spec.get("n_log", 0))
    eff_dps = int(dps if dps is not None else spec.get("dps", 45))

    _, u_arr, th_arr = evaluate_layercake_float64(
        k,
        float(_to_fraction(A1_s)),
        float(_to_fraction(B1_s)),
        float(_to_fraction(beta1_s)),
        float(_to_fraction(T_s)),
        c=float(_to_fraction(c_s)),
        A2=float(_to_fraction(A2_s)),
        B2=float(_to_fraction(B2_s)),
        beta2=float(_to_fraction(beta2_s)),
        n_layers=n_layers,
    )
    u_fracs, th_fracs = build_layer_fractions(T_s, u_arr, th_arr)

    cert = certify_two_pole_separable_iv(
        k=k,
        A1=A1_s,
        B1=B1_s,
        beta1=beta1_s,
        T=T_s,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        threshold=float(spec["threshold"]),
        c=c_s,
        A2=A2_s,
        B2=B2_s,
        beta2=beta2_s,
        n_lin=n_lin,
        n_log=n_log,
        dps=eff_dps,
    )
    return _record_from_cert(spec, cert, max_windows=prime_window_max_windows)


def verify_all_layercake_h3_h4_h5(
    *,
    dps: int | None = None,
    prime_window_max_windows: int = 2_000,
) -> list[LayerCakeMultiPrimeRecord]:
    """Re-verify all three winning exact rational Layer-Cake specs (H_3, H_4, H_5) in mpmath.iv."""
    return [
        verify_layercake_spec(
            spec,
            dps=dps,
            prime_window_max_windows=prime_window_max_windows,
        )
        for spec in ALL_CERTIFIED_SPECS
    ]


def search_minimal_k_layercake(
    *,
    label: str,
    m: int,
    threshold: float,
    k_lo: int,
    k_hi: int,
    n_layers: int = 192,
    n_lin: int = 512,
    dps: int = 45,
    use_prime_window_scan: bool = False,
    phase6_k: int | None = None,
    phase6_diameter: int | None = None,
    phase8_k: int | None = None,
    phase8_diameter: int | None = None,
) -> LayerCakeMultiPrimeRecord:
    """Search for the smallest k in [k_lo, k_hi] certifiable above `threshold` via Layer-Cake iv."""
    mid0 = (k_lo + k_hi) // 2
    opt0 = optimize_layercake_params(mid0, n_layers=n_layers, maxiter=200)
    A1, B1, bt1, T = opt0["A1"], opt0["B1"], opt0["beta1"], opt0["T"]

    lo, hi = k_lo, k_hi
    while hi - lo > max(2, int(2e-5 * hi)):
        mid = (lo + hi) // 2
        est, _, _ = evaluate_layercake_float64(mid, A1, B1, bt1, T, n_layers=n_layers)
        if est > threshold + 2.5e-4:
            hi = mid
        else:
            lo = mid + 1

    opt1 = optimize_layercake_params(hi, n_layers=n_layers, maxiter=220, x0=opt0["x_opt"])
    A1, B1, bt1, T = opt1["A1"], opt1["B1"], opt1["beta1"], opt1["T"]

    lo2, hi2 = max(k_lo, int(hi * 0.992)), hi
    while hi2 - lo2 > max(1, int(1e-6 * hi2)):
        mid = (lo2 + hi2) // 2
        est, _, _ = evaluate_layercake_float64(mid, A1, B1, bt1, T, n_layers=n_layers)
        if est > threshold + 1.8e-4:
            hi2 = mid
        else:
            lo2 = mid + 1

    k_cand = hi2
    A1_s = _format_decimal_param(A1, 10)
    B1_s = _format_decimal_param(B1, 10)
    bt1_s = _format_decimal_param(bt1, 10)
    T_s = _format_decimal_param(T, 10)

    for _ in range(6):
        spec = {
            "label": label,
            "m": m,
            "threshold": threshold,
            "k": k_cand,
            "A1_str": A1_s,
            "B1_str": B1_s,
            "beta1_str": bt1_s,
            "c_str": "0",
            "A2_str": "1",
            "B2_str": "0",
            "beta2_str": "1",
            "T_str": T_s,
            "n_layers": n_layers,
            "n_lin": n_lin,
            "n_log": 0,
            "dps": dps,
            "use_prime_window_scan": use_prime_window_scan,
            "phase6_k": phase6_k,
            "phase6_diameter": phase6_diameter,
            "phase8_k": phase8_k,
            "phase8_diameter": phase8_diameter,
        }
        rec = verify_layercake_spec(spec)
        if rec.certified_iv:
            return rec
        k_cand = int(k_cand * 1.0002) + 1
    return rec


def _fmt_opt_int(val: int | None) -> str:
    return f"{val:,}" if val is not None else "—"


def _fmt_delta(old: int | None, new: int) -> str:
    if old is None or old <= 0:
        return "**NEW (first-ever)**"
    saved = old - new
    pct = 100.0 * saved / old
    return f"-{saved:,} (-{pct:.2f}%)"


def render_markdown(records: Sequence[LayerCakeMultiPrimeRecord]) -> str:
    """Render publication-grade GFM report comparing Phase 6 -> Phase 8 -> Phase 9."""
    lines: list[str] = [
        "# Phase 9 Workstream 1: Layer-Cake Outward-Rounded `mpmath.iv` Certificates for $H_3, H_4, H_5$",
        "",
        "Outward-rounded interval-arithmetic (`mpmath.iv`, `dps = 45`) certification of $M_k(F) > 4(m-1)$",
        "under the classical Bombieri–Vinogradov theorem ($\\vartheta = 1/2$) using the 192-layer",
        "**Layer-Cake Chernoff** separable sieve (`certify_two_pole_separable_iv`):",
        "",
        "$$g(t) = e^{-B_1 t} (1 + A_1 t)^{-\\beta_1}, \\qquad t \\in [0, T],$$",
        "",
        "with exact summation-by-parts layer-cake decomposition over $0 < u_1 < \\cdots < u_{192} = T$",
        "and per-layer Chernoff exponents $\\theta_1, \\dots, \\theta_{192} \\ge 0$.",
        "",
        "## Tuple Size $k$ Progression: Phase 6 $\\to$ Phase 8 $\\to$ Phase 9",
        "",
        "| Bound | $m$ | Threshold $4(m-1)$ | Phase 6 $k$ (Single-Pole) | Phase 8 $k$ (Exp-Tilted) | Phase 9 $k$ (Layer-Cake) | vs. Phase 8 | vs. Phase 6 | `mpmath.iv` Lower Bound | Certified |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for rec in records:
        cert_badge = "YES" if rec.certified_iv else "NO"
        lines.append(
            f"| ${rec.label}$ | {rec.m} | {rec.threshold:.1f} "
            f"| {_fmt_opt_int(rec.phase6_k)} | {_fmt_opt_int(rec.phase8_k)} "
            f"| **{rec.k:,}** | {_fmt_delta(rec.phase8_k, rec.k)} "
            f"| {_fmt_delta(rec.phase6_k, rec.k)} "
            f"| `{rec.M_k_lower_bound_str}` | **{cert_badge}** |"
        )

    lines.extend(
        [
            "",
            "## Prime Gap Upper Bound $H_{m-1}$ Progression: Phase 6 $\\to$ Phase 8 $\\to$ Phase 9",
            "",
            "| Bound | $m$ | Phase 6 $H_{m-1}$ | Phase 8 $H_{m-1}$ | Phase 9 $H_{m-1}$ | vs. Phase 8 | vs. Phase 6 | Diameter Method |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for rec in records:
        lines.append(
            f"| ${rec.label}$ | {rec.m} "
            f"| {_fmt_opt_int(rec.phase6_diameter)} | {_fmt_opt_int(rec.phase8_diameter)} "
            f"| **{rec.diameter_upper_bound:,}** | {_fmt_delta(rec.phase8_diameter, rec.diameter_upper_bound)} "
            f"| {_fmt_delta(rec.phase6_diameter, rec.diameter_upper_bound)} "
            f"| `{rec.diameter_method}` |"
        )

    lines.extend(
        [
            "",
            "## Exact Certified Rational Parameters (`Fraction` Inputs to `mpmath.iv`)",
            "",
        ]
    )

    for rec in records:
        lines.extend(
            [
                f"### ${rec.label}$ ($m = {rec.m}$ primes in bounded intervals, $M_k(F) > {rec.threshold:.1f}$)",
                "",
                f"- **Certified tuple size:** $k = {rec.k:,}$",
                f"- **Certified gap upper bound:** ${rec.label} \\le {rec.diameter_upper_bound:,}$",
                f"- **Diameter method:** `{rec.diameter_method}`",
                "- **Exact rational parameters:**",
                f"  - $A_1 = \\texttt{{{rec.A1_str}}}$",
                f"  - $B_1 = \\texttt{{{rec.B1_str}}}$",
                f"  - $\\beta_1 = \\texttt{{{rec.beta1_str}}}$",
                f"  - $c = \\texttt{{{rec.c_str}}}$",
                f"  - $T = \\texttt{{{rec.T_str}}}$",
                f"- **Layer-cake `mpmath.iv` settings:** `n_layers = {rec.n_layers}`, `n_subintervals = {rec.n_subintervals}`, `dps = {rec.dps}`",
                f"- **Provable lower bound:** $M_{{{rec.k:,}}}(F) \\ge \\texttt{{{rec.M_k_lower_bound_str}}} > {rec.threshold:.1f}$ (verified in `{rec.elapsed_seconds:.2f}s`)",
                f"- **Interval enclosures:** $\\gamma_1 \\ge \\texttt{{{rec.gamma1_lo}}}$, $\\gamma_2 \\in [\\texttt{{{rec.gamma2_lo}}}, \\texttt{{{rec.gamma2_hi}}}]$",
                "",
            ]
        )

    lines.extend(
        [
            "## Reproducibility",
            "",
            "Re-verify all three outward-rounded `mpmath.iv` certificates (under 15 seconds total):",
            "",
            "```bash",
            "uv run pytest tests/test_phase9_h3_h4_h5.py -v",
            "```",
            "",
            "Regenerate this report directly from the certified exact rational parameters:",
            "",
            "```bash",
            "uv run python -m hl1_harness.layercake_h3_h4_h5",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _default_report_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "results"
        / "phase9"
        / "h3_h4_h5_layercake_certificates.md"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify and report Phase 9 Layer-Cake mpmath.iv certificates for H_3, H_4, H_5."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_report_path(),
        help="Output Markdown certificate report path.",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=None,
        help="Optional override for mpmath.iv decimal precision.",
    )
    args = parser.parse_args()

    recs = verify_all_layercake_h3_h4_h5(dps=args.dps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(recs), encoding="utf-8")

    for r in recs:
        print(
            f"{r.label} (m={r.m}): k={r.k:,}, M_k >= {r.M_k_lower_bound_str} > {r.threshold}, "
            f"{r.label} <= {r.diameter_upper_bound:,}, certified_iv={r.certified_iv} ({r.elapsed_seconds:.2f}s)"
        )
