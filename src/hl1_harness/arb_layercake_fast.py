"""Phase 13 Suggestion #1: C-Speed FLINT/Arb Ball-Arithmetic Layer-Cake Certifier.

Provides a 100% rigorous outward-rounded layer-cake Chernoff certifier for the
Maynard-Tao sieve functional M_k(F) = k * J_k(F) / I_k(F) of the separable weight
    g(t) = exp(-B_1 * t) * (1 + A_1 * t)^{-beta_1}   on [0, T],
with dual backends:

1. ``backend="flint_arb"``:
   Uses C-level FLINT/Arb arbitrary-precision ball arithmetic (``flint.arb`` with
   ``flint.ctx.prec = prec_bits``) for exact closed-form power integrals,
   convexity-based midpoint-tangent lower bounds & linear-secant upper bounds on
   ``exp(c * t)``, and summation-by-parts layer-cake Chernoff bounds.
2. ``backend="mpmath_iv"``:
   Optimized outward-rounded ``mpmath.iv`` fallback (``iv.prec = prec_bits``)
   using a precomputed exact rational grid, single-pass nodal ``log(1 + A1*t_j)``
   and power evaluations, precomputed ``inv_h`` reciprocals, and a shared
   power-integral table cache across repeated certifications on the same grid.
3. ``backend="auto"`` (default):
   Automatically selects ``"flint_arb"`` when ``python-flint`` is installed and
   falls back seamlessly to ``"mpmath_iv"`` otherwise.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import mpmath
from mpmath import iv

from hl1_harness.interval_certifier import _exact_to_iv
from hl1_harness.multipole_interval_sieve import _format_decimal_param, _iv_endpoint_str
from hl1_harness.piecewise_h2_pusher import (
    TwoPoleLayerCakeSieve,
    _build_hybrid_grid_fractions,
    _to_fraction,
    certify_two_pole_separable_iv,
)

try:
    from flint import arb as _flint_arb
    from flint import ctx as _flint_ctx
    from flint import fmpq as _flint_fmpq

    _HAS_FLINT = True
except ImportError:
    _flint_arb = None
    _flint_ctx = None
    _flint_fmpq = None
    _HAS_FLINT = False


# Record certified k = 15,707 witness parameters from Phase 8 (H_2 <= 168,828).
DEFAULT_K15707_PARAMS: dict[str, Fraction] = {
    "A1": Fraction(85513491, 625),
    "B1": Fraction(461026999, 20000000),
    "beta1": Fraction(4929875029, 5000000000),
    "T": Fraction(603394487, 5000000000),
}

# Bounded shared power-integral table cache keyed by
# (backend, prec_bits, A1_f, beta1_f, tuple(grid_fracs)).
_POWER_TABLE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_POWER_TABLE_CACHE_MAX = 32


def has_flint() -> bool:
    """Return True if python-flint (``flint.arb``) is installed and importable."""
    return bool(_HAS_FLINT and _flint_arb is not None and _flint_ctx is not None)


def clear_power_integral_cache() -> None:
    """Clear the shared precomputed power-integral table cache."""
    _POWER_TABLE_CACHE.clear()


@dataclass
class FastIntervalCertResult:
    """Certified outward-rounded layer-cake Chernoff lower bound (FLINT/Arb or mpmath.iv)."""

    k: int
    A1_str: str
    B1_str: str
    beta1_str: str
    T_str: str
    n_layers: int
    n_subintervals: int
    prec_bits: int
    threshold: float
    backend_used: str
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

    def render_markdown(self) -> str:
        status = "CERTIFIED" if self.certified_above_threshold else "NOT CERTIFIED"
        lines = [
            f"### Fast Layer-Cake Interval Certificate (`{self.backend_used}`)",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Status | **{status}** (`M_{self.k}(F) >= {self.M_k_lower_bound:.12f}`, threshold `{self.threshold}`) |",
            f"| Backend | `{self.backend_used}` (`prec_bits={self.prec_bits}`) |",
            f"| Parameters | `A1={self.A1_str}`, `B1={self.B1_str}`, `beta1={self.beta1_str}`, `T={self.T_str}` |",
            f"| Grid | `n_layers={self.n_layers}`, `n_subintervals={self.n_subintervals}` |",
            f"| `gamma1_lo` | `{self.gamma1_lo}` |",
            f"| `gamma2` enclosure | `[{self.gamma2_lo}, {self.gamma2_hi}]` |",
            f"| `M_k_lower_bound` | `{self.M_k_lower_bound_str}` |",
            f"| Elapsed | `{self.elapsed_seconds:.4f}s` |",
        ]
        if self.diagnostics:
            lines.append("")
            lines.append("**Diagnostics:**")
            for diag in self.diagnostics:
                lines.append(f"- {diag}")
        return "\n".join(lines)


@dataclass
class LayerCakeBenchmarkResult:
    """Comparison of fast layer-cake certifier vs baseline ``certify_two_pole_separable_iv``."""

    k: int
    threshold: float
    n_layers: int
    n_subintervals: int
    prec_bits: int
    flint_available: bool
    fast_backend: str
    fast_elapsed_seconds: float
    baseline_elapsed_seconds: float
    speedup: float
    fast_M_k_lower_bound: float
    baseline_M_k_lower_bound: float
    abs_diff: float
    both_certified: bool
    fast_result: dict[str, Any]
    baseline_result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown(self) -> str:
        lines = [
            "### Layer-Cake Backend Benchmark",
            "",
            "| Metric | Fast (`arb_layercake_fast`) | Baseline (`certify_two_pole_separable_iv`) |",
            "| --- | --- | --- |",
            f"| Backend | `{self.fast_backend}` (`prec_bits={self.prec_bits}`) | `mpmath.iv` |",
            f"| `k` / `threshold` | `{self.k}` / `{self.threshold}` | `{self.k}` / `{self.threshold}` |",
            f"| `M_k_lower_bound` | `{self.fast_M_k_lower_bound:.12f}` | `{self.baseline_M_k_lower_bound:.12f}` |",
            f"| Elapsed (s) | `{self.fast_elapsed_seconds:.4f}` | `{self.baseline_elapsed_seconds:.4f}` |",
            f"| Speedup | **{self.speedup:.2f}x** | `1.00x` |",
            f"| `|fast - baseline|` | `{self.abs_diff:.3e}` | — |",
            f"| Both Certified | `{self.both_certified}` | `flint_available={self.flint_available}` |",
        ]
        return "\n".join(lines)


def _compute_layer_schedule(
    k: int,
    A1_f: Fraction,
    B1_f: Fraction,
    beta1_f: Fraction,
    T_f: Fraction,
    n_layers: int,
) -> tuple[list[Fraction], list[Fraction]]:
    """Compute float64 layer-cake (u_m, theta_m) and quantize to exact Fractions."""
    sieve = TwoPoleLayerCakeSieve()
    _, u_arr, th_arr = sieve.compute_layers_and_thetas(
        k,
        float(A1_f),
        float(B1_f),
        float(beta1_f),
        float(T_f),
        n_layers=n_layers,
    )
    u_clean: list[Fraction] = []
    th_clean: list[Fraction] = []
    n_arr = len(u_arr)
    for idx in range(n_arr):
        u_f = T_f if idx == n_arr - 1 else _to_fraction(_format_decimal_param(float(u_arr[idx]), 8))
        if u_f <= 0 or (idx < n_arr - 1 and u_f >= T_f):
            continue
        if u_clean and u_f <= u_clean[-1]:
            continue
        th_val = float(th_arr[idx])
        th_f = Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
        u_clean.append(u_f)
        th_clean.append(th_f)

    if not u_clean or u_clean[-1] != T_f:
        u_clean.append(T_f)
        th_val = float(th_arr[-1])
        th_clean.append(
            Fraction(0) if th_val <= 1e-12 else _to_fraction(_format_decimal_param(th_val, 8))
        )
    return u_clean, th_clean


def _cache_put(key: tuple[Any, ...], value: dict[str, Any]) -> None:
    if len(_POWER_TABLE_CACHE) >= _POWER_TABLE_CACHE_MAX:
        _POWER_TABLE_CACHE.pop(next(iter(_POWER_TABLE_CACHE)))
    _POWER_TABLE_CACHE[key] = value


# ---------------------------------------------------------------------------
# 1. FLINT/Arb C-Speed Outward-Rounded Ball-Arithmetic Backend
# ---------------------------------------------------------------------------


def _frac_to_arb(f: Fraction) -> Any:
    return _flint_arb(_flint_fmpq(f.numerator, f.denominator))


def _arb_to_float_lo(x: Any) -> float:
    """Convert an arb lower endpoint to a rigorously sound IEEE-754 float <= x."""
    lo = x.lower()
    f = float(lo)
    if math.isfinite(f):
        while not (_flint_arb(f) <= lo):
            f = math.nextafter(f, -math.inf)
    return f


def _arb_power_integrals(
    alpha_f: Fraction,
    A1_a: Any,
    inv_A: Any,
    hs: list[Any],
    log_u: list[Any],
) -> list[Any]:
    """Compute exact closed-form int_{t_j}^{t_{j+1}} (1 + A1*t)^{-alpha} dt in flint.arb."""
    N = len(hs)
    if alpha_f == 0:
        return list(hs)
    if alpha_f == 1:
        return [(log_u[j + 1] - log_u[j]) * inv_A for j in range(N)]
    one_minus_a = _frac_to_arb(1 - alpha_f)
    inv_denom = _flint_arb(1) / (A1_a * one_minus_a)
    pow_nodes = [(one_minus_a * lu).exp() for lu in log_u]
    return [(pow_nodes[j + 1] - pow_nodes[j]) * inv_denom for j in range(N)]


def _build_power_table_arb(
    A1_f: Fraction,
    beta1_f: Fraction,
    grid_fracs: list[Fraction],
    prec_bits: int,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    cache_key = ("flint_arb", prec_bits, A1_f, beta1_f, tuple(grid_fracs))
    if use_cache and cache_key in _POWER_TABLE_CACHE:
        return _POWER_TABLE_CACHE[cache_key]

    N = len(grid_fracs) - 1
    one = _flint_arb(1)
    half = one / _flint_arb(2)
    A1_a = _frac_to_arb(A1_f)
    inv_A = one / A1_a

    ts = [_frac_to_arb(tf) for tf in grid_fracs]
    hs = [ts[j + 1] - ts[j] for j in range(N)]
    inv_hs = [one / h for h in hs]
    tms = [ts[j] + half * hs[j] for j in range(N)]
    log_u = [(one + A1_a * t).log() for t in ts]

    pb1 = _arb_power_integrals(beta1_f, A1_a, inv_A, hs, log_u)
    pb1_m1 = _arb_power_integrals(beta1_f - 1, A1_a, inv_A, hs, log_u)
    qb1 = [(pb1_m1[j] - pb1[j]) * inv_A for j in range(N)]
    sb1 = [qb1[j] - tms[j] * pb1[j] for j in range(N)]

    two_beta1_f = 2 * beta1_f
    p2b1 = _arb_power_integrals(two_beta1_f, A1_a, inv_A, hs, log_u)
    p2b1_m1 = _arb_power_integrals(two_beta1_f - 1, A1_a, inv_A, hs, log_u)
    q2b1 = [(p2b1_m1[j] - p2b1[j]) * inv_A for j in range(N)]
    r2b1 = [q2b1[j] - ts[j] * p2b1[j] for j in range(N)]
    s2b1 = [q2b1[j] - tms[j] * p2b1[j] for j in range(N)]

    # Exact linear-secant nodal quadrature weights:
    #   sum_{j=0}^{N-1} [e_j * p2b1_j + ((e_{j+1} - e_j)/h_j) * r2b1_j] == sum_{j=0}^{N} e_j * w_nodes[j]
    zero = _flint_arb(0)
    w_nodes = [zero] * (N + 1)
    for j in range(N):
        w_right = r2b1[j] * inv_hs[j]
        w_left = p2b1[j] - w_right
        w_nodes[j] = w_nodes[j] + w_left
        w_nodes[j + 1] = w_nodes[j + 1] + w_right

    table = {
        "N": N,
        "ts": ts,
        "hs": hs,
        "inv_hs": inv_hs,
        "tms": tms,
        "pb1": pb1,
        "sb1": sb1,
        "p2b1": p2b1,
        "r2b1": r2b1,
        "s2b1": s2b1,
        "w_nodes": w_nodes,
    }
    if use_cache:
        _cache_put(cache_key, table)
    return table


def _certify_flint_arb(
    k: int,
    A1_f: Fraction,
    B1_f: Fraction,
    beta1_f: Fraction,
    T_f: Fraction,
    u_fracs: list[Fraction],
    th_fracs: list[Fraction],
    grid_fracs: list[Fraction],
    layer_indices: list[int],
    threshold: float,
    prec_bits: int,
    t_start: float,
    *,
    use_cache: bool = True,
) -> FastIntervalCertResult:
    N = len(grid_fracs) - 1
    M = len(u_fracs)

    old_prec = _flint_ctx.prec
    _flint_ctx.prec = prec_bits
    try:
        zero = _flint_arb(0)
        one = _flint_arb(1)
        two = _flint_arb(2)

        B1_a = _frac_to_arb(B1_f)
        b1_zero = B1_f == 0
        c1_g1 = -B1_a
        c1_g2 = -two * B1_a

        tbl = _build_power_table_arb(A1_f, beta1_f, grid_fracs, prec_bits, use_cache=use_cache)
        ts = tbl["ts"]
        tms = tbl["tms"]
        pb1 = tbl["pb1"]
        sb1 = tbl["sb1"]
        p2b1 = tbl["p2b1"]
        s2b1 = tbl["s2b1"]
        w_nodes = tbl["w_nodes"]

        G_lo_prefix: list[Any] = [zero] * (N + 1)
        gamma2_lo_sum = zero
        gamma2_hi_sum = zero

        if b1_zero:
            for j in range(N):
                seg_g1 = pb1[j].lower()
                G_lo_prefix[j + 1] = G_lo_prefix[j] + (seg_g1 if seg_g1 > zero else zero)
                gamma2_lo_sum = gamma2_lo_sum + p2b1[j]
            gamma2_hi_sum = gamma2_lo_sum
        else:
            e2_nodes = [(c1_g2 * t).exp() for t in ts]
            for j in range(N):
                tm = tms[j]
                e1_m = (c1_g1 * tm).exp()
                g1_seg_lo = (e1_m * (pb1[j] + c1_g1 * sb1[j])).lower()
                G_lo_prefix[j + 1] = G_lo_prefix[j] + (g1_seg_lo if g1_seg_lo > zero else zero)

                e2_m = (c1_g2 * tm).exp()
                gamma2_lo_sum = gamma2_lo_sum + e2_m * (p2b1[j] + c1_g2 * s2b1[j])
            for ej, wj in zip(e2_nodes, w_nodes):
                gamma2_hi_sum = gamma2_hi_sum + ej * wj

        gamma1_lo_a = G_lo_prefix[N].lower()
        gamma2_lo_a = gamma2_lo_sum.lower()
        gamma2_hi_a = gamma2_hi_sum.upper()

        if not (gamma1_lo_a > zero and gamma2_lo_a > zero and gamma2_hi_a > zero):
            elapsed = time.perf_counter() - t_start
            return FastIntervalCertResult(
                k=k,
                A1_str=str(A1_f),
                B1_str=str(B1_f),
                beta1_str=str(beta1_f),
                T_str=str(T_f),
                n_layers=M,
                n_subintervals=N,
                prec_bits=prec_bits,
                threshold=threshold,
                backend_used="flint_arb",
                gamma1_lo=str(gamma1_lo_a),
                gamma2_lo=str(gamma2_lo_a),
                gamma2_hi=str(gamma2_hi_a),
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                elapsed_seconds=elapsed,
                diagnostics=["Non-positive enclosure endpoint; increase n_subintervals or prec_bits."],
            )

        km1_a = _flint_arb(k - 1)
        mgf_hi_cache: dict[Fraction, Any] = {}
        q_lo_list: list[Any] = []
        G_layer_lo_list: list[Any] = []

        for u_f, th_f, g_idx in zip(u_fracs, th_fracs, layer_indices):
            G_layer_lo_list.append(G_lo_prefix[g_idx].lower())
            if th_f == 0:
                q_lo_list.append(zero)
                continue

            if th_f not in mgf_hi_cache:
                c1_num_f = th_f - 2 * B1_f
                if c1_num_f == 0:
                    num_hi_sum = sum(p2b1, zero)
                else:
                    c1_num = _frac_to_arb(c1_num_f)
                    num_hi_sum = zero
                    for tj, wj in zip(ts, w_nodes):
                        num_hi_sum = num_hi_sum + (c1_num * tj).exp() * wj
                mgf_hi_cache[th_f] = (num_hi_sum.upper() / gamma2_lo_a).upper()

            th_a = _frac_to_arb(th_f)
            u_a = _frac_to_arb(u_f)
            mgf_hi_a = mgf_hi_cache[th_f]
            log_p_a = -th_a * (one - u_a) + km1_a * mgf_hi_a.log()
            if log_p_a.upper() < zero:
                p_hi_a = log_p_a.upper().exp().upper()
                q_cand = one - p_hi_a
                q_lo = q_cand.lower() if q_cand.lower() > zero else zero
            else:
                q_lo = zero
            q_lo_list.append(q_lo)

        # Enforce monotone non-increasing q_mono <= q_lo_list
        q_mono: list[Any] = [q_lo_list[0]]
        for m in range(1, M):
            q_cur = q_lo_list[m]
            q_prev = q_mono[-1]
            diff = q_cur - q_prev
            if diff.upper() <= zero:
                q_mono.append(q_cur)
            elif diff.lower() >= zero:
                q_mono.append(q_prev)
            else:
                cand = (q_prev - abs(diff).upper()).lower()
                q_mono.append(cand if cand > zero else zero)

        # Exact summation by parts
        eff_lo_a = (G_layer_lo_list[-1] * G_layer_lo_list[-1]) * q_mono[-1]
        for m in range(M - 1):
            dq_lo = (q_mono[m] - q_mono[m + 1]).lower()
            if dq_lo > zero:
                eff_lo_a = eff_lo_a + (G_layer_lo_list[m] * G_layer_lo_list[m]) * dq_lo

        mk_lo_a = _flint_arb(k) * eff_lo_a.lower() / gamma2_hi_a
        mk_lo_ep = mk_lo_a.lower()
        thresh_a = _frac_to_arb(_to_fraction(threshold))
        certified = bool(mk_lo_ep > thresh_a)
        mk_lo_float = _arb_to_float_lo(mk_lo_ep)
        elapsed = time.perf_counter() - t_start

        diags = [
            f"FLINT/Arb layer-cake (prec_bits={prec_bits}, N={N}, layers={M}, unique_thetas={len(mgf_hi_cache)}):",
            f"gamma1_lo = {gamma1_lo_a}, gamma2 in [{gamma2_lo_a}, {gamma2_hi_a}]",
            f"q_1 = {q_mono[0]}, q_M = {q_mono[-1]}",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {mk_lo_ep} ({'>' if certified else '<='} {threshold}) in {elapsed:.4f}s.",
        ]

        return FastIntervalCertResult(
            k=k,
            A1_str=str(A1_f),
            B1_str=str(B1_f),
            beta1_str=str(beta1_f),
            T_str=str(T_f),
            n_layers=M,
            n_subintervals=N,
            prec_bits=prec_bits,
            threshold=threshold,
            backend_used="flint_arb",
            gamma1_lo=str(gamma1_lo_a),
            gamma2_lo=str(gamma2_lo_a),
            gamma2_hi=str(gamma2_hi_a),
            M_k_lower_bound=mk_lo_float,
            M_k_lower_bound_str=str(mk_lo_ep),
            certified_above_threshold=certified,
            elapsed_seconds=elapsed,
            diagnostics=diags,
        )
    finally:
        _flint_ctx.prec = old_prec


# ---------------------------------------------------------------------------
# 2. Optimized Outward-Rounded mpmath.iv Fallback Backend
# ---------------------------------------------------------------------------


def _iv_power_integrals(
    alpha_f: Fraction,
    A1_iv: Any,
    inv_A: Any,
    hs: list[Any],
    log_u: list[Any],
) -> list[Any]:
    """Compute exact closed-form int_{t_j}^{t_{j+1}} (1 + A1*t)^{-alpha} dt in mpmath.iv."""
    N = len(hs)
    if alpha_f == 0:
        return list(hs)
    if alpha_f == 1:
        return [(log_u[j + 1] - log_u[j]) * inv_A for j in range(N)]
    one_minus_a = _exact_to_iv(1 - alpha_f)
    inv_denom = iv.mpf(1) / (A1_iv * one_minus_a)
    pow_nodes = [iv.exp(one_minus_a * lu) for lu in log_u]
    return [(pow_nodes[j + 1] - pow_nodes[j]) * inv_denom for j in range(N)]


def _build_power_table_iv(
    A1_f: Fraction,
    beta1_f: Fraction,
    grid_fracs: list[Fraction],
    prec_bits: int,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    cache_key = ("mpmath_iv", prec_bits, A1_f, beta1_f, tuple(grid_fracs))
    if use_cache and cache_key in _POWER_TABLE_CACHE:
        return _POWER_TABLE_CACHE[cache_key]

    N = len(grid_fracs) - 1
    one = iv.mpf(1)
    half = one / iv.mpf(2)
    A1_iv = _exact_to_iv(A1_f)
    inv_A = one / A1_iv

    ts = [_exact_to_iv(tf) for tf in grid_fracs]
    hs = [ts[j + 1] - ts[j] for j in range(N)]
    inv_hs = [one / h for h in hs]
    tms = [ts[j] + half * hs[j] for j in range(N)]
    log_u = [iv.log(one + A1_iv * t) for t in ts]

    pb1 = _iv_power_integrals(beta1_f, A1_iv, inv_A, hs, log_u)
    pb1_m1 = _iv_power_integrals(beta1_f - 1, A1_iv, inv_A, hs, log_u)
    qb1 = [(pb1_m1[j] - pb1[j]) * inv_A for j in range(N)]
    sb1 = [qb1[j] - tms[j] * pb1[j] for j in range(N)]

    two_beta1_f = 2 * beta1_f
    p2b1 = _iv_power_integrals(two_beta1_f, A1_iv, inv_A, hs, log_u)
    p2b1_m1 = _iv_power_integrals(two_beta1_f - 1, A1_iv, inv_A, hs, log_u)
    q2b1 = [(p2b1_m1[j] - p2b1[j]) * inv_A for j in range(N)]
    r2b1 = [q2b1[j] - ts[j] * p2b1[j] for j in range(N)]
    s2b1 = [q2b1[j] - tms[j] * p2b1[j] for j in range(N)]

    zero = iv.mpf(0)
    w_nodes = [zero] * (N + 1)
    for j in range(N):
        w_right = r2b1[j] * inv_hs[j]
        w_left = p2b1[j] - w_right
        w_nodes[j] = w_nodes[j] + w_left
        w_nodes[j + 1] = w_nodes[j + 1] + w_right

    table = {
        "N": N,
        "ts": ts,
        "hs": hs,
        "inv_hs": inv_hs,
        "tms": tms,
        "pb1": pb1,
        "sb1": sb1,
        "p2b1": p2b1,
        "r2b1": r2b1,
        "s2b1": s2b1,
        "w_nodes": w_nodes,
    }
    if use_cache:
        _cache_put(cache_key, table)
    return table


def _certify_mpmath_iv(
    k: int,
    A1_f: Fraction,
    B1_f: Fraction,
    beta1_f: Fraction,
    T_f: Fraction,
    u_fracs: list[Fraction],
    th_fracs: list[Fraction],
    grid_fracs: list[Fraction],
    layer_indices: list[int],
    threshold: float,
    prec_bits: int,
    t_start: float,
    *,
    use_cache: bool = True,
) -> FastIntervalCertResult:
    N = len(grid_fracs) - 1
    M = len(u_fracs)

    old_prec = iv.prec
    iv.prec = prec_bits
    try:
        zero = iv.mpf(0)
        one = iv.mpf(1)
        two = iv.mpf(2)

        B1_iv = _exact_to_iv(B1_f)
        b1_zero = B1_f == 0
        c1_g1 = -B1_iv
        c1_g2 = -two * B1_iv

        tbl = _build_power_table_iv(A1_f, beta1_f, grid_fracs, prec_bits, use_cache=use_cache)
        ts = tbl["ts"]
        tms = tbl["tms"]
        pb1 = tbl["pb1"]
        sb1 = tbl["sb1"]
        p2b1 = tbl["p2b1"]
        s2b1 = tbl["s2b1"]
        w_nodes = tbl["w_nodes"]

        G_lo_prefix: list[Any] = [zero] * (N + 1)
        gamma2_lo_sum = zero
        gamma2_hi_sum = zero

        if b1_zero:
            for j in range(N):
                seg_lo = pb1[j].a
                G_lo_prefix[j + 1] = G_lo_prefix[j] + (iv.mpf(seg_lo) if seg_lo > 0 else zero)
                gamma2_lo_sum = gamma2_lo_sum + p2b1[j]
            gamma2_hi_sum = gamma2_lo_sum
        else:
            e2_nodes = [iv.exp(c1_g2 * t) for t in ts]
            for j in range(N):
                tm = tms[j]
                e1_m = iv.exp(c1_g1 * tm)
                g1_seg_lo = e1_m * (pb1[j] + c1_g1 * sb1[j])
                seg_lo = g1_seg_lo.a
                G_lo_prefix[j + 1] = G_lo_prefix[j] + (iv.mpf(seg_lo) if seg_lo > 0 else zero)

                e2_m = iv.exp(c1_g2 * tm)
                gamma2_lo_sum = gamma2_lo_sum + e2_m * (p2b1[j] + c1_g2 * s2b1[j])
            for ej, wj in zip(e2_nodes, w_nodes):
                gamma2_hi_sum = gamma2_hi_sum + ej * wj

        gamma1_lo_mpf = G_lo_prefix[N].a
        gamma2_lo_mpf = gamma2_lo_sum.a
        gamma2_hi_mpf = gamma2_hi_sum.b

        if gamma1_lo_mpf <= 0 or gamma2_lo_mpf <= 0 or gamma2_hi_mpf <= 0:
            elapsed = time.perf_counter() - t_start
            return FastIntervalCertResult(
                k=k,
                A1_str=str(A1_f),
                B1_str=str(B1_f),
                beta1_str=str(beta1_f),
                T_str=str(T_f),
                n_layers=M,
                n_subintervals=N,
                prec_bits=prec_bits,
                threshold=threshold,
                backend_used="mpmath_iv",
                gamma1_lo=mpmath.nstr(gamma1_lo_mpf, 16),
                gamma2_lo=mpmath.nstr(gamma2_lo_mpf, 16),
                gamma2_hi=mpmath.nstr(gamma2_hi_mpf, 16),
                M_k_lower_bound=0.0,
                M_k_lower_bound_str="0",
                certified_above_threshold=False,
                elapsed_seconds=elapsed,
                diagnostics=["Non-positive enclosure endpoint; increase n_subintervals or prec_bits."],
            )

        gamma2_lo_iv = iv.mpf(gamma2_lo_mpf)
        gamma2_hi_iv = iv.mpf(gamma2_hi_mpf)
        km1_iv = iv.mpf(k - 1)

        mgf_hi_cache: dict[Fraction, Any] = {}
        q_lo_list: list[Any] = []
        G_layer_lo_list: list[Any] = []

        for u_f, th_f, g_idx in zip(u_fracs, th_fracs, layer_indices):
            G_layer_lo_list.append(iv.mpf(G_lo_prefix[g_idx].a))
            if th_f == 0:
                q_lo_list.append(zero)
                continue

            if th_f not in mgf_hi_cache:
                c1_num_f = th_f - 2 * B1_f
                if c1_num_f == 0:
                    num_hi_sum = sum(p2b1, zero)
                else:
                    c1_num = _exact_to_iv(c1_num_f)
                    num_hi_sum = zero
                    for tj, wj in zip(ts, w_nodes):
                        num_hi_sum = num_hi_sum + iv.exp(c1_num * tj) * wj
                mgf_iv = iv.mpf(num_hi_sum.b) / gamma2_lo_iv
                mgf_hi_cache[th_f] = iv.mpf(mgf_iv.b)

            th_iv = _exact_to_iv(th_f)
            u_iv = _exact_to_iv(u_f)
            mgf_hi_iv = mgf_hi_cache[th_f]
            log_p_iv = -th_iv * (one - u_iv) + km1_iv * iv.log(mgf_hi_iv)
            if log_p_iv.b >= 0:
                q_lo = zero
            else:
                p_hi_iv = iv.exp(iv.mpf(log_p_iv.b))
                q_cand = one - iv.mpf(p_hi_iv.b)
                q_lo = iv.mpf(q_cand.a) if q_cand.a > 0 else zero
            q_lo_list.append(q_lo)

        q_mono: list[Any] = [q_lo_list[0]]
        for m in range(1, M):
            if q_lo_list[m].a < q_mono[-1].a:
                q_mono.append(iv.mpf(q_lo_list[m].a))
            else:
                q_mono.append(q_mono[-1])

        eff_lo_iv = (G_layer_lo_list[-1] * G_layer_lo_list[-1]) * q_mono[-1]
        for m in range(M - 1):
            dq_iv = q_mono[m] - q_mono[m + 1]
            if dq_iv.a > 0:
                eff_lo_iv = eff_lo_iv + (G_layer_lo_list[m] * G_layer_lo_list[m]) * iv.mpf(dq_iv.a)

        mk_lo_iv = iv.mpf(k) * iv.mpf(eff_lo_iv.a) / gamma2_hi_iv
        mk_lo_mpf = mk_lo_iv.a
        thresh_iv = _exact_to_iv(_to_fraction(threshold))
        certified = bool(mk_lo_mpf > thresh_iv.b)
        elapsed = time.perf_counter() - t_start

        diags = [
            f"Optimized mpmath.iv layer-cake (prec_bits={prec_bits}, N={N}, layers={M}, unique_thetas={len(mgf_hi_cache)}):",
            f"gamma1_lo = {_iv_endpoint_str(G_lo_prefix[N], upper=False, digits=14)}, "
            f"gamma2 in [{_iv_endpoint_str(gamma2_lo_sum, upper=False, digits=14)}, "
            f"{_iv_endpoint_str(gamma2_hi_sum, upper=True, digits=14)}]",
            f"q_1 = {mpmath.nstr(q_mono[0].a, 10)}, q_M = {mpmath.nstr(q_mono[-1].a, 10)}",
            f"PROVABLE LOWER BOUND: M_{k}(F) >= {_iv_endpoint_str(mk_lo_iv, upper=False, digits=14)} "
            f"({'>' if certified else '<='} {threshold}) in {elapsed:.4f}s.",
        ]

        return FastIntervalCertResult(
            k=k,
            A1_str=str(A1_f),
            B1_str=str(B1_f),
            beta1_str=str(beta1_f),
            T_str=str(T_f),
            n_layers=M,
            n_subintervals=N,
            prec_bits=prec_bits,
            threshold=threshold,
            backend_used="mpmath_iv",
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
        iv.prec = old_prec


# ---------------------------------------------------------------------------
# 3. Public Unified Entry Points
# ---------------------------------------------------------------------------


def certify_layercake_fast(
    k: int,
    A1: Fraction | str | float,
    B1: Fraction | str | float,
    beta1: Fraction | str | float,
    T: Fraction | str | float,
    *,
    threshold: float = 8.0,
    layer_u: Sequence[Fraction | str | float] | None = None,
    layer_theta: Sequence[Fraction | str | float] | None = None,
    n_layers: int = 64,
    n_subintervals: int = 128,
    prec_bits: int = 128,
    backend: str = "auto",
    use_cache: bool = True,
) -> FastIntervalCertResult:
    """Certify M_k(F) > threshold using outward-rounded FLINT/Arb or optimized mpmath.iv.

    Args:
        k: Admissible tuple size (k >= 2).
        A1, B1, beta1, T: Exact rational/string/float parameters of
            ``g(t) = exp(-B1 * t) * (1 + A1 * t)^{-beta1}`` on ``[0, T]``.
        threshold: Strict lower-bound threshold to certify (e.g. 8.0 for H_2).
        layer_u, layer_theta: Optional explicit exact layer grid ``0 < u_1 < ... < u_M = T``
            and Chernoff exponents ``theta_m >= 0``. When omitted, computed automatically
            via ``TwoPoleLayerCakeSieve.compute_layers_and_thetas``.
        n_layers: Number of layer-cake slices when ``layer_u``/``layer_theta`` are omitted.
        n_subintervals: Minimum uniform grid subintervals on ``[0, T]`` (>= 16).
        prec_bits: Binary precision in bits for FLINT/Arb (``ctx.prec``) or ``mpmath.iv``
            (``iv.prec``), must be >= 64.
        backend: One of ``"auto"``, ``"flint_arb"``, or ``"mpmath_iv"``.
        use_cache: Whether to reuse precomputed power-integral tables for identical grids.
    """
    t_start = time.perf_counter()
    if k < 2:
        raise ValueError("k must be >= 2.")
    if n_subintervals < 16:
        raise ValueError("n_subintervals must be >= 16.")
    if prec_bits < 64:
        raise ValueError("prec_bits must be >= 64.")
    if backend not in ("auto", "flint_arb", "mpmath_iv"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'flint_arb', or 'mpmath_iv'.")

    if backend == "flint_arb":
        if not has_flint():
            raise ImportError(
                "python-flint (flint.arb) is not installed; install python-flint or use backend='auto'/'mpmath_iv'."
            )
        chosen_backend = "flint_arb"
    elif backend == "auto":
        chosen_backend = "flint_arb" if has_flint() else "mpmath_iv"
    else:
        chosen_backend = "mpmath_iv"

    A1_f = _to_fraction(A1)
    B1_f = _to_fraction(B1)
    beta1_f = _to_fraction(beta1)
    T_f = _to_fraction(T)
    if A1_f <= 0 or B1_f < 0 or beta1_f <= 0 or T_f <= 0 or T_f >= 1:
        raise ValueError("Require A1 > 0, B1 >= 0, beta1 > 0, 0 < T < 1.")

    if (layer_u is None) != (layer_theta is None):
        raise ValueError("layer_u and layer_theta must either both be provided or both be None.")

    if layer_u is None or layer_theta is None:
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        u_fracs, th_fracs = _compute_layer_schedule(k, A1_f, B1_f, beta1_f, T_f, n_layers)
    else:
        if len(layer_u) == 0 or len(layer_u) != len(layer_theta):
            raise ValueError("layer_u and layer_theta must be non-empty and have equal length.")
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

    grid_fracs, layer_indices = _build_hybrid_grid_fractions(
        T_frac=T_f,
        A_ref=float(A1_f),
        layer_u_fracs=u_fracs,
        n_lin=n_subintervals,
        n_log=0,
    )

    if chosen_backend == "flint_arb":
        return _certify_flint_arb(
            k=k,
            A1_f=A1_f,
            B1_f=B1_f,
            beta1_f=beta1_f,
            T_f=T_f,
            u_fracs=u_fracs,
            th_fracs=th_fracs,
            grid_fracs=grid_fracs,
            layer_indices=layer_indices,
            threshold=threshold,
            prec_bits=prec_bits,
            t_start=t_start,
            use_cache=use_cache,
        )
    return _certify_mpmath_iv(
        k=k,
        A1_f=A1_f,
        B1_f=B1_f,
        beta1_f=beta1_f,
        T_f=T_f,
        u_fracs=u_fracs,
        th_fracs=th_fracs,
        grid_fracs=grid_fracs,
        layer_indices=layer_indices,
        threshold=threshold,
        prec_bits=prec_bits,
        t_start=t_start,
        use_cache=use_cache,
    )


def benchmark_layercake_backends(
    k: int = 15707,
    A1: Fraction | str | float | None = None,
    B1: Fraction | str | float | None = None,
    beta1: Fraction | str | float | None = None,
    T: Fraction | str | float | None = None,
    *,
    threshold: float = 8.0,
    n_layers: int = 64,
    n_subintervals: int = 128,
    prec_bits: int = 128,
    backend: str = "auto",
) -> LayerCakeBenchmarkResult:
    """Benchmark ``certify_layercake_fast`` vs baseline ``certify_two_pole_separable_iv``.

    Both certifiers receive the exact same rational ``(layer_u, layer_theta)`` schedule,
    grid resolution, and equivalent precision, measuring cold-start runtime and exact
    numerical agreement.
    """
    if A1 is None or B1 is None or beta1 is None or T is None:
        if k == 15707:
            A1_f = DEFAULT_K15707_PARAMS["A1"]
            B1_f = DEFAULT_K15707_PARAMS["B1"]
            beta1_f = DEFAULT_K15707_PARAMS["beta1"]
            T_f = DEFAULT_K15707_PARAMS["T"]
        else:
            opt = TwoPoleLayerCakeSieve().optimize_params(
                k, n_layers=n_layers, two_pole=False, maxiter=120
            )
            A1_f = _to_fraction(_format_decimal_param(opt["A1"], 10))
            B1_f = _to_fraction(_format_decimal_param(opt["B1"], 10))
            beta1_f = _to_fraction(_format_decimal_param(opt["beta1"], 10))
            T_f = _to_fraction(_format_decimal_param(opt["T"], 10))
    else:
        A1_f = _to_fraction(A1)
        B1_f = _to_fraction(B1)
        beta1_f = _to_fraction(beta1)
        T_f = _to_fraction(T)

    u_fracs, th_fracs = _compute_layer_schedule(k, A1_f, B1_f, beta1_f, T_f, n_layers)

    # Cold-start comparison: clear shared power-integral cache before timing.
    clear_power_integral_cache()
    fast_res = certify_layercake_fast(
        k=k,
        A1=A1_f,
        B1=B1_f,
        beta1=beta1_f,
        T=T_f,
        threshold=threshold,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        n_layers=n_layers,
        n_subintervals=n_subintervals,
        prec_bits=prec_bits,
        backend=backend,
        use_cache=False,
    )

    equiv_dps = max(25, int(math.ceil(prec_bits * math.log10(2.0))) + 1)
    base_res = certify_two_pole_separable_iv(
        k=k,
        A1=A1_f,
        B1=B1_f,
        beta1=beta1_f,
        T=T_f,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        threshold=threshold,
        n_lin=n_subintervals,
        n_log=0,
        dps=equiv_dps,
    )

    abs_diff = abs(fast_res.M_k_lower_bound - base_res.M_k_lower_bound)
    speedup = base_res.elapsed_seconds / max(fast_res.elapsed_seconds, 1e-9)

    return LayerCakeBenchmarkResult(
        k=k,
        threshold=threshold,
        n_layers=len(u_fracs),
        n_subintervals=fast_res.n_subintervals,
        prec_bits=prec_bits,
        flint_available=has_flint(),
        fast_backend=fast_res.backend_used,
        fast_elapsed_seconds=fast_res.elapsed_seconds,
        baseline_elapsed_seconds=base_res.elapsed_seconds,
        speedup=speedup,
        fast_M_k_lower_bound=fast_res.M_k_lower_bound,
        baseline_M_k_lower_bound=base_res.M_k_lower_bound,
        abs_diff=abs_diff,
        both_certified=bool(fast_res.certified_above_threshold and base_res.certified_above_threshold),
        fast_result=fast_res.to_dict(),
        baseline_result=base_res.to_dict(),
    )
