"""Phase 15 Track A3: Exact Periodized-DFT Outward-Rounded Pair-Penalty Certifier.

Upgrades `src/hl1_harness/pair_penalty_sieve.py` from separable product trials
(Berry-Esseen bound on K_k/I_k) to the full 2D (max t_i, sum t_i) epsilon-enlarged
simplex ansatz (`src/hl1_harness/arb_enlarged_simplex.py`):

1. **Exact 2D Triangular-Box Primitive Enclosure (`enclose_psi_iv`, `precompute_psi_tables_iv`)**:
   For g(t) = 1/(1 + A*t) + d/A and U(x) = log(1 + A*x) + d*x (so U'(t) = A*g(t)),
   the inner two-variable integral for the indicator 1_{max t_i <= b} 1_{sum t_i <= a} is
       Psi(b, x) = A^2 * iint_{0 <= u, v <= b, u + v <= x} g(u) g(v) du dv
                 = iint_{0 <= u, v <= b, u + v <= x} U'(u) U'(v) du dv,
   which satisfies the exact symmetry identity for all 0 <= x <= 2b:
       Psi(b, x) = 2 * U(u_lo) * U(b) + 2 * int_{u_lo}^{x/2} U'(u) U(x - u) du - U(x/2)^2,
   with u_lo = max(0, x - b), and Psi(b, x) = U(b)^2 for x >= 2b.
   We enclose Psi(b, x) rigorously in outward-rounded `mpmath.iv` (zero libm calls)
   using exact monotone Riemann-Stieltjes sums and Higham nonnegative dot-product
   rounding bounds.

2. **Joint 3-Way Periodized-DFT Outward-Rounded Certifier (`certify_dft_pair_penalty_iv`)**:
   For any exact rational `EnlargedSimplexWitness`, computes in a single batched
   Rump/Higham libm-free DFT pass the periodized cell-mass enclosures for all three
   convolution orders j in {k - 2, k - 1, k}:
     - Rigorous lower bound `M_k_lo` on M_{k, eps}(F) = k * J_k(F) / I_k(F),
     - Rigorous lower bound `I_k_norm_lo` on I_k(F) / C^k (explicitly subtracting
       the Markov periodic wraparound bound H_{m, max}^2 * wrap_{k, m}),
     - Rigorous upper bound `K_k_norm_hi` on K_k(F) / C^{k-2} via exact arbitrary-
       precision integer accumulation of sign-propagated super-cell upper bounds
       W_m^{hi}(J_q) >= sup_{s in J_q} W_m(s),
     - Rigorous outward-rounded `mpmath.iv` upper bound on K_k(F) / I_k(F) and
       single-pair penalty C_pair(alpha, eps) * (K_k(F) / I_k(F)),
     - Rigorous certified absorbable long-pair budget N_max = floor(excess_lo / pen_hi).

3. **Classical-BV End-Pair Trimming on k = 3,408..3,420 (`extend_admissible_tuple`,
   `certify_classical_bv_dft_pair_penalty`)**:
   Constructs deterministically verified admissible k-tuples for k = 3,408..3,420
   (anchored on `results/classical-bv-30634/tuple-3409.txt`), certifies (M_{k, eps},
   K_k / I_k) via `certify_dft_pair_penalty_iv`, and applies the Long-Pair Indicator
   Lemma (`sweep_pair_penalty_h2`) under classical Bombieri-Vinogradov (theta < 1/2,
   explicit rational alpha < 1/2) to rigorously shave long end-pairs below 30,628 / 30,634.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import mpmath
import numpy as np
from mpmath import iv

from hl1_harness.arb_enlarged_simplex import (
    UNIT,
    _ETA64,
    _U64,
    EnlargedSimplexWitness,
    _ball_add,
    _ball_matmul,
    _compute_all_box_transforms_iv,
    _iv_C_diff,
    _iv_ceil_bound,
    _iv_floor_bound,
    _iv_frac,
    _iv_tails,
    _iv_to_ball64,
    _parse_witness_grid,
    _precompute_dft_trig_table,
    evaluate_boxes_s_float64,
    verify_tuple_diameter_exact,
)
from hl1_harness.h2_kaioken_pusher import (
    CAMPAIGN_A_BV_30628_SPEC,
    build_campaign_a_witness,
)
from hl1_harness.multipole_interval_sieve import _iv_endpoint_str
from hl1_harness.pair_penalty_sieve import (
    PairPenaltySweepResult,
    best_subtuple_from_base,
    count_long_pairs,
    load_tuple_3409,
    optimal_sieve_alpha,
    pair_sieve_constant_iv,
    sweep_pair_penalty_h2,
)
from hl1_harness.piecewise_h2_pusher import _to_fraction

PSI_UNIT = 1 << 40


# ---------------------------------------------------------------------------
# 1. Exact 2D Triangular-Box Primitive Psi(b, x) in Outward-Rounded mpmath.iv
# ---------------------------------------------------------------------------


def enclose_psi_iv(
    A: Fraction | int | str,
    d: Fraction | int | str,
    b: Fraction | int | str,
    x: Fraction | int | str,
    *,
    n_sub: int = 128,
    dps: int = 45,
) -> tuple[float, float]:
    """Rigorous outward-rounded `mpmath.iv` enclosure [Psi_lo, Psi_hi] of
        Psi(b, x) = iint_{0 <= u <= b, 0 <= v <= b, u + v <= x} U'(u) U'(v) du dv,
    where U(t) = log(1 + A*t) + d*t.

    Uses the exact symmetry identity for 0 < x < 2b:
        Psi(b, x) = 2 * U(u_lo) * U(b) + 2 * int_{u_lo}^{x/2} U'(u) U(x - u) du - U(x/2)^2,
    with u_lo = max(0, x - b), partitioned uniformly in the log-coordinate s = log(1 + A*u)
    so every subinterval uses exact monotone Riemann-Stieltjes bounds in `mpmath.iv`.
    """
    if n_sub < 2:
        raise ValueError("n_sub must be >= 2.")
    old_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _iv_frac(A)
        d_iv = _iv_frac(d)
        b_iv = _iv_frac(b)
        x_iv = _iv_frac(x)
        one = iv.mpf(1)
        two = iv.mpf(2)

        def _U(t_iv: Any) -> Any:
            return iv.log(one + A_iv * t_iv) + d_iv * t_iv

        if x_iv.b <= 0:
            return 0.0, 0.0
        if x_iv.a >= (two * b_iv).b:
            ub = _U(b_iv)
            sq = ub * ub
            return float(sq.a), float(sq.b)

        # Exact symmetry identity on 0 < x < 2b
        x_half = x_iv / two
        u_lo = (x_iv - b_iv) if (x_iv - b_iv).a > 0 else iv.mpf(0)
        s_lo = iv.log(one + A_iv * u_lo)
        s_hi = iv.log(one + A_iv * x_half)
        ds = (s_hi - s_lo) / iv.mpf(n_sub)

        u_nodes = [u_lo]
        U_nodes = [_U(u_lo)]
        for j in range(1, n_sub):
            sj = s_lo + iv.mpf(j) * ds
            uj = (iv.exp(sj) - one) / A_iv
            u_nodes.append(uj)
            U_nodes.append(_U(uj))
        u_nodes.append(x_half)
        U_nodes.append(_U(x_half))

        # Monotone Riemann-Stieltjes sum: U(x - u) is strictly decreasing in u
        int_lo = iv.mpf(0)
        int_hi = iv.mpf(0)
        for j in range(n_sub):
            du_j = U_nodes[j + 1] - U_nodes[j]
            if du_j.a < 0:
                du_j = iv.mpf([0, du_j.b])
            u_rem_lo = _U(x_iv - u_nodes[j + 1])
            u_rem_hi = _U(x_iv - u_nodes[j])
            int_lo = int_lo + du_j * u_rem_lo
            int_hi = int_hi + du_j * u_rem_hi

        base_term = two * U_nodes[0] * _U(b_iv) - (U_nodes[-1] * U_nodes[-1])
        psi_lo_iv = base_term + two * int_lo
        psi_hi_iv = base_term + two * int_hi
        lo_val = max(0.0, float(psi_lo_iv.a))
        hi_val = float(psi_hi_iv.b)
        return lo_val, hi_val
    finally:
        iv.dps = old_dps


def precompute_psi_tables_iv(
    A_iv: Any,
    d_iv: Any,
    delta_iv: Any,
    B_lo_steps: Sequence[int],
    B_hi_steps: Sequence[int],
    max_x_steps: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Precompute rigorous integer-scaled lower/upper tables for Psi(b_m, r * delta).

    For each box m:
      - `psi_lo_int[m][r] <= PSI_UNIT * Psi(B_lo_steps[m] * delta, r * delta)`
      - `psi_hi_int[m][r] >= PSI_UNIT * Psi(B_hi_steps[m] * delta, r * delta)`
    for all `0 <= r <= max_x_steps`.

    Every transcendental value U(r * delta) and cancellation-free increment
    dU_q = U((q+1)*delta) - U(q*delta) is computed in outward-rounded `mpmath.iv`.
    The 1D nonnegative Riemann-Stieltjes sums use Higham's rigorous IEEE-754
    nonnegative inner-product bounds (zero libm calls).
    """
    max_b_step = max(B_hi_steps)
    n_u = max(max_b_step, max_x_steps)
    one = iv.mpf(1)

    U_lo = np.empty(n_u + 1, dtype=np.float64)
    U_hi = np.empty(n_u + 1, dtype=np.float64)
    U_lo[0] = 0.0
    U_hi[0] = 0.0

    for r in range(1, n_u + 1):
        xr = iv.mpf(r) * delta_iv
        ur = iv.log(one + A_iv * xr) + d_iv * xr
        U_lo[r] = math.nextafter(float(ur.a), -math.inf)
        U_hi[r] = math.nextafter(float(ur.b), math.inf)

    # Cancellation-free increments dU[q] = log(1 + A*delta / (1 + A*q*delta)) + d*delta
    dU_lo = np.empty(max_b_step, dtype=np.float64)
    dU_hi = np.empty(max_b_step, dtype=np.float64)
    A_delta = A_iv * delta_iv
    d_delta = d_iv * delta_iv
    for q in range(max_b_step):
        denom = one + A_iv * (iv.mpf(q) * delta_iv)
        du_iv = iv.log(one + A_delta / denom) + d_delta
        dU_lo[q] = max(0.0, math.nextafter(float(du_iv.a), -math.inf))
        dU_hi[q] = math.nextafter(float(du_iv.b), math.inf)

    psi_unit_f = float(PSI_UNIT)
    psi_lo_all: list[list[int]] = []
    psi_hi_all: list[list[int]] = []

    def _build_one_table(mb: int, is_upper: bool) -> list[int]:
        if mb <= 0:
            return [0] * (max_x_steps + 1)
        out = [0] * (max_x_steps + 1)
        # Rigorous Higham nonnegative dot-product factor for length <= mb
        gamma_n = ((mb + 2) * _U64) / (1.0 - (mb + 2) * _U64)
        scale_up = 1.0 + 4.0 * gamma_n
        scale_dn = 1.0 - 4.0 * gamma_n
        eta_pad = (mb + 2) * _ETA64

        if is_upper:
            du = dU_hi[:mb]
            u_tab = U_hi
            ub_sq = (U_hi[mb] * U_hi[mb]) * (1.0 + 8.0 * _U64) + _ETA64
            ub_sq_int = int(math.ceil(ub_sq * psi_unit_f)) + 1
            for r in range(1, max_x_steps + 1):
                if r >= 2 * mb:
                    out[r] = ub_sq_int
                else:
                    q_end = min(mb, r)
                    # idx_hi[q] = min(mb, r - q) for q = 0..q_end-1
                    # Split into saturated part (r - q >= mb, i.e. q <= r - mb) and tail
                    q_sat = max(0, r - mb)
                    s_val = 0.0
                    if q_sat > 0:
                        s_val += float(np.sum(du[:q_sat])) * u_tab[mb]
                    # For q in [q_sat, q_end): r - q runs from min(mb, r) down to r - q_end + 1
                    idx_start = r - q_sat
                    idx_stop = r - q_end
                    s_val += float(np.dot(du[q_sat:q_end], u_tab[idx_start:idx_stop:-1]))
                    s_hi = (s_val * scale_up + eta_pad) * (1.0 + 8.0 * _U64)
                    out[r] = int(math.ceil(s_hi * psi_unit_f)) + 1
        else:
            du = dU_lo[:mb]
            u_tab = U_lo
            ub_sq = max(0.0, (U_lo[mb] * U_lo[mb]) * (1.0 - 8.0 * _U64) - _ETA64)
            ub_sq_int = max(0, int(math.floor(ub_sq * psi_unit_f)) - 1)
            for r in range(1, max_x_steps + 1):
                if r >= 2 * mb:
                    out[r] = ub_sq_int
                else:
                    q_end = min(mb, r)
                    # idx_lo[q] = min(mb, r - q - 1) for q = 0..q_end-1
                    # r - q - 1 >= mb <=> q <= r - 1 - mb
                    q_sat = max(0, r - 1 - mb)
                    s_val = 0.0
                    if q_sat > 0:
                        s_val += float(np.sum(du[:q_sat])) * u_tab[mb]
                    # For q in [q_sat, q_end): r - q - 1 runs from r - 1 - q_sat down to r - q_end
                    if q_end > q_sat:
                        idx_hi_pos = r - 1 - q_sat
                        idx_lo_pos = r - q_end
                        if idx_lo_pos == 0:
                            u_slice = u_tab[idx_hi_pos::-1]
                        else:
                            u_slice = u_tab[idx_hi_pos : idx_lo_pos - 1 : -1]
                        s_val += float(np.dot(du[q_sat:q_end], u_slice))
                    s_lo = max(0.0, (s_val * scale_dn - eta_pad) * (1.0 - 8.0 * _U64))
                    out[r] = max(0, int(math.floor(s_lo * psi_unit_f)) - 1)
        return out

    cache_lo: dict[int, list[int]] = {}
    cache_hi: dict[int, list[int]] = {}
    for mb_lo, mb_hi in zip(B_lo_steps, B_hi_steps):
        if mb_lo not in cache_lo:
            cache_lo[mb_lo] = _build_one_table(mb_lo, is_upper=False)
        if mb_hi not in cache_hi:
            cache_hi[mb_hi] = _build_one_table(mb_hi, is_upper=True)
        psi_lo_all.append(cache_lo[mb_lo])
        psi_hi_all.append(cache_hi[mb_hi])

    return psi_lo_all, psi_hi_all


# ---------------------------------------------------------------------------
# 2. 3-Way Batched Outward-Rounded DFT (Orders k-2, k-1, k Simultaneously)
# ---------------------------------------------------------------------------


def _iv_dft_cells_batched_3way(
    lam_km2_list: list[Any],
    ratio_list: list[Any],
    spec_km2_all: list[list[Any]],
    spec_km1_all: list[list[Any]],
    spec_k_all: list[list[Any]],
    size: int,
    length: int,
    error_km2_list: list[Any],
    error_km1_list: list[Any],
    error_k_list: list[Any],
) -> tuple[
    list[tuple[list[int], list[int]]],
    list[tuple[list[int], list[int]]],
    list[tuple[list[int], list[int]]],
]:
    """Rigorous batched outward-rounded DFT for all boxes and all 3 orders (k-2, k-1, k)."""
    n_boxes = len(spec_km2_all)
    modes = len(spec_km2_all[0])
    two = iv.mpf(2)
    n_cols = 3 * n_boxes

    re_m = np.empty((modes, n_cols), dtype=np.float64)
    re_r = np.empty((modes, n_cols), dtype=np.float64)
    im_m = np.empty((modes, n_cols), dtype=np.float64)
    im_r = np.empty((modes, n_cols), dtype=np.float64)

    dc_m = np.empty(n_cols, dtype=np.float64)
    dc_r = np.empty(n_cols, dtype=np.float64)
    err_up = np.empty(n_cols, dtype=np.float64)

    size_iv = iv.mpf(size)
    for bi in range(n_boxes):
        lam2 = lam_km2_list[bi]
        rat = ratio_list[bi]
        lam1 = lam2 * rat
        lam0 = lam1 * rat
        dc_m[bi], dc_r[bi] = _iv_to_ball64(lam2 / size_iv)
        dc_m[n_boxes + bi], dc_r[n_boxes + bi] = _iv_to_ball64(lam1 / size_iv)
        dc_m[2 * n_boxes + bi], dc_r[2 * n_boxes + bi] = _iv_to_ball64(lam0 / size_iv)

        err_up[bi] = math.nextafter(
            float(error_km2_list[bi].b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
        )
        err_up[n_boxes + bi] = math.nextafter(
            float(error_km1_list[bi].b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
        )
        err_up[2 * n_boxes + bi] = math.nextafter(
            float(error_k_list[bi].b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
        )

        for idx in range(modes):
            c2 = two * spec_km2_all[bi][idx]
            c1 = two * spec_km1_all[bi][idx]
            c0 = two * spec_k_all[bi][idx]
            re_m[idx, bi], re_r[idx, bi] = _iv_to_ball64(c2.real)
            im_m[idx, bi], im_r[idx, bi] = _iv_to_ball64(c2.imag)
            re_m[idx, n_boxes + bi], re_r[idx, n_boxes + bi] = _iv_to_ball64(c1.real)
            im_m[idx, n_boxes + bi], im_r[idx, n_boxes + bi] = _iv_to_ball64(c1.imag)
            re_m[idx, 2 * n_boxes + bi], re_r[idx, 2 * n_boxes + bi] = _iv_to_ball64(c0.real)
            im_m[idx, 2 * n_boxes + bi], im_r[idx, 2 * n_boxes + bi] = _iv_to_ball64(c0.imag)

    sin_tab_m, sin_tab_r, cos_tab_m, cos_tab_r = _precompute_dft_trig_table(size)

    out_lo = [[0] * length for _ in range(n_cols)]
    out_hi = [[0] * length for _ in range(n_cols)]

    n_arr = np.arange(1, modes + 1, dtype=np.int64)
    chunk_rows = max(256, min(length, 2048))
    unit_f = float(UNIT)

    for r0 in range(0, length, chunk_rows):
        r1 = min(length, r0 + chunk_rows)
        r_arr = np.arange(r0, r1, dtype=np.int64)
        k_mod = (r_arr[:, None] * n_arr[None, :]) % size
        cm = cos_tab_m[k_mod]
        cr = cos_tab_r[k_mod]
        sm = sin_tab_m[k_mod]
        sr = sin_tab_r[k_mod]

        c_m, c_r = _ball_matmul(cm, cr, re_m, re_r)
        s_m, s_r = _ball_matmul(sm, sr, im_m, im_r)
        tot_m, tot_r = _ball_add(c_m, c_r, s_m, s_r)
        tot_m, tot_r = _ball_add(tot_m, tot_r, dc_m[None, :], dc_r[None, :])
        tot_r = (tot_r + err_up[None, :]) * (1.0 + 8.0 * _U64)

        lo_f = (tot_m - tot_r) - _U64 * (np.abs(tot_m) + tot_r) - _ETA64
        hi_f = (tot_m + tot_r) + _U64 * (np.abs(tot_m) + tot_r) + _ETA64
        lo_u = np.floor(lo_f * unit_f)
        hi_u = np.ceil(hi_f * unit_f)

        for col in range(n_cols):
            lo_col = out_lo[col]
            hi_col = out_hi[col]
            lo_slice = lo_u[:, col].tolist()
            hi_slice = hi_u[:, col].tolist()
            for local_i in range(r1 - r0):
                g_i = r0 + local_i
                lo_col[g_i] = int(lo_slice[local_i]) - 1
                hi_col[g_i] = int(hi_slice[local_i]) + 1

    km2_boxes = [(out_lo[bi], out_hi[bi]) for bi in range(n_boxes)]
    km1_boxes = [(out_lo[n_boxes + bi], out_hi[n_boxes + bi]) for bi in range(n_boxes)]
    k_boxes = [(out_lo[2 * n_boxes + bi], out_hi[2 * n_boxes + bi]) for bi in range(n_boxes)]
    return km2_boxes, km1_boxes, k_boxes


# ---------------------------------------------------------------------------
# 3. Joint Outward-Rounded DFT Pair-Penalty Certificate
# ---------------------------------------------------------------------------


@dataclass
class DftPairPenaltyCertResult:
    """Outward-rounded `mpmath.iv` periodized-DFT certificate for (M_{k,eps}, K_k/I_k)."""

    k: int
    epsilon: str
    theta: float
    alpha: float
    alpha_str: str
    dps: int
    n_boxes: int
    n_radii: int
    fft_size: int
    modes: int
    psi_stride: int
    M_k_lower: float
    M_k_upper: float
    M_k_lower_str: str
    I_k_norm_lower: float
    I_k_norm_upper: float
    K_k_norm_upper: float
    K_over_I_upper: float
    K_over_I_upper_str: str
    C_pair_upper: float
    single_pair_penalty_upper: float
    single_pair_penalty_upper_str: str
    excess_margin_lower: float
    max_long_pairs_certified: int
    elapsed_seconds: float
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_bv_sieve_alpha(
    M_k_lo: float,
    epsilon: Fraction | float,
    *,
    theta_cap: Fraction = Fraction(999999, 2000000),
) -> Fraction:
    """Choose a clean rational sieve level alpha strictly inside (4/M_k_lo, min(theta_cap, 1/(1+eps)))
    maximizing the absorbable long-pair budget under classical Bombieri-Vinogradov (theta < 1/2).

    Default `theta_cap = 999999/2000000 = 0.4999995 < 1/2`, which is strictly below 1/2 so
    classical Bombieri-Vinogradov unconditionally supplies theta in (alpha, 1/2).
    """
    eps_f = float(epsilon)
    alpha_min = 4.0 / M_k_lo
    alpha_hi = min(float(theta_cap), (1.0 - 1e-6) / (1.0 + eps_f))
    if alpha_min >= alpha_hi:
        return theta_cap

    # Evaluate budget score on dense grid plus exact endpoint theta_cap
    grid = np.linspace(alpha_min + 1e-7 * (alpha_hi - alpha_min), alpha_hi, 2000)
    num = 0.5 * grid * M_k_lo - 2.0
    c_pair = 2.0 * (grid**2) / ((1.0 - grid * (1.0 + eps_f)) ** 2)
    score = np.where(num > 0, num / c_pair, -1.0)
    best_idx = int(np.argmax(score))
    if best_idx == len(grid) - 1 and float(theta_cap) <= alpha_hi:
        return theta_cap
    best_a = float(grid[best_idx])
    # Snap to denominator 2_000_000 strictly <= theta_cap and > alpha_min
    den = 2_000_000
    a_int = int(round(best_a * den))
    a_cap_int = int(math.floor(alpha_hi * den))
    a_lo_int = int(math.floor(alpha_min * den)) + 1
    a_int = max(a_lo_int, min(a_cap_int, a_int))
    return Fraction(a_int, den)


def certify_dft_pair_penalty_iv(
    witness: EnlargedSimplexWitness | dict[str, Any],
    *,
    theta: Fraction | str | float = Fraction(1, 2),
    alpha: Fraction | str | float | None = None,
    dps: int = 40,
    psi_grid_target: int = 1024,
) -> DftPairPenaltyCertResult:
    """100% rigorous outward-rounded `mpmath.iv` periodized-DFT enclosure of BOTH
    M_{k, eps}(F) = k * J_k(F) / I_k(F) (lower bound) AND K_k(F) / I_k(F) (upper bound)
    for the 2D (max t_i, sum t_i) enlarged-simplex ansatz.

    Soundness invariants:
      - `k >= 5` so all omitted-mode tail bounds (j = k - 2 >= 3) are finite and valid.
      - `I_k_norm_lo` explicitly subtracts the Markov periodic wraparound bound
        `max(H[m])^2 * wrap_{k, m}` for every box category m.
      - `K_k_norm_hi` uses exact integer-scaled outward-rounded Psi(b, x) tables and
        exact integer sign-propagated super-cell bounds `W_m^{hi}(J_q) >= sup_{s in J_q} W_m(s)`.
      - When `theta == 1/2` and `alpha is None`, chooses an explicit rational `alpha < 1/2`
        (strictly below 1/2) so classical Bombieri-Vinogradov applies unconditionally.
    """
    t0 = time.perf_counter()
    data = witness.to_dict() if isinstance(witness, EnlargedSimplexWitness) else dict(witness)
    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H = _parse_witness_grid(data)
    if k < 5:
        raise ValueError(f"Require k >= 5 for j = k - 2 >= 3 tail bounds, got k={k}.")

    theta_f = _to_fraction(theta)
    old_iv_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _iv_frac(Aq)
        d_iv = _iv_frac(dq)
        L_iv = _iv_frac(Lq)
        h_iv = _iv_frac(hq)
        tilt_iv = _iv_frac(tiltq)
        pi_iv = iv.pi

        B_vals_iv = [_iv_frac(b * hq) for b in B]
        C_vals_iv, phi_m1_all, phi_tilt_m1_all = _compute_all_box_transforms_iv(
            A_iv, d_iv, L_iv, tilt_iv, B_vals_iv, modes, dps
        )
        full_C_iv = C_vals_iv[-1]

        kernel_iv: list[Any] = []
        for n in range(1, modes + 1):
            z_iv = iv.mpc(0, iv.mpf(2) * pi_iv * iv.mpf(n) / L_iv)
            kernel_iv.append((iv.mpf(1) - iv.exp(-z_iv * h_iv)) / (z_iv * L_iv))

        lam_km2_list: list[Any] = []
        ratio_list: list[Any] = []
        spec_km2_all: list[list[Any]] = []
        spec_km1_all: list[list[Any]] = []
        spec_k_all: list[list[Any]] = []
        error_km2_list: list[Any] = []
        error_km1_list: list[Any] = []
        error_k_list: list[Any] = []
        slope_list: list[Any] = []
        wrap_km1_list: list[Any] = []
        wrap_k_list: list[Any] = []

        for bi, b_iv in enumerate(B_vals_iv):
            cb_iv = C_vals_iv[bi]
            if bi == len(B) - 1:
                ratio_iv = iv.mpf(1)
            else:
                tail_c = _iv_C_diff(A_iv, d_iv, b_iv, B_vals_iv[-1])
                ratio_iv = iv.mpf(1) - tail_c / full_C_iv

            lam_km2 = ratio_iv ** (k - 2)
            lam_km1 = lam_km2 * ratio_iv
            lam_k = lam_km1 * ratio_iv
            phi_m1_box = phi_m1_all[bi]

            s_km2: list[Any] = []
            s_km1: list[Any] = []
            s_k: list[Any] = []
            slope_sum_iv = iv.mpf(0)
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + phi_m1_box[n_i]
                pr_iv = phi_iv * ratio_iv
                pow_km2 = pr_iv ** (k - 2)
                pow_km1 = pow_km2 * pr_iv
                ker = kernel_iv[n_i]
                f_km2 = pow_km2 * ker
                f_km1 = pow_km1 * ker
                f_k = f_km1 * pr_iv
                s_km2.append(f_km2)
                s_km1.append(f_km1)
                s_k.append(f_k)
                slope_sum_iv = slope_sum_iv + iv.mpf(n_i + 1) * abs(pow_km1)

            tail_km2, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 2, modes)
            tail_km1, slope_tail = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 1, modes)
            tail_k, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k, modes)
            err_km2 = iv.mpf(2) * lam_km2 * tail_km2 / pi_iv
            err_km1 = iv.mpf(2) * lam_km1 * tail_km1 / pi_iv
            err_k = iv.mpf(2) * lam_k * tail_k / pi_iv
            slope_iv = (iv.mpf(4) * pi_iv / (L_iv * L_iv)) * (
                slope_sum_iv + lam_km1 * slope_tail
            )
            phi_tilt_iv = iv.mpf(1) + phi_tilt_m1_all[bi]
            pr_tilt = ratio_iv * phi_tilt_iv
            exp_m_tilt_L = iv.exp(-tilt_iv * L_iv)
            wrap_km1 = (pr_tilt ** (k - 1)) * exp_m_tilt_L
            wrap_k = (pr_tilt**k) * exp_m_tilt_L

            lam_km2_list.append(lam_km2)
            ratio_list.append(ratio_iv)
            spec_km2_all.append(s_km2)
            spec_km1_all.append(s_km1)
            spec_k_all.append(s_k)
            error_km2_list.append(err_km2)
            error_km1_list.append(err_km1)
            error_k_list.append(err_k)
            slope_list.append(iv.mpf(slope_iv.b))
            wrap_km1_list.append(iv.mpf(wrap_km1.b))
            wrap_k_list.append(iv.mpf(wrap_k.b))

        km2_boxes, km1_boxes, k_boxes = _iv_dft_cells_batched_3way(
            lam_km2_list,
            ratio_list,
            spec_km2_all,
            spec_km1_all,
            spec_k_all,
            size,
            R[-1],
            error_km2_list,
            error_km1_list,
            error_k_list,
        )

        # --- Part A: Exact M_{k, eps} lower bound & I_k lower/upper bounds ---
        avg_lo: list[int] = []
        avg_hi: list[int] = []
        deltas: list[int] = []
        ends: list[Any] = [iv.mpf(0)]
        last = iv.mpf(0)
        inv_A = iv.mpf(1) / A_iv
        half = iv.mpf("0.5")
        for j in range(B[-1]):
            x = iv.mpf(j + 1) * h_iv
            lg = iv.log(iv.mpf(1) + A_iv * x)
            U = lg + d_iv * x
            antideriv = (x + inv_A) * lg - x + d_iv * x * x * half
            avg = (antideriv - last) / h_iv
            avg_lo.append(_iv_floor_bound(avg))
            avg_hi.append(_iv_ceil_bound(avg))
            deltas.append(_iv_ceil_bound(U - ends[-1]))
            last = antideriv
            ends.append(U)

        zero = ([0] * R[-1], [0] * R[-1])
        den_hi_int = 0
        den_lo_int = 0
        wrap_den_hi = iv.mpf(0)
        num_j = iv.mpf(0)
        vl = [0] * inner
        vh = [0] * inner
        osc = [0] * inner
        unit_iv = iv.mpf(UNIT)
        unit2_iv = unit_iv * unit_iv
        unit3_iv = unit2_iv * unit_iv

        c_table: list[list[int]] = []
        for m in reversed(range(len(B))):
            mj = km1_boxes[m]
            mi = k_boxes[m]
            slope = slope_list[m]
            wrap_km1 = wrap_km1_list[m]
            wrap_k = wrap_k_list[m]
            pj = km1_boxes[m - 1] if m else zero
            pi = k_boxes[m - 1] if m else zero
            prev_slope = slope_list[m - 1] if m else iv.mpf(0)

            boundary = 0
            h_max_m = max(H[m])
            for height, r in zip(H[m], R):
                h2 = height * height
                den_hi_int += h2 * (sum(mi[1][boundary:r]) - sum(pi[0][boundary:r]))
                mass_lo_a = max(0, sum(mi[0][boundary:r]) - sum(pi[1][boundary:r]))
                den_lo_int += h2 * mass_lo_a
                boundary = r
            wrap_den_hi = wrap_den_hi + iv.mpf(h_max_m * h_max_m) * wrap_k

            row = [v - (H[m + 1][a] if m + 1 < len(B) else 0) for a, v in enumerate(H[m])]
            c_row = [row[a] - (row[a + 1] if a + 1 < len(R) else 0) for a in range(len(R))]
            c_table.append(c_row)  # stored in reversed m order

            b = B[m]
            flatlo = _iv_floor_bound(ends[b])
            flathi = _iv_ceil_bound(ends[b])
            for a, r in enumerate(R):
                c = c_row[a]
                if c == 0:
                    continue
                lo, hi = (avg_lo, avg_hi) if c > 0 else (avg_hi, avg_lo)
                fl, fh = (flatlo, flathi) if c > 0 else (flathi, flatlo)
                for i in range(min(inner, max(0, r - b))):
                    vl[i] += c * fl
                    vh[i] += c * fh
                for i in range(max(0, r - b), min(inner, r)):
                    j = r - i - 1
                    vl[i] += c * lo[j]
                    vh[i] += c * hi[j]
                    osc[i] += abs(c) * deltas[j]
            main = sum(max(0, y - z) * (max(0, v) ** 2) for y, z, v in zip(mj[0], pj[1], vl))
            cov = sum(max(0, v) * o for v, o in zip(vh, osc))
            cap_h = max(max(rw) for rw in H[m:])
            cap = iv.mpf(cap_h) * ends[-1]
            num_j = num_j + (
                iv.mpf(main) / unit3_iv
                - (slope + prev_slope) * h_iv * h_iv * iv.mpf(cov) / (iv.mpf(2) * unit2_iv)
                - wrap_km1 * cap * cap
            )

        c_table.reverse()  # now indexed by m = 0..len(B)-1

        if den_hi_int <= 0:
            raise ArithmeticError("Invalid upper denominator for I_k.")
        den_hi_iv = iv.mpf(den_hi_int) / unit_iv
        den_lo_iv = iv.mpf(den_lo_int) / unit_iv - wrap_den_hi
        if den_lo_iv.a <= 0:
            raise ArithmeticError(
                f"Certified lower bound on I_k/C^k is <= 0 ({float(den_lo_iv.a):.6e}); "
                "increase modes or fft_size."
            )

        q_iv = iv.mpf(k) * num_j / (A_iv * A_iv * full_C_iv * den_hi_iv)
        mk_lo_f = float(q_iv.a)
        mk_hi_f = float(q_iv.b)
        mk_lo_str = mpmath.nstr(mpmath.mpf(q_iv._mpi_[0]), 18)

        # --- Part B: Exact Periodized-DFT Upper Bound on K_k(F) / C^{k-2} ---
        length = R[-1]
        psi_stride = max(1, length // max(64, int(psi_grid_target)))
        n_blocks = (length + psi_stride - 1) // psi_stride
        delta_iv = iv.mpf(psi_stride) * h_iv

        B_lo_steps = [b // psi_stride for b in B]
        B_hi_steps = [(b + psi_stride - 1) // psi_stride for b in B]
        max_x_steps = (length + psi_stride - 1) // psi_stride

        psi_lo_all, psi_hi_all = precompute_psi_tables_iv(
            A_iv, d_iv, delta_iv, B_lo_steps, B_hi_steps, max_x_steps
        )

        # Accumulate exact integer upper bound W_hi_int[q] >= PSI_UNIT * sup_{s in J_q} W_m(s)
        W_hi_int = [0] * n_blocks
        K_num_int = 0

        # Precompute block endpoints [q_start, q_end) in fine cell units
        blk_starts = [q * psi_stride for q in range(n_blocks)]
        blk_ends = [min(length, (q + 1) * psi_stride) for q in range(n_blocks)]

        for m in reversed(range(len(B))):
            p_lo_m = psi_lo_all[m]
            p_hi_m = psi_hi_all[m]
            c_row = c_table[m]

            for a, r in enumerate(R):
                c = c_row[a]
                if c == 0:
                    continue
                if c > 0:
                    for q in range(n_blocks):
                        rem_hi = r - blk_starts[q]
                        if rem_hi <= 0:
                            break
                        idx_hi = (rem_hi + psi_stride - 1) // psi_stride
                        W_hi_int[q] += c * p_hi_m[idx_hi]
                else:
                    for q in range(n_blocks):
                        rem_lo = r - blk_ends[q]
                        if rem_lo <= 0:
                            break
                        idx_lo = rem_lo // psi_stride
                        W_hi_int[q] += c * p_lo_m[idx_lo]

            mk2_hi_m = km2_boxes[m][1]
            mk2_lo_prev = km2_boxes[m - 1][0] if m else zero[0]

            for q in range(n_blocks):
                w_q = W_hi_int[q]
                if w_q <= 0:
                    continue
                qs = blk_starts[q]
                qe = blk_ends[q]
                mass_hi_q = sum(mk2_hi_m[qs:qe]) - sum(mk2_lo_prev[qs:qe])
                if mass_hi_q > 0:
                    K_num_int += mass_hi_q * (w_q * w_q)

        psi_unit_iv = iv.mpf(PSI_UNIT)
        K_norm_hi_iv = iv.mpf(K_num_int) / (unit_iv * psi_unit_iv * psi_unit_iv)
        K_over_I_iv = K_norm_hi_iv / ((A_iv**4) * (full_C_iv**2) * iv.mpf(den_lo_iv.a))
        K_over_I_hi_iv = iv.mpf(K_over_I_iv.b)

        # --- Part C: Sieve Level alpha, Pair Constant, and Long-Pair Budget ---
        if alpha is None:
            if theta_f == Fraction(1, 2):
                alpha_f = choose_bv_sieve_alpha(mk_lo_f, epsq)
            else:
                alpha_f = optimal_sieve_alpha(mk_lo_f, float(theta_f), float(epsq))
        else:
            alpha_f = _to_fraction(alpha)

        if alpha_f > theta_f:
            raise ValueError(f"Sieve level alpha={alpha_f} exceeds theta={theta_f}.")
        if alpha_f <= 0 or alpha_f * (Fraction(1) + epsq) >= 1:
            raise ValueError(
                f"Require 0 < alpha * (1 + eps) < 1, got alpha={alpha_f}, eps={epsq}."
            )

        c_pair_iv = pair_sieve_constant_iv(alpha_f, epsq)
        single_pen_iv = c_pair_iv * K_over_I_hi_iv
        single_pen_hi_iv = iv.mpf(single_pen_iv.b)

        alpha_iv = _iv_frac(alpha_f)
        two = iv.mpf(2)
        excess_iv = (alpha_iv / two) * iv.mpf(q_iv.a) - two
        excess_lo = float(excess_iv.a)

        if excess_iv.a > 0:
            budget_iv = iv.mpf(excess_iv.a) / single_pen_hi_iv
            max_pairs = max(0, int(mpmath.floor(budget_iv.a)))
        else:
            max_pairs = 0

        elapsed = time.perf_counter() - t0
        diags = [
            f"DFT 2D pair-penalty cert (k={k}, eps={epsq}, alpha={alpha_f}, psi_stride={psi_stride}):",
            f"M_{{k,eps}} in [{mk_lo_str}, {mk_hi_f:.12f}]",
            f"I_k/C^k in [{float(den_lo_iv.a):.6e}, {float(den_hi_iv.b):.6e}] (wrap_sub={float(wrap_den_hi.b):.3e})",
            f"K_k/I_k <= {_iv_endpoint_str(K_over_I_hi_iv, upper=True, digits=14)}, "
            f"C_pair = {float(c_pair_iv.b):.6f}, "
            f"penalty/pair <= {_iv_endpoint_str(single_pen_hi_iv, upper=True, digits=14)}",
            f"excess_lo = {excess_lo:.8e}, certified max long pairs |E_D| <= {max_pairs} ({elapsed:.2f}s)",
        ]

        return DftPairPenaltyCertResult(
            k=k,
            epsilon=str(epsq),
            theta=float(theta_f),
            alpha=float(alpha_f),
            alpha_str=str(alpha_f),
            dps=dps,
            n_boxes=len(B),
            n_radii=len(R),
            fft_size=size,
            modes=modes,
            psi_stride=psi_stride,
            M_k_lower=mk_lo_f,
            M_k_upper=mk_hi_f,
            M_k_lower_str=mk_lo_str,
            I_k_norm_lower=float(den_lo_iv.a),
            I_k_norm_upper=float(den_hi_iv.b),
            K_k_norm_upper=float(K_norm_hi_iv.b),
            K_over_I_upper=float(K_over_I_hi_iv.b),
            K_over_I_upper_str=_iv_endpoint_str(K_over_I_hi_iv, upper=True, digits=16),
            C_pair_upper=float(c_pair_iv.b),
            single_pair_penalty_upper=float(single_pen_hi_iv.b),
            single_pair_penalty_upper_str=_iv_endpoint_str(
                single_pen_hi_iv, upper=True, digits=16
            ),
            excess_margin_lower=excess_lo,
            max_long_pairs_certified=max_pairs,
            elapsed_seconds=elapsed,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_iv_dps


# ---------------------------------------------------------------------------
# 4. Deterministic Admissible Extensions of tuple-3409.txt (k = 3,408..3,420)
# ---------------------------------------------------------------------------


def extend_admissible_tuple(
    base_tuple: Sequence[int],
    target_k: int,
) -> tuple[list[int], int]:
    """Deterministically build and verify an admissible `target_k`-tuple from `base_tuple`.

    - If `target_k < len(base_tuple)`: extracts the narrowest contiguous subtuple.
    - If `target_k == len(base_tuple)`: returns the normalized `base_tuple`.
    - If `target_k > len(base_tuple)`: greedily appends the nearest admissible even-parity
      offset at either end (minimizing diameter growth) while maintaining an unoccupied
      residue class modulo every prime p <= target_k, then verifies admissibility
      deterministically via `verify_tuple_diameter_exact`.
    """
    n = len(base_tuple)
    if target_k < 2:
        raise ValueError("target_k must be >= 2.")
    if target_k < n:
        sub = best_subtuple_from_base(base_tuple, target_k)
        diam = verify_tuple_diameter_exact(sub, target_k)
        return sub, diam
    if target_k == n:
        base0 = int(base_tuple[0])
        norm = [int(h) - base0 for h in base_tuple]
        diam = verify_tuple_diameter_exact(norm, target_k)
        return norm, diam

    arr = [int(h) for h in base_tuple]
    arr_set = set(arr)

    # Sieve primes <= target_k
    sieve = bytearray([1]) * (target_k + 1)
    primes: list[int] = []
    for p in range(2, target_k + 1):
        if sieve[p]:
            primes.append(p)
            for mult in range(p * p, target_k + 1, p):
                sieve[mult] = 0

    occ: dict[int, set[int]] = {p: {h % p for h in arr} for p in primes}

    def _can_add(x: int) -> bool:
        if x in arr_set:
            return False
        for p in primes:
            if (x % p) not in occ[p] and len(occ[p]) >= p - 1:
                return False
        return True

    lo, hi = arr[0], arr[-1]
    while len(arr) < target_k:
        cand_l = lo - 2
        while not _can_add(cand_l):
            cand_l -= 2
        cand_r = hi + 2
        while not _can_add(cand_r):
            cand_r += 2
        if (lo - cand_l) <= (cand_r - hi):
            x = cand_l
            lo = x
        else:
            x = cand_r
            hi = x
        arr.append(x)
        arr_set.add(x)
        for p in primes:
            occ[p].add(x % p)

    arr.sort()
    base0 = arr[0]
    norm = [x - base0 for x in arr]
    diam = verify_tuple_diameter_exact(norm, target_k)
    return norm, diam


# ---------------------------------------------------------------------------
# 5. Fast Compact Classical-BV Witness Builder & End-to-End Trimming Pipeline
# ---------------------------------------------------------------------------


def build_classical_bv_dft_witness(
    k: int,
    *,
    A: int | None = None,
    offset: int = 6,
    period: int = 8,
    inv_h: int = 16384,
    modes: int = 448,
    tilt: str = "6",
    eps_num: int = 9,
    eps_den: int = 2048,
    snap_den: int = 4096,
    n_boxes: int = 20,
    n_r1: int = 60,
    n_r2: int = 18,
    n_r3: int = 12,
    b_min: float = 0.04,
    b_max: float = 0.50,
    r_min: float = 0.64,
    r_mid: float = 0.96,
) -> tuple[float, EnlargedSimplexWitness]:
    """Build a grid-aligned exact-rational 2D enlarged-simplex witness for classical BV."""
    spec = dict(CAMPAIGN_A_BV_30628_SPEC)
    spec["k"] = int(k)
    spec["A"] = int(A if A is not None else round(8.14 * k))
    spec["offset"] = int(offset)
    spec["period"] = int(period)
    spec["inv_h"] = int(inv_h)
    spec["modes"] = int(modes)
    spec["tilt"] = str(tilt)
    spec["eps_num"] = int(eps_num)
    spec["eps_den"] = int(eps_den)
    spec["snap_den"] = int(snap_den)
    spec["n_boxes"] = int(n_boxes)
    spec["n_r1"] = int(n_r1)
    spec["n_r2"] = int(n_r2)
    spec["n_r3"] = int(n_r3)
    spec["b_min"] = float(b_min)
    spec["b_max"] = float(b_max)
    spec["r_min"] = float(r_min)
    spec["r_mid"] = float(r_mid)
    spec["label"] = f"H_2_BV_DFT_k{k}"
    return build_campaign_a_witness(inv_h=inv_h, modes=modes, spec=spec)


@dataclass
class ClassicalBvDftTrimResult:
    """Combined DFT pair-penalty certificate + admissible-tuple end-pair trimming result."""

    k: int
    tuple_diameter: int
    tuple_source: str
    admissible_verified: bool
    cert: DftPairPenaltyCertResult
    sweep: PairPenaltySweepResult
    shaved_below_30634_wtrick: int
    shaved_below_30628_wtrick: int
    shaved_below_30634_ss: int
    shaved_below_30628_ss: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def certify_classical_bv_dft_trim(
    k: int,
    witness: EnlargedSimplexWitness | dict[str, Any],
    *,
    base_3409: Sequence[int] | None = None,
    alpha: Fraction | str | float | None = None,
    dps: int = 40,
    psi_grid_target: int = 1024,
) -> ClassicalBvDftTrimResult:
    """Certify (M_{k,eps}, K_k/I_k) for `witness` under classical BV (theta < 1/2) and
    apply exact end-pair trimming on the deterministically verified admissible k-tuple.
    """
    if base_3409 is None:
        base_3409 = load_tuple_3409()
    tup, diam = extend_admissible_tuple(base_3409, k)
    if k == 3409:
        src = "results/classical-bv-30634/tuple-3409.txt"
    elif k < 3409:
        src = f"narrowest_subtuple(tuple-3409.txt, k={k})"
    else:
        src = f"admissible_extension(tuple-3409.txt, k={k})"

    cert = certify_dft_pair_penalty_iv(
        witness,
        theta=Fraction(1, 2),
        alpha=alpha,
        dps=dps,
        psi_grid_target=psi_grid_target,
    )
    sweep = sweep_pair_penalty_h2(
        k=k,
        H=tup,
        theta=0.5,
        M_k_lo=cert.M_k_lower_str,
        K_over_I_hi=cert.K_over_I_upper_str,
        epsilon=cert.epsilon,
        alpha=cert.alpha_str,
        dps=dps,
        tuple_source=src,
    )
    return ClassicalBvDftTrimResult(
        k=k,
        tuple_diameter=diam,
        tuple_source=src,
        admissible_verified=True,
        cert=cert,
        sweep=sweep,
        shaved_below_30634_wtrick=30634 - sweep.certified_H2_wtrick,
        shaved_below_30628_wtrick=30628 - sweep.certified_H2_wtrick,
        shaved_below_30634_ss=30634 - sweep.certified_H2_singular_series,
        shaved_below_30628_ss=30628 - sweep.certified_H2_singular_series,
    )


__all__ = [
    "PSI_UNIT",
    "ClassicalBvDftTrimResult",
    "DftPairPenaltyCertResult",
    "build_classical_bv_dft_witness",
    "certify_classical_bv_dft_trim",
    "certify_dft_pair_penalty_iv",
    "choose_bv_sieve_alpha",
    "enclose_psi_iv",
    "extend_admissible_tuple",
    "precompute_psi_tables_iv",
]
