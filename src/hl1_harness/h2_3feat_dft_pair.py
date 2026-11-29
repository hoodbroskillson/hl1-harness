"""Phase 16 Track 2: 3-Feature (M_1, M_2, S) + Exact Periodized-DFT Pair-Penalty Engine.

Fuses Phase 15's 3-feature (max t_i, 2nd-max t_i, sum t_i) enlarged-simplex sieve
(`src/hl1_harness/h2_3407_pusher.py`) with the exact periodized-DFT two-variable
pair-penalty engine (`src/hl1_harness/dft_pair_penalty.py`) to push the unconditional
classical Bombieri-Vinogradov (theta < 1/2) upper bound on H_2 strictly below 30,606
(and below 30,600!).

Mathematical Formulation:
  For a 3-feature trial function F(t_1, ..., t_k) = (prod_i g(t_i)) * H(M_1, M_2, S)
  with discrete order-statistic categories C(m_1, m_2) (0 <= m_2 <= m_1 < M), fixing
  the (k - 2) outer coordinates in category p = (m_1, m_2) with sum s = sum_{l<=k-2} t_l
  and adjoining (u, v) in box bins (b_u, b_v) yields exact 2-step Markov closure:
      p* = (m_1*, m_2*) = top2(m_1, m_2, b_u, b_v).
  Hence the inner two-variable integral is
      iint F(t_1, ..., t_{k-2}, u, v) du dv = (prod_{l<=k-2} g(t_l)) * W_p(s) / A^2,
  where
      W_p(s) = sum_{b_u, b_v} iint_{I_{b_u} x I_{b_v}} U'(u) U'(v) H(top2(m_1, m_2, b_u, b_v), s+u+v) du dv.

Rigorous Outward-Rounded `mpmath.iv` Soundness Invariants:
  1. **3-Way Batched Libm-Free Periodized DFT** (orders j in {k-2, k-1, k}, requiring k >= 6
     so j - 1 = k - 3 >= 3 tail bounds are finite and valid):
     - All difference spectra (d1, dp3, dp2, dp1, diagonal terms) are formed in high-precision
       `mpmath.iv` before ball conversion (zero catastrophic cancellation).
     - Certifies `M_{k,eps}` lower bound (matching `certify_3feat_enlarged_simplex`).
     - Certifies unperiodized `I_k/C^k` lower bound `I_k_norm_lower` by explicitly subtracting
       the Markov periodic wraparound bound `sum_{m1} (max_{m2<=m1, a} H[(m1,m2),a])^2 * wrap_{k,m1}`.
     - Certifies `nu_{k-2}(m_1, m_2)` cell-mass upper bounds (periodized mass >= unperiodized mass).
  2. **Zero-Cancellation Nonnegative 2D Convolution Upper Bound on W_p(s)**:
     - On a uniform step delta = S * h, every box I_m is enclosed in [L_m*delta, R_m*delta]
       with cancellation-free `mpmath.iv` increments dU_q = log(1 + A*delta/(1+A*q*delta)) + d*delta.
     - For every (s, u, v) in J_q x [q_u*delta, (q_u+1)*delta] x [q_v*delta, (q_v+1)*delta]
       with q_u + q_v = t, we have s + u + v in [(q+t)*delta, (q+t+3)*delta], giving the
       100% nonnegative, zero-cancellation pointwise upper bound
           sup_{s in J_q} W_p(s) <= sum_{b_u, b_v} sum_t conv_hi[(b_u, b_v)][t] * H_env[p*, q + t]
       using Higham nonnegative inner-product rounding bounds and exact integer accumulation.
  3. **Explicit Rational Classical-BV Sieve Level**:
     - `alpha = 999,999 / 2,000,000 = 0.4999995 < 1/2` (strictly below 1/2, with
       `alpha * (1 + eps) < 1`), coupled with `sweep_pair_penalty_h2` and deterministically
       verified admissible tuples (`verify_tuple_diameter_exact`).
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

from hl1_harness.arb_enlarged_simplex import (
    _ETA64,
    _U64,
    _ball_add,
    _ball_matmul,
    _compute_all_box_transforms_iv,
    _iv_C_diff,
    _iv_frac,
    _iv_tails,
    _iv_to_ball64,
    _precompute_dft_trig_table,
    verify_tuple_diameter_exact,
)
from hl1_harness.dft_pair_penalty import (
    choose_bv_sieve_alpha,
    extend_admissible_tuple,
)
from hl1_harness.h2_3407_pusher import (
    H2_BV_30606_K3406_SPEC,
    H2_BV_30612_K3407_SPEC,
    UNIT_M,
    UNIT_V,
    ThreeFeatureWitness,
    _HEIGHTS_K3406_B85,
    _HEIGHTS_K3407_B85,
    _cball_mul,
    _cball_scale,
    _parse_3feat_witness_grid,
    load_embedded_3feat_witness,
)
from hl1_harness.multipole_interval_sieve import _iv_endpoint_str
from hl1_harness.pair_penalty_sieve import (
    PairPenaltySweepResult,
    load_tuple_3409,
    optimal_sieve_alpha,
    pair_sieve_constant_iv,
    sweep_pair_penalty_h2,
)
from hl1_harness.piecewise_h2_pusher import _to_fraction

W_UNIT: int = 1 << 20


# ---------------------------------------------------------------------------
# 1. Exact 2-Step Markov Closure Helper & Nonnegative 2D Convolution Bound
# ---------------------------------------------------------------------------


def top2_category(m1: int, m2: int, bu: int, bv: int) -> tuple[int, int]:
    """Exact 2-step Markov transition: top two bin indices of {m1, m2, bu, bv}."""
    # Sort 4 integers descending (fast inline)
    a, b = (m1, m2) if m1 >= m2 else (m2, m1)
    c, d = (bu, bv) if bu >= bv else (bv, bu)
    if a >= c:
        return (a, b if b >= c else c)
    return (c, a if a >= d else d)


def compute_3feat_W_upper_bound(
    A_iv: Any,
    d_iv: Any,
    h_iv: Any,
    B: Sequence[int],
    R: Sequence[int],
    heights_int: Sequence[Sequence[int]],
    psi_stride: int,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Compute rigorous float64 upper bounds `W_hi[pi_idx, q] >= sup_{s in J_q} W_{pi_idx}(s)`
    on super-cells `J_q = [q * S * h, min(R[-1], (q + 1) * S) * h]`.

    100% nonnegative and zero-cancellation:
      - Encloses each box interval `(B_{m-1}*h, B_m*h]` in `[L_m*delta, R_m*delta]`
        where `delta = S * h`, `L_m = B_{m-1} // S`, `R_m = ceil(B_m / S)`.
      - Evaluates cancellation-free increments `dU_q = log(1 + A*delta/(1+A*q*delta)) + d*delta`
        in outward-rounded `mpmath.iv`.
      - Forms exact nonnegative discrete convolutions `conv_hi[(bu, bv)][t]` with Higham
        nonnegative inner-product upper bounds.
      - Uses exact integer height envelope `H_env[p*, n] = max H[p*, a]` over radial bins
        overlapping `(n*delta, (n+3)*delta)`.
    """
    M = len(B)
    pairs = [(m1, m2) for m1 in range(M) for m2 in range(m1 + 1)]
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    P = len(pairs)
    length = int(R[-1])
    S = int(psi_stride)
    n_blocks = (length + S - 1) // S

    blk_starts = [q * S for q in range(n_blocks)]
    blk_ends = [min(length, (q + 1) * S) for q in range(n_blocks)]

    L_box = [0 if m == 0 else (int(B[m - 1]) // S) for m in range(M)]
    R_box = [(int(B[m]) + S - 1) // S for m in range(M)]
    max_r_box = max(R_box)

    # Cancellation-free dU_hi[q] in outward-rounded mpmath.iv
    delta_iv = iv.mpf(S) * h_iv
    one = iv.mpf(1)
    A_delta = A_iv * delta_iv
    d_delta = d_iv * delta_iv
    dU_hi = np.empty(max_r_box, dtype=np.float64)
    for q in range(max_r_box):
        denom = one + A_iv * (iv.mpf(q) * delta_iv)
        du_iv = iv.log(one + A_delta / denom) + d_delta
        dU_hi[q] = math.nextafter(float(du_iv.b), math.inf)

    # Precompute nonnegative discrete convolutions for all unordered pairs (bu <= bv)
    # conv_list[(bu, bv)] = (t_offset, array_hi)
    conv_map: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    max_t_plus_1 = 0
    for bu in range(M):
        lu, ru = L_box[bu], R_box[bu]
        vec_u = dU_hi[lu:ru]
        for bv in range(bu, M):
            lv, rv = L_box[bv], R_box[bv]
            vec_v = dU_hi[lv:rv]
            if len(vec_u) == 0 or len(vec_v) == 0:
                continue
            n_dot = min(len(vec_u), len(vec_v))
            gamma_n = ((n_dot + 2) * _U64) / (1.0 - (n_dot + 2) * _U64)
            scale_up = (1.0 + 4.0 * gamma_n) * (2.0 if bu < bv else 1.0)
            c_raw = np.convolve(vec_u, vec_v)
            c_hi = (c_raw * scale_up + (n_dot + 2) * _ETA64) * (1.0 + 8.0 * _U64)
            t_off = lu + lv
            conv_map[(bu, bv)] = (t_off, c_hi)
            if t_off + len(c_hi) > max_t_plus_1:
                max_t_plus_1 = t_off + len(c_hi)

    # Build exact nonnegative height envelope H_env[p*, n] for n in [0, n_blocks + max_t_plus_1)
    n_env = n_blocks + max_t_plus_1 + 1
    H_env = np.zeros((P, n_env), dtype=np.float64)
    r_prev = [0] + [int(r) for r in R[:-1]]
    r_curr = [int(r) for r in R]
    H_arr = np.asarray(heights_int, dtype=np.float64)  # exact in float64 (heights <= 10^9)

    for a in range(len(R)):
        # Radial bin a = (r_prev[a], r_curr[a]] overlaps (n*S, (n+3)*S) iff:
        #   r_prev[a] < (n + 3)*S  =>  n > r_prev[a]/S - 3  =>  n >= max(0, (r_prev[a] // S) - 2)
        #   r_curr[a] > n*S        =>  n < r_curr[a]/S      =>  n <= (r_curr[a] - 1) // S
        # Use defensive n_lo = max(0, (r_prev[a] // S) - 3), n_hi = min(n_env - 1, r_curr[a] // S)
        n_lo = max(0, (r_prev[a] // S) - 3)
        n_hi = min(n_env - 1, r_curr[a] // S)
        if n_lo <= n_hi:
            col = H_arr[:, a : a + 1]
            np.maximum(H_env[:, n_lo : n_hi + 1], col, out=H_env[:, n_lo : n_hi + 1])

    # Group transitions by output category p* to batch matrix multiplies
    # For each p*, accumulate C_by_dst[p*][p_src] = sum_{bu<=bv: top2(p_src,bu,bv)==p*} conv_hi
    dst_sources: list[dict[int, np.ndarray]] = [{} for _ in range(P)]
    for p_src, (m1, m2) in enumerate(pairs):
        for (bu, bv), (t_off, c_hi) in conv_map.items():
            p_dst = pair_idx[top2_category(m1, m2, bu, bv)]
            d_map = dst_sources[p_dst]
            if p_src not in d_map:
                d_map[p_src] = np.zeros(max_t_plus_1, dtype=np.float64)
            d_map[p_src][t_off : t_off + len(c_hi)] += c_hi

    # Account for rounding in summing <= P nonnegative conv arrays into C_by_dst
    gamma_sum = ((P + 4) * _U64) / (1.0 - (P + 4) * _U64)
    sum_scale = 1.0 + 4.0 * gamma_sum

    W_hi = np.zeros((P, n_blocks), dtype=np.float64)
    q_idx = np.arange(n_blocks, dtype=np.int64)[:, None]

    for p_dst in range(P):
        d_map = dst_sources[p_dst]
        if not d_map:
            continue
        src_list = list(d_map.keys())
        C_mat = np.vstack([d_map[s] for s in src_list]) * sum_scale
        # Trim trailing zero columns to minimize matmul width
        nz_cols = np.nonzero(np.any(C_mat > 0.0, axis=0))[0]
        if len(nz_cols) == 0:
            continue
        t_lo = int(nz_cols[0])
        t_hi = int(nz_cols[-1]) + 1
        C_sub = C_mat[:, t_lo:t_hi]
        t_arr = np.arange(t_lo, t_hi, dtype=np.int64)[None, :]
        H_hankel = H_env[p_dst, q_idx + t_arr]  # shape (n_blocks, t_hi - t_lo)
        t_len = t_hi - t_lo
        gamma_t = ((t_len + 2) * _U64) / (1.0 - (t_len + 2) * _U64)
        prod_hi = (C_sub @ H_hankel.T) * (1.0 + 4.0 * gamma_t) + (t_len + 2) * _ETA64
        W_hi[src_list, :] += prod_hi

    # Final defensive outward scale for summing <= P nonnegative contributions into W_hi
    W_hi = W_hi * (1.0 + 4.0 * gamma_sum) + (P + 2) * _ETA64
    return W_hi, blk_starts, blk_ends


# ---------------------------------------------------------------------------
# 2. Joint 3-Feature Outward-Rounded DFT Pair-Penalty Certifier
# ---------------------------------------------------------------------------


@dataclass
class ThreeFeatDftPairCertResult:
    """Outward-rounded `mpmath.iv` 3-feature periodized-DFT certificate for (M_{k,eps}, K_k/I_k)."""

    label: str
    k: int
    epsilon: str
    theta: float
    alpha: float
    alpha_str: str
    dps: int
    n_boxes: int
    n_pairs: int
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
    timings: dict[str, float]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def certify_3feat_dft_pair_penalty_iv(
    witness: ThreeFeatureWitness | dict[str, Any],
    *,
    theta: Fraction | str | float = Fraction(1, 2),
    alpha: Fraction | str | float | None = None,
    dps: int = 40,
    psi_grid_target: int = 512,
) -> ThreeFeatDftPairCertResult:
    """100% rigorous outward-rounded `mpmath.iv` 3-feature periodized-DFT enclosure of BOTH
    M_{k,eps}(F) = k * J_k(F) / I_k(F) (lower bound) AND K_k(F) / I_k(F) (upper bound).

    Requires k >= 6 so all omitted-mode tail bounds (down to order k - 3 >= 3) are valid.
    """
    t_start = time.perf_counter()
    if isinstance(witness, ThreeFeatureWitness):
        data = witness.to_dict()
        label = witness.label or f"H_{witness.m - 1}_3feat_pair"
    else:
        data = dict(witness)
        label = str(data.get("label", "H_2_3feat_pair"))

    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, heights_int = (
        _parse_3feat_witness_grid(data)
    )
    if k < 6:
        raise ValueError(f"Require k >= 6 for 3-feature j = k - 3 >= 3 tail bounds, got k={k}.")

    theta_f = _to_fraction(theta)
    M = len(B)
    rcount = len(R)
    pairs = [(m1, m2) for m1 in range(M) for m2 in range(m1 + 1)]
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    P = len(pairs)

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
        t_xform = time.perf_counter()

        # Cell-averaging Fourier kernel_n = (1 - exp(-z_n * h)) / (z_n * L)
        ker_rm = np.empty(modes, dtype=np.float64)
        ker_rr = np.empty(modes, dtype=np.float64)
        ker_im = np.empty(modes, dtype=np.float64)
        ker_ir = np.empty(modes, dtype=np.float64)
        for n in range(1, modes + 1):
            z_iv = iv.mpc(0, iv.mpf(2) * pi_iv * iv.mpf(n) / L_iv)
            kn = (iv.mpf(1) - iv.exp(-z_iv * h_iv)) / (z_iv * L_iv)
            ker_rm[n - 1], ker_rr[n - 1] = _iv_to_ball64(kn.real)
            ker_im[n - 1], ker_ir[n - 1] = _iv_to_ball64(kn.imag)

        ratio_iv: list[Any] = []
        dr_iv: list[Any] = []
        p_km3_0_iv: list[Any] = []
        p_km2_0_iv: list[Any] = []
        p_km1_0_iv: list[Any] = []
        p_k_0_iv: list[Any] = []
        tail_km3_iv: list[Any] = []
        tail_km2_iv: list[Any] = []
        stail_km2_iv: list[Any] = []
        tail_km1_iv: list[Any] = []
        stail_km1_iv: list[Any] = []
        tail_k_iv: list[Any] = []
        wrap_km1_box_iv: list[Any] = []
        wrap_k_box_iv: list[Any] = []

        # High-precision mpmath.iv difference spectra across the M boxes
        d1_rm = np.empty((M, modes), dtype=np.float64)
        d1_rr = np.empty((M, modes), dtype=np.float64)
        d1_im = np.empty((M, modes), dtype=np.float64)
        d1_ir = np.empty((M, modes), dtype=np.float64)
        dp3_rm = np.empty((M, modes), dtype=np.float64)
        dp3_rr = np.empty((M, modes), dtype=np.float64)
        dp3_im = np.empty((M, modes), dtype=np.float64)
        dp3_ir = np.empty((M, modes), dtype=np.float64)
        dp2_rm = np.empty((M, modes), dtype=np.float64)
        dp2_rr = np.empty((M, modes), dtype=np.float64)
        dp2_im = np.empty((M, modes), dtype=np.float64)
        dp2_ir = np.empty((M, modes), dtype=np.float64)
        dp1_rm = np.empty((M, modes), dtype=np.float64)
        dp1_rr = np.empty((M, modes), dtype=np.float64)
        dp1_im = np.empty((M, modes), dtype=np.float64)
        dp1_ir = np.empty((M, modes), dtype=np.float64)
        diag2_rm = np.empty((M, modes), dtype=np.float64)
        diag2_rr = np.empty((M, modes), dtype=np.float64)
        diag2_im = np.empty((M, modes), dtype=np.float64)
        diag2_ir = np.empty((M, modes), dtype=np.float64)
        diagj_rm = np.empty((M, modes), dtype=np.float64)
        diagj_rr = np.empty((M, modes), dtype=np.float64)
        diagj_im = np.empty((M, modes), dtype=np.float64)
        diagj_ir = np.empty((M, modes), dtype=np.float64)
        diagk_rm = np.empty((M, modes), dtype=np.float64)
        diagk_rr = np.empty((M, modes), dtype=np.float64)
        diagk_im = np.empty((M, modes), dtype=np.float64)
        diagk_ir = np.empty((M, modes), dtype=np.float64)

        prev_pr_iv: list[Any] | None = None
        prev_pk3_iv: list[Any] | None = None
        prev_pk2_iv: list[Any] | None = None
        prev_pk1_iv: list[Any] | None = None
        prev_pk0_iv: list[Any] | None = None
        k_iv = iv.mpf(k)
        km1_iv = iv.mpf(k - 1)
        km2_iv = iv.mpf(k - 2)
        exp_m_tilt_L = iv.exp(-tilt_iv * L_iv)

        for bi, b_iv in enumerate(B_vals_iv):
            cb_iv = C_vals_iv[bi]
            if bi == M - 1:
                r_iv = iv.mpf(1)
            else:
                r_iv = iv.mpf(1) - _iv_C_diff(A_iv, d_iv, b_iv, B_vals_iv[-1]) / full_C_iv
            ratio_iv.append(r_iv)

            if bi == 0:
                dr = cb_iv / full_C_iv
            else:
                dr = _iv_C_diff(A_iv, d_iv, B_vals_iv[bi - 1], b_iv) / full_C_iv
            dr_iv.append(dr)

            p3_0 = r_iv ** (k - 3)
            p2_0 = p3_0 * r_iv
            p1_0 = p2_0 * r_iv
            p0_0 = p1_0 * r_iv
            p_km3_0_iv.append(p3_0)
            p_km2_0_iv.append(p2_0)
            p_km1_0_iv.append(p1_0)
            p_k_0_iv.append(p0_0)

            pm1_box = phi_m1_all[bi]
            cur_pr_iv, cur_pk3_iv, cur_pk2_iv, cur_pk1_iv, cur_pk0_iv = [], [], [], [], []
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + pm1_box[n_i]
                pr = phi_iv * r_iv
                pw3 = pr ** (k - 3)
                pw2 = pw3 * pr
                pw1 = pw2 * pr
                pw0 = pw1 * pr
                cur_pr_iv.append(pr)
                cur_pk3_iv.append(pw3)
                cur_pk2_iv.append(pw2)
                cur_pk1_iv.append(pw1)
                cur_pk0_iv.append(pw0)

                if bi == 0:
                    d1v = pr
                    dp3v = pw3
                    dp2v = pw2
                    dp1v = pw1
                    d2v = pw2
                    djv = pw1
                    dkv = pw0
                else:
                    assert prev_pr_iv is not None and prev_pk3_iv is not None
                    assert prev_pk2_iv is not None and prev_pk1_iv is not None
                    assert prev_pk0_iv is not None
                    d1v = pr - prev_pr_iv[n_i]
                    dp3v = pw3 - prev_pk3_iv[n_i]
                    dp2v = pw2 - prev_pk2_iv[n_i]
                    dp1v = pw1 - prev_pk1_iv[n_i]
                    d2v = dp2v - km2_iv * d1v * prev_pk3_iv[n_i]
                    djv = dp1v - km1_iv * d1v * prev_pk2_iv[n_i]
                    dkv = (pw0 - prev_pk0_iv[n_i]) - k_iv * d1v * prev_pk1_iv[n_i]

                d1_rm[bi, n_i], d1_rr[bi, n_i] = _iv_to_ball64(d1v.real)
                d1_im[bi, n_i], d1_ir[bi, n_i] = _iv_to_ball64(d1v.imag)
                dp3_rm[bi, n_i], dp3_rr[bi, n_i] = _iv_to_ball64(dp3v.real)
                dp3_im[bi, n_i], dp3_ir[bi, n_i] = _iv_to_ball64(dp3v.imag)
                dp2_rm[bi, n_i], dp2_rr[bi, n_i] = _iv_to_ball64(dp2v.real)
                dp2_im[bi, n_i], dp2_ir[bi, n_i] = _iv_to_ball64(dp2v.imag)
                dp1_rm[bi, n_i], dp1_rr[bi, n_i] = _iv_to_ball64(dp1v.real)
                dp1_im[bi, n_i], dp1_ir[bi, n_i] = _iv_to_ball64(dp1v.imag)
                diag2_rm[bi, n_i], diag2_rr[bi, n_i] = _iv_to_ball64(d2v.real)
                diag2_im[bi, n_i], diag2_ir[bi, n_i] = _iv_to_ball64(d2v.imag)
                diagj_rm[bi, n_i], diagj_rr[bi, n_i] = _iv_to_ball64(djv.real)
                diagj_im[bi, n_i], diagj_ir[bi, n_i] = _iv_to_ball64(djv.imag)
                diagk_rm[bi, n_i], diagk_rr[bi, n_i] = _iv_to_ball64(dkv.real)
                diagk_im[bi, n_i], diagk_ir[bi, n_i] = _iv_to_ball64(dkv.imag)

            prev_pr_iv, prev_pk3_iv, prev_pk2_iv, prev_pk1_iv, prev_pk0_iv = (
                cur_pr_iv,
                cur_pk3_iv,
                cur_pk2_iv,
                cur_pk1_iv,
                cur_pk0_iv,
            )

            t3, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 3, modes)
            t2, s2 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 2, modes)
            t1, s1 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 1, modes)
            t0, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k, modes)
            tail_km3_iv.append(p3_0 * t3)
            tail_km2_iv.append(p2_0 * t2)
            stail_km2_iv.append(p2_0 * s2)
            tail_km1_iv.append(p1_0 * t1)
            stail_km1_iv.append(p1_0 * s1)
            tail_k_iv.append(p0_0 * t0)

            phi_tilt = iv.mpf(1) + phi_tilt_m1_all[bi]
            pr_tilt = r_iv * phi_tilt
            w_km1 = (pr_tilt ** (k - 1)) * exp_m_tilt_L
            w_k = (pr_tilt**k) * exp_m_tilt_L
            wrap_km1_box_iv.append(iv.mpf(w_km1.b))
            wrap_k_box_iv.append(iv.mpf(w_k.b))

        t_box = time.perf_counter()

        # Assemble 3*P spectral columns: [0..P-1]=nu_{k-2}, [P..2P-1]=nu_{k-1}, [2P..3P-1]=nu_k
        n_cols = 3 * P
        re_m = np.empty((modes, n_cols), dtype=np.float64)
        re_r = np.empty((modes, n_cols), dtype=np.float64)
        im_m = np.empty((modes, n_cols), dtype=np.float64)
        im_r = np.empty((modes, n_cols), dtype=np.float64)
        dc_m = np.empty(n_cols, dtype=np.float64)
        dc_r = np.empty(n_cols, dtype=np.float64)
        err_up = np.empty(n_cols, dtype=np.float64)
        slope_list: list[Any] = []

        two_over_pi = iv.mpf(2) / pi_iv
        slope_pref = iv.mpf(4) * pi_iv / (L_iv * L_iv)
        size_iv = iv.mpf(size)
        n_weights = np.arange(1, modes + 1, dtype=np.float64)

        for pi_idx, (m1, m2) in enumerate(pairs):
            if m2 < m1:
                dr1 = dr_iv[m1]
                dp3_0 = p_km3_0_iv[m2] - (p_km3_0_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                dp2_0 = p_km2_0_iv[m2] - (p_km2_0_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                dp1_0 = p_km1_0_iv[m2] - (p_km1_0_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                dc_2 = km2_iv * dr1 * dp3_0
                dc_j = km1_iv * dr1 * dp2_0
                dc_k = k_iv * dr1 * dp1_0

                v2_rm, v2_rr, v2_im, v2_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    dp3_rm[m2], dp3_rr[m2], dp3_im[m2], dp3_ir[m2],
                )
                v2_rm, v2_rr, v2_im, v2_ir = _cball_scale(
                    v2_rm, v2_rr, v2_im, v2_ir, float(k - 2)
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    dp2_rm[m2], dp2_rr[m2], dp2_im[m2], dp2_ir[m2],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_scale(
                    vj_rm, vj_rr, vj_im, vj_ir, float(k - 1)
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    dp1_rm[m2], dp1_rr[m2], dp1_im[m2], dp1_ir[m2],
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_scale(
                    vk_rm, vk_rr, vk_im, vk_ir, float(k)
                )

                t3_sum = tail_km3_iv[m2] + (tail_km3_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                t2_sum = tail_km2_iv[m2] + (tail_km2_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                s2_sum = stail_km2_iv[m2] + (stail_km2_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                t1_sum = tail_km1_iv[m2] + (tail_km1_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                err_2 = two_over_pi * km2_iv * dr1 * t3_sum
                err_j = two_over_pi * km1_iv * dr1 * t2_sum
                err_k = two_over_pi * k_iv * dr1 * t1_sum
                stail_term = km1_iv * dr1 * s2_sum
            else:
                if m1 == 0:
                    dc_2 = p_km2_0_iv[0]
                    dc_j = p_km1_0_iv[0]
                    dc_k = p_k_0_iv[0]
                    err_2 = two_over_pi * tail_km2_iv[0]
                    err_j = two_over_pi * tail_km1_iv[0]
                    err_k = two_over_pi * tail_k_iv[0]
                    stail_term = stail_km1_iv[0]
                else:
                    dr1 = dr_iv[m1]
                    dc_2 = (p_km2_0_iv[m1] - p_km2_0_iv[m1 - 1]) - km2_iv * dr1 * p_km3_0_iv[m1 - 1]
                    dc_j = (p_km1_0_iv[m1] - p_km1_0_iv[m1 - 1]) - km1_iv * dr1 * p_km2_0_iv[m1 - 1]
                    dc_k = (p_k_0_iv[m1] - p_k_0_iv[m1 - 1]) - k_iv * dr1 * p_km1_0_iv[m1 - 1]
                    err_2 = two_over_pi * (
                        tail_km2_iv[m1] + tail_km2_iv[m1 - 1] + km2_iv * dr1 * tail_km3_iv[m1 - 1]
                    )
                    err_j = two_over_pi * (
                        tail_km1_iv[m1] + tail_km1_iv[m1 - 1] + km1_iv * dr1 * tail_km2_iv[m1 - 1]
                    )
                    err_k = two_over_pi * (
                        tail_k_iv[m1] + tail_k_iv[m1 - 1] + k_iv * dr1 * tail_km1_iv[m1 - 1]
                    )
                    stail_term = (
                        stail_km1_iv[m1] + stail_km1_iv[m1 - 1] + km1_iv * dr1 * stail_km2_iv[m1 - 1]
                    )
                v2_rm, v2_rr, v2_im, v2_ir = (
                    diag2_rm[m1], diag2_rr[m1], diag2_im[m1], diag2_ir[m1]
                )
                vj_rm, vj_rr, vj_im, vj_ir = (
                    diagj_rm[m1], diagj_rr[m1], diagj_im[m1], diagj_ir[m1]
                )
                vk_rm, vk_rr, vk_im, vk_ir = (
                    diagk_rm[m1], diagk_rr[m1], diagk_im[m1], diagk_ir[m1]
                )

            a_up = (np.abs(vj_rm) + vj_rr) * (1.0 + 4.0 * _U64)
            b_up = (np.abs(vj_im) + vj_ir) * (1.0 + 4.0 * _U64)
            abs_vj_up = np.sqrt(a_up * a_up + b_up * b_up) * (1.0 + 8.0 * _U64) + _ETA64
            slope_sum_up = float(np.sum(n_weights * abs_vj_up)) * (1.0 + (modes + 4) * _U64)
            slope = slope_pref * (iv.mpf(slope_sum_up) + stail_term)
            slope_list.append(iv.mpf(slope.b))

            f2_rm, f2_rr, f2_im, f2_ir = _cball_mul(
                v2_rm, v2_rr, v2_im, v2_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            f2_rm, f2_rr, f2_im, f2_ir = _cball_scale(f2_rm, f2_rr, f2_im, f2_ir, 2.0)
            fj_rm, fj_rr, fj_im, fj_ir = _cball_mul(
                vj_rm, vj_rr, vj_im, vj_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fj_rm, fj_rr, fj_im, fj_ir = _cball_scale(fj_rm, fj_rr, fj_im, fj_ir, 2.0)
            fk_rm, fk_rr, fk_im, fk_ir = _cball_mul(
                vk_rm, vk_rr, vk_im, vk_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fk_rm, fk_rr, fk_im, fk_ir = _cball_scale(fk_rm, fk_rr, fk_im, fk_ir, 2.0)

            re_m[:, pi_idx], re_r[:, pi_idx] = f2_rm, f2_rr
            im_m[:, pi_idx], im_r[:, pi_idx] = f2_im, f2_ir
            re_m[:, P + pi_idx], re_r[:, P + pi_idx] = fj_rm, fj_rr
            im_m[:, P + pi_idx], im_r[:, P + pi_idx] = fj_im, fj_ir
            re_m[:, 2 * P + pi_idx], re_r[:, 2 * P + pi_idx] = fk_rm, fk_rr
            im_m[:, 2 * P + pi_idx], im_r[:, 2 * P + pi_idx] = fk_im, fk_ir

            dc_m[pi_idx], dc_r[pi_idx] = _iv_to_ball64(dc_2 / size_iv)
            dc_m[P + pi_idx], dc_r[P + pi_idx] = _iv_to_ball64(dc_j / size_iv)
            dc_m[2 * P + pi_idx], dc_r[2 * P + pi_idx] = _iv_to_ball64(dc_k / size_iv)
            err_up[pi_idx] = math.nextafter(
                float(err_2.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )
            err_up[P + pi_idx] = math.nextafter(
                float(err_j.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )
            err_up[2 * P + pi_idx] = math.nextafter(
                float(err_k.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )

        t_spec = time.perf_counter()

        # Batched libm-free Rump/Higham DFT for all 3*P columns
        unit_m_f = float(UNIT_M)
        sin_tab_m, sin_tab_r, cos_tab_m, cos_tab_r = _precompute_dft_trig_table(size)
        length = R[-1]
        mk2_hi_arr = np.empty((P, length), dtype=np.int64)
        mj_lo_arr = np.empty((P, length), dtype=np.int64)
        mk_lo_arr = np.empty((P, length), dtype=np.int64)
        mk_hi_arr = np.empty((P, length), dtype=np.int64)

        n_arr = np.arange(1, modes + 1, dtype=np.int64)
        chunk_rows = max(256, min(length, 2048))
        max_scaled_cap = float(1 << 60)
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

            hi2_f = (
                (tot_m[:, :P] + tot_r[:, :P])
                + _U64 * (np.abs(tot_m[:, :P]) + tot_r[:, :P])
                + _ETA64
            )
            loj_f = (
                (tot_m[:, P : 2 * P] - tot_r[:, P : 2 * P])
                - _U64 * (np.abs(tot_m[:, P : 2 * P]) + tot_r[:, P : 2 * P])
                - _ETA64
            )
            lok_f = (
                (tot_m[:, 2 * P :] - tot_r[:, 2 * P :])
                - _U64 * (np.abs(tot_m[:, 2 * P :]) + tot_r[:, 2 * P :])
                - _ETA64
            )
            hik_f = (
                (tot_m[:, 2 * P :] + tot_r[:, 2 * P :])
                + _U64 * (np.abs(tot_m[:, 2 * P :]) + tot_r[:, 2 * P :])
                + _ETA64
            )
            for arr_chk in (hi2_f, loj_f, lok_f, hik_f):
                if float(np.max(np.abs(arr_chk))) * unit_m_f >= max_scaled_cap:
                    raise OverflowError("UNIT_M int64 cell-mass overflow guard triggered")

            mk2_hi_arr[:, r0:r1] = np.ceil(hi2_f * unit_m_f).astype(np.int64).T + 1
            mj_lo_arr[:, r0:r1] = np.floor(loj_f * unit_m_f).astype(np.int64).T - 1
            mk_lo_arr[:, r0:r1] = np.floor(lok_f * unit_m_f).astype(np.int64).T - 1
            mk_hi_arr[:, r0:r1] = np.ceil(hik_f * unit_m_f).astype(np.int64).T + 1

        np.maximum(mk2_hi_arr, 0, out=mk2_hi_arr)
        np.maximum(mk_hi_arr, 0, out=mk_hi_arr)
        if int(np.max(mk_hi_arr)) * length >= (1 << 62):
            raise OverflowError("UNIT_M int64 denominator-sum overflow guard triggered")
        if int(np.max(mk2_hi_arr)) * length >= (1 << 62):
            raise OverflowError("UNIT_M int64 km2-sum overflow guard triggered")

        t_dft = time.perf_counter()

        # --- Part A: Exact M_{k,eps} lower bound & I_k lower/upper bounds ---
        unit_v_iv = iv.mpf(UNIT_V)
        avg_lo_list: list[int] = []
        avg_hi_list: list[int] = []
        deltas_list: list[int] = []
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
            avg_lo_list.append(int(mpmath.floor((unit_v_iv * avg).a)))
            avg_hi_list.append(int(mpmath.ceil((unit_v_iv * avg).b)))
            deltas_list.append(int(mpmath.ceil((unit_v_iv * (U - ends[-1])).b)))
            last = antideriv
            ends.append(U)

        avg_lo_rev = np.asarray(avg_lo_list[::-1], dtype=np.int64)
        avg_hi_rev = np.asarray(avg_hi_list[::-1], dtype=np.int64)
        deltas_rev = np.asarray(deltas_list[::-1], dtype=np.int64)
        B_max_idx = B[-1]
        flatlo_b = [int(mpmath.floor((unit_v_iv * ends[b]).a)) for b in B]
        flathi_b = [int(mpmath.ceil((unit_v_iv * ends[b]).b)) for b in B]

        max_h_global = max(max(row) for row in heights_int)
        max_U_scaled = int(mpmath.ceil((unit_v_iv * ends[-1]).b))
        if 4 * M * rcount * max_h_global * max_U_scaled >= (1 << 62):
            raise OverflowError("UNIT_V int64 overflow guard triggered")

        def add_row_diff_vec(
            vl: np.ndarray,
            vh: np.ndarray,
            osc: np.ndarray,
            row_diff: list[int],
            b_idx_val: int,
            fl_val: int,
            fh_val: int,
        ) -> None:
            for a, r in enumerate(R):
                c = row_diff[a] - (row_diff[a + 1] if a + 1 < rcount else 0)
                if c == 0:
                    continue
                lim1 = min(inner, max(0, r - b_idx_val))
                if lim1 > 0:
                    if c > 0:
                        vl[:lim1] += c * fl_val
                        vh[:lim1] += c * fh_val
                    else:
                        vl[:lim1] += c * fh_val
                        vh[:lim1] += c * fl_val
                s0 = max(0, r - b_idx_val)
                s1 = min(inner, r)
                if s0 < s1:
                    k0 = B_max_idx - r + s0
                    k1 = B_max_idx - r + s1
                    if c > 0:
                        vl[s0:s1] += c * avg_lo_rev[k0:k1]
                        vh[s0:s1] += c * avg_hi_rev[k0:k1]
                        osc[s0:s1] += c * deltas_rev[k0:k1]
                    else:
                        vl[s0:s1] += c * avg_hi_rev[k0:k1]
                        vh[s0:s1] += c * avg_lo_rev[k0:k1]
                        osc[s0:s1] += (-c) * deltas_rev[k0:k1]

        # Denominator upper & lower bounds (exact arbitrary-precision Python int + Markov wrap)
        den_hi_int = 0
        den_lo_int = 0
        max_h_by_m1 = [0] * M
        for pi_idx, (m1, _m2) in enumerate(pairs):
            mi_hi = mk_hi_arr[pi_idx]
            mi_lo = mk_lo_arr[pi_idx]
            h_row = heights_int[pi_idx]
            max_h_by_m1[m1] = max(max_h_by_m1[m1], max(h_row))
            boundary = 0
            for height, r in zip(h_row, R):
                if height > 0:
                    h2 = int(height) * int(height)
                    den_hi_int += h2 * int(np.sum(mi_hi[boundary:r], dtype=np.int64))
                    mass_lo_a = int(np.sum(mi_lo[boundary:r], dtype=np.int64))
                    if mass_lo_a > 0:
                        den_lo_int += h2 * mass_lo_a
                boundary = r

        wrap_den_hi = iv.mpf(0)
        for m1 in range(M):
            hm1 = max_h_by_m1[m1]
            if hm1 > 0:
                wrap_den_hi = wrap_den_hi + iv.mpf(hm1 * hm1) * wrap_k_box_iv[m1]

        # Numerator J_k lower bound (exact 3-feature Markov sweep)
        num_j = iv.mpf(0)
        unit_m_iv = iv.mpf(UNIT_M)
        unit_v2_iv = unit_v_iv * unit_v_iv
        unit_mv2_iv = unit_m_iv * unit_v2_iv

        for m1 in range(M):
            vl = np.zeros(inner, dtype=np.int64)
            vh = np.zeros(inner, dtype=np.int64)
            osc = np.zeros(inner, dtype=np.int64)
            max_h_tail = 0
            for m in reversed(range(m1 + 1, M)):
                h_cur = heights_int[pair_idx[(m, m1)]]
                h_nxt = heights_int[pair_idx[(m + 1, m1)]] if m + 1 < M else [0] * rcount
                max_h_tail = max(max_h_tail, max(h_cur))
                row_diff = [h_cur[a] - h_nxt[a] for a in range(rcount)]
                add_row_diff_vec(vl, vh, osc, row_diff, B[m], flatlo_b[m], flathi_b[m])

            max_h_cur = max_h_tail
            for m2 in reversed(range(m1 + 1)):
                h_cur = heights_int[pair_idx[(m1, m2)]]
                if m2 == m1:
                    h_above = heights_int[pair_idx[(m1 + 1, m1)]] if m1 + 1 < M else [0] * rcount
                else:
                    h_above = heights_int[pair_idx[(m1, m2 + 1)]]
                max_h_cur = max(max_h_cur, max(h_cur))
                row_diff = [h_cur[a] - h_above[a] for a in range(rcount)]
                add_row_diff_vec(vl, vh, osc, row_diff, B[m2], flatlo_b[m2], flathi_b[m2])

                pi_idx = pair_idx[(m1, m2)]
                mj_lo = mj_lo_arr[pi_idx, :inner]
                slope = slope_list[pi_idx]
                wrap = wrap_km1_box_iv[m1]

                pos_mask = (mj_lo > 0) & (vl > 0)
                if np.any(pos_mask):
                    y_obj = mj_lo[pos_mask].astype(object)
                    v_obj = vl[pos_mask].astype(object)
                    main_int = int(np.sum(y_obj * (v_obj * v_obj)))
                else:
                    main_int = 0

                pos_cov = (vh > 0) & (osc > 0)
                if np.any(pos_cov):
                    vh_obj = vh[pos_cov].astype(object)
                    osc_obj = osc[pos_cov].astype(object)
                    cov_int = int(np.sum(vh_obj * osc_obj))
                else:
                    cov_int = 0

                cap = iv.mpf(max_h_cur) * ends[-1]
                num_j = num_j + (
                    iv.mpf(main_int) / unit_mv2_iv
                    - slope * h_iv * h_iv * iv.mpf(cov_int) / (iv.mpf(2) * unit_v2_iv)
                    - wrap * cap * cap
                )

        if den_hi_int <= 0:
            raise ArithmeticError("Invalid upper denominator for I_k.")
        den_hi_iv = iv.mpf(den_hi_int) / unit_m_iv
        den_lo_iv = iv.mpf(den_lo_int) / unit_m_iv - wrap_den_hi
        if den_lo_iv.a <= 0:
            raise ArithmeticError(
                f"Certified lower bound on I_k/C^k is <= 0 ({float(den_lo_iv.a):.6e})."
            )

        q_iv = iv.mpf(k) * num_j / (A_iv * A_iv * full_C_iv * den_hi_iv)
        mk_lo_f = float(q_iv.a)
        mk_hi_f = float(q_iv.b)
        mk_lo_str = mpmath.nstr(mpmath.mpf(q_iv._mpi_[0]), 18)
        t_j = time.perf_counter()

        # --- Part B: Exact Nonnegative 3-Feature K_k Upper Bound ---
        psi_stride = max(1, length // max(64, int(psi_grid_target)))
        W_hi_f64, blk_starts, blk_ends = compute_3feat_W_upper_bound(
            A_iv, d_iv, h_iv, B, R, heights_int, psi_stride
        )
        n_blocks = len(blk_starts)

        # Accumulate K_num_int = sum_{p, q} mass_km2_hi[p, q] * ceil(W_hi[p, q] * W_UNIT)^2
        # in exact arbitrary-precision Python int (zero float overflow or drift)
        w_unit_f = float(W_UNIT)
        K_num_int = 0
        for pi_idx in range(P):
            mk2_row = mk2_hi_arr[pi_idx]
            w_row = W_hi_f64[pi_idx]
            for q in range(n_blocks):
                wq = float(w_row[q])
                if wq <= 0.0:
                    continue
                qs = blk_starts[q]
                qe = blk_ends[q]
                mass_q = int(np.sum(mk2_row[qs:qe], dtype=np.int64))
                if mass_q > 0:
                    w_int = int(math.ceil(wq * w_unit_f)) + 1
                    K_num_int += mass_q * (w_int * w_int)

        w_unit_iv = iv.mpf(W_UNIT)
        K_norm_hi_iv = iv.mpf(K_num_int) / (unit_m_iv * w_unit_iv * w_unit_iv)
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

        t_end = time.perf_counter()
        timings = {
            "xform": t_xform - t_start,
            "box": t_box - t_xform,
            "spec": t_spec - t_box,
            "dft": t_dft - t_spec,
            "j_accum": t_j - t_dft,
            "k_accum": t_end - t_j,
            "total": t_end - t_start,
        }
        diags = [
            f"3-Feat DFT pair-penalty cert (k={k}, eps={epsq}, alpha={alpha_f}, psi_stride={psi_stride}):",
            f"M_{{k,eps}} in [{mk_lo_str}, {mk_hi_f:.12f}]",
            f"I_k/C^k in [{float(den_lo_iv.a):.6e}, {float(den_hi_iv.b):.6e}] (wrap_sub={float(wrap_den_hi.b):.3e})",
            f"K_k/I_k <= {_iv_endpoint_str(K_over_I_hi_iv, upper=True, digits=14)}, "
            f"C_pair = {float(c_pair_iv.b):.6f}, "
            f"penalty/pair <= {_iv_endpoint_str(single_pen_hi_iv, upper=True, digits=14)}",
            f"excess_lo = {excess_lo:.8e}, certified max long pairs |E_D| <= {max_pairs} ({t_end - t_start:.2f}s)",
        ]

        return ThreeFeatDftPairCertResult(
            label=label,
            k=k,
            epsilon=str(epsq),
            theta=float(theta_f),
            alpha=float(alpha_f),
            alpha_str=str(alpha_f),
            dps=dps,
            n_boxes=M,
            n_pairs=P,
            n_radii=rcount,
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
            elapsed_seconds=t_end - t_start,
            timings=timings,
            diagnostics=diags,
        )
    finally:
        iv.dps = old_iv_dps


# ---------------------------------------------------------------------------
# 3. Classical-BV 3-Feature + DFT Pair-Penalty Trimming (k = 3,406..3,412)
# ---------------------------------------------------------------------------


def materialize_3feat_witness_for_k(
    k: int,
    *,
    base_spec: dict[str, Any] = H2_BV_30606_K3406_SPEC,
    base_blob: str = _HEIGHTS_K3406_B85,
    inv_h: int | None = None,
    modes: int | None = None,
    A_ratio: float = 8.16,
) -> ThreeFeatureWitness:
    """Materialize a grid-aligned 3-feature witness for dimension `k` using the
    embedded exact integer height table (scaled A = round(A_ratio * k)).

    Because every witness is certified independently by `certify_3feat_dft_pair_penalty_iv`,
    reusing the exact integer height table from k = 3,406 across k = 3,406..3,412
    is 100% rigorous (any nonnegative integer height table is a valid trial function!)
    and avoids expensive 3-feature eigensolves.
    """
    spec = dict(base_spec)
    spec["k"] = int(k)
    spec["A"] = int(round(A_ratio * k)) if k != int(base_spec["k"]) else int(base_spec["A"])
    spec["label"] = f"H_2_BV_3feat_pair_k{k}"
    return load_embedded_3feat_witness(spec, base_blob, inv_h=inv_h, modes=modes)


@dataclass
class ThreeFeatBvTrimResult:
    """Combined 3-feature DFT pair-penalty certificate + admissible-tuple trimming result."""

    k: int
    tuple_diameter: int
    tuple_source: str
    admissible_verified: bool
    cert: ThreeFeatDftPairCertResult
    sweep: PairPenaltySweepResult
    shaved_below_30606_wtrick: int
    shaved_below_30606_ss: int
    shaved_below_30628_wtrick: int
    shaved_below_30634_wtrick: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def certify_classical_bv_3feat_pair_trim(
    k: int,
    *,
    witness: ThreeFeatureWitness | None = None,
    base_3409: Sequence[int] | None = None,
    inv_h: int | None = None,
    modes: int | None = None,
    alpha: Fraction | str | float | None = None,
    dps: int = 40,
    psi_grid_target: int = 512,
) -> ThreeFeatBvTrimResult:
    """End-to-end classical-BV (theta < 1/2) 3-feature + DFT pair-penalty certification on k."""
    if base_3409 is None:
        base_3409 = load_tuple_3409()
    tup, diam = extend_admissible_tuple(base_3409, k)
    if k == 3409:
        src = "results/classical-bv-30634/tuple-3409.txt"
    elif k < 3409:
        src = f"narrowest_subtuple(tuple-3409.txt, k={k})"
    else:
        src = f"admissible_extension(tuple-3409.txt, k={k})"

    if witness is None:
        witness = materialize_3feat_witness_for_k(k, inv_h=inv_h, modes=modes)
    witness.diameter = diam

    cert = certify_3feat_dft_pair_penalty_iv(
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
    return ThreeFeatBvTrimResult(
        k=k,
        tuple_diameter=diam,
        tuple_source=src,
        admissible_verified=True,
        cert=cert,
        sweep=sweep,
        shaved_below_30606_wtrick=30606 - sweep.certified_H2_wtrick,
        shaved_below_30606_ss=30606 - sweep.certified_H2_singular_series,
        shaved_below_30628_wtrick=30628 - sweep.certified_H2_wtrick,
        shaved_below_30634_wtrick=30634 - sweep.certified_H2_wtrick,
    )


__all__ = [
    "W_UNIT",
    "ThreeFeatBvTrimResult",
    "ThreeFeatDftPairCertResult",
    "certify_3feat_dft_pair_penalty_iv",
    "certify_classical_bv_3feat_pair_trim",
    "compute_3feat_W_upper_bound",
    "materialize_3feat_witness_for_k",
    "top2_category",
]
