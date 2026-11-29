"""Phase 17 Track 21 (Operation Omega): 4-Feature (M_1, M_2, M_3, S) Order-Statistic Enlarged-Simplex Sieve.

Extends Phase 15's 3-feature (max t_i, 2nd-max t_i, sum t_i) enlarged-simplex sieve
(`src/hl1_harness/h2_3407_pusher.py`) to 4 features:
    (M_1, M_2, M_3, S) = (max_i t_i, 2nd-max_i t_i, 3rd-max_i t_i, sum_i t_i).

Exact Telescoping Measure Decomposition (T = M*(M+1)*(M+2)/6 disjoint categories
C(m_1, m_2, m_3) for 0 <= m_3 <= m_2 <= m_1 < M, requiring j >= 3):
  1. m_1 > m_2 > m_3:
       nu_j(m_1, m_2, m_3) = j*(j-1) * delta_{1,m_1} * delta_{1,m_2} * (mu_{j-2,m_3} - mu_{j-2,m_3-1})
  2. m_1 = m_2 > m_3:
       nu_j(m_1, m_1, m_3) = C(j,2) * delta_{1,m_1}^{*2} * (mu_{j-2,m_3} - mu_{j-2,m_3-1})
  3. m_1 > m_2 = m_3:
       nu_j(m_1, m_2, m_2) = j * delta_{1,m_1} * (mu_{j-1,m_2} - mu_{j-1,m_2-1} - (j-1)*delta_{1,m_2}*mu_{j-2,m_2-1})
  4. m_1 = m_2 = m_3:
       nu_j(m_1, m_1, m_1) = mu_{j,m_1} - mu_{j,m_1-1} - j*delta_{1,m_1}*mu_{j-1,m_1-1} - C(j,2)*delta_{1,m_1}^{*2}*mu_{j-2,m_1-1}

Telescoping Verification:
  Summing nu_j(m_1, m_2, m_3) over 0 <= m_3 <= m_2 recovers the exact 3-feature measure
  nu_j(m_1, m_2) identically for every (m_1, m_2).

Exact 1-Step Markov Closure:
  Adjoining t_k in I_m = (B_{m-1}, B_m] to (t_1, ..., t_{k-1}) in C(m_1, m_2, m_3) lands
  deterministically in top3(m_1, m_2, m_3, m), so the inner coordinate integral V_{(m_1,m_2,m_3)}(s)
  is an exact integer linear combination of the 1D primitives U(min(B_b, (R_a - s)_+)),
  certified 100% rigorously in outward-rounded `mpmath.iv` + Rump/Higham libm-free ball arithmetic.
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
from scipy.sparse.linalg import LinearOperator, eigsh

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
)
from hl1_harness.h2_3407_pusher import (
    UNIT_M,
    UNIT_V,
    ThreeFeatureWitness,
    _cball_mul,
    _cball_scale,
    _snap_grid,
    evaluate_3feat_enlarged_simplex_float64,
)


# ---------------------------------------------------------------------------
# 1. Data Structures & Exact 3-to-4 Feature Embedding
# ---------------------------------------------------------------------------


@dataclass
class FourFeatureWitness:
    """Exact rational specification of a 4-feature (M_1, M_2, M_3, S) witness."""

    k: int
    A: int | str
    offset: int | str
    period: int | str
    fft_size: int
    modes: int
    tilt: str
    epsilon: str
    radii: list[str]
    boxes: list[str]
    heights: list[list[int]]  # shape (M*(M+1)*(M+2)//6, len(radii)) ordered by (m1, m2, m3), 0 <= m3 <= m2 <= m1 < M
    label: str = ""
    m: int = 3
    threshold: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "A": self.A,
            "offset": self.offset,
            "period": self.period,
            "fft_size": self.fft_size,
            "modes": self.modes,
            "tilt": self.tilt,
            "epsilon": self.epsilon,
            "radii": list(self.radii),
            "boxes": list(self.boxes),
            "heights": [list(row) for row in self.heights],
            "label": self.label,
            "m": self.m,
            "threshold": self.threshold,
        }


@dataclass
class FourFeatureCertResult:
    """Outward-rounded `mpmath.iv` certification result for a 4-feature witness."""

    label: str
    m: int
    threshold: float
    k: int
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    certified: bool
    backend: str
    dps: int
    elapsed_seconds: float
    n_boxes: int
    n_triples: int
    n_radii: int
    modes: int
    fft_size: int
    epsilon: str
    timings: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def top3_category(m1: int, m2: int, m3: int, m_new: int) -> tuple[int, int, int]:
    """Exact 1-step Markov transition: top three bin indices of {m1, m2, m3, m_new}."""
    if m_new <= m3:
        return (m1, m2, m3)
    if m_new <= m2:
        return (m1, m2, m_new)
    if m_new <= m1:
        return (m1, m_new, m2)
    return (m_new, m1, m2)


def triples_for_boxes(M: int) -> tuple[list[tuple[int, int, int]], dict[tuple[int, int, int], int]]:
    """Canonical ordering of all T = M*(M+1)*(M+2)//6 triples (m1, m2, m3) with 0 <= m3 <= m2 <= m1 < M."""
    triples = [
        (m1, m2, m3)
        for m1 in range(M)
        for m2 in range(m1 + 1)
        for m3 in range(m2 + 1)
    ]
    return triples, {t: idx for idx, t in enumerate(triples)}


def embed_3feat_witness_to_4feat(w3d: ThreeFeatureWitness) -> FourFeatureWitness:
    """Embed a 3-feature (M_1, M_2, S) witness identically into 4-feature (M_1, M_2, M_3, S) form.

    Sets H_4d[(m1, m2, m3), a] = H_3d[(m1, m2), a] for all 0 <= m3 <= m2 <= m1 < M.
    Because C(m1, m2, m3) partitions C(m1, m2), the trial function is pointwise identical.
    """
    M = len(w3d.boxes)
    pairs = [(m1, m2) for m1 in range(M) for m2 in range(m1 + 1)]
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    heights_4d: list[list[int]] = []
    for m1 in range(M):
        for m2 in range(m1 + 1):
            row3 = w3d.heights[pair_idx[(m1, m2)]]
            for _m3 in range(m2 + 1):
                heights_4d.append([int(v) for v in row3])
    return FourFeatureWitness(
        k=w3d.k,
        A=w3d.A,
        offset=w3d.offset,
        period=w3d.period,
        fft_size=w3d.fft_size,
        modes=w3d.modes,
        tilt=w3d.tilt,
        epsilon=w3d.epsilon,
        radii=list(w3d.radii),
        boxes=list(w3d.boxes),
        heights=heights_4d,
        label=f"{w3d.label}_embedded_4feat",
        m=w3d.m,
        threshold=w3d.threshold,
    )


def _parse_4feat_witness_grid(
    data: dict[str, Any],
) -> tuple[
    int,
    Fraction,
    Fraction,
    Fraction,
    int,
    int,
    Fraction,
    Fraction,
    Fraction,
    list[int],
    list[int],
    int,
    list[list[int]],
]:
    k = int(data["k"])
    Aq = Fraction(data["A"])
    dq = Fraction(data["offset"])
    Lq = Fraction(data["period"])
    size = int(data["fft_size"])
    modes = int(data["modes"])
    tiltq = Fraction(data["tilt"])
    epsq = Fraction(data["epsilon"])

    if not (k >= 6 and Aq > 0 and dq >= 0 and Lq >= 3 and size > 2 * modes and modes > 0):
        raise ValueError("Invalid transform parameters (require k >= 6 for 4-feature tails)")
    if not tiltq > 0:
        raise ValueError("Positive tilt required for the wrap bound")
    if not 0 <= epsq < 1:
        raise ValueError("Invalid enlargement epsilon")

    hq = Lq / size

    def _indices(values: Sequence[Any]) -> list[int]:
        vals = [Fraction(v) / hq for v in values]
        if not all(v.denominator == 1 and v > 0 for v in vals):
            raise ValueError("Misaligned grid")
        return [int(v) for v in vals]

    R = _indices(data["radii"])
    B = _indices(data["boxes"])
    inner = _indices([1 - epsq])[0]

    if (
        sorted(set(R)) != R
        or sorted(set(B)) != B
        or R[-1] * hq > 1 + epsq
        or B[-1] > R[-1]
        or inner > R[-1]
        or R[-1] >= size
    ):
        raise ValueError("Invalid support")

    M = len(B)
    T = M * (M + 1) * (M + 2) // 6
    H = data["heights"]
    if len(H) != T or any(
        len(row) != len(R) or any(type(x) is not int or x < 0 for x in row) for row in H
    ):
        raise ValueError(f"Invalid 4-feature heights: expected ({T}, {len(R)}) nonnegative ints")

    return k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H


# ---------------------------------------------------------------------------
# 2. Exact Float64 4-Feature Evaluator & Matrix-Free Eigensolver
# ---------------------------------------------------------------------------


def _compute_4feat_measures_float64(
    k: int,
    A: float,
    b_arr: np.ndarray,
    r_arr: np.ndarray,
    *,
    offset: float,
    period: float,
    fft_size: int,
    modes: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact float64 periodized cell masses (dm_k, dm_j) for all T 4-feature categories."""
    M = len(b_arr)
    nfft = int(fft_size)
    dx = period / nfft
    a_param = offset / A

    s_breaks = np.r_[0.0, np.log1p(A * b_arr)]
    x_gl, w_gl = np.polynomial.legendre.leggauss(16)
    omega = 2.0 * np.pi * np.arange(1, modes + 1) / period

    dC = np.zeros(M, dtype=np.float64)
    dI_m1 = np.zeros((M, modes), dtype=np.complex128)
    for bi in range(M):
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
        base = (np.exp(-s_nodes) + 2.0 * a_param + a_param * a_param * es) * s_wts / A
        dC[bi] = float(np.sum(base))
        wt = omega[:, None] * t_nodes[None, :]
        dI_m1[bi] = (-2.0 * np.sin(0.5 * wt) ** 2 + 1j * np.sin(wt)) @ base

    C_vals = np.cumsum(dC)
    full_C = C_vals[-1]
    tail_C = np.r_[np.cumsum(dC[::-1])[::-1][1:], 0.0]
    I_m1 = np.cumsum(dI_m1, axis=0)
    phi_m1_all = I_m1 / C_vals[:, None]
    d1_0 = dC / full_C
    d1_f = (dC[:, None] + dI_m1) / full_C

    n_idx = np.arange(1, modes + 1)
    z = 2j * np.pi * n_idx / period
    kernel = -np.expm1(-z * dx) / (z * period)
    length = int(round(r_arr[-1] / dx))

    p3_0 = np.zeros(M)
    p2_0 = np.zeros(M)
    p1_0 = np.zeros(M)
    p0_0 = np.zeros(M)
    p3_f = np.zeros((M, modes), dtype=np.complex128)
    p2_f = np.zeros((M, modes), dtype=np.complex128)
    p1_f = np.zeros((M, modes), dtype=np.complex128)
    p0_f = np.zeros((M, modes), dtype=np.complex128)

    for bi in range(M):
        log_ratio = math.log1p(-tail_C[bi] / full_C)
        ratio = math.exp(log_ratio)
        pm1 = phi_m1_all[bi]
        re_p, im_p = pm1.real, pm1.imag
        log_phi = 0.5 * np.log1p(2.0 * re_p + re_p * re_p + im_p * im_p) + 1j * np.arctan2(
            im_p, 1.0 + re_p
        )
        log_pr = log_phi + log_ratio
        p3_0[bi] = math.exp((k - 3) * log_ratio)
        p2_0[bi] = math.exp((k - 2) * log_ratio)
        p1_0[bi] = math.exp((k - 1) * log_ratio)
        p0_0[bi] = math.exp(k * log_ratio)
        p3_f[bi] = np.exp((k - 3) * log_pr)
        p2_f[bi] = p3_f[bi] * (1.0 + pm1) * ratio
        p1_f[bi] = p2_f[bi] * (1.0 + pm1) * ratio
        p0_f[bi] = p1_f[bi] * (1.0 + pm1) * ratio

    def irfft_mass(dc: float, freq: np.ndarray) -> np.ndarray:
        spec = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec[0] = dc / nfft
        spec[1 : modes + 1] = freq * kernel
        return nfft * np.fft.irfft(np.conj(spec), n=nfft)[:length]

    triples, _ = triples_for_boxes(M)
    T = len(triples)
    dm_j = np.zeros((T, length), dtype=np.float64)
    dm_k = np.zeros((T, length), dtype=np.float64)

    c_j2 = float((k - 1) * (k - 2))
    c_k2 = float(k * (k - 1))
    c_j2_half = 0.5 * c_j2
    c_k2_half = 0.5 * c_k2

    for t_idx, (m1, m2, m3) in enumerate(triples):
        if m1 > m2 > m3:
            dp3_0 = p3_0[m3] - (p3_0[m3 - 1] if m3 > 0 else 0.0)
            dp2_0 = p2_0[m3] - (p2_0[m3 - 1] if m3 > 0 else 0.0)
            dp3_f = p3_f[m3] - (p3_f[m3 - 1] if m3 > 0 else 0.0)
            dp2_f = p2_f[m3] - (p2_f[m3 - 1] if m3 > 0 else 0.0)
            dc_j = c_j2 * d1_0[m1] * d1_0[m2] * dp3_0
            dc_k = c_k2 * d1_0[m1] * d1_0[m2] * dp2_0
            fj = c_j2 * d1_f[m1] * d1_f[m2] * dp3_f
            fk = c_k2 * d1_f[m1] * d1_f[m2] * dp2_f
        elif m1 == m2 > m3:
            dp3_0 = p3_0[m3] - (p3_0[m3 - 1] if m3 > 0 else 0.0)
            dp2_0 = p2_0[m3] - (p2_0[m3 - 1] if m3 > 0 else 0.0)
            dp3_f = p3_f[m3] - (p3_f[m3 - 1] if m3 > 0 else 0.0)
            dp2_f = p2_f[m3] - (p2_f[m3 - 1] if m3 > 0 else 0.0)
            d1_sq_0 = d1_0[m1] * d1_0[m1]
            d1_sq_f = d1_f[m1] * d1_f[m1]
            dc_j = c_j2_half * d1_sq_0 * dp3_0
            dc_k = c_k2_half * d1_sq_0 * dp2_0
            fj = c_j2_half * d1_sq_f * dp3_f
            fk = c_k2_half * d1_sq_f * dp2_f
        elif m1 > m2 == m3:
            if m2 == 0:
                inner_j0, inner_k0 = p2_0[0], p1_0[0]
                inner_jf, inner_kf = p2_f[0], p1_f[0]
            else:
                inner_j0 = (p2_0[m2] - p2_0[m2 - 1]) - (k - 2) * d1_0[m2] * p3_0[m2 - 1]
                inner_k0 = (p1_0[m2] - p1_0[m2 - 1]) - (k - 1) * d1_0[m2] * p2_0[m2 - 1]
                inner_jf = (p2_f[m2] - p2_f[m2 - 1]) - (k - 2) * d1_f[m2] * p3_f[m2 - 1]
                inner_kf = (p1_f[m2] - p1_f[m2 - 1]) - (k - 1) * d1_f[m2] * p2_f[m2 - 1]
            dc_j = (k - 1) * d1_0[m1] * inner_j0
            dc_k = k * d1_0[m1] * inner_k0
            fj = (k - 1) * d1_f[m1] * inner_jf
            fk = k * d1_f[m1] * inner_kf
        else:
            # m1 == m2 == m3
            if m1 == 0:
                dc_j, dc_k = p1_0[0], p0_0[0]
                fj, fk = p1_f[0], p0_f[0]
            else:
                d1_sq_0 = d1_0[m1] * d1_0[m1]
                d1_sq_f = d1_f[m1] * d1_f[m1]
                dc_j = (
                    (p1_0[m1] - p1_0[m1 - 1])
                    - (k - 1) * d1_0[m1] * p2_0[m1 - 1]
                    - c_j2_half * d1_sq_0 * p3_0[m1 - 1]
                )
                dc_k = (
                    (p0_0[m1] - p0_0[m1 - 1])
                    - k * d1_0[m1] * p1_0[m1 - 1]
                    - c_k2_half * d1_sq_0 * p2_0[m1 - 1]
                )
                fj = (
                    (p1_f[m1] - p1_f[m1 - 1])
                    - (k - 1) * d1_f[m1] * p2_f[m1 - 1]
                    - c_j2_half * d1_sq_f * p3_f[m1 - 1]
                )
                fk = (
                    (p0_f[m1] - p0_f[m1 - 1])
                    - k * d1_f[m1] * p1_f[m1 - 1]
                    - c_k2_half * d1_sq_f * p2_f[m1 - 1]
                )
        dm_j[t_idx] = np.maximum(0.0, irfft_mass(dc_j, fj))
        dm_k[t_idx] = np.maximum(0.0, irfft_mass(dc_k, fk))

    s_mid = (np.arange(length) + 0.5) * dx
    return full_C, s_mid, dm_j, dm_k


def evaluate_4feat_quotient_float64(
    k: int,
    A: float,
    boxes: Sequence[float],
    eps: float,
    radii: Sequence[float],
    heights_4d: np.ndarray,
    *,
    offset: float = 7.0,
    period: float = 16.0,
    fft_size: int = 16 * 2048,
    modes: int = 512,
) -> float:
    """Evaluate exact float64 4-feature quotient M_{k,eps}(F) for a given height table."""
    b_arr = np.asarray(boxes, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    M = len(b_arr)
    rcount = len(r_arr)
    dx = period / fft_size
    triples, triple_idx = triples_for_boxes(M)
    T = len(triples)

    full_C, s_mid, dm_j, dm_k = _compute_4feat_measures_float64(
        k, A, b_arr, r_arr, offset=offset, period=period, fft_size=fft_size, modes=modes
    )
    inside = s_mid < (1.0 - eps)
    s_in = s_mid[inside]
    n_in = len(s_in)

    def U_fn(x: np.ndarray) -> np.ndarray:
        return (np.log1p(A * x) + offset * x) / A

    R_prev = np.r_[0.0, r_arr[:-1]]
    G_cum = np.zeros((M, rcount, n_in), dtype=np.float64)
    for m in range(M):
        hi = np.clip(r_arr[:, None] - s_in[None, :], 0.0, b_arr[m])
        lo = np.clip(R_prev[:, None] - s_in[None, :], 0.0, b_arr[m])
        G_cum[m] = U_fn(hi) - U_fn(lo)
    G_bin = np.empty_like(G_cum)
    G_bin[0] = G_cum[0]
    G_bin[1:] = G_cum[1:] - G_cum[:-1]

    r_idx = np.round(r_arr / dx).astype(int)
    H = np.asarray(heights_4d, dtype=np.float64)

    # Denominator
    den = 0.0
    for t_idx in range(T):
        cdf = np.r_[0.0, np.cumsum(dm_k[t_idx])]
        masses = np.diff(cdf[r_idx], prepend=0.0)
        den += float(np.sum((H[t_idx] ** 2) * masses))

    # Numerator: V_t(s) = sum_m H[top3(t, m)] @ G_bin[m]
    # Precompute A_mat[t, m, :] = H[t] @ G_bin[m] for each t? Even faster:
    # For each m, compute HG[m] = H @ G_bin[m] of shape (T, n_in), then gather!
    num = 0.0
    V_all = np.zeros((T, n_in), dtype=np.float64)
    for m in range(M):
        HG_m = H @ G_bin[m]  # shape (T, n_in)
        dst_idx = np.array([triple_idx[top3_category(m1, m2, m3, m)] for (m1, m2, m3) in triples])
        V_all += HG_m[dst_idx]
    num = float(np.sum((V_all * V_all) * dm_j[:, inside]))
    return (k / full_C) * (num / den)


def evaluate_4feat_enlarged_simplex_float64(
    k: int,
    A: float,
    boxes: Sequence[float],
    eps: float,
    radii: Sequence[float],
    *,
    offset: float = 7.0,
    period: float = 16.0,
    fft_size: int = 16 * 2048,
    modes: int = 512,
    active_tol: float = 1e-7,
) -> tuple[float, np.ndarray]:
    """Matrix-free float64 4-feature (M_1, M_2, M_3, S) enlarged-simplex eigensolver.

    Returns `(quotient, heights_norm)` where `heights_norm` has shape
    `(M*(M+1)*(M+2)//6, len(radii))` normalized to `[0, 1]`.
    """
    b_arr = np.asarray(boxes, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    M = len(b_arr)
    rcount = len(r_arr)
    dx = period / fft_size
    triples, triple_idx = triples_for_boxes(M)
    T = len(triples)

    full_C, s_mid, dm_j, dm_k = _compute_4feat_measures_float64(
        k, A, b_arr, r_arr, offset=offset, period=period, fft_size=fft_size, modes=modes
    )
    inside = s_mid < (1.0 - eps)
    s_in = s_mid[inside]
    n_in = len(s_in)
    dm_j_in = dm_j[:, inside]

    def U_fn(x: np.ndarray) -> np.ndarray:
        return (np.log1p(A * x) + offset * x) / A

    R_prev = np.r_[0.0, r_arr[:-1]]
    G_cum = np.zeros((M, rcount, n_in), dtype=np.float64)
    for m in range(M):
        hi = np.clip(r_arr[:, None] - s_in[None, :], 0.0, b_arr[m])
        lo = np.clip(R_prev[:, None] - s_in[None, :], 0.0, b_arr[m])
        G_cum[m] = U_fn(hi) - U_fn(lo)
    G_bin = np.empty_like(G_cum)
    G_bin[0] = G_cum[0]
    G_bin[1:] = G_cum[1:] - G_cum[:-1]

    r_idx = np.round(r_arr / dx).astype(int)
    imass = np.zeros((T, rcount), dtype=np.float64)
    for t_idx in range(T):
        cdf = np.r_[0.0, np.cumsum(dm_k[t_idx])]
        imass[t_idx] = np.diff(cdf[r_idx], prepend=0.0)

    imass_flat = imass.ravel()
    active = imass_flat > float(np.max(imass_flat)) * active_tol
    n_act = int(np.sum(active))
    if n_act == 0:
        return 0.0, np.zeros((T, rcount), dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(imass_flat[active])

    # Precompute transition tables dst_by_m[m][t_src] = t_dst
    dst_by_m = [
        np.array([triple_idx[top3_category(m1, m2, m3, m)] for (m1, m2, m3) in triples], dtype=np.int64)
        for m in range(M)
    ]
    pref = k / full_C

    def matvec(x_act: np.ndarray) -> np.ndarray:
        h_full = np.zeros(T * rcount, dtype=np.float64)
        h_full[active] = x_act * inv_sqrt
        H = h_full.reshape((T, rcount))

        # Forward: V[t_src, :] = sum_m (H @ G_bin[m])[dst_by_m[m][t_src], :]
        V = np.zeros((T, n_in), dtype=np.float64)
        for m in range(M):
            HG_m = H @ G_bin[m]
            V += HG_m[dst_by_m[m]]

        W = (pref * dm_j_in) * V  # shape (T, n_in)

        # Adjoint: out_H[t_dst, :] += (sum_{t_src: dst==t_dst} W[t_src, :]) @ G_bin[m].T
        out_H = np.zeros((T, rcount), dtype=np.float64)
        for m in range(M):
            W_dst = np.zeros((T, n_in), dtype=np.float64)
            np.add.at(W_dst, dst_by_m[m], W)
            out_H += W_dst @ G_bin[m].T

        return out_H.ravel()[active] * inv_sqrt

    op = LinearOperator((n_act, n_act), matvec=matvec, dtype=np.float64)
    vals, vecs = eigsh(op, k=1, which="LA", tol=1e-9, maxiter=200)
    q = float(vals[0])
    h_opt = np.zeros(T * rcount, dtype=np.float64)
    h_opt[active] = vecs[:, 0] * inv_sqrt
    if h_opt.sum() < 0:
        h_opt = -h_opt
    h_opt = np.maximum(0.0, h_opt)
    max_h = float(np.max(h_opt))
    if max_h <= 0.0:
        return 0.0, np.zeros((T, rcount), dtype=np.float64)
    return q, (h_opt / max_h).reshape((T, rcount))


# ---------------------------------------------------------------------------
# 3. 100% Rigorous Outward-Rounded mpmath.iv 4-Feature Certifier
# ---------------------------------------------------------------------------


def certify_4feat_enlarged_simplex(
    witness: FourFeatureWitness | dict[str, Any],
    *,
    threshold: float | None = None,
    dps: int = 40,
) -> FourFeatureCertResult:
    """100% rigorous outward-rounded `mpmath.iv` + Rump/Higham libm-free certifier for
    4-feature (M_1, M_2, M_3, S) enlarged-simplex witnesses.
    """
    t_start = time.perf_counter()
    if isinstance(witness, FourFeatureWitness):
        data = witness.to_dict()
        label = witness.label or f"H_{witness.m - 1}_4feat"
        m_val = witness.m
        eff_thr = float(threshold) if threshold is not None else float(witness.threshold)
    else:
        data = dict(witness)
        m_val = int(data.get("m", 3))
        label = str(data.get("label", f"H_{m_val - 1}_4feat"))
        eff_thr = float(threshold) if threshold is not None else float(data.get("threshold", 4 * (m_val - 1)))

    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, heights_int = (
        _parse_4feat_witness_grid(data)
    )
    M = len(B)
    rcount = len(R)
    triples, triple_idx = triples_for_boxes(M)
    T = len(triples)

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

        ker_rm = np.empty(modes, dtype=np.float64)
        ker_rr = np.empty(modes, dtype=np.float64)
        ker_im = np.empty(modes, dtype=np.float64)
        ker_ir = np.empty(modes, dtype=np.float64)
        for n in range(1, modes + 1):
            z_iv = iv.mpc(0, iv.mpf(2) * pi_iv * iv.mpf(n) / L_iv)
            kn = (iv.mpf(1) - iv.exp(-z_iv * h_iv)) / (z_iv * L_iv)
            ker_rm[n - 1], ker_rr[n - 1] = _iv_to_ball64(kn.real)
            ker_im[n - 1], ker_ir[n - 1] = _iv_to_ball64(kn.imag)

        dr_iv: list[Any] = []
        p3_0_iv: list[Any] = []
        p2_0_iv: list[Any] = []
        p1_0_iv: list[Any] = []
        p0_0_iv: list[Any] = []
        tail_km3_iv: list[Any] = []
        stail_km3_iv: list[Any] = []
        tail_km2_iv: list[Any] = []
        stail_km2_iv: list[Any] = []
        tail_km1_iv: list[Any] = []
        stail_km1_iv: list[Any] = []
        tail_k_iv: list[Any] = []
        wrap_box_iv: list[Any] = []

        # High-precision mpmath.iv box building blocks (zero catastrophic cancellation)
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
        # Inner Case 3 terms: (mu_{j-1,m2} - mu_{j-1,m2-1}) - (j-1)*d1_{m2}*mu_{j-2,m2-1}
        in3j_rm = np.empty((M, modes), dtype=np.float64)
        in3j_rr = np.empty((M, modes), dtype=np.float64)
        in3j_im = np.empty((M, modes), dtype=np.float64)
        in3j_ir = np.empty((M, modes), dtype=np.float64)
        in3k_rm = np.empty((M, modes), dtype=np.float64)
        in3k_rr = np.empty((M, modes), dtype=np.float64)
        in3k_im = np.empty((M, modes), dtype=np.float64)
        in3k_ir = np.empty((M, modes), dtype=np.float64)
        # Case 4 terms: mu_{j,m1} - mu_{j,m1-1} - j*d1*mu_{j-1,m1-1} - C(j,2)*d1^2*mu_{j-2,m1-1}
        c4j_rm = np.empty((M, modes), dtype=np.float64)
        c4j_rr = np.empty((M, modes), dtype=np.float64)
        c4j_im = np.empty((M, modes), dtype=np.float64)
        c4j_ir = np.empty((M, modes), dtype=np.float64)
        c4k_rm = np.empty((M, modes), dtype=np.float64)
        c4k_rr = np.empty((M, modes), dtype=np.float64)
        c4k_im = np.empty((M, modes), dtype=np.float64)
        c4k_ir = np.empty((M, modes), dtype=np.float64)

        prev_pr_iv: list[Any] | None = None
        prev_pk3_iv: list[Any] | None = None
        prev_pk2_iv: list[Any] | None = None
        prev_pk1_iv: list[Any] | None = None
        prev_pk0_iv: list[Any] | None = None

        k_iv = iv.mpf(k)
        km1_iv = iv.mpf(k - 1)
        km2_iv = iv.mpf(k - 2)
        cj2_iv = km1_iv * km2_iv
        ck2_iv = k_iv * km1_iv
        cj2_half_iv = cj2_iv / iv.mpf(2)
        ck2_half_iv = ck2_iv / iv.mpf(2)
        exp_m_tilt_L = iv.exp(-tilt_iv * L_iv)

        for bi, b_iv in enumerate(B_vals_iv):
            cb_iv = C_vals_iv[bi]
            if bi == M - 1:
                r_iv = iv.mpf(1)
            else:
                r_iv = iv.mpf(1) - _iv_C_diff(A_iv, d_iv, b_iv, B_vals_iv[-1]) / full_C_iv

            if bi == 0:
                dr = cb_iv / full_C_iv
            else:
                dr = _iv_C_diff(A_iv, d_iv, B_vals_iv[bi - 1], b_iv) / full_C_iv
            dr_iv.append(dr)

            p3_0 = r_iv ** (k - 3)
            p2_0 = p3_0 * r_iv
            p1_0 = p2_0 * r_iv
            p0_0 = p1_0 * r_iv
            p3_0_iv.append(p3_0)
            p2_0_iv.append(p2_0)
            p1_0_iv.append(p1_0)
            p0_0_iv.append(p0_0)

            pm1_box = phi_m1_all[bi]
            cur_pr, cur_p3, cur_p2, cur_p1, cur_p0 = [], [], [], [], []
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + pm1_box[n_i]
                pr = phi_iv * r_iv
                pw3 = pr ** (k - 3)
                pw2 = pw3 * pr
                pw1 = pw2 * pr
                pw0 = pw1 * pr
                cur_pr.append(pr)
                cur_p3.append(pw3)
                cur_p2.append(pw2)
                cur_p1.append(pw1)
                cur_p0.append(pw0)

                if bi == 0:
                    d1v = pr
                    dp3v = pw3
                    dp2v = pw2
                    i3jv = pw2
                    i3kv = pw1
                    v4jv = pw1
                    v4kv = pw0
                else:
                    assert prev_pr_iv is not None and prev_pk3_iv is not None
                    assert prev_pk2_iv is not None and prev_pk1_iv is not None
                    assert prev_pk0_iv is not None
                    d1v = pr - prev_pr_iv[n_i]
                    d1_sq = d1v * d1v
                    dp3v = pw3 - prev_pk3_iv[n_i]
                    dp2v = pw2 - prev_pk2_iv[n_i]
                    i3jv = dp2v - km2_iv * d1v * prev_pk3_iv[n_i]
                    i3kv = (pw1 - prev_pk1_iv[n_i]) - km1_iv * d1v * prev_pk2_iv[n_i]
                    v4jv = (
                        (pw1 - prev_pk1_iv[n_i])
                        - km1_iv * d1v * prev_pk2_iv[n_i]
                        - cj2_half_iv * d1_sq * prev_pk3_iv[n_i]
                    )
                    v4kv = (
                        (pw0 - prev_pk0_iv[n_i])
                        - k_iv * d1v * prev_pk1_iv[n_i]
                        - ck2_half_iv * d1_sq * prev_pk2_iv[n_i]
                    )

                d1_rm[bi, n_i], d1_rr[bi, n_i] = _iv_to_ball64(d1v.real)
                d1_im[bi, n_i], d1_ir[bi, n_i] = _iv_to_ball64(d1v.imag)
                dp3_rm[bi, n_i], dp3_rr[bi, n_i] = _iv_to_ball64(dp3v.real)
                dp3_im[bi, n_i], dp3_ir[bi, n_i] = _iv_to_ball64(dp3v.imag)
                dp2_rm[bi, n_i], dp2_rr[bi, n_i] = _iv_to_ball64(dp2v.real)
                dp2_im[bi, n_i], dp2_ir[bi, n_i] = _iv_to_ball64(dp2v.imag)
                in3j_rm[bi, n_i], in3j_rr[bi, n_i] = _iv_to_ball64(i3jv.real)
                in3j_im[bi, n_i], in3j_ir[bi, n_i] = _iv_to_ball64(i3jv.imag)
                in3k_rm[bi, n_i], in3k_rr[bi, n_i] = _iv_to_ball64(i3kv.real)
                in3k_im[bi, n_i], in3k_ir[bi, n_i] = _iv_to_ball64(i3kv.imag)
                c4j_rm[bi, n_i], c4j_rr[bi, n_i] = _iv_to_ball64(v4jv.real)
                c4j_im[bi, n_i], c4j_ir[bi, n_i] = _iv_to_ball64(v4jv.imag)
                c4k_rm[bi, n_i], c4k_rr[bi, n_i] = _iv_to_ball64(v4kv.real)
                c4k_im[bi, n_i], c4k_ir[bi, n_i] = _iv_to_ball64(v4kv.imag)

            prev_pr_iv, prev_pk3_iv, prev_pk2_iv, prev_pk1_iv, prev_pk0_iv = (
                cur_pr, cur_p3, cur_p2, cur_p1, cur_p0
            )

            t3, s3 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 3, modes)
            t2, s2 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 2, modes)
            t1, s1 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 1, modes)
            t0, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k, modes)
            tail_km3_iv.append(p3_0 * t3)
            stail_km3_iv.append(p3_0 * s3)
            tail_km2_iv.append(p2_0 * t2)
            stail_km2_iv.append(p2_0 * s2)
            tail_km1_iv.append(p1_0 * t1)
            stail_km1_iv.append(p1_0 * s1)
            tail_k_iv.append(p0_0 * t0)

            phi_tilt = iv.mpf(1) + phi_tilt_m1_all[bi]
            wrap_iv = ((r_iv * phi_tilt) ** (k - 1)) * exp_m_tilt_L
            wrap_box_iv.append(iv.mpf(wrap_iv.b))

        t_box = time.perf_counter()

        # Assemble 2*T spectral columns: [0..T-1]=nu_{k-1}, [T..2T-1]=nu_k
        n_cols = 2 * T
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

        for t_idx, (m1, m2, m3) in enumerate(triples):
            if m1 > m2 > m3:
                dr1, dr2 = dr_iv[m1], dr_iv[m2]
                dp3_0 = p3_0_iv[m3] - (p3_0_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                dp2_0 = p2_0_iv[m3] - (p2_0_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                dc_j = cj2_iv * dr1 * dr2 * dp3_0
                dc_k = ck2_iv * dr1 * dr2 * dp2_0

                d12_rm, d12_rr, d12_im, d12_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    d1_rm[m2], d1_rr[m2], d1_im[m2], d1_ir[m2],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_mul(
                    d12_rm, d12_rr, d12_im, d12_ir,
                    dp3_rm[m3], dp3_rr[m3], dp3_im[m3], dp3_ir[m3],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_scale(
                    vj_rm, vj_rr, vj_im, vj_ir, float((k - 1) * (k - 2))
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_mul(
                    d12_rm, d12_rr, d12_im, d12_ir,
                    dp2_rm[m3], dp2_rr[m3], dp2_im[m3], dp2_ir[m3],
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_scale(
                    vk_rm, vk_rr, vk_im, vk_ir, float(k * (k - 1))
                )

                t3_sum = tail_km3_iv[m3] + (tail_km3_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                s3_sum = stail_km3_iv[m3] + (stail_km3_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                t2_sum = tail_km2_iv[m3] + (tail_km2_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                err_j = two_over_pi * cj2_iv * dr1 * dr2 * t3_sum
                err_k = two_over_pi * ck2_iv * dr1 * dr2 * t2_sum
                stail_term = cj2_iv * dr1 * dr2 * s3_sum
            elif m1 == m2 > m3:
                dr1 = dr_iv[m1]
                dr1_sq = dr1 * dr1
                dp3_0 = p3_0_iv[m3] - (p3_0_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                dp2_0 = p2_0_iv[m3] - (p2_0_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                dc_j = cj2_half_iv * dr1_sq * dp3_0
                dc_k = ck2_half_iv * dr1_sq * dp2_0

                d12_rm, d12_rr, d12_im, d12_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_mul(
                    d12_rm, d12_rr, d12_im, d12_ir,
                    dp3_rm[m3], dp3_rr[m3], dp3_im[m3], dp3_ir[m3],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_scale(
                    vj_rm, vj_rr, vj_im, vj_ir, 0.5 * float((k - 1) * (k - 2))
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_mul(
                    d12_rm, d12_rr, d12_im, d12_ir,
                    dp2_rm[m3], dp2_rr[m3], dp2_im[m3], dp2_ir[m3],
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_scale(
                    vk_rm, vk_rr, vk_im, vk_ir, 0.5 * float(k * (k - 1))
                )

                t3_sum = tail_km3_iv[m3] + (tail_km3_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                s3_sum = stail_km3_iv[m3] + (stail_km3_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                t2_sum = tail_km2_iv[m3] + (tail_km2_iv[m3 - 1] if m3 > 0 else iv.mpf(0))
                err_j = two_over_pi * cj2_half_iv * dr1_sq * t3_sum
                err_k = two_over_pi * ck2_half_iv * dr1_sq * t2_sum
                stail_term = cj2_half_iv * dr1_sq * s3_sum
            elif m1 > m2 == m3:
                dr1, dr2 = dr_iv[m1], dr_iv[m2]
                if m2 == 0:
                    in_j0 = p2_0_iv[0]
                    in_k0 = p1_0_iv[0]
                    err_j = two_over_pi * km1_iv * dr1 * tail_km2_iv[0]
                    err_k = two_over_pi * k_iv * dr1 * tail_km1_iv[0]
                    stail_term = km1_iv * dr1 * stail_km2_iv[0]
                else:
                    in_j0 = (p2_0_iv[m2] - p2_0_iv[m2 - 1]) - km2_iv * dr2 * p3_0_iv[m2 - 1]
                    in_k0 = (p1_0_iv[m2] - p1_0_iv[m2 - 1]) - km1_iv * dr2 * p2_0_iv[m2 - 1]
                    err_j = two_over_pi * km1_iv * dr1 * (
                        tail_km2_iv[m2] + tail_km2_iv[m2 - 1] + km2_iv * dr2 * tail_km3_iv[m2 - 1]
                    )
                    err_k = two_over_pi * k_iv * dr1 * (
                        tail_km1_iv[m2] + tail_km1_iv[m2 - 1] + km1_iv * dr2 * tail_km2_iv[m2 - 1]
                    )
                    stail_term = km1_iv * dr1 * (
                        stail_km2_iv[m2] + stail_km2_iv[m2 - 1] + km2_iv * dr2 * stail_km3_iv[m2 - 1]
                    )
                dc_j = km1_iv * dr1 * in_j0
                dc_k = k_iv * dr1 * in_k0

                vj_rm, vj_rr, vj_im, vj_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    in3j_rm[m2], in3j_rr[m2], in3j_im[m2], in3j_ir[m2],
                )
                vj_rm, vj_rr, vj_im, vj_ir = _cball_scale(
                    vj_rm, vj_rr, vj_im, vj_ir, float(k - 1)
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_mul(
                    d1_rm[m1], d1_rr[m1], d1_im[m1], d1_ir[m1],
                    in3k_rm[m2], in3k_rr[m2], in3k_im[m2], in3k_ir[m2],
                )
                vk_rm, vk_rr, vk_im, vk_ir = _cball_scale(
                    vk_rm, vk_rr, vk_im, vk_ir, float(k)
                )
            else:
                # m1 == m2 == m3
                if m1 == 0:
                    dc_j = p1_0_iv[0]
                    dc_k = p0_0_iv[0]
                    err_j = two_over_pi * tail_km1_iv[0]
                    err_k = two_over_pi * tail_k_iv[0]
                    stail_term = stail_km1_iv[0]
                else:
                    dr1 = dr_iv[m1]
                    dr1_sq = dr1 * dr1
                    dc_j = (
                        (p1_0_iv[m1] - p1_0_iv[m1 - 1])
                        - km1_iv * dr1 * p2_0_iv[m1 - 1]
                        - cj2_half_iv * dr1_sq * p3_0_iv[m1 - 1]
                    )
                    dc_k = (
                        (p0_0_iv[m1] - p0_0_iv[m1 - 1])
                        - k_iv * dr1 * p1_0_iv[m1 - 1]
                        - ck2_half_iv * dr1_sq * p2_0_iv[m1 - 1]
                    )
                    err_j = two_over_pi * (
                        tail_km1_iv[m1]
                        + tail_km1_iv[m1 - 1]
                        + km1_iv * dr1 * tail_km2_iv[m1 - 1]
                        + cj2_half_iv * dr1_sq * tail_km3_iv[m1 - 1]
                    )
                    err_k = two_over_pi * (
                        tail_k_iv[m1]
                        + tail_k_iv[m1 - 1]
                        + k_iv * dr1 * tail_km1_iv[m1 - 1]
                        + ck2_half_iv * dr1_sq * tail_km2_iv[m1 - 1]
                    )
                    stail_term = (
                        stail_km1_iv[m1]
                        + stail_km1_iv[m1 - 1]
                        + km1_iv * dr1 * stail_km2_iv[m1 - 1]
                        + cj2_half_iv * dr1_sq * stail_km3_iv[m1 - 1]
                    )
                vj_rm, vj_rr, vj_im, vj_ir = c4j_rm[m1], c4j_rr[m1], c4j_im[m1], c4j_ir[m1]
                vk_rm, vk_rr, vk_im, vk_ir = c4k_rm[m1], c4k_rr[m1], c4k_im[m1], c4k_ir[m1]

            a_up = (np.abs(vj_rm) + vj_rr) * (1.0 + 4.0 * _U64)
            b_up = (np.abs(vj_im) + vj_ir) * (1.0 + 4.0 * _U64)
            abs_vj_up = np.sqrt(a_up * a_up + b_up * b_up) * (1.0 + 8.0 * _U64) + _ETA64
            slope_sum_up = float(np.sum(n_weights * abs_vj_up)) * (1.0 + (modes + 4) * _U64)
            slope = slope_pref * (iv.mpf(slope_sum_up) + stail_term)
            slope_list.append(iv.mpf(slope.b))

            fj_rm, fj_rr, fj_im, fj_ir = _cball_mul(
                vj_rm, vj_rr, vj_im, vj_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fj_rm, fj_rr, fj_im, fj_ir = _cball_scale(fj_rm, fj_rr, fj_im, fj_ir, 2.0)
            fk_rm, fk_rr, fk_im, fk_ir = _cball_mul(
                vk_rm, vk_rr, vk_im, vk_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fk_rm, fk_rr, fk_im, fk_ir = _cball_scale(fk_rm, fk_rr, fk_im, fk_ir, 2.0)

            re_m[:, t_idx], re_r[:, t_idx] = fj_rm, fj_rr
            im_m[:, t_idx], im_r[:, t_idx] = fj_im, fj_ir
            re_m[:, T + t_idx], re_r[:, T + t_idx] = fk_rm, fk_rr
            im_m[:, T + t_idx], im_r[:, T + t_idx] = fk_im, fk_ir

            dc_m[t_idx], dc_r[t_idx] = _iv_to_ball64(dc_j / size_iv)
            dc_m[T + t_idx], dc_r[T + t_idx] = _iv_to_ball64(dc_k / size_iv)
            err_up[t_idx] = math.nextafter(
                float(err_j.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )
            err_up[T + t_idx] = math.nextafter(
                float(err_k.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )

        t_spec = time.perf_counter()

        # Batched libm-free Rump/Higham DFT for all 2*T columns
        unit_m_f = float(UNIT_M)
        sin_tab_m, sin_tab_r, cos_tab_m, cos_tab_r = _precompute_dft_trig_table(size)
        length = R[-1]
        mj_lo_arr = np.empty((T, length), dtype=np.int64)
        mk_hi_arr = np.empty((T, length), dtype=np.int64)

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

            lo_f = (
                (tot_m[:, :T] - tot_r[:, :T])
                - _U64 * (np.abs(tot_m[:, :T]) + tot_r[:, :T])
                - _ETA64
            )
            hi_f = (
                (tot_m[:, T:] + tot_r[:, T:])
                + _U64 * (np.abs(tot_m[:, T:]) + tot_r[:, T:])
                + _ETA64
            )
            if (
                float(np.max(np.abs(lo_f))) * unit_m_f >= max_scaled_cap
                or float(np.max(np.abs(hi_f))) * unit_m_f >= max_scaled_cap
            ):
                raise OverflowError("UNIT_M int64 cell-mass overflow guard triggered")
            mj_lo_arr[:, r0:r1] = np.floor(lo_f * unit_m_f).astype(np.int64).T - 1
            mk_hi_arr[:, r0:r1] = np.ceil(hi_f * unit_m_f).astype(np.int64).T + 1

        np.maximum(mk_hi_arr, 0, out=mk_hi_arr)
        if int(np.max(mk_hi_arr)) * length >= (1 << 62):
            raise OverflowError("UNIT_M int64 denominator-sum overflow guard triggered")

        t_dft = time.perf_counter()

        # Primitive cell averages and variations in mpmath.iv scaled by UNIT_V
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

        # Denominator (exact arbitrary-precision Python int)
        den = 0
        for t_idx in range(T):
            mi_hi = mk_hi_arr[t_idx]
            boundary = 0
            h_row = heights_int[t_idx]
            for height, r in zip(h_row, R):
                if height > 0:
                    den += int(height) * int(height) * int(
                        np.sum(mi_hi[boundary:r], dtype=np.int64)
                    )
                boundary = r

        # Numerator (exact 4-feature Markov sweep: outer (m1, m2), inner m3 descending from m2 to 0)
        num = iv.mpf(0)
        unit_m_iv = iv.mpf(UNIT_M)
        unit_v2_iv = unit_v_iv * unit_v_iv
        unit_mv2_iv = unit_m_iv * unit_v2_iv
        zero_row = [0] * rcount

        for m1 in range(M):
            for m2 in range(m1 + 1):
                vl = np.zeros(inner, dtype=np.int64)
                vh = np.zeros(inner, dtype=np.int64)
                osc = np.zeros(inner, dtype=np.int64)
                max_h_cur = 0

                # Step 1: tail m > m1 -> (m, m1, m2)
                for m in reversed(range(m1 + 1, M)):
                    h_cur = heights_int[triple_idx[(m, m1, m2)]]
                    h_nxt = heights_int[triple_idx[(m + 1, m1, m2)]] if m + 1 < M else zero_row
                    max_h_cur = max(max_h_cur, max(h_cur))
                    row_diff = [h_cur[a] - h_nxt[a] for a in range(rcount)]
                    add_row_diff_vec(vl, vh, osc, row_diff, B[m], flatlo_b[m], flathi_b[m])

                # Step 2: middle m2 < m <= m1 -> (m1, m, m2)
                for m in reversed(range(m2 + 1, m1 + 1)):
                    h_cur = heights_int[triple_idx[(m1, m, m2)]]
                    if m == m1:
                        h_above = heights_int[triple_idx[(m1 + 1, m1, m2)]] if m1 + 1 < M else zero_row
                    else:
                        h_above = heights_int[triple_idx[(m1, m + 1, m2)]]
                    max_h_cur = max(max_h_cur, max(h_cur))
                    row_diff = [h_cur[a] - h_above[a] for a in range(rcount)]
                    add_row_diff_vec(vl, vh, osc, row_diff, B[m], flatlo_b[m], flathi_b[m])

                # Step 3: inner m3 descending from m2 down to 0 -> (m1, m2, m3)
                for m3 in reversed(range(m2 + 1)):
                    h_cur = heights_int[triple_idx[(m1, m2, m3)]]
                    if m3 == m2:
                        if m2 < m1:
                            h_above = heights_int[triple_idx[(m1, m2 + 1, m2)]]
                        else:
                            h_above = heights_int[triple_idx[(m1 + 1, m1, m1)]] if m1 + 1 < M else zero_row
                    else:
                        h_above = heights_int[triple_idx[(m1, m2, m3 + 1)]]
                    max_h_cur = max(max_h_cur, max(h_cur))
                    row_diff = [h_cur[a] - h_above[a] for a in range(rcount)]
                    add_row_diff_vec(vl, vh, osc, row_diff, B[m3], flatlo_b[m3], flathi_b[m3])

                    t_idx = triple_idx[(m1, m2, m3)]
                    mj_lo = mj_lo_arr[t_idx, :inner]
                    slope = slope_list[t_idx]
                    wrap = wrap_box_iv[m1]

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
                    num = num + (
                        iv.mpf(main_int) / unit_mv2_iv
                        - slope * h_iv * h_iv * iv.mpf(cov_int) / (iv.mpf(2) * unit_v2_iv)
                        - wrap * cap * cap
                    )

        t_end = time.perf_counter()
        if den <= 0:
            raise ArithmeticError("Invalid denominator")
        q = iv.mpf(k) * num / (A_iv * A_iv * full_C_iv * (iv.mpf(den) / unit_m_iv))
        lo = float(q.a)
        hi = float(q.b)
        lo_str = mpmath.nstr(mpmath.mpf(q._mpi_[0]), 18)
        timings = {
            "xform": t_xform - t_start,
            "box": t_box - t_xform,
            "spec": t_spec - t_box,
            "dft": t_dft - t_spec,
            "accum": t_end - t_dft,
            "total": t_end - t_start,
        }
        return FourFeatureCertResult(
            label=label,
            m=m_val,
            threshold=eff_thr,
            k=k,
            quotient_lower=lo,
            quotient_upper=hi,
            quotient_lower_str=lo_str,
            certified=math.isfinite(lo) and (lo > eff_thr),
            backend="iv_4feat",
            dps=dps,
            elapsed_seconds=t_end - t_start,
            n_boxes=M,
            n_triples=T,
            n_radii=rcount,
            modes=modes,
            fft_size=size,
            epsilon=str(epsq),
            timings=timings,
        )
    finally:
        iv.dps = old_iv_dps


# ---------------------------------------------------------------------------
# 4. 3-Feature vs 4-Feature Lift Benchmark Helper
# ---------------------------------------------------------------------------


@dataclass
class FourFeatLiftResult:
    """Controlled comparison of 3-feature vs 4-feature enlarged-simplex on identical grid."""

    k: int
    A: int
    offset: int
    epsilon: str
    n_boxes: int
    n_pairs: int
    n_triples: int
    n_radii: int
    q_3feat_f64: float
    q_4feat_embedded_f64: float
    embed_abs_diff_f64: float
    q_4feat_opt_f64: float
    lift_4_over_3_f64: float
    cert_4feat_iv: FourFeatureCertResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_4feat_lift(
    k: int,
    *,
    A: int,
    offset: int,
    eps_num: int,
    eps_den: int,
    b_min: float,
    b_max: float,
    n_boxes: int,
    r_min: float,
    n_radii_inner: int,
    n_radii_outer: int,
    snap_den: int = 2048,
    eval_period: int | None = None,
    eval_modes: int | None = None,
    period: int = 8,
    inv_h: int = 4096,
    modes: int = 256,
    height_scale: int = 10_000,
    certify_iv: bool = True,
    dps: int = 40,
    threshold: float = 8.0,
) -> FourFeatLiftResult:
    """Measure exact 3D-to-4D embedding precision and 4-feature lift over 3-feature on identical grid."""
    eff_eval_period = int(eval_period if eval_period is not None else period)
    eff_eval_modes = int(eval_modes if eval_modes is not None else modes)
    eps_q = Fraction(eps_num, eps_den)
    eps_f = float(eps_q)
    boxes_q = _snap_grid(np.geomspace(b_min, b_max, n_boxes), snap_den)
    r_raw = np.r_[
        np.linspace(r_min, 1.0 - eps_f, n_radii_inner),
        np.linspace(1.0 - eps_f, 1.0 + eps_f, n_radii_outer),
    ]
    radii_q = [x for x in _snap_grid(r_raw, snap_den) if x <= 1 + eps_q]
    boxes_f = [float(b) for b in boxes_q]
    radii_f = [float(r) for r in radii_q]

    q3, h3 = evaluate_3feat_enlarged_simplex_float64(
        k,
        float(A),
        boxes_f,
        eps_f,
        radii_f,
        offset=float(offset),
        period=float(eff_eval_period),
        fft_size=eff_eval_period * snap_den,
        modes=eff_eval_modes,
    )
    # Exact 3D -> 4D embedding of the float64 3-feature eigenvector
    M = len(boxes_q)
    pairs = [(m1, m2) for m1 in range(M) for m2 in range(m1 + 1)]
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    h4_emb = np.vstack([h3[pair_idx[(m1, m2)]] for m1 in range(M) for m2 in range(m1 + 1) for _ in range(m2 + 1)])
    q4_emb = evaluate_4feat_quotient_float64(
        k,
        float(A),
        boxes_f,
        eps_f,
        radii_f,
        h4_emb,
        offset=float(offset),
        period=float(eff_eval_period),
        fft_size=eff_eval_period * snap_den,
        modes=eff_eval_modes,
    )

    q4_opt, h4_opt = evaluate_4feat_enlarged_simplex_float64(
        k,
        float(A),
        boxes_f,
        eps_f,
        radii_f,
        offset=float(offset),
        period=float(eff_eval_period),
        fft_size=eff_eval_period * snap_den,
        modes=eff_eval_modes,
    )

    cert_res: FourFeatureCertResult | None = None
    if certify_iv:
        h4_int = np.rint(h4_opt * height_scale).astype(int).tolist()
        w4 = FourFeatureWitness(
            k=k,
            A=A,
            offset=offset,
            period=period,
            fft_size=period * inv_h,
            modes=modes,
            tilt="6",
            epsilon=str(eps_q),
            radii=[str(r) for r in radii_q],
            boxes=[str(b) for b in boxes_q],
            heights=h4_int,
            label=f"4feat_k{k}",
            m=3,
            threshold=threshold,
        )
        cert_res = certify_4feat_enlarged_simplex(w4, threshold=threshold, dps=dps)

    return FourFeatLiftResult(
        k=k,
        A=A,
        offset=offset,
        epsilon=str(eps_q),
        n_boxes=M,
        n_pairs=len(pairs),
        n_triples=M * (M + 1) * (M + 2) // 6,
        n_radii=len(radii_q),
        q_3feat_f64=q3,
        q_4feat_embedded_f64=q4_emb,
        embed_abs_diff_f64=abs(q4_emb - q3),
        q_4feat_opt_f64=q4_opt,
        lift_4_over_3_f64=q4_opt - q3,
        cert_4feat_iv=cert_res,
    )


__all__ = [
    "FourFeatLiftResult",
    "FourFeatureCertResult",
    "FourFeatureWitness",
    "benchmark_4feat_lift",
    "certify_4feat_enlarged_simplex",
    "embed_3feat_witness_to_4feat",
    "evaluate_4feat_enlarged_simplex_float64",
    "evaluate_4feat_quotient_float64",
    "top3_category",
    "triples_for_boxes",
]
