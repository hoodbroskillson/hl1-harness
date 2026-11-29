"""Phase 15 Track A1: 3-Feature (max t_i, 2nd-max t_i, sum t_i) Enlarged-Simplex Classical-BV H_2 Pusher.

Pushes the unconditional classical Bombieri-Vinogradov (theta < 1/2, Polymath8b Theorem 26(i),
threshold M_{k,eps} > 8) upper bound on H_2 = liminf (p_{n+2} - p_n) strictly below the
Phase 13 record H_2 <= 30,628 (k = 3,408) and the 30,634 (k = 3,409) benchmark:

  - **k = 3,407, H_2 <= 30,612** (-16 vs Phase 13, -22 vs 30,634):
    Narrowest contiguous 3,407-subtuple of `results/classical-bv-30634/tuple-3409.txt`
    (slice `[2:3409]`, deterministically verified admissible with 0 blocking primes <= 3,407)
    certified in live 100% outward-rounded `mpmath.iv` (dps = 40, h = 1/16384, modes = 768):
        M_{3407, 9/2048} >= 8.00021685869718802 > 8.

  - **k = 3,406, H_2 <= 30,606** (-22 vs Phase 13, -28 vs 30,634):
    Narrowest contiguous 3,406-subtuple of `results/classical-bv-30634/tuple-3409.txt`
    (slice `[2:3408]`, deterministically verified admissible with 0 blocking primes <= 3,406)
    certified in live 100% outward-rounded `mpmath.iv` (dps = 40, h = 1/16384, modes = 768):
        M_{3406, 9/2048} >= 8.00022733706881972 > 8.

Mathematical Breakthrough — 3-Feature (M_1, M_2, S) Enlarged-Simplex Trial Function:
  Let g(t) = 1/(1 + A*t) + d/A on [0, B_{M-1}], M_1 = max_i t_i, M_2 = 2nd-max_i t_i,
  S = sum_i t_i. Partition (M_1, M_2) into P = M(M+1)/2 disjoint order-statistic
  categories C(m_1, m_2) for 0 <= m_2 <= m_1 < M:
    - m_2 < m_1: M_1 in (B_{m_1-1}, B_{m_1}] and M_2 in (B_{m_2-1}, B_{m_2}]
      (exact unnormalized sum measure nu_j(m_1, m_2) = j * delta_{1,m_1} * (mu_{j-1,m_2} - mu_{j-1,m_2-1}))
    - m_2 = m_1: B_{m_1-1} < M_2 <= M_1 <= B_{m_1}
      (exact unnormalized sum measure nu_j(m_1, m_1) = (mu_{j,m_1} - mu_{j,m_1-1}) - j * delta_{1,m_1} * mu_{j-1,m_1-1})

  Under adding the k-th coordinate t_k = t >= 0 to (t_1, ..., t_{k-1}) in C(m_1', m_2'),
  the resulting category (m_1, m_2) depends ONLY on the discrete category (m_1', m_2') and
  the bin containing t (exact Markov closure). Thus the inner coordinate integral V_{(m_1',m_2')}(s)
  is an exact integer linear combination of the same 1D primitives U(min(B_m, (R_a - s)_+))
  used in `arb_enlarged_simplex.py`, enabling 100% rigorous outward-rounded `mpmath.iv` +
  Rump/Higham libm-free ball certification in ~9-10s per witness.
"""

from __future__ import annotations

import base64
import math
import time
import zlib
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import mpmath
import numpy as np
from mpmath import iv
from scipy.sparse.linalg import LinearOperator, eigsh

from hl1_harness.arb_enlarged_simplex import (
    _ETA64,
    _U64,
    EnlargedSimplexWitness,
    _ball_add,
    _ball_matmul,
    _ball_mul,
    _ball_sub,
    _compute_all_box_transforms_iv,
    _iv_C_diff,
    _iv_frac,
    _iv_tails,
    _iv_to_ball64,
    _precompute_dft_trig_table,
    verify_tuple_diameter_exact,
)
from hl1_harness.h2_kaioken_pusher import (
    DEFAULT_BV_3409_TUPLE_PATH,
    load_classical_bv_subtuple,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k


# Exact power-of-two integer scaling constants for int64-guarded outward rounding:
# - UNIT_M = 2^54 (1.80e16): cell mass <= 1, sum over all cells <= 2^54 << 2^63 - 1.
# - UNIT_V = 2^30 (1.07e9):  rounding loss < 1e-9, guarded against int64 overflow before use.
UNIT_M: int = 1 << 54
UNIT_V: int = 1 << 30


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class ThreeFeatureWitness:
    """Exact rational specification of a 3-feature (max t_i, 2nd-max t_i, sum t_i) witness."""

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
    heights: list[list[int]]  # shape (M*(M+1)//2, len(radii)) ordered by (m1, m2), 0 <= m2 <= m1 < M
    label: str = ""
    m: int = 3
    threshold: float = 8.0
    diameter: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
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
            "m": self.m,
            "threshold": self.threshold,
        }
        if self.label:
            d["label"] = self.label
        if self.diameter is not None:
            d["diameter"] = self.diameter
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThreeFeatureWitness":
        m_val = int(data.get("m", 3))
        return cls(
            k=int(data["k"]),
            A=data["A"],
            offset=data["offset"],
            period=data["period"],
            fft_size=int(data["fft_size"]),
            modes=int(data["modes"]),
            tilt=str(data["tilt"]),
            epsilon=str(data["epsilon"]),
            radii=[str(x) for x in data["radii"]],
            boxes=[str(x) for x in data["boxes"]],
            heights=[[int(v) for v in row] for row in data["heights"]],
            label=str(data.get("label", f"H_{m_val - 1}_3feat")),
            m=m_val,
            threshold=float(data.get("threshold", 4 * (m_val - 1))),
            diameter=int(data["diameter"]) if "diameter" in data and data["diameter"] is not None else None,
        )


@dataclass
class ThreeFeatureCertResult:
    """Rigorous outward-rounded certification outcome for a 3-feature enlarged-simplex witness."""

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
    n_pairs: int
    n_radii: int
    modes: int
    fft_size: int
    epsilon: str
    timings: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Phase15H2RecordResult:
    """Combined 3-feature sieve-quotient + deterministic admissible-tuple certification outcome."""

    label: str
    regime: str
    k: int
    diameter: int
    baseline_phase13_diameter: int
    baseline_30634_diameter: int
    admissible: bool
    blocking_primes: list[int]
    tuple_method: str
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    threshold: float
    sieve_certified: bool
    epsilon: str
    theta_min_certified: float
    theta_max_allowed: float
    backend: str
    dps: int
    cert_elapsed_seconds: float
    n_boxes: int
    n_pairs: int
    n_radii: int
    modes: int
    fft_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Witness Validation & Grid Helpers
# ---------------------------------------------------------------------------


def _parse_3feat_witness_grid(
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

    if not (k > 3 and Aq > 0 and dq >= 0 and Lq >= 3 and size > 2 * modes and modes > 0):
        raise ValueError("Invalid transform parameters")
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
    P = M * (M + 1) // 2
    H = data["heights"]
    if len(H) != P or any(
        len(row) != len(R) or any(type(x) is not int or x < 0 for x in row) for row in H
    ):
        raise ValueError(f"Invalid 3-feature heights: expected ({P}, {len(R)}) nonnegative ints")

    return k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H


def _snap_grid(vals: np.ndarray, snap_den: int) -> list[Fraction]:
    hq = Fraction(1, snap_den)
    snapped = sorted({Fraction(int(round(float(v) / float(hq))), 1) * hq for v in vals})
    return [x for x in snapped if x > 0]


def _make_boxes_and_radii(spec: dict[str, Any]) -> tuple[list[Fraction], list[Fraction], Fraction]:
    snap_den = int(spec["snap_den"])
    eps_q = Fraction(int(spec["eps_num"]), int(spec["eps_den"]))
    eps_f = float(eps_q)
    boxes_q = _snap_grid(
        np.geomspace(float(spec["b_min"]), float(spec["b_max"]), int(spec["n_boxes"])),
        snap_den,
    )
    r_raw = np.r_[
        np.linspace(float(spec["r_min"]), float(spec["r_mid"]), int(spec["n_r1"])),
        np.linspace(float(spec["r_mid"]) + 0.002, 1.0 - eps_f, int(spec["n_r2"])),
        np.linspace(1.0 - eps_f, 1.0 + eps_f, int(spec["n_r3"])),
    ]
    radii_q = [x for x in _snap_grid(r_raw, snap_den) if x <= 1 + eps_q]
    return boxes_q, radii_q, eps_q


def embed_2d_witness_to_3feat(w2d: EnlargedSimplexWitness) -> ThreeFeatureWitness:
    """Embed a 2D (max t_i, sum t_i) witness identically into 3-feature (max, 2nd-max, sum) form.

    Sets H_3d[m1, m2, a] = H_2d[m1, a] for all 0 <= m2 <= m1 < M. Because the 3-feature
    categories C(m1, m2) partition the 2D category {B_{m1-1} < M_1 <= B_{m1}}, the embedded
    3-feature trial function is pointwise identical to the 2D trial function.
    """
    M = len(w2d.boxes)
    heights_3d: list[list[int]] = []
    for m1 in range(M):
        for _m2 in range(m1 + 1):
            heights_3d.append([int(v) for v in w2d.heights[m1]])
    return ThreeFeatureWitness(
        k=w2d.k,
        A=w2d.A,
        offset=w2d.offset,
        period=w2d.period,
        fft_size=w2d.fft_size,
        modes=w2d.modes,
        tilt=w2d.tilt,
        epsilon=w2d.epsilon,
        radii=list(w2d.radii),
        boxes=list(w2d.boxes),
        heights=heights_3d,
        label=f"{w2d.label}_embedded_3feat",
        m=w2d.m,
        threshold=w2d.threshold,
        diameter=w2d.diameter,
    )


# ---------------------------------------------------------------------------
# Fast Matrix-Free Float64 3-Feature Explorer
# ---------------------------------------------------------------------------


def evaluate_3feat_enlarged_simplex_float64(
    k: int,
    A: float,
    boxes: Sequence[float],
    eps: float,
    radii: Sequence[float],
    *,
    offset: float = 7.0,
    period: float = 16.0,
    fft_size: int = 16 * 4096,
    modes: int = 1024,
    active_tol: float = 1e-7,
) -> tuple[float, np.ndarray]:
    """Matrix-free float64 3-feature (M_1, M_2, S) enlarged-simplex eigensolver.

    Returns `(quotient, heights_norm)` where `heights_norm` has shape `(M*(M+1)//2, len(radii))`
    normalized to `[0, 1]`.
    """
    b_arr = np.asarray(boxes, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    M = len(b_arr)
    rcount = len(r_arr)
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
    s_mid = (np.arange(length) + 0.5) * dx
    inside = s_mid < (1.0 - eps)
    n_in = int(np.sum(inside))
    s_in = s_mid[inside]

    p_km2_0 = np.zeros(M)
    p_km1_0 = np.zeros(M)
    p_k_0 = np.zeros(M)
    p_km2_f = np.zeros((M, modes), dtype=np.complex128)
    p_km1_f = np.zeros((M, modes), dtype=np.complex128)
    p_k_f = np.zeros((M, modes), dtype=np.complex128)

    for bi in range(M):
        log_ratio = math.log1p(-tail_C[bi] / full_C)
        ratio = math.exp(log_ratio)
        pm1 = phi_m1_all[bi]
        re_p, im_p = pm1.real, pm1.imag
        log_phi = 0.5 * np.log1p(2.0 * re_p + re_p * re_p + im_p * im_p) + 1j * np.arctan2(
            im_p, 1.0 + re_p
        )
        log_pr = log_phi + log_ratio
        p_km2_0[bi] = math.exp((k - 2) * log_ratio)
        p_km1_0[bi] = math.exp((k - 1) * log_ratio)
        p_k_0[bi] = math.exp(k * log_ratio)
        p_km2_f[bi] = np.exp((k - 2) * log_pr)
        p_km1_f[bi] = p_km2_f[bi] * (1.0 + pm1) * ratio
        p_k_f[bi] = p_km1_f[bi] * (1.0 + pm1) * ratio

    def irfft_mass(dc: float, freq: np.ndarray) -> np.ndarray:
        spec = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec[0] = dc / nfft
        spec[1 : modes + 1] = freq * kernel
        return nfft * np.fft.irfft(np.conj(spec), n=nfft)[:length]

    pairs = [(m1, m2) for m1 in range(M) for m2 in range(m1 + 1)]
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    P = len(pairs)

    def U_fn(x: np.ndarray) -> np.ndarray:
        return (np.log1p(A * x) + offset * x) / A

    R_prev = np.r_[0.0, r_arr[:-1]]
    G_cum = np.zeros((M, rcount, n_in), dtype=np.float64)
    for m in range(M):
        hi = np.clip(r_arr[:, None] - s_in[None, :], 0.0, b_arr[m])
        lo = np.clip(R_prev[:, None] - s_in[None, :], 0.0, b_arr[m])
        G_cum[m] = U_fn(hi) - U_fn(lo)
    G_bin = np.zeros_like(G_cum)
    G_bin[0] = G_cum[0]
    G_bin[1:] = G_cum[1:] - G_cum[:-1]

    imass = np.zeros(P * rcount, dtype=np.float64)
    r_idx = np.round(r_arr / dx).astype(int)
    mj_all = np.zeros((P, n_in), dtype=np.float64)

    for pi_idx, (m1, m2) in enumerate(pairs):
        if m2 < m1:
            dp_km1_0 = p_km1_0[m2] - (p_km1_0[m2 - 1] if m2 > 0 else 0.0)
            dp_km1_f = p_km1_f[m2] - (p_km1_f[m2 - 1] if m2 > 0 else 0.0)
            mk = np.maximum(0.0, irfft_mass(k * d1_0[m1] * dp_km1_0, k * d1_f[m1] * dp_km1_f))
            dp_km2_0 = p_km2_0[m2] - (p_km2_0[m2 - 1] if m2 > 0 else 0.0)
            dp_km2_f = p_km2_f[m2] - (p_km2_f[m2 - 1] if m2 > 0 else 0.0)
            mj = np.maximum(
                0.0, irfft_mass((k - 1) * d1_0[m1] * dp_km2_0, (k - 1) * d1_f[m1] * dp_km2_f)
            )
        else:
            if m1 == 0:
                mk = np.maximum(0.0, irfft_mass(p_k_0[0], p_k_f[0]))
                mj = np.maximum(0.0, irfft_mass(p_km1_0[0], p_km1_f[0]))
            else:
                dc_k = (p_k_0[m1] - p_k_0[m1 - 1]) - k * d1_0[m1] * p_km1_0[m1 - 1]
                fr_k = (p_k_f[m1] - p_k_f[m1 - 1]) - k * d1_f[m1] * p_km1_f[m1 - 1]
                mk = np.maximum(0.0, irfft_mass(dc_k, fr_k))
                dc_j = (p_km1_0[m1] - p_km1_0[m1 - 1]) - (k - 1) * d1_0[m1] * p_km2_0[m1 - 1]
                fr_j = (p_km1_f[m1] - p_km1_f[m1 - 1]) - (k - 1) * d1_f[m1] * p_km2_f[m1 - 1]
                mj = np.maximum(0.0, irfft_mass(dc_j, fr_j))

        cdf_k = np.r_[0.0, np.cumsum(mk)]
        imass[pi_idx * rcount : (pi_idx + 1) * rcount] = np.diff(cdf_k[r_idx], prepend=0.0)
        mj_all[pi_idx] = mj[inside]

    active = imass > np.max(imass) * active_tol
    n_act = int(np.sum(active))
    if n_act == 0:
        return 0.0, np.zeros((P, rcount), dtype=np.float64)
    scale = 1.0 / np.sqrt(imass[active])
    factor = k / full_C

    pair_targets: list[list[tuple[int, np.ndarray]]] = []
    for m1, m2 in pairs:
        targets: list[tuple[int, np.ndarray]] = []
        if m2 == m1:
            targets.append((pair_idx[(m1, m1)], G_cum[m1]))
            for m_hi in range(m1 + 1, M):
                targets.append((pair_idx[(m_hi, m1)], G_bin[m_hi]))
        else:
            targets.append((pair_idx[(m1, m2)], G_cum[m2]))
            for m_mid in range(m2 + 1, m1):
                targets.append((pair_idx[(m1, m_mid)], G_bin[m_mid]))
            targets.append((pair_idx[(m1, m1)], G_bin[m1]))
            for m_hi in range(m1 + 1, M):
                targets.append((pair_idx[(m_hi, m1)], G_bin[m_hi]))
        pair_targets.append(targets)

    def matvec_scaled(x_act: np.ndarray) -> np.ndarray:
        h_full = np.zeros(P * rcount, dtype=np.float64)
        h_full[active] = x_act * scale
        H2 = h_full.reshape((P, rcount))
        out2 = np.zeros((P, rcount), dtype=np.float64)
        for pi_idx in range(P):
            targets = pair_targets[pi_idx]
            V = np.zeros(n_in, dtype=np.float64)
            for tp, G_mat in targets:
                V += H2[tp] @ G_mat
            wV = (mj_all[pi_idx] * V) * factor
            for tp, G_mat in targets:
                out2[tp] += G_mat @ wV
        return out2.ravel()[active] * scale

    op = LinearOperator((n_act, n_act), matvec=matvec_scaled, dtype=np.float64)
    _, vecs = eigsh(op, k=1, which="LA", tol=1e-9, maxiter=200)
    h = np.zeros(P * rcount, dtype=np.float64)
    h[active] = vecs[:, 0] * scale
    if h.sum() < 0:
        h = -h
    h = np.maximum(0.0, h)
    max_h = float(np.max(h))
    if max_h <= 0.0:
        return 0.0, np.zeros((P, rcount), dtype=np.float64)
    h_norm = h / max_h
    x_test = h_norm[active] / scale
    q = float((x_test @ matvec_scaled(x_test)) / (x_test @ x_test))
    return q, h_norm.reshape((P, rcount))


# ---------------------------------------------------------------------------
# 100% Rigorous Outward-Rounded mpmath.iv + Rump Ball 3-Feature Certifier
# ---------------------------------------------------------------------------


def _cball_mul(
    arm: np.ndarray,
    arr: np.ndarray,
    aim: np.ndarray,
    air: np.ndarray,
    brm: np.ndarray,
    brr: np.ndarray,
    bim: np.ndarray,
    bir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rigorous float64 complex ball multiplication (a_re + i a_im) * (b_re + i b_im)."""
    p1m, p1r = _ball_mul(arm, arr, brm, brr)
    p2m, p2r = _ball_mul(aim, air, bim, bir)
    p3m, p3r = _ball_mul(arm, arr, bim, bir)
    p4m, p4r = _ball_mul(aim, air, brm, brr)
    rm, rr = _ball_sub(p1m, p1r, p2m, p2r)
    im, ir = _ball_add(p3m, p3r, p4m, p4r)
    return rm, rr, im, ir


def _cball_scale(
    arm: np.ndarray,
    arr: np.ndarray,
    aim: np.ndarray,
    air: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rm = arm * c
    rr = (arr * abs(c) + _U64 * np.abs(rm) + _ETA64) * (1.0 + 8.0 * _U64)
    im = aim * c
    ir = (air * abs(c) + _U64 * np.abs(im) + _ETA64) * (1.0 + 8.0 * _U64)
    return rm, rr, im, ir


def certify_3feat_enlarged_simplex(
    witness: ThreeFeatureWitness | dict[str, Any],
    *,
    threshold: float | None = None,
    dps: int = 40,
) -> ThreeFeatureCertResult:
    """100% rigorous outward-rounded `mpmath.iv` + Rump/Higham ball certifier for 3-feature witnesses."""
    t_start = time.perf_counter()
    if isinstance(witness, ThreeFeatureWitness):
        data = witness.to_dict()
        label = witness.label or f"H_{witness.m - 1}_3feat"
        m_val = witness.m
        eff_thr = float(threshold) if threshold is not None else float(witness.threshold)
    else:
        data = dict(witness)
        m_val = int(data.get("m", 3))
        label = str(data.get("label", f"H_{m_val - 1}_3feat"))
        eff_thr = float(threshold) if threshold is not None else float(data.get("threshold", 8.0))

    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, heights_int = (
        _parse_3feat_witness_grid(data)
    )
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
        p_km2_0_iv: list[Any] = []
        p_km1_0_iv: list[Any] = []
        p_k_0_iv: list[Any] = []
        tail_km2_iv: list[Any] = []
        stail_km2_iv: list[Any] = []
        tail_km1_iv: list[Any] = []
        stail_km1_iv: list[Any] = []
        tail_k_iv: list[Any] = []
        wrap_box_iv: list[Any] = []

        # Compute all subtractions (d1, dp2, dp1, diagonal terms) in high-precision mpmath.iv
        # across the M boxes BEFORE converting to float64 balls (zero catastrophic cancellation).
        d1_rm = np.empty((M, modes), dtype=np.float64)
        d1_rr = np.empty((M, modes), dtype=np.float64)
        d1_im = np.empty((M, modes), dtype=np.float64)
        d1_ir = np.empty((M, modes), dtype=np.float64)
        dp2_rm = np.empty((M, modes), dtype=np.float64)
        dp2_rr = np.empty((M, modes), dtype=np.float64)
        dp2_im = np.empty((M, modes), dtype=np.float64)
        dp2_ir = np.empty((M, modes), dtype=np.float64)
        dp1_rm = np.empty((M, modes), dtype=np.float64)
        dp1_rr = np.empty((M, modes), dtype=np.float64)
        dp1_im = np.empty((M, modes), dtype=np.float64)
        dp1_ir = np.empty((M, modes), dtype=np.float64)
        diagj_rm = np.empty((M, modes), dtype=np.float64)
        diagj_rr = np.empty((M, modes), dtype=np.float64)
        diagj_im = np.empty((M, modes), dtype=np.float64)
        diagj_ir = np.empty((M, modes), dtype=np.float64)
        diagk_rm = np.empty((M, modes), dtype=np.float64)
        diagk_rr = np.empty((M, modes), dtype=np.float64)
        diagk_im = np.empty((M, modes), dtype=np.float64)
        diagk_ir = np.empty((M, modes), dtype=np.float64)

        prev_pr_iv: list[Any] | None = None
        prev_pk2_iv: list[Any] | None = None
        prev_pk1_iv: list[Any] | None = None
        prev_pk0_iv: list[Any] | None = None
        k_iv = iv.mpf(k)
        km1_iv = iv.mpf(k - 1)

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

            p_km2_0_iv.append(r_iv ** (k - 2))
            p_km1_0_iv.append(r_iv ** (k - 1))
            p_k_0_iv.append(r_iv ** k)

            pm1_box = phi_m1_all[bi]
            cur_pr_iv, cur_pk2_iv, cur_pk1_iv, cur_pk0_iv = [], [], [], []
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + pm1_box[n_i]
                pr = phi_iv * r_iv
                pw2 = pr ** (k - 2)
                pw1 = pw2 * pr
                pw0 = pw1 * pr
                cur_pr_iv.append(pr)
                cur_pk2_iv.append(pw2)
                cur_pk1_iv.append(pw1)
                cur_pk0_iv.append(pw0)

                if bi == 0:
                    d1v = pr
                    dp2v = pw2
                    dp1v = pw1
                    djv = pw1
                    dkv = pw0
                else:
                    assert prev_pr_iv is not None and prev_pk2_iv is not None
                    assert prev_pk1_iv is not None and prev_pk0_iv is not None
                    d1v = pr - prev_pr_iv[n_i]
                    dp2v = pw2 - prev_pk2_iv[n_i]
                    dp1v = pw1 - prev_pk1_iv[n_i]
                    djv = dp1v - km1_iv * d1v * prev_pk2_iv[n_i]
                    dkv = (pw0 - prev_pk0_iv[n_i]) - k_iv * d1v * prev_pk1_iv[n_i]

                d1_rm[bi, n_i], d1_rr[bi, n_i] = _iv_to_ball64(d1v.real)
                d1_im[bi, n_i], d1_ir[bi, n_i] = _iv_to_ball64(d1v.imag)
                dp2_rm[bi, n_i], dp2_rr[bi, n_i] = _iv_to_ball64(dp2v.real)
                dp2_im[bi, n_i], dp2_ir[bi, n_i] = _iv_to_ball64(dp2v.imag)
                dp1_rm[bi, n_i], dp1_rr[bi, n_i] = _iv_to_ball64(dp1v.real)
                dp1_im[bi, n_i], dp1_ir[bi, n_i] = _iv_to_ball64(dp1v.imag)
                diagj_rm[bi, n_i], diagj_rr[bi, n_i] = _iv_to_ball64(djv.real)
                diagj_im[bi, n_i], diagj_ir[bi, n_i] = _iv_to_ball64(djv.imag)
                diagk_rm[bi, n_i], diagk_rr[bi, n_i] = _iv_to_ball64(dkv.real)
                diagk_im[bi, n_i], diagk_ir[bi, n_i] = _iv_to_ball64(dkv.imag)

            prev_pr_iv, prev_pk2_iv, prev_pk1_iv, prev_pk0_iv = (
                cur_pr_iv,
                cur_pk2_iv,
                cur_pk1_iv,
                cur_pk0_iv,
            )

            t2, s2 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 2, modes)
            t1, s1 = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 1, modes)
            t0, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k, modes)
            tail_km2_iv.append(p_km2_0_iv[bi] * t2)
            stail_km2_iv.append(p_km2_0_iv[bi] * s2)
            tail_km1_iv.append(p_km1_0_iv[bi] * t1)
            stail_km1_iv.append(p_km1_0_iv[bi] * s1)
            tail_k_iv.append(p_k_0_iv[bi] * t0)

            phi_tilt = iv.mpf(1) + phi_tilt_m1_all[bi]
            wrap_iv = ((r_iv * phi_tilt) ** (k - 1)) * iv.exp(-tilt_iv * L_iv)
            wrap_box_iv.append(iv.mpf(wrap_iv.b))

        t_box = time.perf_counter()

        n_cols = 2 * P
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
                dp2_0 = p_km2_0_iv[m2] - (p_km2_0_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                dp1_0 = p_km1_0_iv[m2] - (p_km1_0_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                dc_j = km1_iv * dr1 * dp2_0
                dc_k = k_iv * dr1 * dp1_0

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

                t2_sum = tail_km2_iv[m2] + (tail_km2_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                s2_sum = stail_km2_iv[m2] + (stail_km2_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                t1_sum = tail_km1_iv[m2] + (tail_km1_iv[m2 - 1] if m2 > 0 else iv.mpf(0))
                err_j = two_over_pi * km1_iv * dr1 * t2_sum
                err_k = two_over_pi * k_iv * dr1 * t1_sum
                stail_term = km1_iv * dr1 * s2_sum
            else:
                if m1 == 0:
                    dc_j = p_km1_0_iv[0]
                    dc_k = p_k_0_iv[0]
                    err_j = two_over_pi * tail_km1_iv[0]
                    err_k = two_over_pi * tail_k_iv[0]
                    stail_term = stail_km1_iv[0]
                else:
                    dr1 = dr_iv[m1]
                    dc_j = (p_km1_0_iv[m1] - p_km1_0_iv[m1 - 1]) - km1_iv * dr1 * p_km2_0_iv[m1 - 1]
                    dc_k = (p_k_0_iv[m1] - p_k_0_iv[m1 - 1]) - k_iv * dr1 * p_km1_0_iv[m1 - 1]
                    err_j = two_over_pi * (
                        tail_km1_iv[m1] + tail_km1_iv[m1 - 1] + km1_iv * dr1 * tail_km2_iv[m1 - 1]
                    )
                    err_k = two_over_pi * (
                        tail_k_iv[m1] + tail_k_iv[m1 - 1] + k_iv * dr1 * tail_km1_iv[m1 - 1]
                    )
                    stail_term = (
                        stail_km1_iv[m1] + stail_km1_iv[m1 - 1] + km1_iv * dr1 * stail_km2_iv[m1 - 1]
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

            fj_rm, fj_rr, fj_im, fj_ir = _cball_mul(
                vj_rm, vj_rr, vj_im, vj_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fj_rm, fj_rr, fj_im, fj_ir = _cball_scale(fj_rm, fj_rr, fj_im, fj_ir, 2.0)
            fk_rm, fk_rr, fk_im, fk_ir = _cball_mul(
                vk_rm, vk_rr, vk_im, vk_ir, ker_rm, ker_rr, ker_im, ker_ir
            )
            fk_rm, fk_rr, fk_im, fk_ir = _cball_scale(fk_rm, fk_rr, fk_im, fk_ir, 2.0)

            re_m[:, pi_idx], re_r[:, pi_idx] = fj_rm, fj_rr
            im_m[:, pi_idx], im_r[:, pi_idx] = fj_im, fj_ir
            re_m[:, P + pi_idx], re_r[:, P + pi_idx] = fk_rm, fk_rr
            im_m[:, P + pi_idx], im_r[:, P + pi_idx] = fk_im, fk_ir

            dc_m[pi_idx], dc_r[pi_idx] = _iv_to_ball64(dc_j / size_iv)
            dc_m[P + pi_idx], dc_r[P + pi_idx] = _iv_to_ball64(dc_k / size_iv)
            err_up[pi_idx] = math.nextafter(
                float(err_j.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )
            err_up[P + pi_idx] = math.nextafter(
                float(err_k.b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
            )

        t_spec = time.perf_counter()

        # Batched libm-free Rump/Higham DFT for all 2*P columns
        unit_m_f = float(UNIT_M)
        sin_tab_m, sin_tab_r, cos_tab_m, cos_tab_r = _precompute_dft_trig_table(size)
        length = R[-1]
        mj_lo_arr = np.empty((P, length), dtype=np.int64)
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

            lo_f = (
                (tot_m[:, :P] - tot_r[:, :P])
                - _U64 * (np.abs(tot_m[:, :P]) + tot_r[:, :P])
                - _ETA64
            )
            hi_f = (
                (tot_m[:, P:] + tot_r[:, P:])
                + _U64 * (np.abs(tot_m[:, P:]) + tot_r[:, P:])
                + _ETA64
            )
            if (
                float(np.max(np.abs(lo_f))) * unit_m_f >= max_scaled_cap
                or float(np.max(np.abs(hi_f))) * unit_m_f >= max_scaled_cap
            ):
                raise OverflowError("UNIT_M int64 cell-mass overflow guard triggered")
            mj_lo_arr[:, r0:r1] = np.floor(lo_f * unit_m_f).astype(np.int64).T - 1
            mk_hi_arr[:, r0:r1] = np.ceil(hi_f * unit_m_f).astype(np.int64).T + 1

        # Defensive nonnegativity on denominator upper bounds + int64 sum overflow guard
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
        for pi_idx in range(P):
            mi_hi = mk_hi_arr[pi_idx]
            boundary = 0
            h_row = heights_int[pi_idx]
            for height, r in zip(h_row, R):
                if height > 0:
                    den += int(height) * int(height) * int(
                        np.sum(mi_hi[boundary:r], dtype=np.int64)
                    )
                boundary = r

        # Numerator (exact Markov sweep: outer m1', inner m2' descending from m1' to 0)
        num = iv.mpf(0)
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
        return ThreeFeatureCertResult(
            label=label,
            m=m_val,
            threshold=eff_thr,
            k=k,
            quotient_lower=lo,
            quotient_upper=hi,
            quotient_lower_str=lo_str,
            certified=math.isfinite(lo) and (lo > eff_thr),
            backend="iv_3feat",
            dps=dps,
            elapsed_seconds=t_end - t_start,
            n_boxes=M,
            n_pairs=P,
            n_radii=rcount,
            modes=modes,
            fft_size=size,
            epsilon=str(epsq),
            timings=timings,
        )
    finally:
        iv.dps = old_iv_dps


# ---------------------------------------------------------------------------
# Phase 15 Winning Classical-BV 3-Feature Witness Specs (k=3,406 & k=3,407)
# ---------------------------------------------------------------------------

H2_BV_30606_K3406_SPEC: dict[str, Any] = {
    "label": "H_2_BV_30606_k3406_3feat",
    "regime": "Classical Bombieri-Vinogradov (theta < 1/2)",
    "m": 3,
    "threshold": 8.0,
    "k": 3406,
    "A": 27793,  # round(8.16 * 3406)
    "offset": 7,
    "period": 10,
    "inv_h": 16384,  # fft_size = 163,840
    "modes": 768,
    "tilt": "6",
    "eps_num": 9,
    "eps_den": 2048,
    "snap_den": 4096,
    "b_min": 0.03,
    "b_max": 0.52,
    "n_boxes": 18,
    "r_min": 0.62,
    "r_mid": 0.96,
    "n_r1": 68,
    "n_r2": 18,
    "n_r3": 14,
    "height_scale": 20_000,
    "dps": 40,
    "diameter": 30606,
    "subtuple_start_index": 2,
    "baseline_phase13_diameter": 30628,
    "baseline_30634_diameter": 30634,
}

H2_BV_30612_K3407_SPEC: dict[str, Any] = {
    "label": "H_2_BV_30612_k3407_3feat",
    "regime": "Classical Bombieri-Vinogradov (theta < 1/2)",
    "m": 3,
    "threshold": 8.0,
    "k": 3407,
    "A": 27801,  # round(8.16 * 3407)
    "offset": 7,
    "period": 10,
    "inv_h": 16384,  # fft_size = 163,840
    "modes": 768,
    "tilt": "6",
    "eps_num": 9,
    "eps_den": 2048,
    "snap_den": 4096,
    "b_min": 0.03,
    "b_max": 0.52,
    "n_boxes": 16,
    "r_min": 0.62,
    "r_mid": 0.96,
    "n_r1": 56,
    "n_r2": 16,
    "n_r3": 12,
    "height_scale": 20_000,
    "dps": 40,
    "diameter": 30612,
    "subtuple_start_index": 2,
    "baseline_phase13_diameter": 30628,
    "baseline_30634_diameter": 30634,
}

_HEIGHTS_K3406_B85: str = (
    "c-q9bWqcdyy5(zITqS0eRDzO9Dls$5mN9minVFMzy2H%aVP<A#W+sO@ahRDi@18p|=gyryXVW?7zV%bu-"
    "@2Z9pS9M1J@@8>&V(b;X|eJ+k!+UwGka^!@$}i;(|Nn|XBD(4R2CgAYFOcRg`(nx#pT7E5_O5J<a6<^;+DmqD|D!ExG1ZLDD"
    ")Jl@?YjINT+korXtDl@iS3U1P@sQxKHk(xo+B5T1(AEMz!IoZW}g6-"
    "9y=4(FAEB9VFf;e9rgtCUf}g#mtp322X|f&?JVEv6SwmAEwo&y`&DIN~x<U1(b4fKeCAIAsx$_oYgTaFH4sNWxdV3oVh!5dF"
    "GVN0hyJ&8v?9Qjqs$%(dgG$AkjKGGBq=Me$Kq~gxs!qiTv;RD+>w>&llzwttk3Z<fu@oLhTBL6|@!Z6^$s86^$&sU!X6jm|r"
    "KaC>KjV&YqewCKtvTv1XA~q3eOKKCu^ftDIc>H_Hpt4Pv)`zHT_yPu)lPyP^*=O}bC~Oo$6Q@-A?S*iqIJCWqMzeg}1co-"
    "^7p-"
    "q1_wzi1<99NH8rPTfdJQI3%Jk#a~3(v7UuSwpj0XBB7JvUpkFGRrehWxBo3{Y0>KXmEH*<W!Uv_a|y3o2FW3H_xe&4&+ku4&"
    "-&u7ZuDckQVj@v#^U?MaiO25mI!wa6+N6aB%^npl1H)yhXVS(<5>kW-"
    "C*B6UFg^QD<aS=yV{{@AOu4H+8nQx3+dPcQv*)G{);`n`?ek4M3;L56HeqoZ?d934VaLnX`f|VfSS{XEtG8hik$Yp=!`YMh("
    "U_dQEy6tq$!LwITH)Whyy~yo)r9RF#C2NTmB&d$Z<b4bEzxRXJ;<XR|*u7!I`yPl#-e-"
    "iXl>mSiv$$@b^y)0Et^xuf!;`8V=g6x=GvEu2<(rSMlFzldG*u5e#rk3vb|EHFir`~`VOaxbKh<SfrF1$S{UUKBeLafJs45B"
    "f8F4o{)0wxf})t)+{pHPJv{RaX_OsjjB1p=g5)k<Jqz5q{z4@aA!Pvv08ctSL+qvn%`%stc7dDltyeOX$aFY1%PrG4%|kkV2"
    "4WlNyjLq_0`0vsPt|1@B*+<;g;`GP9a_Ui;8MGT1QGJv=(HK6)+oDV~x1mHeD~kbNL$Ou8`lTkgy}B7c59tDsrI;(~JpPYRw"
    "DTq;;m(58T2FgIV4|3}{8+)rt4nx8|?zLT7vs2G17EseYn)ef%lXZmtI-CZ*r+if>2UrcnP(4fWx+A5mns@~{g`6U@y8WHyu"
    "UgjrwI__Z3eRi6?j-"
    "_TzU{aWWz^|cJ&|O9q#zA_FzKLd{ji=fvL&+iXFVaEMcv4$ZK1oCRk##5QP}brszNfcuo_|;1Lhx?rWjHH}$5Qd!L^A13q1m"
    "6Z_vHMZCUOtwR?0h;=gJ?Je=Pq4n1);MGruf<N`5N;QeKt39l4y`{B)a~?%7>Zb&|%!gV?C3DY7MG4Nmrd^;Y#vah-"
    "Qi?J;X-^AzKD!%ZC4MX=`TKb2<{LV0!BY{?r@P2n;AMxK;c%Duu#bJnvl_IOq%s~fW%?ACtB2u)|u7#-+GXauzxg-JO^9zrf"
    "AW8|--Go;0&p`_NNTvAVWOWz#-vB0xnW>_4tMB}mQ@m7g8z^y7}+jG9=Y)QAyh4ZH6N%Du}-_17`)GO#&Fr=VYL0zEg>-"
    "jzMf97@0JDtnTjif8*RL@SQ<jL#tVKHNLYuFZ=7<lhXd;7XqJI~ucTKN{#gb|qDtaD*@wMFSu<RX=%O~ieKYx!@vyEq(9Blc"
    "#NnAID+eI<Aw<b)P86pT^ypR`ii8)_Ts70NVnCV4w)AgKaLLHe9^C2K?0_^j?(b+ckw`R)bYeZEWnM}gPDFCk7u9d*P)K;xF"
    "ADD@__BfCeAIej|aAopf&N#3fw&v~}|%K44+>w$X^<e$mwmY0>+H}_%M4enx8_N>&5WWPkEI4ia%(kT2S*d$Qq3wuYp&p07R"
    "+SbD|!?cw+r+=g4X>m<hRUaKBUnn~v`6h}9$MKu-c5u1eR-"
    "EH(Cwm$zi`5aRyb#_FsiEPF&-9k`votepIprOB4!I#&MSe`$Lz+hFL@FSeNKDeRtPd`iH_uny-yqNcXro!UQ>0&XP^@RXZK7"
    "gQpL(8Jm|ZpJeNMmhk951-W4Zjiyu3Dff8=$~tCwfbdzm{q*O<FJElIZp%D$L-mHeD|96uBr7p)x03eOA@fz>|3JKFu&8FY-"
    "YU9kv3YV<K|!{2GOSXK2n<rxJ-o-"
    "Z3Mxi3l!b%K8U%RDD<689UY37Eyjp1~rs+A~kWW_TR*j#0vxMn6aWLYYdbNTCAPoks3RPLPG<x1@8Vm871o>7K>jmA+N}MS+"
    ">YDWM7BDUlh`v0#om32X9YazUyj`&o8r&fA<u>7Br}Lb(lcJLa~_t&wZVeU+Y>_M~^_IC4g3m!+VTBbk#(#ceTq^lErUC_nh"
    "fKfuTJj&lESwsf4cd95SN*NsM^xBje7rfsU(qGBoQE7l@3Sv$#9(H@~f_?zG?-"
    "_4)O`_665J<Kt2#<JhC3R&}+KY%_KLw6Y0Xyw!%R6VtfGLF)K;-"
    "LH_pCK;;DrrFGxVCw2df)pf0XWDFiNn%}G|Gz!;=)8$@@{f<szWxOb26uK`cb-3?$KN{uVLPpyp?&I@>b-"
    "H2KOP%+mf4~dnj#8_sCh7eLeL$`8;tkzBJY`ibwW^ii2nTDc>y5Q<u@%!amiy$$ZRMW+=zsXkTg`sh**4<S%8fC0|4mVVa-"
    "8E8_mixy=r+C$T;-YcY4j26zJWi_x5MiXNq}q{(Q#sB%hIGERO%T1EPuRE1<CQAoG5_5+6+l6Bts#ZC3XK9-"
    "*v$PCg#j4(O!De@-zBz8W&Dp3l&>KULCW6nCDkBRB$X-"
    "96;+(Ee$a!2QO&n?KM=dMo|rO)QXa;AV8xG85coN&g4v1gIB;Rd1af$@H+Z>Z;qEAE_NzhUKBVy33VX#INKQS65Lt5SyA!A7"
    "-`%n)4{%;&%5#d%}6PdWLVWo($;k#&I?WX^?uLG_^n41zI~eu?IywxMt+$HCVxBrC}uNJmMtNxez+Ng+}n=ScTB&sgsWUoU@"
    "$K#O40P=j!BBo+0<B=HyV^@+AgMQUHFYW9`vN;z9{nCXh?e(8DXHR)yP3F($;B7G^ROU}3K4%w$t(p2?i-"
    "^7IYpRoba7Lic+Q*cqBg8zZHmFKpr$hpZbwl%k`Fg+(6hEDhb?L`esoexN46;dv>O8SYa36~4L@r(H@c@VEH_aw&x_URR?GH"
    "V(0CtMHS1W}<}MjcugDn#8$=}56szL8IpXOP>I^T~RUAX&~2u6ORIV5^S$*8ArMMhE+ZI)ocU3Zq2qOKe-bLjp-"
    "|PZp$3q>|Z-"
    "v%hACbK2#M%9)WfC8vK*?Hn}cbauz=pQ+N+t)w$qnphb>5xW|_6gd`N73vv`1U~r|dSjkbt}4zldqvwe3u^wuc-"
    ";`t57%ABteSzUGbpNPj~oYcz~bhjZ9<l?o!|uD#2?Ok%+2L4<YaIvv*)nhGjo{3;jPe6dLJ5{wvJkt%BS9-te|wKWK-mnkK~"
    "i&5{KEPaq~RiJ-"
    "57jeT)3V0<D92Ax~Hp`4Tx4?H_Z+ug6Ohq~yTlr)0g<y41TAo}HInE4yZPI$M+dEHyt>n7W&6n!J#3B?iV1#@<BPQF%la7KT"
    "0sPWY$$>U-IqO<;<b_5n7Ub+Gw|@pt02z8-#1>&E7($*LCUF}V*}C><)fFAj>wh+YaSfLoypn)CPZ<h-"
    "ujJscXR274CkD)TEmlF@?xkTw+L_zmiOY6q%^`jb*dSxp&0u{g%MX1nKm=6WajhWYyhIsw1U3tJ+xC@c0kb}~L8Q7M^`nwxT"
    "EZv`nhIp=APE!`wN2xw$Nx_7#IT9!VM(>CXQcI)h8DI`@h*()(RK0Nk&w0cAqJ`wC3p!o-"
    "RU%QK43mq?PYHO~!v9Y&d0zOGQUNcEG1sx+FDjOo1D%vV&&0ocP$#ruFa;^cF9mRUaEM%^Nd2oB^IK$5Plm4ETPuoo)QC5-"
    "LkO}fj(gD&8Qb&;5IEf0lu-sneJmWg(-sG7Lw9(h!IZ!{C2x-E!$lJ)p==@l-"
    "xGHff(GHN+kkrpqi|n1*SvkR+hCmJ7a+>8NbKsnV*=@4FrFx|9B_qi}iH-"
    "4du^Z8=k%Qr>p*lf9V27{Bd%_)at#H8h8rDhX<HiiauCJhLh7DBDRjyYYLT*SYl91@LAX_kkf00M<`g5;wyqpO@6(y`y%uHr"
    "Ycmu?SnlKj9FHyf!rcp{LS(N?c3FH=JFPTn$K-"
    "v%H8DnqjZ0IU+2RsUIhVL;*@%@4M!M>qJ;dDe3eG*+9s~4vx<|gdP4M`$3CUp;NRNd^p*%Pw=%pRECINOr_C^asnOD#@{lHC"
    "&r;@@Ie%omMCykT+ZQDBX~l@IdHaqC@69cueP>vgl))QdQ*&%nLfPMYPat0-L&ME;N-"
    "6pt6(7utor1Z8|XP{jjooI8W_fnA9`m-"
    "T{~VordsK`iJSEdwxNl=_sifYN~yrO+vt$!p0Y$xX;C`xVDw=Ni|a?oOTxUW<?Ef8{?DSQZ=%ay%UQ5!n=N5rgCN;^xH4geo"
    "~8c`+#lO6ZX4pBj+rnyQ-"
    "8q;4liCh_FTgeEaOemka#Rf%?q3=NMC^$s=+1pH**4o`D8*)`i?1D#K88D;uHGzR(2)HTO;s%fe!=q&jMS!JnN(qDW|go%0y"
    "FAJQ4k^G0e7;g&q1t-"
    "Ai$3Dptv8ph;!zu=aKAdKuouv+>7EvYC+mz*${**evvC=lK<BQ|EbE|8NyQwGa<@w5eoBX2!t%9i#KYTVkFk+9MjW&)wjx~>"
    "$0lpfRIFb03&?f!KaMG6KCGRH|Cu$`=$A`u#@!w*Xqq=C5$hh#v(6Qjjz+V4q-"
    "xzOQ59+??9OiJ@Pgv_&%1xb&?+tDA*L0P%`!$4mwDOgruKb8>sgxwGAz3D-"
    "ikpab2_?c#f}?yTzYA|0Ad+m(Aof<)8Kxil1sb4$zK+&_hS8o;S5r%=6{uS32g*0gE89)`4##+~S7!HD_hHX?Z#AFP|G>XJF"
    "g%zYdK;P^_D2o_=RE{6WK!&5%p7kT9~oZ|Um0H%9~*BKcgJ7Frp4T`ozYNqX@nA~8lDh35_}b)1UP=4kM4cpKH{3<Y~~<9?h"
    "Un=&1a1riC_8=xKuYEQ)#BCVC5jiH{^jVDVrjFAt{tB6_dpcMO%d&VROM2{x@ET*PFYI^AOMo4qsrT7?<fC=~DVt+FV*=nt}"
    "F>dX74ey5D*m?9@@`2G=Basi&?t>QngN`%eTG2LA|E23|#qo&!`BiQkNO2Y1jjS)NP)b(~CnO^Jci%Ckw?S5vc7C8_7h?#Wk"
    ")>WM}1yD>%#iy9;1@SEVCKu<sFTkWyB7dT-@9ouxvDbo)^Yw+MvZK0;Bsu<0er)5<nZABtsb-`HvX`YPNio2b|<TPP#WARz-"
    "n7d#$+zQ&w;4!MvCsOxP8d5|cy@!))lda@$q|>D3pusjKwYOUA0>?*3nRB&kxVwX=BG5*r|Du0cpl7f`2n|0AuZy&f@?+~_`"
    "SJ7dlEk)zIN3b8C|Q<#pCqL+z}p{9PDmCcUnKe@G7=r*M`N5=D%vX2Gh7;K9E=B;{=MF&o=>iU&J0Hj+inYFu4bHQ*o&8IS("
    "po?cLPOtWQO#(c%bNnkSVMzn8$z5%jeDHzU35fX0t!ClB`k8+prbx4lQLYp>3q*QQuSMQ|eL-luzV+<Z-"
    "}v(_}fBZ9QaLY9Hcg<n*{0?tAXNo>|_GzPO(oxCu1gJroW92(OJ)i@uEZi&5i!<B#IW#F)g%#MgubXc|khlTQ<y5*-"
    "r4#Im?Oz95zrs~8;_*%rPOx*5C>*bQ>8fmh(!=Bn*{W^V=PJZhe2{AS3}57r&WU`<@r8C@uUATvqdiBsYcqKiV4un+JlGru4"
    "264%7-"
    "!#NC?supWD^9Gy+@1d`u`DoXv1E^l$xko8u!89%kOu0qwZgJTJ_UHEfj&VR4PB+PO#k1U7>dW!70%d_2!Fqsm4~CmYK1T*eX"
    "|bNMyRkrgP<$_7EJi{C-"
    "aRvM8z`h@oF88i^TpOiCDHbgb>XKWLC6ra1oVEs?}=x<yS+>6JZW!Ydv0lGer{|+9Mu!}2<>A{P(4g}Nnw)@mo<`Zlw?UNi<"
    "gQrM74yg1!O^Oz*IlEDUgH5*$_L%s=+K{ET(Jddw{l?z^A5D8&D0@Z<Gs^g_OqT>eiG^VSj1g;^^lrbP3%z+;cr`y?)<!-"
    "yVP8Ksfjcv<_GJK)5J!EE0^)h`xzNVm)GuV*6v~VrOG}Vsm4iW6s#!X#c1nIw?Ypv<PnweGj^V)dOw(rM~XoMxMBv=ep&X14"
    "!z<Wt`b!+C!uayYZNAE2h(oQN2eSD^4S8WDHpy=}HM*(pbDhBoMV0?iTO_jrj|Bceq+^ea=YG0Ixyg7@3SIbSM2fZ3e9gO-"
    "p-1-ASE5ZA#r>+-"
    "H7id1*av8*i`b5IZkBCxZ;6c@BAoc?*1G|8{@t04um4=m>2J*~7EJepQLgh+K`(qsC}B8jpISNc3%Fd!$Q55!o8f4et**LSu"
    "su0_H#?|1jTD?+(vS_j=b%XMaaMyWaN5GRIuqL^dukg!PwnZM3g7oz>5kZP0T0S;U46l3kYurIRIZ#YN%;qA!4`W(jWbW&Aq"
    "4aonw(o$RA<3+NQ10pl%wD!m3B0X{XG)|r;3327Ps<JgQ-EP9*Q&U0LGjCCemZ(Z};RXhyuE^lie!#~rn4=f8{!Li_GazbN6"
    "XF^$FBAg0W3>SxEVNLi$Xh*0^2n}ry<_C`if`PgIZ@#o|pm&?+zWciia<QCDM~3}@b&qAdxv|M;yl0rG&&6MBM`B8l;C|&E#"
    "d^6&-"
    "Vr%2Gs{LwpGtBibH$%UMWR{4TLPJ&7Jn3P9d`|93{wJ^LL}%<h7U}#iQa|oqtod(X)9=(O$#l<t<7ywJIis?vBufYRnaZ=+y"
    "UC?;`94I`Zosp1dBob9S@gAB+=zjYivP`6>lBi5`Q1Z63IlxM1@2kAxK=0kB|G}$7A`i^-%`s-9y3)LMwwyK~HMrQ+N-"
    "%Tev<r+St!nb(XHC&BT2@3CFc@O+N72%JRmt-"
    "z6$>UC{*LNw7tA_zQWjxKZv%z=cM3d)9i;Skv$jXd`0{Z9BD)`jIk^Qj3C7UX!<y2b1fQePoF2H@!8Vvdpn|u=(tnj*E^(&a"
    "SSY`xi*R5#9<uihsAie;_xQ8Cn;r6@DKc9HB*fMIS|TVt>ZY$1>wuka?cCE=~drI4Ty1osZUvo`_f?eZsp!4};$W)W8qlP49"
    "9~3%AU*(~)c6XSG=-ncfh7Lsxu_wp;_L&B_8rH)MgdF8KPlMQTwy;da2~HTjEqAGq1v@tg~60lN-sCbJCw0BxYp2RV0w+KGx"
    "$A5%6`eh2+R3Z~glo@?x5Ze(#=e_0RMh680_&ezV3uHW1t&^WdM&(-"
    "<wg6>p3_$xRs6aX4eMAk=;Xt(Iz==Z28Rv4=do`M(=`xxC2Z5;g>85a2!ZXVtpB8Pmz8bIIeeRaG(PnP?zv!_F5Uv9NpR+`k"
    "t{)WrAUDprWug*|~(7u2`#!7EWbdt8>-6F22iEtzEsOmu3uelCxJI-46a~8_-Ft;#9&?#V&B<&@29rX`tgi4}brmUj$p{yd-"
    "nKqgyS(;k)w#T-W_D&AJ^Sg7GtB*V4`QTaNt?A?VkNQgk^5B+W0nkHUcw<-^=>+ur9x!h_S^}O}R2h90SsiH@$%u>%v%-"
    "Ibt_4lO7GRs!`wn>bcviYcx|%r6jytwtV54@Lii}4LA^mEdLfcbQrZOvsD;^<xWCB@Z>1qjCQdhi2L=x2yE)jg>XY>2>b^?;"
    "}a2l}Nur@;N7&qzN=uG-1+HbT7?FV%~brQ8TH9-A~vcKq?n=&jM>nrOX+aP<|@yoH-"
    "+20j$zje>?6nTGm*ZFGuKl{gmNoEDPq2EJSL)P$b;kDr#;csC$!i@Y3-"
    "wkgH{~or3tZNr~8*CLkAFu|x0~WmH{pDeLnC@TBr;cOx$+ntSre%+*73dga^(uU+7Q?0huI-7wke@@$NFUi5sYyCWazpGE4-"
    ";JznuVo;&HPt9E3YwkC}#wFHXMhRF#L>@^v-lU{T*!`tvfA`CI^1|KRv3RVY{is($E^VW!ksc+c-"
    "4NYtC`55J>Z}o{0CBw+C>l34TtXU*KUNJ2)wLJtzughnj_YgnEa%hw6v?AyQ~xuyc?XoFC8yX86hey1qr;a*xy#a+kPjIBPj"
    "d>~0&&degkj)ZVBjj_bSO65R?cpxLd;Q65%o0v^>KIVjW0`h(r_OU8;Hh<u_!!UKXI{2;#_Zwyd-"
    "C+2sk9`u+|%0L*G=+l7P%IHsNyJ#c-m(%{`m<>}*W{b=E!@9xN*bX_?Ichn7I+waCxu3iHdpO=dy=-4E-"
    "yL7XKgM4M7$p&C9_Skw1)jcvrh!m^9N6dY=;!$7`Ha2=UY56wXOEi(dR}YiaK{4sI@=oS0?R0K7gI%}g1Dn!h&RwNw97Tw>g"
    "&q(XiLQ@xk)}0c_u5Ct(L;lmXbYUp}4tdvG9&SDX7Hn%xlfnv*y5GpaG!yt!A`lm>G}g%jtj6OXv!E#$P%63^MZs%OH^H<+g"
    "ryt>d_(h4YJZkc;Z><9_C@=vnE>@D_T9fh>9KrTdiNosHmMitny>t+$I;?>*&d<N4<9<$mjG=-"
    "T7tI%_z_*$>)YSgBT#1q6bLYy4!ms9%lu(M7dyHM7-uswe16MIFU1xk^3^c_phR+bk7HJ4=p<QE?-X88-"
    "xMfsL=@?PZymePI$j2C_g88A}*V893u3{TO`;eXITsvCBBpRK?7*oVARzR<g0}N9_F^Vds123RgWh?Ah(<<W>4E`KJ1-"
    "2k61Y!9ZwlC=y-)6j4920HpY@h$yN6^zk`zGBPfbh};Ud4wr|DLvw?-1Kfbs@Am1uBu|-ZvNPg1XRBsCV-"
    "B0f5Eu1gyhPhsGfFiV-6_8&8z9{!c_%iB+lkf+-"
    "wT3*e*8l`m{$?#VJG`D%fV{E>;_92UudN?F>MpI2^FWlpsc2JqvTQ$$`kTz{E*>1vBfyZlx@zi9I_0xrfuJC8|>{ITIUt#V3"
    "*5%$35EP^FH*>_EqwK@sAHE0gos{qeIU_@$lgAu5dY^5?UlP@)Y>+$Z!%&&?EFM*e-Z9zz-Ayk{a$E?kRQGahaXv_R%)ny4f"
    "5sEg&)t_3_o(=Ne31MLA5d2l+#`NBTn&l?(yBRW52FTqF3zkMjoshkDI1a~iUTvHoOcLC5I{z#Uy_DD5V70hmQk{X{uInMV1"
    "`23^!KiSfqCrcUOFg<?Hs?Qin~I$YqW=KKXzQPut3Jr8v9pWfxZ3jSOE7C_&1gNK6{V2;h9XCWS75l7e<=7*mF)@lc6c4^Qa"
    "Tm%xYCgAdu-p8Kz?w77x&fSh-"
    "_LS{~WrEpcT1jArDR`Ey4z^PLQJIHMkvB!w$-YSA((#hJVyC#D=%i38Y%EyHzsnQyO1S+v3)#z9<<MjX8PK4Wet|ZgR-"
    "GoGl~ET{f2ZdD50AQ~Ly5V@<)$I#iWa{0oOQS@Zhvc^=O}Q#a!zuE-PhgyJQnYHZ+qWYUoXHVEdwV5c(6-"
    "wWAITB4rxNh5Eg<#TCWSX4T^$m0^z_GzuMo!cgUONHF>h#6<kGNpJet&)}@vvW}ayk5jC8^E9(wnPS9C1m8}%H@)^ieSwJ>M"
    "S}qAlMv8BUOrlcZ9>Hh6mEW8<nY)>@k-Z153+-i;FmBTa(&O|j!07#Hl>phkqW+tvOYnJw(-"
    "b!IE$4wgD%djYt3j53bWC%GTxB55<(}=HO5V$$l^^qY{geGq{hmPAz~aF1z}>*pz=Ob<z^Xtm;8aijBm5}vDWR{_dj>ddiTg"
    "L#IOjaaBKsuU@778d%>2YSi^wy)#>eWE+C>_jdXZ9t!irY%-"
    "3SlqAUh`2NPm}{605}RLHm9$FbbOR$Me>3mvV+O*>F4PBV!Ol&$vUMPp?l`(qGW_(niz%cXwKdzaToATAMwVH<snrdLTRI+f"
    "$C)j_yvbYptumeZ^hJbKaBVUEyW;>iFjQZu@wCpTCm7p1-"
    "cYg5M5O;<#^s&+I$qt>wM!$@8poQ{Ba`A<hks%l22c57yU~TjrytCB|+<!0-iMudAc|q8X#ssn(%O6--4-"
    "`F=!;43yoKMx~P^&%{yjNYOE2rZ6mM!yn4)&GoWY!en>^B!V_EIxy^vr}P!{p7dhC=>MnB*2MoLL?*uZig}pDVZCVW4qR)V-"
    "S0T-"
    "XzG0FZ0ox1Dt51Tvpw}a3qAKdB5wq|aa(U^@T=twcp2W)o<Sam=d`=N`<APQYoAl@Z0%TKFSiM7PHVQMz+7ZX8I1(ha0g$b>"
    "!8(Qr_|k5LZt-luXrHOk*@^z(Op(1bxTJ}?u)(RQqel$OOO~5zJqrZ0RCW@0Z)J&Ap4dvngOT%KtD>K^jGuZFNcel5c`ZvOm"
    ")nemU)(d^|ZB_?X9f`P)k$C8HdX`+IiE7yPCUZxDLA>xiZ{rx4_MGe{<b(ZFKc^g<UV4<DG<av%~LLZs*$D*mhaT)`+E*dAM"
    "njaWk>Suu?x8AEc`drnsk`t*WGKgq~A`6!Ya=c~9hltVp&>%96H{>=u*7*`fi$&4P>kqr6=90_HooJNzA*4poH&&>6-"
    "!Mk9uYk;TaP8)v8Ppn+?=Z5(e3naj+LEjKJB)@@dWt<-"
    "i5^!1wd3HAe^wX+<!!{Z1!0uGBq;`nSoW1nuXWryq=Y?W<yt<9~sEG3o=W`?<%X`=BY@x>rE==DzA33QQxT~aSmbx@8($>?w"
    "3HfqaHB4K2Sj4SIdy(Do+dI8GK6a|E}1;zYLY#OT?^CDaq{tT^yx<EGQHDfPhB1pfs%I#VVH|T%qcN)47I^#uSf0N04-"
    "rUQgx1O?gv~lel>@^(k9TS`$*Ckgkx6xDP>FZVd*8AN4WqwhhTVQ{H91H{-"
    "1iJ@&0*<N~v;<!T76j6Pi~frKoj$RzHpq*`?#-"
    "_C&dH9JcHDNw@`ssZ>PbA;m*CU1S2VCXq3op4%9|k5WfwqZ*OE*ZUl*aGdcx^~OZ+Upg;xhS?F{y0);Xv@;~7u_lfIhPibl}"
    "xQRh<IQ=?SM|MIAgSU3EWUPOE*b{N~4B<B6*wicds9mw*xwh4Bt<EW##Gs`v4mE(Ts9_&$gmw0u)DZVU!L;q_3YtUzl0aJAd"
    "v<y@V7z1zo%l%dSk9=(a(<Z%RJ;woyuw7Co?09b5VeMz}n$H^>5s&nZ@q=0g)>^$qnSmaXbL5qf39_3~0<gz6afUcYG(>nv@"
    "Sd;Ym+*e$j^PYqPlO%NM24EN8n6?MeuUPK7N;?3*QpEtUryTw8;5HRX~Jv-"
    "PH3uN{%D?I30f}!b@S~j?AeYRz^OQ{Rluq4xx08ic{+G+dQ-lczQ;a;zmC5z@ZMSeN&Y_mnjk5z`3CvqzWH9cccABzTjnlwb"
    "#xAL477K)RRj&=scE_~OkCEt#P4Y<V_VdysxMkyu~hyJi6Y~GLph~=B_{w2)&UH4R`8u~<5%ak=QiRLFfT$bXa^&YQBI#luS"
    "XYw^qWiTL<{|YoVJ>_v;MPzYP<rHJm37*Jl<lp9tXPqVjBafaI2%(S?=uVV!5Zd#hziFH=fGg#om`*v#*}7pKp?HhHs*;x37"
    "jz16t}xK!xi)PR|^m_&nDD;I$X+cWt+=r!5=JqfJ$e3}UCg3I0*r7yF^^rTT#0Q1}%i<Tns6GDdb^>X#0aToP-"
    "<Ex{b81(^a9Kgn})KQKGON1<Zq5~C|1+Nbmd^d@u%J%fIn_E(5jdqdxX=x$7#ewY@RQ<mG79#+^k(`L2rvX?mSI66ANIs3Xk"
    "yPCO=y0xBeo~@p@9?YBLt>bO%t?SM8V&2!Db)Kdkif5`@>7MNR?yTyZ;kasN*!4EA)n{>-"
    "QPU^lkYS9z0{&S$9i;aWRW)THx=KM)G?MQ{RDh{2g0|FKa#Ac2R}l>s?hriW|Kz>kj%9s?OW<=*ZRi7IC8I4v$GA^lM;`zZ<"
    "F7l@S?yQ-Kw^k7-}K%z#q6}~w^Xv;vbM2(v<<K`9pfDw=K$wZXMt<3>!r)?ZsDHj-r_#vzUsd0KH^^H?(I&yf4P=}JGkPk>p"
    "bmnJ4V{C+GMr@Yg<b{^H|e(;{c+CAy2Qs?`WrCxtces@ydzlFGVB8KDj|Y3V8`S#&T(vw1#A{xLl+F?RB7F7Jnp<&+g3J4`;"
    "*2pyrSQx(?i_8Utgzr|+fz-"
    "#xaTc7Q&M$TS`@wl|T?6U<7>VvEhX(HgLAwK?o_>{*Tmjt!2Vj+nEXbAj`S^A2FHcg|<d%g)Wt;m(RqnsdFQvg3ihmHn12-"
    "?q&9!;-"
    "Z0FfTM6HQptj7#`|x;>UCgwOui<=DljEaw}>=|5SXFw~}8#BFH=$S=L0lL&B3(6OR|25&jY=1TeoB`#e+4oD1vWeNYc50KH|"
    "bXAEFeXK4OrUX){W{Xj!!LT}t}tZce!s&Bq&u4Oq1a&VgUtu@y+&UV&Dw+HME?Y-"
    "^e?KAAN>=W(%?M>|=JK4V9*4?JCZL%h<`z=AsB6Fs>vT3sM0zo14h6vcFin^p$kNr}gSItmvL*3{?g-"
    "|hE{tan^T$06Q3#24z1IbeHQ;|i~SlD0Cm4AVau{tncz+GWBd>9%EB_R@Y0koy=e{+ie=M2-"
    "#(aH2Q!wy3=;x^I9SY}L^=9<0$C!1ovY8F`XEL|;AEbBo(ISW|wq-"
    "D2diDjszp2c8!Y@T7xHs3LIHGMO7H{K`G#2mv5y;)x$AF5lVU5BmJ%vX<5wO7tSmFQFjS20>nm-"
    "j{9%9_YdOTE&`l1F0uf2WX3g5!LY(}J~@X=iSNtH3aP5*h{-"
    "fzA3$@@4#k=bZYGR))XAhk=}IZrE$!5;cfP#AzbKXf~D@+Zg*A#~3GpXAJnOwXuTHVEjz%A$k)|;<};KKr@We)AXhIWt~aaU"
    "AqCht@){Dt0gMFvKo3<(L(V=-bwx*>4v<KwUOPDmPofqxROTVHKNx-"
    "L?{&0<IH6}WwvI%hR48pfTxZ?qo4+m2ckfKc{7USnj)muVRf{5Iy$}yucm*cA7RiE+lWHrHK2-"
    "Lrcq|ZvK*wx5o=}Jbz3X@7yA^4+j+v-"
    "(Dm5W(0$x(_Vo1}_Wbk^z^kfwD|zEyrT4jKnWu*5ox7*|jjOtAx$}iX=5X5mHalqF_e?X4MZ^<*d;G38jV(}rQtm||w1Q%ky"
    "bM8+rn1G-#}b32iFmqbukfybB2e-TJcxUSnF~*c5NH-"
    ")r*irndL=rYeug%kR{#HS+SclU+RwW8_%3}r1Cy9bxQqvl)lGLz?aki+;|hQpRJJ8H7wG1-9S<FyfTA0@j=1#h-"
    "`#uMpWT=z;i(9oq(=)H-X?b|H{_n?5`(<B4G61=eTZ$Ubv9^w9ZezQH$a4G{IoV7+odK{S;`vdJjGLa1bEan87}J}-"
    "5_}{c8Ti)7F;ek%D=$d$gRsd3`^k2kQ7?OXv~l^PSc0cE7MW>J=$N}nns$Iy7TyceP3`NyND{r2gZ&-"
    "1B1;R%T$ZpI@^lbme~UKgZ2u5Zu6ZRoFZ2T*KSv)+vjfR{=+@YJ;Yt=uI)CtpS$L`vR!4)8qUKGqob#No2}fMY2{gX=5NL_V"
    "zHs6UVyLBMzJI6Je5;92EC{7D8|Ukkq|OUc1^06wwJ6C-xWb3zp$2|Ilq8+iRA}mPJ#ymHJo7#XG9sF>HF#9=r#T?P8-"
    "!!(;dRM=sOzt#3~|bJZ-FHx@T%*er4`xd1>ijeQo^%biw}iANJ0UOMugdIL`t)Nx53N2Drw$Mgul)=yJL~I9E8UI3GJY0KYA"
    "<FSWh0>aE3=Hs&6t&c?c+v-0%kbOV4(9ah&>RR=C5Mms6a$sO{MfX#!lk<u#?wWOwah-"
    "i!OhTsMN950_ehxrt42|t1Q0X4j4EMhcaSQ+2x2mhVCn6KHO6Y9U~HyLUYPl(@)nWmv8$UM}XW$9!2X6bAF1txiIs}B-"
    "g;ArAl;<)eNJAKYd&Uzr}ik(g;)p^P>6eQjmdp-"
    "L#Td{2&Xc&2xUgjmHgT^z&3Bz9f61=A_rTwm12c~GMJd1kJ$%>!yX7a;`9vJ{`!z%45*(!b^(uyhw8wv9GE7)I{DdrwH315X"
    "qLxoTVw3{)4Q5STjf8UY%Yo_a{`j`5d1}|}ts9-!}EHLde1<mWscFQsgY8`ETZ>?yXXL}C#q&diojrLRa>-L-"
    "W^Y$I~$@XS;9AtJMo5(iXidx55UYe8UA*TJt*940|LBqgsSoav)qUooO0R}mSdeJ!wwxTE4sUl>xj3sLca_^ToB<?O+AlxZf"
    "#Q(}pu|_ay%;7KwUxp?DqGCeV7%Ld1e}~h)QS)@&@!B9QW*9WYOhRBBYW!yGW_oO@Y2IhXEIlkoEF5czb&z$f^}O|&^_w-"
    "*_TBozdd|Ac`kU2feQX(R!9hpzm=~EKQxoGl;=Ms{DAKn9H_=nu9;>Xet20%&az5CoVTuezH!ww2WS0z+4V2!J5Rx|H6{6e1"
    "AA+ZR59fE*K4z4;7p?>I;4{#0a33=0Ib-|ZofmD?ziBV(R^f&EGx`F<ZiA0lOz@1Qpj8<_qHQ&OGFi>F&ArXj&8y5?%-"
    "g_i%{31(H#WP>A5E)GbwK8gH_D6?2@=uTa6r%27vcSN%eDKk6PhFH9jXP&%V<6Hs-"
    "l|Wg1nOa7!pI)%23&0;I~1^0P%4VS!56*f(9Tj9y412Z47~<@K0zP)C;NrX@ElhvCLzrzG^CK^|}MP68tD0)XxLiSJ^PraMz"
    "#$={J~INt_}c5}yElWf{K_FNjOTR$@HSkkApg4Py*W!%=-"
    "zeHmVauh%hk4Yc#IGR;>tPpwj^mCe!jieBI*hJ&^=9^oLvWxu4Iq}L=K$zXArNGwVSLxP^1oh%A#AQNIPfg6LZx&tkQO2J+!"
    "p^Sg()IxLBvou{Wwswg2kv5_msynVD<379zJ`7)i@4?UEH}JdoZTu2`7+-"
    "^r$J^lv9L7)T2I_3ObJ~{LS6Ex@rY5DCqQ0pTs#40v=uSmV#WQ&?IafXpu_0Sz5!o(jK)Mp}U_0?45l56Q%n=Ob9A^nxlb9%"
    "T7yLW8jqlI_Xe!hR%Kj&(__sq+j8-mE6{&Zqd7A2)F`7M^M;ZpE!-7}=Ru!v-)x;`cIhX^JV4pN+HS;uWG*-<+^+dH-eOgsp"
    "Ri;b<J$zJz6>H^n<v)=*ND8?t>m?I{^!7@3N#c_AV!61#=!#Gx#06bA+gS|OXeI)t=miL!3ZI3RLIXhG_}|~jExL?kD&MN|H"
    "395BHd%}5mg>y-"
    "D%_}Fq}Lke8suO<XvRLq51^ahHdQm9H0N7RS*lvESZmr&+x)<#?to5M+tJ@K19<Nu$3#arN46u&vBqA}e$!Udw%aPO*0GE+u"
    "P|*it|6uxTIe<SQEgM~mHLJ%q#C2VgZk0YiraFlya%!y>{M9VOfpEkShQWZT`-"
    "b=jg7EsGf%=PpzJ>&D|D4HicyInWn7{Ed*8W_%7t~+R?vOW4Z<P)NIk<a(D233p14ocG@dj@Osh<4^JFvMGS&iF`&yq{i*56"
    "5uR!-`ZXab|0$g{4eW87by_Q{WKWXb^Bija9-"
    "&rbI=9q7q$R?RlLr4to@jbdyEsh;f?^Wql1C%$=2s%yiPF^6Nfjp5pW!<C;K?8p$VvG2~M|=aPDQiAc%p3!w@Cm3t<bWQ6&R"
    "5C^{S9?DR(Y`g+IqT7u-k}!re10oZO9<H0tMGH9yYp73rr&OC^HGT?ITMGaMmx@B*=%gwu`nGw$Gp$mfMclrrPS-"
    "*tQMU0_#aj%re*f!4x#LG7cuD7^dn6;B|Bw?Jdn{^<))E)e>Ze1D&Y&Ag?T6j{F3TZ?g21<g3^y&KFe?S_DlvGg#M{6`99?("
    "=tF)>H?Xe_khcX{7sLts90DdZBTbl*A4%M_tL-"
    "9w=i5W<P%#6%s9&U+1T84*;D|$Rc+~KDYK}pO{~+cN3BmmW<WNY?IYN=<<<^Xt@VVZndO<esriHnIJ0pjanbNb{|o=5yRF@f"
    "4c4U9^;Bn-5#=IOfc8~9lo!gEA!MWu=&g?=3P~l<Fop=53nl_}Ggy6@-"
    "vF7%;jhqYs5Rt<vY_LCm(#XaMX+JoW;z(3f{XN{^_hlFhMR^ou>vGuFXLllHPcR$(%i#*)XcIJT6%+qbl7s;^1yNjbfyiKVU"
    "~&(x@Dues`;*|k?EY#XB<VGHBbx=(Dth7inTsWqIs%ft41h)pdHZrit37ka=Uyo@>y10wo>{=Vv)2GPZF&VjumX<ykOZ_i<n"
    "yGR=6!}fNw(6p_ZVzX8qkBm90Xtmf%h<=xX3+@RWXyUS#NDxM4^TO9+;+qw$1MWom6&4w#W|4w$Q(TbetWJAl;7H)G~krZuL"
    "fCWdJqXi`fEDbdStTF=)P<A3NTYUf}xG-K7>Rg0A-"
    "<zmqHW++6UW&A|igVq|BO_M&97$t4Rb3{9Ziv_1SBzBs$n;B!4!6V>&I1}CrjfEORwtvWJhbr4?He!RcD&1@y7yli<iO2M_^"
    "%;gnhFt~$(FDx%fIy6S#&&>FrWqH2XFB++wJ~mF7>^OX2o15#kYhNc59(*(?{!ICf9+cAtmdxziR!*mt6T$`_eMoXu|pn`Z$"
    "!+<Oc@=ti~|ymq_%jXXsd9U;35ZNm#~g8D=;6zGvRumYg~nvLw!K*{o@I730<guq*;xHw5zoeT~FOjT?qdZFUOtwuKHE_yLy"
    "(vWhgN;F?29=0l&tEB7?<1GMv{>))(tPgPpYCn{;;FEN!N?7B*W`rv9lyRW@ZGR0vv<MX_C;mY+l_A!lR-vfWaPbcE!V*eUK"
    "Nnk$?pIL;xni&#gQ#ehK;z|BE=KLQjo4&25+n|9R|kg7n<*38fdus+xw%%>fwJ*fSqb?F-"
    "FhUgaRcIr;*F6pl5&g%~A*6AkdI_q+EJlzHDNNrGi1M7@^)%>n`rY=^`Q<W>#$|7`)qN3uFytiB|Ux7rB<Fcx<%hDRs(-"
    "NO#lK71%Ch98uO|XvhniXPg2XuZ9o((sJweVAD4>Sd8`!8qr5X6C&Dif+xs-"
    "Sv|`l6bnNov}G3}2zyr#Yv&uDJz%=fK}9G-EYwH3<z%b5T7(ouhuP8lh6CW-Iy19_R&yN--"
    "7O!E<CR;z7z}T>+KPm%639B`L`kF(w`%x-ZlT-GV-"
    "x!z>YN8dJ|a4iASb!9w^Jv>6%?wfdK*_@4)n?nZvdw<sLwQ1m$Z6E!IFl}(i0l>?L`l%v6KfU=vip)v>T|9A8hIvK5n^3el|"
    "R*FoZWv0A0!beWa2Fn7n=h9iyLg_on6p3GQPTXAlRMcE_Q<xS`7Hs09oUT9>)tHaqad0(Q1wV$iKog+OfNL}UQ_ef_XXy!95"
    "*dl?Lhc}+5UQL79=iMo@(j6%Y(XX<EfFvBO}16mP9~OZm6k|<NRCS;NNR#~xFwz`t|?}T_lVkxc%tRPpzweo4m#3xUKjRlW`"
    "cPE?g(qZF71FuKn<Zdg#Eitdsz5ZwoXw`IZ#zmeP7*Fb4^o-ZN?PZzS;-"
    "cJl!%K9dCgj!ZCd>eVN_~GX0sMgxEnCjei<H8LNO)e**ZV(A>)WySW!|-5O>aNbMD-"
    "%BCm4m+umBVyxk${x$wf_eFaj+orjyuBtwuva9AOnaXbHWrbHUMt%peAWdcCq&p>-"
    "#aBg(g;TgI**93ZtWBUPmBUj2PrZk>LVcmc-"
    "+dROQK8zSd7&xAUSjpM`$5MT1oAwA&&1#3Mf!#MANrbx4F(y}hqz4yjU$W~i~>`hsiSF>X{Kq8X`-"
    "o@sk%vNx?=2aL_uaKi9v?zdKJjM7P_|D##ma@S^Y-UQguyPS$PmR?kq)?qKSM5!bXZ^1EiZISH$;3n}mzGyV-"
    "A84Or)x^_dLjZn!<HgP#Fq^!x`lsyE6}I{|lh!JcBZw0l8n^wwR~dGHaSNBH!k^!M~((3id&YJ#rxi3l6J8y6Xm8Sfci8{Zh"
    "qK`Jf;Iife7CE62T4c!bk^Z|W;;JKHy53mQC^J<!Uq>85M2lBf+`czRzaY$~Gk3jCp2w79<EXiT<Wzl*t#a{MDRtwfmW;>=F"
    "Y}Q~n2Gik7(5!z*7iRRF>XUkdCL7z18GvU#)8^~u0piUEH}Vosf<$<$uV9#Gcn$h&S7Iq~o_I?zj6$QpNHIPm4iKY>JmQ_<P"
    "lMJlPtVbJ!uRQZXbsvpR;0;Q4_0wh<CR?HpFs7az)f@m`;?0;lD!2zqq}6WcsEFl8Qg8`x2$HYTg=W(jCm9O6Rrp=;OF2r{!"
    "!gp(X*-_>aCg-wjPsd|In6cjk-"
    "T{Cv*tj8sCO<^v(1e^xyRn@U<5hju{>pJ{f))ei&XF$_#4^e;5LW$AIuP`bD@LAEdjb)oJTseKph6^HtB4y_HnuNRWNg6>{L"
    "aT=^j6jjSdhsgIy5m5L{e`U?kgm$2`%YO^kZyHGQ4!IR<YV5dGo2md*bLMN-XsGDmZYN}uxFi2ZZyF&X(o6?QZ-PYOg9{3LY"
    "15SX3-3{#74A9MI>&NMP=&S4X`X~5Y(7K=Ke$#!_w$+})aIB4Hw)&{*o-"
    "&|3i#A4ID*7m3#YDMOJ{1ul!(<<&Ri%q1AH_a#15ssRBkl<HaaM|T0O&#pHfk(f8RYjT=*U0qv}VOV<wMnUwM^4fb3ub+U9c"
    "S(Nn1%fO?y)-"
    "*HzZ_(=7q1eM9$D_e%F1Om|$j6147$I*#tJwv!gtPREqkM9mj<CG}L*MP;V4IZ8$60B1TSZz6w(^hIdM2*6Q&qz@zs$u#kOk"
    "x;}H+PDqb3t4JFwJGLzcsFRRDOe1@0Qvo|<w8~YRrHy1oQk4uqTZm+&=hMXX)bBFST@!Xn+SI9D0T_EiQT|1VEeIU*ifuKX2"
    "f1-"
    "mT0PJK7yo|sVAy3RgIJz&`*lCfMvJHYs$YMQxGR|L{>{yE^Q}$E~zKkFUG|^L>q)V1kX7Jb|=;w<{v=YSKwK213>3Lpv%z8|"
    "B%#MDbp%~=nb?)xlTz}RZ)#s9ag<l$<%&ziMpY>jk>+MHTZ9_+M^bzpQ?7M2CH&aKa?w!6_pRrwrIJciejBSD1U*>MDmb#vY"
    "E1^?4Go*R4iR8@krJJ0vRWICG-"
    "i4Kufy8GPBk)<ID%}Lg2G5_!pRABQ)wiG`lxS2&7p4N#0hmNAXMHLTjU?=ooZ1x&&Pgesj=qXiu~u8bih4%~vTpC=7}+c`3;"
    "BX@~^bDEkfc?5ENN(%Mp3x=qqlLYFKN$Hm7*MWQ1@k8p%wHDAW*42ZTG^9ei=t_|bxD`+n?6Y2%k`cEN{wxVs4i_%irb(sPw"
    "MmizGk?F`nWC{4qKt>^@NPQ#>xaq!Z72pr8?5y-"
    "RDMz|rGG0<wf=Ql;SBX1_&Ef~5siItP2P1^2aJhgGjOQQYHDh07`Tz;Ggc0}w@Yf+wJtzvPq0Ijzj{3K=O)y{doA{B~BB>?m"
    "D(NQ~1b*EmO(glC!(~Y>0A{Ku7K-<a28rs6oFbB_Ot?_kSr`&#2=@#63jBfx{9$|pe;d!o8_I3QdIxws3tsWxdny-t#5l-"
    "U&X~aXosschdJgh(1y=-Wz^Ijl#ljfi?Mz{rV4k3<z#|X|-"
    "tkZKm+=SiYw^weZ@i<talC3gHg7Mt1DDI4!=Z9)%zIE1hz0Fq3}G~6L>Y3%Px=%3CHevS-"
    "~0bRFBm0d%lj!>qkQEwB}vstwNXU|1UFk<t~P5rX*Oy;X?$2W;7hMDtG1PPvG%z(q8p|=s}tbGcwc-Gz8gP|AHg@{Q}MRA6~"
    "C<;pcClEYCmCx*eK05wM4xEXueF@LirZ`9sQ;#RXms1mG4KyNCVkC=>@Q9heV@zV>mn5I`$;swkMebm`>(ncrDx;`0YRUO}o"
    "kWpc|CMs=X?ex|4dlI#ZLY8Lm01p<pS{{I+3lF^jgncC+@IHl*tglH;82wT^<baR~pSyRKWU>!QPTC$tT<x3LP?BFzi6Mm<E"
    "OSM3HY_z3NRlF^Y0mSPy-"
    "_%_HPnLyS+I#se+JYCe5*PXM3En<&kDZmtinIYy!ct1QIH1L1AvC3zo)0KYJG8IW(T|Hm@SZ&g@)-"
    "2N8(I8k=Yy`Fs%h2X%2Wj_c-"
    ")k|@RvUvi?*V#ieO*k)1<iG+)~el)<zO2$TupuTWL1W0fik8nLpz{Z=mdpQu~4p)&q6pzN7+HCP+CpWL)=W1<W=DeV}E6JW6"
    "@bVm_3+w=1X`NNbrAtij0h#NFiE7`9axCwMWHM*9Vi_RVy?#KwCYi`K+;EEwLroJxr?2({|L3(Js`k)vnhr)BdUL3Z|oLcVb"
    "PkZ<>CZ_v#wzWvZvjI?4>?Tr`YcQFKwz6jS7wd<mjQX3NO3hSJTF?_xr%5Yc%Urylz}s}k!mb2gw5Df2qK67CN;<X=;3ITA&"
    "^$`jyD#;R_p)L@n=>Qi99T$-kuX_|`~2n%D)v0>PJz*{@8t=LLz64n*V#UN}SXy<gzpK6x+H`RG1s+@!-"
    "L5d7f7!^kVgM3DYAwp!DOd=a3eJDvwCWsG<4hZ*i%h@=4HcP|W#r%yK0Q<B9+(ZjF2><K8(+)YH*o#(GZd1}!6;#7j`&92$T"
    "EIsG)!Woh)nZLpQ(MzP(+hm}p5V=^feC4vGwKoQu=<v&v+AR=jq(C&Mpr8uDj<;Ib>zR0xkv=LC~E<zyc94<P022?KwL>wQ`"
    "nw6lYN)fkoAx`1dtSsc@$`(C7c8-"
    "^&jJ)V`Sy>+ln^mG2md8ltYzUln<0b;5l7Y(*bc@QauJl@=^6lbysx^D5)QqmZLhV{7orVE=4WqA_ZG9OI`!?@-"
    "3i`3z40&MzRdqbg2z=)sSShSSju;Iw-s(pmDR=V_7`bY%oJ6^B6n^t^>Pa4*d8(H1+<F?m$+`U5ep~<BCkw2N-"
    "Dzx(mIDen4qTo>HjfD6^C=(evnPv>#f8veBc8-xLV={t@|hq$VN--"
    "+z=WE&C>2DXk+V0U}RJZit(M6mK9pDwGSuf>E5yEE8)3GYwR|4mfNY7Qt_zGti3vgzP>q{vy30tA}hwDDsrNn|!)_i~NNAvi"
    "zp}hWw)ZkbJFtqP(*_S1y!aLnb5n$ZOeH874a;oi1%8)dCeP2FZ>{PK$es^?;%pik=C(2%iWF1;6v(vMaMzF(b?}co19xmV-"
    "Ok3C)0d0}lDm%jq-"
    "1*Wz1}R?_{_Oqp4hFRLSKDr*jQrJ5`yGsz&?1L<aIKWRex3A}fqge<utULx)$PKsgidC??MH4#U2NZ3s%6|NWL3r_Rn{Qf)("
    "dm$5M&WE$%ub>&tfI2|AkP+fQ@BRx2q(6VGaDa#+t|lG|-"
    "gBFHk9eneop`o*khqyREQZ8qMPo(TB1lv&+$kI<Y%cT*slxMu8G=Rvwct8`B;Uio%xlkk#m(h9Scl*cd>v3=8j?b987COa7~"
    ">d!Fq-}sbJSPvEPjDtzMxF-Lhw%TRB%bKMKD&-"
    "P=E_Q^RMx@@h9`U@{9R6{|oN~ZyK*DkKjGvPUYrtpK*F|9<qhZ6Hqbqg|V8^ol(NDGMJ3l^y~Cv^v(2)|KHAPwwSw^`-"
    "uCC`<+|PJ;~k9UC15D?ZU0W^>fACH=JXf*_;j>FXtnBJ-Zp3!XCi-"
    "Z|$0Ca8*^d#{q%6hcoTH&pv0LF@OXc41*xpFET_K4Kyl2jDSo*nn9#RB@B-"
    "s1fn8HP)L}<Bq&Bi0Wl~v7{UyJATk>RG6x!H0TC3^yZrDzysEBO^%_a6y8lzBZrxkA>aKP6TKoT7=iKXP59|dw{1z+$>0lt}"
    "1e$_aU;|K&S^Rq~!mlWMlsgJjZB<dPDtnb2rMq$s=fOPi90<VqNI@hwk`);rc{ws5(lgQ}^8fv%mUOsvSv>DH@xJtIzn}lUU"
    "+fd<zb^%|gH6G?0EhL%PT{~XJ<JK$guBC&VOjWq^ob!c6Jj!BX2wj786A@x6B|<^-"
    "6aec1ucTx{ugrkuHhGXW4xMPzT3mS<cxBziGE_IUBm8f_28{ZvOZm|O1kQ)`;<(jqoOJ$_;a~q-JPqaJ2Bo*-"
    "b;S|Z$8mKm=dfEz74JhMp!RwEg9)=;lyx$m>-seKg-G7h|yxINOsy1W`>F3Rrzfitn^>?8~SIw`QB5~y_dP2+)`(}L!3-"
    "eRScK=u3-tTkvM&bc1j(nR#P`hGJi|~N-_Qdzm4x!6&w+l-K}1N|DOMi4}yn-"
    "9zj}=6RedUR~l3bSy(4*5%vsI!ztmca9)@dW`sk+HlZ4B4Tc3U$n+cg*S%HV5HD7`$Yi&fTkNDc!dWgFiVtna9%X&a_n7;Qn"
    "_6@2EA=t;grva~C04nNx8g;3B)*&VTr5txtG(L(F#kjUpnu1Yk&N0k7%cOd7Ay=t5B3IUf*V0ua3{DH9G7)BE9etAL4n`PKj"
    "%&Ll053|kr_Ph{^Trmo|LupuBa<k+70Zb(nFH@P;-*;g?2|Bry_NQGE`}*+``-"
    "NLh0e%@ZIgp`l6j%)0^#`@?5{YKh&S>FY&+fcl*cu^ZqT_H?@O@f~G;E;QjyyrTzwgqTkXl_1^LvufToV?d+;<q4SoLATwAj"
    "I*Lp7WLwyCEZdsM51H3l9iyN2nc7s{qP(ayP;TOUoQa3vL|g~o{T(LP&T}%{>u$U^*n7uY?iF|kWL8(aJ0A6G`Stt<{n|eBZ"
    "%HP}^@e-(y<&HQ>$*FgY^Rqbku%~0ks>^?*G{t^uy<I`TW9$YUSd9Krm)ZSU(_enqsmK)E4%s=SxJfbPZ;8}zZ-"
    "$nwW~W{I@E3NzUXGS+3r$zwY$aL?;ddvyG8Cs`99r!&aLg9cIG<mopWM=_?u`Us*55!%TBg!d!LnIHM2_i7_RZTl0(wiDq2e"
    ")CvzCAR8`jCG~5{n_$u0u^3bf`^-j)U-"
    "pvj~x>zTQ#Wew)7^k80h&&oOH683+5<A5_(O(ka5j)*}Tt<H0%9F8ou{`TIUnEJE^KIr(6PgRy18g=uMn-"
    "67l}^eJI9<*~)g_6nKyRSI=xNjx-"
    "3u3sH4FJ5Nl!Pd82itXw>!v~n@SI;YL`f&8g0c}S9l(Omk;7CIpwF!Rc4ymRz|;_jc1M6L7GYteUltDmZ=XZ3vnx1K}*nUs5"
    "7dA?n9+;KU{YYIVzPTvj*lu^Mna_z-"
    "#juZtxrC0W;T3HUG;*W+~ey32Q9t%IdLS=}tP6_M{;_Kqirfq|it<*6JIT6kLoZ%4`2K+yg&`Z^A(^2`0b?VR;ZnE#outB%M"
    "wFPIu5v^b<OT_NI^0TC_SnM|O~9WFmQ<G$GZ=0b_yD$8e3k`Y4^~6SU2E5>n85$%3t*2XBM#!Dg@$ECSQYnWL_$&*&w(Wz;c"
    "h$!Im>j($Nups&{#>f`lZ`XjocAJ*n;y)-Vpu7$b*&4-"
    "QQ1+W5)1ARez&;SSk!LN}^kxCU%%`sJmD<3FdE8CS#$_i!LZ$7;lzYDWLb5I%VjeHz=FY<b1XrxypDbg|Wc!kU&s{dSV={J0"
    "|-Bp|t@sg?Eck-RXPO0;=Q^f@?c9C1nz3p6ajyr|U8fT6(R(f?ir-"
    "7q6KZuXSD3L6h2rQ1<tL^c2N87NAtjSgj>j$1Dci)+28GD#b*GnXSe62jAR93d)8MqH_j1BxxRP;Og#pl*Ap~^_7Iv+_F&vy"
    "#s`IYmjvrv9A!s+3(a6+e=Q!2KKS)!+?C!jcKud_4l6uYr~+bWQAd4hF~&*SmD$b8n^!pi6X{qJ&a`ao%=T)|)B$+$aiB(u1"
    "N4*ssLH`J;lwh7_1ah`XEI<LrMsMF6$lC<|HN0r`PC{~LsNgl046-"
    "gc|>^JS+(hZ?~*ji!@vFcl;(!mpXshMu7l0eqeM*2JI1!b(Hs6w2L2jk|L;h)g4|M(f}|E2HvXLb*<TpSYr5I4mg@r(FToD@"
    "YOPs|l#M0ZI}G2({3#m=z1+D&ZLK5ebDrdhqMIO{rJ%TswneoXqfYktTA)`y<a{vw&YwQ>^A!Y|-"
    ">tVtK&g;t^Ldq5x=yrq5E4n=}^N_3THTUq~}D6>oK_4WdLoZZd7-"
    "#%llv1VAqtPWNU8UHpullPYHep)(xXY(4H!D870dY)uxKP$bJ8+a~G!nN?t-|h-"
    "#qEV<fx;K4)&>U$&$xnUlfp&k%tZnSNHj?zW%lcT>f089+_3Yxy_ypdQH{lUEO}uXoF&ml}*?iW4U8Lh_W!i-"
    "(+7vleWZ{<h7TS%LqOqt4dK|?ej_%zKmdm>E<6Kw|TJ@|LOR=u<gM2+-$j9=hxyvt`-"
    "$)9aCSz}Fdgf)eflX#lGsbq%k+ddVPg;{4W0Z=NG+YB0qN%7aYJmj034f48wf3HK)Dv_&d%_%TPBLFNUorn`c9ZjuWu9f5*f"
    "RDudy#cyb=iIFC|yC*Xd)%FkW3&Ck#CI@W4m6c49AyH7V3ahbQ*4ki{T{rGVBFA!t!yJfyPntoTR`H=_>ju&7osyU)qU2OkG"
    "+=PLQuj4jDl@k${vMpBRIT8pbZYzkWc2%4U=(um4K;-"
    "|$%&FNv@UyaJAcz2!`UDcS)&#h7n=Dx+O$%rV|JMjHc+&PEf18$as1B^AD?H`f2DeV`?3JJd$F8kz|^K?QyX)`P|1O)wm!fM"
    "+BZRt(oK`K><}D<jo?YE`X<7N^zMVl_*vq@7T|R41!Xsa4f1B_74W9pEj{1=IyPxEVPW*&o>!Ssz*ThoQl*z=r>I#kW*1sJ^"
    "LsrAnLRYn1+?imH4xlOVG`Kfv#|9<$n6t*nNYZQYd4y_}EXt$9_x!5n5bHFfh0TgRre{&JGIkL{sZw7c|=A~KHDBRh>AMuEO"
    "d8HUeGa(WC^MaQIL&xEP4AAAxvzvr$uo|Ty+_yWF|Pv<Z5_MGv<=1eouq~;~IjpeXc*%QoT7wB3#fp(yf=9A$hhU6Pvjg9(t"
    "nZ-rv-HFIR=iv_c5qt-ZhJ#^pIe7PNI^EQGGkMhHcg!L)TT+N(9%QT86qdpsWrUrgYiK&{OgTM7rjs`0M<dIqXJqTklq9?#r"
    "J*M17kChU0kh#)nL~G&SWX18h1M{~nKL9!^)nlrH`q!xmi1uGn9k18jdTVbK%3DjbQhUM5=ohK_GgTXdQW|%QWt-Wo|7wa1g"
    "?=ejDme&XV?lhgyq*Qkal6Yas{&4Al86YVkhVZI)}a{*Psr)MRt=p<OLE(&KrwlHQm;;b*wj2E~D2_ZS+0Ng>T4J_zP?bW1$"
    "5BEZ@F=kUUH0(ro&&jQwG1(;MU<Sxw%N@y8Q|95t30FGv<Vq)*gq>GQPj@B&m16~j4jAZ!ogAc4Pt3*dWDQ~@~Zv|f$0CGE("
    "gq%L9Pmhru@(a14UB@@;%uIPDss@_CDt-Ylo?XUO|v>lFv2{Qhx;0VYE%fWo`F36~0Pm0H@FKPR<%DSZsUD0o7N3@mN>)I1q"
    "M9Wj#sN2zU*alXH+hy$OU?_MNv;*;=5r_p9-D}ctoYG6_tF%#m#XI0$kO~q21wTfLBZZL-"
    "l4f%wOCs~5cQ~VpDypcW`U9x8KF`P|=Sdm4M2?Y7WC_V2{YfiglZ(a%V~Wwuu#J8C8+v1Xx0awy!^!9*%z|BD4R{Bf09(K(U"
    ">=wX(kiTX$7zP%S0AH~(7Wq#`aiVUny0;n+oQuU6DGkrl4CD}L!bbx0Uv>!3Qi#7)Fdradrx~+Yo_f~|BOwP3kOJ=tpd-"
    "2ePEr;U>=xW;b`#R=?G3x^8e@mL%EV;D^(f+27^AJJLn2JgJ^F?6;)JGMHN+4QAPDf*S`Q430vv"
)

_HEIGHTS_K3407_B85: str = (
    "c-rl`b#xr(nkFtwEp-"
    "<(RaaFPG&3`US}m4LF~!WxkeHd7F=l2vhL~B7nL%b|W`=mbxwF6Bo!<`JdndUwXHVWb_VIsy{C@94a*M$A$l_R0=Iun=<mK#"
    "m?wGuT`ELsZMQHK6;{9d2mgAQnRQ_UlK?PL>L50%tUCX~NmtU@9*{;Rk6_qI*pZ{BKBByq;ULqWS7g-"
    "$g2UdAC?tYF^tH(URa88?0FHy*4>**>|gm{2m5Zx8X`5%zl$adHU&w)s20uSO1=EB_Z8M2I}>Gt&XoG_<2?NsX6)F!EkR66x"
    "tnagEL$}BE3s?0urPWWu3V(d^nnpm0zXV=IXpSv^feE#`@eTCDDDiyyd?o{?{S*l#DT)Z4xuC#31ve$~u#g&UH6<P}J<n_*d"
    "k{wF6PIQa6j24HH;09k!&s}Fz`$J1z(@A|L?J-"
    "p)#Zz_^9hLHko7gGQJ;5^m7qmRO8WAJi;d@XyXfw~rTg+8+XJud+L(@NTZlzUA<EE9SE>G=~T0J$C%BFrUbG6Jo{|}*C;hgA"
    "_7?jy5aWad^{w}9y?!>%_`2z}S6pD-17ln#v7e6S*$}(kB%I+<0T70u8T-"
    "3g>cR{m!cixqpdfB_OcnMqFA9aSI;Bnt5kJoj=-p=})X|%zt+oi6f6v_89BdIoIb-"
    "WtZS(GK5B6z?r;;%%-XiwxSoDHvqRM2={8m|@iWQHr_BFDx#nKn7CahfYFHSJpJj?`(XT~e?3=+NZw*GQAt-Z-"
    "A<khL@UDx1x9=Q;A(f)@qL3d<IqDvA^jE8bMRzxbEp{>Ap<jYYDeMuq(gdgs^4V{_MMTazOb`{H+_Z^E~O+x#QES?>Fe(KeN"
    "3l`&g?R8w8`T0WAs(RaxCct@<U2o+WmOyu7~W9Ss*EnER!0TEDN-ZO4p?ynh^jB)8TI9t=2rrFbeOFfo4FST!Kz0_zble*GZ"
    "6kHs77cPuWiQS9G68*E*BulgJ=iJUck+(3vUO}0{5ryvx3yOLajV&5jRHKMrG^bEh*r;G^{!e+sa%<$IWsl9`B&x+nMK^?Z2"
    "G{v#c{{lM&QG?LmYOEMVUxCzTBbZL8_zVQ;-"
    "n5YVb?`wQG4O90#?wOe;PHSeUY1R4!i_HpeDR6Tpo9DdI_f%hvM8wTbkB6t$dm>?OW=F)FR)W02Znqo*lU!W#X+eS0+lc-"
    "XzQ9ywACwyC$z$KDS_W!H0sv!d`{r3x^ffFQf|B6c`Ko=Woh8ntLE;QFi_0m&Cx#2eCl3b9icSk$<`OCwDJrJ-gHT*>u7%Ro"
    "6%pQ3(`}*bDRl>0aW3WGZ%7><|wST@t#5!v&Z5HvTa5HWEXoz_%bHKsqa9b9z?#Th2yK7fzfb;@nHyk~Su7f_G@(NiZ`!E^;"
    "YK#;asbN*n_yc{%C1uXB&&4a;{G>?-"
    "gUjww7=_`L8<;l;vvg@uJD3c>|_^B3l=&YhmqC>u%6Ou(6SVzVPVL;C|IzImSZuAt+-b(Gm-JfQnt^FrBIE@n4SHAxu1Ebbs"
    "$BD^Zl3EJ|vqXM)RvJ!^i=FkzIoi~(wJ;R@I8QkTuw6STm)AVU?Q%|I>OdXQiDD`{qc0VVW4D}E1h`f)w<1I6%CAMT8Ozz2E"
    "l`}XuJMVE`ul$$!6$>U5Y%bVSu&SVEfwf>;z9YY1-"
    "n!gFIlpGlOjghOoY@=PWjxX)G&Qi=x7;(?)x%M26I#w0N9p6*531#gx-vC$Te^mrF3H4ti8qT<MHPgz1uys!{!sK9;z!27cO"
    "f^_1H3tw5lcVH8OX`!@HnT^7N_+|tDI&|d*uoEe+(=MUI`%)Z?t)AW_)kv)x_Pb3(1|?V{-"
    "~~pXT<+dzx32KO+C<{LT4`@;m37^0(*t^Tq&-"
    "kFsAR&t=U`RLy)CYZ^Th)`jW^#sieUxVAW!+a_9io2nZeI)Ubna=Uy!JBV&C?MUeG7LsMyTXBwfg6NjeEbJiI!x!@#psSFlu"
    "nztXs>Q9FaVdRhdUpC(&MwXvP9u(+lg6p->Em1LzZggh8N<m)gXr+s&j9DX#QLm>$@<xnoQ*lj-"
    "1WJFyzlb5<n_<%n3tdTHTS1nCbw5k3BbrneoB;P&Wh*9E=B5x4+k}Y4!$LxQ?B<8*iKkAW|fiA%e1%}RSM;NR!D24*9kq*0^"
    "cAhBl!-"
    "SDZU}niP{P`3sMBx{BGzxWGmd4*MNI0qhp3H<9zz0^akm!^e>zvoPF*#zK#Bu0c)sUcyMH8^my!XoJhE{JV|{vC+BcZpIjzy"
    "b{;>!QU0v_9r-2sEAqSL8}qm3+4BbE?#Q{EeIdCqt9L@3xh$rLb__2Mp7CGvo^kJRj<6S4%a|7!BDzv_L**k`KL(>#5iKN-"
    "#f&&#G(cD)$PiTEk3&llBhmvt1(@>#Z#y@Q+b4Ysry>UdnmHw{L0T|Pn07aHdum_zQtw4ynSeD|In*sYE3zeeGWH^#n)s4<l"
    "(j!OGCMQpN>0PvQ@N(RW_cs>Cgu&utC|PrEy~s8_Rl$x{WAGE>tSMdW|z1)HY36bR|`({Z}%Q^pLOoB&#`tlXBt1~HffrxaK"
    "$mUKOK`wh~<)-m;|dP{z-IQXcD#*tl)n@^Uw*%byx}4ghuc-"
    "XB<thl%ATto70<<<Y1ipX`9kUq)~2zx1z6|e{5hya8KxF_)`RlY2)@xb%K|5HEU+FZ1$b(W;thajJb_-hvbgU?VVdG7s_3lW"
    "6l|qeK{#eYO~~tGMW2hKSV{5F`;*XO8)WQ-"
    "R`^2SN2!d=jMyXt@=6I&gx>NN&bzwLLDc&5F7Ak60f8uRw9PQMWUg?lLD!r4u39s7WoZUz`t>yWYo*Z$k?9V=`XK+lrxpnjM"
    "K~2$ur)&#JAIbGH@|?H}p2liIOoYo}PIxb3>wS7MWa;v}8}tevqxr$<L{nlgJ@+PG@(?{w>)$S(25KrA}BfmGO7c&5>5&GND"
    "0%&%RpTrS9iWl_THQ($d2;&@fgvS~E;FQZWd;`ba8UI*2SGV4^ZU18h}^)fUed-4v>XwFQIu^MSu-LkO=eNFbXtnrEmo9;9z"
    "b?~`7fKG50TJ;XD?JKML=KQAyhI3qMAJU=oIu&7Dgk$Ed~XoAX`ob@fMYI1yXb8>%jTXI^mZW2n)%p$XTBo1VLiW6}~42|9k"
    "uM0H^asog3DDN=$OJ|;AtnIu7HAjuD^dq%P)rXYV<u6&3IYMDnW$6s^E@3Br#Mek3Vpgn`c!B7m@Uws~K>2lH4pg1@lsko+;"
    "J(S&k})8oFhiVC*}24B>Urm-"
    "{JubL@cU4saPvsJXt&s)_^`|$6Gd5q<gR3m>>JsYa+c>j&5`Dsa+SHCb9Ur3%6Xh!J9~BVcGjoFhs@IWlvpx)I2;U32psV}_"
    "I!0ccO13NwbU}D8CGhu)W;N!WiRLfQWv<()7U$)RoqZCOL#>f7L?;pL@y#bqz$|jy1|q1s%Lab|BbVj(}82>yi6-"
    "eo0`@<Et>Yt@z}-jkY0-"
    "~>Mt9p9c&V65^ff09&Hh87|+in6BiOgv((9DNjAH4_SWqC*`KrDWuMQUlU){EWtHUGtd|Kqp~~dPuSI7>Lg8&eYoNDpv*)hs"
    "t>cyLzNN%8&QM23Xbva`$i3_XY6F=^bio%$u3;=zOFTn#T8IiO3dZwGQ35SMet;)HBe{b!zNRluubVDOKh2rLY0rrP#*cHfc"
    "lCFV^i1>4_09LM4*U{a6IvNw5}6wvA8Qv6X1>mx33O>gmNwZlxg+@?`6>A}c`i98Sw49)t6o+~f|u}TmW$`cbkP^#IiWysyW"
    "imJ<=N+Y?GW3IR)d)_qWUMA{i-F3-m>aU4t1AQkyVMw_<0E>sfA4t9}>Z$BH<9hZvI1*i;~Db-gIs%cYa2djMR*6>4N~@>GZ"
    "ptEA}1E!>(iQQ=XIF1HKaf?!eaIy3peA)JXqm^%xyL9`Bf$lIWLslE}^)khL;vXV#XinOQBen5<tC!Nh{h*Ku3CV(j~9LBtq"
    "-6r2_a`FD8To}XL~9Ts~N>j?8A<4*kn?IHCE<ze}+>`}TOwM+VmOppVKgE)+5OS)ql#jiwGQ9WT_!36$z^dqzaWX&1eT<+71"
    "d4NHlj1TF1(#O~qJ9avEy0*L5dS-h^`MUZW1S$t}LiVsIay>F5S{!>2>lA+$ub#Ow^I0a7a3<^tB5^-"
    "+Ze~vA$#_A0QS50{9gRkk;3g%(EB<M|nD>Ocrt6r)YoBPnVb+)$8OH0jXl|=glv25meM3j+?o^2smVQT0CXVAAJSpjgtpzUh"
    "S(q;Tz?UH_p?AEYJS*=cw;wkLu>E+(<ct(B{Vc5Gp!22cvHOB&i+3VW&k6x=P#n4vni$TET#Ph~UXJF*rpIo?u(&fGj9cQ|`"
    "0-fZm^`*PDvkaa*%^Kr5{1-3CQ!zI#XHaQy*t(QlS6A?Vx=s7Og9Z4eGly(^*g0jQAs9an=#Aj_f(P^DLqZ1WG*oP-zIs1$u"
    "O@tBvK3c=s>sxG>s>`(Yy%nGj|VnAh(!nw?!T0omE|R-1R-"
    "Ryw!Z={h0xGP#r?TU&3!Ax1uGnQSmIGo!t^|5_PlIWIf3eClyI7`7~=)R<*2KiOPw^nK$B}W1pfoBTK^Hg>DC``B!>hx^b7v"
    "p|JgCK4KiN&(z*f4N|bOwRBzSY2qC&0WaMNTO__D$`JX4?FCEuw^2EokF<mbLw&eiGoAnkF9uBC${Eb5!jW?xrR}y3wU2NNa"
    "`t!ia(D4`^fvQV_2&j0K`it+^e}t`C})!x9^V`<%G{UfObkfuO597lOFT;)OH528LDDFnxg!1|CXH#MbmT>7MX++<lCRLa*n"
    "P*zcbIKv3uQ_%oYqcLH&V*w7np^VTiSpeM(o7jNgR@v*fjA0kmAB187<-;L~nvzG?&+vdo80+hCSm-"
    "`o#3w>4x;DoXs4yHNy@&$~ZqdpSUi&&v^EG*ZOAq2Lu{`+cbyMBBvswqJh|%SpE39cr0^t=7G#7nV&LWW}eKPnwg(@EnX|WG"
    "X}>Z(eEOa!DXg`=2P8w#Z%e6!uir}vz52hGqo}_)K%1Es+5Xv>=SwnbwK)&3<9TIhd-BSB$cp{;u6tYp+T4<sLZd7?uEMXPH"
    "|guCEOhu9Ws0wU($D{4@(zWY_@Xt0!Pegb_v`c+;=?3y&HT}{Oto}gBGyQJ>f19I{I_eA6puO<2B;r;=ja8;#=d><4xky`1)"
    "8NHZS@<;)#48ZXT)=j0PZ(HfnhuyBa$W+V#LA=bBC%p6fVTTCG%S<aYKJt)XjEv!yplE!miuiXW1sO2Sxc@l?^z!cCwDUxGV"
    "A+j-@AFM<2yfgW@sV|+%9zp!VG$!t4pf8w|aG-"
    "<hesHcs$*r)Kn@gE6H3RVe~3C{{UBC8{^Xs_s@XqlKH7L0ko8{do0jpjv9M+ze=!|y_tP=#QPKzYB<SH`=;-"
    "Nwanj<O@RA1x<MM&OZ)wAa)bDx;#TOu&B6Os20<2CB96XYxM55Y_Nek{#Fs@fXoI;RC@{q&hqWQbT)qjd()d3GO6rH7?6d`J"
    "a<+?ri(bj)9jy=9=Sf@5%CFzFWRU{<?wm;LM;ov^a!?JA}7~--"
    "p$aa3mJ7M$#ik!+pYRctMB?bq($beDSONE}zG%@O*R~at?6V?I)~tELTj`fnu_{A2nN5ZxjysH?}-Gk-"
    "0@X=^j9jzLGw&6R`rnD&a|3j1hkk?m|___wW^{J0yilc>Q>Jyma1?|Aq3Or-"
    "%7~&F!!|zd3ig2Dr<5VDBz(W8Zt<0RM0PR)NC-CRj5#BDgZR9em4z1B1oE-vYA(j=&PX(BIs*+<VFM)s46z*JsBC`x09ltK7"
    "23RM&V{-"
    "#~X(<53S%o{_JWab;E6rOX$)EIp07AeBg~k>iM8@t2Y`Ng3>hs5^f@@&@h#i{VvJb<ou>@}}|X@;(}M7M+!_W!PWZ&pNg^XS"
    "lk%Yk2%#)OXLf!#^g_I#@oW3%>xKSrokztrgn~{HSJpV0=n^LcB{nJN_y*ES3>#7F`}WAHE$r8(bA=>M!FP=6UK0IXl`%fF?"
    "Q6SVynZK2-grNXp*PZK<)+mE<|14B^0QOL}8-#m7aT0C&m@8uQzsZIE>6IM>SkHKSdIG~-"
    "bEsPwAoWcn2jX$+VvS&FS8o6?@{c;YzfT<RL^uIKT1xxR}a&2<Y@2vVU-"
    "q2Xa;WK+Z+ofUl@^~D;*I>&yD)rnbSH=})`Y0);3t>IT8Bm@Uv`M3F6dow%(T=yJddwc6x^Fres{RnMGb)FKFKVZ7kOQ_@0G"
    "-;4*P0Ya$N}hv^Szg>tG+Ve<u!+AM<-"
    "+TD9NtuJjC&LCrg8?AaWQ>%dP+)P{Q*;B%NXl0TU&c|N5m;{J#+o)p5$rjb^G4=_WCCTss;t2jiGYkbKwe+brDW9JK8$hH`+"
    "VeIO>f)j*N(4k$&OQ5FQE!lYyXL=sW4@;}*F_IzHHnt;5VajF<Eew6E2Vl~?4YY)|GF`aY$j8i0&hN~95Xyn$pKwoQCf^h)?"
    "jaFw5mOaQOkjK}3I<9^R2xR)}1%BY+1&-"
    "XaZ@YvkhI>gr1Uf+@Fq+L&3o85yvWxa^+ly9oPav&|ZFz5wHP2r&cD+c&eE>awEN75oY!VSaELrp>@K_nOnRQA{K<#;L2Ro7"
    "6b+_A(awRSNdGx7~ty7ropsyT{HvQF%J<^}DeyHJ~@??@9_gBXqPl03o0m|Cn5r3haj&EN%)6*>rzih-"
    "9;;#TEK{}+3T4O7h~YmUth-"
    "u<>?qqCo@&<%O^dIoqCzE{2(AS3S#M1xC$si6v?VWBmlec)RQ{!|!x9UK{igPj9M{ir|StLUxhiMbiq4aX#V%y!ID(R>gDxB"
    "-AYm^xqCO`ang!=7g3OmliQ^-"
    "5}y)+MJ9NAXV*wZw&4#XQkL)PU52uK|t|&@NstUKZ~+ZppvkxYIDr?6GFq)PPCb9Rr<7*IU;rcViFV`?EL4cfgnMFZGuRlno"
    "3CtO0yK9oQdO8u&3_51jEg_FwlE`(}Hudqf_q+v{>TF~?ooDr*Bvnt8TSXPBuIXj`ebC^?GjGLNh`dy-Kx?dUDkJE>FJmRw9"
    "+#LM8Agpb`9_2nN%KET}o$5%jAAu&|So5ZWZOZmTMoZ+gutTk%m+7H?LI{ePN&fzY-"
    "d%fH1S>_RYTY5KmUwbva9A7ox_r5}((f0=Y8>)LBdpdY-xa00ou6@pD4#**}b8OEnd(9(E`Nn7ZAv!`k8l<9Hiahx|*;}?Ey"
    "98)a1$qK?N=itpki&_M_+iNbY@S#usDk!HKEmT+D|{9j4^@M3aHlE%=8QK?G?!X-"
    "T8G*K_Vf0pj=PRp&b>~#tDS3|>!AyGd)(RXTzA;5a({5`bp7aJT|YbB&P9%NM^*b2+ppGJme=MNrpv}{hQa!T?x|*w8c~f<4"
    "3R&Q70Ony2-"
    "||$O`~)bYNqrCDI+ToP4T9Z1U6l82z`pQLQ;_Fa5kI*?}G+IWud#u!@8)U$QU$9%(u*IExoO|Hi7+|eY&H8Q{%esn(eOT!Mz"
    "tj7jEZw2CfEv2!0B-3mp&1!d1gv!UMzI!_~v`@S#wh(D|S**flWUzsfhu+r{H>A9hxDY_X+Vv&^-"
    "P4fM6NA$5lGoU9HzkXb;Vpgu`;(uzQhhTtnCN3loZRB@W<t>7&GE!-b?PBHHucL3MSy`8ZDFr59L95-o;4X2H7O!v*ZEF-"
    "K{ZLIyOeJ;RByUw~sx)Yu+o?YJVKD+;vzfs_Bpn7m)Ff9}dH3+o}H47Dlu+ZLM?cmiwPGGEmpYIBApc3~;SJZjlUe&hQ!Z+s"
    "`o9p{&`>5L~>&w5gF18Lckv>R$0XJC%WTUzGKFNKo48{?^7oHT9AYr%@^qx0?XXBmbj^>u*a=H66{`U)ir)z8cXyRL5SoT@R"
    "+P<@k9mfEJB0!a9xGMt&?e@0zasA``{6P1>nSeZ4CHO<IZ?H?SdQcra8)z4J<FDsm>wD%E0wv<R?>ZMds@d;b8(U79bjBw78"
    "QQJtBS107$xg5tY(6uD-"
    "a~zsnn17UM=ZxrNS<P^#J5G;goDs~Fb&Uue9$r84?H_)=1aNF{{_c`y5`1LCJ5l%V;yA6vwyR%b2N5}U0YqP+zQV@kd?l9`v"
    "aw~<6rB4@3#bs0#yOyZGjK|)&BDS3%(-"
    "XLhlm~?QyyNE~WF0eT%J$^^<v!>8+ufex>%YTCS>~Am#OCbJ>TCllhU}Ks}IB(sE=kVllp7ava+uo-"
    "7LSha($cAAAIA4Dq17yg@*V%KTsKS*^QhY;Nvssc4nj&e#Uqy^hO{zD|?tjH`=V<eBA>dWU%Ldi}nxzGc3HzEa<D-"
    "+JF*UzYE_x2N~Lr@m){`xW4k*XeaA?O&~XEnUnC(<*~qzfjB3e6O0X=p{ccqh+nwtxP&ofgb*sM(HH$5d-"
    "ltl7U!t@ddsVO(5IhO7J6SEL04kK;K9Fs~n%A+hfc!7g-qVNoyaQ&Rzl-"
    "&T}qs23*@*F86fzTX(jnzh|B2jOPyc&Uk+Ibn#d`N8L5ur(IFkXy-"
    "A<S37B!1Lyf<K4O|+Od4+Lx@zC58><c}HpoTtCbC^D$+lv)(qE}4)myrmd_s_f0ar?1i)#u-"
    "qiYcxQUcck4Brm*fnrb!^l$0VEN!WwmZ`c~X*q0ZZq2YQum$aV?b(j?4%+#HbC)y4<#APawRLrIb#&En1zf*5H#loLA3NGQF"
    "4+V2fwryIo0d=JucjBq^M<AR7CKhDNu90QtJotq$Op>qvjyw|pqK^pXzIL_mR2PP5!3OhlJ?kc!6Otwhaz(D?sdV1UWH~t4W"
    "X2Ocjjug>rF<n>7=Q<S!9`Mp{+x$Ppo;iiMI1Lp*>=+X>Viy(caEp+a9wE?5Au4Z3f#$Yrwk1l5VMN9&g%aJZreFKcm~I9i="
    "H!zfn$7ES8h<KC&llHFi6rU^>wyl!U4$okw0E-ryf3XD~t-"
    ";@3dWAT5zJWF_1RcET^9P5%MP|8HumE9vIzdmC8ePe!h(scDlb#hhvGXr5u-"
    "W<F`Y48D`*t>)?GcIE(3@|mWv=~rW>ak(MYP^j;xo2UI*^Rs%2s-@DYs3|`uD<|8}#@N-"
    "2jOj(6r@YiK=~<E>BSao<kkl3S;7><MbQMyFyoT4q-"
    "QgIV4*wGdjkLP_g9_8u)D`M+!*Ro4pz(K1lgwF`2bOWxfbD{<mtE!9?P%)6T>D&|-"
    "7?R5Pt?2GEAZ9wP4aE^9ro?_E%$Zv*?ot+6}_81Tu;JX!}Yy0?ntw*w&q$ko5aQ%`o6#;Cn`gVcJk@6Q!IxKFiq(})Ldx^c^"
    "!20H2fV_DxM;8^Lrq(U>u$gxuK)HzPups5qJLouThxP0o^kFDnnmm*!0vi9pJog8ELiHj@nw=xsJt-vd&k|DK58rhdb_B>4C"
    "gey`#PBz5Bc+-"
    "lg8|UXS;Tr=I7yTkme>8sVJe7;dj`W39iM%bB(tWcoVVq3UJICW=M!t1<=fpsCCW`U54W3Z$)pkI%#>OS)rG@fQADghWQeGI"
    "%9a1pUU_!fVGf|0^61X%hOmhOx$4CNX%=hL$wzTx+K7qOGGHaV&EbIqx~UxxRvpUUmCCJw0mx$8UMAf{ZuOQ_l0;-"
    "OK&LRo*qpx!ZBpe%7|hI?xg~Uo_S?l<J(?AJyxW{S-"
    "&!LU~QuJoYZ5XR6Z!sSTj@a!3Us$I~T8#2!Iov_D8i!vJ%(K<z=&yv>{QuPPC)QR)X9dK>dh?@V*RJ}+CkSoyZOHlO_{(4>#"
    "Rk-j<GyH2^(?ndrO?hWn|u-p0WAKgxOsjIo`rZdku*>TkV)b`o>+;Yr3!&Kh*Sl?6kLQ`42LOEJ-OYQ_LKf|iomdrx>B85?T"
    "(vF~^O~D6B%3`wx`_bD-P2?fm3zoyB&?Kk=#Q!(hQ&-"
    "bLf6}no*wv&28?9z}Xz2>{XsXR<UvKw=onp>5&P~qOPPHq`Rl!vZbcqN0Z5OA=Inj~kXkcGtJ8yk&`DT7)I&YkBsIAY?P1TU"
    "<5z0P_t8$-"
    "wyzDWX1daC`jnm&#<E4Aa$HaU5kz^D0K|u3;=n5o;oPvLZ9q=<~In?^!<+xBI*Y`CvGD=MAO!?+h=GvBfmiE@y*0#1wwwQf_"
    "{Q~g%xTChCm7}$zmLm)@+fI8^`v+S$+kI=6b*N>B`KsxW@uA_Qevz)Nmep)j<tfW5egRt4TXvmIu+y3Qw1e(OZ3EpxPlgE}c"
    "=M>RI{yds5z-rxAe#Zs0Q?5p{2wY&x|-5;)_-p(V;pZ}O!G`S^E@+d>1DZOu~|D<ms-zS-"
    "&lDzfi1)K(t6Z7)mp{+*)q|>SVo(lnUbbH#$|>B`eV91+9jGF)ppfI#VdI;`Ds~>Yz<4ZeV9_(K=+{bOCf2JtV=Y&Ly{K40s"
    "Psh6l^mWc?>Uu+roB$^RLs(JIXT}R`*mlUavCDGvLM^#&braskLdL>8$C42{WtAS~Fu#H{StD+SB9$uiVD?!q5yLr1Uj)gS4"
    "|Wi-BHtQf4XI%b&|y$nLOp*;7msB+V4M9`%bfRhmP#Bs$~OB!h&r_}kC`dK77nVBpoK!L?x>oboqKYlTnULF3T=qE+j9=zi6"
    "u>O=a*`a$|x`W5;$;MWZO0DV2ZOaDQ)PFGL&RXakPq3xtOtQM+sR1K8P74_vyWg*#awk*I{l{rmk)2k?o>M1QHwPZD-EnZVH"
    "Lb!x~5Y0z#Abk)k@(kVt_koN5MwI`1_Q@1Vu4;tpj>@2}q3)}msa~VrrrxREqF$k%tnREXr>4}GRpV6=)p=z@<t0V7Vv_u%>"
    "@(Yph1f+*4s(U>2=+LLDns>=z9Q?A+ldsyjO!)Mg`@btph2`0=>|}~f_K3q{wa6-"
    "i&02RWt){X)y*_k?Rjly9Zx@9Z!)YmWEu||E11riY5^~-"
    "Yq@S|WPNWP4HEqvJM9?gxZq%&<(w^?9i2^`xlYu%!%@R=(Vk@=XWMJNY`J3IZt82a88+xt+V1Mgss+kNilCye{8w3;%nNe+a"
    "L{=VOD~Z}i3NC7Nqb>eeqZ!H(i(XI4~D()eP{~EZ~xY=l1ja%gSJrjUN=FnHmo)TjoXdcre96j<~`<wWxJ)wT57FsJ7G)M=h"
    "|P`-"
    "Hry1o{m9|ZjPD`t>c`%v;C8;xoxNQqlL8?%$VtpVXi)^+p00CF;yGob_J$rEMF`8$a>hO%yiH$o=DTBDdcs0ie#y96@N3TMV"
    "BK!<QUu+4uYIH|KDYgSM^k*(LL8q*4qqQz&=X=&K;(Zd9B%MS!)Sc*IG5U;kMg0yS=4-"
    "qJ4#Zt$m?=puL<u#Xi?&v`w|Xws<Xd%pFY4jd=#4eyg^e=9p@~(xmLKxGoRN#{e}_v9+0LpsRhBvQh<^PW&o4B`oFNLcc>V0"
    "rqf!7X1KQ;Cuf8#~&(pYTj#0bS?E?fg8cbVa9L9E~dw(`sVBAI+l}`uyvaCk=1T%4A9QD%>#+9lPzX@Wu0VIS|?lHo3qS6m?"
    "j#hg09;@r_k<G*HJZ5o=~_IQ{|szHDqhq&rE_DO#e!Kl&Yn6Qcm2KJQKd=r}8_Y-"
    ";lA06S)sBg6qS|zk)qd)maT!cTCqx|4!e<@YK-Ic*>YCZ8kZ~Kbb$7D_dp(?S!lrYs{Lkx~&rH4a*EmuI0SBnz_UzHPtW<HO"
    "$h_){WLS)Tq=al=l_26$j)2`Ft59Yt8Ov_)J}T5p_$7OU<N~cq#cJOcN0NVJL;JL@FW>au^=^S9AOqWlPN%Z3W#;T|ND2eU@"
    "RFL1r9bd}b^({bagkBF)+6`sViLPUaTo3TB=80Z5oJ(_v%2ah0KrAy?l)H%vQD(??xhr2^h_P@a%)mf2;qSr|C^9-"
    "5)sQ0t}7Ndbuw4<(<3909{02QG6f(f}m(oA7+N#owSrZ55g7RvLwNsaB>NqI(PQ?$C=3bquo%rwv~WjL~Xz8!bku@x9@YVYD"
    "I3a7*7=|3=qPw@b^_#xxDpZB&hw#fo8av3#OTDx1nm*b&Sdx;nj$l2R?DKa&@U2l!#h9pM|k0PIqMZb2F&TI3PD3hw$h>m@7"
    "StGuEbtj09MG><h&?I`UL?KiDOSFCHGYprXeYosfuv+7cG2ekvWZtV$8J<U~hp?a?Bfs#^s6fux9jIvE^AzRASWp2_n0KY@j"
    "Jn1*G5;=@mh)<Ag6Q1F}K|6u&vmB{`$dG#gWskp8)jKhMc{hbm`HPZJHB!x1olw11iPT!P9ejGVMEyZ^TD3scN~KqoD!VCR<"
    "tW8hc@6n&kk@kAN6ZMu!W^LM)32!R)F){V=}WRcxrg9^wBeC-"
    "5>DmsLUYht$PgrqltGTe)8W>CxA*+>T$2u9*0MEadt@2%puCp+2l)W`aQQHKA9)*jCAmYMB0ne_DhmV6>CUFGU6{*sTaYg<Q"
    "Ddk$^*}mCYLV_DE0b4=dc+yrg?E$;!JY~X{95QeWE2wmi}Or?o4}F(B+CDDY^0ugLRFxL&`an|^fr0}y_g;YP-WA6`WQ8UGE"
    "*heiqfy-L2@ivjiktP#CRf`c!p2KL-;94J;_<jgEbcO1dY(8NEUFO#h^iE!W8@xI`Qx5rCoX$NNpXZQ*}^PUVT6v)-"
    "2Ny+TPmRz>${e5Pd8Ce&9-"
    "d3^xsxjC+h`(;(oWw7JOK46wbaxxkE>51U$;o*U~M*BKt^A&`UbXqKrDsuHS|N||z~;)%Sh{3qEB)&%@#8oiy`EnP&`BIM#v"
    "f;ar?{0nFu^d&L}sfJ`AJN~L&dgTX|H&o-)GR-"
    "7SingWpxYnr~3vyh6evba5zPe$T!C)L{EH%naHB1A63N0{AGj%uRn|?FSF`A4s4R7=weGOebZGnbTXRCH8J<4SYMlo3aSe7j"
    "t&)#4ROapo}HC;NKEFi?<H-"
    "fkPy8PQ{Ta=4#Lpmci<iTJ0;zIcv<#E*@wNNue^F~usyG2XuI_r+=)cUUaQ+lsqqT!LjZ|q`RZaiVUV|-"
    "w|WZYsLY>XMN8d?~x>BFG)EY)t%EKv_sZB&MoYZZ3ILXg-8fKB?@k<3M)nH8y~(mJG$_#nC|xX-V`zlyd2JTF1|Ara)$-"
    "*A`1<){i*Z&ZggOEsvrjds751<JEShw0nv59%pHZNp?k33&e(;JabiX&7$EHr&;B(m&Ca*G<(P)!b3vQXK_+pP-"
    "N^Cd(!AQL=Ar6Lv47Vmi~isV`EQR8Bs_Pl)yij`8FCBWOLe47wdOix`rE{4M-"
    "gD66P!tCFc_sbNi9%>fOgZK2(u<>+eZR_fm9-1;W^5&HT1Rr+Q6Y5Feu9Q`-"
    "lVqH|XLu=Ib((F{<QN2;VP((q~tt!7JYa+YLHeio4er6{9nW{idmhL1E6N~X_qKSe<e1^Xg%|)Le%aL}73-"
    "sQ<oy%`zm6X}4^Qr>%eDzCp45<4BjaJ)KJ41U=`%wFvHeL5k`&4^OJ4f3{E77jkWNWsoHR>*^waW8~NAf&?u!D>vo5;%9`3%"
    "d9qQ6p2slC9*i^zsV5&oU1x}XF95!xS>qlb_YNEL)a?);rfG?nElJ}ZVOA1dRj;i_{gg}SzSG`NPd>ig<v>PPC!>Rsw7>PBj"
    "%`h=>ZDn->t`B;%u43w{vDP?=vhU_=yC&t0-0xGqeicxE%jI=AcnYf0ZmAn<g0xN$x=oI&nX-"
    "Hkf3{<n^Kc$x<rm`#~-z~Q(`YZM+J}R`z9A$OT9~y$+bCf#eXT^TS5JgOJTi#2~1?~0*>t;7F%@{GWoo-BL&<iL(wMSZ3dX&"
    "s1e+G>rfX5|$g^Tzn(eKgs$ZVu4NE=V#?eN&&LDic{_tB@B=IlO}EAz{$$ePL8$=ZUut1Ju3B;fj1u`O7N-"
    "Of}3y|$RXPc5MuQ8Ma`bg<L|T3JUDA!idt&?dO}cak>PWdX(i4!s8a(TBW*cf*t6mjCoWD!<!Y$CXlonnK;81i%H|;4{)V{h"
    "m5S%>|dIq>e~iNxzV*$R1=4iIS&?2}DJLL#)T^;~adh#4TBYp;)%~IlnwQ8RXv^pySpBy+;5)fDS+@f57y_>fsjPe|w1w#6{"
    "vLv5pu;)FG6_IlMofi?jH1Nr_~Fq`t%~d4w&&8et^1SKL(mM$}fcL%0P^AhX~c_#0FLjf2`k6(Khy{X<ax%V{9mBsO8iST?4"
    "{o{IO0mx_mpn~QVAGVx2%ZqZ0l6%i>qEgUQ~2!9dC1+5VoJQm7^Am|)#HE#m12d@#Y0`IT=yC71`aAm3Tg>tE)v*Msa3OKS@"
    "d0%M&$!)sol!~MFshff(ehm0ic};)K3ZSQFG$%BhG$S;5nunmF-&KWF9h6rU{S>TXBk=G`vPQD2Y(;h_qhtDjocS6gk<-"
    "K&aVueKK`FmJ|0y~OXl5$96Zp^HzMHEIBmW{FtazvhEBh(;D8DH~s`je+0BMTa0n}%Xx>TL2(P=`OgvPI-"
    "0m2390(GgXKs8HwSy5i`T0UOx1c|P;>^|F^y~b1liln4FQ1hi5$caQ<agMN@U^~Ao|2jGtO`;rhA4qY3&l~n*uE<WxYb$mr_"
    "{wU^iOQqORFzNFP&G!iMfFgnR##Sc2Wq)Uy;wa>-"
    "A$dZ{st1UTeV2}n<5Krv7Y>!Y_2Q@5^)pu0n>!JMpvYNp%5xpT93>lRAP}(DVW4Jf-Kw;HKEUu^}r?n-"
    "fO$Tq{+|9%PAHqo+)g~MgZ$h<pZTq6;riS{iNCkHhW1`swz><QMFcSRR@(dK*Mz?y2{@Ggn6>Z>?qdA?qCX-Lv#^Pb{jQZdW"
    "3vNT*Z%z4hwGbYw=&AW6&t*yN8hRNIm55XT>qvCZpst<!|K?MHj^q#VN%Hg-"
    "n^N?5LcgTnjE?pK_aWp|X#%NSUf!u1F|$$_?_KvNE#uY&{lY*D#ftXLMhhM~|Zf)Bx!N(n~fVYU9mCodo0fLjDT0Jo+25519"
    "b`$ASE38GM>P&rXtkm1WC2%V*0=<oD$wg-cPOr~<wMkkGh_)ABL$nEWzO`)i=}lrm$PY|tGS(B<iu)JRHBt(N+w>q#xy9cbq"
    "^$pg@IZTz)pW%MKRGtvVoMi}JT@1p88sMd^$9n9`!pR-"
    "a~LRL@qgRGCNx2&VArYs=i$_}&rSsS~b`HneEx1w$ILuw&ahZ0dcrH!O1(ix<K+(h_@srYrt2duoX55O2l?|_#skFcOw?1g9"
    "kj@~ne98Lx4sq|GEWvon$$zsBciQzL3>CJR+IzZo`dQv=UqqM)YP|BB{B*%~i<OgCtQA|7nYLDW5B^NLbHcD{rFFy&ciSUsV"
    "@B+9OTov}fzqf{ekdz@y$xP5+XG&LqZ;o`hw7E1QO#}I{4RFST#0;Vp5hBuv!}u7y2v5P+OBzbjC37$xHcot6G?kx<Rsjya1"
    "awCS%!Thld!faDnD;Cc_m|}13-"
    "A;8Rs1}@2cM0%#hv&a$!f_6Nh3)}!k1jbR$v`5FZN2jLR?#%CY}mBsI9O&%0pVg68H=>4Qd4yK{iMPec=7^4%uAzQ8ZS3RD1"
    "!r;|y^(aeZ-8tQD6LUlnZ-"
    "4G~opDMYu0^M%!gp9P}?ANds!4%{8GL+^OM@@DY{@LKb#@sj@ll>g^k0h+?$Z{&aCs{|fFK;Q(<od)!ABYyxtlYb9whhp$cU"
    "Qb?(C*(cg9_DV~F62()4&kQ!KRu)*AeGY?Gn;wI*x9=5Aa)_Un?27yWZ$vh*i>1n><jyvz0Y1{udx@{{p=#P18|%DOi!kW5i"
    "#e07E}g`zK*I&y^;=<ilw8;r-"
    "YM;;opmz2nO@h`SZ~{^aHXB8H3b9?8xtdxCs?zE;BaZDgD`L>@s#eyP4g>{=%+c=dhF53G8sT6I-"
    "4o*n>=SM#em%*U{bRF#V2NMb)H!11b=b?j!Ta<-|)o9k+;*f)@N|=vXv_zCgAiqk%vAkl$ysI_f1oj=8~zK(onbE3-"
    "AgSD7tjBdnb@u`FALy}-"
    "<3Dl$*#`E&<>FooVr4WOdbL+N<nJSWM9<Q<{{F&+O!@<@mXg8bcRQ&fZ=L8gPIn*{FjdtJa7X=|DU&1(X)n%Tu1U=A{Sn2pS"
    "0W-"
    "2p=>CH4?e9Sv~F`Ywyq7GA&sJfJvx&yXY33QBwpkZ7f8W1OO4W26*C)~k*f%ZoA=vibU(in*#BIL>Ms_J^_EvgH>g}z8XqF>"
    "Ta=$rIOdKdi*J(unWt`Mhx1^q`sJ(q5m4wHTd8u%G<I2k7I5+ev5u?{!mgCwglN?46Q4%MJ1kO4?8=;ANo!|>AI-"
    "Fry#th6EZ6ZJE-fm%Z?pe9g5sUN5+l#zNYod>*;E4@sv01Yjl<dY|fkwg~p3ZIE*;%6k4C7ZEl;y!{CD2}cKNr*(Q!0X|0a2"
    "vQh{73MA2p%VokttFE@aqhaCti^k$n|7jG7}`oUqDl9Ncf3#;xs-TuZ5HNaY<i^NwN>Cfb9ehw1;m-"
    "dmuD&3bgQAupcJix6s8uu$?W!JotM29-"
    "dB!2!wcxpTuY2HE<)~@eRoq$ynf%ZjgbtVLdTFc27K7tQOA}y%OF<TOtSG_OK0p3GIRALW7_d(0BiU4!J_4z<$C?umjjSY$("
    "<QE5d9TAA1D+a;CVAI3!LH?-lhGxkRUgb%c8aFOZ3F3cMET0wo~|`pmn{JHp%a4|K?Wf*nGsNGH;WSP@_JMR-"
    "qmM7UfyP*_uF6226y5!4ra=KsLI122P&&@JB2z{4Bx3VA-BnkVM{S9@3pNkglmKZ36oszVPT6QLnI8SgH47k4)B?=IYy+`8P"
    "V|Bw6lpYzAgL2(B0J&8)|fIcx$+DF<!T1y&}lAy(|Av=<K@;K3sun^yXCe6b;;BlObpO8$E)Rd5tBiN4^gbfjwiste8Xg%aB"
    "yaE0J&V*_BBT&m7f0z;(h@s>i@-"
    "z90JWu{i_97GHdtxC`Kx7bC@YSG=Rl=3{6UjzNZ%I;;BH4&F#6F6<iVumV@p%Ac8DtyW8!iW%VHAE2o%;jzaxpF-"
    "+mQpvAIWN@3AoM@;(Ou~z6~FbH^oCZgkO{_mUNUvB;T-"
    "ISXWGo?GR^*CyLteZy{0SCOivn2)d&Pegk&7=MPo&GI&Sg1aX}>N-QEe5ia5uJ{&KHYw-"
    "_~W0JW5VHW6U=dsyX1B}KFikpZZh_Xc%{xXD%{0z5)y>JG6A36%HgJ%BW-"
    "V>7y!%OkA_*%Rt9>DKPR!N3R>PrF=L~<QlgZ0JAVFY$bJVjgxFm@1~6dp%wBHQ5>;H_Ul2cTupIH()c82U%Bii^c0-"
    "6d@#G07L~D7F$ChBe0G7>+#@Zx@de*A#2Sw?sdQGDXLPKH+!hWB7Zp#iO9<c7Uovao|Ka^pE0yCDBOnA@N4>G;u$1Q?NOcI7"
    "56>v`sWY)KugZeH3mIHU?d{tzZpO4|MV2P!&iAr9k(2XL!4STmECUY9jhizhCD6EchZ|g*u@|NC>|PZU{CB1__dahy2$3Tks"
    "0d#vk*x^Cs|q;MM0<;Kg|^-hU6JRUqdPF^YhuGZ&i5bMt=VUgqxPF6YkTPUH^f4*1i@|C~SP&-"
    "p#vNAyv=8as(C2cFmfi(w@8R9qsSAg(LcitmdSi|T<Uv>Z6kG{JGCGkgb{4Aq8A(6_&IvtM{~|BLi8DvXMzi*|}iL_dqhiW-"
    "W{qC3J-"
    "LZxt|U?1`W`~aE_wS*!N34P@~;GN~|{V!Jau7VoEnZjklslv8Gv+%GWTQC~Qg?EC4kq6Px2i{HIao#rGs{bb5Q;v@cJOZ&`4"
    "PT2qhB`tXC>^@SE8(r?&E}2e4dngzx?kSE@)IF7Ps#g}*?-QT^XL3If6kxtug(7ex_3pg"
)


def _decode_heights_blob(blob: str, n_pairs: int, n_radii: int) -> list[list[int]]:
    raw = zlib.decompress(base64.b85decode(blob.encode("ascii")))
    arr = np.frombuffer(raw, dtype=np.uint16).reshape((n_pairs, n_radii))
    return arr.astype(int).tolist()


def load_embedded_3feat_witness(
    spec: dict[str, Any],
    blob: str,
    *,
    inv_h: int | None = None,
    modes: int | None = None,
) -> ThreeFeatureWitness:
    """Materialize a grid-aligned exact-rational `ThreeFeatureWitness` from its embedded integer heights."""
    boxes_q, radii_q, eps_q = _make_boxes_and_radii(spec)
    M = len(boxes_q)
    P = M * (M + 1) // 2
    heights_int = _decode_heights_blob(blob, P, len(radii_q))
    period = int(spec["period"])
    eff_inv_h = int(inv_h if inv_h is not None else spec["inv_h"])
    eff_modes = int(modes if modes is not None else spec["modes"])
    if eff_inv_h % int(spec["snap_den"]) != 0:
        raise ValueError(f"inv_h={eff_inv_h} must be a multiple of snap_den={spec['snap_den']}")
    return ThreeFeatureWitness(
        k=int(spec["k"]),
        A=int(spec["A"]),
        offset=int(spec["offset"]),
        period=period,
        fft_size=period * eff_inv_h,
        modes=eff_modes,
        tilt=str(spec["tilt"]),
        epsilon=str(eps_q),
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=heights_int,
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
        diameter=int(spec["diameter"]),
    )


def build_3feat_witness_from_scratch(
    spec: dict[str, Any],
    *,
    inv_h: int | None = None,
    modes: int | None = None,
) -> tuple[float, ThreeFeatureWitness]:
    """Recompute the 3-feature float64 eigenvector from scratch and quantize to exact integer heights."""
    boxes_q, radii_q, eps_q = _make_boxes_and_radii(spec)
    snap_den = int(spec["snap_den"])
    est, heights_f = evaluate_3feat_enlarged_simplex_float64(
        int(spec["k"]),
        float(spec["A"]),
        [float(b) for b in boxes_q],
        float(eps_q),
        [float(r) for r in radii_q],
        offset=float(spec["offset"]),
        period=16.0,
        fft_size=16 * snap_den,
        modes=1024,
        active_tol=1e-7,
    )
    heights_int = np.rint(heights_f * int(spec["height_scale"])).astype(int).tolist()
    period = int(spec["period"])
    eff_inv_h = int(inv_h if inv_h is not None else spec["inv_h"])
    eff_modes = int(modes if modes is not None else spec["modes"])
    witness = ThreeFeatureWitness(
        k=int(spec["k"]),
        A=int(spec["A"]),
        offset=int(spec["offset"]),
        period=period,
        fft_size=period * eff_inv_h,
        modes=eff_modes,
        tilt=str(spec["tilt"]),
        epsilon=str(eps_q),
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=heights_int,
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
        diameter=int(spec["diameter"]),
    )
    return est, witness


# ---------------------------------------------------------------------------
# End-to-End Classical-BV H_2 Record Certifiers (k = 3,406 & k = 3,407)
# ---------------------------------------------------------------------------


def _certify_record_spec(
    spec: dict[str, Any],
    blob: str,
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    dps: int | None = None,
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> Phase15H2RecordResult:
    k = int(spec["k"])
    sub, diam, start_idx = load_classical_bv_subtuple(k, tuple_path=tuple_path)
    # Double-check deterministic admissibility with both independent verifiers
    diam_exact = verify_tuple_diameter_exact(sub, k)
    admissible, blocking = verify_admissible_large_k(sub)
    if not admissible or blocking or diam_exact != diam:
        raise RuntimeError(f"Admissibility check failed for k={k}: diam={diam}, blocking={blocking}")

    witness = load_embedded_3feat_witness(spec, blob, inv_h=inv_h, modes=modes)
    witness.diameter = diam
    eff_dps = int(dps if dps is not None else spec["dps"])
    cert = certify_3feat_enlarged_simplex(
        witness,
        threshold=float(spec["threshold"]),
        dps=eff_dps,
    )
    eps_f = float(Fraction(cert.epsilon))
    theta_min = (4.0 / cert.quotient_lower) if cert.quotient_lower > 0 else math.inf
    theta_max = 1.0 / (1.0 + eps_f)
    return Phase15H2RecordResult(
        label=cert.label,
        regime=str(spec["regime"]),
        k=k,
        diameter=diam,
        baseline_phase13_diameter=int(spec["baseline_phase13_diameter"]),
        baseline_30634_diameter=int(spec["baseline_30634_diameter"]),
        admissible=admissible,
        blocking_primes=list(blocking),
        tuple_method=f"contiguous_subtuple(tuple-3409.txt[{start_idx}:{start_idx + k}])",
        quotient_lower=cert.quotient_lower,
        quotient_upper=cert.quotient_upper,
        quotient_lower_str=cert.quotient_lower_str,
        threshold=cert.threshold,
        sieve_certified=cert.certified,
        epsilon=cert.epsilon,
        theta_min_certified=theta_min,
        theta_max_allowed=theta_max,
        backend=cert.backend,
        dps=cert.dps,
        cert_elapsed_seconds=cert.elapsed_seconds,
        n_boxes=cert.n_boxes,
        n_pairs=cert.n_pairs,
        n_radii=cert.n_radii,
        modes=cert.modes,
        fft_size=cert.fft_size,
    )


def certify_h2_bv_30606(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    dps: int | None = None,
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> Phase15H2RecordResult:
    """Live 100% outward-rounded `mpmath.iv` certification of Classical-BV H_2 <= 30,606 (k = 3,406)."""
    return _certify_record_spec(
        H2_BV_30606_K3406_SPEC,
        _HEIGHTS_K3406_B85,
        inv_h=inv_h,
        modes=modes,
        dps=dps,
        tuple_path=tuple_path,
    )


def certify_h2_bv_30612(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    dps: int | None = None,
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> Phase15H2RecordResult:
    """Live 100% outward-rounded `mpmath.iv` certification of Classical-BV H_2 <= 30,612 (k = 3,407)."""
    return _certify_record_spec(
        H2_BV_30612_K3407_SPEC,
        _HEIGHTS_K3407_B85,
        inv_h=inv_h,
        modes=modes,
        dps=dps,
        tuple_path=tuple_path,
    )
