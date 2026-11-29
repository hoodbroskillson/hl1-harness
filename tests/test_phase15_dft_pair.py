"""Phase 15 Track A3: Tests for exact periodized-DFT outward-rounded pair-penalty certifier."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from mpmath import iv

from hl1_harness.arb_enlarged_simplex import (
    _iv_frac,
    build_witness_for_k,
    certify_enlarged_simplex,
    verify_tuple_diameter_exact,
)
from hl1_harness.dft_pair_penalty import (
    PSI_UNIT,
    build_classical_bv_dft_witness,
    certify_classical_bv_dft_trim,
    certify_dft_pair_penalty_iv,
    choose_bv_sieve_alpha,
    enclose_psi_iv,
    extend_admissible_tuple,
    precompute_psi_tables_iv,
)
from hl1_harness.pair_penalty_sieve import count_long_pairs, load_tuple_3409


def _psi_gl_reference(A: float, d: float, b: float, x: float, n_gl: int = 48) -> float:
    """High-order Gauss-Legendre numerical reference for Psi(b, x)."""
    if x <= 0.0:
        return 0.0
    u_fn = lambda t: np.log1p(A * t) + d * t
    if x >= 2.0 * b:
        return float(u_fn(b) ** 2)
    u_lo = max(0.0, x - b)
    u_hi = 0.5 * x
    s_lo = math.log1p(A * u_lo)
    s_hi = math.log1p(A * u_hi)
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    s_pts = 0.5 * (s_lo + s_hi) + 0.5 * (s_hi - s_lo) * xg
    s_wts = 0.5 * (s_hi - s_lo) * wg
    es = np.exp(s_pts)
    u_pts = np.expm1(s_pts) / A
    integrand = (1.0 + (d / A) * es) * u_fn(x - u_pts)
    return float(2.0 * u_fn(u_lo) * u_fn(b) + 2.0 * np.sum(integrand * s_wts) - u_fn(u_hi) ** 2)


def test_enclose_psi_iv_exact_and_monotone() -> None:
    """Verify exact endpoints, Gauss-Legendre containment, and monotonicity of Psi(b, x)."""
    A, d = 27741, 6
    b = Fraction(1, 2)

    # Zero and saturated endpoints
    assert enclose_psi_iv(A, d, b, 0) == (0.0, 0.0)
    lo_sat, hi_sat = enclose_psi_iv(A, d, b, Fraction(1, 1))
    ref_sat = _psi_gl_reference(float(A), float(d), 0.5, 1.0)
    assert lo_sat <= ref_sat <= hi_sat
    assert (hi_sat - lo_sat) / hi_sat < 1e-12

    # Interior points across both regimes (0 < x < b and b < x < 2b)
    prev_lo = 0.0
    for x in (Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(7, 8)):
        lo, hi = enclose_psi_iv(A, d, b, x, n_sub=128)
        ref = _psi_gl_reference(float(A), float(d), float(b), float(x))
        assert lo <= ref <= hi, f"Enclosure failed at x={x}: [{lo}, {hi}] vs {ref}"
        assert (hi - lo) / hi < 0.005
        assert lo >= prev_lo
        prev_lo = lo

    # Monotonicity in b at fixed x
    lo_small, hi_small = enclose_psi_iv(A, d, Fraction(1, 4), Fraction(3, 8), n_sub=96)
    lo_large, hi_large = enclose_psi_iv(A, d, Fraction(1, 2), Fraction(3, 8), n_sub=96)
    assert hi_small < lo_large


def test_precompute_psi_tables_iv_soundness() -> None:
    """Verify integer-scaled Psi tables rigorously bracket Gauss-Legendre reference."""
    old_dps = iv.dps
    iv.dps = 40
    try:
        A_iv = _iv_frac(27741)
        d_iv = _iv_frac(6)
        delta_iv = _iv_frac("1/512")
        b_steps = [64, 128, 256]  # 0.125, 0.25, 0.5
        psi_lo, psi_hi = precompute_psi_tables_iv(A_iv, d_iv, delta_iv, b_steps, b_steps, 512)
    finally:
        iv.dps = old_dps

    for bi, mb in enumerate(b_steps):
        b_f = mb / 512.0
        for r in (0, 8, 64, 128, 256, 384, 512):
            x_f = r / 512.0
            ref = _psi_gl_reference(27741.0, 6.0, b_f, x_f)
            lo_f = psi_lo[bi][r] / PSI_UNIT
            hi_f = psi_hi[bi][r] / PSI_UNIT
            assert lo_f <= ref + 1e-12, f"Lower bound failed at b={b_f}, x={x_f}: {lo_f} > {ref}"
            assert hi_f >= ref - 1e-12, f"Upper bound failed at b={b_f}, x={x_f}: {hi_f} < {ref}"


def test_dft_pair_penalty_matches_arb_enlarged_simplex_k54() -> None:
    """Cross-check M_{k,eps} against arb_enlarged_simplex and validate K_k/I_k on k=54."""
    _, w54 = build_witness_for_k(
        54,
        A=216,
        offset=0,
        period=8,
        fft_size=16384,
        modes=256,
        tilt="6",
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=10,
        r_min=0.40,
        n_radii_inner=24,
        n_radii_outer=1,
        m=3,
        threshold=4.0,
    )
    ref = certify_enlarged_simplex(w54, threshold=4.0, backend="iv", dps=40)
    dft = certify_dft_pair_penalty_iv(w54, theta=Fraction(95, 100), dps=40)

    assert abs(dft.M_k_lower - ref.quotient_lower) < 1e-8
    assert 0.0 < dft.I_k_norm_lower <= dft.I_k_norm_upper
    assert (dft.I_k_norm_upper - dft.I_k_norm_lower) / dft.I_k_norm_upper < 1e-3
    # K_k/I_k should be strictly positive and close to (M_k / k)^2 ~ (4/54)^2 = 5.49e-3
    j_over_i_sq = (dft.M_k_lower / 54.0) ** 2
    assert 0.5 * j_over_i_sq < dft.K_over_I_upper < 1.25 * j_over_i_sq


def test_extend_admissible_tuple_k3408_to_k3420() -> None:
    """Verify deterministic admissibility of tuple-3409.txt sub/super-tuples for k=3408..3420."""
    base = load_tuple_3409()
    prev_diam = 0
    for k in (3408, 3409, 3410, 3412, 3415, 3420):
        tup, diam = extend_admissible_tuple(base, k)
        assert len(tup) == k
        assert verify_tuple_diameter_exact(tup, k) == diam
        if k == 3408:
            assert diam == 30628
        elif k == 3409:
            assert diam == 30634
        assert diam >= prev_diam
        prev_diam = diam


def test_classical_bv_dft_pair_penalty_live_cert_k3412() -> None:
    """End-to-end outward-rounded mpmath.iv DFT pair-penalty certification on k=3,412."""
    base = load_tuple_3409()
    _, w = build_classical_bv_dft_witness(
        3412,
        inv_h=16384,
        modes=448,
        n_boxes=18,
        n_r1=52,
        n_r2=14,
        n_r3=10,
    )
    res = certify_classical_bv_dft_trim(3412, w, base_3409=base, dps=40, psi_grid_target=1024)
    c = res.cert
    s = res.sweep

    # Classical BV: alpha strictly < 1/2 and alpha*(1 + eps) < 1
    alpha_q = Fraction(c.alpha_str)
    eps_q = Fraction(c.epsilon)
    assert alpha_q < Fraction(1, 2)
    assert alpha_q * (1 + eps_q) < 1

    # Rigorous M_{k,eps} > 8 and tight 2D DFT K_k/I_k < 6e-6
    assert c.M_k_lower > 8.0
    assert 0.0 < c.I_k_norm_lower <= c.I_k_norm_upper
    assert 4.0e-6 < c.K_over_I_upper < 6.2e-6
    assert c.max_long_pairs_certified >= 5

    # End-pair trimming strictly shaves diameter with verified positive net margin
    assert res.admissible_verified is True
    assert s.certified is True
    assert s.diameter_saved_wtrick >= 10
    assert s.long_pairs_at_H2_wtrick <= c.max_long_pairs_certified
    assert s.net_margin_wtrick > 0.0

    # Independently confirm long-pair count on the admissible tuple
    tup, _ = extend_admissible_tuple(base, 3412)
    assert count_long_pairs(tup, s.certified_H2_wtrick) == s.long_pairs_at_H2_wtrick


def test_soundness_rejects_invalid_params() -> None:
    """Verify strict domain guards on k, alpha, and epsilon."""
    alpha_bv = choose_bv_sieve_alpha(8.001, Fraction(9, 2048))
    assert Fraction(4, 1) / Fraction(8001, 1000) < alpha_bv < Fraction(1, 2)

    _, w54 = build_witness_for_k(
        54,
        A=216,
        offset=0,
        period=8,
        fft_size=4096,
        modes=128,
        tilt="6",
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=6,
        r_min=0.40,
        n_radii_inner=12,
        n_radii_outer=1,
    )
    with pytest.raises(ValueError, match="exceeds theta"):
        certify_dft_pair_penalty_iv(w54, theta=Fraction(1, 2), alpha=Fraction(3, 5))

    bad_k = w54.to_dict()
    bad_k["k"] = 4
    with pytest.raises(ValueError, match="Require k >= 5"):
        certify_dft_pair_penalty_iv(bad_k, theta=Fraction(1, 2))
