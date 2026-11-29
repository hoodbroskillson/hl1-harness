"""Phase 15 Track A2 pytest suite: Genuine varpi-Smooth-Moduli Maynard-Tao / Stadlmann (theta = 21/40) Sieve."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

from mpmath import iv

from hl1_harness.smooth_moduli_sieve import (
    CLASSICAL_BV_RECORD_K,
    STADLMANN_H2_THRESHOLD,
    STADLMANN_THETA,
    ZHANG_DELTA,
    _sieve_smooth_iv,
    buchstab_omega_iv,
    build_smooth_witness_for_k,
    certify_smooth_enlarged_simplex,
    dickman_rho_iv,
    find_critical_eta_for_k,
    prove_smooth_moduli_obstruction,
)


def test_dickman_rho_iv_exact_and_delay_identity() -> None:
    """Verify outward-rounded Marsaglia-Zaman Dickman rho(u) enclosures, monotonicity, and delay identity."""
    r1 = dickman_rho_iv(1)
    assert float(r1.a) == 1.0 and float(r1.b) == 1.0

    iv.dps = 45
    r2 = dickman_rho_iv(2)
    expected_r2_iv = iv.mpf(1) - iv.log(iv.mpf(2))
    assert r2.a <= expected_r2_iv.b and expected_r2_iv.a <= r2.b
    assert abs(float(r2.a) - (1.0 - math.log(2.0))) < 1e-15
    assert float(r2.b - r2.a) < 1e-25

    r3 = dickman_rho_iv(3)
    assert 0.04860838829 < float(r3.a) <= float(r3.b) < 0.04860838830

    r4 = dickman_rho_iv(4)
    assert 0.00491092564 < float(r4.a) <= float(r4.b) < 0.00491092565

    # Strict monotonicity
    r15 = dickman_rho_iv(Fraction(3, 2))
    assert float(r1.a) > float(r15.b) > float(r2.b) > float(r3.b) > float(r4.b) > 0.0

    # Interval argument enclosure: rho([1.5, 2.5]) must contain rho(2.0)
    r_int = dickman_rho_iv(iv.mpf(["1.5", "2.5"]))
    assert r_int.a <= expected_r2_iv.a and expected_r2_iv.b <= r_int.b

    # Exact delay-integral identity: u * rho(u) = int_{u-1}^u rho(v) dv at u = 2.5
    # Verify via 64-panel monotone Riemann enclosure (rho is decreasing on [1.5, 2.5])
    u = 2.5
    n_pan = 64
    dv = 1.0 / n_pan
    lo_sum = 0.0
    hi_sum = 0.0
    for i in range(n_pan):
        v0 = (u - 1.0) + i * dv
        v1 = v0 + dv
        lo_sum += float(dickman_rho_iv(v1).a) * dv
        hi_sum += float(dickman_rho_iv(v0).b) * dv
    lhs = u * float(dickman_rho_iv(u).a)
    assert lo_sum <= lhs <= hi_sum


def test_buchstab_omega_iv_exact_and_bounds() -> None:
    """Verify outward-rounded Buchstab omega(u) on [1, 4]."""
    w2 = buchstab_omega_iv(2)
    assert float(w2.a) <= 0.5 <= float(w2.b)

    w3 = buchstab_omega_iv(3)
    exp_w3 = (1.0 + math.log(2.0)) / 3.0
    assert float(w3.a) <= exp_w3 <= float(w3.b)

    w4 = buchstab_omega_iv(4)
    # Exact omega(4) ~ 0.56145948 (very close to exp(-gamma))
    assert 0.558 < float(w4.a) <= 0.56146 <= float(w4.b) < 0.565


def test_unconditional_smooth_moduli_obstructions_iv() -> None:
    """Verify outward-rounded Cauchy-Schwarz obstructions at small smoothness delta."""
    thr = float(STADLMANN_H2_THRESHOLD)

    obs_2305_002 = prove_smooth_moduli_obstruction(2305, theta=STADLMANN_THETA, eta=0.020, n_panels=100, dps=30)
    obs_2305_001 = prove_smooth_moduli_obstruction(2305, theta=STADLMANN_THETA, eta=0.010, n_panels=100, dps=30)
    obs_3408_001 = prove_smooth_moduli_obstruction(
        CLASSICAL_BV_RECORD_K, theta=STADLMANN_THETA, eta=0.010, n_panels=100, dps=30
    )
    obs_3408_zhang = prove_smooth_moduli_obstruction(
        CLASSICAL_BV_RECORD_K, theta=STADLMANN_THETA, delta=float(ZHANG_DELTA), n_panels=100, dps=30
    )

    assert obs_2305_002.obstructed and obs_2305_002.m_upper_upper < thr
    assert obs_2305_001.obstructed and obs_2305_001.m_upper_upper < obs_2305_002.m_upper_lower
    assert obs_3408_001.obstructed and obs_3408_001.m_upper_upper < thr
    assert obs_3408_zhang.obstructed and obs_3408_zhang.m_upper_upper < 5.5


def test_smooth_certifier_matches_arb_enlarged_simplex_when_bmax_le_eta() -> None:
    """When B_* <= eta, rho(t/eta) == 1 identically and _sieve_smooth_iv matches arb_enlarged_simplex."""
    _, witness = build_smooth_witness_for_k(
        2400,
        eta=10.0,
        A=18960,
        offset=5,
        period=10,
        fft_size=20480,
        modes=256,
        b_min=0.03,
        b_max=0.50,
        n_boxes=8,
        r_min=0.62,
        n_radii_inner=16,
        n_radii_outer=4,
    )
    res_arb = certify_smooth_enlarged_simplex(
        witness,
        theta=STADLMANN_THETA,
        eta=Fraction(10, 1),
        dps=35,
        compute_tuple=False,
    )
    lo_direct, hi_direct, _ = _sieve_smooth_iv(witness.to_dict(), Fraction(1, 2), tail_panels=120, dps=35)
    assert res_arb.method == "arb_enlarged_simplex(iv, B_*<=eta)"
    assert abs(res_arb.quotient_lower - lo_direct) < 1e-9
    assert lo_direct <= hi_direct

    # Strict Dickman-loss monotonicity on the SAME witness: M(eta=1/10) < M(eta=1/4) < M(eta=10)
    lo_25_same, _, _ = _sieve_smooth_iv(witness.to_dict(), Fraction(1, 4), tail_panels=80, dps=30)
    lo_10_same, _, _ = _sieve_smooth_iv(witness.to_dict(), Fraction(1, 10), tail_panels=80, dps=30)
    assert lo_10_same < lo_25_same < res_arb.quotient_lower


def test_live_stadlmann_smooth_dickman_certification_and_monotonicity() -> None:
    """Live outward-rounded `mpmath.iv` certification with genuine Dickman tail (B_* > eta) and tuple check."""
    # Point 1: Stadlmann theta = 21/40 at eta = 1/4 (delta = 0.065625), k = 2330
    _, w_25 = build_smooth_witness_for_k(
        2330,
        eta=0.25,
        A=18407,
        offset=5,
        period=10,
        fft_size=40960,
        modes=512,
        b_min=0.03,
        b_max=0.50,
        n_boxes=14,
        r_min=0.62,
        n_radii_inner=32,
        n_radii_outer=6,
    )
    res_25 = certify_smooth_enlarged_simplex(
        w_25,
        theta=STADLMANN_THETA,
        eta=Fraction(1, 4),
        tail_panels=360,
        dps=35,
        compute_tuple=True,
    )
    assert res_25.certified is True
    assert res_25.support_condition_ok is True
    assert res_25.quotient_lower > float(STADLMANN_H2_THRESHOLD)
    assert res_25.quotient_lower <= res_25.quotient_upper
    assert res_25.method == "dickman_smooth_2d(mpmath.iv)"
    assert res_25.admissible is True
    assert res_25.diameter is not None and res_25.diameter < 21000

    # Point 2: Stadlmann theta = 21/40 at eta = 1/10 (delta = 0.02625), k = 2720 (fast grid for <20s pytest)
    _, w_10 = build_smooth_witness_for_k(
        2720,
        eta=0.10,
        A=21488,
        offset=5,
        period=10,
        fft_size=20480,
        modes=384,
        b_min=0.03,
        b_max=0.50,
        n_boxes=12,
        r_min=0.62,
        n_radii_inner=24,
        n_radii_outer=4,
    )
    res_10 = certify_smooth_enlarged_simplex(
        w_10,
        theta=STADLMANN_THETA,
        eta=Fraction(1, 10),
        tail_panels=240,
        dps=35,
        compute_tuple=True,
    )
    assert res_10.certified is True
    assert res_10.quotient_lower > float(STADLMANN_H2_THRESHOLD)
    assert res_10.dickman_loss_est > 0.05
    assert res_10.admissible is True
    assert res_10.diameter is not None and res_10.diameter < 25000


def test_critical_smoothness_thresholds_and_report_exists() -> None:
    """Verify critical smoothness thresholds (delta_BV, delta_2305) and generated Phase 15 report."""
    eta_bv, delta_bv = find_critical_eta_for_k(CLASSICAL_BV_RECORD_K, fft_size=8192, modes=256)
    assert 0.04 < eta_bv < 0.07
    assert 0.010 < delta_bv < 0.020

    report_path = Path("results/phase15/smooth_moduli_h2_report.md")
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Phase 15 Track A2" in text
    assert "160 / 21" in text
    assert "YES (PROVED)" in text
    assert "Hermite" in text
