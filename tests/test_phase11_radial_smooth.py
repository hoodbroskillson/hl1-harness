"""Phase 11 Workstream 1 tests: Radial-Tilted Non-Separable Large-k Sieve
+ Smooth-Moduli (theta = 0.525) Outward-Rounded Certifier.
"""

from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest

from hl1_harness.denom_tight_h2 import certify_denom_tight_layercake_iv
from hl1_harness.radial_smooth_certifier import (
    PRIOR_H2_BENCHMARKS,
    SMOOTH_MODULI_REGIMES,
    RadialSmoothCertResult,
    RadialSmoothReport,
    RadialTiltedSieve,
    certify_radial_tilted_iv,
    certify_stadlmann_h2_record,
    get_smooth_moduli_regime,
    radial_inner_integral_iv,
)


def test_smooth_moduli_registry_exact_values() -> None:
    """Verify all 5 registered smooth-moduli regimes and their exact 2*(m-1)/theta thresholds."""
    expected_thetas = {
        "BV": Fraction(1, 2),
        "Zhang_2014": Fraction(293, 584),
        "Polymath8a_2014": Fraction(157, 300),
        "Stadlmann_2023": Fraction(21, 40),
        "EH": Fraction(1, 1),
    }
    assert set(SMOOTH_MODULI_REGIMES.keys()) == set(expected_thetas.keys())
    for name, expected_theta in expected_thetas.items():
        reg = get_smooth_moduli_regime(name)
        assert reg.theta == expected_theta
        assert reg.threshold_fraction(3) == Fraction(4, 1) / expected_theta
        assert reg.threshold_fraction(2) == Fraction(2, 1) / expected_theta
        d = reg.to_dict(m=3)
        assert d["theta"] == str(expected_theta)

    assert get_smooth_moduli_regime("BV").threshold_fraction(3) == Fraction(8, 1)
    assert get_smooth_moduli_regime("Stadlmann_2023").threshold_fraction(3) == Fraction(160, 21)
    assert get_smooth_moduli_regime("Polymath8a_2014").threshold_fraction(3) == Fraction(1200, 157)
    assert get_smooth_moduli_regime("EH").threshold_fraction(3) == Fraction(4, 1)
    assert get_smooth_moduli_regime("Stadlmann_2023").unconditional is True
    assert get_smooth_moduli_regime("EH").unconditional is False

    with pytest.raises(KeyError):
        get_smooth_moduli_regime("NONEXISTENT_REGIME")


def test_rho_zero_matches_denom_tight_layercake_identically() -> None:
    """When rho = 0, certify_radial_tilted_iv must agree identically with certify_denom_tight_layercake_iv."""
    k = 1000
    A = "9000"
    B = "18.5"
    beta = "0.97"
    T = "0.12"
    layer_u = ["0.01", "0.03", "0.06", "0.09", "0.12"]
    layer_theta = ["12", "18", "25", "35", "45"]

    ref = certify_denom_tight_layercake_iv(
        k=k,
        A1=A,
        B1=B,
        beta1=beta,
        T=T,
        layer_u=layer_u,
        layer_theta=layer_theta,
        threshold=8.0,
        eta_denom="0",
        n_lin=128,
        n_log=24,
        dps=40,
    )
    rad = certify_radial_tilted_iv(
        k=k,
        A=A,
        B=B,
        beta=beta,
        T=T,
        layer_u=layer_u,
        layer_theta=layer_theta,
        rho=0,
        regime="BV",
        m=3,
        eta_denom="0",
        n_lin=128,
        n_log=24,
        dps=40,
    )

    assert isinstance(rad, RadialSmoothCertResult)
    assert rad.M_k_lower_bound > 0.0
    assert abs(rad.M_k_lower_bound - ref.M_k_lower_bound) < 1e-12
    assert abs(rad.P_denom_hi - ref.P_denom_hi) < 1e-12
    assert abs(rad.D_rho_hi - ref.P_denom_hi) < 1e-12
    assert rad.gamma1_lo == ref.gamma1_lo
    assert rad.gamma2_lo == ref.gamma2_lo
    assert rad.gamma2_hi == ref.gamma2_hi


def test_radial_inner_integral_monotone_and_sound() -> None:
    """Verify W_rho(u) = (1 + rho*u)*G(min(u, T)) - rho*H(min(u, T)) is strictly increasing
    and its outward-rounded mpmath.iv enclosure [W_lo, W_hi] strictly brackets high-precision quadrature.
    """
    A, B, beta, T, rho = 500.0, 12.0, 0.95, 0.15, 0.4
    u_pts = ["0.01", "0.04", "0.08", "0.15", "0.25", "0.40"]

    res = radial_inner_integral_iv(
        u_pts,
        A=str(A),
        B=str(B),
        beta=str(beta),
        T=str(T),
        rho=str(rho),
        n_lin=192,
        n_log=32,
        dps=45,
    )

    # Check enclosure soundness and strict monotonicity across all u (including u > T)
    for idx, row in enumerate(res):
        assert 0.0 < row["G_lo"] <= row["G_hi"]
        assert 0.0 < row["H_lo"] <= row["H_hi"]
        assert row["G_lo"] <= row["W_lo"] <= row["W_hi"]
        if idx > 0:
            assert row["W_lo"] > res[idx - 1]["W_hi"]

        # Independent mpmath numerical quadrature verification
        u_val = row["u"]
        upper_lim = min(u_val, T)
        with mpmath.workdps(30):
            exact_w = float(
                mpmath.quad(
                    lambda t: (1.0 + rho * (u_val - t))
                    * mpmath.exp(-B * t)
                    * ((1.0 + A * t) ** (-beta)),
                    [0, upper_lim],
                )
            )
        assert row["W_lo"] <= exact_w <= row["W_hi"]


def test_radial_positive_rho_sound_and_tight_denominator() -> None:
    """Verify rho > 0 produces sound M_k_lower_bound > 0 and strictly tightens D_rho_hi vs naive (1+rho)^2*P."""
    sieve = RadialTiltedSieve(n_theta_grid=24)
    cert = sieve.certify_from_params(
        k=2500,
        A="22000",
        B="19.5",
        beta="0.97",
        T="0.11",
        rho="0.25",
        regime="Stadlmann_2023",
        m=3,
        n_layers=48,
        n_denom_layers=16,
        n_lin=96,
        n_log=20,
        dps=35,
    )
    assert cert.M_k_lower_bound > 5.0
    assert cert.D_rho_hi > 0.0
    # Layer-cake radial denominator bound must be strictly tighter than naive (1+rho)^2 * P_denom_hi
    assert cert.D_rho_hi < cert.D_rho_naive_hi
    assert float(cert.W_T_lo) > float(cert.gamma1_lo)
    assert float(cert.gamma2_lo) <= float(cert.gamma2_hi)
    d = cert.to_dict()
    assert d["rho_str"] == "1/4"


def test_stadlmann_2023_h2_record_and_regime_comparison() -> None:
    """Certify unconditional Stadlmann (2023) theta = 0.525 (m = 3, M_k > 160/21) at k < 12,000
    with a deterministically verified admissible k-tuple achieving H_2 < 115,000,
    and verify BV vs Polymath8a_2014 vs Stadlmann_2023 comparisons.
    """
    report = certify_stadlmann_h2_record(
        n_layers=96,
        n_lin=160,
        n_log=28,
        dps=40,
    )
    assert isinstance(report, RadialSmoothReport)
    assert report.regime == "Stadlmann_2023"
    assert report.theta_str == "21/40"
    assert report.threshold_str == "160/21"
    assert report.certified_k < 12_000
    assert report.cert_result.certified_above_threshold is True
    assert report.cert_result.M_k_lower_bound > float(Fraction(160, 21))

    # Deterministic admissibility and H_2 record check
    assert report.admissible is True
    assert report.blocking_primes == []
    assert report.H_2_bound < 115_000
    assert report.H_2_bound < PRIOR_H2_BENCHMARKS["Phase9_BV_certified"]
    assert report.H_2_bound < PRIOR_H2_BENCHMARKS["Stadlmann_2023_published"]
    assert report.improvement_vs_stadlmann_2023 > 280_000

    # Regime comparison check: BV vs Polymath8a_2014 vs Stadlmann_2023
    by_reg = {row["regime"]: row for row in report.regime_comparisons}
    assert set(by_reg.keys()) == {"BV", "Polymath8a_2014", "Stadlmann_2023"}
    assert by_reg["Stadlmann_2023"]["certified"] is True
    assert by_reg["BV"]["certified"] is False
    assert (
        by_reg["Stadlmann_2023"]["threshold"]
        < by_reg["Polymath8a_2014"]["threshold"]
        < by_reg["BV"]["threshold"]
    )

    # Serialization and Markdown rendering
    rep_dict = report.to_dict()
    assert rep_dict["H_2_bound"] == report.H_2_bound
    md = report.render_markdown()
    assert "Stadlmann_2023" in md
    assert "Polymath8a_2014" in md
    assert "BV" in md
    assert f"{report.H_2_bound:,}" in md
