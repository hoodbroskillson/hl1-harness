"""Tests for Phase 15 Track D1: Primes in Almost-All Short Intervals [x, x + x^theta]."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.almost_all_short_intervals import (
    ALMOST_ALL_REGIMES,
    AlmostAllEmpiricalLab,
    AlmostAllZ3Checker,
    compute_zd_almost_all_threshold,
    compute_zd_variance_bound,
    evaluate_harman_almost_all_density,
    evaluate_mr_bilinear_variance,
    run_almost_all_short_intervals_study,
    write_almost_all_report,
)


def test_exact_rational_zd_to_almost_all_identities() -> None:
    """Verify exact Fraction theta_aa = 1 - 2/A_max across canonical zero-density envelopes."""
    hux = compute_zd_almost_all_threshold("Ingham+Huxley")
    gm = compute_zd_almost_all_threshold("Ingham+Guth_Maynard+Huxley")
    mod = compute_zd_almost_all_threshold("Modern_Unconditional")
    dh = compute_zd_almost_all_threshold("Density_Hypothesis")

    assert hux.a_max == Fraction(12, 5)
    assert hux.theta_zd == Fraction(7, 12)
    assert hux.theta_aa == Fraction(1, 6)
    assert hux.theta_aa_identity_holds
    assert not hux.conditional

    assert gm.a_max == Fraction(30, 13)
    assert gm.theta_zd == Fraction(17, 30)
    assert gm.theta_aa == Fraction(2, 15)
    assert gm.theta_aa_identity_holds
    assert not gm.conditional

    assert mod.a_max == Fraction(30, 13)
    assert mod.theta_aa == Fraction(2, 15)
    assert mod.theta_aa_identity_holds

    assert dh.a_max == Fraction(2, 1)
    assert dh.theta_zd == Fraction(1, 2)
    assert dh.theta_aa == Fraction(0, 1)
    assert dh.theta_aa_identity_holds
    assert dh.conditional

    # Exact Guth-Maynard improvement over Huxley: 2/15 - 1/6 = -1/30.
    assert gm.theta_aa - hux.theta_aa == Fraction(-1, 30)


def test_zd_variance_bound_exact_and_outward_rounded_iv() -> None:
    """Verify exact Fraction and outward-rounded mpmath.iv L^2 variance saving bounds."""
    s0 = Fraction(7, 10)

    # At theta = 1/6: Huxley is at its exact boundary (kappa = 0),
    # whereas Guth-Maynard has strictly positive saving kappa = 3/130.
    hux_16 = compute_zd_variance_bound("Ingham+Huxley", Fraction(1, 6), s0)
    gm_16 = compute_zd_variance_bound("Ingham+Guth_Maynard+Huxley", Fraction(1, 6), s0)

    assert not hux_16.above_threshold
    assert hux_16.kappa_uniform == Fraction(0, 1)
    assert hux_16.exceptional_exp_uniform == Fraction(1, 1)

    assert gm_16.above_threshold
    assert gm_16.kappa_uniform == Fraction(3, 130)
    assert gm_16.exceptional_exp_uniform == Fraction(127, 130)
    assert gm_16.kappa_segment_sharp >= gm_16.kappa_uniform
    assert gm_16.kappa_iv_lo <= float(gm_16.kappa_uniform) <= gm_16.kappa_iv_hi
    assert (
        gm_16.exceptional_exp_iv_lo
        <= float(gm_16.exceptional_exp_uniform)
        <= gm_16.exceptional_exp_iv_hi
    )

    # At theta = 1/5: both are above threshold, and GM strictly dominates Huxley.
    hux_15 = compute_zd_variance_bound("Ingham+Huxley", Fraction(1, 5), s0)
    gm_15 = compute_zd_variance_bound("Ingham+Guth_Maynard+Huxley", Fraction(1, 5), s0)
    assert hux_15.above_threshold and gm_15.above_threshold
    assert hux_15.kappa_uniform == Fraction(3, 125)
    assert gm_15.kappa_uniform == Fraction(3, 65)
    assert gm_15.kappa_uniform > hux_15.kappa_uniform
    assert gm_15.exceptional_exp_uniform < hux_15.exceptional_exp_uniform


def test_z3_certified_minimal_thresholds_all_regimes() -> None:
    """Z3 Optimize must certify exact rational minimal theta* for all 6 literature regimes."""
    checker = AlmostAllZ3Checker()
    certs = checker.certify_all_regimes()

    expected = {
        "Huxley_1972": Fraction(1, 6),
        "Guth_Maynard_2024": Fraction(2, 15),
        "Watt_1995": Fraction(1, 14),
        "Jia_1996": Fraction(1, 20),
        "Matomaki_Radziwill_Tao": Fraction(0, 1),
        "Density_Hypothesis": Fraction(0, 1),
    }
    assert set(certs.keys()) == set(expected.keys()) == set(ALMOST_ALL_REGIMES.keys())
    for name, exp_theta in expected.items():
        cert = certs[name]
        assert cert.exact_match, f"Z3 mismatch for {name}: {cert}"
        assert cert.z3_optimal_theta == exp_theta
        assert cert.reference_theta == exp_theta


def test_z3_claim_refutation_unsat_cores_and_measure_bounds() -> None:
    """Verify Z3 refutes sub-threshold claims with UNSAT cores and certifies measure bounds."""
    checker = AlmostAllZ3Checker()
    s0 = Fraction(7, 10)

    # Huxley cannot reach Guth-Maynard's 2/15.
    hux_bad = checker.audit_claim("Huxley_1972", Fraction(2, 15), s0)
    assert not hux_bad.feasible
    assert len(hux_bad.unsat_core) >= 2

    # Guth-Maynard reaches 2/15 (boundary) and gives kappa=3/130 at 1/6, but cannot reach 1/10.
    gm_bad = checker.audit_claim("Guth_Maynard_2024", Fraction(1, 10), s0)
    assert not gm_bad.feasible
    assert len(gm_bad.unsat_core) >= 2

    gm_edge = checker.audit_claim("Guth_Maynard_2024", Fraction(2, 15), s0)
    assert gm_edge.feasible
    assert gm_edge.z3_kappa_saving == Fraction(0, 1)
    assert gm_edge.iv_verified

    gm_16 = checker.audit_claim("Guth_Maynard_2024", Fraction(1, 6), s0)
    assert gm_16.feasible
    assert gm_16.z3_kappa_saving == Fraction(3, 130)
    assert gm_16.z3_exceptional_exp == Fraction(127, 130)
    assert gm_16.iv_verified

    # Watt (1/14) vs Jia (1/20) vs MR-Tao (0+).
    assert not checker.audit_claim("Watt_1995", Fraction(1, 20), s0).feasible
    assert checker.audit_claim("Watt_1995", Fraction(1, 14), s0).feasible
    assert not checker.audit_claim("Jia_1996", Fraction(1, 30), s0).feasible
    assert checker.audit_claim("Jia_1996", Fraction(1, 20), s0).feasible
    assert checker.audit_claim("Matomaki_Radziwill_Tao", Fraction(1, 100), s0).feasible


def test_mr_bilinear_variance_and_harman_buchstab_density() -> None:
    """Verify MR Type II bilinear variance window and parity-honest Harman Buchstab density."""
    # MR bilinear admissibility: min(alpha, 1 - alpha) < theta.
    mr_ok = evaluate_mr_bilinear_variance(Fraction(1, 20), Fraction(1, 25))
    assert mr_ok.mr_admissible
    assert mr_ok.mv_excess_exponent == Fraction(0, 1)

    mr_sym = evaluate_mr_bilinear_variance(Fraction(1, 6), Fraction(9, 10))
    assert mr_sym.mr_admissible
    assert mr_sym.short_factor_exp == Fraction(1, 10)
    assert mr_sym.mv_excess_exponent == Fraction(0, 1)

    mr_fail = evaluate_mr_bilinear_variance(Fraction(1, 20), Fraction(1, 10))
    assert not mr_fail.mr_admissible
    assert mr_fail.mv_excess_exponent == Fraction(1, 20)

    # Harman Buchstab density: Watt at 1/14 and Jia at 1/20 break the parity barrier via 2D gain.
    jia_ok = evaluate_harman_almost_all_density(
        "Jia_1996", Fraction(1, 20), Fraction(3, 20), Fraction(11, 50), Fraction(39, 50)
    )
    assert jia_ok.parity_honest
    assert jia_ok.primes_detected
    assert jia_ok.role_reversal_2d_gain > 0.20
    assert jia_ok.net_lower_bound_density > 0.02
    # Without 2D role-reversal gain, the 1D bound would be negative (parity barrier).
    assert jia_ok.buchstab_baseline - jia_ok.discarded_1d_loss < 0.0

    # Below Jia's 1/20 (at 1/30), net density drops strictly negative.
    jia_fail = evaluate_harman_almost_all_density(
        "Jia_1996",
        Fraction(1, 30),
        Fraction(3, 20) + (Fraction(1, 30) - Fraction(1, 20)),
        Fraction(11, 50) - (Fraction(1, 30) - Fraction(1, 20)),
        Fraction(39, 50) + (Fraction(1, 30) - Fraction(1, 20)),
    )
    assert jia_fail.parity_honest
    assert not jia_fail.primes_detected
    assert jia_fail.net_lower_bound_density < 0.0

    # Zero-density asymptotic regime gives exact density 1.0.
    gm_asym = evaluate_harman_almost_all_density(
        "Guth_Maynard_2024", Fraction(1, 6), Fraction(1, 4), Fraction(1, 4), Fraction(3, 4)
    )
    assert gm_asym.asymptotic_achieved
    assert gm_asym.net_lower_bound_density == 1.0


def test_empirical_prime_variance_and_mr_liouville_crosschecks() -> None:
    """Cross-check Goldston-Montgomery prime variance, Chebyshev bound, and MR Liouville decay."""
    lab = AlmostAllEmpiricalLab(X=50_000, max_H=500)
    sweep = lab.sweep_H(H_values=(10, 50, 200, 500), delta=0.5)

    for pt in sweep:
        assert pt.chebyshev_holds, f"Chebyshev inequality violated at H={pt.H}"
        assert pt.var_psi > 0.0
        assert pt.rel_var_psi > 0.0
        assert pt.liouville_mean_sq > 0.0

    # Relative prime variance, exceptional fraction, and MR Liouville mean-square all decay strongly.
    assert sweep[-1].rel_var_psi < 0.1 * sweep[0].rel_var_psi
    assert sweep[-1].empirical_exceptional_frac < 0.05
    assert sweep[-1].zero_prime_interval_frac == 0.0
    assert sweep[-1].liouville_mean_sq < 0.1 * sweep[0].liouville_mean_sq

    # Goldston-Montgomery pair-correlation variance ratio V_psi / (H log(1.5X/H)) ~ 1.0.
    for pt in sweep[1:]:
        assert 0.70 <= pt.gm_variance_ratio <= 1.35, (
            f"Unexpected GM ratio {pt.gm_variance_ratio:.4f} at H={pt.H}"
        )


def test_full_study_and_markdown_report_generation(tmp_path: Path) -> None:
    """Verify full study orchestration, serialization, and Markdown report rendering."""
    out_file = tmp_path / "almost_all_test_report.md"
    report = write_almost_all_report(output_path=out_file, X=25_000)

    assert report.delta_theta_aa_gm_vs_huxley == Fraction(-1, 30)
    data = report.to_dict()
    assert data["delta_theta_aa_gm_vs_huxley"] == "-1/30"
    assert len(data["z3_regime_certs"]) == 6
    assert len(data["empirical_sweep"]) == 7

    text = out_file.read_text(encoding="utf-8")
    assert "2/15" in text
    assert "1/6" in text
    assert "1/14" in text
    assert "1/20" in text
    assert "Matomaki_Radziwill_Tao" in text
    assert "Goldston" in text
