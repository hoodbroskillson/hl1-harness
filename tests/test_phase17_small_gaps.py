"""Tests for Phase 17 Track 28: Montgomery Pair-Correlation & Small Prime Gaps Below Average."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import mpmath

from hl1_harness.small_gaps_pair_corr import (
    certify_classical_milestones,
    certify_gue_pair_correlation_integral,
    certify_montgomery_fejer_pcc,
    evaluate_gpy_ratio,
    run_empirical_prime_gap_audit,
    write_small_gaps_pair_corr_report,
)


def test_classical_milestones_outward_rounded_iv() -> None:
    """Certify exact published values and monotonicity of classical G_1 milestones in mpmath.iv."""
    milestones = {m.name: m for m in certify_classical_milestones()}

    er = milestones["Erdos_Rankin_1940"]
    assert 0.96610 < er.g1_iv_lo <= er.g1_iv_hi < 0.96611

    bd = milestones["Bombieri_Davenport_1966"]
    assert 0.46650635 < bd.g1_iv_lo <= bd.g1_iv_hi < 0.46650636

    h73 = milestones["Huxley_1973"]
    assert 0.44634954 < h73.g1_iv_lo <= h73.g1_iv_hi < 0.44634955

    h77 = milestones["Huxley_1977"]
    assert abs(h77.g1_iv_lo - 0.4425) < 1e-12
    assert abs(h77.g1_iv_hi - 0.4425) < 1e-12

    maier = milestones["Maier_1988"]
    assert 0.24844582 < maier.g1_iv_lo <= maier.g1_iv_hi < 0.24844583

    gpy = milestones["Goldston_Pintz_Yildirim_2005"]
    mt = milestones["Maynard_Tao_2013"]
    assert gpy.g1_iv_lo == 0.0 and gpy.g1_iv_hi == 0.0
    assert mt.g1_iv_lo == 0.0 and mt.g1_iv_hi == 0.0

    # Strict historical progression: Erdos/Rankin > BD > Huxley73 > Huxley77 > Maier > GPY = 0.
    assert er.g1_iv_lo > bd.g1_iv_hi > h73.g1_iv_hi > h77.g1_iv_hi > maier.g1_iv_hi > gpy.g1_iv_hi


def test_gpy_exact_rational_and_iv_ladder() -> None:
    """Verify exact GPY Selberg-sieve ratio R_GPY(k, ell; theta) and G_1 -> 0 at theta = 1/2."""
    g10 = evaluate_gpy_ratio(10, 2, Fraction(1, 2))
    assert g10.ratio_exact == Fraction(5, 9)
    assert g10.g1_upper_exact == Fraction(4, 9)
    assert not g10.bounded_gaps_achieved
    assert g10.g1_iv_lo <= float(Fraction(4, 9)) <= g10.g1_iv_hi

    g100 = evaluate_gpy_ratio(100, 5, Fraction(1, 2))
    assert g100.ratio_exact == Fraction(275, 333)
    assert g100.g1_upper_exact == Fraction(58, 333)
    assert float(g100.g1_upper_exact) < 0.2484  # Beats Maier (1988)

    g10k = evaluate_gpy_ratio(10_000, 50, Fraction(1, 2))
    assert g10k.ratio_exact == Fraction(505000, 515151)
    assert g10k.g1_upper_exact == Fraction(10151, 515151)
    assert float(g10k.g1_upper_exact) < 0.02

    # Under Elliott-Halberstam (theta = 1), GPY achieves bounded prime gaps at k = 7, ell = 1.
    eh = evaluate_gpy_ratio(7, 1, Fraction(1, 1))
    assert eh.ratio_exact == Fraction(21, 20)
    assert eh.bounded_gaps_achieved
    assert eh.g1_upper_exact == Fraction(0, 1)


def test_montgomery_fejer_and_gue_pair_correlation_integrals() -> None:
    """Verify Montgomery Fejer integral, simple-zeros 2/3 bound, GHB G_1, and GUE integral."""
    m1 = certify_montgomery_fejer_pcc(Fraction(1, 1))
    assert m1.fejer_integral_exact == Fraction(1, 3)
    assert m1.simple_zeros_lower_exact == Fraction(2, 3)
    assert m1.ghb_g1_upper_exact == Fraction(1, 2)

    m10 = certify_montgomery_fejer_pcc(Fraction(10, 1))
    assert m10.fejer_integral_exact == Fraction(271, 30)
    assert m10.simple_zeros_lower_exact == Fraction(299, 300)
    assert m10.ghb_g1_upper_exact == Fraction(1, 20)
    assert m10.ghb_g1_iv_lo <= 0.05 <= m10.ghb_g1_iv_hi

    # GUE pair-correlation integral: level repulsion near 0 and -1/2 correlation hole at large L.
    g_small = certify_gue_pair_correlation_integral(Fraction(1, 4))
    assert 0.0 < g_small.gue_iv_lo <= g_small.gue_iv_hi < 0.05  # Much smaller than Poisson 0.25!

    g_one = certify_gue_pair_correlation_integral(Fraction(1, 1))
    # Cross-check closed-form Si(2*pi) - sin^2(pi)/pi against direct numerical quadrature.
    quad_val = float(mpmath.quad(lambda u: 1 - (mpmath.sin(mpmath.pi * u) / (mpmath.pi * u)) ** 2, [0, 1]))
    assert abs(0.5 * (g_one.gue_iv_lo + g_one.gue_iv_hi) - quad_val) < 1e-10

    g_large = certify_gue_pair_correlation_integral(Fraction(10, 1))
    assert abs(0.5 * (g_large.correlation_hole_iv_lo + g_large.correlation_hole_iv_hi) - 0.5) < 0.01


def test_empirical_prime_gap_and_pair_correlation_audit_200k() -> None:
    """Verify exact prime count, normalized gap stats, HL pair correlations, and GM variance up to 200k."""
    audit = run_empirical_prime_gap_audit(max_x=200_000)

    # Exact pi(200,000) = 17,984.
    assert audit.num_primes == 17_984
    assert audit.min_normalized_gap < 0.20
    assert 0.92 <= audit.mean_normalized_gap <= 1.05
    assert audit.frac_below_1_0 > audit.frac_below_bd_04665 > audit.frac_below_hux_04425 > audit.frac_below_maier_02484 > 0.0

    # Hardy-Littlewood pair correlations all match within 8% and sexy primes (2h=6) ~ 2x twin primes (2h=2).
    by_shift = {pc.shift_2h: pc for pc in audit.pair_correlations}
    for pc in audit.pair_correlations:
        assert 0.92 <= pc.empirical_to_hl_ratio <= 1.08, f"Unexpected HL ratio at 2h={pc.shift_2h}: {pc}"
    assert 1.90 <= by_shift[6].empirical_count / by_shift[2].empirical_count <= 2.10

    # Goldston-Montgomery pair-correlation variance ratio closer to 1.0 than Cramer.
    assert 0.70 <= audit.goldston_montgomery_ratio <= 1.15
    assert abs(audit.goldston_montgomery_ratio - 1.0) < abs(audit.cramer_ratio - 1.0)


def test_full_report_generation_and_serialization(tmp_path: Path) -> None:
    """Verify full Phase 17 Track 28 study, serialization, and Markdown rendering."""
    out = tmp_path / "small_gaps_test_report.md"
    report = write_small_gaps_pair_corr_report(output_path=out, max_x=50_000)
    data = report.to_dict()

    assert len(data["milestones"]) == 7
    assert len(data["gpy_bv_ladder"]) == 5
    assert data["gpy_eh_bounded"]["bounded_gaps_achieved"] is True

    text = out.read_text(encoding="utf-8")
    assert "Bombieri_Davenport_1966" in text
    assert "Huxley_1977" in text
    assert "Maier_1988" in text
    assert "Goldston_Pintz_Yildirim_2005" in text
    assert "P_{\\mathrm{GUE}}" in text
