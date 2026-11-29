"""Tests for Phase 16 Track 9: Smooth-Moduli Dispersion Beyond theta = 21/40 = 0.525."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from hl1_harness.dispersion_beyond_0525 import (
    SMOOTH_DISPERSION_REGIMES,
    SmoothDispersionAnalyzer,
    run_dispersion_beyond_0525_study,
    write_dispersion_beyond_0525_report,
)


def test_exact_z3_optima_smooth_dispersion_regimes() -> None:
    """Verify Z3 Optimize proves exact rational theta* for Zhang, Polymath8a, and Stadlmann."""
    analyzer = SmoothDispersionAnalyzer()

    z = analyzer.optimize_regime("Zhang_2014")
    p = analyzer.optimize_regime("Polymath8a_2014")
    s = analyzer.optimize_regime("Stadlmann_2023")

    assert z.feasible and z.exact_match
    assert z.optimal_theta == Fraction(293, 584)
    assert z.optimal_delta == Fraction(1, 584)

    assert p.feasible and p.exact_match
    assert p.optimal_theta == Fraction(157, 300)
    assert p.optimal_delta == Fraction(7, 300)

    assert s.feasible and s.exact_match
    assert s.optimal_theta == Fraction(21, 40)
    assert s.optimal_delta == Fraction(1, 40)
    assert s.optimal_sigma == Fraction(13, 40)
    assert s.theta_iv_lo is not None and s.theta_iv_hi is not None
    assert s.theta_iv_lo <= float(Fraction(21, 40)) <= s.theta_iv_hi

    # All three critical inequalities bind simultaneously at Stadlmann's 21/40.
    assert "type_ii_kloosterman_lower" in s.binding_labels
    assert "type_ii_spectral_upper" in s.binding_labels
    assert "type_iii_deligne" in s.binding_labels

    # Exact rational improvement Stadlmann over Polymath8a: 21/40 - 157/300 = 1/600.
    assert s.optimal_theta - p.optimal_theta == Fraction(1, 600)


def test_stadlmann_exact_smoothness_tradeoff_curve() -> None:
    """Verify exact Z3 trade-off theta*(varpi) = 21/40 - (3/10)*varpi for Stadlmann_2023."""
    analyzer = SmoothDispersionAnalyzer()
    for varpi in (Fraction(0, 1), Fraction(1, 1000), Fraction(1, 200), Fraction(7, 600), Fraction(1, 50)):
        opt = analyzer.optimize_regime("Stadlmann_2023", varpi_fixed=varpi)
        expected_theta = Fraction(21, 40) - Fraction(3, 10) * varpi
        assert opt.feasible
        assert opt.optimal_theta == expected_theta
        assert opt.optimal_delta == expected_theta - Fraction(1, 2)


def test_z3_dual_lock_unsat_cores_blocking_beyond_0525() -> None:
    """Prove via Z3 UNSAT cores that BOTH Type II pinch and Type III Deligne independently block > 21/40."""
    analyzer = SmoothDispersionAnalyzer()

    # Polymath8a cannot reach Stadlmann's 21/40.
    p_block = analyzer.audit_barrier_unsat_core("Polymath8a_2014", Fraction(21, 40), Fraction(7, 600))
    assert not p_block.feasible
    assert len(p_block.unsat_core_labels) >= 2

    # Full Stadlmann_2023 blocks theta = 53/100 (0.53) and 27/50 (0.54).
    s_53 = analyzer.audit_barrier_unsat_core("Stadlmann_2023", Fraction(53, 100), Fraction(0, 1), "none")
    assert not s_53.feasible
    assert "target_claim" in s_53.unsat_core_labels

    # Dual-lock check 1: Dropping Type II pinch STILL fails because Type III Deligne blocks 0.53!
    s_53_no_t2 = analyzer.audit_barrier_unsat_core(
        "Stadlmann_2023", Fraction(53, 100), Fraction(0, 1), "drop_type_ii"
    )
    assert not s_53_no_t2.feasible
    assert "type_iii_deligne" in s_53_no_t2.unsat_core_labels

    # Dual-lock check 2: Dropping Type III Deligne STILL fails because Type II pinch blocks 0.53!
    s_53_no_t3 = analyzer.audit_barrier_unsat_core(
        "Stadlmann_2023", Fraction(53, 100), Fraction(0, 1), "drop_type_iii"
    )
    assert not s_53_no_t3.feasible
    assert "type_ii_kloosterman_lower" in s_53_no_t3.unsat_core_labels
    assert "type_ii_spectral_upper" in s_53_no_t3.unsat_core_labels


def test_z3_minimal_new_lemma_synthesis_053_054_055() -> None:
    """Verify exact Z3-synthesized minimal Kloosterman/Spectral/Deligne lemma budgets."""
    analyzer = SmoothDispersionAnalyzer()

    # Target theta = 0.53 (53/100) at varpi = 0: excess delta = 1/200.
    syn_53 = analyzer.synthesize_minimal_lemma(Fraction(53, 100), Fraction(0, 1))
    assert syn_53.z3_verified
    assert syn_53.excess_over_0525 == Fraction(1, 200)
    assert syn_53.min_type_ii_pinch_saving == Fraction(1, 20)
    assert syn_53.min_deligne_type_iii_saving == Fraction(1, 50)
    assert syn_53.min_total_l1_budget == Fraction(7, 100)
    assert syn_53.selberg_spectral_gap == Fraction(7, 64)
    assert syn_53.selberg_covers_type_ii_pinch  # 7/64 > 1/20
    assert syn_53.l1_iv_lo <= float(Fraction(7, 100)) <= syn_53.l1_iv_hi

    # Target theta = 0.54 (27/50) at varpi = 0: excess delta = 3/200.
    syn_54 = analyzer.synthesize_minimal_lemma(Fraction(27, 50), Fraction(0, 1))
    assert syn_54.z3_verified
    assert syn_54.excess_over_0525 == Fraction(3, 200)
    assert syn_54.min_type_ii_pinch_saving == Fraction(3, 20)
    assert syn_54.min_deligne_type_iii_saving == Fraction(3, 50)
    assert syn_54.min_total_l1_budget == Fraction(21, 100)
    assert not syn_54.selberg_covers_type_ii_pinch  # 7/64 < 3/20

    # Target theta = 0.55 (11/20) at varpi = 0: excess delta = 1/40.
    syn_55 = analyzer.synthesize_minimal_lemma(Fraction(11, 20), Fraction(0, 1))
    assert syn_55.z3_verified
    assert syn_55.min_type_ii_pinch_saving == Fraction(1, 4)
    assert syn_55.min_deligne_type_iii_saving == Fraction(1, 10)
    assert syn_55.min_total_l1_budget == Fraction(7, 20)

    # Positive smoothness varpi = 1/1000 adds exact +3*varpi to Type II and +varpi to Deligne III.
    syn_53_v = analyzer.synthesize_minimal_lemma(Fraction(53, 100), Fraction(1, 1000))
    assert syn_53_v.z3_verified
    assert syn_53_v.min_type_ii_pinch_saving == Fraction(1, 20) + Fraction(3, 1000)
    assert syn_53_v.min_deligne_type_iii_saving == Fraction(1, 50) + Fraction(1, 1000)
    assert syn_53_v.min_total_l1_budget == Fraction(7, 100) + Fraction(4, 1000)


def test_vaughan_hb_symbolic_search_on_stadlmann_and_polymath8a() -> None:
    """Verify systematic Vaughan/Heath-Brown split search recovers exact 21/40 and pinch structure."""
    analyzer = SmoothDispersionAnalyzer()
    cands = analyzer.search_vaughan_hb_splits(
        regime="Stadlmann_2023",
        K_values=(2, 3),
        U_values=(Fraction(1, 4), Fraction(13, 40), Fraction(7, 20)),
        V_values=(Fraction(1, 5), Fraction(7, 10)),
        varpi_fixed=Fraction(0, 1),
    )
    assert len(cands) == 12
    feasible = [c for c in cands if c.feasible]
    assert len(feasible) > 0
    best = max(c.optimal_theta for c in feasible if c.optimal_theta is not None)
    assert best == Fraction(21, 40)

    # Any split with U = 7/20 > 13/40 cannot attain 21/40 because sigma >= 7/20 tightens Type II upper.
    high_u = [c for c in feasible if c.U_exp == Fraction(7, 20)]
    assert all(c.optimal_theta is not None and c.optimal_theta < Fraction(21, 40) for c in high_u)


def test_full_report_generation_and_serialization(tmp_path: Path) -> None:
    """Verify full Phase 16 Track 9 study, serialization, and Markdown rendering."""
    out = tmp_path / "dispersion_0525_test.md"
    report = write_dispersion_beyond_0525_report(output_path=out)
    data = report.to_dict()

    assert set(data["regime_optima"].keys()) == set(SMOOTH_DISPERSION_REGIMES.keys())
    assert data["stadlmann_hb_splits_summary"]["best_theta"] == "21/40"
    assert data["selberg_spectral_gap"] == "7/64"

    text = out.read_text(encoding="utf-8")
    assert "21/40" in text
    assert "157/300" in text
    assert "53/100" in text
    assert "27/50" in text
    assert "type_iii_deligne" in text
    assert "type_ii_kloosterman_lower" in text
