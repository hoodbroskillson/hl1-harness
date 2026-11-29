"""Phase 14 Workstream 1 tests: Guth-Maynard (2024) + Watt (1995) + BHP Large-Value Oracle."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.dirichlet_large_values import (
    LARGE_VALUE_REGIMES,
    REGIME_ORDER,
    check_tuple_asymptotic_formula,
    compare_asymptotic_coverage,
    generate_phase14_lv_report,
    make_asymptotic_predicate,
    verify_regime_hierarchy_z3,
)


def test_z3_regime_hierarchy_and_guth_maynard_exact_delta() -> None:
    checks = verify_regime_hierarchy_z3()
    assert checks["all_verified"] is True
    assert checks["guth_maynard_strictly_dominates_bhp"] is True
    assert checks["guth_maynard_delta_exact_1_over_60"] is True
    assert checks["parity_honest_at_half"] is True


def test_parity_honesty_at_theta_half_and_below() -> None:
    for rname in REGIME_ORDER:
        for th in (Fraction(1, 2), Fraction(49, 100)):
            v = check_tuple_asymptotic_formula((0.25, 0.25, 0.25), th, rname)
            assert v.holds is False
            pred = make_asymptotic_predicate(th, rname)
            assert pred((0.25, 0.25, 0.25)) is False


def test_exact_monotonicity_across_regimes_and_theta() -> None:
    sample_tuples = [
        (0.18, 0.24, 0.28),
        (0.12, 0.19, 0.22, 0.23),
        (0.08, 0.14, 0.17, 0.20, 0.20),
    ]
    for tup in sample_tuples:
        for th in (0.520, 0.525, 0.540):
            verdicts = [check_tuple_asymptotic_formula(tup, th, r).holds for r in REGIME_ORDER]
            # Once True in a weaker regime, must remain True in all stronger regimes
            for i in range(len(verdicts) - 1):
                if verdicts[i]:
                    assert verdicts[i + 1], f"Monotonicity broken at {tup}, th={th}, idx={i}"
        # Monotonicity in theta
        for rname in REGIME_ORDER:
            v_lo = check_tuple_asymptotic_formula(tup, 0.520, rname).holds
            v_hi = check_tuple_asymptotic_formula(tup, 0.540, rname).holds
            if v_lo:
                assert v_hi


def test_predicate_matches_exact_checker() -> None:
    pts = [
        (0.15, 0.25, 0.30),
        (0.10, 0.15, 0.20, 0.25),
        (0.07, 0.11, 0.14, 0.18, 0.22),
    ]
    for rname in REGIME_ORDER:
        pred = make_asymptotic_predicate(0.525, rname)
        for pt in pts:
            v = check_tuple_asymptotic_formula(pt, 0.525, rname)
            assert pred(pt) == v.holds


def test_coverage_comparison_and_report_generation(tmp_path: Path) -> None:
    pts = compare_asymptotic_coverage(dims=(2, 3, 4), thetas=(0.525, 0.520), n_samples=200)
    by_key = {(p.dim, p.theta, p.regime): p.covered_fraction for p in pts}
    for d in (2, 3, 4):
        for th in (0.525, 0.520):
            assert by_key[(d, th, "MVT_classical")] <= by_key[(d, th, "BHP_2001_Watt")]
            assert by_key[(d, th, "BHP_2001_Watt")] <= by_key[(d, th, "Guth_Maynard_2024")]
            assert (
                by_key[(d, th, "Guth_Maynard_2024")]
                <= by_key[(d, th, "Density_Hypothesis_benchmark")]
            )
    out_md = tmp_path / "lv_report.md"
    summary = generate_phase14_lv_report(output_path=out_md, n_samples=200)
    assert summary["z3_checks"]["all_verified"] is True
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "Guth_Maynard_2024" in text
    assert "30/13" in text
