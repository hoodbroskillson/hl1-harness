"""Phase 16 Track 14: Tests for 2-Point Logarithmic Chowla & MRT CEGIS Barrier Lab."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hl1_harness.chowla_cegis_barrier import (
    ChowlaCEGISBarrierLab,
    ChowlaCEGISBarrierReport,
    generate_candidate_claims,
    generate_markdown_report,
    make_dyadic_scale_oscillator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "chowla_cegis_barrier_report.md"


@pytest.fixture(scope="module")
def barrier_report() -> ChowlaCEGISBarrierReport:
    """Run the coupled Z3 + ChowlaLab + AdversarialOracle barrier lab once per module."""
    lab = ChowlaCEGISBarrierLab(max_n=25_000)
    return lab.run_full_barrier_lab()


def test_candidate_claim_suite_exact_classification(
    barrier_report: ChowlaCEGISBarrierReport,
) -> None:
    """All 2 valid theorems pass Z3 SAT; all 6 bogus barrier leaps are refuted with minimal UNSAT cores."""
    assert len(barrier_report.verdicts) == 8

    by_name = {v.claim.name: v for v in barrier_report.verdicts}
    for name, v in by_name.items():
        assert v.overall_accepted == v.claim.expected_valid, (
            f"Unexpected acceptance for {name}: got {v.overall_accepted}, expected {v.claim.expected_valid}"
        )
        assert v.z3_feasible == v.claim.expected_valid

        if v.claim.expected_valid:
            assert v.minimal_unsat_core == []
            assert v.barrier_category == "certified_feasible"
            assert v.z3_witness is not None
        else:
            assert len(v.minimal_unsat_core) >= 2
            assert v.barrier_category != "certified_feasible"
            assert len(v.repairs) >= 1
            assert all(r.verified_feasible for r in v.repairs)


def test_six_distinct_barrier_categories_refuted(
    barrier_report: ChowlaCEGISBarrierReport,
) -> None:
    """Verify every bogus claim hits its exact mathematical barrier category."""
    by_name = {v.claim.name: v for v in barrier_report.verdicts}

    expected_categories = {
        "bogus_cesaro_via_entropy_decrement": "dilation_weight_barrier",
        "bogus_log_to_cesaro_tauberian_leap": "tauberian_scale_barrier",
        "bogus_pretentious_character_blindness": "pretentious_barrier",
        "bogus_parity_blind_chowla_to_twin_primes": "parity_barrier",
        "bogus_overlong_mollifier_beyond_bv": "mollifier_bv_barrier",
        "bogus_fixed_prime_entropy_decrement": "entropy_budget_barrier",
    }
    for name, expected_cat in expected_categories.items():
        v = by_name[name]
        assert v.barrier_category == expected_cat, f"{name}: got {v.barrier_category}, expected {expected_cat}"

    # Verify exact rational BV mollifier slack: 3/5 - 1/2 = 1/10
    bv_verdict = by_name["bogus_overlong_mollifier_beyond_bv"]
    assert bv_verdict.repairs[0].exact_slack == "1/10"
    assert abs((bv_verdict.repairs[0].slack or 0.0) - 0.1) < 1e-12


def test_empirical_adversarial_counterexamples(
    barrier_report: ChowlaCEGISBarrierReport,
) -> None:
    """Verify live ChowlaLab & AdversarialOracle counterexamples (chi_5, cos(2.5 log n), 1 +/- lambda)."""
    # 1. Liouville vs pretentious chi_5
    assert barrier_report.liouville_mr.exhibits_mr_cancellation is True
    assert barrier_report.liouville_pretentious_scan.is_pretentious is False
    assert barrier_report.liouville_pretentious_scan.min_distance > 1.0

    assert barrier_report.pretentious_char_scan.is_pretentious is True
    assert barrier_report.pretentious_char_scan.min_distance < 0.5
    assert barrier_report.pretentious_mr.mean_sq_short_avg > barrier_report.liouville_mr.mean_sq_short_avg

    # 2. Archimedean Tauberian counterexample: |Cesàro| ~= 1/sqrt(1 + 2.5^2) while |Log| decays
    sep = barrier_report.missing_lemma.empirical_separation_metrics
    expected_amp = 1.0 / math.sqrt(1.0 + 2.5**2)
    assert abs(sep["archimedean_peak_abs_cesaro"] - expected_amp) < 0.03
    assert sep["archimedean_peak_ratio"] > 2.0

    # 3. Selberg parity barrier on 1 +/- lambda
    assert barrier_report.parity_audit.parity_blind is True
    assert abs(barrier_report.parity_audit.even_to_odd_ratio - 1.0) < 0.1

    # 4. Tao entropy decrement
    assert barrier_report.tao_entropy_decrement.base_entropy_bits > 1.95
    assert barrier_report.tao_entropy_decrement.min_mutual_info < 0.01


def test_missing_analytic_lemma_log_to_cesaro_repair(
    barrier_report: ChowlaCEGISBarrierReport,
) -> None:
    """Verify exact Z3 UNSAT core and SAT repair for Log -> Cesàro 2-point Chowla."""
    ml = barrier_report.missing_lemma
    assert len(ml.exact_unsat_core) == 3
    assert any("has_uniform_scale_tauberian == False" in c for c in ml.exact_unsat_core)
    assert any("claims_cesaro_2pt_chowla == True" in c for c in ml.exact_unsat_core)
    assert ml.repaired_z3_feasible is True
    assert ml.repaired_witness is not None
    assert ml.repaired_witness["has_uniform_scale_tauberian"] is True
    assert ml.repaired_witness["claims_cesaro_2pt_chowla"] is True


def test_dyadic_scale_oscillator_bounded_and_report_artifact(
    barrier_report: ChowlaCEGISBarrierReport,
) -> None:
    """Verify dyadic oscillator is 1-bounded and Markdown report artifact is complete."""
    osc = make_dyadic_scale_oscillator(1000, omega=2.5)
    assert osc[0] == 0.0
    assert float(abs(osc[1:]).max()) <= 1.0 + 1e-12

    md = generate_markdown_report(barrier_report)
    assert "Uniform-Scale Slow-Oscillation" in md
    for claim in generate_candidate_claims():
        assert f"`{claim.name}`" in md

    assert REPORT_PATH.is_file(), f"Expected report artifact at {REPORT_PATH}"
    disk_md = REPORT_PATH.read_text(encoding="utf-8")
    assert "## 1. Candidate Claim CEGIS Audit Matrix" in disk_md
    assert "## 3. Exact Minimum Missing Analytic Lemma" in disk_md
