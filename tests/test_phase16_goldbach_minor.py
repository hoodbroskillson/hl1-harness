"""Phase 16 Track 13 tests for the Unified Goldbach Minor-Arc + Exact Large-Value Engine."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.goldbach_minor_arc_lv import (
    GoldbachMinorArcLVEngine,
    compute_goldbach_regime_certificates,
    evaluate_minor_arc_large_value_grid,
    format_goldbach_minor_arc_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "goldbach_minor_arc_report.md"


def test_exact_rational_exceptional_set_regimes_and_transfer_flags() -> None:
    """Verify exact Fraction exceptional-set exponents and Dirichlet L-function transfer flags."""
    certs = compute_goldbach_regime_certificates()
    assert set(certs.keys()) == {"Huxley_1972", "Guth_Maynard_2024", "Density_Hypothesis"}

    hux = certs["Huxley_1972"]
    assert hux.a_max == Fraction(12, 5)
    assert hux.peak_sigma == Fraction(3, 4)
    assert hux.theta_zd == Fraction(7, 12)
    assert hux.delta_goldbach == Fraction(18, 25)
    assert hux.minor_saving == Fraction(7, 25)
    assert hux.unconditional_for_goldbach is True
    assert hux.conditional_on_dirichlet_transfer is False
    assert hux.z3_verified is True

    gm = certs["Guth_Maynard_2024"]
    assert gm.a_max == Fraction(30, 13)
    assert gm.peak_sigma == Fraction(7, 10)
    assert gm.theta_zd == Fraction(17, 30)
    assert gm.delta_goldbach == Fraction(87, 130)
    assert gm.minor_saving == Fraction(43, 130)
    assert gm.unconditional_for_goldbach is False
    assert gm.conditional_on_dirichlet_transfer is True
    assert "Dirichlet L-function" in gm.transfer_note
    assert gm.z3_verified is True

    dh = certs["Density_Hypothesis"]
    assert dh.a_max == Fraction(2, 1)
    assert dh.peak_sigma == Fraction(1, 2)
    assert dh.theta_zd == Fraction(1, 2)
    assert dh.delta_goldbach == Fraction(1, 2)
    assert dh.minor_saving == Fraction(1, 2)
    assert dh.unconditional_for_goldbach is False
    assert dh.z3_verified is True

    # Exact rational improvement chain
    assert hux.delta_goldbach - gm.delta_goldbach == Fraction(33, 650)
    assert gm.delta_goldbach - dh.delta_goldbach == Fraction(11, 65)


def test_exact_large_value_minor_arc_dominance_grid() -> None:
    """Verify exact rational regime-envelope dominance E_LVC <= E_GM <= E_HUX."""
    grid = evaluate_minor_arc_large_value_grid()
    assert len(grid) >= 5

    for row in grid:
        assert row.e_lvc <= row.e_gm <= row.e_hux
        assert row.gm_saving_over_hux >= 0
        assert row.lvc_saving_over_gm >= 0

    # At (sigma=3/4, eta=2/3), GM strictly improves Huxley: 2/3 -> 3/5 (saving 1/15)
    pt = next(r for r in grid if r.sigma == Fraction(3, 4) and r.eta == Fraction(2, 3))
    assert pt.e_hux == Fraction(2, 3)
    assert pt.e_gm == Fraction(3, 5)
    assert pt.e_lvc == Fraction(1, 3)
    assert pt.gm_saving_over_hux == Fraction(1, 15)
    assert pt.lvc_saving_over_gm == Fraction(4, 15)


def test_parseval_energy_conservation_and_major_arc_dominance() -> None:
    """Verify exact L^2 & L^4 Parseval energy conservation and major-arc concentration."""
    engine = GoldbachMinorArcLVEngine(x=4_096, major_Q=12, major_delta=8.0)
    report = engine.run_full_analysis()

    assert report.horizon_x == 4_096
    assert report.fft_size == 16_384
    assert 0.0 < report.major_arc_measure < 0.05

    vm = report.models["von_mangoldt"]
    assert vm.primes_in_support > 500
    assert vm.l2_parseval_error < 1e-12
    assert vm.l4_parseval_error < 1e-12
    assert vm.max_pointwise_parseval_error < 1e-9
    assert vm.exceptional_count_all == 0
    assert vm.exceptional_count_bulk == 0

    # Major arcs occupy <5% of frequency measure yet carry >95% of L^4 Goldbach energy
    assert vm.l4_minor_fraction < 0.05
    assert 0.95 <= vm.major_to_hl_ratio <= 1.05
    assert 0.95 <= vm.total_to_hl_ratio <= 1.05
    assert vm.major_hl_correlation > 0.98

    # Exact orthogonality L^2 and L^4 energy conservation across all four models
    for m in report.models.values():
        assert m.l2_parseval_error < 1e-12
        assert m.l4_parseval_error < 1e-12
        assert m.max_pointwise_parseval_error < 1e-9
        assert abs((m.l4_major + m.l4_minor) - m.l4_total) / m.l4_total < 1e-14


def test_adversarial_one_plus_minus_lambda_parity_and_pretentious_audits() -> None:
    """Verify 1+lambda zero-prime illusion, 1-lambda parity match, and chi_5 collapse."""
    engine = GoldbachMinorArcLVEngine(x=4_096, major_Q=12, major_delta=8.0)
    report = engine.run_full_analysis()

    pa = report.parity_audit
    pe = report.models["parity_even"]
    po = report.models["parity_odd"]
    pc = report.models["pretentious_chi"]

    # 1 + lambda (parity_even) has ZERO primes yet reproduces Goldbach major arcs & zero bulk exceptions
    assert pa.parity_even_has_zero_primes is True
    assert pe.primes_in_support == 0
    assert pa.parity_even_bulk_exceptions == 0
    assert pa.parity_illusion_confirmed is True
    assert pa.parity_even_major_hl_corr > 0.95
    assert 0.80 <= pa.parity_even_vs_vm_major_energy_ratio <= 1.25

    # 1 - lambda (parity_odd) also matches major-arc L^4 energy closely
    assert po.primes_in_support > 500
    assert 0.80 <= pa.parity_odd_vs_vm_major_energy_ratio <= 1.25

    # Pretentious Siegel-zero twist chi_5 collapses major arcs (~0.25) and creates bulk exceptions
    assert pa.pretentious_collapse_confirmed is True
    assert 0.20 <= pc.major_to_hl_ratio <= 0.35
    assert pc.exceptional_count_bulk > 20


def test_report_markdown_formatting_and_artifact() -> None:
    """Verify generated report artifact and JSON serialization contain all required numbers."""
    engine = GoldbachMinorArcLVEngine(x=2_048, major_Q=10, major_delta=6.0)
    report = engine.run_full_analysis()
    payload = report.to_dict()
    assert payload["gm_vs_huxley_delta_drop"] == "33/650"
    assert payload["dh_vs_gm_delta_drop"] == "11/65"

    md = format_goldbach_minor_arc_report(report)
    assert "18/25" in md
    assert "87/130" in md
    assert "1/2" in md
    assert "Conditional on $L$-function transfer" in md

    assert REPORT_PATH.exists(), f"Missing report artifact at {REPORT_PATH}"
    disk_md = REPORT_PATH.read_text(encoding="utf-8")
    for snippet in ("12/5", "30/13", "18/25", "87/130", "33/650", "parity_even", "pretentious_chi"):
        assert snippet in disk_md, f"Missing {snippet!r} in {REPORT_PATH}"
