"""Phase 15 Track C3 tests: Certified Guth-Maynard Goldbach & Sharper Chen 4D Harman LP."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path

import pytest

from hl1_harness.goldbach_chen_certified import (
    PINTZ_UNCONDITIONAL_DELTA,
    GoldbachChenCertifiedReport,
    _solve_pintz_dh_conservative_z3,
    _verify_bridge_unsat_barrier,
    run_goldbach_chen_certified_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase15" / "goldbach_chen_certified_report.md"


@pytest.fixture(scope="module")
def certified_report() -> GoldbachChenCertifiedReport:
    """Run the full coupled Goldbach + Chen certified pipeline once for the test module."""
    return run_goldbach_chen_certified_pipeline(fft_x=2048)


def test_goldbach_exact_rational_bounds_and_z3_verification(
    certified_report: GoldbachChenCertifiedReport,
) -> None:
    """Verify exact Fraction Goldbach exceptional-set bounds and Z3 certificates."""
    by_name = {b.regime_name: b for b in certified_report.goldbach_bounds}
    assert set(by_name) == {
        "Pintz_2018_2023",
        "Guth_Maynard_2024_Transfer",
        "Density_Hypothesis",
        "GRH",
    }

    pintz = by_name["Pintz_2018_2023"]
    assert pintz.conditional_status == "unconditional"
    assert pintz.a_max == Fraction(12, 5)
    assert pintz.sigma_star == Fraction(3, 4)
    assert pintz.delta_bridge == Fraction(18, 25) == PINTZ_UNCONDITIONAL_DELTA
    assert pintz.delta_pintz_dh_conservative == Fraction(18, 25)
    assert pintz.delta_checker_ref == Fraction(18, 25)
    assert pintz.improvement_vs_pintz == Fraction(0, 1)
    assert pintz.z3_bridge_verified is True
    assert pintz.z3_unsat_barrier_verified is True
    assert len(pintz.unsat_core) >= 2

    gm = by_name["Guth_Maynard_2024_Transfer"]
    assert gm.conditional_status == "conditional_dirichlet_transfer"
    assert gm.a_max == Fraction(30, 13)
    assert gm.sigma_star == Fraction(7, 10)
    assert gm.delta_bridge == Fraction(87, 130)
    assert gm.minor_saving_bridge == Fraction(43, 130)
    assert gm.improvement_vs_pintz == Fraction(-33, 650)
    assert gm.delta_pintz_dh_conservative == Fraction(453, 650)
    assert gm.z3_bridge_verified is True
    assert gm.z3_unsat_barrier_verified is True
    assert len(gm.unsat_core) >= 2

    dh = by_name["Density_Hypothesis"]
    assert dh.conditional_status == "conditional_DH"
    assert dh.a_max == Fraction(2, 1)
    assert dh.delta_bridge == Fraction(1, 2)
    assert dh.delta_checker_ref == Fraction(1, 2)
    assert dh.improvement_vs_pintz == Fraction(-11, 50)
    assert dh.z3_bridge_verified is True
    assert dh.z3_unsat_barrier_verified is True

    grh = by_name["GRH"]
    assert grh.delta_bridge == Fraction(0, 1)
    assert grh.z3_bridge_verified is True

    # Strict monotone ordering of exceptional-set exponents
    assert (
        grh.delta_bridge
        < dh.delta_bridge
        < gm.delta_bridge
        < gm.delta_pintz_dh_conservative
        < pintz.delta_bridge
    )


def test_goldbach_z3_helpers_direct() -> None:
    """Directly verify Z3 Pintz-DH conservative solver and UNSAT barrier helper."""
    delta_gm, ok_gm = _solve_pintz_dh_conservative_z3(Fraction(30, 13))
    assert ok_gm is True
    assert delta_gm == Fraction(453, 650)

    # Attempting to beat 87/130 under Guth-Maynard bridge axioms must be UNSAT
    unsat_ok, core = _verify_bridge_unsat_barrier(Fraction(30, 13), Fraction(2, 3))
    assert unsat_ok is True
    assert any("delta_G <= 2/3" in c for c in core)

    # Asking for Delta <= 87/130 itself is feasible (not UNSAT)
    sat_probe, _ = _verify_bridge_unsat_barrier(Fraction(30, 13), Fraction(87, 130))
    assert sat_probe is False


def test_envelope_dominance_and_fft_sanity(
    certified_report: GoldbachChenCertifiedReport,
) -> None:
    """Verify universal zero-density dominance and FFT circle-method cross-check."""
    assert all(certified_report.envelope_dominance.values())

    fft = certified_report.fft_comparison
    assert fft.von_mangoldt.exceptional_count == 0
    assert fft.von_mangoldt.max_parseval_error < 1e-8
    assert fft.parity_even.nonzero_prime_support == 0
    assert fft.parity_even_illusion_ratio > 0.8


def test_chen_constant_sharpened_exact_rational_primal_dual(
    certified_report: GoldbachChenCertifiedReport,
) -> None:
    """Verify outward-rounded mpmath.iv + exact Fraction primal/dual Chen certificates."""
    by_label = {c.label: c for c in certified_report.chen_certificates}
    assert len(by_label) == 4

    for cert in certified_report.chen_certificates:
        assert cert.primal_verified is True
        assert cert.dual_verified is True
        assert cert.weak_duality_verified is True
        assert cert.prime_certified is True
        assert cert.certified_net_lo > Fraction(0, 1)
        assert cert.certified_net_lo <= cert.certified_net_hi
        assert cert.duality_gap >= Fraction(0, 1)
        assert cert.max_primal_chain_sum <= Fraction(1, 1)
        assert cert.min_dual_slack >= Fraction(0, 1)
        assert cert.c_chen_lo_float <= cert.float_lp_net + 1e-9 <= cert.c_chen_hi_float + 2e-9

    # Strict sharpening over Phase 12 baselines
    bv = by_label["BV_classical_sharpened"]
    assert bv.gain_over_phase12 is not None and bv.gain_over_phase12 > 0.16
    assert bv.certified_net_lo > Fraction(37, 100)

    bfi = by_label["BFI_bilinear_sharpened"]
    assert bfi.gain_over_phase12 is not None and bfi.gain_over_phase12 > 0.24
    assert bfi.certified_net_lo > Fraction(132, 100)

    may055 = by_label["Maynard_AP_055_sharpened"]
    assert may055.gain_over_phase12 is not None and may055.gain_over_phase12 > 0.28
    assert may055.certified_net_lo > Fraction(140, 100)

    may059 = by_label["Maynard_AP_059_pushed"]
    assert may059.certified_net_lo > Fraction(147, 100)
    assert certified_report.best_chen_certificate.label == "Maynard_AP_059_pushed"


def test_twin_primes_parity_barrier_dual_honesty(
    certified_report: GoldbachChenCertifiedReport,
) -> None:
    """Verify exact rational Farkas dual certifies certified_net_hi < 0 for Twin Primes."""
    tw = certified_report.twin_parity_audit
    assert tw.primal_verified is True
    assert tw.dual_verified is True
    assert tw.weak_duality_verified is True
    assert tw.parity_barrier_certified is True
    assert tw.prime_certified is False
    assert tw.certified_net_hi < Fraction(0, 1)


def test_report_serialization_and_artifact_file(
    certified_report: GoldbachChenCertifiedReport,
) -> None:
    """Verify JSON serialization, rendered Markdown, and generated Phase 15 report artifact."""
    payload = certified_report.to_dict()
    encoded = json.dumps(payload)
    assert len(encoded) > 500

    md = certified_report.render_markdown()
    for token in (
        "18/25",
        "87/130",
        "453/650",
        "1/2",
        "unconditional_BV",
        "BFI_bilinear",
        "Maynard_trilinear_AP",
        "Parity-Barrier",
    ):
        assert token in md

    assert REPORT_PATH.exists(), f"Missing generated report at {REPORT_PATH}"
    disk_text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Phase 15 Track C3" in disk_text
    assert "87/130" in disk_text
    assert "Maynard_AP_059_pushed" in disk_text
