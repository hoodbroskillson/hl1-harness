"""Phase 9 Workstream 1 tests: Layer-Cake outward-rounded mpmath.iv certificates for H_3, H_4, H_5."""

from __future__ import annotations

import pytest

from hl1_harness.layercake_h3_h4_h5 import (
    CERTIFIED_LAYERCAKE_H3,
    CERTIFIED_LAYERCAKE_H4,
    CERTIFIED_LAYERCAKE_H5,
    LayerCakeMultiPrimeRecord,
    evaluate_layercake_float64,
    render_markdown,
    verify_all_layercake_h3_h4_h5,
)


@pytest.fixture(scope="module")
def verified_records() -> list[LayerCakeMultiPrimeRecord]:
    """Re-verify all three exact rational Layer-Cake specs in outward-rounded mpmath.iv once."""
    return verify_all_layercake_h3_h4_h5()


def test_h3_layercake_iv_certificate(verified_records: list[LayerCakeMultiPrimeRecord]) -> None:
    """H_3 (m=4, M_k > 12.0) slashes k < 1,000,000 and H_3 far below Phase 8's 22,609,392."""
    rec = verified_records[0]
    assert rec.label == "H_3"
    assert rec.m == 4
    assert rec.threshold == 12.0
    assert rec.k == CERTIFIED_LAYERCAKE_H3["k"]
    assert rec.k < 1_000_000
    assert rec.k < 1_400_571  # Phase 8 baseline
    assert rec.certified_iv is True
    assert rec.M_k_lower_bound > 12.0
    assert rec.diameter_upper_bound < 15_000_000
    assert rec.diameter_upper_bound < 22_609_392  # Phase 8 baseline
    assert "prime_window[" in rec.diameter_method


def test_h4_layercake_iv_certificate(verified_records: list[LayerCakeMultiPrimeRecord]) -> None:
    """H_4 (m=5, M_k > 16.0) slashes k < 60,000,000 and H_4 far below Phase 8's 1,784,395,719."""
    rec = verified_records[1]
    assert rec.label == "H_4"
    assert rec.m == 5
    assert rec.threshold == 16.0
    assert rec.k == CERTIFIED_LAYERCAKE_H4["k"]
    assert rec.k < 60_000_000
    assert rec.k < 82_382_813  # Phase 8 baseline
    assert rec.certified_iv is True
    assert rec.M_k_lower_bound > 16.0
    assert rec.diameter_upper_bound < 1_200_000_000
    assert rec.diameter_upper_bound < 1_784_395_719  # Phase 8 baseline
    assert "rosser_schoenfeld" in rec.diameter_method


def test_h5_layercake_iv_certificate(verified_records: list[LayerCakeMultiPrimeRecord]) -> None:
    """H_5 (m=6, M_k > 20.0) achieves first-ever unconditional outward-rounded mpmath.iv certificate."""
    rec = verified_records[2]
    assert rec.label == "H_5"
    assert rec.m == 6
    assert rec.threshold == 20.0
    assert rec.k == CERTIFIED_LAYERCAKE_H5["k"]
    assert rec.k < 3_000_000_000
    assert rec.certified_iv is True
    assert rec.M_k_lower_bound > 20.0
    assert rec.diameter_upper_bound < 80_000_000_000
    assert "rosser_schoenfeld" in rec.diameter_method


def test_float64_evaluator_agrees_with_iv_certificate(
    verified_records: list[LayerCakeMultiPrimeRecord],
) -> None:
    """Fast vectorized float64 evaluator closely tracks outward-rounded mpmath.iv lower bound."""
    rec = verified_records[0]
    from fractions import Fraction

    est, u_arr, th_arr = evaluate_layercake_float64(
        rec.k,
        float(Fraction(rec.A1_str)),
        float(Fraction(rec.B1_str)),
        float(Fraction(rec.beta1_str)),
        float(Fraction(rec.T_str)),
        n_layers=192,
    )
    assert est > 12.0
    assert abs(est - rec.M_k_lower_bound) < 1e-3
    assert len(u_arr) == len(th_arr)
    assert len(u_arr) >= 128


def test_render_markdown_progression_tables(
    verified_records: list[LayerCakeMultiPrimeRecord],
) -> None:
    """Markdown report contains Phase 6 -> Phase 8 -> Phase 9 progression tables and all 3 specs."""
    md = render_markdown(verified_records)
    assert "Phase 6" in md
    assert "Phase 8" in md
    assert "Phase 9" in md
    assert "921,594" in md
    assert "14,471,560" in md
    assert "52,609,988" in md
    assert "1,114,898,332" in md
    assert "2,975,397,587" in md
    assert "75,546,722,243" in md
    assert "YES" in md
