"""Phase 15 Track B2: Tests for Classical-BV H_6 (m = 7) & Tightened H_4, H_5 Certificates.

Verifies:
  1. Outward-rounded `mpmath.iv` Dusart (2010) prime-window diameter bound (guardrails,
     strict improvement over Rosser-Schoenfeld 1962, consistency with exact known primes).
  2. Rigorous outward-rounded `mpmath.iv` certification of tightened H_4 (m = 5, M > 16)
     and H_5 (m = 6, M > 20) strictly beating Phase 12 in both k and H_{m-1} (H_5 < 14B).
  3. First-ever rigorous classical-BV 2D enlarged-simplex outward-rounded `mpmath.iv`
     certificate for H_6 (m = 7, M > 24, H_6 < 10^12).
  4. Non-certified asymptotic scaling projections for H_7..H_10 and report presence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.arb_enlarged_simplex import _parse_witness_grid
from hl1_harness.h6_and_higher_gaps import (
    ALL_PHASE15_GAP_SPECS,
    DUSART_2010_MIN_N,
    PHASE12_BASELINES,
    PHASE15_H4_SPEC,
    PHASE15_H5_SPEC,
    PHASE15_H6_SPEC,
    build_phase15_gap_witness,
    certify_phase15_gap_spec,
    dusart2010_prime_window_bound,
    project_higher_gaps_asymptotic,
    render_phase15_h6_report,
)
from hl1_harness.tuple_records import rosser_schoenfeld_prime_window_bound


class TestDusart2010PrimeWindowBound:
    """Verify outward-rounded unconditional Dusart (2010) diameter bounds."""

    def test_dusart_domain_guard(self) -> None:
        with pytest.raises(ValueError, match="requires k >="):
            dusart2010_prime_window_bound(DUSART_2010_MIN_N - 1)

    def test_dusart_strictly_tighter_than_rosser_schoenfeld(self) -> None:
        for k in (1_000_000, 11_030_000, 612_500_000, 34_200_000_000):
            du = dusart2010_prime_window_bound(k)
            rs = rosser_schoenfeld_prime_window_bound(k)
            assert du > 0
            assert du < rs
        # Sanity check at k = 1,000,000: p_{1,000,000} = 15,485,863, so the window
        # of 1,000,000 primes > 1,000,000 must have diameter > p_{1,000,000} - 1,000,001.
        assert dusart2010_prime_window_bound(1_000_000) > 15_485_863 - 1_000_001


class TestPhase15WitnessGridAndProjections:
    """Fast structural validation of witness grids and asymptotic projections."""

    def test_all_phase15_specs_grid_valid(self) -> None:
        for spec in ALL_PHASE15_GAP_SPECS:
            est, witness = build_phase15_gap_witness(spec)
            parsed = _parse_witness_grid(witness.to_dict())
            assert parsed[0] == spec["k"]
            assert est > float(spec["threshold"])

    def test_higher_gap_asymptotic_projections(self) -> None:
        projs = project_higher_gaps_asymptotic()
        assert [p["label"] for p in projs] == ["H_7", "H_8", "H_9", "H_10"]
        prev_k = PHASE15_H6_SPEC["k"]
        for p in projs:
            assert p["certified"] is False
            assert p["kind"] == "asymptotic_projection"
            assert p["k_projected"] > prev_k
            assert p["dusart2010_projected"] > p["k_projected"]
            prev_k = p["k_projected"]


class TestPhase15CertifiedH4H5H6:
    """Rigorous outward-rounded classical-BV certificates for H_4, H_5, and H_6."""

    def test_certify_tightened_h4(self) -> None:
        res = certify_phase15_gap_spec(PHASE15_H4_SPEC, backend="iv")
        assert res.certified is True
        assert res.backend == "iv"
        assert res.m == 5
        assert res.k == 11_030_000
        assert res.quotient_lower > 16.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.k < PHASE12_BASELINES["H_4"]["k"]
        assert res.rosser_schoenfeld_diameter < PHASE12_BASELINES["H_4"]["diameter_rs"]
        assert res.dusart2010_diameter < res.rosser_schoenfeld_diameter
        assert res.dusart2010_diameter <= 203_000_000

    def test_certify_tightened_h5_below_14b(self) -> None:
        res = certify_phase15_gap_spec(PHASE15_H5_SPEC, backend="iv")
        assert res.certified is True
        assert res.backend == "iv"
        assert res.m == 6
        assert res.k == 612_500_000
        assert res.quotient_lower > 20.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.k < PHASE12_BASELINES["H_5"]["k"]
        assert res.rosser_schoenfeld_diameter < PHASE12_BASELINES["H_5"]["diameter_rs"]
        assert res.dusart2010_diameter < 14_000_000_000

    def test_certify_first_ever_classical_bv_h6(self) -> None:
        res = certify_phase15_gap_spec(PHASE15_H6_SPEC, backend="iv")
        assert res.certified is True
        assert res.backend == "iv"
        assert res.m == 7
        assert res.k == 34_200_000_000
        assert res.quotient_lower > 24.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.rosser_schoenfeld_diameter < 1_000_000_000_000
        assert res.dusart2010_diameter < res.rosser_schoenfeld_diameter
        assert res.dusart2010_diameter < 920_000_000_000

        # Also verify report renderer produces valid markdown from live result.
        md = render_phase15_h6_report([res], project_higher_gaps_asymptotic())
        assert "H_6" in md
        assert "34,200,000,000" in md

    def test_phase15_report_file_present(self) -> None:
        report = Path("results/phase15/h6_and_higher_certificates.md")
        assert report.exists()
        text = report.read_text(encoding="utf-8")
        assert "34,200,000,000" in text
        assert "11,030,000" in text
        assert "612,500,000" in text
        assert "Dusart" in text
