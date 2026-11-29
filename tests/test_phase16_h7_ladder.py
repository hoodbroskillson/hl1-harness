"""Phase 16 Track 4: Tests for Classical-BV 3-Feature (M_1, M_2, S) Gap Ladder (H_4 .. H_7).

Verifies:
  1. Witness decoding, grid alignment, and `gl_order >= 12` soundness guard.
  2. Rigorous outward-rounded `mpmath.iv` 3-feature certification of tightened H_4 (M > 16),
     H_5 (M > 20), and H_6 (M > 24, strictly below 900B via Dusart 2010) beating Phase 15.
  3. First-ever rigorous classical-BV outward-rounded `mpmath.iv` certificate for H_7
     (m = 8, M > 28, k = 1,868,000,000,000, RS < 60T, Dusart 2010 < 58T).
  4. Non-certified asymptotic scaling projections for H_8..H_10 and report presence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.h2_3407_pusher import _parse_3feat_witness_grid
from hl1_harness.h7_3feat_ladder import (
    ALL_PHASE16_LADDER_SPECS,
    PHASE15_BASELINES,
    PHASE16_H4_SPEC,
    PHASE16_H5_SPEC,
    PHASE16_H6_SPEC,
    PHASE16_H7_SPEC,
    certify_3feat_high_gl,
    certify_phase16_rung,
    load_phase16_3feat_witness,
    project_h8_to_h10_asymptotic,
    render_phase16_ladder_report,
)


class TestPhase16LadderStructureAndGuards:
    """Fast structural validation of 3-feature witnesses, guards, and projections."""

    def test_all_witnesses_decode_and_align(self) -> None:
        for spec in ALL_PHASE16_LADDER_SPECS:
            w = load_phase16_3feat_witness(spec)
            parsed = _parse_3feat_witness_grid(w.to_dict())
            assert parsed[0] == spec["k"]
            M = len(w.boxes)
            assert len(w.heights) == M * (M + 1) // 2

    def test_gl_order_guard(self) -> None:
        w = load_phase16_3feat_witness(PHASE16_H4_SPEC)
        with pytest.raises(ValueError, match="gl_order must be >= 12"):
            certify_3feat_high_gl(w, threshold=16.0, gl_order=8)

    def test_h8_to_h10_asymptotic_projections(self) -> None:
        projs = project_h8_to_h10_asymptotic()
        assert [p["label"] for p in projs] == ["H_8", "H_9", "H_10"]
        prev_k = PHASE16_H7_SPEC["k"]
        for p in projs:
            assert p["certified"] is False
            assert p["kind"] == "asymptotic_projection"
            assert p["k_projected"] > prev_k
            assert p["dusart2010_projected"] > p["k_projected"]
            prev_k = p["k_projected"]


class TestPhase16CertifiedH4H5H6H7Ladder:
    """Live outward-rounded `mpmath.iv` 3-feature certifications for H_4, H_5, H_6, and H_7."""

    def test_certify_h4_3feat_beats_phase15(self) -> None:
        res = certify_phase16_rung(PHASE16_H4_SPEC)
        assert res.certified is True
        assert res.m == 5
        assert res.k == 11_015_000
        assert res.quotient_lower > 16.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.k < PHASE15_BASELINES["H_4"]["k"]
        assert res.rosser_schoenfeld_diameter < PHASE15_BASELINES["H_4"]["diameter_rs"]
        assert res.dusart2010_diameter < PHASE15_BASELINES["H_4"]["diameter_dusart"]
        assert res.dusart2010_diameter <= 202_000_000

    def test_certify_h5_3feat_beats_phase15(self) -> None:
        res = certify_phase16_rung(PHASE16_H5_SPEC)
        assert res.certified is True
        assert res.m == 6
        assert res.k == 611_000_000
        assert res.quotient_lower > 20.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.k < PHASE15_BASELINES["H_5"]["k"]
        assert res.rosser_schoenfeld_diameter < PHASE15_BASELINES["H_5"]["diameter_rs"]
        assert res.dusart2010_diameter < PHASE15_BASELINES["H_5"]["diameter_dusart"]
        assert res.dusart2010_diameter < 13_800_000_000

    def test_certify_h6_3feat_strictly_below_900b(self) -> None:
        res = certify_phase16_rung(PHASE16_H6_SPEC)
        assert res.certified is True
        assert res.m == 7
        assert res.k == 33_735_000_000
        assert res.quotient_lower > 24.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.k < PHASE15_BASELINES["H_6"]["k"]
        assert res.rosser_schoenfeld_diameter < PHASE15_BASELINES["H_6"]["diameter_rs"]
        assert res.dusart2010_diameter < PHASE15_BASELINES["H_6"]["diameter_dusart"]
        assert res.dusart2010_diameter < 900_000_000_000

    def test_certify_first_ever_classical_bv_h7(self) -> None:
        res = certify_phase16_rung(PHASE16_H7_SPEC)
        assert res.certified is True
        assert res.m == 8
        assert res.k == 1_868_000_000_000
        assert res.quotient_lower > 28.0
        assert res.quotient_lower <= res.quotient_upper
        assert res.rosser_schoenfeld_diameter < 60_000_000_000_000
        assert res.dusart2010_diameter < res.rosser_schoenfeld_diameter
        assert res.dusart2010_diameter < 58_000_000_000_000

        md = render_phase16_ladder_report([res], project_h8_to_h10_asymptotic())
        assert "H_7" in md
        assert "1,868,000,000,000" in md

    def test_phase16_ladder_report_present(self) -> None:
        report = Path("results/phase16/h7_3feat_ladder_report.md")
        assert report.exists()
        text = report.read_text(encoding="utf-8")
        assert "1,868,000,000,000" in text
        assert "899,875,746,098" in text
        assert "13,756,865,914" in text
        assert "201,826,492" in text
