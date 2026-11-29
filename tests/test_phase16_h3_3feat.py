"""Tests for Phase 16 Track 3: 3-Feature (M_1, M_2, S) Classical-BV H_3 Pusher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hl1_harness.h3_3feat_pusher import (
    DEFAULT_PHASE16_H3_SWEEP_CONFIGS,
    PHASE15_H3_2D_DIAMETER,
    PHASE15_H3_2D_K,
    PHASE16_H3_3FEAT_K,
    PHASE16_H3_3FEAT_SPEC,
    Phase16H3ThreeFeatureCertificate,
    run_phase16_h3_3feat_pipeline,
)
from hl1_harness.h3_sub_2500k import PHASE13_H3_DIAMETER, PHASE13_H3_K
from hl1_harness.h3_sutherland_tighten import (
    PHASE12_H3_BASELINE_DIAMETER,
    POLYMATH8B_H3_DIAMETER,
    verify_admissible_bitmap,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_MD_PATH = REPO_ROOT / "results" / "phase16" / "h3_3feat_report.md"


@pytest.fixture(scope="module")
def phase16_h3_cert() -> Phase16H3ThreeFeatureCertificate:
    """Run the live outward-rounded 3-feature mpmath.iv + Sutherland + tabu pipeline once."""
    return run_phase16_h3_3feat_pipeline(
        spec=PHASE16_H3_3FEAT_SPEC,
        configs=DEFAULT_PHASE16_H3_SWEEP_CONFIGS,
    )


def test_phase16_3feat_breaks_2d_floor_and_certifies_above_12(
    phase16_h3_cert: Phase16H3ThreeFeatureCertificate,
) -> None:
    cert = phase16_h3_cert
    assert cert.k == PHASE16_H3_3FEAT_K == 196_150
    assert cert.k < PHASE15_H3_2D_K
    assert cert.k < 196_350  # strictly below the 2D enlarged-simplex floor
    assert cert.k_reduction_vs_phase15 == 350
    assert cert.k_reduction_vs_phase13 == PHASE13_H3_K - 196_150

    # Rigorous outward-rounded mpmath.iv 3-feature certification
    assert cert.sieve_cert.certified is True
    assert cert.sieve_cert.backend == "iv_3feat"
    assert cert.sieve_cert.m == 4
    assert cert.sieve_cert.threshold == 12.0
    assert cert.sieve_cert.epsilon == "1/1024"
    assert cert.sieve_cert.n_boxes == 16
    assert cert.sieve_cert.n_pairs == 136
    assert cert.sieve_cert.quotient_lower > 12.00005
    assert cert.sieve_cert.quotient_lower <= cert.sieve_cert.quotient_upper

    # Direct separation: 2D fails to reach 12.0 at k = 196,150 while 3-feature certifies > 12.0
    assert cert.m_2d_comparison_at_k < 12.0
    assert cert.three_feat_lift_over_2d > 0.001


def test_phase16_3feat_sutherland_and_tabu_beat_phase15_and_are_admissible(
    phase16_h3_cert: Phase16H3ThreeFeatureCertificate,
) -> None:
    cert = phase16_h3_cert
    assert cert.best_tuple.size == 196_150
    assert int(cert.best_tuple[0]) == 0
    assert bool(np.all(np.diff(cert.best_tuple) > 0)), "Tuple must be strictly increasing"
    assert int(cert.best_tuple[-1]) == cert.final_diameter

    # Asymmetric shift strictly beats symmetric centered window
    by_label = {c.label: c for c in cert.candidates}
    assert by_label["asymmetric_shift_125k"].diameter is not None
    assert by_label["symmetric_centered"].diameter is not None
    assert by_label["asymmetric_shift_125k"].diameter < by_label["symmetric_centered"].diameter
    assert cert.sutherland_diameter == 2_618_372

    # Exact-bincount tabu polishing strictly shaves diameter
    assert cert.tabu_swaps_accepted > 0
    assert cert.tabu_net_survivor_gain > 0
    assert cert.tabu_shaved > 0
    assert cert.final_diameter == cert.sutherland_diameter - cert.tabu_shaved
    assert cert.final_diameter == 2_618_282

    # Strictly beats Phase 15 (2,623,238), Phase 13 (2,652,034), Phase 12 (2,794,858), Polymath8b
    assert cert.final_diameter < PHASE15_H3_2D_DIAMETER
    assert cert.diam_reduction_vs_phase15 == PHASE15_H3_2D_DIAMETER - 2_618_282
    assert cert.final_diameter < PHASE13_H3_DIAMETER
    assert cert.final_diameter < PHASE12_H3_BASELINE_DIAMETER
    assert cert.final_diameter < POLYMATH8B_H3_DIAMETER
    assert cert.factor_vs_polymath8b > 9.46

    # 100% deterministic admissibility across all 17,669 primes p <= 196,150
    assert cert.admissible is True
    assert cert.blocking_primes == []
    assert cert.primes_verified == 17_669


def test_phase16_3feat_independent_hintless_prefix_audit(
    phase16_h3_cert: Phase16H3ThreeFeatureCertificate,
) -> None:
    prefix = phase16_h3_cert.best_tuple[:5_000]
    adm, blk, omitted = verify_admissible_bitmap(prefix)
    assert adm is True
    assert blk == []
    assert omitted.size == 669  # pi(5000) == 669


def test_phase16_3feat_summary_and_report_markdown(
    phase16_h3_cert: Phase16H3ThreeFeatureCertificate,
) -> None:
    summary = phase16_h3_cert.to_summary_dict()
    assert summary["k"] == 196_150
    assert summary["final_diameter"] == 2_618_282
    assert summary["admissible"] is True

    md = phase16_h3_cert.render_markdown()
    assert "2,618,282" in md
    assert "196,150" in md

    assert REPORT_MD_PATH.is_file(), f"Missing report: {REPORT_MD_PATH}"
    text = REPORT_MD_PATH.read_text(encoding="utf-8")
    for token in (
        "2,618,282",
        "2,618,372",
        "196,150",
        "12.000101",
        "17,669",
        "2,623,238",
        "2,652,034",
        "24,797,814",
        "admissible = True",
        "iv_3feat",
    ):
        assert token in text, f"Missing token {token!r} in {REPORT_MD_PATH}"
