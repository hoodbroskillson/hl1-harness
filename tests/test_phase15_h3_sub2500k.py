"""Tests for Phase 15 Track B1: Classical-BV H_3 Enlarged-Simplex & Tabu Compression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hl1_harness.h3_sub_2500k import (
    DEFAULT_PHASE15_SWEEP_CONFIGS,
    PHASE13_H3_DIAMETER,
    PHASE13_H3_K,
    PHASE15_H3_SPEC,
    PHASE15_H3_TARGET_K,
    Phase15H3Certificate,
    evaluate_2d_simplex_barrier_probe,
    run_phase15_h3_pipeline,
)
from hl1_harness.h3_sutherland_tighten import (
    PHASE12_H3_BASELINE_DIAMETER,
    POLYMATH8B_H3_DIAMETER,
    verify_admissible_bitmap,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_MD_PATH = REPO_ROOT / "results" / "phase15" / "h3_sub2500k_report.md"


@pytest.fixture(scope="module")
def phase15_h3_cert() -> Phase15H3Certificate:
    """Run the live outward-rounded sieve + asymmetric Sutherland + tabu pipeline once."""
    return run_phase15_h3_pipeline(
        spec=PHASE15_H3_SPEC,
        configs=DEFAULT_PHASE15_SWEEP_CONFIGS,
        run_barrier_probes=False,
    )


def test_phase15_h3_sieve_certifies_strictly_smaller_k(
    phase15_h3_cert: Phase15H3Certificate,
) -> None:
    cert = phase15_h3_cert
    assert cert.k == PHASE15_H3_TARGET_K == 196_500
    assert cert.k < PHASE13_H3_K
    assert cert.k_reduction_vs_phase13 == 2_000

    # Rigorous outward-rounded mpmath.iv / FLINT certification above 12.0
    assert cert.sieve_cert.certified is True
    assert cert.sieve_cert.m == 4
    assert cert.sieve_cert.threshold == 12.0
    assert cert.sieve_cert.epsilon == "1/1024"
    assert cert.sieve_cert.quotient_lower > 12.0002
    assert cert.sieve_cert.quotient_lower <= cert.sieve_cert.quotient_upper


def test_phase15_h3_sutherland_and_tabu_beat_phase13_and_are_admissible(
    phase15_h3_cert: Phase15H3Certificate,
) -> None:
    cert = phase15_h3_cert
    assert cert.best_tuple.size == 196_500
    assert int(cert.best_tuple[0]) == 0
    assert bool(np.all(np.diff(cert.best_tuple) > 0)), "Tuple must be strictly increasing"
    assert int(cert.best_tuple[-1]) == cert.final_diameter

    # Asymmetric shift strictly beats symmetric centered window
    by_label = {c.label: c for c in cert.candidates}
    assert by_label["asymmetric_shift_125k"].diameter is not None
    assert by_label["symmetric_centered"].diameter is not None
    assert by_label["asymmetric_shift_125k"].diameter < by_label["symmetric_centered"].diameter
    assert cert.sutherland_diameter == 2_623_298

    # Exact-bincount tabu polishing strictly shaves diameter
    assert cert.tabu_swaps_accepted > 0
    assert cert.tabu_net_survivor_gain > 0
    assert cert.tabu_shaved > 0
    assert cert.final_diameter == cert.sutherland_diameter - cert.tabu_shaved
    assert cert.final_diameter == 2_623_238

    # Strictly beats Phase 13 (2,652,034), Phase 12 (2,794,858), and Polymath8b (24,797,814)
    assert cert.final_diameter < PHASE13_H3_DIAMETER
    assert cert.diam_reduction_vs_phase13 == PHASE13_H3_DIAMETER - 2_623_238
    assert cert.final_diameter < PHASE12_H3_BASELINE_DIAMETER
    assert cert.final_diameter < POLYMATH8B_H3_DIAMETER
    assert cert.factor_vs_polymath8b > 9.4

    # 100% deterministic admissibility across all 17,694 primes p <= 196,500
    assert cert.admissible is True
    assert cert.blocking_primes == []
    assert cert.primes_verified == 17_694


def test_phase15_h3_independent_hintless_bitmap_audit(
    phase15_h3_cert: Phase15H3Certificate,
) -> None:
    # Re-verify a prefix slice of the winning tuple with zero residue hints
    prefix = phase15_h3_cert.best_tuple[:5_000]
    adm, blk, omitted = verify_admissible_bitmap(prefix)
    assert adm is True
    assert blk == []
    assert omitted.size == 669  # pi(5000) == 669


def test_phase15_h3_honest_2d_simplex_barrier_probe() -> None:
    rows = evaluate_2d_simplex_barrier_probe(k_values=(190_000, 196_000))
    assert len(rows) == 2
    by_k = {r.k: r for r in rows}

    # Both k = 190,000 and k = 196,000 lie strictly below 12.0 in the 2D enlarged simplex
    assert by_k[190_000].float64_m_est < 12.0
    assert by_k[190_000].gap_below_12 < -0.02
    assert by_k[196_000].float64_m_est < 12.0
    assert by_k[190_000].float64_m_est < by_k[196_000].float64_m_est

    # Both respect Polymath8b Corollary 37 upper ceiling
    for r in rows:
        assert r.float64_m_est < r.polymath_cor37_ceiling


def test_phase15_h3_summary_and_report_markdown(
    phase15_h3_cert: Phase15H3Certificate,
) -> None:
    summary = phase15_h3_cert.to_summary_dict()
    assert summary["k"] == 196_500
    assert summary["final_diameter"] == 2_623_238
    assert summary["admissible"] is True

    md = phase15_h3_cert.render_markdown()
    assert "2,623,238" in md
    assert "196,500" in md

    assert REPORT_MD_PATH.is_file(), f"Missing report: {REPORT_MD_PATH}"
    text = REPORT_MD_PATH.read_text(encoding="utf-8")
    for token in (
        "2,623,238",
        "2,623,298",
        "196,500",
        "12.000226",
        "17,694",
        "2,652,034",
        "2,794,858",
        "24,797,814",
        "admissible = True",
        "Honest Barrier Analysis",
    ):
        assert token in text, f"Missing token {token!r} in {REPORT_MD_PATH}"
