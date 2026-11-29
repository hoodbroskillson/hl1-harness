"""Tests for Phase 13 Workstream 5: Tightened Unconditional Classical-BV H_3 Sutherland Certificate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hl1_harness.h3_sutherland_tighten import (
    DEFAULT_H3_SWEEP_CONFIGS,
    H3_TARGET_K,
    PHASE12_H3_BASELINE_DIAMETER,
    POLYMATH8B_H3_DIAMETER,
    tighten_h3_sutherland,
    verify_admissible_bitmap,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_MD_PATH = REPO_ROOT / "results" / "phase13" / "h3_sutherland_certificate.md"


def test_verify_admissible_bitmap_matches_verify_admissible_large_k() -> None:
    # Admissible 3-tuple: {0, 2, 6} (omits 1 mod 2, 1 mod 3)
    good = np.array([0, 2, 6], dtype=np.int64)
    adm_b, blk_b, omitted_b = verify_admissible_bitmap(good)
    adm_l, blk_l = verify_admissible_large_k(good)
    assert adm_b is True and adm_l is True
    assert blk_b == [] and blk_l == []
    assert omitted_b.size == 2  # primes 2 and 3

    # Inadmissible 3-tuple: {0, 2, 4} covers all residues mod 3
    bad = np.array([0, 2, 4], dtype=np.int64)
    adm_b2, blk_b2, _ = verify_admissible_bitmap(bad)
    adm_l2, blk_l2 = verify_admissible_large_k(bad)
    assert adm_b2 is False and adm_l2 is False
    assert blk_b2 == [3] and blk_l2 == [3]


def test_h3_sutherland_tightening_beats_phase12_and_is_deterministically_admissible() -> None:
    cert = tighten_h3_sutherland(
        k=H3_TARGET_K,
        configs=DEFAULT_H3_SWEEP_CONFIGS,
        greedy_end_prime=35_000,
        verify_with_large_k=False,
    )

    assert cert.k == 198_500
    assert cert.best_tuple.size == 198_500
    assert int(cert.best_tuple[0]) == 0
    assert bool(np.all(np.diff(cert.best_tuple) > 0)), "Tuple must be strictly increasing"
    assert int(cert.best_tuple[-1]) == cert.diameter

    # Deterministic admissibility across all 17,864 primes p <= 198,500
    assert cert.admissible is True
    assert cert.blocking_primes == []
    assert cert.primes_verified == 17_864

    # Strictly beats Phase 12 raw prime-window baseline (2,794,858) and Polymath8b (24,797,814)
    assert cert.diameter < PHASE12_H3_BASELINE_DIAMETER
    assert cert.diameter == 2_652_034
    assert cert.reduction_vs_phase12 == PHASE12_H3_BASELINE_DIAMETER - 2_652_034
    assert cert.pct_reduction_vs_phase12 > 5.0
    assert cert.diameter < POLYMATH8B_H3_DIAMETER
    assert cert.factor_vs_polymath8b > 9.3

    # Asymmetric shift strictly beats the symmetric centered window
    by_label = {c.label: c for c in cert.candidates}
    assert by_label["asymmetric_shift_125k"].diameter is not None
    assert by_label["symmetric_centered"].diameter is not None
    assert by_label["asymmetric_shift_125k"].diameter < by_label["symmetric_centered"].diameter

    # Summary dict & markdown rendering sanity
    summary = cert.to_summary_dict()
    assert summary["diameter"] == 2_652_034
    assert summary["admissible"] is True
    md = cert.render_markdown()
    assert "2,652,034" in md
    assert "2,794,858" in md
    assert "24,797,814" in md


def test_phase13_h3_sutherland_certificate_markdown_exists_and_is_complete() -> None:
    assert CERT_MD_PATH.is_file(), f"Missing Phase 13 H_3 certificate: {CERT_MD_PATH}"
    text = CERT_MD_PATH.read_text(encoding="utf-8")
    for token in (
        "2,652,034",
        "198,500",
        "2,652,500",
        "-1,201,250",
        "15,000",
        "17,864",
        "2,794,858",
        "24,797,814",
        "12.000992",
        "admissible = True",
    ):
        assert token in text, f"Missing token {token!r} in {CERT_MD_PATH}"
