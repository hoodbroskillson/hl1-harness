"""Phase 16 Track 5 Tests: Deep Bit-Packed Sutherland & Window-Shrink Tabu Compression.

Verifies all six target record dimensions `k in {54, 445, 1223, 3406, 3409, 26370}`
with 100% deterministic admissibility checks (`0` blocking primes across all `p <= k`)
and strict record improvements on `k = 445`, `1,223`, and `26,370` in `< 20s`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hl1_harness.deep_tuple_compress import (
    RECORD_DIMENSIONS,
    DeepTupleCompressionResult,
    render_deep_tuple_markdown,
    run_deep_tuple_campaign,
)
from hl1_harness.h3_sutherland_tighten import verify_admissible_bitmap
from hl1_harness.singular_series import primes_up_to


@pytest.fixture(scope="module")
def campaign_results() -> dict[int, DeepTupleCompressionResult]:
    """Run the full 6-dimension deep tuple compression campaign once (< 10s)."""
    results = run_deep_tuple_campaign(RECORD_DIMENSIONS)
    return {r.k: r for r in results}


def test_all_six_dimensions_deterministically_admissible(
    campaign_results: dict[int, DeepTupleCompressionResult],
) -> None:
    """Every compressed tuple across all 6 dimensions has 0 blocking primes over all p <= k."""
    assert set(campaign_results.keys()) == set(RECORD_DIMENSIONS)
    for k in RECORD_DIMENSIONS:
        r = campaign_results[k]
        assert r.admissible is True
        assert r.blocking_primes_count == 0
        assert r.primes_verified == int(primes_up_to(k).size)
        assert r.final_diameter <= r.prior_diameter
        assert r.tuple_head[0] == 0
        assert r.tuple_tail[-1] == r.final_diameter
        if k <= 5_000:
            assert r.exact_crosscheck_passed is True


def test_new_records_k445_k1223_k26370(
    campaign_results: dict[int, DeepTupleCompressionResult],
) -> None:
    """Strict new admissible diameter records for k = 445 (< 3,200), k = 1,223, and k = 26,370."""
    r445 = campaign_results[445]
    assert r445.beat_prior is True
    assert r445.final_diameter == 3_198
    assert r445.final_diameter < 3_200 < 3_210
    assert r445.improvement_vs_prior == 12

    r1223 = campaign_results[1_223]
    assert r1223.beat_prior is True
    assert r1223.final_diameter == 9_960
    assert r1223.final_diameter < 9_996
    assert r1223.improvement_vs_prior == 36

    r26370 = campaign_results[26_370]
    assert r26370.beat_prior is True
    assert r26370.final_diameter == 297_160
    assert r26370.final_diameter < 297_280
    assert r26370.improvement_vs_prior == 120


def test_honest_local_optima_k54_k3406_k3409(
    campaign_results: dict[int, DeepTupleCompressionResult],
) -> None:
    """k = 54 (Engelsma optimum 270), k = 3,406 (30,606), and k = 3,409 (30,634) match baselines cleanly."""
    assert campaign_results[54].final_diameter == 270
    assert campaign_results[3_406].final_diameter == 30_606
    assert campaign_results[3_406].cold_start_sutherland_diameter is not None
    assert campaign_results[3_406].cold_start_sutherland_diameter > 30_606
    assert campaign_results[3_409].final_diameter == 30_634


def test_negative_admissibility_rejection() -> None:
    """Deterministic bitmap verifier rejects an inadmissible tuple occupying all residues mod 3."""
    bad = np.array([0, 2, 4], dtype=np.int64)  # {0, 2, 1} mod 3 -> blocked by p = 3
    adm, blk, _ = verify_admissible_bitmap(bad, primes_le_k=primes_up_to(3))
    assert adm is False
    assert 3 in blk


def test_markdown_report_rendering(
    campaign_results: dict[int, DeepTupleCompressionResult], tmp_path: Path
) -> None:
    """Markdown report includes all 6 dimensions, exact diameters, and NEW RECORD tags."""
    ordered = [campaign_results[k] for k in RECORD_DIMENSIONS]
    md = render_deep_tuple_markdown(ordered)
    out = tmp_path / "deep_tuple_records.md"
    out.write_text(md, encoding="utf-8")
    text = out.read_text(encoding="utf-8")

    for r in ordered:
        assert f"`{r.k:,}`" in text
        assert f"**`{r.final_diameter:,}`**" in text
    assert text.count("**NEW RECORD**") == 3
