"""Phase 17 Track 29 Tests: Large Gaps Between Primes (Rankin 1938 & FGKMT 2016/2018) Lab."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.large_prime_gaps_fgkmt import (
    OEIS_A048670_EXACT,
    LargePrimeGapsLabResult,
    render_large_prime_gaps_markdown,
    run_large_prime_gaps_lab,
    verify_prime_covering_system,
)


@pytest.fixture(scope="module")
def lab_result() -> LargePrimeGapsLabResult:
    """Run the full Phase 17 Track 29 lab once per test module (< 5s)."""
    return run_large_prime_gaps_lab(dps=50, empirical_limit=500_000)


def test_rankin_progression_iv_and_monotonicity(lab_result: LargePrimeGapsLabResult) -> None:
    """All 8 Rankin -> FGKMT milestones have rigorous outward-rounded enclosures and strict ordering."""
    assert len(lab_result.milestones) == 8
    assert lab_result.ladder_strictly_monotone is True

    by_name = {m.name: m for m in lab_result.milestones}
    assert by_name["Rankin_1938"].rankin_c_lower is not None
    assert abs(by_name["Rankin_1938"].rankin_c_lower - 1.0 / 3.0) < 1e-12
    assert 0.8905 < (by_name["Schonhage_1963"].rankin_c_lower or 0.0) < 0.8906
    assert 1.7810 < (by_name["Rankin_1963"].rankin_c_lower or 0.0) < 1.7811
    assert 2.3377 < (by_name["Maier_Pomerance_1990"].rankin_c_lower or 0.0) < 2.3379
    assert 3.5621 < (by_name["Pintz_1997"].rankin_c_lower or 0.0) < 3.5622
    assert by_name["FGKMT_2016_2018"].is_unbounded is True

    # FGKMT strictly exceeds Rankin by log_3(X) > 1 for X >= 10^100
    for row in lab_result.scale_rows:
        if row.log10_x >= 100:
            assert row.fgkmt_over_rankin_lo > 1.0
            assert row.fgkmt_scale_lo > row.rankin_scale_hi


def test_exact_jacobsthal_small_primorials(lab_result: LargePrimeGapsLabResult) -> None:
    """Exact j(P_k) on (Z/P_k Z)^* matches OEIS A048670: 2, 4, 6, 10, 14, 22."""
    expected = [2, 4, 6, 10, 14, 22]
    assert [r.exact_j for r in lab_result.exact_jacobsthal] == expected
    assert all(r.matches_oeis for r in lab_result.exact_jacobsthal)


def test_explicit_covering_systems_and_crt_witnesses(lab_result: LargePrimeGapsLabResult) -> None:
    """Every explicit prime covering system is 100% verified (0 uncovered) and valid <= exact j(P_k)."""
    by_k = {r.k: r for r in lab_result.covering_records}
    for k, rec in by_k.items():
        assert rec.covering_verified is True
        assert rec.uncovered_count == 0
        assert rec.proven_j_lower_bound == rec.covered_run_L + 1
        if k in OEIS_A048670_EXACT:
            assert rec.proven_j_lower_bound <= OEIS_A048670_EXACT[k]
        if k <= 25:
            assert rec.crt_verified is True
            assert rec.crt_witness_digits is not None and rec.crt_witness_digits >= 1

    # Exact matches on k = 6..10
    for k in (6, 7, 8, 9, 10):
        assert by_k[k].proven_j_lower_bound == OEIS_A048670_EXACT[k]
    # Strong lower bound at k = 50
    assert by_k[50].proven_j_lower_bound >= 550

    # Negative test: incomplete covering must be rejected
    ok, unc, first = verify_prime_covering_system({2: 0, 3: 0}, L=6)
    assert ok is False
    assert unc == 2  # 1 and 5 uncovered
    assert first == 1


def test_empirical_max_gaps_up_to_500k(lab_result: LargePrimeGapsLabResult) -> None:
    """Empirical audit up to 500,000 matches exact prime count (41,538) and max gap 114."""
    emp = lab_result.empirical_audit
    assert emp.limit == 500_000
    assert emp.prime_count == 41_538
    assert emp.max_gap == 114
    assert emp.max_gap_pair == (492_113, 492_227)
    assert len(emp.record_ladder) >= 15
    assert emp.max_cramer_ratio < emp.granville_constant  # < 2*e^{-gamma} ~= 1.1229 for all p >= 7
    assert all(row.cramer_ratio < 1.0 for row in emp.record_ladder if row.p_start >= 23)
    assert emp.checkpoints[-1].max_gap == 114
    assert emp.checkpoints[-1].cramer_ratio < 0.70


def test_markdown_report_rendering(lab_result: LargePrimeGapsLabResult, tmp_path: Path) -> None:
    """Markdown report renders all 3 pillars cleanly."""
    md = render_large_prime_gaps_markdown(lab_result)
    out = tmp_path / "large_prime_gaps_report.md"
    out.write_text(md, encoding="utf-8")
    text = out.read_text(encoding="utf-8")
    assert "FGKMT_2016_2018" in text
    assert "Pintz_1997" in text
    assert "492,113" in text
    assert "41,538" in text
