"""Phase 15 Track B3 Tests: Conditional Elliott–Halberstam Multi-Prime Push (H_2..H_5).

Live-certifies all four conditional Elliott–Halberstam (theta < 1, eps = 0)
2D enlarged-simplex bounds in outward-rounded `mpmath.iv` (dps = 40) and
deterministically verifies every admissible k-tuple via `FastBitpackedSutherlandSieve`
+ `verify_admissible_large_k` (plus `verify_tuple_diameter_exact` for k <= 5,000).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.eh_multi_prime_push import (
    PHASE9_EH_BASELINES,
    PHASE15_EH_SPECS,
    EHMultiPrimeRecord,
    render_eh_multi_prime_markdown,
    verify_all_eh_multi_prime,
)


@pytest.fixture(scope="module")
def eh_records() -> dict[int, EHMultiPrimeRecord]:
    """Certify all four EH records (H_2..H_5) once per test module (< 20s total)."""
    recs = verify_all_eh_multi_prime(ms=(3, 4, 5, 6), backend="auto")
    return {r.m: r for r in recs}


def test_eh_h2_certified_eps0_record(eh_records: dict[int, EHMultiPrimeRecord]) -> None:
    """H_2 (m = 3, M_{k,0} > 4.0) at k = 54, diameter <= 270 (> 5.3x better than 1,452)."""
    r = eh_records[3]
    assert r.gap_name == "H_2"
    assert r.k == 54
    assert Fraction(r.epsilon) == 0
    assert r.sieve_certified is True
    assert r.quotient_lower > 4.0
    assert r.quotient_lower <= r.quotient_upper
    assert r.theta_min_certified < 1.0
    assert r.theta_max_allowed == 1.0
    assert r.admissible is True
    assert r.blocking_primes_count == 0
    assert r.diameter == 270
    assert r.diameter < 276  # even tighter than Phase 13's 276
    assert r.diameter_reduction_factor > 5.3


def test_eh_h3_slashed_over_5x(eh_records: dict[int, EHMultiPrimeRecord]) -> None:
    """H_3 (m = 4, M_{k,0} > 6.0) slashed from 17,146 to 3,210 (k = 445, 5.34x reduction)."""
    r = eh_records[4]
    assert r.gap_name == "H_3"
    assert r.k == 445
    assert Fraction(r.epsilon) == 0
    assert r.sieve_certified is True
    assert r.quotient_lower > 6.0
    assert r.quotient_lower <= r.quotient_upper
    assert r.theta_min_certified < 1.0
    assert r.admissible is True
    assert r.blocking_primes_count == 0
    assert r.diameter == 3_210
    assert r.prior_diameter == int(PHASE9_EH_BASELINES[4]["prior_diameter"]) == 17_146
    assert r.diameter_reduction_factor > 5.0


def test_eh_h4_slashed_over_5x(eh_records: dict[int, EHMultiPrimeRecord]) -> None:
    """H_4 (m = 5, M_{k,0} > 8.0) slashed from 168,828 to 31,890 (k = 3,465, 5.29x reduction)."""
    r = eh_records[5]
    assert r.gap_name == "H_4"
    assert r.k == 3_465
    assert Fraction(r.epsilon) == 0
    assert r.sieve_certified is True
    assert r.quotient_lower > 8.0
    assert r.quotient_lower <= r.quotient_upper
    assert r.theta_min_certified < 1.0
    assert r.admissible is True
    assert r.blocking_primes_count == 0
    assert r.diameter == 31_890
    assert r.prior_diameter == int(PHASE9_EH_BASELINES[5]["prior_diameter"]) == 168_828
    assert r.diameter_reduction_factor > 5.0


def test_eh_h5_slashed_over_5x(eh_records: dict[int, EHMultiPrimeRecord]) -> None:
    """H_5 (m = 6, M_{k,0} > 10.0) slashed from 1,645,652 to 297,280 (k = 26,370, 5.54x reduction)."""
    r = eh_records[6]
    assert r.gap_name == "H_5"
    assert r.k == 26_370
    assert Fraction(r.epsilon) == 0
    assert r.sieve_certified is True
    assert r.quotient_lower > 10.0
    assert r.quotient_lower <= r.quotient_upper
    assert r.theta_min_certified < 1.0
    assert r.admissible is True
    assert r.blocking_primes_count == 0
    assert r.diameter == 297_280
    assert r.prior_diameter == int(PHASE9_EH_BASELINES[6]["prior_diameter"]) == 1_645_652
    assert r.diameter_reduction_factor > 5.0


def test_epsilon_zero_support_validity_and_monotonicity(
    eh_records: dict[int, EHMultiPrimeRecord],
) -> None:
    """Every witness uses exact eps = 0 (1 + eps = 1 < 1/theta for all theta < 1) and monotone k/H."""
    ordered = [eh_records[m] for m in (3, 4, 5, 6)]
    for spec_m, spec in PHASE15_EH_SPECS.items():
        assert Fraction(int(spec["eps_num"]), int(spec["eps_den"])) == 0
        assert spec_m in eh_records
    for r in ordered:
        assert Fraction(r.epsilon) == 0
        assert r.theta_min_certified < r.theta_max_allowed == 1.0
        assert r.dps >= 40
        assert r.backend in ("iv", "flint")
    assert [r.k for r in ordered] == sorted(r.k for r in ordered)
    assert [r.diameter for r in ordered] == sorted(r.diameter for r in ordered)


def test_markdown_report_rendering(
    eh_records: dict[int, EHMultiPrimeRecord], tmp_path: Path
) -> None:
    """Markdown report renders all four certified records with exact bounds and YES badges."""
    ordered = [eh_records[m] for m in (3, 4, 5, 6)]
    md = render_eh_multi_prime_markdown(ordered)
    out_file = tmp_path / "eh_multi_prime_records.md"
    out_file.write_text(md, encoding="utf-8")
    text = out_file.read_text(encoding="utf-8")

    for r in ordered:
        assert f"${r.gap_name}$" in text
        assert f"**{r.k:,}**" in text
        assert f"**{r.diameter:,}**" in text
        assert r.quotient_lower_str in text
    assert text.count("**YES**") == 4
