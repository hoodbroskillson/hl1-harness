"""Phase 9 Workstream 3: Unit tests for conditional Elliott-Halberstam H_2..H_5 frontier."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.eh_geh_frontier import (
    CERTIFIED_EH_SPECS,
    PHASE6_EH_BASELINES,
    EHFrontierRecord,
    render_eh_frontier_markdown,
    verify_eh_frontier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase9" / "eh_geh_frontier_report.md"


@pytest.fixture(scope="module")
def verified_eh_records() -> dict[int, EHFrontierRecord]:
    """Re-verify all four EH Layer-Cake mpmath.iv certificates and tuples once per module."""
    recs = verify_eh_frontier()
    return {r.m: r for r in recs}


def test_certified_eh_specs_structure() -> None:
    """CERTIFIED_EH_SPECS covers m = 3, 4, 5, 6 with exact EH thresholds 2*(m-1)."""
    assert sorted(CERTIFIED_EH_SPECS.keys()) == [3, 4, 5, 6]
    for m, spec in CERTIFIED_EH_SPECS.items():
        assert spec["m"] == m
        assert spec["gap_name"] == f"H_{m - 1}"
        assert spec["theta"] == pytest.approx(1.0)
        assert spec["threshold"] == pytest.approx(2.0 * (m - 1))
        assert spec["k"] >= 2


def test_all_four_eh_iv_certificates_pass(
    verified_eh_records: dict[int, EHFrontierRecord],
) -> None:
    """All four outward-rounded mpmath.iv Layer-Cake certificates beat 2*(m-1)."""
    assert sorted(verified_eh_records.keys()) == [3, 4, 5, 6]
    for m, rec in verified_eh_records.items():
        assert rec.certified_iv is True
        assert rec.M_k_lower_bound > 2.0 * (m - 1)
        assert rec.admissible is True
        assert rec.diameter_upper_bound > 0
        # Verify dataclass serialization via .to_dict()
        d = rec.to_dict()
        assert d["m"] == m
        assert d["k"] == rec.k
        assert d["certified_iv"] is True
        assert d["admissible"] is True


def test_eh_frontier_crushes_phase6_baselines(
    verified_eh_records: dict[int, EHFrontierRecord],
) -> None:
    """Phase 9 Layer-Cake + Sutherland bounds dramatically beat Phase 6 EH baselines."""
    # m = 3 (H_2, M_k > 4): Phase 6 had k = 385, H_2 <= 2,820
    r3 = verified_eh_records[3]
    assert r3.k == 223
    assert r3.k < int(PHASE6_EH_BASELINES[3]["prior_k"])
    assert r3.diameter_upper_bound <= 1_452
    assert r3.diameter_upper_bound < int(PHASE6_EH_BASELINES[3]["prior_diameter"])
    assert "verify_admissible_large_k" in r3.admissibility_method

    # m = 4 (H_3, M_k > 6): Phase 6 had k = 3,560, H_3 <= 34,930
    r4 = verified_eh_records[4]
    assert r4.k == 1_980
    assert r4.k < int(PHASE6_EH_BASELINES[4]["prior_k"])
    assert r4.diameter_upper_bound <= 17_146
    assert r4.diameter_upper_bound < int(PHASE6_EH_BASELINES[4]["prior_diameter"])
    assert "verify_admissible_large_k" in r4.admissibility_method

    # m = 5 (H_4, M_k > 8): Phase 6 had k = 29,158, H_4 <= 351,166
    r5 = verified_eh_records[5]
    assert r5.k == 15_707
    assert r5.k < int(PHASE6_EH_BASELINES[5]["prior_k"])
    assert r5.diameter_upper_bound <= 168_828
    assert r5.diameter_upper_bound < int(PHASE6_EH_BASELINES[5]["prior_diameter"])
    assert "verify_admissible_large_k" in r5.admissibility_method

    # m = 6 (H_5, M_k > 10): New outward-rounded iv certificate + prime-window bound
    r6 = verified_eh_records[6]
    assert r6.k == 121_341
    assert r6.diameter_upper_bound <= 1_645_652
    assert "prime_window" in r6.admissibility_method


def test_verify_eh_frontier_invalid_m_raises() -> None:
    """Requesting an unknown m raises KeyError."""
    with pytest.raises(KeyError):
        verify_eh_frontier(ms=[99])


def test_markdown_report_and_saved_artifact(
    verified_eh_records: dict[int, EHFrontierRecord],
) -> None:
    """Rendered Markdown and saved Phase 9 report contain all certified EH bounds."""
    md = render_eh_frontier_markdown([verified_eh_records[m] for m in (3, 4, 5, 6)])
    for token in ("1,452", "17,146", "168,828", "1,645,652", "223", "1,980", "15,707", "121,341"):
        assert token in md

    assert REPORT_PATH.exists(), f"Expected report at {REPORT_PATH}"
    saved_md = REPORT_PATH.read_text(encoding="utf-8")
    for token in ("1,452", "17,146", "168,828", "1,645,652", "2,820", "34,930", "351,166"):
        assert token in saved_md
