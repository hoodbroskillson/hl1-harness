"""Phase 8 Workstream 1 unit tests: outward-rounded mpmath.iv re-verification of H_3 and H_4."""

from __future__ import annotations

import pytest

from hl1_harness.h3_h4_records import (
    CERTIFIED_H3_SPEC,
    CERTIFIED_H4_SPEC,
    PHASE6_H3_BASELINE,
    PHASE6_H4_BASELINE,
    H3H4Record,
    render_h3_h4_markdown,
    verify_certified_h3_h4,
)
from hl1_harness.tuple_records import (
    rosser_schoenfeld_prime_window_bound,
    scan_prime_window_tuple,
)


@pytest.fixture(scope="module")
def certified_records() -> dict[int, H3H4Record]:
    """Re-verify both winning m=4 and m=5 exact certificates once in outward-rounded mpmath.iv."""
    recs = verify_certified_h3_h4()
    return {r.m: r for r in recs}


def test_h3_m4_outward_rounded_iv_certificate(certified_records: dict[int, H3H4Record]) -> None:
    rec = certified_records[4]
    assert rec.m == 4
    assert rec.threshold == 12.0
    assert rec.k == CERTIFIED_H3_SPEC["k"]
    assert rec.k < PHASE6_H3_BASELINE["prior_k"]

    # Outward-rounded mpmath.iv proof of M_k(F) > 12.0
    assert rec.certified_iv is True
    assert rec.M_k_lower_bound > 12.0
    assert rec.A_str == CERTIFIED_H3_SPEC["A_str"]
    assert rec.B_str == CERTIFIED_H3_SPEC["B_str"]
    assert rec.beta_str == CERTIFIED_H3_SPEC["beta_str"]
    assert rec.T_str == CERTIFIED_H3_SPEC["T_str"]
    assert rec.theta_str == CERTIFIED_H3_SPEC["theta_str"]

    # Rigorous H_3 prime-window diameter bound strictly beats Phase 6 (29,050,680)
    diam_check, _, _, _ = scan_prime_window_tuple(rec.k, max_windows=2_000, materialize_tuple=False)
    assert rec.diameter_upper_bound == diam_check
    assert rec.diameter_upper_bound < PHASE6_H3_BASELINE["prior_diameter"]
    assert rec.diameter_saved == int(PHASE6_H3_BASELINE["prior_diameter"]) - rec.diameter_upper_bound
    assert rec.diameter_saved > 6_000_000
    assert "prime_window" in rec.diameter_method


def test_h4_m5_outward_rounded_iv_certificate(certified_records: dict[int, H3H4Record]) -> None:
    rec = certified_records[5]
    assert rec.m == 5
    assert rec.threshold == 16.0
    assert rec.k == CERTIFIED_H4_SPEC["k"]
    assert rec.k < PHASE6_H4_BASELINE["prior_k"]

    # Outward-rounded mpmath.iv proof of M_k(F) > 16.0
    assert rec.certified_iv is True
    assert rec.M_k_lower_bound > 16.0
    assert rec.A_str == CERTIFIED_H4_SPEC["A_str"]
    assert rec.B_str == CERTIFIED_H4_SPEC["B_str"]
    assert rec.beta_str == CERTIFIED_H4_SPEC["beta_str"]
    assert rec.T_str == CERTIFIED_H4_SPEC["T_str"]
    assert rec.theta_str == CERTIFIED_H4_SPEC["theta_str"]

    # Rigorous H_4 Rosser-Schoenfeld diameter bound strictly beats Phase 6 (2,398,660,268)
    rs_check = rosser_schoenfeld_prime_window_bound(rec.k)
    assert rec.diameter_upper_bound == rs_check
    assert rec.diameter_upper_bound < PHASE6_H4_BASELINE["prior_diameter"]
    assert rec.diameter_saved == int(PHASE6_H4_BASELINE["prior_diameter"]) - rec.diameter_upper_bound
    assert rec.diameter_saved > 600_000_000
    assert "rosser_schoenfeld" in rec.diameter_method


def test_record_serialization_and_markdown(certified_records: dict[int, H3H4Record]) -> None:
    recs = [certified_records[4], certified_records[5]]
    required_keys = {
        "m",
        "threshold",
        "k",
        "A_str",
        "B_str",
        "beta_str",
        "T_str",
        "theta_str",
        "M_k_lower_bound",
        "certified_iv",
        "diameter_upper_bound",
        "diameter_method",
        "prior_k",
        "prior_diameter",
        "diameter_saved",
    }
    for rec in recs:
        d = rec.to_dict()
        assert required_keys.issubset(d.keys())
        assert d["certified_iv"] is True

    md = render_h3_h4_markdown(recs)
    assert "1,400,571" in md
    assert "82,382,813" in md
    assert CERTIFIED_H3_SPEC["A_str"] in md
    assert CERTIFIED_H4_SPEC["A_str"] in md
    assert "uv run pytest tests/test_phase8_h3_h4.py -v" in md
