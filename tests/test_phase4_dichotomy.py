"""Unit tests for Phase 4 Workstream 4: Formal Siegel-zero / pretentious dichotomy checker."""

from __future__ import annotations

import json

import pytest

from hl1_harness.dichotomy_checker import (
    DichotomyChecker,
    DichotomyCheckResult,
    DichotomyClaim,
    cheating_case_a_preset,
    closed_dichotomy_preset,
    heath_brown_gap_preset,
)


def test_heath_brown_gap_preset_detects_open_middle_zone() -> None:
    checker = DichotomyChecker()
    claim = heath_brown_gap_preset()
    res = checker.check(claim)

    assert isinstance(res, DichotomyCheckResult)
    assert res.claim_name == claim.name
    assert res.case_a_sound is True
    assert res.case_b_feasible is True
    assert res.exhaustive is False
    assert res.dichotomy_valid is False

    assert res.gap_witness is not None
    assert 1.0 < res.gap_witness["siegel_exp"] < 3.0

    assert res.case_a_witness is not None
    assert res.case_a_witness["siegel_exp"] >= 3.0

    assert res.case_b_witness is not None
    assert res.case_b_witness["siegel_exp"] <= 1.0
    assert res.case_b_witness["theta_nonpret"] > 0.5
    assert res.case_b_witness["type_ii_width"] > 0.25

    assert any("DICHOTOMY GAP DETECTED" in d for d in res.diagnostics)


def test_cheating_case_a_preset_caught_by_heath_brown_soundness() -> None:
    checker = DichotomyChecker()
    claim = cheating_case_a_preset()
    res = checker.check(claim)

    assert res.exhaustive is True
    assert res.gap_witness is None
    assert res.case_a_sound is False
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is False

    # Witness captures the Heath-Brown counterexample in [1, 3).
    assert res.case_a_witness is not None
    assert 1.0 <= res.case_a_witness["siegel_exp"] < 3.0
    assert any("HEATH-BROWN SOUNDNESS FAILURE" in d for d in res.diagnostics)


def test_closed_dichotomy_preset_is_fully_valid() -> None:
    checker = DichotomyChecker()
    claim = closed_dichotomy_preset()
    res = checker.check(claim)

    assert res.exhaustive is True
    assert res.gap_witness is None
    assert res.case_a_sound is True
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is True

    assert res.case_a_witness is not None
    assert res.case_a_witness["siegel_exp"] >= 3.0
    assert res.case_b_witness is not None
    assert res.case_b_witness["siegel_exp"] < 3.0
    assert res.case_b_witness["theta_nonpret"] > 0.5
    assert res.case_b_witness["type_ii_width"] > 0.25


def test_presets_also_accessible_on_checker_class() -> None:
    assert DichotomyChecker.heath_brown_gap_preset() == heath_brown_gap_preset()
    assert DichotomyChecker.cheating_case_a_preset() == cheating_case_a_preset()
    assert DichotomyChecker.closed_dichotomy_preset() == closed_dichotomy_preset()


def test_heath_brown_override_and_custom_threshold() -> None:
    checker = DichotomyChecker()

    # Disabling Heath-Brown threshold allows the weakened Case A to pass.
    relaxed = checker.check(
        cheating_case_a_preset(), enforce_heath_brown_threshold=False
    )
    assert relaxed.exhaustive is True
    assert relaxed.case_a_sound is True
    assert relaxed.case_b_feasible is True
    assert relaxed.dichotomy_valid is True

    # Tightening the Heath-Brown threshold to 4.0 catches Case A (siegel_exp >= 3).
    stricter = checker.check(
        closed_dichotomy_preset(),
        enforce_heath_brown_threshold=True,
        heath_brown_min_exp=4.0,
    )
    assert stricter.exhaustive is True
    assert stricter.case_a_sound is False
    assert stricter.dichotomy_valid is False
    assert stricter.case_a_witness is not None
    assert 3.0 <= stricter.case_a_witness["siegel_exp"] < 4.0


def test_boundary_point_gap_detected_exactly() -> None:
    """Case A (siegel_exp > 3) and Case B (siegel_exp < 3) misses the exact boundary siegel_exp == 3."""
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="missing_boundary_point",
        variables=["siegel_exp", "theta_nonpret"],
        domain_constraints=["siegel_exp >= 0", "theta_nonpret >= 0.5", "theta_nonpret <= 1"],
        case_a_hypotheses=["siegel_exp > 3"],
        case_a_conclusions=[],
        case_b_hypotheses=["siegel_exp < 3"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res = checker.check(claim)

    assert res.exhaustive is False
    assert res.gap_witness is not None
    assert res.gap_witness["siegel_exp"] == pytest.approx(3.0)
    assert res.case_a_sound is True
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is False


def test_2d_conjunctive_pretentious_dichotomy_corner_gap() -> None:
    """Two-parameter split where Case A requires both low pretentious_dist and high siegel_exp."""
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="2d_corner_gap",
        variables=["siegel_exp", "pretentious_dist", "theta_nonpret"],
        domain_constraints=[
            "siegel_exp >= 0",
            "pretentious_dist >= 0",
            "theta_nonpret >= 0.5",
            "theta_nonpret <= 1",
        ],
        case_a_hypotheses=["siegel_exp >= 3", "pretentious_dist <= 1"],
        case_a_conclusions=[],
        case_b_hypotheses=["siegel_exp < 3", "pretentious_dist > 1"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res = checker.check(claim)

    # Off-diagonal corners (siegel_exp >= 3, pretentious_dist > 1) and
    # (siegel_exp < 3, pretentious_dist <= 1) are uncovered!
    assert res.exhaustive is False
    assert res.gap_witness is not None
    w = res.gap_witness
    in_case_a = (w["siegel_exp"] >= 3.0) and (w["pretentious_dist"] <= 1.0)
    in_case_b = (w["siegel_exp"] < 3.0) and (w["pretentious_dist"] > 1.0)
    assert not in_case_a and not in_case_b
    assert res.case_a_sound is True
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is False


def test_non_siegel_pretentious_distance_dichotomy_valid() -> None:
    """Dichotomy without 'siegel_exp' variable works without triggering Heath-Brown check."""
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="pure_pretentious_distance_split",
        variables=["pretentious_dist", "theta_nonpret"],
        domain_constraints=[
            "pretentious_dist >= 0",
            "theta_nonpret >= 0.5",
            "theta_nonpret <= 1",
        ],
        case_a_hypotheses=["pretentious_dist <= 0.5"],
        case_a_conclusions=["pretentious_dist <= 0.5"],
        case_b_hypotheses=["pretentious_dist > 0.5"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res = checker.check(claim, enforce_heath_brown_threshold=False)

    assert res.exhaustive is True
    assert res.gap_witness is None
    assert res.case_a_sound is True
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is True


def test_vacuous_case_a_and_infeasible_case_b() -> None:
    checker = DichotomyChecker()

    # Case A vacuous (domain caps siegel_exp <= 2, Case A requires siegel_exp >= 3).
    vacuous_a = DichotomyClaim(
        name="vacuous_case_a",
        variables=["siegel_exp", "theta_nonpret"],
        domain_constraints=["siegel_exp >= 0", "siegel_exp <= 2", "theta_nonpret == 0.6"],
        case_a_hypotheses=["siegel_exp >= 3"],
        case_a_conclusions=[],
        case_b_hypotheses=["siegel_exp <= 2"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res_a = checker.check(vacuous_a)
    assert res_a.exhaustive is True
    assert res_a.case_a_sound is False
    assert res_a.case_a_witness is None
    assert res_a.case_b_feasible is True
    assert res_a.dichotomy_valid is False
    assert any("CASE A VACUOUS" in d for d in res_a.diagnostics)

    # Case B infeasible conclusions (requires theta_nonpret > 1 while domain caps <= 1).
    infeasible_b = DichotomyClaim(
        name="infeasible_case_b",
        variables=["siegel_exp", "theta_nonpret"],
        domain_constraints=["siegel_exp >= 0", "theta_nonpret >= 0.5", "theta_nonpret <= 1"],
        case_a_hypotheses=["siegel_exp >= 3"],
        case_a_conclusions=[],
        case_b_hypotheses=["siegel_exp < 3"],
        case_b_conclusions=["theta_nonpret > 1"],
    )
    res_b = checker.check(infeasible_b)
    assert res_b.exhaustive is True
    assert res_b.case_a_sound is True
    assert res_b.case_b_feasible is False
    assert res_b.case_b_witness is None
    assert res_b.dichotomy_valid is False
    assert any("CASE B INFEASIBLE" in d for d in res_b.diagnostics)


def test_inconsistent_case_a_conclusions_flagged() -> None:
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="inconsistent_case_a_conclusions",
        variables=["siegel_exp", "theta_nonpret"],
        domain_constraints=["siegel_exp >= 0", "theta_nonpret >= 0.5", "theta_nonpret <= 1"],
        case_a_hypotheses=["siegel_exp >= 3"],
        case_a_conclusions=["theta_nonpret > 2"],
        case_b_hypotheses=["siegel_exp < 3"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res = checker.check(claim)

    assert res.exhaustive is True
    assert res.case_a_sound is False
    assert res.case_b_feasible is True
    assert res.dichotomy_valid is False
    assert any("CASE A INCONSISTENT" in d for d in res.diagnostics)


def test_to_dict_is_json_serializable() -> None:
    checker = DichotomyChecker()
    res = checker.check(heath_brown_gap_preset())
    payload = res.to_dict()

    expected_keys = {
        "claim_name",
        "exhaustive",
        "gap_witness",
        "case_a_sound",
        "case_b_feasible",
        "dichotomy_valid",
        "case_a_witness",
        "case_b_witness",
        "diagnostics",
    }
    assert set(payload.keys()) == expected_keys
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["exhaustive"] is False
    assert decoded["dichotomy_valid"] is False
