"""Phase 16 Track 6 Tests: Exact Non-Rectangular Z3 BHP + Guth-Maynard 5D Octree LP."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.bhp_exact_octree_lp import (
    ExactNonRectangularOracleClassifier,
    ExactOracleOctreeLPSolver,
    find_exact_certified_theta_star,
    resolve_exact_regime,
)
from hl1_harness.harman_5d_adaptive import (
    CELL_BOUNDARY,
    CELL_FULLY_ILLEGAL,
    CELL_FULLY_LEGAL,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "bhp_exact_octree_lp_report.md"


# ---------------------------------------------------------------------------
# 1. Exact Box-Level Non-Rectangular Oracle Classifier Tests
# ---------------------------------------------------------------------------


def test_exact_box_classifier_mvt_watt_and_parity_wall() -> None:
    """Verify exact box-level MVT Type II, Watt 1995 polytope, and strict parity wall at theta=1/2."""
    # Parity wall at theta = 1/2: every box must be FULLY_ILLEGAL
    clf_half = ExactNonRectangularOracleClassifier("Guth_Maynard_2024", Fraction(1, 2))
    st_half, mechs_half = clf_half.classify_box(((0.20, 0.25), (0.25, 0.30)))
    assert st_half == CELL_FULLY_ILLEGAL
    assert mechs_half == []

    # Exact MVT Type II box at theta = 21/40 = 0.525: a1 + a2 in [0.48, 0.52] subset [0.475, 0.525]
    clf_bhp = ExactNonRectangularOracleClassifier("BHP_2001_Watt", Fraction(21, 40))
    st_mvt, mechs_mvt = clf_bhp.classify_box(((0.22, 0.24), (0.26, 0.28)))
    assert st_mvt == CELL_FULLY_LEGAL
    assert any(m.startswith("mvt_type_ii") for m in mechs_mvt)

    # Exact Watt 1995 polytope box at theta = 21/40: b <= 23/160 = 0.14375, a <= 0.525, a + 2b <= 0.7625
    st_watt, mechs_watt = clf_bhp.classify_box(((0.10, 0.12), (0.20, 0.25)))
    assert st_watt == CELL_FULLY_LEGAL
    assert "watt_1995_twisted_fourth_moment" in mechs_watt

    # Straddling MVT boundary box -> BOUNDARY
    st_bnd, _ = clf_bhp.classify_box(((0.20, 0.26), (0.22, 0.28)))
    assert st_bnd == CELL_BOUNDARY


def test_exact_z3_guth_maynard_beats_bhp_at_theta_057() -> None:
    """At theta = 57/100, exact Guth-Maynard 2024 strictly beats BHP_2001_Watt in certified net_lo."""
    solver = ExactOracleOctreeLPSolver(max_rounds=4, top_k_split=8)
    fast_subs = {2: (4, 4), 3: (2, 2, 2), 4: (2, 2, 2, 2), 5: (2, 2, 2, 2, 2)}

    c_bhp = solver.solve_and_certify(
        "BHP_2001_Watt",
        Fraction(57, 100),
        max_dim=4,
        active_subdivisions=fast_subs,
        loss_subdivisions=32,
    )
    c_gm = solver.solve_and_certify(
        "Guth_Maynard_2024",
        Fraction(57, 100),
        max_dim=4,
        active_subdivisions=fast_subs,
        loss_subdivisions=32,
    )

    assert c_bhp.primal_verified and c_bhp.dual_verified and c_bhp.hostile_audit_passed
    assert c_gm.primal_verified and c_gm.dual_verified and c_gm.hostile_audit_passed
    assert c_gm.n_z3_oracle_calls > 0
    assert c_gm.float_final_net > c_bhp.float_final_net + 0.05
    assert c_gm.certified_net_lo > c_bhp.certified_net_lo + Fraction(1, 20)


# ---------------------------------------------------------------------------
# 2. Certified Positive Prime Density at Theorem-Backed `theta*` & Parity Wall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("regime", "theta_cert"),
    [
        ("BHP_2001_Watt", Fraction(605, 1000)),
        ("Guth_Maynard_2024", Fraction(605, 1000)),
        ("Density_Hypothesis", Fraction(603, 1000)),
    ],
)
def test_exact_theorem_backed_theta_star_certified(regime: str, theta_cert: Fraction) -> None:
    """Verify 100% theorem-backed `certified_net_lo > 0` + Farkas + Hostile audit at certified theta*."""
    solver = ExactOracleOctreeLPSolver(max_rounds=4, top_k_split=8)
    fast_subs = {2: (6, 5), 3: (2, 2, 2), 4: (2, 2, 2, 2), 5: (2, 2, 2, 2, 2)}
    cert = solver.solve_and_certify(
        regime,
        theta_cert,
        max_dim=5,
        active_subdivisions=fast_subs,
        loss_subdivisions=48,
    )
    assert cert.monotone_verified
    assert cert.primal_verified
    assert cert.dual_verified
    assert cert.weak_duality_verified
    assert cert.hostile_audit_passed
    assert cert.prime_certified
    assert cert.certified_net_lo > Fraction(0, 1)
    assert cert.certified_net_lo <= cert.certified_net_hi
    assert cert.max_primal_chain_sum <= Fraction(1, 1)
    assert cert.min_dual_slack >= Fraction(0, 1)


@pytest.mark.parametrize("regime", ["BHP_2001_Watt", "Guth_Maynard_2024", "Density_Hypothesis"])
def test_exact_oracle_honest_at_0525_and_parity_wall(regime: str) -> None:
    """Pure published LV + Watt oracle honestly has net_hi < 0 at theta = 1/2 (parity wall) and 0.525."""
    solver = ExactOracleOctreeLPSolver(max_rounds=2, top_k_split=4)
    fast_subs = {2: (4, 4), 3: (2, 2, 2), 4: (2, 2, 2, 2), 5: (2, 2, 2, 2, 2)}

    # Parity wall at theta = 1/2
    c_half = solver.solve_and_certify(
        regime,
        Fraction(1, 2),
        max_dim=5,
        active_subdivisions=fast_subs,
        loss_subdivisions=32,
    )
    assert c_half.primal_verified and c_half.dual_verified and c_half.hostile_audit_passed
    assert not c_half.prime_certified
    assert c_half.certified_net_hi < Fraction(0, 1)

    # BHP benchmark theta = 21/40 = 0.525 (honest: pure LV + Watt does not cross 0.525)
    c_0525 = solver.solve_and_certify(
        regime,
        Fraction(21, 40),
        max_dim=3,
        active_subdivisions=fast_subs,
        loss_subdivisions=32,
    )
    assert c_0525.primal_verified and c_0525.dual_verified and c_0525.hostile_audit_passed
    assert not c_0525.prime_certified
    assert c_0525.certified_net_hi < Fraction(0, 1)


def test_find_exact_certified_theta_star_binary_search() -> None:
    """End-to-end exact certified binary search brackets theorem-backed theta* cleanly."""
    solver = ExactOracleOctreeLPSolver(max_rounds=2, top_k_split=4)
    res = find_exact_certified_theta_star(
        "Guth_Maynard_2024",
        solver=solver,
        theta_lo=0.590,
        theta_hi=0.615,
        tol=0.010,
        max_dim=3,
        include_0525=False,
    )
    assert res.unconditional
    assert res.theta_star_certified is not None
    assert 0.595 <= res.theta_star_certified <= 0.615
    assert not res.crosses_0525
    assert res.cert_at_theta_star is not None
    assert res.cert_at_theta_star.prime_certified
    assert res.cert_at_theta_star.hostile_audit_passed


def test_regime_alias_and_phase16_report_clean() -> None:
    """Verify Density_Hypothesis alias and that Phase 16 report exists with zero FAILs."""
    canonical, reg = resolve_exact_regime("Density_Hypothesis")
    assert canonical == "Density_Hypothesis_benchmark"
    assert not reg.unconditional

    assert REPORT_PATH.exists(), f"Missing report: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "BHP_2001_Watt" in text
    assert "Guth_Maynard_2024" in text
    assert "Density_Hypothesis" in text
    assert "0.60403" in text
    assert "0.60243" in text
    assert "| FAIL |" not in text
