"""Tests for Phase 16 Track 7: Vectorized 6D Buchstab Quadrature & Adaptive Boundary-Refining Engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.harman_6d_adaptive import (
    SUBPRODUCT_MASKS_6D,
    SUBPRODUCT_NAMES_6D,
    AdaptiveBuchstabOctree6D,
    check_6d_box_legality,
    check_6d_subproduct_legality,
    generate_phase16_6d_report,
    integrate_6prime_density_5d,
    integrate_buchstab_6d,
    verify_5d_to_6d_recursion_identity,
)


# ---------------------------------------------------------------------------
# 1. Vectorized 6D Buchstab Quadrature & 5D -> 6D Recursion Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "box,n5,n6",
    [
        ((0.05, 0.075, 0.06, 0.085, 0.07, 0.095, 0.08, 0.11, 0.09, 0.13), 8, 6),
        ((0.06, 0.09, 0.07, 0.10, 0.08, 0.11, 0.09, 0.13, 0.10, 0.15), 8, 6),
        ((0.05, 0.07, 0.06, 0.08, 0.07, 0.09, 0.08, 0.11, 0.09, 0.22), 8, 6),
        ((0.065, 0.08, 0.065, 0.085, 0.065, 0.09, 0.065, 0.095, 0.065, 0.105), 8, 6),
    ],
)
def test_5d_to_6d_buchstab_recursion_identity(box: tuple[float, ...], n5: int, n6: int) -> None:
    """Exact 5D -> 6D Buchstab recursion identity holds to < 1e-4."""
    res = verify_5d_to_6d_recursion_identity(*box, n_nodes_5d=n5, n_nodes_6d=n6)
    assert res["i5"] > 0.0
    assert res["i5_6prime"] > 0.0
    assert res["i6"] > 0.0
    assert res["abs_err"] < 1e-4, f"5D->6D recursion error too large: {res}"


def test_6d_quadrature_additivity_and_degenerate_cases() -> None:
    """6D integrator is additive under splitting along a6 and returns 0.0 on infeasible boxes."""
    # Infeasible: 7 * 0.15 > 1
    assert integrate_buchstab_6d(
        0.15, 0.20, 0.15, 0.20, 0.15, 0.20, 0.15, 0.20, 0.15, 0.20, 0.15, 0.20
    ) == 0.0
    # Inverted bounds
    assert integrate_buchstab_6d(
        0.08, 0.06, 0.08, 0.10, 0.08, 0.10, 0.08, 0.10, 0.08, 0.10, 0.08, 0.10
    ) == 0.0
    # Infeasible 5D 6-prime density: 6 * 0.18 > 1
    assert integrate_6prime_density_5d(
        0.18, 0.22, 0.18, 0.22, 0.18, 0.22, 0.18, 0.22, 0.18, 0.22
    ) == 0.0

    # Additivity along a6
    full = integrate_buchstab_6d(
        0.05, 0.07, 0.06, 0.08, 0.07, 0.09, 0.08, 0.10, 0.09, 0.11, 0.10, 0.18, n_nodes=6
    )
    left = integrate_buchstab_6d(
        0.05, 0.07, 0.06, 0.08, 0.07, 0.09, 0.08, 0.10, 0.09, 0.11, 0.10, 0.14, n_nodes=6
    )
    right = integrate_buchstab_6d(
        0.05, 0.07, 0.06, 0.08, 0.07, 0.09, 0.08, 0.10, 0.09, 0.11, 0.14, 0.18, n_nodes=6
    )
    assert full > 0.0
    assert abs(full - (left + right)) < 1e-6


# ---------------------------------------------------------------------------
# 2. All-63 Subproduct Legality Auditor & Custom Asymptotic Oracle
# ---------------------------------------------------------------------------


def test_all_63_subproduct_enumeration_and_legality() -> None:
    """All 2^6 - 1 = 63 non-empty subset sums of (a1..a6) are enumerated and audited."""
    assert len(SUBPRODUCT_MASKS_6D) == 63
    assert len(SUBPRODUCT_NAMES_6D) == 63
    assert len(set(SUBPRODUCT_NAMES_6D)) == 63

    # Box where ONLY the 6-sum a1+a2+a3+a4+a5+a6 lands in [0.42, 0.46]
    # (max 5-sum = 5 * 0.075 = 0.375 < 0.42; 6-sum in [0.42, 0.45])
    bounds = {
        "a1_min": 0.070, "a1_max": 0.075,
        "a2_min": 0.070, "a2_max": 0.075,
        "a3_min": 0.070, "a3_max": 0.075,
        "a4_min": 0.070, "a4_max": 0.075,
        "a5_min": 0.070, "a5_max": 0.075,
        "a6_min": 0.070, "a6_max": 0.075,
    }
    ok, matching, ranges = check_6d_subproduct_legality(bounds, 0.42, 0.46)
    assert len(ranges) == 63
    assert ok is True
    assert matching == ["a1+a2+a3+a4+a5+a6"]

    # Window [0.39, 0.41] misses all 63 subproducts
    ok_bad, matching_bad, _ = check_6d_subproduct_legality(bounds, 0.39, 0.41)
    assert ok_bad is False
    assert matching_bad == []


def test_6d_custom_asymptotic_oracle_and_box_disjointness() -> None:
    """Pluggable pointwise oracle and 2D..6D overlap guards work cleanly."""
    bounds = {
        "a1_min": 0.070, "a1_max": 0.075,
        "a2_min": 0.070, "a2_max": 0.075,
        "a3_min": 0.070, "a3_max": 0.075,
        "a4_min": 0.070, "a4_max": 0.075,
        "a5_min": 0.070, "a5_max": 0.075,
        "a6_min": 0.070, "a6_max": 0.075,
    }
    # Nonlinear oracle certifying all 65 corner+center points
    nl_oracle = lambda pt: (sum(pt) + 0.25 * pt[5] * pt[5]) >= 0.42
    ok, matching, _ = check_6d_subproduct_legality(
        bounds, t_min=0.0, t_max=0.0, asymptotic_oracle=nl_oracle
    )
    assert ok is True
    assert "asymptotic_oracle" in matching

    # Oracle failing at lower corner must reject
    strict_oracle = lambda pt: sum(pt) >= 0.43
    ok_strict, _, _ = check_6d_subproduct_legality(
        bounds, t_min=0.0, t_max=0.0, asymptotic_oracle=strict_oracle
    )
    assert ok_strict is False

    # Disjointness guards against active 5D and 6D gains
    res_ok = check_6d_box_legality(bounds, 0.42, 0.46, sieve_alpha=0.065)
    assert res_ok.legal is True

    res_ov5 = check_6d_box_legality(
        bounds,
        0.42,
        0.46,
        active_5d_gains=[(0.06, 0.08, 0.06, 0.08, 0.06, 0.08, 0.06, 0.08, 0.06, 0.08)],
    )
    assert res_ov5.legal is False
    assert any("6D-VS-5D" in v for v in res_ov5.violations)

    res_ov6 = check_6d_box_legality(
        bounds,
        0.42,
        0.46,
        active_6d_gains=[(0.07, 0.08, 0.07, 0.08, 0.07, 0.08, 0.07, 0.08, 0.07, 0.08, 0.07, 0.08)],
    )
    assert res_ov6.legal is False
    assert any("6D-VS-6D" in v for v in res_ov6.violations)


# ---------------------------------------------------------------------------
# 3. 6D Adaptive Boundary-Refining Octree & 2D -> 6D Role-Reversal Recovery
# ---------------------------------------------------------------------------


def test_6d_octree_pure_and_boundary_refinement() -> None:
    """6D octree terminates at depth 0 on pure cells and shrinks brackets on straddling cells."""
    oct6 = AdaptiveBuchstabOctree6D(t_min=0.42, t_max=0.58)

    # Pure legal 6D box (6-sum in [0.42, 0.45])
    legal_root = ((0.07, 0.075),) * 6
    res_leg = oct6.refine(legal_root, max_depth=6, max_cells=32)
    assert res_leg.n_leaves == 1
    assert res_leg.n_fully_legal == 1
    assert res_leg.boundary_mass == 0.0
    assert res_leg.octree_lo > 0.0
    assert res_leg.octree_lo == pytest.approx(res_leg.octree_hi)

    # Pure illegal 6D box (max 6-sum = 6 * 0.068 = 0.408 < 0.42)
    illegal_root = ((0.06, 0.068),) * 6
    res_ill = oct6.refine(illegal_root, max_depth=6, max_cells=32)
    assert res_ill.n_leaves == 1
    assert res_ill.n_fully_illegal == 1
    assert res_ill.octree_lo == 0.0
    assert res_ill.octree_hi == 0.0

    # Straddling 6D boundary box (6-sum straddles 0.42)
    straddle_root = (
        (0.06, 0.075),
        (0.06, 0.075),
        (0.06, 0.08),
        (0.06, 0.08),
        (0.06, 0.085),
        (0.06, 0.11),
    )
    coarse = oct6.refine(straddle_root, max_depth=2, max_cells=8)
    fine = oct6.refine(straddle_root, max_depth=8, max_cells=64)
    assert coarse.octree_lo <= coarse.octree_hi
    assert fine.octree_lo <= fine.octree_hi
    assert fine.octree_lo >= coarse.octree_lo - 1e-12
    assert fine.boundary_mass < coarse.boundary_mass
    assert fine.octree_lo > 0.0
    assert fine.cell_savings_ratio > 1.0


def test_6d_role_reversal_recovery_on_discarded_5d_cells() -> None:
    """Hierarchical 2D -> 6D recovery yields strictly positive 6D gain on narrow discarded 5D cells."""
    oct6 = AdaptiveBuchstabOctree6D(t_min=0.425, t_max=0.575)
    rec = oct6.recover_role_reversal_6d(
        regime="Narrow Type II [0.425, 0.575]",
        theta=0.520,
        sieve_alpha=0.060,
        type_i_max=0.060,
        max_dim=6,
        max_depth_by_dim={2: 6, 3: 6, 4: 6, 5: 6, 6: 6},
        max_cells_by_dim={2: 40, 3: 40, 4: 40, 5: 40, 6: 48},
        max_parent_cells_per_dim=12,
    )
    assert rec.gain_2d_lo > 0.0
    assert rec.gain_3d_lo > 0.0
    assert rec.gain_4d_lo > 0.0
    assert rec.gain_5d_lo > 0.0
    assert rec.gain_6d_lo > 0.0
    assert rec.net_2d_lo <= rec.net_3d_lo <= rec.net_4d_lo <= rec.net_5d_lo <= rec.net_6d_lo <= rec.net_6d_hi
    assert rec.overall_cell_savings_ratio > 1.0


def test_generate_phase16_6d_report(tmp_path: Path) -> None:
    """Report generator verifies all 5D->6D identities < 1e-4 and writes Markdown report."""
    out_md = tmp_path / "harman_6d_report.md"
    summary = generate_phase16_6d_report(output_path=out_md)
    assert summary["max_recursion_abs_err"] < 1e-4
    assert all(g > 0.0 for g in summary["gain_6d_lo_by_scenario"].values())
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "63" in text
    assert "5D -> 6D" in text
