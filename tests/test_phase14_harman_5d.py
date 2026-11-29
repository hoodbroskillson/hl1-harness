"""Tests for Phase 14 Workstream 2: 5D Adaptive Buchstab Octree & Role-Reversal Engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.harman_5d_adaptive import (
    CELL_BOUNDARY,
    CELL_FULLY_ILLEGAL,
    CELL_FULLY_LEGAL,
    SUBPRODUCT_NAMES_5D,
    AdaptiveBuchstabOctree,
    check_5d_box_legality,
    check_5d_subproduct_legality,
    generate_phase14_report,
    integrate_5prime_density_4d,
    integrate_buchstab_5d,
    make_subproduct_oracle,
    run_uniform_grid_4d_baseline,
    verify_4d_to_5d_recursion_identity,
)


# ---------------------------------------------------------------------------
# 1. Vectorized 5D Buchstab Quadrature & 4D -> 5D Recursion Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "box,n4,n5",
    [
        ((0.06, 0.09, 0.08, 0.11, 0.09, 0.13, 0.10, 0.16), 10, 10),
        ((0.08, 0.12, 0.09, 0.14, 0.10, 0.15, 0.11, 0.18), 10, 10),
        ((0.05, 0.08, 0.07, 0.10, 0.08, 0.12, 0.09, 0.28), 10, 10),
        ((0.075, 0.095, 0.075, 0.10, 0.075, 0.105, 0.075, 0.11), 10, 10),
        ((0.06, 0.08, 0.08, 0.10, 0.10, 0.12, 0.12, 0.16), 12, 8),
    ],
)
def test_4d_to_5d_buchstab_recursion_identity(box: tuple[float, ...], n4: int, n5: int) -> None:
    """Exact 4D -> 5D Buchstab recursion identity holds to < 1e-5."""
    res = verify_4d_to_5d_recursion_identity(*box, n_nodes_4d=n4, n_nodes_5d=n5)
    assert res["i4"] > 0.0
    assert res["i4_5prime"] > 0.0
    assert res["i5"] > 0.0
    assert res["abs_err"] < 1e-5, f"Recursion error too large: {res}"


def test_5d_quadrature_additivity_and_degenerate_cases() -> None:
    """5D integrator is additive under box splitting and returns 0.0 on infeasible boxes."""
    # Degenerate / infeasible cases
    assert integrate_buchstab_5d(0.20, 0.25, 0.20, 0.25, 0.20, 0.25, 0.20, 0.25, 0.20, 0.25) == 0.0
    assert integrate_buchstab_5d(0.10, 0.08, 0.10, 0.12, 0.10, 0.12, 0.10, 0.12, 0.10, 0.12) == 0.0
    assert integrate_5prime_density_4d(0.25, 0.30, 0.25, 0.30, 0.25, 0.30, 0.25, 0.30) == 0.0

    # Additivity along a5
    full = integrate_buchstab_5d(0.06, 0.08, 0.08, 0.10, 0.10, 0.12, 0.12, 0.14, 0.14, 0.24, n_nodes=8)
    left = integrate_buchstab_5d(0.06, 0.08, 0.08, 0.10, 0.10, 0.12, 0.12, 0.14, 0.14, 0.19, n_nodes=8)
    right = integrate_buchstab_5d(0.06, 0.08, 0.08, 0.10, 0.10, 0.12, 0.12, 0.14, 0.19, 0.24, n_nodes=8)
    assert full > 0.0
    assert abs(full - (left + right)) < 1e-7


# ---------------------------------------------------------------------------
# 2. All-31 Subproduct Legality Auditor & Custom Asymptotic Oracle
# ---------------------------------------------------------------------------


def test_all_31_subproduct_enumeration_and_legality() -> None:
    """All 2^5 - 1 = 31 non-empty subset sums are enumerated and audited."""
    assert len(SUBPRODUCT_NAMES_5D) == 31
    assert len(set(SUBPRODUCT_NAMES_5D)) == 31

    # Box where only the 5-sum a1+a2+a3+a4+a5 lands in [0.40, 0.45]
    bounds = {
        "a1_min": 0.08, "a1_max": 0.085,
        "a2_min": 0.08, "a2_max": 0.085,
        "a3_min": 0.08, "a3_max": 0.085,
        "a4_min": 0.08, "a4_max": 0.085,
        "a5_min": 0.085, "a5_max": 0.09,
    }
    ok, matching, ranges = check_5d_subproduct_legality(bounds, 0.40, 0.45)
    assert len(ranges) == 31
    assert ok is True
    assert matching == ["a1+a2+a3+a4+a5"]

    # Box where no subproduct lands in [0.37, 0.39]
    ok_bad, matching_bad, _ = check_5d_subproduct_legality(bounds, 0.37, 0.39)
    assert ok_bad is False
    assert matching_bad == []


def test_custom_asymptotic_oracle_plug_in() -> None:
    """Custom pointwise oracle (e.g. Guth-Maynard / Watt) plugs into 5D legality check."""
    bounds = {
        "a1_min": 0.07, "a1_max": 0.08,
        "a2_min": 0.08, "a2_max": 0.09,
        "a3_min": 0.09, "a3_max": 0.10,
        "a4_min": 0.10, "a4_max": 0.11,
        "a5_min": 0.11, "a5_max": 0.12,
    }
    # Nonlinear Watt/GM-style predicate: a1 + a3 + 0.5*a5^2 >= 0.16
    gm_oracle = lambda pt: (pt[0] + pt[2] + 0.5 * pt[4] * pt[4]) >= 0.16
    ok, matching, _ = check_5d_subproduct_legality(
        bounds, t_min=0.0, t_max=0.0, asymptotic_oracle=gm_oracle
    )
    assert ok is True
    assert "asymptotic_oracle" in matching

    # Predicate that fails on at least one corner must reject the box
    strict_oracle = lambda pt: sum(pt) >= 0.48
    ok_strict, _, _ = check_5d_subproduct_legality(
        bounds, t_min=0.0, t_max=0.0, asymptotic_oracle=strict_oracle
    )
    assert ok_strict is False


def test_5d_box_legality_disjointness_and_guards() -> None:
    """`check_5d_box_legality` enforces bounds, sieve_alpha, weight, and 2D..5D disjointness."""
    bounds = {
        "a1_min": 0.08, "a1_max": 0.085,
        "a2_min": 0.08, "a2_max": 0.085,
        "a3_min": 0.08, "a3_max": 0.085,
        "a4_min": 0.08, "a4_max": 0.085,
        "a5_min": 0.085, "a5_max": 0.09,
    }
    res_ok = check_5d_box_legality(bounds, 0.40, 0.45, sieve_alpha=0.075)
    assert res_ok.legal is True

    # Overlapping 2D projection must be rejected
    res_ov2 = check_5d_box_legality(
        bounds, 0.40, 0.45, active_2d_gains=[(0.07, 0.09, 0.07, 0.09)]
    )
    assert res_ov2.legal is False
    assert any("5D-VS-2D" in v for v in res_ov2.violations)

    # Overlapping 5D box must be rejected
    res_ov5 = check_5d_box_legality(
        bounds,
        0.40,
        0.45,
        active_5d_gains=[(0.08, 0.09, 0.08, 0.09, 0.08, 0.09, 0.08, 0.09, 0.08, 0.10)],
    )
    assert res_ov5.legal is False
    assert any("5D-VS-5D" in v for v in res_ov5.violations)


# ---------------------------------------------------------------------------
# 3. Adaptive Boundary-Refining Octree & Error Bracket Convergence
# ---------------------------------------------------------------------------


def test_octree_does_not_split_pure_cells() -> None:
    """PURE FULLY_LEGAL and FULLY_ILLEGAL boxes terminate at depth 0 with 1 leaf."""
    octree = AdaptiveBuchstabOctree(t_min=0.40, t_max=0.60)

    # Purely legal 5D box (sum in [0.405, 0.43])
    legal_root = ((0.08, 0.085), (0.08, 0.085), (0.08, 0.085), (0.08, 0.085), (0.085, 0.09))
    res_leg = octree.refine(legal_root, max_depth=8, max_cells=64)
    assert res_leg.n_leaves == 1
    assert res_leg.n_fully_legal == 1
    assert res_leg.n_boundary == 0
    assert res_leg.boundary_mass == 0.0
    assert res_leg.octree_lo > 0.0
    assert res_leg.octree_lo == pytest.approx(res_leg.octree_hi)

    # Purely illegal 4D box (max sum = 0.36 < 0.40)
    illegal_root = ((0.07, 0.08), (0.07, 0.085), (0.07, 0.09), (0.07, 0.095))
    res_ill = octree.refine(illegal_root, max_depth=8, max_cells=64)
    assert res_ill.n_leaves == 1
    assert res_ill.n_fully_illegal == 1
    assert res_ill.octree_lo == 0.0
    assert res_ill.octree_hi == 0.0


def test_octree_boundary_refinement_bracket_shrinks_monotonically() -> None:
    """Refining a straddling 5D boundary box shrinks [octree_lo, octree_hi] and saves cells."""
    octree = AdaptiveBuchstabOctree(t_min=0.39, t_max=0.61)
    # 5D root straddling a1+a2+a3+a4+a5 = 0.39
    root_5d = ((0.07, 0.09), (0.07, 0.095), (0.07, 0.10), (0.07, 0.105), (0.07, 0.15))

    coarse = octree.refine(root_5d, max_depth=3, max_cells=16)
    fine = octree.refine(root_5d, max_depth=10, max_cells=128)

    assert coarse.octree_lo <= coarse.octree_hi
    assert fine.octree_lo <= fine.octree_hi
    assert fine.octree_lo >= coarse.octree_lo - 1e-12
    assert fine.boundary_mass < coarse.boundary_mass
    assert fine.octree_lo > 0.0
    assert fine.cell_savings_ratio > 1.0


def test_octree_with_custom_nonlinear_oracle() -> None:
    """Adaptive octree refines curved boundaries from an arbitrary pointwise oracle."""
    # Curved boundary in 4D: a1^2 + a2^2 + a3^2 + a4^2 >= 0.045
    curved_oracle = lambda pt: sum(x * x for x in pt) >= 0.045
    octree = AdaptiveBuchstabOctree(asymptotic_oracle=curved_oracle)
    root_4d = ((0.08, 0.12), (0.08, 0.13), (0.08, 0.14), (0.08, 0.18))

    res = octree.refine(root_4d, max_depth=8, max_cells=96)
    assert res.n_fully_legal > 0
    assert res.n_fully_illegal > 0
    assert res.octree_lo > 0.0
    assert res.octree_lo <= res.octree_hi


def test_make_subproduct_oracle_matches_window() -> None:
    """`make_subproduct_oracle` matches all subset sums for arbitrary dimension d."""
    oracle = make_subproduct_oracle(0.38, 0.62)
    assert oracle((0.08, 0.08, 0.08, 0.08, 0.08)) is True  # 5-sum = 0.40
    assert oracle((0.07, 0.07, 0.07, 0.07, 0.07)) is False  # max sum = 0.35


# ---------------------------------------------------------------------------
# 4. Multi-Level Role-Reversal Recovery & Phase 14 Report
# ---------------------------------------------------------------------------


def test_role_reversal_5d_recovery_beats_3d_and_4d_uniform() -> None:
    """5D adaptive octree recovers positive 5D density on BHP narrow Type II (theta=0.520)."""
    octree = AdaptiveBuchstabOctree(t_min=0.390, t_max=0.610)
    rec = octree.recover_role_reversal(
        regime="Baker_Harman_Pintz_2001 (5-prime narrow Type II)",
        theta=0.520,
        sieve_alpha=0.070,
        type_i_max=0.070,
        max_dim=5,
        max_depth_by_dim={2: 8, 3: 8, 4: 8, 5: 8},
        max_cells_by_dim={2: 96, 3: 96, 4: 96, 5: 96},
    )
    unif4 = run_uniform_grid_4d_baseline(
        sieve_alpha=0.070,
        type_i_max=0.070,
        t_min=0.390,
        t_max=0.610,
        n_per_axis=3,
    )
    assert rec.gain_2d_lo > 0.0
    assert rec.gain_3d_lo > 0.0
    assert rec.gain_4d_lo > 0.0
    assert rec.gain_5d_lo > 0.0
    assert rec.net_2d_lo <= rec.net_3d_lo <= rec.net_4d_lo <= rec.net_5d_lo <= rec.net_5d_hi
    assert rec.net_5d_lo > unif4["net_4d_uniform"]
    assert rec.overall_cell_savings_ratio > 1.0


def test_generate_phase14_report(tmp_path: Path) -> None:
    """Report generator runs cleanly and verifies all 4D->5D recursion identities < 1e-5."""
    out_md = tmp_path / "harman_5d_adaptive_report.md"
    data = generate_phase14_report(output_path=out_md, max_depth=6, max_cells=64)
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "4D -> 5D Buchstab Recursion Identity" in text
    assert "5D Adaptive Octree Recovery" in text
    for chk in data["recursion_checks"]:
        assert chk["abs_err"] < 1e-5
