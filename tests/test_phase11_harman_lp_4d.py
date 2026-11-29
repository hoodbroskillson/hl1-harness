"""Phase 11 Workstream 2 tests: Continuous LP & 4D Adaptive Harman Buchstab Solver."""

from __future__ import annotations

import time

import pytest

from hl1_harness.harman_3d_trees import integrate_buchstab_3d
from hl1_harness.harman_lp_4d import (
    SUBPRODUCT_NAMES_4D,
    HarmanLPResult,
    HarmanLPSolver,
    check_4d_box_legality,
    check_4d_subproduct_legality,
    integrate_4prime_density_3d,
    integrate_buchstab_4d,
)


# ---------------------------------------------------------------------------
# 1. 4D Buchstab Quadrature & Exact 3D -> 4D Buchstab Recursion Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "box3",
    [
        # Small a1, a2, a3 well inside the 4-factor region (crosses u = 2 discontinuity in a4)
        (0.08, 0.12, 0.10, 0.15, 0.12, 0.18),
        # Lower regime relevant to 3*alpha_I < m_1
        (0.06, 0.09, 0.07, 0.11, 0.09, 0.13),
        # Mid regime where a4 panel splitting is active
        (0.10, 0.15, 0.12, 0.18, 0.15, 0.22),
    ],
)
def test_4d_buchstab_recursion_identity(box3: tuple[float, float, float, float, float, float]) -> None:
    """Verify exact 3D -> 4D Buchstab recursion identity: I_3 == I_{3,4-prime} + I_4 to < 1e-4."""
    a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi = box3

    t0 = time.perf_counter()
    i3 = integrate_buchstab_3d(a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi, n_nodes=16)
    i3_4prime = integrate_4prime_density_3d(a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi, n_nodes=16)
    i4 = integrate_buchstab_4d(
        a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi, a3_lo, 0.5, n_nodes=12
    )
    elapsed = time.perf_counter() - t0

    assert i3 > 0.0
    assert i3_4prime > 0.0
    assert i4 > 0.0
    assert elapsed < 1.0, f"4D recursion check took {elapsed:.3f}s (expected < 1.0s)"
    assert abs(i3 - (i3_4prime + i4)) < 1e-4, (
        f"Buchstab 3D->4D recursion mismatch: I3={i3:.8f}, "
        f"I3_4prime+I4={i3_4prime + i4:.8f}, diff={abs(i3 - (i3_4prime + i4)):.2e}"
    )


def test_integrate_buchstab_4d_degenerate_and_additivity() -> None:
    """Verify degenerate boxes return 0 and splitting in a4 is additive."""
    # Degenerate: a1_min > 1/5 => impossible to have a1 <= a2 <= a3 <= a4 with a1+a2+a3+2*a4 <= 1
    assert integrate_buchstab_4d(0.21, 0.25, 0.21, 0.25, 0.21, 0.25, 0.21, 0.25) == 0.0
    assert integrate_buchstab_4d(0.10, 0.09, 0.10, 0.15, 0.10, 0.15, 0.10, 0.20) == 0.0

    # Additivity across an a4 split
    full = integrate_buchstab_4d(0.07, 0.10, 0.08, 0.12, 0.10, 0.14, 0.10, 0.30, n_nodes=10)
    left = integrate_buchstab_4d(0.07, 0.10, 0.08, 0.12, 0.10, 0.14, 0.10, 0.18, n_nodes=10)
    right = integrate_buchstab_4d(0.07, 0.10, 0.08, 0.12, 0.10, 0.14, 0.18, 0.30, n_nodes=10)
    assert full > 0.0
    assert abs(full - (left + right)) < 1e-5


# ---------------------------------------------------------------------------
# 2. 4D Role-Reversal Legality Auditor (15 Subproducts + Disjointness)
# ---------------------------------------------------------------------------


def test_4d_subproduct_legality_all_15_subsets() -> None:
    """Verify all 15 non-empty subproducts are checked and pure-4D subproduct works."""
    assert len(SUBPRODUCT_NAMES_4D) == 15

    # Box where each coordinate is in [0.06, 0.065]:
    # max 1-sum = 0.065, max 2-sum = 0.13, max 3-sum = 0.195 < 0.22 (all 1/2/3-sums miss!)
    # 4-sum in [0.24, 0.26] lies completely inside [0.22, 0.78]!
    bounds_4sum_only = {
        "a1_min": 0.060,
        "a1_max": 0.065,
        "a2_min": 0.060,
        "a2_max": 0.065,
        "a3_min": 0.060,
        "a3_max": 0.065,
        "a4_min": 0.060,
        "a4_max": 0.065,
    }
    ok, matching, ranges = check_4d_subproduct_legality(bounds_4sum_only, 0.22, 0.78)
    assert len(ranges) == 15
    assert ok is True
    assert matching == ["a1+a2+a3+a4"]

    # Illegal box: even the 4-sum is <= 0.20 < 0.25
    bounds_illegal = {
        "a1_min": 0.04,
        "a1_max": 0.05,
        "a2_min": 0.04,
        "a2_max": 0.05,
        "a3_min": 0.04,
        "a3_max": 0.05,
        "a4_min": 0.04,
        "a4_max": 0.05,
    }
    ok_bad, matching_bad, _ = check_4d_subproduct_legality(bounds_illegal, 0.25, 0.75)
    assert ok_bad is False
    assert matching_bad == []


def test_check_4d_box_legality_rejects_overlaps_and_illegal_weights() -> None:
    """Verify check_4d_box_legality rejects 2D/3D/4D overlaps, bad weights, and out-of-window boxes."""
    box = {
        "a1_min": 0.060,
        "a1_max": 0.070,
        "a2_min": 0.060,
        "a2_max": 0.070,
        "a3_min": 0.060,
        "a3_max": 0.070,
        "a4_min": 0.060,
        "a4_max": 0.070,
    }

    # Legal when disjoint
    res_ok = check_4d_box_legality(
        box,
        0.22,
        0.78,
        active_2d_gains=[(0.12, 0.20, 0.12, 0.20)],
        active_3d_gains=[(0.08, 0.10, 0.08, 0.10, 0.08, 0.10)],
        weight_factor=1.0,
        sieve_alpha=0.05,
    )
    assert res_ok.legal is True
    assert res_ok.violations == []
    assert "a1+a2+a3+a4" in res_ok.matching_subproducts

    # Rejected when overlapping an active 2D gain in (a1, a2) projection
    res_ov2 = check_4d_box_legality(
        box,
        0.22,
        0.78,
        active_2d_gains=[(0.065, 0.09, 0.065, 0.09)],
    )
    assert res_ov2.legal is False
    assert any("4D-VS-2D" in v for v in res_ov2.violations)

    # Rejected when overlapping an active 3D gain in (a1, a2, a3) projection
    res_ov3 = check_4d_box_legality(
        box,
        0.22,
        0.78,
        active_3d_gains=[(0.065, 0.08, 0.065, 0.08, 0.065, 0.08)],
    )
    assert res_ov3.legal is False
    assert any("4D-VS-3D" in v for v in res_ov3.violations)

    # Rejected when overlapping an active 4D gain
    res_ov4 = check_4d_box_legality(
        box,
        0.22,
        0.78,
        active_4d_gains=[(0.065, 0.08, 0.065, 0.08, 0.065, 0.08, 0.065, 0.08)],
    )
    assert res_ov4.legal is False
    assert any("4D-VS-4D" in v for v in res_ov4.violations)

    # Rejected when weight_factor > 1.0
    res_w = check_4d_box_legality(box, 0.22, 0.78, weight_factor=1.2)
    assert res_w.legal is False
    assert any("WEIGHT" in v for v in res_w.violations)


# ---------------------------------------------------------------------------
# 3. Global Harman Buchstab LP Solver: Short Intervals, 4D Lift, Chen, Twin Primes
# ---------------------------------------------------------------------------


def test_short_interval_lp_monotonicity_and_bhp_0525() -> None:
    """Verify 2D <= 3D <= 4D LP monotonicity, zero packing violations, and BHP 2001 at theta=0.525."""
    solver = HarmanLPSolver(n_a1=5, n_a2=4, n_a3=3, n_a4=3, n_nodes_3d=10, n_nodes_4d=8)

    for regime in ("HeathBrown_Iwaniec_1979", "Watt_Harman_1995", "Baker_Harman_Pintz_2001"):
        for theta in (0.520, 0.525, 0.535):
            res: HarmanLPResult = solver.solve_short_interval(regime, theta)
            assert res.solver_status in ("optimal", "no_legal_cells")
            assert res.packing_violations == 0
            assert res.max_chain_weight <= 1.0 + 1e-6
            assert res.lp_net_lower_bound >= res.best_3d_net_lower_bound - 1e-12
            assert res.best_3d_net_lower_bound >= res.best_2d_net_lower_bound - 1e-12
            assert res.parity_honest is True

    # Baker-Harman-Pintz 2001 at theta = 0.525 must detect primes cleanly
    bhp = solver.solve_short_interval("Baker_Harman_Pintz_2001", 0.525)
    assert bhp.prime_detected is True
    assert bhp.lp_net_lower_bound > 0.0

    # Minimum theta* search for Baker-Harman-Pintz 2001 must find theta* <= 0.525
    th_info = solver.find_min_theta_short_interval(
        "Baker_Harman_Pintz_2001", theta_lo=0.505, theta_hi=0.535, tol=1e-3
    )
    assert th_info["theta_star"] is not None
    assert 0.505 <= th_info["theta_star"] <= 0.525

    # Serialization & Markdown rendering
    d = bhp.to_dict()
    assert d["mode"] == "short_interval"
    assert d["regime"] == "Baker_Harman_Pintz_2001"
    md = bhp.render_markdown()
    assert "Harman 4D Buchstab LP Result" in md
    assert "Baker_Harman_Pintz_2001" in md


def test_short_interval_strictly_positive_4d_lp_lift_when_3alpha_lt_m1() -> None:
    """Demonstrate strictly positive 4D LP lift on a short-interval regime where 3*alpha_I < m_1."""
    solver = HarmanLPSolver(n_a1=6, n_a2=4, n_a3=4, n_a4=3, n_nodes_3d=10, n_nodes_4d=8)

    # 1. Registered regime: HeathBrown_Iwaniec_1979 at theta = 0.520 has
    #    alpha_I = 0.09, Type II = [0.28, 0.72] => 3 * alpha_I = 0.27 < 0.28 = m_1!
    hbi = solver.solve_short_interval("HeathBrown_Iwaniec_1979", 0.520)
    assert hbi.packing_violations == 0
    assert hbi.lp_net_lower_bound >= hbi.best_3d_net_lower_bound >= hbi.best_2d_net_lower_bound
    assert hbi.lift_2d_to_3d > 0.0
    assert hbi.lift_3d_to_4d > 0.0, f"Expected positive 4D lift on HBI theta=0.520, got {hbi.lift_3d_to_4d}"
    assert hbi.n_active_4d > 0

    # 2. Explicit synthetic short-interval regime with wider 3*alpha_I < m_1 gap:
    #    alpha_I = 0.06, Type II = [0.24, 0.76] => 3 * 0.06 = 0.18 < 0.24, 4 * 0.06 = 0.24!
    custom = solver.solve_short_interval(
        "synthetic_3alpha_lt_m1",
        0.520,
        custom_bounds=(0.06, 0.24, 0.76),
    )
    assert custom.packing_violations == 0
    assert custom.lp_net_lower_bound > custom.best_3d_net_lower_bound > custom.best_2d_net_lower_bound
    assert custom.lift_3d_to_4d > 1e-4
    assert custom.n_active_4d > 0


def test_chen_p2_and_twin_primes_lp_parity_honest() -> None:
    """Verify Chen p+2=P_2 and Twin Primes LPs coupled to DispersionToHarmanBridge."""
    solver = HarmanLPSolver(n_a1=5, n_a2=4, n_a3=3, n_a4=3, n_nodes_3d=10, n_nodes_4d=8)

    for regime, theta in (("BFI_bilinear", 0.52), ("Polymath8a_TypeI_II_III", 0.51)):
        # Chen p + 2 = P_2
        chen = solver.solve_chen_p2(regime, theta, sieve_alpha=0.08, split_beta=0.08)
        assert chen.packing_violations == 0
        assert chen.max_chain_weight <= 1.0 + 1e-6
        assert chen.lp_net_lower_bound >= chen.best_3d_net_lower_bound - 1e-12
        assert chen.best_3d_net_lower_bound >= chen.best_2d_net_lower_bound - 1e-12

        # Twin Primes MUST strictly respect Selberg's parity barrier (net_lower_bound < 0)
        twin = solver.solve_twin_primes(regime, theta, sieve_alpha=0.08)
        assert twin.packing_violations == 0
        assert twin.max_chain_weight <= 1.0 + 1e-6
        assert twin.lp_net_lower_bound >= twin.best_3d_net_lower_bound - 1e-12
        assert twin.best_3d_net_lower_bound >= twin.best_2d_net_lower_bound - 1e-12
        assert twin.lp_net_lower_bound < 0.0, (
            f"PARITY BARRIER VIOLATED on Twin Primes ({regime}): net={twin.lp_net_lower_bound}"
        )
        assert twin.parity_honest is True
        assert twin.prime_detected is False
