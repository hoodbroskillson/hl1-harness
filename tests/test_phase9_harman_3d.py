"""Phase 9 Workstream 5 tests: 3D Harman Buchstab Trees & Obstruction-Driven Discovery Loop."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.harman_3d_trees import (
    Harman3DDiscoveryLoop,
    Harman3DEvaluator,
    Harman3DRegion,
    Harman3DSpec,
    buchstab_omega_vec,
    check_3d_subproduct_legality,
    integrate_3prime_density_2d,
    integrate_buchstab_3d,
    integrate_buchstab_3d_scipy,
)
from hl1_harness.harman_sieve import buchstab_omega, integrate_buchstab_2d


# ---------------------------------------------------------------------------
# 1. Vectorized omega(u) & 3D Buchstab Quadrature Accuracy / Speed
# ---------------------------------------------------------------------------


def test_buchstab_omega_vec_matches_scalar() -> None:
    grid = np.concatenate(
        [
            np.linspace(0.2, 0.99, 10),
            np.linspace(1.0, 2.0, 20),
            np.linspace(2.01, 3.0, 20),
            np.linspace(3.05, 17.5, 40),
            np.array([18.0, 22.5, 35.0]),
        ]
    )
    vec_vals = buchstab_omega_vec(grid)
    scalar_vals = np.array([buchstab_omega(float(u)) for u in grid])
    assert np.allclose(vec_vals, scalar_vals, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    ("a1_lo", "a1_hi", "a2_lo", "a2_hi"),
    [
        (0.10, 0.14, 0.15, 0.22),
        (0.08, 0.12, 0.12, 0.18),
        (0.12, 0.16, 0.16, 0.25),
    ],
)
def test_integrate_buchstab_3d_satisfies_buchstab_recursion_identity(
    a1_lo: float, a1_hi: float, a2_lo: float, a2_hi: float
) -> None:
    """Verify I_2(R_12) == I_{2,3-prime}(R_12) + I_3(R_12 x [a2_lo, 0.5]) to < 1e-4."""
    i2_ref = integrate_buchstab_2d(a1_lo, a1_hi, a2_lo, a2_hi)
    i2_3prime = integrate_3prime_density_2d(a1_lo, a1_hi, a2_lo, a2_hi)
    i3_gl = integrate_buchstab_3d(a1_lo, a1_hi, a2_lo, a2_hi, a2_lo, 0.5, n_nodes=16)

    assert i3_gl > 0.0
    assert abs((i2_3prime + i3_gl) - i2_ref) < 1e-4


def test_integrate_buchstab_3d_matches_scipy_tplquad_and_is_fast() -> None:
    box = (0.10, 0.13, 0.14, 0.18, 0.19, 0.28)
    t0 = time.perf_counter()
    val_gl = integrate_buchstab_3d(*box, n_nodes=16)
    elapsed = time.perf_counter() - t0

    val_scipy = integrate_buchstab_3d_scipy(*box, epsabs=1e-5, epsrel=1e-5)
    assert val_gl > 0.0
    assert abs(val_gl - val_scipy) < 1e-4
    assert elapsed < 0.05, f"3D quadrature took {elapsed:.4f}s (budget < 0.05s)"


def test_integrate_buchstab_3d_sum_bounds_and_empty_cases() -> None:
    # Constrained sum_min / sum_max cross-check vs scipy.
    box = (0.09, 0.11, 0.10, 0.12, 0.11, 0.20)
    val_gl = integrate_buchstab_3d(*box, sum_min=0.31, sum_max=0.38, n_nodes=16)
    val_scipy = integrate_buchstab_3d_scipy(
        *box, sum_min=0.31, sum_max=0.38, epsabs=1e-5, epsrel=1e-5
    )
    assert val_gl > 0.0
    assert abs(val_gl - val_scipy) < 1e-4

    # Empty / out-of-domain cases return 0.0.
    assert integrate_buchstab_3d(0.26, 0.30, 0.26, 0.30, 0.26, 0.30) == 0.0
    assert integrate_buchstab_3d(0.15, 0.10, 0.15, 0.20, 0.20, 0.25) == 0.0
    assert integrate_buchstab_3d(0.10, 0.12, 0.12, 0.14, 0.14, 0.18, sum_min=0.5, sum_max=0.4) == 0.0


# ---------------------------------------------------------------------------
# 2. 3D Subproduct Legality & Anti-Cheat Enforcement
# ---------------------------------------------------------------------------


def test_check_3d_subproduct_legality_all_seven_subproducts() -> None:
    bounds = {
        "a1_min": 0.08,
        "a1_max": 0.09,
        "a2_min": 0.11,
        "a2_max": 0.12,
        "a3_min": 0.15,
        "a3_max": 0.16,
    }
    cases = [
        ("a1", 0.075, 0.095),
        ("a2", 0.105, 0.125),
        ("a3", 0.145, 0.165),
        ("a1+a2", 0.185, 0.215),
        ("a1+a3", 0.225, 0.255),
        ("a2+a3", 0.255, 0.285),
        ("a1+a2+a3", 0.335, 0.375),
    ]
    for expected_sub, t_min, t_max in cases:
        ok, matching, _ = check_3d_subproduct_legality(bounds, t_min, t_max)
        assert ok, f"Expected subproduct {expected_sub} to be legal in [{t_min}, {t_max}]"
        assert expected_sub in matching

    # Window that misses all 7 subproducts must fail.
    ok_bad, matching_bad, _ = check_3d_subproduct_legality(bounds, 0.40, 0.48)
    assert not ok_bad
    assert matching_bad == []


def test_evaluator_rejects_illegal_3d_subproduct() -> None:
    ev = Harman3DEvaluator()
    spec = Harman3DSpec(
        name="illegal_3d_subproduct",
        mode="twin_primes",
        theta=0.56,
        sieve_alpha=0.08,
        type_ii_min=0.38,
        type_ii_max=0.45,
        regime="BFI_bilinear",
        regions=[
            Harman3DRegion(
                name="loss_1d",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": 0.08, "a1_max": 0.50},
                sign=-1,
                weight_factor=2.0,
            ),
            # Max sum a1+a2+a3 = 0.30 < 0.38, so all 7 subproducts miss [0.38, 0.45].
            Harman3DRegion(
                name="bad_3d_gain",
                kind="role_reversal_gain",
                dim=3,
                bounds={
                    "a1_min": 0.08,
                    "a1_max": 0.09,
                    "a2_min": 0.09,
                    "a2_max": 0.10,
                    "a3_min": 0.10,
                    "a3_max": 0.11,
                },
                sign=1,
                weight_factor=1.0,
            ),
        ],
    )
    res = ev.evaluate(spec)
    assert not res.legal
    assert any("ILLEGAL 3D ROLE-REVERSAL OUTSIDE TYPE II" in v for v in res.violations)


def test_evaluator_rejects_overlapping_3d_and_2d_gains() -> None:
    ev = Harman3DEvaluator()
    spec = Harman3DSpec(
        name="overlap_3d_vs_2d",
        mode="twin_primes",
        theta=0.55,
        sieve_alpha=0.08,
        type_ii_min=0.20,
        type_ii_max=0.35,
        regime="BFI_bilinear",
        regions=[
            Harman3DRegion(
                name="loss_1d",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": 0.08, "a1_max": 0.50},
                sign=-1,
                weight_factor=2.0,
            ),
            Harman3DRegion(
                name="gain_2d",
                kind="role_reversal_gain",
                dim=2,
                bounds={"a1_min": 0.08, "a1_max": 0.12, "a2_min": 0.20, "a2_max": 0.30},
                sign=1,
                weight_factor=1.0,
            ),
            # Same (a1, a2) projection as gain_2d -> illegal double-counting!
            Harman3DRegion(
                name="gain_3d_overlap",
                kind="role_reversal_gain",
                dim=3,
                bounds={
                    "a1_min": 0.08,
                    "a1_max": 0.11,
                    "a2_min": 0.21,
                    "a2_max": 0.25,
                    "a3_min": 0.25,
                    "a3_max": 0.30,
                },
                sign=1,
                weight_factor=1.0,
            ),
        ],
    )
    res = ev.evaluate(spec)
    assert not res.legal
    assert any("OVERLAPPING 3D-VS-2D GAIN" in v for v in res.violations)


def test_evaluator_rejects_overlapping_3d_vs_3d_and_overweight_gains() -> None:
    ev = Harman3DEvaluator()
    spec = Harman3DSpec(
        name="overlap_3d_vs_3d",
        mode="twin_primes",
        theta=0.56,
        sieve_alpha=0.08,
        type_ii_min=0.24,
        type_ii_max=0.32,
        regime="BFI_bilinear",
        regions=[
            Harman3DRegion(
                name="loss_1d",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": 0.08, "a1_max": 0.50},
                sign=-1,
                weight_factor=2.0,
            ),
            Harman3DRegion(
                name="g3_a",
                kind="role_reversal_gain",
                dim=3,
                bounds={
                    "a1_min": 0.08,
                    "a1_max": 0.10,
                    "a2_min": 0.09,
                    "a2_max": 0.11,
                    "a3_min": 0.24,
                    "a3_max": 0.30,
                },
                sign=1,
                weight_factor=1.2,  # illegal > 1.0
            ),
            Harman3DRegion(
                name="g3_b",
                kind="role_reversal_gain",
                dim=3,
                bounds={
                    "a1_min": 0.09,
                    "a1_max": 0.11,
                    "a2_min": 0.10,
                    "a2_max": 0.12,
                    "a3_min": 0.26,
                    "a3_max": 0.31,
                },
                sign=1,
                weight_factor=1.0,
            ),
        ],
    )
    res = ev.evaluate(spec)
    assert not res.legal
    assert any("ILLEGAL GAIN WEIGHT" in v for v in res.violations)
    assert any("OVERLAPPING 3D GAINS" in v for v in res.violations)


def test_evaluator_rejects_short_interval_type_ii_spoofing() -> None:
    ev = Harman3DEvaluator()
    # HeathBrown_Iwaniec_1979 at theta=0.525 has Z3 Type II = [0.27, 0.73]; spoofing [0.15, 0.85] fails.
    spec = Harman3DSpec(
        name="spoofed_si",
        mode="short_interval",
        theta=0.525,
        sieve_alpha=0.10,
        type_ii_min=0.15,
        type_ii_max=0.85,
        type_i_max=0.10,
        regime="HeathBrown_Iwaniec_1979",
        regions=[
            Harman3DRegion(
                name="loss_gap",
                kind="discarded_loss",
                dim=1,
                bounds={"a1_min": 0.10, "a1_max": 0.27},
                sign=-1,
                weight_factor=1.0,
            ),
        ],
    )
    res = ev.evaluate(spec)
    assert not res.legal
    assert any("ILLEGAL TYPE II SPOOFING" in v for v in res.violations)


# ---------------------------------------------------------------------------
# 3. Genuine 3D Improvement over 2D & ObstructionGraph Integration
# ---------------------------------------------------------------------------


def test_discovery_loop_achieves_legal_3d_lift_twin_primes_and_chen() -> None:
    graph = ObstructionGraph()
    loop = Harman3DDiscoveryLoop(graph=graph)
    goal_id = graph.add_node("goal", {"goal": "test_3d_lift"})["id"]

    res_bfi = loop.explore_twin_primes_regime(goal_id, "BFI_bilinear", 0.56, sieve_alpha=0.08)
    assert res_bfi.legal
    assert res_bfi.lift_over_optimal_2d > 0.2
    assert res_bfi.gain_3d > 0.2
    assert res_bfi.best_3d_lower_bound < 0.0  # Parity-honest!
    assert res_bfi.witness_recorded
    assert res_bfi.obstructions_logged >= 1

    res_poly = loop.explore_twin_primes_regime(
        goal_id, "Polymath8a_TypeI_II_III", 157.0 / 300.0, sieve_alpha=0.08
    )
    assert res_poly.legal
    assert res_poly.lift_over_optimal_2d > 0.5
    assert res_poly.best_3d_lower_bound < 0.0  # Parity-honest!

    res_chen = loop.explore_chen_p2_regime(
        goal_id, "Polymath8a_TypeI_II_III", 157.0 / 300.0, sieve_alpha=0.08, split_beta=0.08
    )
    assert res_chen.legal
    assert res_chen.lift_over_optimal_2d > 0.5
    assert res_chen.best_3d_lower_bound > 0.0  # Positive Chen P_2 bound!

    # Maynard_trilinear_AP has t_min = 0.0 -> 2D already saturates all a1 <= 1/4.
    res_may = loop.explore_twin_primes_regime(goal_id, "Maynard_trilinear_AP", 0.60, sieve_alpha=0.08)
    assert res_may.legal
    assert res_may.lift_over_optimal_2d == 0.0
    assert res_may.obstructions_logged >= 1


def test_discovery_loop_achieves_legal_3d_lift_short_intervals() -> None:
    graph = ObstructionGraph()
    loop = Harman3DDiscoveryLoop(graph=graph)
    goal_id = graph.add_node("goal", {"goal": "test_si_3d"})["id"]

    # HeathBrown_Iwaniec_1979 at theta=0.525 has 2*a_I = 0.20 < m1 = 0.27 -> strictly 3D-only lift!
    res_hbi = loop.explore_short_interval(goal_id, "HeathBrown_Iwaniec_1979", 0.525)
    assert res_hbi.legal
    assert res_hbi.lift_over_optimal_2d > 0.15
    assert res_hbi.gain_3d > 0.15
    assert res_hbi.n_3d_regions > 0
    assert res_hbi.witness_recorded

    # BHP at theta=0.525 has prime detection > 0 and legal evaluation.
    res_bhp = loop.explore_short_interval(goal_id, "Baker_Harman_Pintz_2001", 0.525)
    assert res_bhp.legal
    assert res_bhp.best_3d_lower_bound > 0.5
    assert res_bhp.lift_over_canonical_2d is not None and res_bhp.lift_over_canonical_2d > 0.4


def test_full_campaign_and_obstruction_graph_persistence(tmp_path: Path) -> None:
    graph_path = tmp_path / "harman_3d_graph.json"
    report_path = tmp_path / "harman_3d_report.md"

    graph = ObstructionGraph(path=graph_path)
    loop = Harman3DDiscoveryLoop(graph=graph)
    report = loop.run_campaign(output_report_path=report_path)

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "BFI_bilinear" in content
    assert "Polymath8a_TypeI_II_III" in content
    assert "Maynard_trilinear_AP" in content
    assert "Baker_Harman_Pintz_2001" in content
    assert "HeathBrown_Iwaniec_1979" in content

    summary = report.graph_summary
    assert summary["node_counts"]["goal"] >= 1
    assert summary["node_counts"]["obstruction"] >= 10
    assert summary["node_counts"]["witness"] >= 5
    assert summary["failed_fingerprints_count"] >= 10

    # Persistence round-trip check.
    saved = graph.save()
    reloaded = ObstructionGraph(path=saved).load()
    assert reloaded.summary()["total_nodes"] == summary["total_nodes"]
    assert reloaded.summary()["total_edges"] == summary["total_edges"]
