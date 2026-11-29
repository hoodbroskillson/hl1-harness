"""Phase 14 Workstream 3 tests: Dual-Guided Column-Generation Harman LP & BHP 0.525 Assault."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from hl1_harness.harman_colgen_lp import (
    ASSAULT_REGIME_ORDER,
    ASSAULT_REGIMES,
    ColumnGenHarmanSolver,
    certify_colgen_solution,
    find_certified_min_theta,
)


def test_assault_regimes_exact_rational_formulas_and_ordering() -> None:
    """Verify exact Fraction formulas for all 4 regimes and monotone Type I/II widening."""
    assert tuple(ASSAULT_REGIME_ORDER) == (
        "HeathBrown_Iwaniec_1979",
        "Baker_Harman_Pintz_2001",
        "BHP_plus_Guth_Maynard_2024",
        "Density_Hypothesis_ceiling",
    )

    gm = ASSAULT_REGIMES["BHP_plus_Guth_Maynard_2024"]
    assert gm.zero_density_A == Fraction(30, 13)
    # Delta_GM = 13/30 - 5/12 = 1/60
    assert gm.type_i_offset == Fraction(1, 10) + Fraction(1, 240)
    assert gm.type_ii_intercept == Fraction(127, 100) - Fraction(1, 120)

    dh = ASSAULT_REGIMES["Density_Hypothesis_ceiling"]
    assert dh.zero_density_A == Fraction(2, 1)
    assert dh.conditional is True

    # At theta = 0.525, Type I increases and Type II lower cutoff decreases across regimes
    theta = Fraction(21, 40)
    ai_list = []
    tmin_list = []
    for name in ASSAULT_REGIME_ORDER:
        ai, tmin, tmax = ASSAULT_REGIMES[name].bounds_at(theta)
        assert Fraction(0, 1) < ai <= Fraction(1, 2)
        assert Fraction(0, 1) < tmin < tmax < Fraction(1, 1)
        assert tmin + tmax == Fraction(1, 1)
        ai_list.append(ai)
        tmin_list.append(tmin)

    assert ai_list[0] < ai_list[1] < ai_list[2] < ai_list[3]
    assert tmin_list[0] > tmin_list[1] > tmin_list[2] > tmin_list[3]


def test_colgen_monotone_convergence_and_3d_role_reversal_lift() -> None:
    """Verify dual-guided column generation achieves strictly monotone lift and adds 3D columns."""
    solver = ColumnGenHarmanSolver(max_rounds=4, top_k_split=8)
    res = solver.solve_short_interval("BHP_plus_Guth_Maynard_2024", 0.507)

    assert res.monotone_verified is True
    assert len(res.rounds) >= 3
    for idx in range(len(res.rounds) - 1):
        assert res.rounds[idx + 1].lp_net >= res.rounds[idx].lp_net - 1e-12

    # At theta=0.507, Round 0 is negative and column generation lifts it strictly above 0
    assert res.round0_net < 0.0
    assert res.final_lp_net > 0.0
    assert res.colgen_lift > 0.1
    assert res.total_columns_generated > 0
    assert any(c.dim == 3 and c.round_added >= 1 for c in res.cells)

    # Every pricing-generated column had strictly positive reduced cost at entry
    for cell in res.cells:
        if cell.round_added >= 1:
            assert cell.reduced_cost_at_entry > 0.0

    # Independent packing feasibility audit
    for chain in res.packing_chains:
        chain_sum = sum(res.x_fp[cid] for cid in chain)
        assert chain_sum <= 1.0 + 1e-7


def test_certify_colgen_solution_exact_farkas_duality() -> None:
    """Verify outward-rounded mpmath.iv + exact Fraction primal/dual certification."""
    solver = ColumnGenHarmanSolver(max_rounds=3, top_k_split=6)
    colgen_res = solver.solve_short_interval("Baker_Harman_Pintz_2001", 0.525)
    cert = certify_colgen_solution(colgen_res)

    assert cert.primal_verified is True
    assert cert.dual_verified is True
    assert cert.weak_duality_verified is True
    assert cert.prime_certified is True
    assert cert.certified_net_lo > Fraction(0, 1)
    assert cert.certified_net_lo <= cert.certified_net_hi
    assert cert.duality_gap >= Fraction(0, 1)
    assert cert.max_primal_chain_sum <= Fraction(1, 1)
    assert cert.min_dual_slack >= Fraction(0, 1)

    # Serialization round-trip sanity
    payload = cert.to_dict()
    assert payload["primal_verified"] is True
    assert payload["dual_verified"] is True
    assert payload["prime_certified"] is True


def test_twin_primes_parity_honesty_sanity_check() -> None:
    """Prove column generation NEVER hallucinates past the parity barrier on Twin Primes."""
    solver = ColumnGenHarmanSolver(max_rounds=3, top_k_split=6)
    colgen_res = solver.solve_twin_primes("BFI_bilinear", 0.52, sieve_alpha=0.08)
    cert = certify_colgen_solution(colgen_res)

    assert cert.primal_verified is True
    assert cert.dual_verified is True
    assert cert.weak_duality_verified is True
    assert cert.prime_certified is False
    assert cert.parity_barrier_certified is True
    assert cert.certified_net_hi < Fraction(0, 1)


def test_certified_min_theta_binary_search_beats_0525_and_orders_regimes() -> None:
    """Verify certified theta* search across regimes (fast coarse tolerance for unit test speed)."""
    solver = ColumnGenHarmanSolver(max_rounds=3, top_k_split=6)

    bhp = find_certified_min_theta(
        "Baker_Harman_Pintz_2001", solver=solver, theta_lo=0.505, theta_hi=0.530, tol=5e-3
    )
    gm = find_certified_min_theta(
        "BHP_plus_Guth_Maynard_2024", solver=solver, theta_lo=0.502, theta_hi=0.525, tol=5e-3
    )
    dh = find_certified_min_theta(
        "Density_Hypothesis_ceiling", solver=solver, theta_lo=0.501, theta_hi=0.520, tol=5e-3
    )

    assert bhp.theta_star_certified is not None
    assert gm.theta_star_certified is not None
    assert dh.theta_star_certified is not None

    assert bhp.certified_result_at_theta_star is not None
    assert bhp.certified_result_at_theta_star.prime_certified is True
    assert gm.certified_result_at_theta_star is not None
    assert gm.certified_result_at_theta_star.prime_certified is True
    assert dh.certified_result_at_theta_star is not None
    assert dh.certified_result_at_theta_star.prime_certified is True

    # Both BHP and BHP+GM certify strictly below 0.525; DH hits 0.501 floor
    assert bhp.theta_star_certified < 0.525
    assert gm.theta_star_certified < 0.525
    assert dh.theta_star_certified <= gm.theta_star_certified <= bhp.theta_star_certified + 5e-3


def test_phase14_assault_report_generated() -> None:
    """Confirm the Phase 14 BHP 0.525 assault report exists with key sections."""
    report_path = Path("results/phase14/bhp_0525_assault_report.md")
    assert report_path.exists(), "Expected results/phase14/bhp_0525_assault_report.md to exist."
    text = report_path.read_text(encoding="utf-8")
    for required in (
        "HeathBrown_Iwaniec_1979",
        "Baker_Harman_Pintz_2001",
        "BHP_plus_Guth_Maynard_2024",
        "Density_Hypothesis_ceiling",
        "Twin Primes",
        "PASS / PASS",
        "YES (net_hi < 0)",
    ):
        assert required in text
