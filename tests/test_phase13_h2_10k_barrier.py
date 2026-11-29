"""Phase 13 Workstream 1 tests: Exact H_2 < 10,000 barrier & certified theta frontier."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.h2_10k_barrier import (
    MIT_OPTIMAL_DIAMETERS,
    certify_h2_theta_frontier,
    find_best_tuple_under_diameter,
    prove_h2_barrier,
    prove_max_k_for_diameter,
    render_h2_10k_barrier_markdown,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k


def test_block_chaining_barrier_exact_10k_and_classical_check() -> None:
    # 1. Exact MIT table (+ parity H(2)=2) at D = 10,000
    b_mit = prove_max_k_for_diameter(10_000, include_elementary_h3=False)
    assert b_mit.k_max == 1507
    assert b_mit.obstruction_k == 1508
    assert b_mit.lb_at_k_max <= 10_000
    assert b_mit.lb_at_k_max_plus_1 == 10_026
    assert sum(j - 1 for j, _ in b_mit.obstruction_chain) == b_mit.k_max
    assert sum(d for _, d in b_mit.obstruction_chain) == b_mit.lb_at_k_max_plus_1

    # 2. Tightened with elementary H(3) = 6
    b_h3 = prove_max_k_for_diameter(10_000, include_elementary_h3=True)
    assert b_h3.k_max == 1498
    assert b_h3.obstruction_k == 1499
    assert b_h3.lb_at_k_max <= 10_000
    assert b_h3.lb_at_k_max_plus_1 == 10_002
    assert sum(j - 1 for j, _ in b_h3.obstruction_chain) == b_h3.k_max
    assert sum(d for _, d in b_h3.obstruction_chain) == b_h3.lb_at_k_max_plus_1

    # 3. Cross-check against results/classical-bv-30634/barrier.py:
    #    6*H(341) + 2*H(342) + H(251) = 20,232 at k = 2,973 => k_max(20,231) <= 2,972.
    b_classical = prove_max_k_for_diameter(20_231, blocks=MIT_OPTIMAL_DIAMETERS)
    assert b_classical.k_max <= 2972

    # 4. Monotonicity and input validation
    b_small = prove_max_k_for_diameter(5_000)
    assert b_small.k_max < b_mit.k_max
    with pytest.raises(ValueError):
        prove_max_k_for_diameter(-1)


def test_h2_10k_standard_and_enlarged_simplex_barrier() -> None:
    p_mit = prove_h2_barrier(10_000, include_elementary_h3=False, dps=50)
    assert p_mit.k_max == 1507
    assert 7.322735 < p_mit.m_max_lower <= p_mit.m_max_upper < 7.322736
    assert 0.546243 < p_mit.theta_min_std_lower <= p_mit.theta_min_std_upper < 0.546245
    assert p_mit.classical_bv_ruled_out_std is True
    assert p_mit.stadlmann_ruled_out_std is True
    # Enlargement requirements under M_{k,eps} <= (1+eps)*M_k
    assert p_mit.eps_min_bv_lower > 0.09248
    assert p_mit.eps_min_stadlmann_lower > 0.04046

    p_h3 = prove_h2_barrier(10_000, include_elementary_h3=True, dps=50)
    assert p_h3.k_max == 1498
    assert p_h3.theta_min_std_lower > p_mit.theta_min_std_upper
    assert p_h3.eps_min_bv_lower > 0.09337
    assert p_h3.eps_min_stadlmann_lower > 0.04131


def test_best_verified_admissible_tuple_under_10k() -> None:
    k, diam, tup = find_best_tuple_under_diameter(10_000)
    assert k >= 1222
    assert diam < 10_000
    assert len(tup) == k
    assert tup[-1] - tup[0] == diam
    adm, blocking = verify_admissible_large_k(tup)
    assert adm is True
    assert blocking == []


def test_certify_h2_theta_frontier_crossing_10k() -> None:
    # Certify the exact <10,000 crossing plus key frontier points bracketing 10,000 & EH
    frontier = certify_h2_theta_frontier(
        thetas=(0.55, 0.57, 0.58, 0.65, 1.00),
        target_diameter=10_000,
        backend="auto",
        dps=35,
    )

    # Exact crossing point must rigorously certify H_2(theta*) < 10,000
    cp = frontier.crossing_point
    assert cp.certified is True
    assert cp.admissible is True
    assert cp.support_condition_ok is True
    assert cp.diameter < 10_000
    assert cp.k >= 1222
    assert 0.54624 < frontier.theta_star_certified < 0.575

    # All frontier points must certify cleanly and be monotonic in theta
    assert len(frontier.points) == 5
    for pt in frontier.points:
        assert pt.certified is True
        assert pt.admissible is True
        assert pt.support_condition_ok is True
        assert pt.quotient_lower > pt.required_threshold

    diams = [p.diameter for p in frontier.points]
    assert diams == sorted(diams, reverse=True)
    # 0.55 and 0.57 are above 10,000; 0.58 crosses below 10,000; 1.00 (EH) is tiny (< 400)
    assert frontier.points[0].diameter > 10_000
    assert frontier.points[1].diameter > 10_000
    assert frontier.first_grid_theta_below_target == pytest.approx(0.58)
    assert frontier.points[-1].diameter < 400

    # Report rendering & artifact sanity
    b_mit = prove_h2_barrier(10_000, include_elementary_h3=False, dps=50)
    b_h3 = prove_h2_barrier(10_000, include_elementary_h3=True, dps=50)
    md = render_h2_10k_barrier_markdown(b_mit, b_h3, frontier)
    assert "1,507" in md and "1,498" in md and "9,996" in md

    proof_path = Path("results/phase13/h2_10k_barrier_proof.md")
    assert proof_path.exists()
    content = proof_path.read_text(encoding="utf-8")
    assert "0.54624397" in content
    assert "0.571656" in content
    assert "9,996" in content
