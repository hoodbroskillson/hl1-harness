"""Comprehensive tests for Phase 10 Workstream 3: Backward-Chaining Minimum Missing Lemma Planner."""

from __future__ import annotations

import json
import math

import pytest

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.dichotomy_checker import (
    DichotomyChecker,
    closed_dichotomy_preset,
    heath_brown_gap_preset,
)
from hl1_harness.harman_3d_trees import Harman3DEvaluator
from hl1_harness.lemma_planner import (
    BackwardChainingLemmaPlanner,
    ConditionalTheoremNode,
    LemmaPlanResult,
    MissingLemmaSpec,
    _build_chen_spec_for_window,
    _build_short_interval_spec_for_window,
    plan_dichotomy_closure,
    plan_min_theta_for_gap,
    plan_min_type_ii_for_harman,
)


# ---------------------------------------------------------------------------
# 1. Maynard-Tao Prime Gap Planner Tests
# ---------------------------------------------------------------------------


class TestPlanMinThetaForGap:
    @pytest.mark.parametrize(
        ("m", "mk", "expected_regime", "expected_known"),
        [
            (2, 4.20, "BV", True),          # theta* = 0.47619 < 0.5
            (2, 3.99, "Zhang", True),       # theta* = 0.50125 in [0.5, 293/584)
            (2, 3.90, "Polymath8a", True),  # theta* = 0.51282 in [293/584, 157/300)
            (2, 3.815, "Stadlmann", True),  # theta* = 0.52425 in [157/300, 0.525)
            (2, 3.60, "BFI", False),        # theta* = 0.55556 in [0.525, 4/7)
            (2, 3.00, "EH", False),         # theta* = 0.66667 in [4/7, 1.0)
            (2, 1.95, "beyond_EH", False),  # theta* = 1.02564 >= 1.0
            (3, 6.00, "EH", False),         # theta* = 4/6 = 0.66667
            (3, 8.50, "BV", True),          # theta* = 4/8.5 = 0.47059 < 0.5
        ],
    )
    def test_exact_theta_and_regime_classification(
        self, m: int, mk: float, expected_regime: str, expected_known: bool
    ) -> None:
        plan = plan_min_theta_for_gap(m=m, M_k=mk)
        expected_theta = 2.0 * (m - 1) / mk
        assert math.isclose(plan.theta_star, expected_theta, rel_tol=1e-12)
        assert math.isclose(plan.delta_theta, expected_theta - 0.5, rel_tol=1e-12)
        assert plan.regime == expected_regime
        assert plan.known_unconditionally is expected_known
        assert plan.closed_under_bv is (expected_regime == "BV")
        assert plan.regime_feasibility["BV"] is (expected_theta < 0.5)
        assert plan.regime_feasibility["EH"] is (expected_theta < 1.0)

    def test_k_equals_2_hits_parity_barrier(self) -> None:
        plan = plan_min_theta_for_gap(m=2, k=2)
        assert plan.parity_barrier_hit is True
        assert plan.theta_star > 1.0
        assert plan.regime == "beyond_EH"
        assert plan.lemma.kind == "parity_barrier_irreducible"
        assert plan.lemma.irreducible_barrier is True
        assert plan.mk_boost_lemma.irreducible_barrier is True

    def test_resolve_from_k_without_mk(self) -> None:
        plan_k50 = plan_min_theta_for_gap(m=2, k=50)
        assert plan_k50.regime == "BV"
        assert plan_k50.closed_under_bv is True
        assert plan_k50.lemma.cost == 0.0

        plan_k5 = plan_min_theta_for_gap(m=2, k=5)
        assert plan_k5.regime == "EH"
        assert plan_k5.known_unconditionally is False
        assert plan_k5.delta_theta > 0.0
        assert plan_k5.delta_mk_for_bv > 0.0


# ---------------------------------------------------------------------------
# 2. Harman Type-II Window Planner Tests
# ---------------------------------------------------------------------------


class TestPlanMinTypeIIForHarman:
    def test_short_interval_0525_finds_closing_window(self) -> None:
        ev = Harman3DEvaluator(n_nodes_3d=10)
        plan = plan_min_type_ii_for_harman(
            target="short_interval",
            theta=0.525,
            sieve_alpha=0.13,
            known_window=(0.24, 0.76),
            beam_width=4,
            evaluator=ev,
        )
        assert plan.baseline_net_lower_bound < 0.0
        assert plan.closed is True
        assert plan.parity_barrier_irreducible is False
        assert plan.minimal_window is not None
        assert plan.achieved_net_lower_bound > 0.0
        assert plan.eval_legal is True

        # Independently re-evaluate the discovered minimal window via Harman3DEvaluator.
        m1, m2 = plan.minimal_window
        assert 0.0 < m1 < m2 <= 1.0
        recheck = ev.evaluate(_build_short_interval_spec_for_window(0.525, 0.13, m1, m2))
        assert recheck.legal is True
        assert recheck.net_lower_bound > 0.0

    def test_chen_p2_negative_deficit_finds_closing_window(self) -> None:
        ev = Harman3DEvaluator(n_nodes_3d=10)
        plan = plan_min_type_ii_for_harman(
            target="chen_P2",
            theta=0.5,
            sieve_alpha=0.24,
            w1d=0.5,
            beam_width=4,
            evaluator=ev,
        )
        assert plan.baseline_net_lower_bound < 0.0
        assert plan.closed is True
        assert plan.parity_barrier_irreducible is False
        assert plan.minimal_window is not None
        assert plan.achieved_net_lower_bound > 0.0
        assert plan.eval_legal is True

        m1, m2 = plan.minimal_window
        recheck = ev.evaluate(_build_chen_spec_for_window(0.5, 0.24, m1, m2, w1d=0.5))
        assert recheck.legal is True
        assert recheck.net_lower_bound > 0.0

    def test_chen_p2_already_positive_needs_zero_cost(self) -> None:
        plan = plan_min_type_ii_for_harman(target="chen_P2", theta=0.5, sieve_alpha=0.10)
        assert plan.baseline_net_lower_bound > 0.0
        assert plan.closed is True
        assert plan.lemma.cost == 0.0
        assert plan.lemma.known_unconditionally is True

    def test_twin_primes_diagnosed_as_parity_barrier_irreducible(self) -> None:
        plan = plan_min_type_ii_for_harman(target="twin_primes", theta=0.5, sieve_alpha=0.10)
        assert plan.baseline_net_lower_bound < 0.0
        assert plan.closed is False
        assert plan.parity_barrier_irreducible is True
        assert plan.achieved_net_lower_bound < 0.0
        assert plan.eval_legal is True
        assert plan.minimal_window is None
        assert plan.lemma.kind == "parity_barrier_irreducible"
        assert plan.lemma.irreducible_barrier is True
        assert math.isinf(plan.lemma.cost)


# ---------------------------------------------------------------------------
# 3. Dichotomy Closure Planner Tests
# ---------------------------------------------------------------------------


class TestPlanDichotomyClosure:
    def test_heath_brown_gap_preset_closed_exactly(self) -> None:
        claim = heath_brown_gap_preset()
        checker = DichotomyChecker()
        before = checker.check(claim, enforce_heath_brown_threshold=True)
        assert before.exhaustive is False

        plan = plan_dichotomy_closure(claim, checker=checker)
        assert plan.initial_gap_exists is True
        assert plan.gap_interval is not None
        assert math.isclose(plan.gap_interval[0], 1.0, abs_tol=1e-4)
        assert math.isclose(plan.gap_interval[1], 3.0, abs_tol=1e-4)
        assert math.isclose(plan.gap_width, 2.0, abs_tol=1e-4)

        assert plan.best_option is not None
        best = plan.best_option
        assert best.strategy == "strengthen_case_b"
        assert math.isclose(best.parameter_shift, 2.0, abs_tol=1e-4)
        assert best.gap_exists is False
        assert best.dichotomy_valid_strict is True

        # Independently verify closed claim with DichotomyChecker.
        after = checker.check(best.closed_claim, enforce_heath_brown_threshold=True)
        assert after.exhaustive is True
        assert after.case_a_sound is True
        assert after.case_b_feasible is True
        assert after.dichotomy_valid is True

        # All 3 strategies should close the gap (gap_exists == False).
        strategies = {opt.strategy: opt for opt in plan.options}
        assert {"strengthen_case_b", "strengthen_case_a", "hybrid_split"} <= set(strategies.keys())
        for opt in strategies.values():
            assert opt.gap_exists is False

    def test_already_closed_dichotomy_returns_zero_gap(self) -> None:
        plan = plan_dichotomy_closure(closed_dichotomy_preset())
        assert plan.initial_gap_exists is False
        assert plan.gap_width == 0.0
        assert plan.options == []


# ---------------------------------------------------------------------------
# 4. BackwardChainingLemmaPlanner & ObstructionGraph Integration Tests
# ---------------------------------------------------------------------------


class TestBackwardChainingLemmaPlanner:
    def test_prime_gap_k_populates_graph_and_pareto_frontier(self) -> None:
        graph = ObstructionGraph()
        planner = BackwardChainingLemmaPlanner(graph=graph, beam_width=3, max_depth=2)
        result = planner.plan("prime_gap_k", m=2, k=5)

        assert isinstance(result, LemmaPlanResult)
        assert len(result.pareto_frontier) >= 1
        assert all(node.closed for node in result.pareto_frontier)
        assert all(node.current_deficit > 0.0 for node in result.pareto_frontier)
        assert len(result.minimal_closing_lemmas) >= 1

        # Verify ObstructionGraph has goal, hypothesis, witness nodes and edges.
        assert len(result.graph_nodes_added) >= 4
        assert result.graph_edges_added >= 3
        summary = graph.summary()
        assert summary["node_counts"]["goal"] >= 1
        assert summary["node_counts"]["hypothesis"] >= 2
        assert summary["node_counts"]["witness"] >= 1
        assert summary["edge_counts"]["decomposed_to"] >= 2
        assert summary["edge_counts"]["certified_by"] >= 1

        # JSON serialization and Markdown rendering.
        payload = json.dumps(result.to_dict())
        assert "prime_gap_k" in payload
        md = result.render_markdown()
        assert "# Backward-Chaining Minimum Missing Lemma Plan: `prime_gap_k`" in md
        assert "## Pareto Frontier" in md

    def test_short_interval_0525_multi_step_beam_search(self) -> None:
        graph = ObstructionGraph()
        planner = BackwardChainingLemmaPlanner(graph=graph, beam_width=2, max_depth=2)
        result = planner.plan("short_interval_0525")

        assert len(result.pareto_frontier) >= 1
        assert all(n.closed and n.current_deficit > 0.0 for n in result.pareto_frontier)
        # Depth-2 expansion from Type-I boost (0.13 -> 0.15) should exist in tree.
        depths = {n.depth for n in result.nodes.values()}
        assert 2 in depths
        assert len(result.graph_nodes_added) > 0
        assert "## Minimal Closing Lemmas" in result.render_markdown()

    def test_chen_p2_and_dichotomy_closure_plans(self) -> None:
        graph = ObstructionGraph()
        planner = BackwardChainingLemmaPlanner(graph=graph, beam_width=3, max_depth=2)

        chen_res = planner.plan("chen_P2")
        assert len(chen_res.pareto_frontier) >= 1
        assert chen_res.pareto_frontier[0].current_deficit > 0.0

        dich_res = planner.plan("dichotomy_closure")
        assert len(dich_res.pareto_frontier) >= 1
        assert dich_res.pareto_frontier[0].closed is True
        assert math.isclose(dich_res.pareto_frontier[0].cost, 2.0, abs_tol=1e-4)

    def test_twin_primes_records_obstruction_and_reframing_in_graph(self) -> None:
        graph = ObstructionGraph()
        planner = BackwardChainingLemmaPlanner(graph=graph, beam_width=2, max_depth=2)
        result = planner.plan("twin_primes")

        assert result.pareto_frontier == []
        assert result.irreducible_diagnosis is not None
        assert result.irreducible_diagnosis.kind == "parity_barrier_irreducible"
        assert result.irreducible_diagnosis.irreducible_barrier is True
        assert len(result.minimal_closing_lemmas) == 1
        assert result.minimal_closing_lemmas[0].kind == "parity_barrier_irreducible"

        summary = graph.summary()
        assert summary["node_counts"]["obstruction"] >= 2
        assert summary["node_counts"]["reframing"] >= 2
        assert summary["edge_counts"]["blocked_by"] >= 2
        assert summary["edge_counts"]["reframed_to"] >= 2

        # Serialization must handle infinite cost cleanly for JSON.
        serialized = json.dumps(result.to_dict())
        assert '"inf"' in serialized
        md = result.render_markdown()
        assert "Irreducible Obstruction Diagnosis" in md

    def test_beam_width_pruning_is_respected(self) -> None:
        # Compare beam_width=1 vs beam_width=4 on prime_gap_k (depth=2 has 2 unclosed depth-1 steps: Stadlmann & BFI).
        p1 = BackwardChainingLemmaPlanner(beam_width=1, max_depth=2)
        r1 = p1.plan("prime_gap_k", m=2, k=5)

        p4 = BackwardChainingLemmaPlanner(beam_width=4, max_depth=2)
        r4 = p4.plan("prime_gap_k", m=2, k=5)

        depth2_parents_bw1 = {n.parent_id for n in r1.nodes.values() if n.depth == 2}
        depth2_parents_bw4 = {n.parent_id for n in r4.nodes.values() if n.depth == 2}
        assert len(depth2_parents_bw1) <= 1
        assert len(depth2_parents_bw4) >= len(depth2_parents_bw1)
        assert len(r4.nodes) >= len(r1.nodes)
