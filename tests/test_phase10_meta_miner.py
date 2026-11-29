"""Phase 10 Workstream 5 tests: Meta-Obstruction Miner & Structurally Safe Operator Synthesizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.exponent_checker import ExponentFeasibilityChecker, ProofStepClaim
from hl1_harness.harman_3d_trees import (
    Harman3DEvaluator,
    Harman3DRegion,
    Harman3DSpec,
    _box2d_overlaps,
    build_disjoint_2d_gain_regions,
    check_3d_subproduct_legality,
)
from hl1_harness.meta_obstruction_miner import (
    CompressionBenchmarkResult,
    DeadEndInvariant,
    MetaObstructionMiner,
    ObstructionCluster,
    SafeOperatorLibrary,
    SynthesizedOperator,
    benchmark_search_compression,
    safe_claim_mutator,
    safe_harman_3d_box_generator,
    should_prune_search_branch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Ingestion, Clustering & Invariant Extraction
# ---------------------------------------------------------------------------


def test_miner_ingests_real_repo_ledger_and_graph() -> None:
    """MetaObstructionMiner ingests the repo's obstructions.jsonl and campaign_graph.json."""
    ledger_path = REPO_ROOT / "obstructions.jsonl"
    graph_path = REPO_ROOT / "campaign_graph.json"

    miner = MetaObstructionMiner()
    n_ledger = miner.ingest_ledger(ledger_path) if ledger_path.exists() else 0
    n_graph = miner.ingest_graph_file(graph_path) if graph_path.exists() else 0

    assert n_ledger > 0, "Expected repo obstructions.jsonl to contain obstruction entries."
    assert n_graph > 0, "Expected repo campaign_graph.json to contain obstruction nodes."

    report = miner.mine()
    assert report.total_records == n_ledger + n_graph
    assert len(report.clusters) >= 3
    assert len(report.invariants) == len(report.clusters)

    causes = {c.canonical_cause for c in report.clusters}
    # Repo files contain parity_blind_weight -> parity_barrier_pure_sieve, dichotomy_gap, harman_buchstab_deficit
    assert "parity_barrier_pure_sieve" in causes
    assert "dichotomy_gap" in causes
    assert "harman_buchstab_deficit" in causes

    # Wasted eval ratios sum to ~1.0 when total_evaluations defaults to total_wasted
    ratio_sum = sum(c.wasted_eval_ratio for c in report.clusters)
    assert abs(ratio_sum - 1.0) < 1e-4

    # Serialization & Markdown rendering
    as_dict = report.to_dict()
    assert as_dict["total_records"] == report.total_records
    md = report.render_markdown()
    assert "# Meta-Obstruction Mining Report" in md
    assert "parity_barrier_pure_sieve" in md


def test_miner_extracts_all_five_canonical_invariants_from_graph_and_ledger(tmp_path: Path) -> None:
    """Mining combined ledger + in-memory ObstructionGraph extracts all 5 core DeadEndInvariants."""
    # 1. Populate an in-memory ObstructionGraph with 3D Harman + claim obstructions
    graph = ObstructionGraph(tmp_path / "test_graph.json")
    g_node = graph.add_node("goal", {"goal": "test"})

    # 3D Harman obstructions (matching harman_3d_trees.py schema)
    obs_ov = graph.add_node(
        "obstruction",
        {
            "route": "harman_3d",
            "mode": "twin_primes",
            "regime": "BFI_bilinear",
            "theta": 0.55,
            "attempt_name": "twin_2d_probe_overlap_2d",
            "category": "harman_3d_overlap_2d",
            "reason": "OVERLAPPING 3D-VS-2D GAIN: 3D region overlaps 2D gain.",
            "violations": ["OVERLAPPING 3D-VS-2D GAIN: overlap"],
        },
    )
    graph.add_edge(g_node["id"], obs_ov["id"], "blocked_by")

    obs_sub = graph.add_node(
        "obstruction",
        {
            "route": "harman_3d",
            "mode": "twin_primes",
            "regime": "BFI_bilinear",
            "theta": 0.55,
            "attempt_name": "twin_2d_probe_illegal_subproduct",
            "category": "harman_3d_illegal_subproduct",
            "reason": "ILLEGAL 3D ROLE-REVERSAL OUTSIDE TYPE II: NONE of its 7 subproducts contained in [0.30, 0.45].",
            "violations": ["ILLEGAL 3D ROLE-REVERSAL OUTSIDE TYPE II: none"],
        },
    )
    graph.add_edge(g_node["id"], obs_sub["id"], "blocked_by")

    obs_sat = graph.add_node(
        "obstruction",
        {
            "route": "harman_3d",
            "mode": "short_interval",
            "regime": "Baker_Harman_Pintz_2001",
            "theta": 0.535,
            "attempt_name": "si_3d_bhp",
            "category": "harman_3d_saturated_by_2d",
            "reason": "2*a_I=0.4000 >= m1=0.3500: 2D already covers all pairs in uncovered gap.",
        },
    )
    graph.add_edge(g_node["id"], obs_sat["id"], "blocked_by")

    # Failed fingerprints for pure-sieve parity barrier & BV theta cap
    parity_claim = ProofStepClaim(
        name="naive_twin_sieve",
        regime="Elliott_Halberstam",
        constraints=["theta <= 1"],
        sieve_k=2,
        target_primes_m=2,
        uses_parity_breaking_input=False,
    )
    graph.mark_claim_failed(
        parity_claim,
        category="parity_barrier",
        obstruction="PARITY BARRIER VIOLATION: For k=2, M_2(F) < 2 strictly on the simplex.",
    )
    graph.record_dead_end_avoided(parity_claim)
    graph.record_dead_end_avoided(parity_claim)

    bv_claim = ProofStepClaim(
        name="bv_overreach",
        regime="unconditional_BV",
        constraints=["theta >= 0.6"],
    )
    graph.mark_claim_failed(
        bv_claim,
        category="exponent_infeasible",
        obstruction="Exponent system is UNSAT under regime 'unconditional_BV' (requires theta > 1/2).",
    )
    graph.save()

    # 2. Mine from both in-memory graph and saved JSON file
    miner = MetaObstructionMiner()
    count = miner.ingest_graph(graph)
    assert count == 5

    clusters = miner.cluster_obstructions()
    invariants = miner.extract_invariants(clusters)

    assert all(isinstance(c, ObstructionCluster) for c in clusters)
    assert all(isinstance(inv, DeadEndInvariant) for inv in invariants)

    inv_by_id = {inv.invariant_id: inv for inv in invariants}
    expected_ids = {
        "parity_barrier_pure_sieve",
        "bv_theta_cap",
        "harman_3d_overlap_2d",
        "harman_3d_illegal_subproduct",
        "harman_3d_saturated_by_2d",
    }
    assert expected_ids <= set(inv_by_id.keys())

    # Parity barrier had 2 avoided counts -> wasted_evaluations = 1 + 2 = 3 (highest)
    assert clusters[0].canonical_cause == "parity_barrier_pure_sieve"
    assert clusters[0].wasted_evaluations == 3


# ---------------------------------------------------------------------------
# 2. Structurally Safe 3D Harman Box Generator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "t_min,t_max,alpha_0",
    [
        (0.30, 0.45, 0.08),
        (0.32, 0.46, 0.07),
        (0.36, 0.48, 0.10),
    ],
)
def test_safe_harman_3d_box_generator_zero_violations(
    t_min: float, t_max: float, alpha_0: float
) -> None:
    """Every generated 3D box passes Harman3DEvaluator with 0 overlap and 0 illegal-subproduct errors."""
    rr2d, active_2d_boxes = build_disjoint_2d_gain_regions(
        a1_lo=alpha_0,
        a1_hi=1.0 / 3.0,
        a2_lo_floor=alpha_0,
        a2_hi_cap=0.5,
        t_min=t_min,
        t_max=t_max,
        n_sum_strips=8,
        weight_factor=1.0,
    )

    safe_3d = safe_harman_3d_box_generator(
        t_min=t_min,
        t_max=t_max,
        active_2d_boxes=active_2d_boxes,
        alpha_0=alpha_0,
    )
    assert len(safe_3d) > 0, "Expected non-empty legal 3D boxes when 2*alpha_0 < t_min."

    # Verify per-box invariants directly
    for reg in safe_3d:
        b = reg.bounds
        assert b["a1_min"] >= alpha_0 - 1e-9
        assert b["a2_min"] >= alpha_0 - 1e-9
        assert b["a3_min"] >= alpha_0 - 1e-9
        proj = (b["a1_min"], b["a1_max"], b["a2_min"], b["a2_max"])
        assert not any(_box2d_overlaps(proj, b2, tol=1e-6) for b2 in active_2d_boxes)
        ok, matching, _ = check_3d_subproduct_legality(b, t_min, t_max, tol=1e-6)
        assert ok and len(matching) >= 1

    # Verify the entire combined 1D + 2D + 3D tree directly in Harman3DEvaluator
    base_1d = [
        Harman3DRegion(
            name="semiprime_and_buchstab_loss",
            kind="semiprime_loss",
            dim=1,
            bounds={"a1_min": alpha_0, "a1_max": 0.5},
            sign=-1,
            weight_factor=2.0,
        )
    ]
    spec = Harman3DSpec(
        name=f"safe_3d_test_{t_min}_{t_max}",
        mode="twin_primes",
        theta=0.55,
        sieve_alpha=alpha_0,
        type_ii_min=t_min,
        type_ii_max=t_max,
        regime="BFI_bilinear",
        regions=base_1d + rr2d + safe_3d,
    )
    evaluator = Harman3DEvaluator(n_nodes_3d=8)
    result = evaluator.evaluate(spec)

    assert result.legal, f"Harman3DEvaluator rejected safe 3D boxes: {result.violations}"
    assert result.violations == []
    assert result.total_gain_3d > 0.0


def test_safe_harman_3d_box_generator_handles_arbitrary_2d_mask() -> None:
    """Exact 2D rectangle subtraction works for arbitrary active_2d_boxes masks."""
    active_2d_boxes = [
        (0.10, 0.16, 0.12, 0.22),
        (0.14, 0.25, 0.18, 0.33),
    ]
    safe_3d = safe_harman_3d_box_generator(
        t_min=0.30,
        t_max=0.45,
        active_2d_boxes=active_2d_boxes,
        alpha_0=0.08,
    )
    assert len(safe_3d) > 0
    for reg in safe_3d:
        b = reg.bounds
        proj = (b["a1_min"], b["a1_max"], b["a2_min"], b["a2_max"])
        assert not any(_box2d_overlaps(proj, b2, tol=1e-6) for b2 in active_2d_boxes)
        ok, _, _ = check_3d_subproduct_legality(b, 0.30, 0.45, tol=1e-6)
        assert ok


# ---------------------------------------------------------------------------
# 3. Structurally Safe Claim Mutator & Branch Pruner
# ---------------------------------------------------------------------------


def test_safe_claim_mutator_eliminates_bv_theta_and_parity_violations() -> None:
    """safe_claim_mutator projects dead-end claims onto the Z3-feasible, parity-safe manifold."""
    checker = ExponentFeasibilityChecker()
    invs = ["bv_theta_cap", "parity_barrier_pure_sieve"]

    # Case 1: BV theta > 0.5 violation (clamp strategy)
    bad_bv = {
        "name": "bad_bv_theta",
        "regime": "unconditional_BV",
        "variables": ["theta"],
        "constraints": ["theta >= 0.65"],
    }
    assert not checker.check(ProofStepClaim(**bad_bv)).feasible
    fixed_bv = safe_claim_mutator(bad_bv, invs, strategy="clamp")
    res_bv = checker.check(ProofStepClaim(**fixed_bv))
    assert res_bv.feasible and not res_bv.parity_barrier_flag
    assert fixed_bv["regime"] == "unconditional_BV"

    # Case 2: BV theta > 0.5 violation (upgrade_regime strategy)
    upgraded_bv = safe_claim_mutator(bad_bv, invs, strategy="upgrade_regime")
    res_up = checker.check(ProofStepClaim(**upgraded_bv))
    assert res_up.feasible and not res_up.parity_barrier_flag
    assert upgraded_bv["regime"] == "Elliott_Halberstam"

    # Case 3: Pure-sieve parity barrier at k=2, m=2
    bad_parity = ProofStepClaim(
        name="bad_parity_twin",
        regime="Elliott_Halberstam",
        variables=["theta"],
        constraints=["theta >= 0.8"],
        sieve_k=2,
        target_primes_m=2,
        uses_parity_breaking_input=False,
    )
    res_bad_p = checker.check(bad_parity)
    assert res_bad_p.parity_barrier_flag or not res_bad_p.feasible

    fixed_parity = safe_claim_mutator(bad_parity, invs)
    res_fixed_p = checker.check(ProofStepClaim(**fixed_parity))
    assert res_fixed_p.feasible and not res_fixed_p.parity_barrier_flag
    assert fixed_parity["sieve_k"] >= 3

    # Case 4: Combined BV + k=2, m=2 + impossible claimed_M_k >= k
    bad_combo = {
        "name": "bad_combo",
        "regime": "unconditional_BV",
        "variables": ["theta"],
        "constraints": ["theta > 0.55"],
        "sieve_k": 2,
        "target_primes_m": 2,
        "claimed_M_k": 3.5,
        "uses_parity_breaking_input": False,
    }
    fixed_combo = safe_claim_mutator(bad_combo, invs, strategy="clamp")
    res_combo = checker.check(ProofStepClaim(**fixed_combo))
    assert res_combo.feasible and not res_combo.parity_barrier_flag
    assert fixed_combo["sieve_k"] >= 5
    assert fixed_combo["claimed_M_k"] < fixed_combo["sieve_k"]


def test_should_prune_search_branch_and_operator_library() -> None:
    """should_prune_search_branch skips saturated 3D Harman, parity-blind, and BV-overreach branches."""
    miner = MetaObstructionMiner()
    miner.ingest_records(
        [
            {"category": "parity_barrier", "obstruction": "PARITY BARRIER"},
            {"category": "exponent_infeasible", "regime": "unconditional_BV", "obstruction": "theta > 1/2"},
            {"category": "harman_3d_overlap_2d", "obstruction": "OVERLAPPING 3D-VS-2D GAIN"},
            {"category": "harman_3d_illegal_subproduct", "obstruction": "NONE of its 7 subproducts"},
            {"category": "harman_3d_saturated_by_2d", "obstruction": "2*a_I >= m1"},
        ]
    )
    lib = miner.synthesize_operators()
    assert isinstance(lib, SafeOperatorLibrary)
    assert len(lib.list_operators()) == 3
    assert all(isinstance(op, SynthesizedOperator) for op in lib.list_operators())

    # Saturated 3D Harman: 2 * alpha_I = 0.40 >= m_1 = 0.36 -> PRUNE
    dec_sat = lib.should_prune({"alpha_I": 0.20, "m_1": 0.36, "m_2": 0.48})
    assert bool(dec_sat) is True
    assert "harman_3d_saturated_by_2d" in dec_sat.matched_invariants

    # Un-saturated 3D Harman: 2 * alpha_I = 0.16 < m_1 = 0.30 -> DO NOT PRUNE
    dec_ok = lib.should_prune({"alpha_I": 0.08, "m_1": 0.30, "m_2": 0.45})
    assert bool(dec_ok) is False

    # Pure sieve k=2, m=2 -> PRUNE
    dec_pb = should_prune_search_branch(
        {"sieve_k": 2, "target_primes_m": 2, "uses_parity_breaking_input": False},
        lib.invariants,
    )
    assert bool(dec_pb) is True
    assert "parity_barrier_pure_sieve" in dec_pb.matched_invariants

    # BV theta > 0.5 -> PRUNE
    dec_bv = lib.should_prune({"regime": "unconditional_BV", "theta": 0.6})
    assert bool(dec_bv) is True
    assert "bv_theta_cap" in dec_bv.matched_invariants

    # Serialization
    lib_dict = lib.to_dict()
    assert "safe_harman_3d_box_generator" in lib_dict["operators"]
    assert "safe_claim_mutator" in lib_dict["operators"]
    assert "should_prune_search_branch" in lib_dict["operators"]


# ---------------------------------------------------------------------------
# 4. Measured Search-Space Compression Benchmark
# ---------------------------------------------------------------------------


def test_benchmark_search_compression_reduces_rejections_to_zero() -> None:
    """benchmark_search_compression shows >30% naive rejections compressed to 0% with safe operators."""
    result = benchmark_search_compression(
        n_claim_trials=40,
        n_harman_3d_trials=40,
        seed=42,
    )
    assert isinstance(result, CompressionBenchmarkResult)

    # Naive proposals suffer heavy dead-end rejections (>30%) in both domains
    assert result.claim_mutation.naive_rejection_rate > 0.30
    assert result.harman_3d.naive_rejection_rate > 0.30
    assert result.overall_naive_rejection_rate > 0.30

    # Synthesized safe operators achieve 0% rejection rate in both domains
    assert result.claim_mutation.safe_rejection_rate == 0.0
    assert result.harman_3d.safe_rejection_rate == 0.0
    assert result.overall_safe_rejection_rate == 0.0

    # Strong measurable compression ratio (> 1.5x)
    assert result.claim_mutation.search_space_compression_ratio > 1.5
    assert result.harman_3d.search_space_compression_ratio > 1.5
    assert result.search_space_compression_ratio > 1.5

    # Dict & Markdown outputs
    data = result.to_dict()
    assert data["overall_safe_rejection_rate"] == 0.0
    assert data["search_space_compression_ratio"] == result.search_space_compression_ratio

    md = result.render_markdown()
    assert "# Phase 10 Workstream 5: Search-Space Compression Benchmark" in md
    assert "claim_mutation" in md
    assert "harman_3d_boxes" in md
    assert "0.0%" in md
