"""Tests for Phase 5 Workstream 3: ObstructionGraph & ResearchCampaignRunner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl1_harness.campaign_runner import (
    VALID_ROUTES,
    CampaignConfig,
    CampaignReport,
    ObstructionGraph,
    ResearchCampaignRunner,
)
from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.track_b import CallableTrackBBackend, ReframingProposal


# ---------------------------------------------------------------------------
# 1. ObstructionGraph Unit Tests
# ---------------------------------------------------------------------------


def test_obstruction_graph_fingerprinting_and_deduplication(tmp_path: Path) -> None:
    graph_path = tmp_path / "campaign_graph.json"
    graph = ObstructionGraph(graph_path)

    claim_a = {
        "name": "round1_naive_twin_sieve",
        "regime": "Elliott_Halberstam",
        "variables": ["M_k", "theta"],
        "constraints": ["theta <= 1", "M_k > 2"],
        "sieve_k": 2,
        "target_primes_m": 2,
        "claimed_M_k": None,
        "uses_parity_breaking_input": False,
        "notes": "First attempt",
    }
    claim_b = ProofStepClaim(
        name="round99_same_claim_renamed",
        regime="Elliott_Halberstam",
        variables=["theta", "M_k"],
        constraints=["M_k  >  2", "theta <= 1"],
        sieve_k=2,
        target_primes_m=2,
        claimed_M_k=None,
        uses_parity_breaking_input=False,
        notes="Different notes should not change canonical fingerprint",
    )
    claim_different = ProofStepClaim(
        name="round2_k3_polymath8b",
        regime="Generalized_EH",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=3,
        target_primes_m=2,
        claimed_M_k=2.012,
    )

    fp_a = graph.fingerprint_claim(claim_a)
    fp_b = graph.fingerprint_claim(claim_b)
    fp_diff = graph.fingerprint_claim(claim_different)

    assert len(fp_a) == 64
    assert fp_a == fp_b
    assert fp_a != fp_diff
    assert not graph.has_failed_fingerprint(claim_a)

    graph.mark_claim_failed(claim_a, category="parity_barrier", obstruction="M_2 < 2")
    assert graph.has_failed_fingerprint(claim_a)
    assert graph.has_failed_fingerprint(claim_b)
    assert not graph.has_failed_fingerprint(claim_different)

    assert graph.record_dead_end_avoided(claim_b) == 1
    assert graph.failed_fingerprints[fp_a]["avoided_count"] == 1


def test_obstruction_graph_persistence_and_summary(tmp_path: Path) -> None:
    graph_path = tmp_path / "campaign_graph.json"
    g1 = ObstructionGraph(graph_path)

    goal = g1.add_node("goal", {"goal": "Twin Primes"}, status="active")
    hyp = g1.add_node("hypothesis", {"sieve_k": 2, "target_primes_m": 2, "regime": "Elliott_Halberstam"}, status="failed")
    obs = g1.add_node("obstruction", {"category": "parity_barrier", "msg": "Selberg parity"}, status="recorded")
    ref = g1.add_node("reframing", {"strategy_name": "polymath8b_R3"}, status="proposed")
    wit = g1.add_node("witness", {"witness_id": "abc123", "k": 3, "M_k_float": 2.01}, status="certified")

    g1.add_edge(goal["id"], hyp["id"], "decomposed_to")
    # Adding the exact same edge twice must deduplicate.
    g1.add_edge(goal["id"], hyp["id"], "decomposed_to")
    g1.add_edge(hyp["id"], obs["id"], "blocked_by")
    g1.add_edge(obs["id"], ref["id"], "reframed_to")
    g1.add_edge(hyp["id"], wit["id"], "certified_by")
    g1.mark_claim_failed(hyp["payload"], category="parity_barrier", obstruction="Selberg parity", node_id=obs["id"])
    g1.record_dead_end_avoided(hyp["payload"])

    saved_path = g1.save()
    assert saved_path.exists()

    # Reload into a fresh ObstructionGraph instance.
    g2 = ObstructionGraph(graph_path).load()
    summary = g2.summary()
    assert summary["total_nodes"] == 5
    assert summary["total_edges"] == 4
    assert summary["node_counts"] == {
        "goal": 1,
        "hypothesis": 1,
        "obstruction": 1,
        "reframing": 1,
        "witness": 1,
    }
    assert summary["obstruction_categories"] == {"parity_barrier": 1}
    assert summary["failed_fingerprints_count"] == 1
    assert summary["unique_dead_ends_avoided"] == 1
    assert g2.has_failed_fingerprint(hyp["payload"])


def test_obstruction_graph_and_config_validation(tmp_path: Path) -> None:
    g = ObstructionGraph(tmp_path / "g.json")
    with pytest.raises(ValueError, match="Invalid node_type"):
        g.add_node("invalid_type", {})
    with pytest.raises(ValueError, match="Invalid edge_type"):
        g.add_edge("a", "b", "invalid_edge")

    with pytest.raises(ValueError, match="Unknown campaign route"):
        CampaignConfig(goal="test", routes=["harman", "bogus_route"])
    with pytest.raises(ValueError, match="max_track_b_rounds"):
        CampaignConfig(goal="test", max_track_b_rounds=0)
    with pytest.raises(ValueError, match="sieve_k"):
        CampaignConfig(goal="test", sieve_k=1)


# ---------------------------------------------------------------------------
# 2. Multi-Route ResearchCampaignRunner Tests
# ---------------------------------------------------------------------------


def test_full_multi_route_campaign_execution_and_outputs(tmp_path: Path) -> None:
    runner = ResearchCampaignRunner(output_dir=tmp_path)
    cfg = CampaignConfig(
        goal="Prove Twin Primes via multi-route HL1 campaign",
        routes=list(VALID_ROUTES),
        max_track_b_rounds=4,
        sieve_k=3,
        circle_x=2048,
        chowla_max_n=2_000,
        use_cli_subprocess=False,
        seed=42,
    )

    report = runner.run(cfg, write_outputs=True)
    assert isinstance(report, CampaignReport)
    report_dict = report.to_dict()
    assert report.routes_executed == list(VALID_ROUTES)

    # 1. Harman route: Chen > 0, Twin Primes has Buchstab deficit > 0.
    harman = report.route_results["harman"]
    assert harman["chen_baseline"]["net_lower_bound"] > 0
    assert harman["twin_primes_naive"]["deficit_to_zero"] > 0

    # 2. Dispersion route: maps BFI, Polymath8a, Maynard trilinear AP.
    disp = report.route_results["dispersion"]
    assert set(disp["regimes"].keys()) == {
        "BFI_bilinear",
        "Polymath8a_TypeI_II_III",
        "Maynard_trilinear_AP",
    }
    assert disp["best_optimal_theta"] == pytest.approx(0.6, abs=1e-4)
    assert disp["best_regime"] == "Maynard_trilinear_AP"

    # 3. Circle method route: L^2 Parseval wall > 1.
    circ = report.route_results["circle"]
    assert circ["parseval_barrier_ratio"] > 1.0
    assert "phase_cancellation_ratio" in circ["von_mangoldt"]

    # 4. Chowla route: all 4 sub-analyses present.
    chowla = report.route_results["chowla"]
    assert set(chowla.keys()) == {
        "chowla_2pt",
        "matomaki_radziwill",
        "pretentious_scan",
        "entropy_decrement",
    }

    # 5. Dichotomy route: exposes Heath-Brown (1, 3) gap witness.
    dich = report.route_results["dichotomy"]
    assert dich["exhaustive"] is False
    assert dich["gap_witness"] is not None
    assert 1.0 < dich["gap_witness"]["siegel_exp"] < 3.0

    # 6. Sieve frontier route: certifies k=3 Polymath8b M_3 > 2 + admissible tuple H(3)=6.
    sf = report.route_results["sieve_frontier"]
    assert sf["sieve"]["M_k_float"] > 2.0
    assert sf["tuple"]["admissible"] is True
    assert sf["tuple"]["diameter"] == 6
    assert len(report.new_witnesses) == 1
    assert report.new_witnesses[0] == sf["witness"]["witness_id"]

    # 7. Track B route: hits parity barrier on k=2 and reframes to k=3 Polymath8b.
    tb = report.route_results["track_b"]
    assert tb["accepted"] is True
    assert tb["rounds_executed"] == 2

    # Obstructions & graph & frontier summaries.
    assert report.new_obstructions >= 3  # harman deficit + dichotomy gap + track_b parity barrier
    assert report.graph_summary["node_counts"]["goal"] == 1
    assert report.graph_summary["node_counts"]["witness"] >= 1
    assert report.graph_summary["node_counts"]["obstruction"] >= 4
    assert report.graph_summary["node_counts"]["reframing"] >= 1
    assert report.frontier_summary["total_witnesses"] == 1

    # Recommendations are concrete and grounded in the obstructions.
    joined_recs = " ".join(report.recommendations).lower()
    assert "buchstab deficit" in joined_recs
    assert "(1, 3)" in joined_recs
    assert "theta*" in joined_recs
    assert "parseval" in joined_recs
    assert report.new_witnesses[0].lower() in joined_recs

    # Persisted output files exist and parse cleanly.
    graph_file = tmp_path / "campaign_graph.json"
    ledger_file = tmp_path / "obstructions.jsonl"
    witnesses_file = tmp_path / "witnesses.jsonl"
    html_file = tmp_path / "frontier.html"
    report_file = tmp_path / "campaign_report.json"

    for p in (graph_file, ledger_file, witnesses_file, html_file, report_file):
        assert p.exists(), f"Expected artifact {p.name} to be written"

    loaded_report = json.loads(report_file.read_text(encoding="utf-8"))
    assert loaded_report["goal"] == report_dict["goal"]
    html_text = html_file.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert report.new_witnesses[0] in html_text


# ---------------------------------------------------------------------------
# 3. Cross-Session Reload & Dead-End Deduplication Tests
# ---------------------------------------------------------------------------


def test_cross_session_graph_reload_avoids_dead_ends(tmp_path: Path) -> None:
    cfg = CampaignConfig(
        goal="Prove Twin Primes",
        routes=["track_b"],
        max_track_b_rounds=4,
    )

    # Session 1: starts with empty graph, hits parity barrier on round 1, reframes on round 2.
    runner_s1 = ResearchCampaignRunner(output_dir=tmp_path)
    report_s1 = runner_s1.run(cfg, write_outputs=True)
    assert report_s1.dead_ends_avoided == 0
    assert report_s1.route_results["track_b"]["rounds_executed"] == 2
    assert report_s1.route_results["track_b"]["accepted"] is True
    ledger_after_s1 = len(runner_s1.harness.ledger.load_all())
    assert ledger_after_s1 >= 1

    # Session 2: brand-new runner reloads campaign_graph.json from disk.
    runner_s2 = ResearchCampaignRunner(output_dir=tmp_path)
    assert runner_s2.graph.summary()["failed_fingerprints_count"] >= 1

    report_s2 = runner_s2.run(cfg, write_outputs=True)
    # Naive k=2 parity-blocked claim must be intercepted BEFORE hitting Z3!
    assert report_s2.dead_ends_avoided == 1
    assert report_s2.route_results["track_b"]["rounds_executed"] == 1
    assert report_s2.route_results["track_b"]["accepted"] is True
    # Because the dead-end was never re-submitted, no new ledger obstruction is added.
    assert report_s2.new_obstructions == 0
    assert len(runner_s2.harness.ledger.load_all()) == ledger_after_s1
    assert any("bypassed 1" in r.lower() for r in report_s2.recommendations)


def test_custom_backend_intra_session_dead_end_interception(tmp_path: Path) -> None:
    """A custom backend that tries to re-emit a refuted claim is intercepted and forced to reframe."""
    bad_claim = ProofStepClaim(
        name="custom_bad_k2",
        regime="Elliott_Halberstam",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=2,
        target_primes_m=2,
    )
    good_claim = ProofStepClaim(
        name="custom_good_k5_eh",
        regime="Elliott_Halberstam",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=5,
        target_primes_m=2,
        claimed_M_k=2.05,
    )

    decompose_calls = {"n": 0}

    def decompose_fn(goal, obstructions, history, last_reframing):
        decompose_calls["n"] += 1
        # Try to emit the bad claim on call 1 (normal) and call 2 (stubborn repeat!),
        # only pivoting to good_claim when reframing has strategy "pivot_to_k5_after_cache".
        if last_reframing is not None and last_reframing.strategy_name == "pivot_to_k5_after_cache":
            return good_claim
        return bad_claim

    reframe_calls = {"n": 0}

    def reframe_fn(goal, failed_claim, verdict, obstructions):
        reframe_calls["n"] += 1
        if reframe_calls["n"] == 1:
            return ReframingProposal(
                source_obstruction_category=verdict.obstruction_category or "parity_barrier",
                diagnosis="First reframing (will trigger stubborn repeat).",
                strategy_name="stubborn_first_try",
                domain_analogy="test",
                next_goal_hint="retry",
            )
        return ReframingProposal(
            source_obstruction_category=verdict.obstruction_category or "parity_barrier",
            diagnosis="Cached dead-end intercepted; pivoting to k=5 under EH.",
            strategy_name="pivot_to_k5_after_cache",
            domain_analogy="Maynard-Tao dimensional lift",
            next_goal_hint="Use k=5 under EH",
        )

    backend = CallableTrackBBackend(decompose_fn=decompose_fn, reframe_fn=reframe_fn)
    runner = ResearchCampaignRunner(output_dir=tmp_path, track_b_backend=backend)
    report = runner.run(
        CampaignConfig(goal="Custom backend test", routes=["track_b"], max_track_b_rounds=4),
        write_outputs=False,
    )

    assert report.route_results["track_b"]["accepted"] is True
    assert report.dead_ends_avoided == 1
    assert report.route_results["track_b"]["rounds_executed"] == 2
