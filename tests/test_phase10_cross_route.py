"""Phase 10 Workstream 4 tests: Cross-Route Synthesizer (Pipelines A & B + ObstructionGraph)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.cross_route_synthesizer import (
    ChowlaToMollifierResult,
    CrossRouteReport,
    CrossRouteSynthesizer,
    DispersionDownstreamResult,
    synthesize_chowla_to_mollifier,
    synthesize_dispersion_downstream,
)


@pytest.mark.parametrize(
    "regime",
    ["BFI_bilinear", "Polymath8a_TypeI_II_III", "Maynard_trilinear_AP"],
)
def test_pipeline_a_dispersion_downstream_end_to_end(regime: str) -> None:
    """Pipeline A pipes Z3-certified (theta*, [t_min, t_max]) into Harman 3D, Dichotomy, and Goldbach."""
    graph = ObstructionGraph()
    res = synthesize_dispersion_downstream(regime, graph=graph)

    assert isinstance(res, DispersionDownstreamResult)
    assert res.regime == regime
    assert res.max_feasible_theta > 0.5
    assert 0.5 < res.theta_star <= res.max_feasible_theta + 1e-9

    # 1. Genuine Z3-certified Type-II window
    win = res.certified_window
    assert win.feasible is True
    assert win.z3_verified_endpoints is True
    assert win.width > 0.0
    assert 0.0 <= win.type_ii_min < win.type_ii_max <= 0.5

    # 2. Harman 3D Chen P_2 2D -> 3D lift & legal audit
    chen = res.harman_3d_chen
    assert chen.eval_2d.legal is True
    assert chen.eval_3d.legal is True
    if win.type_ii_min > 0.0:
        assert chen.n_3d_regions > 0
        assert chen.lift_2d_to_3d > 0.0
        assert chen.eval_3d.total_gain_3d > 0.0
    else:
        # Maynard_trilinear_AP covers (0, 0.4], so 2D already saturates a1 <= 1/3.
        assert chen.lift_2d_to_3d >= 0.0
        assert res.dichotomy_summary["case_b_meets_width_quarter"] is True

    # 3. Harman 3D Twin Primes parity-honest audit (deficit > 0)
    twin = res.harman_3d_twin
    assert twin.eval_2d.legal is True
    assert twin.eval_3d.legal is True
    assert twin.eval_3d.deficit_to_zero > 0.0
    assert twin.lift_2d_to_3d >= -1e-12

    # 4. DichotomyChecker diagnostics (Case A sound, Case B feasible, (1, 3) gap open)
    dich = res.dichotomy_result
    assert dich.case_a_sound is True
    assert dich.case_b_feasible is True
    assert dich.exhaustive is False
    assert dich.gap_witness is not None
    assert 1.0 < dich.gap_witness["siegel_exp"] < 3.0
    assert res.dichotomy_summary["case_b_meets_theta_gt_half"] is True
    assert res.dichotomy_summary["status"] == "case_b_strengthened_gap_open"

    # 5. GoldbachExponentChecker diagnostics (Pintz baseline + coupled gain)
    assert res.goldbach_pintz_result.feasible is True
    assert res.goldbach_pintz_result.optimal_delta == pytest.approx(0.72, abs=1e-4)
    assert res.goldbach_coupled_result.feasible is True
    assert res.goldbach_coupled_result.optimal_delta is not None
    assert res.goldbach_coupled_result.optimal_delta < 0.75
    assert res.goldbach_summary["delta_improvement_vs_bv"] > 0.0

    # 6. Cross-route links and ObstructionGraph population
    assert len(res.links) == 4
    targets = {lk.target_route for lk in res.links}
    assert targets == {"harman_3d_chen", "harman_3d_twin", "dichotomy", "goldbach"}
    assert len(graph.nodes) >= 6
    assert len(graph.edges) >= 5


def test_pipeline_a_rejects_unknown_regime() -> None:
    with pytest.raises(ValueError, match="Unknown dispersion regime"):
        synthesize_dispersion_downstream("not_a_real_regime")


def test_pipeline_b_chowla_to_mollifier_liouville() -> None:
    """Pipeline B scans Liouville pretentiousness, builds targeted mollifier, and audits 1 +/- lambda."""
    graph = ObstructionGraph()
    res = synthesize_chowla_to_mollifier(x=2048, shift_h=2, graph=graph)

    assert isinstance(res, ChowlaToMollifierResult)
    assert res.x == 2048
    assert res.shift_h == 2
    assert res.source_signal_name == "liouville"
    assert res.chowla_scan.is_pretentious is False
    assert len(res.dominant_moduli) >= 1
    assert all(q >= 3 and q % 2 == 1 for q in res.dominant_moduli)
    assert pytest.approx(sum(res.mollifier_targeted_moduli_weights.values()), abs=1e-9) == 1.0

    # Circle method metrics and Parseval barrier reporting
    assert res.baseline_prime_arc.minor_arc_l2_wall > 0.0
    assert res.targeted_prime_arc.minor_arc_l2_wall > 0.0
    assert res.baseline_parseval_ratio > 0.0
    assert res.targeted_parseval_ratio > 0.0
    assert math.isfinite(res.parseval_ratio_delta)
    assert 0.0 <= res.targeted_prime_arc.phase_cancellation_ratio <= 1.0

    # Parity-honesty audit against 1 + lambda (parity_even) and 1 - lambda (parity_odd)
    assert res.parity_honest_audit_passed is True
    assert res.targeted_parity_even_arc.model_name == "parity_even_chowla_targeted"
    assert res.targeted_parity_odd_arc.model_name == "parity_odd_chowla_targeted"
    assert math.isfinite(res.targeted_parity_even_arc.major_to_hl1_ratio)
    assert len(res.links) == 2
    assert len(graph.nodes) >= 3


def test_pipeline_b_detects_injected_pretentious_modulus() -> None:
    """When given a pretentious character chi_5, Chowla scan flags q=5 directly into the mollifier."""
    res = synthesize_chowla_to_mollifier(
        x=1024,
        shift_h=2,
        pretentious_model_q=5,
        top_k_moduli=2,
    )
    assert res.chowla_scan.is_pretentious is True
    assert res.chowla_scan.best_q == 5
    assert res.dominant_moduli[0] == 5
    assert res.parity_honest_audit_passed is True


def test_cross_route_synthesizer_unified_run_and_report(tmp_path: Path) -> None:
    """Unified CrossRouteSynthesizer orchestrates Pipelines A & B, populates graph, and renders Markdown."""
    out_md = tmp_path / "phase10_cross_route_report.md"
    synth = CrossRouteSynthesizer()
    report = synth.run(
        regimes=("BFI_bilinear", "Polymath8a_TypeI_II_III"),
        chowla_x=2048,
        output_report_path=out_md,
    )

    assert isinstance(report, CrossRouteReport)
    assert report.regimes == ["BFI_bilinear", "Polymath8a_TypeI_II_III"]
    assert set(report.pipeline_a_results.keys()) == {"BFI_bilinear", "Polymath8a_TypeI_II_III"}
    assert len(report.links) >= 10
    assert len(report.findings) >= 4

    # ObstructionGraph summary checks
    gs = report.graph_summary
    assert gs["num_nodes"] > 10
    assert gs["num_edges"] > 10
    assert gs["num_cross_route_edges"] >= 8
    assert gs["num_witnesses"] >= 2
    assert gs["num_obstructions"] >= 2

    # JSON serializability of to_dict()
    payload = report.to_dict()
    encoded = json.dumps(payload)
    assert "BFI_bilinear" in encoded
    assert "Polymath8a_TypeI_II_III" in encoded

    # Markdown report quality and file write
    md = report.render_markdown()
    assert "# Phase 10 Cross-Route Synthesis Report" in md
    assert "## Pipeline A: Dispersion Downstream Synthesis" in md
    assert "## Pipeline B: Chowla Pretentiousness -> Targeted Mollifier -> Circle Method" in md
    assert "## Directed Cross-Route Links" in md
    assert "## ObstructionGraph Summary" in md
    assert "`BFI_bilinear`" in md
    assert "`Polymath8a_TypeI_II_III`" in md
    assert out_md.exists()
    assert out_md.read_text(encoding="utf-8") == md
