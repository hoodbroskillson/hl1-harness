"""Phase 10 Workstream 2 tests: Counterexample-Guided Synthesis (CEGIS)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl1_harness.adversarial_oracle import AdversarialOracle, ParityCheckResult
from hl1_harness.bilinear_oracle import BilinearOracleEvaluator, WeightSpec
from hl1_harness.cegis_synthesizer import (
    AdversarialRepairer,
    CEGISTrackBBackend,
    UnsatCoreRepairer,
)
from hl1_harness.dispersion_axioms import DispersionClaim
from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.harness import HL1Harness
from hl1_harness.track_b import ObstructionDrivenProofLoop


# ---------------------------------------------------------------------------
# 1. UnsatCoreRepairer on ProofStepClaim
# ---------------------------------------------------------------------------


def test_unsat_core_repairer_proof_step_bv_slack_and_regime_upgrade() -> None:
    repairer = UnsatCoreRepairer()
    claim = ProofStepClaim(
        name="infeasible_bv_theta_06",
        regime="unconditional_BV",
        variables=["theta", "alpha", "beta"],
        constraints=[
            "alpha + beta == 1",
            "alpha >= 1/3",
            "theta >= 0.6",
        ],
        uses_parity_breaking_input=True,
    )

    report = repairer.repair_proof_step(claim)
    core = report.core_analysis

    assert core.feasible is False
    assert len(core.minimal_unsat_core) == 2
    assert "theta >= 0.6" in core.conflicting_user_constraints
    assert "theta <= 1/2" in core.conflicting_regime_axioms
    # Unrelated constraints must be stripped by exact subset-minimization.
    assert "alpha + beta == 1" not in core.conflicting_user_constraints
    assert "alpha >= 1/3" not in core.conflicting_user_constraints

    by_kind = {r.repair_kind: r for r in report.repairs}
    assert "slack_relaxation" in by_kind
    assert "regime_upgrade" in by_kind

    slack_rep = by_kind["slack_relaxation"]
    assert slack_rep.verified_feasible is True
    assert slack_rep.exact_slack == "1/10"
    assert slack_rep.slack == pytest.approx(0.1, abs=1e-9)
    assert slack_rep.repaired_bounds.get("theta >= 0.6") == "1/2"
    assert "theta >= 1/2" in slack_rep.repaired_constraints
    assert slack_rep.witness is not None
    assert slack_rep.witness["theta"] == pytest.approx(0.5, abs=1e-9)

    regime_rep = by_kind["regime_upgrade"]
    assert regime_rep.verified_feasible is True
    # Zhang_Polymath8a_smooth only reaches 157/300 ~ 0.5233, so minimal regime is Elliott_Halberstam.
    assert regime_rep.target_regime == "Elliott_Halberstam"


def test_unsat_core_repairer_bilinear_dispersion_upgrade_bfi() -> None:
    repairer = UnsatCoreRepairer()
    claim = ProofStepClaim(
        name="infeasible_bv_bilinear_055",
        regime="unconditional_BV",
        variables=["theta", "alpha", "beta"],
        constraints=[
            "alpha + beta == 1",
            "alpha >= 1/4",
            "theta >= 0.55",
        ],
        uses_parity_breaking_input=True,
    )

    report = repairer.repair_proof_step(claim)
    by_kind = {r.repair_kind: r for r in report.repairs}
    assert "dispersion_upgrade" in by_kind
    disp_rep = by_kind["dispersion_upgrade"]
    assert disp_rep.verified_feasible is True
    # 0.55 <= 4/7 ~ 0.5714, so BFI_bilinear satisfies the bilinear constraints without relaxing theta.
    assert disp_rep.target_regime == "BFI_bilinear"


def test_unsat_core_repairer_picks_minimal_stronger_regime_zhang_smooth() -> None:
    repairer = UnsatCoreRepairer()
    claim = ProofStepClaim(
        name="infeasible_bv_theta_051",
        regime="unconditional_BV",
        variables=["theta"],
        constraints=["theta >= 0.51"],
    )

    report = repairer.repair_proof_step(claim)
    by_kind = {r.repair_kind: r for r in report.repairs}
    assert "regime_upgrade" in by_kind
    # 0.51 <= 157/300 = 0.52333..., so minimal upgrade is Zhang_Polymath8a_smooth, not EH.
    assert by_kind["regime_upgrade"].target_regime == "Zhang_Polymath8a_smooth"


def test_unsat_core_repairer_sieve_dimensional_lift() -> None:
    repairer = UnsatCoreRepairer()
    claim = ProofStepClaim(
        name="small_k5_bv",
        regime="unconditional_BV",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=5,
        target_primes_m=2,
        claimed_M_k=2.06,
    )

    report = repairer.repair_proof_step(claim)
    assert report.core_analysis.feasible is False
    assert len(report.core_analysis.minimal_unsat_core) >= 2
    assert "theta <= 1/2" in report.core_analysis.conflicting_regime_axioms
    assert any("theta * M_k > 2" in s for s in report.core_analysis.conflicting_sieve_constraints)

    by_kind = {r.repair_kind: r for r in report.repairs}
    assert "dimensional_lift" in by_kind
    assert by_kind["dimensional_lift"].target_regime == "unconditional_BV"
    assert by_kind["dimensional_lift"].proposed_claim_patch["sieve_k"] == 105
    assert by_kind["dimensional_lift"].verified_feasible is True

    assert "regime_upgrade" in by_kind
    assert by_kind["regime_upgrade"].target_regime == "Elliott_Halberstam"


def test_unsat_core_repairer_feasible_claim_returns_empty_core() -> None:
    repairer = UnsatCoreRepairer()
    claim = ProofStepClaim(
        name="already_ok",
        regime="unconditional_BV",
        variables=["theta"],
        constraints=["theta <= 0.5", "theta >= 0.25"],
    )
    report = repairer.repair_proof_step(claim)
    assert report.core_analysis.feasible is True
    assert report.core_analysis.minimal_unsat_core == []
    assert report.repairs == []


# ---------------------------------------------------------------------------
# 2. UnsatCoreRepairer on DispersionClaim
# ---------------------------------------------------------------------------


def test_unsat_core_repairer_dispersion_bfi_bilinear_repairs_to_4_over_7() -> None:
    repairer = UnsatCoreRepairer()
    claim = DispersionClaim(
        name="bfi_too_strong",
        regime="BFI_bilinear",
        variables=["theta", "alpha", "beta"],
        constraints=["theta >= 0.6"],
    )

    report = repairer.repair_dispersion(claim)
    core = report.core_analysis

    assert core.feasible is False
    assert core.claim_kind == "dispersion"
    assert "theta >= 0.6" in core.conflicting_user_constraints
    assert "3*theta + alpha <= 2" in core.conflicting_regime_axioms
    assert "4*theta - alpha <= 2" in core.conflicting_regime_axioms
    # Exact minimal core has just these 3 constraints.
    assert len(core.minimal_unsat_core) == 3

    by_kind = {r.repair_kind: r for r in report.repairs}
    assert "slack_relaxation" in by_kind
    slack_rep = by_kind["slack_relaxation"]
    assert slack_rep.verified_feasible is True
    # 3/5 - 4/7 = 1/35
    assert slack_rep.exact_slack == "1/35"
    assert slack_rep.slack == pytest.approx(1.0 / 35.0, abs=1e-9)
    assert slack_rep.repaired_bounds.get("theta >= 0.6") == "4/7"
    assert "theta >= 4/7" in slack_rep.repaired_constraints
    assert slack_rep.witness is not None
    assert slack_rep.witness["theta"] == pytest.approx(4.0 / 7.0, abs=1e-9)

    assert "dispersion_upgrade" in by_kind
    disp_up = by_kind["dispersion_upgrade"]
    assert disp_up.target_regime == "Maynard_trilinear_AP"
    assert disp_up.verified_feasible is True


# ---------------------------------------------------------------------------
# 3. AdversarialRepairer (Parity 1 +/- lambda, Pretentious chi_q, Archimedean)
# ---------------------------------------------------------------------------


def test_adversarial_repairer_detects_selberg_parity_failure_live() -> None:
    oracle = AdversarialOracle(max_n=15_000)
    parity_res = oracle.evaluate_weight(h_tuple=(0, 2), x=14_000)
    assert parity_res.parity_blind is True

    repairer = AdversarialRepairer()
    diag = repairer.diagnose_parity_result(parity_res, goal="twin primes chen switching")

    assert diag.failing_model in ("parity_liouville_plus", "parity_liouville_minus")
    assert diag.severity == "blocked"
    repair_kinds = [r.repair_kind for r in diag.repairs]
    assert "vaughan_type_ii_bilinear" in repair_kinds
    assert "chen_switching" in repair_kinds
    assert "polymath8b_enlarged_support" in repair_kinds
    assert "dimensional_lift" in repair_kinds
    assert all(r.verified_feasible for r in diag.repairs)
    # Goal mentions "chen", so chen_switching should be ranked first.
    assert diag.repairs[0].repair_kind == "chen_switching"


def test_adversarial_repairer_bilinear_oracle_integration() -> None:
    evaluator = BilinearOracleEvaluator(max_n=12_000)
    res = evaluator.evaluate(
        spec=WeightSpec(kind="selberg", params={"level_R": 10}, name="pure_selberg"),
        h_tuple=(0, 2),
        x=11_000,
    )
    repairer = AdversarialRepairer()
    diag = repairer.diagnose_bilinear_result(res, goal="vaughan bilinear decomposition")
    assert diag.failing_model in ("parity_liouville_plus", "parity_liouville_minus")
    assert diag.repairs[0].repair_kind == "vaughan_type_ii_bilinear"
    assert diag.repairs[0].verified_feasible is True


def test_adversarial_repairer_all_four_model_classifications() -> None:
    repairer = AdversarialRepairer()

    def _make_parity_result(
        even_to_odd: float, parity_blind: bool, pret_ratio: float
    ) -> ParityCheckResult:
        return ParityCheckResult(
            h_tuple=[0, 2],
            x=10_000,
            z_rough=10,
            weight_name="synthetic_test_weight",
            weighted_linear_primes=0.1,
            weighted_linear_parity_even=0.1,
            weighted_linear_parity_odd=0.1,
            raw_even_to_odd_ratio=even_to_odd,
            baseline_even_to_odd_ratio=1.0,
            even_to_odd_ratio=even_to_odd,
            parity_blind=parity_blind,
            pretentious_chi_ratio=pret_ratio,
            diagnostics=["synthetic diagnostic"],
        )

    # 1. parity_liouville_plus (even/odd >= 1.0)
    d_plus = repairer.diagnose_parity_result(_make_parity_result(1.04, True, 0.5))
    assert d_plus.failing_model == "parity_liouville_plus"
    assert len(d_plus.repairs) >= 3

    # 2. parity_liouville_minus (even/odd < 1.0, parity-blind)
    d_minus = repairer.diagnose_parity_result(_make_parity_result(0.95, True, 0.5))
    assert d_minus.failing_model == "parity_liouville_minus"
    assert len(d_minus.repairs) >= 3

    # 3. pretentious_siegel_character (not parity-blind, skewed chi_q survival)
    d_pret = repairer.diagnose_parity_result(_make_parity_result(0.2, False, 0.92))
    assert d_pret.failing_model == "pretentious_siegel_character"
    assert d_pret.repairs[0].repair_kind == "pretentious_siegel_dichotomy"
    assert d_pret.repairs[0].verified_feasible is True

    # 4. archimedean_twist
    d_arch = repairer.diagnose_archimedean_twist(twist_correlation=0.72, frequency_t=2.5)
    assert d_arch.failing_model == "archimedean_twist"
    assert d_arch.repairs[0].repair_kind == "archimedean_twist_exclusion"
    assert d_arch.repairs[0].verified_feasible is True


# ---------------------------------------------------------------------------
# 4. CEGISTrackBBackend plugged into ObstructionDrivenProofLoop
# ---------------------------------------------------------------------------


def test_cegis_backend_twin_primes_parity_convergence(tmp_path: Path) -> None:
    harness = HL1Harness(
        ledger_path=tmp_path / "obstructions.jsonl",
        witnesses_path=tmp_path / "witnesses.jsonl",
    )
    backend = CEGISTrackBBackend(oracle_max_n=8_000)
    loop = ObstructionDrivenProofLoop(harness=harness, backend=backend, allow_conditional=True)

    result = loop.run(goal="Prove Twin Primes (k=2, gap 2)", max_rounds=4)
    backend.record_final_outcome(result.final_status)

    assert result.accepted is True
    assert result.accepted_conditional is True
    assert result.final_status == "ACCEPTED_CONDITIONAL"
    assert result.rounds_executed == 2
    assert len(backend.cegis_trace) == 1

    step = backend.cegis_trace[0]
    assert step.verdict_status == "REJECTED_PARITY"
    assert len(step.unsat_core) >= 2
    assert step.adversarial_model in ("parity_liouville_plus", "parity_liouville_minus")
    assert step.selected_repair is not None
    assert step.selected_repair["repair_kind"] == "polymath8b_enlarged_support"
    assert step.verification_outcome == "ACCEPTED_CONDITIONAL"

    # Verify JSON serialization and Markdown rendering.
    trace_dict = backend.to_dict()
    assert json.loads(json.dumps(trace_dict))["total_steps"] == 1
    md = backend.render_markdown()
    assert "# CEGIS Synthesis Trace" in md
    assert "Z3 Minimal UNSAT Core" in md
    assert "Adversarial Counterexample" in md


def test_cegis_backend_unconditional_bv_convergence(tmp_path: Path) -> None:
    harness = HL1Harness(
        ledger_path=tmp_path / "obstructions.jsonl",
        witnesses_path=tmp_path / "witnesses.jsonl",
    )
    backend = CEGISTrackBBackend(oracle_max_n=8_000)
    loop = ObstructionDrivenProofLoop(harness=harness, backend=backend, allow_conditional=False)

    result = loop.run(goal="Prove unconditional bounded prime gaps under BV", max_rounds=4)
    backend.record_final_outcome(result.final_status)

    assert result.accepted is True
    assert result.accepted_conditional is False
    assert result.final_status == "ACCEPTED"
    assert result.rounds_executed == 2
    assert result.final_claim is not None
    assert result.final_claim["regime"] == "unconditional_BV"
    assert result.final_claim["sieve_k"] == 105

    assert len(backend.cegis_trace) == 1
    assert backend.cegis_trace[0].verdict_status == "REJECTED_EXPONENT"
    assert len(backend.cegis_trace[0].unsat_core) >= 2
    assert backend.cegis_trace[0].selected_repair["repair_kind"] == "dimensional_lift"


def test_cegis_backend_infeasible_bilinear_slack_repair_convergence(tmp_path: Path) -> None:
    harness = HL1Harness(
        ledger_path=tmp_path / "obstructions.jsonl",
        witnesses_path=tmp_path / "witnesses.jsonl",
    )
    initial = ProofStepClaim(
        name="custom_infeasible_bilinear",
        regime="unconditional_BV",
        variables=["theta", "alpha", "beta"],
        constraints=["alpha + beta == 1", "alpha >= 1/3", "theta >= 0.6"],
        uses_parity_breaking_input=True,
    )
    backend = CEGISTrackBBackend(initial_claim=initial, oracle_max_n=8_000)
    loop = ObstructionDrivenProofLoop(harness=harness, backend=backend, allow_conditional=False)

    result = loop.run(goal="Prove unconditional bilinear Type II bound", max_rounds=4)
    backend.record_final_outcome(result.final_status)

    assert result.accepted is True
    assert result.final_status == "ACCEPTED"
    assert result.rounds_executed == 2
    assert result.final_claim is not None
    assert "theta >= 1/2" in result.final_claim["constraints"]

    step = backend.cegis_trace[0]
    assert step.verdict_status == "REJECTED_EXPONENT"
    assert "[axiom] theta <= 1/2" in step.unsat_core
    assert "[claim] theta >= 0.6" in step.unsat_core
    assert step.selected_repair["repair_kind"] == "slack_relaxation"
    assert step.selected_repair["exact_slack"] == "1/10"


def test_cegis_backend_recovers_from_static_rejection(tmp_path: Path) -> None:
    harness = HL1Harness(
        ledger_path=tmp_path / "obstructions.jsonl",
        witnesses_path=tmp_path / "witnesses.jsonl",
    )
    bad_static = ProofStepClaim(
        name="handwaved_parity_break",
        regime="unconditional_BV",
        variables=["theta"],
        constraints=["theta <= 0.5"],
        uses_parity_breaking_input=True,  # Missing coupled alpha/beta!
    )
    backend = CEGISTrackBBackend(initial_claim=bad_static, oracle_max_n=8_000)
    loop = ObstructionDrivenProofLoop(harness=harness, backend=backend, allow_conditional=False)

    result = loop.run(goal="Fix unjustified parity-breaking claim", max_rounds=4)

    assert result.accepted is True
    assert result.final_status == "ACCEPTED"
    assert result.rounds_executed == 2
    assert backend.cegis_trace[0].verdict_status == "REJECTED_STATIC"
    assert backend.cegis_trace[0].selected_repair["repair_kind"] == "structural_bilinear_completion"
