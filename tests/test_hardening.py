"""Adversarial soundness & CLI regression tests verifying every exploit caught in the audit is blocked."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hl1_harness import (
    BilinearIdentitySearcher,
    DecompositionRegion,
    DichotomyChecker,
    DichotomyClaim,
    HL1Harness,
    HarmanDecompositionSpec,
    HarmanSieveEvaluator,
    HostileReferee,
    ProofStepClaim,
    WitnessEnforcedReferee,
    WitnessRegistry,
    export_dichotomy_lean,
)


def test_witness_referee_blocks_null_claimed_M_k_bypass(tmp_path: Path) -> None:
    harness = HL1Harness(ledger_path=tmp_path / "obs.jsonl", witnesses_path=tmp_path / "wit.jsonl")
    referee = WitnessEnforcedReferee(harness=harness, witnesses_path=tmp_path / "wit.jsonl")
    claim = ProofStepClaim(
        name="bypass_null_mk",
        regime="unconditional_BV",
        sieve_k=50,
        target_primes_m=2,
        claimed_M_k=None,
    )
    verdict = referee.review(claim)
    assert verdict.status == "REJECTED_UNVERIFIED_WITNESS"
    assert verdict.kernel_result is None


def test_witness_referee_blocks_forged_sha256_witness(tmp_path: Path) -> None:
    wit_path = tmp_path / "wit.jsonl"
    wit_path.write_text(
        json.dumps({"witness_id": "forged", "k": 50, "M_k_float": 4.5, "sha256": "INVALID"}) + "\n",
        encoding="utf-8",
    )
    harness = HL1Harness(ledger_path=tmp_path / "obs.jsonl", witnesses_path=wit_path)
    referee = WitnessEnforcedReferee(harness=harness, witnesses_path=wit_path)
    claim = ProofStepClaim(
        name="forged_sha_claim",
        regime="unconditional_BV",
        sieve_k=50,
        target_primes_m=2,
        claimed_M_k=4.1,
    )
    verdict = referee.review(claim)
    assert verdict.status == "REJECTED_UNVERIFIED_WITNESS"
    assert verdict.kernel_result is None


def test_witness_referee_blocks_geh_polymath8b_witness_under_plain_eh(tmp_path: Path) -> None:
    wit_path = tmp_path / "wit.jsonl"
    reg = WitnessRegistry(wit_path)
    reg.record(
        k=3,
        ansatz_type="polymath8b",
        M_k_exact="2348/1000",
        M_k_float=2.348,
        regime="Generalized_EH",
        basis_labels=["m_[]"],
        coefficients_exact=["1"],
    )
    harness = HL1Harness(ledger_path=tmp_path / "obs.jsonl", witnesses_path=wit_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=wit_path,
        auto_certify_small_k=True,
    )
    claim = ProofStepClaim(
        name="regime_leak_eh",
        regime="Elliott_Halberstam",
        sieve_k=3,
        target_primes_m=2,
        claimed_M_k=2.34,
    )
    verdict = referee.review(claim)
    assert verdict.status == "REJECTED_UNVERIFIED_WITNESS"


def test_hostile_referee_blocks_dummy_parity_breaking_claim(tmp_path: Path) -> None:
    harness = HL1Harness(ledger_path=tmp_path / "obs.jsonl")
    referee = HostileReferee(harness=harness)
    claim = ProofStepClaim(
        name="dummy_parity_flag",
        regime="unconditional_BV",
        variables=["theta", "alpha"],
        constraints=["alpha > 0"],
        uses_parity_breaking_input=True,
    )
    verdict = referee.review(claim)
    assert verdict.status == "REJECTED_STATIC"


def test_harman_blocks_type_i_positive_cheat_and_empty_chen_and_overlap() -> None:
    ev = HarmanSieveEvaluator()

    # 1. type_i with sign=+1 and weight_factor=100 must be illegal.
    cheat_spec = HarmanDecompositionSpec(
        name="type_i_cheat",
        target="twin_primes",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.0,
        type_ii_max=0.0,
        regions=[
            DecompositionRegion("loss", "semiprime_loss", 1, {"a1_min": 0.1, "a1_max": 0.5}, sign=-1, weight_factor=2.0),
            DecompositionRegion("fake_gain", "type_i", 1, {"a1_min": 0.1, "a1_max": 0.5}, sign=1, weight_factor=100.0),
        ],
    )
    res_cheat = ev.evaluate(cheat_spec)
    assert res_cheat.legal is False
    assert any("ILLEGAL POSITIVE REGION" in v for v in res_cheat.violations)

    # 2. Empty chen_P2 regions must fail coverage check.
    empty_chen = HarmanDecompositionSpec(
        name="empty_chen",
        target="chen_P2",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.1,
        type_ii_max=0.3333,
        regions=[],
    )
    res_chen = ev.evaluate(empty_chen)
    assert res_chen.legal is False
    assert any("CHEN COVERAGE VIOLATION" in v for v in res_chen.violations)

    # 3. Overlapping role_reversal_gain regions or weight_factor > 1.0 must fail.
    overlap_spec = HarmanDecompositionSpec(
        name="overlap_gain",
        target="twin_primes",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.2,
        type_ii_max=0.4,
        regions=[
            DecompositionRegion("loss", "semiprime_loss", 1, {"a1_min": 0.1, "a1_max": 0.5}, sign=-1, weight_factor=2.0),
            DecompositionRegion("g1", "role_reversal_gain", 1, {"a1_min": 0.2, "a1_max": 0.35}, sign=1, weight_factor=1.5),
            DecompositionRegion("g2", "role_reversal_gain", 1, {"a1_min": 0.30, "a1_max": 0.4}, sign=1, weight_factor=0.5),
        ],
    )
    res_ov = ev.evaluate(overlap_spec)
    assert res_ov.legal is False
    assert any("ILLEGAL GAIN WEIGHT" in v for v in res_ov.violations)
    assert any("OVERLAPPING ROLE-REVERSAL GAINS" in v for v in res_ov.violations)


def test_dichotomy_blocks_renamed_siegel_exp_bypass() -> None:
    checker = DichotomyChecker()
    renamed = DichotomyClaim(
        name="renamed_siegel_bypass",
        variables=["A", "theta_nonpret"],
        domain_constraints=["A >= 0", "theta_nonpret >= 0.5", "theta_nonpret <= 1"],
        case_a_hypotheses=["A >= 1"],
        case_a_conclusions=["A >= 1"],
        case_b_hypotheses=["A < 1"],
        case_b_conclusions=["theta_nonpret > 0.5"],
    )
    res = checker.check(renamed, enforce_heath_brown_threshold=True)
    assert res.case_a_sound is False
    assert res.dichotomy_valid is False


def test_bilinear_identity_searcher_enforces_universal_bfi_endpoints() -> None:
    searcher = BilinearIdentitySearcher()
    # At U=0.15, V=0.20 (interval [0.15, 0.80]), universal BFI constraints force 3*theta + 0.80 <= 2 => theta <= 0.4 < 0.5 -> UNSAT!
    claim = searcher.build_claim(K=3, U_exp=0.15, V_exp=0.20, regime="BFI_bilinear")
    res = searcher.checker.check(claim)
    assert res.feasible is False


def test_lean_export_uses_prop_neq_and_parameterized_heath_brown() -> None:
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="neq_and_custom_hb",
        variables=["siegel_exp"],
        domain_constraints=["siegel_exp >= 0", "siegel_exp != 2"],
        case_a_hypotheses=["siegel_exp >= 4"],
        case_a_conclusions=["siegel_exp >= 4"],
        case_b_hypotheses=["siegel_exp < 4"],
        case_b_conclusions=["siegel_exp < 4"],
    )
    res = checker.check(claim, enforce_heath_brown_threshold=True, heath_brown_min_exp=4.0)
    cert = export_dichotomy_lean(claim, res, heath_brown_min_exp=4.0)
    assert "!=" not in cert.lean_source
    assert "≠" in cert.lean_source
    assert ">= 4)" in cert.lean_source


def test_cli_evolve_harman_mollifier_and_isolated_campaign(tmp_path: Path) -> None:
    out_dir = tmp_path / "camp_out"
    for cmd in [
        [sys.executable, "-m", "hl1_harness.cli", "evolve-harman", "--target", "chen_P2", "--generations", "2"],
        [sys.executable, "-m", "hl1_harness.cli", "evolve-mollifier", "--x", "1024", "--generations", "2"],
        [
            sys.executable,
            "-m",
            "hl1_harness.cli",
            "campaign",
            "--goal",
            "twin primes",
            "--routes",
            "harman",
            "dichotomy",
            "--output-dir",
            str(out_dir),
        ],
    ]:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Command {cmd} failed: {proc.stderr}"
        data = json.loads(proc.stdout)
        assert isinstance(data, dict)

    assert (out_dir / "obstructions.jsonl").exists()
    assert (out_dir / "campaign_graph.json").exists()
    assert (out_dir / "campaign_report.json").exists()
