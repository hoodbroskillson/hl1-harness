"""Tests for Phase 3 Workstream 4: WitnessEnforcedReferee, TrackBStepper, and ExternalCommandBackend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.harness import HL1Harness
from hl1_harness.track_b import ObstructionDrivenProofLoop, RefereeVerdict, ReframingProposal
from hl1_harness.track_b_live import (
    PROOF_STEP_CLAIM_SCHEMA,
    ExternalBackendError,
    ExternalCommandBackend,
    TrackBStepper,
    WitnessEnforcedReferee,
    format_decomposer_prompt,
    format_reframer_prompt,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# 1. WitnessEnforcedReferee Tests
# ---------------------------------------------------------------------------


def test_witness_referee_rejects_unbacked_claimed_M_k_and_skips_z3(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "witnesses.jsonl"
    # Witness only certifies k=3 up to 2.01; claim asks for 2.50.
    _write_jsonl(
        witnesses_path,
        [{"witness_id": "w_k3_base", "k": 3, "M_k_float": 2.01, "ansatz_type": "polymath8b"}],
    )

    harness = HL1Harness(ledger_path=ledger_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
        auto_certify_small_k=False,
    )

    claim = ProofStepClaim(
        name="unbacked_m3_claim",
        regime="Generalized_EH",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=3,
        target_primes_m=2,
        claimed_M_k=2.50,
    )
    verdict = referee.review(claim)

    assert verdict.status == "REJECTED_UNVERIFIED_WITNESS"
    assert verdict.obstruction_category == "unverified_witness"
    assert verdict.kernel_result is None  # Refused to pass unbacked claim to Z3!
    assert verdict.minimal_obstruction is not None
    assert "UNVERIFIED WITNESS" in verdict.minimal_obstruction

    entries = harness.ledger.load_all()
    assert len(entries) == 1
    assert entries[0]["category"] == "unverified_witness"
    assert entries[0]["claim_name"] == "unbacked_m3_claim"


def test_witness_referee_accepts_witness_backed_claimed_M_k(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "witnesses.jsonl"
    _write_jsonl(
        witnesses_path,
        [{"witness_id": "w_k105_maynard", "k": 105, "M_k_float": 4.002069, "ansatz_type": "separable"}],
    )

    harness = HL1Harness(ledger_path=ledger_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
    )

    claim = ProofStepClaim(
        name="backed_k105_unconditional",
        regime="unconditional_BV",
        variables=["theta", "M_k"],
        constraints=[],
        sieve_k=105,
        target_primes_m=2,
        claimed_M_k=4.002069,
        notes="Using certified witness_id=w_k105_maynard",
    )
    verdict = referee.review(claim)

    assert verdict.status == "ACCEPTED"
    assert verdict.obstruction_category is None
    assert verdict.kernel_result is not None
    assert verdict.kernel_result["feasible"] is True
    assert verdict.certified_M_k_override == pytest.approx(4.002069)
    assert harness.ledger.load_all() == []


def test_witness_referee_verifies_explicit_witness_id_in_notes(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "witnesses.jsonl"
    _write_jsonl(
        witnesses_path,
        [{"witness_id": "w_real_k3", "k": 3, "M_k_float": 2.08, "ansatz_type": "polymath8b"}],
    )

    harness = HL1Harness(ledger_path=ledger_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
    )

    # Even though w_real_k3 would satisfy M_k >= 2.05, requesting a non-existent witness_id must fail.
    bad_id_claim = ProofStepClaim(
        name="wrong_witness_id_claim",
        regime="Generalized_EH",
        variables=["theta", "M_k"],
        sieve_k=3,
        target_primes_m=2,
        claimed_M_k=2.05,
        notes="Backed by witness_id=w_nonexistent",
    )
    verdict = referee.review(bad_id_claim)
    assert verdict.status == "REJECTED_UNVERIFIED_WITNESS"
    assert verdict.obstruction_category == "unverified_witness"
    assert verdict.kernel_result is None
    assert "w_nonexistent" in (verdict.minimal_obstruction or "")


def test_witness_referee_allows_claim_without_claimed_M_k(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "missing_witnesses.jsonl"

    harness = HL1Harness(ledger_path=ledger_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
    )

    claim = ProofStepClaim(
        name="bilinear_without_M_k",
        regime="unconditional_BV",
        variables=["theta", "alpha", "beta"],
        constraints=["alpha + beta == 1", "alpha >= 1/4", "theta <= 1/2"],
        uses_parity_breaking_input=True,
    )
    verdict = referee.review(claim)
    assert verdict.status == "ACCEPTED"
    assert verdict.kernel_result is not None


def test_witness_referee_auto_certify_small_k(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "empty_witnesses.jsonl"

    harness = HL1Harness(ledger_path=ledger_path)
    referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
        auto_certify_small_k=True,
    )

    # Polymath8b R_3 degree-2 certifies M_3 > 2.0 on the fly.
    claim = ProofStepClaim(
        name="auto_certified_k3",
        regime="Generalized_EH",
        variables=["theta", "M_k"],
        sieve_k=3,
        target_primes_m=2,
        claimed_M_k=2.01,
    )
    verdict = referee.review(claim)
    assert verdict.status == "ACCEPTED_CONDITIONAL"
    assert verdict.certified_M_k_override is not None
    assert verdict.certified_M_k_override >= 2.01


# ---------------------------------------------------------------------------
# 2. TrackBStepper Tests
# ---------------------------------------------------------------------------


def test_track_b_stepper_round_trip(tmp_path: Path) -> None:
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "witnesses.jsonl"
    _write_jsonl(
        witnesses_path,
        [
            {"witness_id": "w_r3_deg2", "k": 3, "M_k_float": 2.075, "ansatz_type": "polymath8b_R3"},
            {"witness_id": "w_k105_mt", "k": 105, "M_k_float": 4.0021, "ansatz_type": "maynard_separable"},
        ],
    )

    ctx1 = TrackBStepper.get_context(
        goal="Prove bounded prime gaps unconditionally under BV",
        ledger_path=ledger_path,
        witnesses_path=witnesses_path,
        max_obstructions=10,
    )
    # Must be strictly JSON-serializable.
    json.dumps(ctx1)
    assert ctx1["goal"] == "Prove bounded prime gaps unconditionally under BV"
    assert "unconditional_BV" in ctx1["available_regimes"]
    assert ctx1["recent_obstructions"] == []
    assert len(ctx1["available_witnesses"]) == 2
    assert ctx1["available_witnesses"][0]["witness_id"] == "w_r3_deg2"
    assert ctx1["proof_step_claim_schema"] == PROOF_STEP_CLAIM_SCHEMA

    # Step 1: submit an unbacked claim -> REJECTED_UNVERIFIED_WITNESS -> REFRAME_AND_RETRY
    step1 = TrackBStepper.submit_step(
        claim_data={
            "name": "step1_unbacked",
            "regime": "unconditional_BV",
            "variables": ["theta", "M_k"],
            "sieve_k": 5,
            "target_primes_m": 2,
            "claimed_M_k": 4.1,
        },
        ledger_path=ledger_path,
        witnesses_path=witnesses_path,
        require_witness=True,
    )
    json.dumps(step1)
    assert step1["verdict"]["status"] == "REJECTED_UNVERIFIED_WITNESS"
    assert step1["ledger_count"] == 1
    assert step1["next_action"] == "REFRAME_AND_RETRY"

    # Context now reflects the logged obstruction.
    ctx2 = TrackBStepper.get_context(
        goal="Prove bounded prime gaps unconditionally under BV",
        ledger_path=ledger_path,
        witnesses_path=witnesses_path,
        max_obstructions=10,
    )
    assert len(ctx2["recent_obstructions"]) == 1
    assert ctx2["recent_obstructions"][0]["category"] == "unverified_witness"

    # Step 2: submit witness-backed k=105 claim -> ACCEPTED -> DONE
    step2 = TrackBStepper.submit_step(
        claim_data={
            "name": "step2_backed_k105",
            "regime": "unconditional_BV",
            "variables": ["theta", "M_k"],
            "sieve_k": 105,
            "target_primes_m": 2,
            "claimed_M_k": 4.002069,
            "notes": "witness_id=w_k105_mt",
        },
        ledger_path=ledger_path,
        witnesses_path=witnesses_path,
        require_witness=True,
    )
    json.dumps(step2)
    assert step2["verdict"]["status"] == "ACCEPTED"
    assert step2["ledger_count"] == 1
    assert step2["next_action"] == "DONE"


# ---------------------------------------------------------------------------
# 3. ExternalCommandBackend & Prompt Helper Tests
# ---------------------------------------------------------------------------


def test_prompt_formatting_helpers() -> None:
    d_prompt = format_decomposer_prompt(
        goal="Bounded prime gaps",
        obstructions=[{"category": "parity_barrier", "claim_name": "c1"}],
        history=[],
        last_reframing=None,
        available_witnesses=[{"k": 3, "M_k_float": 2.07, "witness_id": "w1", "ansatz_type": "polymath8b"}],
    )
    assert "Bounded prime gaps" in d_prompt
    assert "unconditional_BV" in d_prompt
    assert "w1" in d_prompt

    r_prompt = format_reframer_prompt(
        goal="Bounded prime gaps",
        failed_claim=ProofStepClaim(name="c1", sieve_k=2, target_primes_m=2),
        verdict=RefereeVerdict(
            status="REJECTED_PARITY",
            claim_name="c1",
            static_objections=[],
            kernel_result=None,
            obstruction_category="parity_barrier",
            minimal_obstruction="M_2 < 2",
        ),
        obstructions=[],
    )
    assert "REJECTED_PARITY" in r_prompt
    assert "ReframingProposal" in r_prompt


def test_external_command_backend_subprocess_with_retries_and_loop(tmp_path: Path) -> None:
    """Real subprocess test using `sys.executable -c ...` as a mock agent with retry recovery."""
    ledger_path = tmp_path / "obstructions.jsonl"
    witnesses_path = tmp_path / "witnesses.jsonl"
    _write_jsonl(
        witnesses_path,
        [{"witness_id": "w_k105_live", "k": 105, "M_k_float": 4.0025, "ansatz_type": "separable"}],
    )

    # Mock agent script:
    # - On decomposer round 1 (no last_reframing):
    #     - attempt 0: emits malformed JSON to test retry mechanism!
    #     - attempt 1 (receives validation_error): emits an unbacked k=5 claim (gets rejected by WitnessEnforcedReferee).
    # - On reframer:
    #     - emits a valid ReframingProposal pointing to k=105 with witness_id=w_k105_live.
    # - On decomposer round 2 (has last_reframing):
    #     - emits the patched k=105 claim backed by witness_id=w_k105_live (ACCEPTED!).
    mock_agent_code = (
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "role = req['role']\n"
        "payload = req['payload']\n"
        "if role == 'decomposer':\n"
        "    if payload.get('last_reframing') is None:\n"
        "        if 'validation_error' not in payload:\n"
        "            sys.stdout.write('NOT VALID JSON {')\n"
        "            sys.exit(0)\n"
        "        out = {\n"
        "            'name': 'mock_r1_unbacked',\n"
        "            'regime': 'unconditional_BV',\n"
        "            'variables': ['theta', 'M_k'],\n"
        "            'constraints': [],\n"
        "            'sieve_k': 5,\n"
        "            'target_primes_m': 2,\n"
        "            'claimed_M_k': 4.10,\n"
        "            'uses_parity_breaking_input': False,\n"
        "            'notes': 'retry_seen=' + str(payload.get('retry_attempt')),\n"
        "        }\n"
        "        sys.stdout.write(json.dumps(out))\n"
        "    else:\n"
        "        patch = payload['last_reframing']['proposed_claim_patch']\n"
        "        sys.stdout.write(json.dumps(patch))\n"
        "elif role == 'reframer':\n"
        "    out = {\n"
        "        'source_obstruction_category': payload['verdict']['obstruction_category'] or 'unknown',\n"
        "        'diagnosis': 'Missing certified witness for k=5; switch to certified k=105 witness.',\n"
        "        'strategy_name': 'use_certified_k105_witness',\n"
        "        'domain_analogy': 'High-dimensional Maynard-Tao pigeonhole lift.',\n"
        "        'next_goal_hint': 'Submit k=105 backed by witness_id=w_k105_live.',\n"
        "        'proposed_claim_patch': {\n"
        "            'name': 'mock_r2_backed_k105',\n"
        "            'regime': 'unconditional_BV',\n"
        "            'variables': ['theta', 'M_k'],\n"
        "            'constraints': [],\n"
        "            'sieve_k': 105,\n"
        "            'target_primes_m': 2,\n"
        "            'claimed_M_k': 4.002069,\n"
        "            'uses_parity_breaking_input': False,\n"
        "            'notes': 'Backed by witness_id=w_k105_live',\n"
        "        },\n"
        "    }\n"
        "    sys.stdout.write(json.dumps(out))\n"
    )

    backend = ExternalCommandBackend(
        command=[sys.executable, "-c", mock_agent_code],
        max_retries=2,
        witnesses_path=witnesses_path,
    )

    harness = HL1Harness(ledger_path=ledger_path)
    loop = ObstructionDrivenProofLoop(harness=harness, backend=backend)
    loop.referee = WitnessEnforcedReferee(
        harness=harness,
        witnesses_path=witnesses_path,
        require_witness_for_M_k=True,
    )

    result = loop.run(goal="Prove unconditional bounded prime gaps", max_rounds=4)

    assert result.accepted is True
    assert result.accepted_conditional is False
    assert result.final_status == "ACCEPTED"
    assert result.rounds_executed == 2
    assert result.rounds[0].verdict["status"] == "REJECTED_UNVERIFIED_WITNESS"
    assert "retry_seen=1" in result.rounds[0].claim["notes"]
    assert result.rounds[0].reframing is not None
    assert result.rounds[0].reframing["strategy_name"] == "use_certified_k105_witness"
    assert result.rounds[1].verdict["status"] == "ACCEPTED"
    assert result.rounds[1].verdict["certified_M_k_override"] == pytest.approx(4.0025)


def test_external_command_backend_exhausts_retries_on_schema_error() -> None:
    bad_schema_code = "import json, sys; sys.stdin.read(); sys.stdout.write(json.dumps({'name': 'bad', 'regime': 'INVALID_REGIME'}))"
    backend = ExternalCommandBackend(
        command=[sys.executable, "-c", bad_schema_code],
        max_retries=1,
    )
    with pytest.raises(ExternalBackendError, match="Schema validation error"):
        backend.decompose(goal="test", obstructions=[], history=[], last_reframing=None)
