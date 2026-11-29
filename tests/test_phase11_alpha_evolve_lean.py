"""Tests for Phase 11 Workstream 5: Live AlphaEvolve Orchestrator + Core Lean 4 Layer-Cake Theorem."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import pytest

from hl1_harness.alpha_evolve_lean import (
    AlphaEvolveOrchestrator,
    AlphaEvolveProposal,
    AlphaEvolveReport,
    BuiltInAlphaEvolveBackend,
    CallableProposalBackend,
    ObstructionFeedback,
    ProposalBackend,
    export_layer_cake_theorem_lean,
)
from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.functional_sieve_evolver import FunctionalSieveProgram
from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)


def _assert_core_lean_hygiene(cert: LeanCertificate) -> None:
    """Assert generated Lean 4 code is standalone, Core-only, and sorry-free."""
    src = cert.lean_source
    assert "import Mathlib" not in src
    assert "sorry" not in src
    assert "namespace HL1" in src
    assert "end HL1" in src
    assert "theorem " in src
    d = cert.to_dict()
    assert json.loads(json.dumps(d))["theorem_name"] == cert.theorem_name


# ---------------------------------------------------------------------------
# 1. Core Lean 4 Layer-Cake Monotonicity & Summation-by-Parts Formalization
# ---------------------------------------------------------------------------


def test_export_layer_cake_theorem_lean_universal_proofs() -> None:
    cert = export_layer_cake_theorem_lean()
    _assert_core_lean_hygiene(cert)

    assert cert.certificate_type == "layer_cake_sbp"
    assert cert.theorem_name == "summation_by_parts_eq"
    src = cert.lean_source

    # Recursive definitions over arbitrary List Int
    assert "def diffSumAux (g_prev : Int) : List Int → List Int → Int" in src
    assert "def diffSum (gs qs : List Int) : Int :=" in src
    assert "def sbpSum : List Int → List Int → Int" in src
    assert "def AllNonneg : List Int → Prop" in src
    assert "def NonIncreasing : List Int → Prop" in src

    # Universal inductive theorems (not just finite decide checks)
    assert "theorem diffSumAux_eq (g_prev g q : Int) (gs qs : List Int) :" in src
    assert "theorem summation_by_parts_eq (gs qs : List Int) :" in src
    assert "theorem sbp_nonneg (gs qs : List Int)" in src
    assert "theorem diffSum_nonneg (gs qs : List Int)" in src
    assert "induction gs generalizing" in src
    assert "Int.sub_mul" in src
    assert "Int.mul_sub" in src
    assert "Int.mul_nonneg" in src
    assert "omega" in src

    # Concrete finite sanity check theorem at bottom
    assert "theorem layer_cake_concrete_sanity :" in src
    assert "decide" in src
    assert cert.metadata["sample_sbp_sum"] == 1474100


def test_export_layer_cake_theorem_lean_custom_sample_and_validation() -> None:
    cert = export_layer_cake_theorem_lean(
        sample_g=[10, 40, 90],
        sample_q=[100, 60, 25],
        metadata={"origin": "unit_test"},
    )
    _assert_core_lean_hygiene(cert)
    # 10*(100-60) + 40*(60-25) + 90*25 = 400 + 1400 + 2250 = 4050
    assert cert.metadata["sample_sbp_sum"] == 4050
    assert cert.metadata["origin"] == "unit_test"
    assert "sbpSum sample_G_sq sample_q_mono = 4050" in cert.lean_source

    with pytest.raises(ValueError, match="non-empty"):
        export_layer_cake_theorem_lean(sample_g=[], sample_q=[])
    with pytest.raises(ValueError, match="equal length"):
        export_layer_cake_theorem_lean(sample_g=[1, 2], sample_q=[3])
    with pytest.raises(ValueError, match="non-negative"):
        export_layer_cake_theorem_lean(sample_g=[-1, 2], sample_q=[3, 1])
    with pytest.raises(ValueError, match="non-increasing"):
        export_layer_cake_theorem_lean(sample_g=[1, 2], sample_q=[1, 5])


def test_layer_cake_theorem_lean_verification_if_installed(tmp_path: Path) -> None:
    cert = export_layer_cake_theorem_lean()
    out_file = tmp_path / "layer_cake_sbp.lean"
    verified = verify_lean_certificate(cert, output_path=out_file)
    assert out_file.exists()

    if check_lean_installed() is not None:
        assert verified.verified_by_lean is True, f"Lean 4 failed:\n{verified.lean_stdout}"
    else:
        assert verified.verified_by_lean is None


# ---------------------------------------------------------------------------
# 2. AlphaEvolve Closed-Loop Orchestrator (Built-in Backend)
# ---------------------------------------------------------------------------


def test_alpha_evolve_orchestrator_builtin_end_to_end(tmp_path: Path) -> None:
    backend = BuiltInAlphaEvolveBackend(
        seed=42,
        candidates_per_round=3,
        max_atoms=3,
        proxy_layers=16,
        proxy_quad_nodes=64,
    )
    assert isinstance(backend, ProposalBackend)

    orch = AlphaEvolveOrchestrator(
        backend=backend,
        verify_lean=True,
        lean_output_dir=tmp_path,
    )
    report = orch.run(
        k=105,
        theta=0.5,
        m=2,
        rounds=2,
        n_layers=16,
        n_subintervals=32,
        dps=25,
    )

    assert isinstance(report, AlphaEvolveReport)
    assert len(report.rounds) == 2
    assert all(r.audit_passed for r in report.rounds)
    assert report.best_certified_M_k > 3.0
    assert report.best_program is not None
    assert report.best_cert is not None

    # Must emit both universal Layer-Cake theorem and certified threshold theorem.
    cert_types = {c.certificate_type for c in report.lean_certificates}
    assert "layer_cake_sbp" in cert_types
    assert "sieve_threshold" in cert_types
    for cert in report.lean_certificates:
        _assert_core_lean_hygiene(cert)
        if check_lean_installed() is not None:
            assert cert.verified_by_lean is True, f"Lean 4 failed for {cert.theorem_name}:\n{cert.lean_stdout}"

    # Verify files were written to lean_output_dir.
    assert (tmp_path / "layer_cake_sbp.lean").exists()

    # Clean JSON serialization and Markdown rendering.
    payload = report.to_dict()
    roundtrip = json.loads(json.dumps(payload))
    assert roundtrip["k"] == 105
    assert roundtrip["best_certified_M_k"] == pytest.approx(report.best_certified_M_k)
    assert len(roundtrip["lean_certificates"]) == len(report.lean_certificates)

    md = report.render_markdown()
    assert "# AlphaEvolve Closed-Loop + Core Lean 4 Report" in md
    assert "summation_by_parts_eq" in md
    assert "| Round | Program | Structure | Audit | Certified `M_k` | Above Threshold |" in md


# ---------------------------------------------------------------------------
# 3. AlphaEvolve Orchestrator with Custom ProposalBackend (Rejection & Recovery)
# ---------------------------------------------------------------------------


def test_alpha_evolve_custom_backend_rejects_and_recovers() -> None:
    """Custom callable backend intentionally triggers parity, static, and exponent
    rejections, receives structured obstruction feedback, then recovers and certifies.
    """
    seen_feedback_counts: list[int] = []

    def custom_propose(
        round_index: int,
        k: int,
        theta: float,
        m: int,
        best_program: FunctionalSieveProgram | None,
        best_certified_M_k: float,
        feedback_history: Sequence[ObstructionFeedback],
    ) -> AlphaEvolveProposal:
        seen_feedback_counts.append(len(feedback_history))
        prog = FunctionalSieveProgram.from_single_pole(
            A=Fraction(450),
            B=Fraction(10),
            beta=Fraction(1),
            T=Fraction(1, 7),
            program_id=f"custom_r{round_index}",
        )

        if round_index == 0:
            # Parity-violating claim: k=2, m=2, M_2 = 2.5 without parity-breaking input.
            claim = ProofStepClaim(
                name="bad_parity_claim",
                regime="Elliott_Halberstam",
                variables=["theta", "M_k"],
                constraints=["theta == 1"],
                sieve_k=2,
                target_primes_m=2,
                claimed_M_k=2.5,
                uses_parity_breaking_input=False,
                notes="Intentionally parity-violating twin prime sieve claim.",
            )
            return AlphaEvolveProposal(program=prog, claim=claim, source="custom_llm")

        if round_index == 1:
            # Unjustified static parity-breaking claim (no bilinear pair).
            claim = ProofStepClaim(
                name="bad_static_parity_claim",
                regime="unconditional_BV",
                variables=["theta"],
                constraints=[],
                uses_parity_breaking_input=True,
                notes="Missing bilinear decomposition.",
            )
            return AlphaEvolveProposal(program=prog, claim=claim, source="custom_llm")

        if round_index == 2:
            # Exponent-infeasible claim under unconditional_BV (theta >= 3/5 contradicts theta <= 1/2).
            claim = ProofStepClaim(
                name="bad_exponent_claim",
                regime="unconditional_BV",
                variables=["theta"],
                constraints=["theta >= 3/5"],
                notes="Violates Bombieri-Vinogradov theta <= 1/2.",
            )
            return AlphaEvolveProposal(program=prog, claim=claim, source="custom_llm")

        # Round 3: Recover cleanly using prior obstruction feedback.
        assert len(feedback_history) == 3
        claim = ProofStepClaim(
            name="recovered_bv_claim",
            regime="unconditional_BV",
            variables=["theta", "M_k"],
            constraints=["theta == 1/2"],
            sieve_k=k,
            target_primes_m=m,
            claimed_M_k=4.01,
            uses_parity_breaking_input=False,
            notes="Recovered feasible claim after avoiding parity/static/exponent obstructions.",
        )
        return AlphaEvolveProposal(program=prog, claim=claim, source="custom_llm")

    backend = CallableProposalBackend(custom_propose)
    assert isinstance(backend, ProposalBackend)

    orch = AlphaEvolveOrchestrator(backend=backend, verify_lean=True)
    report = orch.run(
        k=105,
        theta=0.5,
        m=2,
        rounds=4,
        n_layers=16,
        n_subintervals=32,
        dps=25,
    )

    # Confirm feedback accumulated monotonically across rounds.
    assert seen_feedback_counts == [0, 1, 2, 3]

    # Rounds 0, 1, 2 rejected immediately before mpmath.iv certification.
    assert report.rounds[0].audit_status == "REJECTED_PARITY"
    assert report.rounds[0].certified_M_k is None
    assert report.rounds[1].audit_status == "REJECTED_STATIC"
    assert report.rounds[1].certified_M_k is None
    assert report.rounds[2].audit_status == "REJECTED_EXPONENT"
    assert report.rounds[2].certified_M_k is None
    assert report.rounds[2].obstruction is not None
    assert len(report.rounds[2].obstruction.unsat_core) >= 1

    # Round 3 recovered, passed audit, and certified via mpmath.iv.
    assert report.rounds[3].audit_passed is True
    assert report.rounds[3].audit_status == "ACCEPTED"
    assert report.rounds[3].certified_M_k is not None
    assert report.rounds[3].certified_M_k > 2.5
    assert report.best_certified_M_k == pytest.approx(report.rounds[3].certified_M_k)

    # All 3 obstructions recorded and rendered in Markdown.
    assert len(report.obstructions_avoided) == 3
    categories = [o.obstruction_category for o in report.obstructions_avoided]
    assert categories == [
        "parity_barrier",
        "unjustified_parity_breaking",
        "exponent_infeasible",
    ]

    md = report.render_markdown()
    assert "Obstructions Avoided" in md
    assert "REJECTED_PARITY" in md
    assert "REJECTED_EXPONENT" in md

    # Both Core Lean 4 certificates emitted and clean.
    assert len(report.lean_certificates) == 2
    for cert in report.lean_certificates:
        _assert_core_lean_hygiene(cert)
        if check_lean_installed() is not None:
            assert cert.verified_by_lean is True, f"Lean 4 failed:\n{cert.lean_stdout}"
