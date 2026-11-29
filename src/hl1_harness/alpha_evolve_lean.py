"""Phase 11 Workstream 5: Live AlphaEvolve Orchestrator + Core Lean 4 Layer-Cake Theorem.

Provides two tightly integrated components:

1. `export_layer_cake_theorem_lean`:
   Emits a standalone, zero-Mathlib, `sorry`-free Core Lean 4 (`Init`-only) file
   proving the algebraic core of Lemma 1 & Theorem 3 of `paper/main.tex`:
     - `summation_by_parts_eq`: universally quantified inductive proof over arbitrary
       `gs qs : List Int` that the telescoping difference sum
           sum_m (g_m - g_{m-1}) * q_m
       equals the cancellation-free summation-by-parts form
           g_M * q_M + sum_{m < M} g_m * (q_m - q_{m+1}).
     - `sbp_nonneg`: universally quantified inductive proof that whenever every
       g_m >= 0, every q_m >= 0, and q is non-increasing (q_m >= q_{m+1}), the
       summation-by-parts form is non-negative (`0 <= sbpSum gs qs`).
     - `diffSum_nonneg`: direct corollary (`0 <= diffSum gs qs`).
     - `layer_cake_concrete_sanity`: finite `decide` sanity check on a real
       layer-cake integer vector.

2. AlphaEvolve Closed-Loop Orchestrator:
   - `ProposalBackend` protocol + `CallableProposalBackend` adapter so an external
     frontier LLM can be plugged in with a single function.
   - `BuiltInAlphaEvolveBackend`: deterministic proposer combining
     `FunctionalSieveEvolver` structural/parametric mutations with
     `CEGISTrackBBackend` / `UnsatCoreRepairer`.
   - `AlphaEvolveOrchestrator`: closed-loop driver executing
     (1) Propose -> (2) Z3 & Adversarial Audit -> (3) Outward-rounded `mpmath.iv`
     certification -> (4) Core Lean 4 certificate emission & verification.
   - `AlphaEvolveReport`: structured summary with `to_dict()` and `render_markdown()`.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from hl1_harness.cegis_synthesizer import (
    AdversarialRepairer,
    CEGISTrackBBackend,
    UnsatCoreRepairer,
)
from hl1_harness.exponent_checker import (
    REGIME_AXIOMS,
    ExponentCheckResult,
    ExponentFeasibilityChecker,
    ProofStepClaim,
)
from hl1_harness.functional_sieve_evolver import (
    FunctionalCertResult,
    FunctionalSieveEvolver,
    FunctionalSieveProgram,
    certify_functional_program_iv,
    effective_maynard_threshold,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    _format_lean_int_list,
    _sanitize_lean_ident,
    export_sieve_threshold_lean,
    verify_lean_certificate,
)
from hl1_harness.piecewise_h2_pusher import _to_fraction
from hl1_harness.track_b import RefereeVerdict


# ---------------------------------------------------------------------------
# 1. Core Lean 4 Formalization: Layer-Cake Monotonicity & Summation-by-Parts
# ---------------------------------------------------------------------------

DEFAULT_SAMPLE_G_SQ: tuple[int, ...] = (120, 480, 1050, 1820, 2750)
DEFAULT_SAMPLE_Q_MONO: tuple[int, ...] = (980, 910, 760, 520, 210)


def _validate_layer_cake_sample(
    sample_g: Sequence[int],
    sample_q: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Validate concrete integer vectors for the finite `decide` sanity theorem."""
    gs = [int(x) for x in sample_g]
    qs = [int(x) for x in sample_q]
    if not gs or not qs:
        raise ValueError("sample_g and sample_q must be non-empty integer sequences.")
    if len(gs) != len(qs):
        raise ValueError(
            f"sample_g (len {len(gs)}) and sample_q (len {len(qs)}) must have equal length."
        )
    if any(g < 0 for g in gs):
        raise ValueError("All entries of sample_g must be non-negative.")
    if any(q < 0 for q in qs):
        raise ValueError("All entries of sample_q must be non-negative.")
    if any(qs[i] < qs[i + 1] for i in range(len(qs) - 1)):
        raise ValueError("sample_q must be non-increasing (q_m >= q_{m+1}).")
    return gs, qs


def export_layer_cake_theorem_lean(
    *,
    sample_g: Sequence[int] | None = None,
    sample_q: Sequence[int] | None = None,
    theorem_name: str = "summation_by_parts_eq",
    metadata: dict[str, Any] | None = None,
) -> LeanCertificate:
    """Emit a zero-Mathlib, `sorry`-free Core Lean 4 formalization of the Layer-Cake
    Monotonicity & Summation-by-Parts Theorem (Lemma 1 & Theorem 3 of `paper/main.tex`).

    Proves two general universally quantified theorems by structural induction over
    arbitrary `List Int` (using ONLY Core Lean 4 `Init` — `induction`, `cases`, `rw`,
    `omega`, `Int.sub_mul`, `Int.mul_sub`, `Int.zero_mul`, `Int.mul_nonneg`):
      1. `summation_by_parts_eq`: `diffSum gs qs = sbpSum gs qs`
      2. `sbp_nonneg`: `AllNonneg gs -> AllNonneg qs -> NonIncreasing qs -> 0 <= sbpSum gs qs`
    plus corollary `diffSum_nonneg` and a concrete finite `decide` sanity check.
    """
    gs_vec, qs_vec = _validate_layer_cake_sample(
        DEFAULT_SAMPLE_G_SQ if sample_g is None else sample_g,
        DEFAULT_SAMPLE_Q_MONO if sample_q is None else sample_q,
    )
    primary_thm = _sanitize_lean_ident(theorem_name, fallback="summation_by_parts_eq")

    # Compute exact reference sum in Python for metadata cross-checking.
    ref_sbp = gs_vec[-1] * qs_vec[-1] + sum(
        gs_vec[i] * (qs_vec[i] - qs_vec[i + 1]) for i in range(len(gs_vec) - 1)
    )

    lines = [
        "-- Auto-generated by hl1-harness (Phase 11: AlphaEvolve + Core Lean 4)",
        "-- Pure Core Lean 4 (`Init` only): zero Mathlib dependencies, complete proofs.",
        "-- Universal inductive formalization of the Layer-Cake Monotonicity &",
        "-- Summation-by-Parts Theorem (Lemma 1 & Theorem 3 of paper/main.tex).",
        "",
        "namespace HL1",
        "",
        "-- Telescoping difference sum: sum_{m=0}^{M-1} (g_m - g_{m-1}) * q_m",
        "-- initialized with `g_prev` (so `g_{-1} = 0` in `diffSum`).",
        "def diffSumAux (g_prev : Int) : List Int → List Int → Int",
        "  | [], _ => 0",
        "  | _, [] => 0",
        "  | g :: gs, q :: qs => (g - g_prev) * q + diffSumAux g gs qs",
        "",
        "def diffSum (gs qs : List Int) : Int :=",
        "  diffSumAux 0 gs qs",
        "",
        "-- Cancellation-free summation-by-parts form:",
        "-- g_{M-1} * q_{M-1} + sum_{m=0}^{M-2} g_m * (q_m - q_{m+1}).",
        "def sbpSum : List Int → List Int → Int",
        "  | [], _ => 0",
        "  | _, [] => 0",
        "  | [g], q :: _ => g * q",
        "  | g :: _, [q] => g * q",
        "  | g :: g' :: gs, q :: q' :: qs => g * (q - q') + sbpSum (g' :: gs) (q' :: qs)",
        "",
        "-- Pointwise non-negativity predicate on `List Int`.",
        "def AllNonneg : List Int → Prop",
        "  | [] => True",
        "  | x :: xs => 0 <= x ∧ AllNonneg xs",
        "",
        "-- Monotone non-increasing predicate (q_m >= q_{m+1}) on `List Int`.",
        "def NonIncreasing : List Int → Prop",
        "  | [] => True",
        "  | [_] => True",
        "  | x :: y :: xs => y <= x ∧ NonIncreasing (y :: xs)",
        "",
        "-- Inductive helper: shifting the telescoping baseline by `g_prev * q`.",
        "theorem diffSumAux_eq (g_prev g q : Int) (gs qs : List Int) :",
        "    diffSumAux g_prev (g :: gs) (q :: qs) + g_prev * q = sbpSum (g :: gs) (q :: qs) := by",
        "  induction gs generalizing g_prev g q qs with",
        "  | nil =>",
        "    have h_lhs : diffSumAux g_prev [g] (q :: qs) = (g - g_prev) * q + 0 := rfl",
        "    have h_rhs : sbpSum [g] (q :: qs) = g * q := rfl",
        "    rw [h_lhs, h_rhs, Int.sub_mul]",
        "    omega",
        "  | cons g' gs' ih =>",
        "    cases qs with",
        "    | nil =>",
        "      have h_lhs : diffSumAux g_prev (g :: g' :: gs') [q] = (g - g_prev) * q + 0 := rfl",
        "      have h_rhs : sbpSum (g :: g' :: gs') [q] = g * q := rfl",
        "      rw [h_lhs, h_rhs, Int.sub_mul]",
        "      omega",
        "    | cons q' qs' =>",
        "      have h_ih := ih g g' q' qs'",
        "      have h_lhs :",
        "          diffSumAux g_prev (g :: g' :: gs') (q :: q' :: qs') =",
        "            (g - g_prev) * q + diffSumAux g (g' :: gs') (q' :: qs') := rfl",
        "      have h_rhs :",
        "          sbpSum (g :: g' :: gs') (q :: q' :: qs') =",
        "            g * (q - q') + sbpSum (g' :: gs') (q' :: qs') := rfl",
        "      rw [h_lhs, h_rhs, Int.sub_mul, Int.mul_sub]",
        "      omega",
        "",
        "-- Theorem 1 (Universal Summation-by-Parts Identity):",
        "-- For arbitrary integer lists `gs` (G(u_m)^2) and `qs` (q_m),",
        "-- `diffSum gs qs = sbpSum gs qs`.",
        f"theorem {primary_thm} (gs qs : List Int) :",
        "    diffSum gs qs = sbpSum gs qs := by",
        "  cases gs with",
        "  | nil => rfl",
        "  | cons g gs' =>",
        "    cases qs with",
        "    | nil => rfl",
        "    | cons q qs' =>",
        "      have h := diffSumAux_eq 0 g q gs' qs'",
        "      rw [Int.zero_mul] at h",
        "      have hd : diffSum (g :: gs') (q :: qs') = diffSumAux 0 (g :: gs') (q :: qs') := rfl",
        "      rw [hd]",
        "      omega",
        "",
        "-- Theorem 2 (Universal Non-Negativity of Cancellation-Free Layer-Cake Sum):",
        "-- If every g_m >= 0, every q_m >= 0, and q is non-increasing (q_m >= q_{m+1}),",
        "-- then `0 <= sbpSum gs qs`.",
        "theorem sbp_nonneg (gs qs : List Int)",
        "    (hg : AllNonneg gs)",
        "    (hq : AllNonneg qs)",
        "    (hmono : NonIncreasing qs) :",
        "    0 <= sbpSum gs qs := by",
        "  induction gs generalizing qs with",
        "  | nil =>",
        "    have h0 : sbpSum [] qs = 0 := rfl",
        "    omega",
        "  | cons g gs' ih =>",
        "    cases qs with",
        "    | nil =>",
        "      have h0 : sbpSum (g :: gs') [] = 0 := rfl",
        "      omega",
        "    | cons q qs' =>",
        "      cases gs' with",
        "      | nil =>",
        "        have h1 : sbpSum [g] (q :: qs') = g * q := rfl",
        "        have hg0 : 0 <= g := hg.1",
        "        have hq0 : 0 <= q := hq.1",
        "        have hmul : 0 <= g * q := Int.mul_nonneg hg0 hq0",
        "        omega",
        "      | cons g' gs'' =>",
        "        cases qs' with",
        "        | nil =>",
        "          have h1 : sbpSum (g :: g' :: gs'') [q] = g * q := rfl",
        "          have hg0 : 0 <= g := hg.1",
        "          have hq0 : 0 <= q := hq.1",
        "          have hmul : 0 <= g * q := Int.mul_nonneg hg0 hq0",
        "          omega",
        "        | cons q' qs'' =>",
        "          have hstep :",
        "              sbpSum (g :: g' :: gs'') (q :: q' :: qs'') =",
        "                g * (q - q') + sbpSum (g' :: gs'') (q' :: qs'') := rfl",
        "          have hg0 : 0 <= g := hg.1",
        "          have hgs' : AllNonneg (g' :: gs'') := hg.2",
        "          have hqs' : AllNonneg (q' :: qs'') := hq.2",
        "          have hq_ge : q' <= q := hmono.1",
        "          have hmono' : NonIncreasing (q' :: qs'') := hmono.2",
        "          have hdiff : 0 <= q - q' := by omega",
        "          have hterm : 0 <= g * (q - q') := Int.mul_nonneg hg0 hdiff",
        "          have hrest : 0 <= sbpSum (g' :: gs'') (q' :: qs'') :=",
        "            ih (q' :: qs'') hgs' hqs' hmono'",
        "          omega",
        "",
        "-- Direct Corollary: Non-negativity of the original telescoping layer-cake sum.",
        "theorem diffSum_nonneg (gs qs : List Int)",
        "    (hg : AllNonneg gs)",
        "    (hq : AllNonneg qs)",
        "    (hmono : NonIncreasing qs) :",
        "    0 <= diffSum gs qs := by",
        f"  rw [{primary_thm}]",
        "  exact sbp_nonneg gs qs hg hq hmono",
        "",
        "-- Concrete finite `decide` sanity check on a real layer-cake vector.",
        f"def sample_G_sq : List Int := {_format_lean_int_list(gs_vec)}",
        f"def sample_q_mono : List Int := {_format_lean_int_list(qs_vec)}",
        "",
        "theorem layer_cake_concrete_sanity :",
        "    diffSum sample_G_sq sample_q_mono = sbpSum sample_G_sq sample_q_mono ∧",
        f"    sbpSum sample_G_sq sample_q_mono = {ref_sbp} ∧",
        "    0 <= sbpSum sample_G_sq sample_q_mono := by",
        "  decide",
        "",
        "end HL1",
        "",
    ]

    meta: dict[str, Any] = {
        "theorems": [
            "diffSumAux_eq",
            primary_thm,
            "sbp_nonneg",
            "diffSum_nonneg",
            "layer_cake_concrete_sanity",
        ],
        "universal_inductive_proofs": [primary_thm, "sbp_nonneg", "diffSum_nonneg"],
        "sample_G_sq": gs_vec,
        "sample_q_mono": qs_vec,
        "sample_sbp_sum": ref_sbp,
    }
    if metadata:
        meta.update(metadata)

    return LeanCertificate(
        certificate_type="layer_cake_sbp",
        theorem_name=primary_thm,
        lean_source="\n".join(lines),
        metadata=meta,
        verified_by_lean=None,
        lean_stdout="",
    )


# ---------------------------------------------------------------------------
# 2. AlphaEvolve Closed-Loop Orchestrator Data Models & Protocol
# ---------------------------------------------------------------------------


@dataclass
class AlphaEvolveProposal:
    """Candidate functional sieve program paired with a structured proof-step claim."""

    program: FunctionalSieveProgram
    claim: ProofStepClaim
    rationale: str = ""
    source: str = "builtin"

    def to_dict(self) -> dict[str, Any]:
        return {
            "program": self.program.to_dict(),
            "claim": asdict(self.claim),
            "rationale": self.rationale,
            "source": self.source,
        }


@dataclass
class ObstructionFeedback:
    """Exact obstruction & CEGIS repair hints fed back to the proposer on rejection."""

    round_index: int
    status: str  # REJECTED_STATIC | REJECTED_PARITY | REJECTED_EXPONENT | BELOW_THRESHOLD
    obstruction_category: str
    summary: str
    unsat_core: list[str] = field(default_factory=list)
    suggested_repairs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class ProposalBackend(Protocol):
    """Pluggable proposer interface (external frontier LLM or built-in deterministic backend)."""

    def propose(
        self,
        round_index: int,
        k: int,
        theta: float,
        m: int,
        best_program: FunctionalSieveProgram | None,
        best_certified_M_k: float,
        feedback_history: Sequence[ObstructionFeedback],
    ) -> AlphaEvolveProposal:
        """Propose the next `(FunctionalSieveProgram, ProofStepClaim)` pair."""
        ...


class CallableProposalBackend:
    """Single-function adapter so an external frontier LLM or custom callback can drive AlphaEvolve."""

    def __init__(
        self,
        propose_fn: Callable[
            [
                int,
                int,
                float,
                int,
                FunctionalSieveProgram | None,
                float,
                Sequence[ObstructionFeedback],
            ],
            AlphaEvolveProposal,
        ],
    ) -> None:
        self._propose_fn = propose_fn

    def propose(
        self,
        round_index: int,
        k: int,
        theta: float,
        m: int,
        best_program: FunctionalSieveProgram | None,
        best_certified_M_k: float,
        feedback_history: Sequence[ObstructionFeedback],
    ) -> AlphaEvolveProposal:
        return self._propose_fn(
            round_index,
            k,
            theta,
            m,
            best_program,
            best_certified_M_k,
            feedback_history,
        )


def _regime_for_theta(theta: float) -> str:
    """Map level of distribution `theta` to the sharpest matching `REGIME_AXIOMS` key."""
    if theta <= 0.5 + 1e-12:
        return "unconditional_BV"
    if theta <= 157.0 / 300.0 + 1e-12:
        return "Zhang_Polymath8a_smooth"
    return "Elliott_Halberstam"


# ---------------------------------------------------------------------------
# 3. Deterministic Built-In AlphaEvolve Backend (FunctionalSieveEvolver + CEGIS)
# ---------------------------------------------------------------------------


class BuiltInAlphaEvolveBackend:
    """Deterministic proposer combining `FunctionalSieveEvolver` mutations with
    `CEGISTrackBBackend` / `UnsatCoreRepairer`.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        candidates_per_round: int = 4,
        max_atoms: int = 4,
        proxy_layers: int = 24,
        proxy_quad_nodes: int = 96,
    ) -> None:
        self.seed = seed
        self.candidates_per_round = max(1, candidates_per_round)
        self.evolver = FunctionalSieveEvolver(
            max_atoms=max_atoms,
            proxy_layers=proxy_layers,
            proxy_quad_nodes=proxy_quad_nodes,
        )
        self.unsat_repairer = UnsatCoreRepairer()
        self.cegis_backend = CEGISTrackBBackend()
        self._rng = random.Random(seed)
        self._last_claim: ProofStepClaim | None = None

    def _build_default_claim(
        self,
        round_index: int,
        k: int,
        theta: float,
        m: int,
        est_M_k: float,
    ) -> ProofStepClaim:
        regime = _regime_for_theta(theta)
        theta_frac = _to_fraction(theta)
        theta_str = (
            str(theta_frac.numerator)
            if theta_frac.denominator == 1
            else f"{theta_frac.numerator}/{theta_frac.denominator}"
        )
        threshold = effective_maynard_threshold(m, theta)
        claimed_val = round(max(est_M_k, threshold + 0.01), 6)
        return ProofStepClaim(
            name=f"alpha_evolve_r{round_index}_k{k}",
            regime=regime,
            variables=["theta", "M_k"],
            constraints=[f"theta == {theta_str}"],
            sieve_k=k,
            target_primes_m=m,
            claimed_M_k=claimed_val,
            uses_parity_breaking_input=False,
            notes=(
                f"AlphaEvolve round {round_index}: functional sieve candidate for k={k}, "
                f"m={m}, theta={theta} (proxy M_k={est_M_k:.4f})."
            ),
        )

    def _repair_claim_from_feedback(
        self,
        round_index: int,
        k: int,
        theta: float,
        m: int,
        est_M_k: float,
        feedback: ObstructionFeedback,
    ) -> ProofStepClaim:
        """Use CEGIS / UnsatCoreRepairer hints to construct a feasible repaired claim."""
        if feedback.suggested_repairs:
            for rep in feedback.suggested_repairs:
                patch = rep.get("proposed_claim_patch") or {}
                if rep.get("verified_feasible") and patch:
                    regime = str(patch.get("regime", _regime_for_theta(theta)))
                    if regime not in REGIME_AXIOMS:
                        regime = _regime_for_theta(theta)
                    return ProofStepClaim(
                        name=f"alpha_evolve_r{round_index}_cegis_repaired",
                        regime=regime,
                        variables=list(patch.get("variables", ["theta", "M_k"])),
                        constraints=list(patch.get("constraints", [])),
                        sieve_k=patch.get("sieve_k", k),
                        target_primes_m=patch.get("target_primes_m", m),
                        claimed_M_k=patch.get("claimed_M_k", round(est_M_k, 6)),
                        uses_parity_breaking_input=bool(
                            patch.get("uses_parity_breaking_input", False)
                        ),
                        notes=f"CEGIS repaired from {feedback.obstruction_category}: {rep.get('summary', '')}",
                    )
        # Fallback: clean regime-consistent claim via CEGIS/default builder.
        return self._build_default_claim(round_index, k, theta, m, est_M_k)

    def propose(
        self,
        round_index: int,
        k: int,
        theta: float,
        m: int,
        best_program: FunctionalSieveProgram | None,
        best_certified_M_k: float,
        feedback_history: Sequence[ObstructionFeedback],
    ) -> AlphaEvolveProposal:
        if best_program is None:
            pool = self.evolver._seed_population(
                k,
                population_size=max(3, self.candidates_per_round),
                rng=self._rng,
            )
            scored = sorted(
                ((self.evolver._score_proxy(p, k), p) for p in pool),
                key=lambda item: item[0],
                reverse=True,
            )
            est_mk, candidate = scored[0]
            rationale = (
                f"Initial seeded functional sieve candidate {candidate.structure_signature} "
                f"(proxy M_{k} = {est_mk:.4f})."
            )
        else:
            scale = max(0.08, 0.28 / (1.0 + 0.35 * round_index))
            mutants = [
                self.evolver._mutate_once(
                    best_program,
                    self._rng,
                    program_id=f"ae_r{round_index}_c{idx}",
                    scale=scale,
                )
                for idx in range(self.candidates_per_round)
            ]
            scored = sorted(
                ((self.evolver._score_proxy(p, k), p) for p in mutants),
                key=lambda item: item[0],
                reverse=True,
            )
            est_mk, candidate = scored[0]
            rationale = (
                f"Mutated {best_program.program_id} via {candidate.mutation_op} -> "
                f"{candidate.structure_signature} (proxy M_{k} = {est_mk:.4f}, "
                f"prior certified best = {best_certified_M_k:.4f})."
            )

        if feedback_history and feedback_history[-1].round_index == round_index - 1:
            claim = self._repair_claim_from_feedback(
                round_index, k, theta, m, est_mk, feedback_history[-1]
            )
        else:
            claim = self._build_default_claim(round_index, k, theta, m, est_mk)

        self._last_claim = claim
        return AlphaEvolveProposal(
            program=candidate,
            claim=claim,
            rationale=rationale,
            source="builtin_alpha_evolve",
        )


# ---------------------------------------------------------------------------
# 4. AlphaEvolve Closed-Loop Orchestrator & Report
# ---------------------------------------------------------------------------


@dataclass
class AlphaEvolveRoundResult:
    """Telemetry for a single closed-loop AlphaEvolve round."""

    round_index: int
    program_id: str
    structure_signature: str
    mutation_op: str
    claim_name: str
    claim_regime: str
    audit_passed: bool
    audit_status: str
    obstruction: ObstructionFeedback | None
    certified_M_k: float | None
    certified_above_threshold: bool
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.obstruction is not None:
            d["obstruction"] = self.obstruction.to_dict()
        return d


@dataclass
class AlphaEvolveReport:
    """End-to-end report from `AlphaEvolveOrchestrator.run`."""

    k: int
    theta: float
    m: int
    effective_threshold: float
    rounds_requested: int
    rounds: list[AlphaEvolveRoundResult]
    best_certified_M_k: float
    best_program: dict[str, Any] | None
    best_cert: dict[str, Any] | None
    lean_certificates: list[LeanCertificate]
    obstructions_avoided: list[ObstructionFeedback]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "theta": self.theta,
            "m": self.m,
            "effective_threshold": self.effective_threshold,
            "rounds_requested": self.rounds_requested,
            "rounds": [r.to_dict() for r in self.rounds],
            "best_certified_M_k": self.best_certified_M_k,
            "best_program": self.best_program,
            "best_cert": self.best_cert,
            "lean_certificates": [c.to_dict() for c in self.lean_certificates],
            "obstructions_avoided": [o.to_dict() for o in self.obstructions_avoided],
            "elapsed_seconds": self.elapsed_seconds,
        }

    def render_markdown(self) -> str:
        lines = [
            "# AlphaEvolve Closed-Loop + Core Lean 4 Report",
            "",
            f"- **Parameters**: `k = {self.k}`, `m = {self.m}`, `theta = {self.theta}`, "
            f"Maynard-Tao threshold `2(m-1)/theta = {self.effective_threshold:.6g}`",
            f"- **Rounds executed**: `{len(self.rounds)}` / `{self.rounds_requested}`",
            f"- **Best certified `M_{self.k}` (`mpmath.iv`)**: `{self.best_certified_M_k:.8f}`",
            f"- **Obstructions caught & fed back**: `{len(self.obstructions_avoided)}`",
            f"- **Core Lean 4 certificates emitted**: `{len(self.lean_certificates)}`",
            f"- **Elapsed time**: `{self.elapsed_seconds:.3f}s`",
            "",
            "## Round Telemetry",
            "",
            "| Round | Program | Structure | Audit | Certified `M_k` | Above Threshold |",
            "|---:|---|---|---|---|---|",
        ]
        for r in self.rounds:
            mk_str = f"{r.certified_M_k:.6f}" if r.certified_M_k is not None else "—"
            above_str = "yes" if r.certified_above_threshold else "no"
            lines.append(
                f"| {r.round_index} | `{r.program_id}` | `{r.structure_signature}` "
                f"| `{r.audit_status}` | {mk_str} | {above_str} |"
            )

        if self.obstructions_avoided:
            lines.extend(["", "## Obstructions Avoided (Z3 & Adversarial Audit)", ""])
            for obs in self.obstructions_avoided:
                core_str = ", ".join(obs.unsat_core[:3]) if obs.unsat_core else "n/a"
                lines.append(
                    f"- **Round {obs.round_index}** (`{obs.status}` / `{obs.obstruction_category}`): "
                    f"{obs.summary} (UNSAT core: `{core_str}`)"
                )

        if self.lean_certificates:
            lines.extend(["", "## Core Lean 4 Certificates", ""])
            for cert in self.lean_certificates:
                v_str = (
                    "verified"
                    if cert.verified_by_lean is True
                    else ("failed" if cert.verified_by_lean is False else "not checked (lean absent)")
                )
                lines.append(
                    f"- **`{cert.theorem_name}`** (`{cert.certificate_type}`): {v_str}"
                )

        lines.append("")
        return "\n".join(lines)


class AlphaEvolveOrchestrator:
    """Closed-loop AlphaEvolve orchestrator:
    Propose -> Z3 & Adversarial Audit -> `mpmath.iv` Certification -> Core Lean 4 Emission.
    """

    def __init__(
        self,
        backend: ProposalBackend | None = None,
        *,
        verify_lean: bool = True,
        lean_output_dir: str | Path | None = None,
        oracle_max_n: int = 2000,
    ) -> None:
        self.backend: ProposalBackend = backend or BuiltInAlphaEvolveBackend()
        self.verify_lean = verify_lean
        self.lean_output_dir = Path(lean_output_dir) if lean_output_dir is not None else None
        self.oracle_max_n = oracle_max_n
        self._exponent_checker = ExponentFeasibilityChecker()
        self._unsat_repairer = UnsatCoreRepairer()
        self._adversarial_repairer = AdversarialRepairer()

    def _audit_claim(
        self,
        round_index: int,
        claim: ProofStepClaim,
    ) -> tuple[bool, str, ObstructionFeedback | None]:
        """Run static parity-breaking check, Z3 exponent feasibility, and adversarial audit."""
        # 1. Static audit: reject unjustified parity-breaking claims lacking coupled bilinear vars.
        if claim.uses_parity_breaking_input:
            var_set = set(claim.variables)
            has_bilinear_pair = (
                ("alpha" in var_set and "beta" in var_set)
                or ("M" in var_set and "N" in var_set)
            )
            if not has_bilinear_pair or not claim.constraints:
                summary = (
                    f"Claim '{claim.name}' invokes parity-breaking input without explicit "
                    "coupled Type II bilinear variables and constraints."
                )
                return (
                    False,
                    "REJECTED_STATIC",
                    ObstructionFeedback(
                        round_index=round_index,
                        status="REJECTED_STATIC",
                        obstruction_category="unjustified_parity_breaking",
                        summary=summary,
                        unsat_core=[],
                        suggested_repairs=[
                            {
                                "repair_kind": "structural_bilinear_completion",
                                "summary": "Add coupled bilinear variables (alpha, beta) with alpha + beta == 1 or set uses_parity_breaking_input=False.",
                                "verified_feasible": True,
                            }
                        ],
                    ),
                )

        # 2. Z3 exponent feasibility + Selberg parity barrier check.
        check_res: ExponentCheckResult = self._exponent_checker.check(claim)

        if check_res.parity_barrier_flag:
            unsat_report = self._unsat_repairer.repair_proof_step(claim)
            verdict = RefereeVerdict(
                status="REJECTED_PARITY",
                claim_name=claim.name,
                static_objections=[],
                kernel_result=check_res.to_dict(),
                obstruction_category="parity_barrier",
                minimal_obstruction="; ".join(check_res.diagnostics),
            )
            adv_diag = self._adversarial_repairer.diagnose_claim(
                claim=claim,
                verdict=verdict,
                goal=claim.notes or f"Certify sieve claim {claim.name}",
                x=self.oracle_max_n,
            )
            repairs = [r.to_dict() for r in unsat_report.repairs] + [
                r.to_dict() for r in adv_diag.repairs
            ]
            summary = (
                f"Selberg parity barrier triggered for '{claim.name}' "
                f"(adversarial model: {adv_diag.failing_model})."
            )
            return (
                False,
                "REJECTED_PARITY",
                ObstructionFeedback(
                    round_index=round_index,
                    status="REJECTED_PARITY",
                    obstruction_category="parity_barrier",
                    summary=summary,
                    unsat_core=list(unsat_report.core_analysis.minimal_unsat_core),
                    suggested_repairs=repairs,
                ),
            )

        if not check_res.feasible:
            unsat_report = self._unsat_repairer.repair_proof_step(claim)
            repairs = [r.to_dict() for r in unsat_report.repairs]
            core = list(unsat_report.core_analysis.minimal_unsat_core)
            summary = (
                f"Z3 exponent infeasibility for '{claim.name}' under regime '{claim.regime}': "
                f"{'; '.join(check_res.diagnostics)}"
            )
            return (
                False,
                "REJECTED_EXPONENT",
                ObstructionFeedback(
                    round_index=round_index,
                    status="REJECTED_EXPONENT",
                    obstruction_category="exponent_infeasible",
                    summary=summary,
                    unsat_core=core,
                    suggested_repairs=repairs,
                ),
            )

        return True, "ACCEPTED", None

    def _emit_lean_certificates(
        self,
        k: int,
        theta: float,
        m: int,
        best_cert: FunctionalCertResult | None,
    ) -> list[LeanCertificate]:
        """Emit and optionally verify both the certified threshold and universal Layer-Cake `.lean` files."""
        certs: list[LeanCertificate] = []

        # 1. Universal Layer-Cake Monotonicity & Summation-by-Parts theorem.
        layer_cake_cert = export_layer_cake_theorem_lean(
            metadata={"k": k, "theta": theta, "m": m},
        )
        if self.verify_lean:
            out_path = (
                self.lean_output_dir / "layer_cake_sbp.lean"
                if self.lean_output_dir is not None
                else None
            )
            verify_lean_certificate(layer_cake_cert, output_path=out_path)
        certs.append(layer_cake_cert)

        # 2. Certified sieve threshold theorem for the best `mpmath.iv` winner.
        if best_cert is not None and best_cert.M_k_lower_bound > 0.0:
            j_exact = Fraction(best_cert.M_k_lower_bound_str)
            i_exact = Fraction(1, 1)
            maynard_thresh = Fraction(2 * (m - 1)) / _to_fraction(theta)
            if best_cert.certified_above_threshold and j_exact > maynard_thresh:
                t_num = maynard_thresh.numerator
                t_den = maynard_thresh.denominator
                above_maynard = True
            else:
                # Certify a strict rational lower bound strictly below `j_exact`.
                floor_thousandths = int(j_exact * 1000)
                if Fraction(floor_thousandths, 1000) >= j_exact:
                    floor_thousandths -= 1
                t_num = max(0, floor_thousandths)
                t_den = 1000
                above_maynard = False

            if j_exact > Fraction(t_num, t_den):
                thresh_cert = export_sieve_threshold_lean(
                    k=k,
                    I_k_exact=i_exact,
                    J_k_exact=j_exact,
                    threshold_num=t_num,
                    threshold_den=t_den,
                    theorem_name=f"alpha_evolve_certified_M{k}_gt_{t_num}_over_{t_den}",
                    metadata={
                        "program_id": best_cert.program_id,
                        "structure_signature": best_cert.structure_signature,
                        "theta": theta,
                        "m": m,
                        "certified_above_maynard_threshold": above_maynard,
                        "M_k_lower_bound_str": best_cert.M_k_lower_bound_str,
                    },
                )
                if self.verify_lean:
                    out_path = (
                        self.lean_output_dir / f"{thresh_cert.theorem_name}.lean"
                        if self.lean_output_dir is not None
                        else None
                    )
                    verify_lean_certificate(thresh_cert, output_path=out_path)
                certs.append(thresh_cert)

        return certs

    def run(
        self,
        *,
        k: int = 105,
        theta: float = 0.5,
        m: int = 2,
        rounds: int = 3,
        n_layers: int = 24,
        n_subintervals: int = 48,
        dps: int = 30,
    ) -> AlphaEvolveReport:
        """Execute the closed-loop AlphaEvolve pipeline for `rounds` iterations."""
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}.")
        t_start = time.perf_counter()
        eff_threshold = effective_maynard_threshold(m, theta)

        round_results: list[AlphaEvolveRoundResult] = []
        obstructions_avoided: list[ObstructionFeedback] = []
        best_program: FunctionalSieveProgram | None = None
        best_cert: FunctionalCertResult | None = None
        best_certified_mk = 0.0

        for round_idx in range(rounds):
            r_start = time.perf_counter()

            # Step 1: Propose candidate functional sieve program + proof claim.
            proposal = self.backend.propose(
                round_index=round_idx,
                k=k,
                theta=theta,
                m=m,
                best_program=best_program,
                best_certified_M_k=best_certified_mk,
                feedback_history=obstructions_avoided,
            )

            # Step 2: Z3 & Adversarial Audit.
            audit_passed, audit_status, obstruction = self._audit_claim(
                round_idx, proposal.claim
            )
            if not audit_passed and obstruction is not None:
                obstructions_avoided.append(obstruction)
                round_results.append(
                    AlphaEvolveRoundResult(
                        round_index=round_idx,
                        program_id=proposal.program.program_id,
                        structure_signature=proposal.program.structure_signature,
                        mutation_op=proposal.program.mutation_op,
                        claim_name=proposal.claim.name,
                        claim_regime=proposal.claim.regime,
                        audit_passed=False,
                        audit_status=audit_status,
                        obstruction=obstruction,
                        certified_M_k=None,
                        certified_above_threshold=False,
                        elapsed_seconds=time.perf_counter() - r_start,
                    )
                )
                continue

            # Step 3: Outward-rounded `mpmath.iv` certification.
            cert = certify_functional_program_iv(
                proposal.program,
                k=k,
                theta=theta,
                m=m,
                n_layers=n_layers,
                n_subintervals=n_subintervals,
                dps=dps,
            )
            if cert.M_k_lower_bound > best_certified_mk:
                best_certified_mk = cert.M_k_lower_bound
                best_program = proposal.program
                best_cert = cert

            round_results.append(
                AlphaEvolveRoundResult(
                    round_index=round_idx,
                    program_id=proposal.program.program_id,
                    structure_signature=proposal.program.structure_signature,
                    mutation_op=proposal.program.mutation_op,
                    claim_name=proposal.claim.name,
                    claim_regime=proposal.claim.regime,
                    audit_passed=True,
                    audit_status=audit_status,
                    obstruction=None,
                    certified_M_k=cert.M_k_lower_bound,
                    certified_above_threshold=cert.certified_above_threshold,
                    elapsed_seconds=time.perf_counter() - r_start,
                )
            )

        # Step 4: Core Lean 4 certificate emission (+ verification if `lean` is installed).
        lean_certs = self._emit_lean_certificates(k=k, theta=theta, m=m, best_cert=best_cert)

        return AlphaEvolveReport(
            k=k,
            theta=theta,
            m=m,
            effective_threshold=eff_threshold,
            rounds_requested=rounds,
            rounds=round_results,
            best_certified_M_k=best_certified_mk,
            best_program=best_program.to_dict() if best_program is not None else None,
            best_cert=best_cert.to_dict() if best_cert is not None else None,
            lean_certificates=lean_certs,
            obstructions_avoided=obstructions_avoided,
            elapsed_seconds=time.perf_counter() - t_start,
        )
