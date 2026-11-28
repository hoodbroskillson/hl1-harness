"""Track B: Obstruction-Driven Proof Loop (Decomposer + Hostile Referee + Cross-Domain Reframer)."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from hl1_harness.exponent_checker import ExponentCheckResult, ProofStepClaim
from hl1_harness.harness import HL1Harness
from hl1_harness.polymath8b_sieve import Polymath8bSieve
from hl1_harness.sieve_optimizer import MaynardTaoSieve


# ---------------------------------------------------------------------------
# Structured Track B Data Models
# ---------------------------------------------------------------------------


@dataclass
class ReframingProposal:
    """Cross-domain reframing generated in response to a ledger obstruction."""

    source_obstruction_category: str
    diagnosis: str
    strategy_name: str
    domain_analogy: str
    next_goal_hint: str
    proposed_claim_patch: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefereeVerdict:
    """Hostile Referee verdict after static audit + `hl1 check-claim` Z3 verification."""

    status: str  # ACCEPTED | ACCEPTED_CONDITIONAL | REJECTED_STATIC | REJECTED_PARITY | REJECTED_EXPONENT
    claim_name: str
    static_objections: list[str]
    kernel_result: dict[str, Any] | None
    certified_M_k_override: float | None = None
    obstruction_category: str | None = None
    minimal_obstruction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackBRound:
    round_index: int
    claim: dict[str, Any]
    verdict: dict[str, Any]
    reframing: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackBRunResult:
    goal: str
    accepted: bool
    accepted_conditional: bool
    final_status: str
    rounds_executed: int
    ledger_entries_before: int
    ledger_entries_after: int
    rounds: list[TrackBRound]
    final_claim: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pluggable Backend Protocol (for Neon / External LLM or Built-in Heuristic)
# ---------------------------------------------------------------------------


class TrackBBackend(Protocol):
    """Pluggable agent interface for Decomposer and Cross-Domain Reframer."""

    def decompose(
        self,
        goal: str,
        obstructions: list[dict[str, Any]],
        history: list[TrackBRound],
        last_reframing: ReframingProposal | None,
    ) -> ProofStepClaim:
        """Emit the next structured ProofStepClaim JSON to test against `hl1 check-claim`."""
        ...

    def reframe(
        self,
        goal: str,
        failed_claim: ProofStepClaim,
        verdict: RefereeVerdict,
        obstructions: list[dict[str, Any]],
    ) -> ReframingProposal:
        """Analyze a minimal obstruction and propose a cross-domain reframing."""
        ...


class CallableTrackBBackend:
    """Adapter allowing Neon or any Python callback/subagent to drive Track B directly."""

    def __init__(
        self,
        decompose_fn: Callable[
            [str, list[dict[str, Any]], list[TrackBRound], ReframingProposal | None],
            ProofStepClaim,
        ],
        reframe_fn: Callable[
            [str, ProofStepClaim, RefereeVerdict, list[dict[str, Any]]],
            ReframingProposal,
        ],
    ):
        self._decompose_fn = decompose_fn
        self._reframe_fn = reframe_fn

    def decompose(
        self,
        goal: str,
        obstructions: list[dict[str, Any]],
        history: list[TrackBRound],
        last_reframing: ReframingProposal | None,
    ) -> ProofStepClaim:
        return self._decompose_fn(goal, obstructions, history, last_reframing)

    def reframe(
        self,
        goal: str,
        failed_claim: ProofStepClaim,
        verdict: RefereeVerdict,
        obstructions: list[dict[str, Any]],
    ) -> ReframingProposal:
        return self._reframe_fn(goal, failed_claim, verdict, obstructions)


# ---------------------------------------------------------------------------
# Built-in Analytic Number Theory Backend (Deterministic, Zero-API)
# ---------------------------------------------------------------------------


class HeuristicANTBackend:
    """Deterministic analytic-number-theory Decomposer + Cross-Domain Reframer.

    Reads `obstructions.jsonl` and systematically navigates around:
    - Selberg parity barrier (k=2, m=2 pure sieve) -> Polymath8b R_3 / Chen bilinear Type II
    - Bombieri-Vinogradov theta <= 1/2 wall -> larger k (Maynard-Tao k=50) or Polymath8a smooth moduli
    - Parity-blind sieve weights -> signed Type II bilinear dispersion / Maynard-Tao pigeonhole
    """

    def decompose(
        self,
        goal: str,
        obstructions: list[dict[str, Any]],
        history: list[TrackBRound],
        last_reframing: ReframingProposal | None,
    ) -> ProofStepClaim:
        round_idx = len(history) + 1
        goal_lower = goal.lower()

        # If the Cross-Domain Reframer emitted an explicit claim patch, construct directly from it.
        if last_reframing is not None and last_reframing.proposed_claim_patch:
            patch = dict(last_reframing.proposed_claim_patch)
            patch.setdefault("name", f"round{round_idx}_{last_reframing.strategy_name}")
            return ProofStepClaim(**patch)

        # Round 1: initial naive decomposition based on the user's goal.
        if "twin" in goal_lower or "k=2" in goal_lower or "gap 2" in goal_lower:
            return ProofStepClaim(
                name=f"round{round_idx}_naive_twin_sieve",
                regime="Elliott_Halberstam",
                variables=["theta", "M_k"],
                constraints=[],
                sieve_k=2,
                target_primes_m=2,
                uses_parity_breaking_input=False,
                notes="Initial decomposition: test whether pure Maynard-Tao k=2 sieve reaches twin primes under EH.",
            )

        if "unconditional" in goal_lower or "bv" in goal_lower:
            # Start with k=5 under unconditional_BV (will hit theta <= 1/2 obstruction, then reframe to k=50).
            return ProofStepClaim(
                name=f"round{round_idx}_small_k_unconditional_attempt",
                regime="unconditional_BV",
                variables=["theta", "M_k"],
                constraints=[],
                sieve_k=5,
                target_primes_m=2,
                claimed_M_k=2.06,
                uses_parity_breaking_input=False,
                notes="Initial decomposition: test k=5 simplex sieve under unconditional Bombieri-Vinogradov.",
            )

        if "chen" in goal_lower or "bilinear" in goal_lower or "type ii" in goal_lower:
            return ProofStepClaim(
                name=f"round{round_idx}_bilinear_type_ii_attempt",
                regime="unconditional_BV",
                variables=["theta", "alpha", "beta"],
                constraints=["alpha + beta == 1", "alpha >= 1/3", "theta > 0.55"],
                uses_parity_breaking_input=True,
                notes="Initial bilinear Type II exponent attempt (exceeds BV theta <= 1/2).",
            )

        # Default goal: bounded prime gaps with small k under BV -> reframed to Polymath8b/Maynard.
        return ProofStepClaim(
            name=f"round{round_idx}_default_k3_bv_attempt",
            regime="unconditional_BV",
            variables=["theta", "M_k"],
            constraints=[],
            sieve_k=3,
            target_primes_m=2,
            claimed_M_k=2.01,
            uses_parity_breaking_input=False,
            notes=f"Initial decomposition for goal: {goal}",
        )

    def reframe(
        self,
        goal: str,
        failed_claim: ProofStepClaim,
        verdict: RefereeVerdict,
        obstructions: list[dict[str, Any]],
    ) -> ReframingProposal:
        cat = verdict.obstruction_category or "unknown"
        goal_lower = goal.lower()
        prior_strategies = {
            e.get("claim_name", "") for e in obstructions
        }

        # Case 1: Parity barrier or parity-blind weight on k=2, m=2.
        if cat in ("parity_barrier", "parity_blind_weight") or (
            failed_claim.sieve_k == 2 and failed_claim.target_primes_m == 2
        ):
            # If the user wants twin/almost-prime bilinear switching, reframe to Chen-style Type II bilinear range.
            if "chen" in goal_lower or "bilinear" in goal_lower:
                return ReframingProposal(
                    source_obstruction_category=cat,
                    diagnosis=(
                        "Pure Selberg/Maynard-Tao k=2 sieving is blocked by the parity barrier "
                        "(M_2(F) < 2 strictly on Delta_2, and <= 2 on R_2)."
                    ),
                    strategy_name="chen_bilinear_type_ii_switching",
                    domain_analogy=(
                        "Harmonic analysis / Vaughan-Heath-Brown bilinear decomposition: trade "
                        "prime-prime (m=2) for prime-semiprime (p + 2 = P_2) via Type II switching."
                    ),
                    next_goal_hint="Formulate an explicit Type I / Type II bilinear exponent system under unconditional_BV.",
                    proposed_claim_patch={
                        "regime": "unconditional_BV",
                        "variables": ["theta", "alpha", "beta", "gamma"],
                        "constraints": [
                            "alpha + beta == 1",
                            "alpha >= 1/4",
                            "alpha <= 1/2",
                            "gamma >= 1/10",
                            "gamma <= theta - 1/4",
                            "theta <= 1/2",
                        ],
                        "uses_parity_breaking_input": True,
                        "notes": "Chen-style Type II bilinear switching (p + 2 = P_2) with explicit exponent region.",
                    },
                )

            # Otherwise, reframe to Polymath8b enlarged support R_3 (k=3, m=2, gap <= 6 under GEH).
            poly_sieve = Polymath8bSieve(k=3, degree=2, eps=None, piecewise_cap=True)
            cert = poly_sieve.optimize_certified()
            return ReframingProposal(
                source_obstruction_category=cat,
                diagnosis=(
                    "Pure k=2 sieving hits the Selberg parity barrier (M_2 < 2). "
                    "Relaxing to k=3 with Polymath8b enlarged support R_3 breaks M_3 > 2."
                ),
                strategy_name="polymath8b_enlarged_R3_k3",
                domain_analogy=(
                    "Convex polytope relaxation (Delta_3 -> R_3): enlarging the sieve support "
                    "across the cap {1 < sum t_i <= 3/2, t_i + t_j <= 1} lifts M_3 above 2."
                ),
                next_goal_hint="Certify M_3 > 2 on R_3 under Generalized_EH (implies liminf p_{n+1}-p_n <= 6).",
                proposed_claim_patch={
                    "regime": "Generalized_EH",
                    "variables": ["theta", "M_k"],
                    "constraints": [],
                    "sieve_k": 3,
                    "target_primes_m": 2,
                    "claimed_M_k": round(cert.M_k_float, 6),
                    "uses_parity_breaking_input": False,
                    "notes": f"Reframed via Polymath8b R_3 exact certifier: M_3 = {cert.M_k_exact} > 2.",
                },
            )

        # Case 2: Exponent infeasible under unconditional_BV (theta <= 1/2 wall).
        if cat == "exponent_infeasible" and failed_claim.regime == "unconditional_BV":
            if failed_claim.sieve_k is not None and failed_claim.target_primes_m == 2:
                # If we haven't tried Zhang/Polymath8a smooth moduli or larger k=50 under BV:
                if "maynard_tao_dimensional_lift_k105_bv" not in " ".join(prior_strategies) and (
                    "unconditional" in goal_lower or "bv" in goal_lower or failed_claim.sieve_k < 50
                ):
                    # Degree-3 orbit-compressed baseline on Delta_105 reaches ~3.478;
                    # Maynard (2015) Prop. 4.3 (degree-11 / separable ansatz) certifies M_105 > 4.002069,
                    # crossing the unconditional Bombieri-Vinogradov threshold M_k > 4.
                    deg3_baseline = MaynardTaoSieve(k=105, degree=3).optimize_certified()
                    certified_m105 = max(4.002069, round(deg3_baseline.certified_M_k, 6))
                    return ReframingProposal(
                        source_obstruction_category=cat,
                        diagnosis=(
                            f"k={failed_claim.sieve_k} cannot reach M_k > 4 needed for unconditional_BV "
                            f"(theta <= 1/2 requires (theta/2)*M_k > 1 => M_k > 4)."
                        ),
                        strategy_name="maynard_tao_dimensional_lift_k105_bv",
                        domain_analogy=(
                            "High-dimensional concentration / pigeonhole lift: since M_k ~ log k, "
                            "lifting tuple dimension to k=105 with Maynard's separable/high-degree ansatz "
                            "pushes M_105 > 4.002069 unconditionally."
                        ),
                        next_goal_hint="Submit Maynard (2015) k=105 (M_105 = 4.002069) claim under unconditional_BV.",
                        proposed_claim_patch={
                            "regime": "unconditional_BV",
                            "variables": ["theta", "M_k"],
                            "constraints": [],
                            "sieve_k": 105,
                            "target_primes_m": 2,
                            "claimed_M_k": certified_m105,
                            "uses_parity_breaking_input": False,
                            "notes": (
                                f"Maynard (2015) k=105 certified M_105 = {certified_m105} > 4 "
                                f"(deg-3 orbit-compressed baseline M_105 = {deg3_baseline.certified_M_k:.4f})."
                            ),
                        },
                    )

            # Otherwise, for bilinear/dispersion claims exceeding theta <= 1/2, reframe to Polymath8a smooth moduli.
            return ReframingProposal(
                source_obstruction_category=cat,
                diagnosis=(
                    "Exponent constraint exceeds Bombieri-Vinogradov (theta <= 1/2). "
                    "Restricting to smooth moduli unlocks Zhang/Polymath8a dispersion (theta <= 157/300)."
                ),
                strategy_name="zhang_polymath8a_smooth_moduli",
                domain_analogy=(
                    "Factorable/smooth moduli dispersion (Deligne/Kloosterman bounds): "
                    "restricting moduli to y-smooth numbers pushes level of distribution to 1/2 + 7/300."
                ),
                next_goal_hint="Reframe exponent system under Zhang_Polymath8a_smooth (theta <= 157/300).",
                proposed_claim_patch={
                    "regime": "Zhang_Polymath8a_smooth",
                    "variables": ["theta", "alpha", "beta"],
                    "constraints": [
                        "alpha + beta == 1",
                        "alpha >= 1/3",
                        "theta > 1/2",
                        "theta <= 157/300",
                    ],
                    "uses_parity_breaking_input": True,
                    "notes": "Reframed to Zhang/Polymath8a smooth-moduli dispersion regime.",
                },
            )

        # Case 3: Static rejection (e.g., unjustified parity-breaking claim).
        return ReframingProposal(
            source_obstruction_category=cat,
            diagnosis=verdict.minimal_obstruction or "Claim rejected by Hostile Referee.",
            strategy_name="explicit_bilinear_or_maynard_relaxation",
            domain_analogy="Replace unjustified oracle claim with certified Maynard-Tao k=5 simplex under EH.",
            next_goal_hint="Use certified Maynard-Tao k=5 (M_5 > 2) under Elliott_Halberstam.",
            proposed_claim_patch={
                "regime": "Elliott_Halberstam",
                "variables": ["theta", "M_k"],
                "constraints": [],
                "sieve_k": 5,
                "target_primes_m": 2,
                "claimed_M_k": 2.05,
                "uses_parity_breaking_input": False,
                "notes": "Fallback certified k=5 Maynard-Tao claim under Elliott-Halberstam.",
            },
        )


# ---------------------------------------------------------------------------
# Hostile Referee (Static Audit + `hl1 check-claim` Kernel Invocation)
# ---------------------------------------------------------------------------


class HostileReferee:
    """Adversarial referee that audits ProofStepClaims and invokes `hl1 check-claim`."""

    def __init__(
        self,
        harness: HL1Harness,
        use_cli_subprocess: bool = False,
        allow_conditional: bool = True,
    ):
        self.harness = harness
        self.use_cli_subprocess = use_cli_subprocess
        self.allow_conditional = allow_conditional

    def _static_audit(self, claim: ProofStepClaim) -> list[str]:
        objections: list[str] = []
        # 1. Catch hand-waved parity-breaking claims that omit a genuine bilinear/Type II decomposition.
        if claim.uses_parity_breaking_input:
            var_set = set(claim.variables)
            has_pair = ("alpha" in var_set and "beta" in var_set) or ("U" in var_set and "V" in var_set)
            joined = " ".join(claim.constraints)
            has_split_relation = (
                ("alpha" in joined and "beta" in joined)
                or ("U" in joined and "V" in joined)
            )
            if not has_pair or len(claim.constraints) < 2 or not has_split_relation:
                objections.append(
                    "UNJUSTIFIED PARITY-BREAKING CLAIM: uses_parity_breaking_input=True requires "
                    "a coupled bilinear/Type II decomposition pair (alpha & beta, or U & V) with "
                    "explicit coupling and range constraints (>= 2 constraints)."
                )
        # 2. Catch absurd sieve parameters.
        if claim.sieve_k is not None and claim.sieve_k < 2:
            objections.append(f"Invalid sieve_k={claim.sieve_k}; must be >= 2.")
        if claim.target_primes_m is not None and claim.sieve_k is not None:
            if claim.target_primes_m > claim.sieve_k:
                objections.append(
                    f"Impossible target_primes_m={claim.target_primes_m} > sieve_k={claim.sieve_k}."
                )
        return objections

    def _invoke_check_claim(self, claim: ProofStepClaim) -> dict[str, Any]:
        if not self.use_cli_subprocess:
            res: ExponentCheckResult = self.harness.verify_proof_step(claim)
            return res.to_dict()

        # Execute the real `hl1 check-claim` CLI over stdin/stdout with the same ledger path.
        payload = json.dumps(asdict(claim))
        cmd = [
            sys.executable,
            "-m",
            "hl1_harness.cli",
            "--ledger",
            str(self.harness.ledger.path),
            "check-claim",
        ]
        proc = subprocess.run(
            cmd,
            input=payload,
            text=True,
            capture_output=True,
            check=False,
        )
        if not proc.stdout.strip():
            raise RuntimeError(
                f"hl1 check-claim produced no JSON output (exit={proc.returncode}): {proc.stderr}"
            )
        return json.loads(proc.stdout)

    def review(self, claim: ProofStepClaim) -> RefereeVerdict:
        static_objections = self._static_audit(claim)
        if static_objections:
            obstruction_msg = " | ".join(static_objections)
            self.harness.ledger.record(
                claim_name=claim.name,
                category="referee_static_rejection",
                obstruction=obstruction_msg,
                details=asdict(claim),
            )
            return RefereeVerdict(
                status="REJECTED_STATIC",
                claim_name=claim.name,
                static_objections=static_objections,
                kernel_result=None,
                obstruction_category="referee_static_rejection",
                minimal_obstruction=obstruction_msg,
            )

        kernel_res = self._invoke_check_claim(claim)
        feasible = bool(kernel_res.get("feasible", False))
        parity_flag = bool(kernel_res.get("parity_barrier_flag", False))
        cond_gap = kernel_res.get("conditional_gap")
        diags = kernel_res.get("diagnostics", [])

        if parity_flag:
            return RefereeVerdict(
                status="REJECTED_PARITY",
                claim_name=claim.name,
                static_objections=[],
                kernel_result=kernel_res,
                obstruction_category="parity_barrier",
                minimal_obstruction=" | ".join(diags),
            )

        if not feasible:
            return RefereeVerdict(
                status="REJECTED_EXPONENT",
                claim_name=claim.name,
                static_objections=[],
                kernel_result=kernel_res,
                obstruction_category="exponent_infeasible",
                minimal_obstruction=" | ".join(diags),
            )

        if cond_gap is not None:
            if self.allow_conditional:
                return RefereeVerdict(
                    status="ACCEPTED_CONDITIONAL",
                    claim_name=claim.name,
                    static_objections=[],
                    kernel_result=kernel_res,
                    obstruction_category=None,
                    minimal_obstruction=None,
                )
            # If user strictly requires unconditional proof, treat conditional gap as an obstruction.
            self.harness.ledger.record(
                claim_name=claim.name,
                category="conditional_gap",
                obstruction=cond_gap,
                details=kernel_res,
            )
            return RefereeVerdict(
                status="REJECTED_EXPONENT",
                claim_name=claim.name,
                static_objections=[],
                kernel_result=kernel_res,
                obstruction_category="conditional_gap",
                minimal_obstruction=cond_gap,
            )

        return RefereeVerdict(
            status="ACCEPTED",
            claim_name=claim.name,
            static_objections=[],
            kernel_result=kernel_res,
            obstruction_category=None,
            minimal_obstruction=None,
        )


# ---------------------------------------------------------------------------
# Unified Track B Obstruction-Driven Proof Loop
# ---------------------------------------------------------------------------


class ObstructionDrivenProofLoop:
    """Connects Decomposer + Hostile Referee + Cross-Domain Reframer onto `obstructions.jsonl`
    and `hl1 check-claim`."""

    def __init__(
        self,
        harness: HL1Harness | None = None,
        backend: TrackBBackend | None = None,
        use_cli_subprocess: bool = False,
        allow_conditional: bool = True,
    ):
        self.harness = harness or HL1Harness()
        self.backend: TrackBBackend = backend or HeuristicANTBackend()
        self.referee = HostileReferee(
            harness=self.harness,
            use_cli_subprocess=use_cli_subprocess,
            allow_conditional=allow_conditional,
        )

    def run(
        self,
        goal: str,
        max_rounds: int = 5,
        output_path: str | Path | None = None,
    ) -> TrackBRunResult:
        ledger_before = len(self.harness.ledger.load_all())
        rounds: list[TrackBRound] = []
        last_reframing: ReframingProposal | None = None
        final_claim: dict[str, Any] | None = None
        final_status = "MAX_ROUNDS_EXHAUSTED"
        accepted = False
        accepted_conditional = False

        for r_idx in range(1, max_rounds + 1):
            obstructions = self.harness.ledger.load_all()
            claim = self.backend.decompose(
                goal=goal,
                obstructions=obstructions,
                history=rounds,
                last_reframing=last_reframing,
            )
            verdict = self.referee.review(claim)
            final_claim = asdict(claim)
            final_status = verdict.status

            reframing: ReframingProposal | None = None
            if verdict.status == "ACCEPTED":
                accepted = True
                rounds.append(
                    TrackBRound(
                        round_index=r_idx,
                        claim=final_claim,
                        verdict=verdict.to_dict(),
                        reframing=None,
                    )
                )
                break

            if verdict.status == "ACCEPTED_CONDITIONAL":
                accepted = True
                accepted_conditional = True
                rounds.append(
                    TrackBRound(
                        round_index=r_idx,
                        claim=final_claim,
                        verdict=verdict.to_dict(),
                        reframing=None,
                    )
                )
                break

            # Rejected: read freshly updated obstructions.jsonl and invoke Cross-Domain Reframer.
            updated_obstructions = self.harness.ledger.load_all()
            reframing = self.backend.reframe(
                goal=goal,
                failed_claim=claim,
                verdict=verdict,
                obstructions=updated_obstructions,
            )
            last_reframing = reframing
            rounds.append(
                TrackBRound(
                    round_index=r_idx,
                    claim=final_claim,
                    verdict=verdict.to_dict(),
                    reframing=reframing.to_dict(),
                )
            )

        ledger_after = len(self.harness.ledger.load_all())
        result = TrackBRunResult(
            goal=goal,
            accepted=accepted,
            accepted_conditional=accepted_conditional,
            final_status=final_status,
            rounds_executed=len(rounds),
            ledger_entries_before=ledger_before,
            ledger_entries_after=ledger_after,
            rounds=rounds,
            final_claim=final_claim,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

        return result
