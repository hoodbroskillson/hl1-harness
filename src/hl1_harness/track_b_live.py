"""Phase 3 Track B Live: Witness-enforced referee, interactive stepper, and external agent backend."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.exponent_checker import REGIME_AXIOMS, ProofStepClaim
from hl1_harness.harness import HL1Harness, ObstructionLedger
from hl1_harness.polymath8b_sieve import Polymath8bSieve
from hl1_harness.sieve_optimizer import MaynardTaoSieve
from hl1_harness.track_b import (
    HostileReferee,
    RefereeVerdict,
    ReframingProposal,
    TrackBRound,
)

# ---------------------------------------------------------------------------
# Strict JSON Schemas & Validators
# ---------------------------------------------------------------------------

PROOF_STEP_CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "regime": {
            "type": "string",
            "enum": sorted(REGIME_AXIOMS.keys()),
            "default": "unconditional_BV",
        },
        "variables": {
            "type": "array",
            "items": {"type": "string"},
            "default": ["theta"],
        },
        "constraints": {
            "type": "array",
            "items": {"type": "string"},
            "default": [],
        },
        "sieve_k": {"type": ["integer", "null"], "minimum": 2, "default": None},
        "target_primes_m": {"type": ["integer", "null"], "minimum": 1, "default": None},
        "claimed_M_k": {"type": ["number", "null"], "default": None},
        "uses_parity_breaking_input": {"type": "boolean", "default": False},
        "notes": {"type": "string", "default": ""},
    },
}

REFRAMING_PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "source_obstruction_category",
        "diagnosis",
        "strategy_name",
        "domain_analogy",
        "next_goal_hint",
    ],
    "additionalProperties": False,
    "properties": {
        "source_obstruction_category": {"type": "string", "minLength": 1},
        "diagnosis": {"type": "string", "minLength": 1},
        "strategy_name": {"type": "string", "minLength": 1},
        "domain_analogy": {"type": "string", "minLength": 1},
        "next_goal_hint": {"type": "string", "minLength": 1},
        "proposed_claim_patch": {"type": "object", "default": {}},
    },
}

_WITNESS_ID_RE = re.compile(r"witness_id\s*=\s*([A-Za-z0-9_.:-]+)")


class ExternalBackendError(RuntimeError):
    """Raised when an external Track B command fails after exhausting retries."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_proof_step_claim(data: Any) -> ProofStepClaim:
    """Strictly validate a JSON dict and construct a ProofStepClaim."""
    if not isinstance(data, dict):
        raise ValueError(f"ProofStepClaim must be a JSON object, got {type(data).__name__}.")

    allowed_keys = set(PROOF_STEP_CLAIM_SCHEMA["properties"].keys())
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        raise ValueError(f"Unknown ProofStepClaim field(s): {unknown}")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("ProofStepClaim.name must be a non-empty string.")

    regime = data.get("regime", "unconditional_BV")
    if not isinstance(regime, str) or regime not in REGIME_AXIOMS:
        raise ValueError(
            f"ProofStepClaim.regime must be one of {sorted(REGIME_AXIOMS)}, got {regime!r}."
        )

    variables = data.get("variables", ["theta"])
    if not isinstance(variables, list) or not all(isinstance(v, str) for v in variables):
        raise ValueError("ProofStepClaim.variables must be a list of strings.")

    constraints = data.get("constraints", [])
    if not isinstance(constraints, list) or not all(isinstance(c, str) for c in constraints):
        raise ValueError("ProofStepClaim.constraints must be a list of strings.")

    sieve_k = data.get("sieve_k", None)
    if sieve_k is not None and not _is_strict_int(sieve_k):
        raise ValueError("ProofStepClaim.sieve_k must be an integer or null.")

    target_primes_m = data.get("target_primes_m", None)
    if target_primes_m is not None and not _is_strict_int(target_primes_m):
        raise ValueError("ProofStepClaim.target_primes_m must be an integer or null.")

    claimed_M_k = data.get("claimed_M_k", None)
    if claimed_M_k is not None:
        if not _is_strict_number(claimed_M_k):
            raise ValueError("ProofStepClaim.claimed_M_k must be a number or null.")
        claimed_M_k = float(claimed_M_k)

    uses_parity_breaking_input = data.get("uses_parity_breaking_input", False)
    if not isinstance(uses_parity_breaking_input, bool):
        raise ValueError("ProofStepClaim.uses_parity_breaking_input must be a boolean.")

    notes = data.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError("ProofStepClaim.notes must be a string.")

    return ProofStepClaim(
        name=name,
        regime=regime,
        variables=list(variables),
        constraints=list(constraints),
        sieve_k=sieve_k,
        target_primes_m=target_primes_m,
        claimed_M_k=claimed_M_k,
        uses_parity_breaking_input=uses_parity_breaking_input,
        notes=notes,
    )


def validate_reframing_proposal(data: Any) -> ReframingProposal:
    """Strictly validate a JSON dict and construct a ReframingProposal."""
    if not isinstance(data, dict):
        raise ValueError(f"ReframingProposal must be a JSON object, got {type(data).__name__}.")

    allowed_keys = set(REFRAMING_PROPOSAL_SCHEMA["properties"].keys())
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        raise ValueError(f"Unknown ReframingProposal field(s): {unknown}")

    required_str_fields = (
        "source_obstruction_category",
        "diagnosis",
        "strategy_name",
        "domain_analogy",
        "next_goal_hint",
    )
    for key in required_str_fields:
        val = data.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"ReframingProposal.{key} must be a non-empty string.")

    patch = data.get("proposed_claim_patch", {})
    if not isinstance(patch, dict):
        raise ValueError("ReframingProposal.proposed_claim_patch must be a JSON object.")

    return ReframingProposal(
        source_obstruction_category=data["source_obstruction_category"],
        diagnosis=data["diagnosis"],
        strategy_name=data["strategy_name"],
        domain_analogy=data["domain_analogy"],
        next_goal_hint=data["next_goal_hint"],
        proposed_claim_patch=dict(patch),
    )


# ---------------------------------------------------------------------------
# Witness Loading & Summarization Helpers
# ---------------------------------------------------------------------------


def load_witnesses(witnesses_path: str | Path | None) -> list[dict[str, Any]]:
    """Load certified sieve witness records from a JSONL file."""
    if witnesses_path is None:
        return []
    path = Path(witnesses_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def summarize_witnesses(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce compact JSON-serializable summaries of witness records."""
    summaries: list[dict[str, Any]] = []
    for rec in records:
        m_val = rec.get("M_k_float")
        if m_val is None:
            m_val = rec.get("certified_M_k")
        summaries.append(
            {
                "k": rec.get("k"),
                "M_k_float": float(m_val) if _is_strict_number(m_val) else None,
                "witness_id": rec.get("witness_id"),
                "ansatz_type": rec.get("ansatz_type"),
            }
        )
    return summaries


def extract_requested_witness_id(claim: ProofStepClaim) -> str | None:
    """Extract an optional `witness_id=...` tag from claim.notes."""
    if not claim.notes:
        return None
    match = _WITNESS_ID_RE.search(claim.notes)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# 1. Witness-Enforced Hostile Referee
# ---------------------------------------------------------------------------


class WitnessEnforcedReferee(HostileReferee):
    """HostileReferee that requires certified sieve witnesses for any claimed_M_k."""

    def __init__(
        self,
        harness: HL1Harness,
        witnesses_path: str | Path = "witnesses.jsonl",
        require_witness_for_M_k: bool = True,
        auto_certify_small_k: bool = False,
        use_cli_subprocess: bool = False,
        allow_conditional: bool = True,
    ):
        super().__init__(
            harness=harness,
            use_cli_subprocess=use_cli_subprocess,
            allow_conditional=allow_conditional,
        )
        self.witnesses_path = Path(witnesses_path)
        self.require_witness_for_M_k = require_witness_for_M_k
        self.auto_certify_small_k = auto_certify_small_k

    @staticmethod
    def _is_witness_compatible_with_regime(rec: dict[str, Any], claim_regime: str) -> bool:
        """Prevent GEH-only Polymath8b R_k witnesses from being accepted under weaker regimes."""
        ansatz = str(rec.get("ansatz_type", "")).lower()
        rec_regime = rec.get("regime")
        if ansatz == "polymath8b" and claim_regime != "Generalized_EH":
            return False
        if rec_regime == "Generalized_EH" and claim_regime != "Generalized_EH":
            return False
        return True

    @staticmethod
    def _verify_record_integrity(rec: dict[str, Any]) -> bool:
        """If a witness record carries a sha256 field, verify it via WitnessRegistry.verify_integrity."""
        if "sha256" not in rec:
            return True
        try:
            from hl1_harness.witness_registry import WitnessRecord, WitnessRegistry

            parsed = WitnessRecord.from_dict(rec)
            return WitnessRegistry.verify_integrity(parsed)
        except Exception:
            return False

    def _find_matching_witness(
        self,
        sieve_k: int,
        claimed_M_k: float,
        requested_witness_id: str | None = None,
        claim_regime: str = "unconditional_BV",
    ) -> dict[str, Any] | None:
        records = load_witnesses(self.witnesses_path)
        tol = 1e-6
        best_match: dict[str, Any] | None = None
        best_m = -1.0

        for rec in records:
            if requested_witness_id is not None and rec.get("witness_id") != requested_witness_id:
                continue
            if not self._verify_record_integrity(rec):
                continue
            if not self._is_witness_compatible_with_regime(rec, claim_regime):
                continue
            rec_k = rec.get("k")
            if not _is_strict_int(rec_k) or rec_k != sieve_k:
                continue
            m_raw = rec.get("M_k_float")
            if m_raw is None:
                m_raw = rec.get("certified_M_k")
            if not _is_strict_number(m_raw):
                continue
            m_val = float(m_raw)
            if m_val >= claimed_M_k - tol and m_val > best_m:
                best_m = m_val
                best_match = rec

        return best_match

    def _try_auto_certify_small_k(
        self, sieve_k: int, claimed_M_k: float, claim_regime: str = "unconditional_BV"
    ) -> float | None:
        """Attempt fast on-the-fly certification for small k when auto_certify_small_k=True."""
        if sieve_k < 2 or sieve_k > 10:
            return None
        tol = 1e-6
        best_certified: float | None = None

        try:
            mt_res = MaynardTaoSieve(k=sieve_k, degree=2).optimize_certified()
            mt_val = float(mt_res.certified_M_k)
            if best_certified is None or mt_val > best_certified:
                best_certified = mt_val
        except Exception:
            pass

        # Enlarged Polymath8b R_k support is only valid under Generalized_EH.
        if (
            claim_regime == "Generalized_EH"
            and (best_certified is None or best_certified < claimed_M_k - tol)
            and sieve_k <= 5
        ):
            try:
                p8_res = Polymath8bSieve(
                    k=sieve_k, degree=2, eps=None, piecewise_cap=True
                ).optimize_certified()
                p8_val = float(p8_res.M_k_float)
                if best_certified is None or p8_val > best_certified:
                    best_certified = p8_val
            except Exception:
                pass

        if best_certified is not None and best_certified >= claimed_M_k - tol:
            return best_certified
        return None

    def review(self, claim: ProofStepClaim) -> RefereeVerdict:
        certified_override: float | None = None

        # Prevent bypassing witness enforcement by omitting claimed_M_k on a sieve threshold claim
        # (except k=2, m=2 pure sieve, which super().review rejects as REJECTED_PARITY).
        is_parity_k2_m2 = (
            claim.sieve_k == 2 and claim.target_primes_m == 2 and not claim.uses_parity_breaking_input
        )
        if (
            self.require_witness_for_M_k
            and claim.claimed_M_k is None
            and claim.sieve_k is not None
            and claim.target_primes_m is not None
            and not is_parity_k2_m2
        ):
            obstruction_msg = (
                f"UNVERIFIED WITNESS: sieve claim for k={claim.sieve_k}, m={claim.target_primes_m} "
                f"omitted claimed_M_k; explicit witness-backed claimed_M_k is required."
            )
            self.harness.ledger.record(
                claim_name=claim.name,
                category="unverified_witness",
                obstruction=obstruction_msg,
                details={
                    "claim": asdict(claim),
                    "witnesses_path": str(self.witnesses_path),
                },
            )
            return RefereeVerdict(
                status="REJECTED_UNVERIFIED_WITNESS",
                claim_name=claim.name,
                static_objections=[obstruction_msg],
                kernel_result=None,
                certified_M_k_override=None,
                obstruction_category="unverified_witness",
                minimal_obstruction=obstruction_msg,
            )

        if self.require_witness_for_M_k and claim.claimed_M_k is not None:
            requested_id = extract_requested_witness_id(claim)
            matched_record: dict[str, Any] | None = None

            if claim.sieve_k is not None:
                matched_record = self._find_matching_witness(
                    sieve_k=claim.sieve_k,
                    claimed_M_k=claim.claimed_M_k,
                    requested_witness_id=requested_id,
                    claim_regime=claim.regime,
                )

            if matched_record is not None:
                m_raw = matched_record.get("M_k_float")
                if m_raw is None:
                    m_raw = matched_record.get("certified_M_k")
                certified_override = float(m_raw)
            elif (
                self.auto_certify_small_k
                and requested_id is None
                and claim.sieve_k is not None
            ):
                certified_override = self._try_auto_certify_small_k(
                    sieve_k=claim.sieve_k,
                    claimed_M_k=claim.claimed_M_k,
                    claim_regime=claim.regime,
                )

            if certified_override is None:
                if claim.sieve_k is None:
                    obstruction_msg = (
                        f"UNVERIFIED WITNESS: claimed_M_k={claim.claimed_M_k} specified without sieve_k; "
                        f"cannot verify against {self.witnesses_path}."
                    )
                elif requested_id is not None:
                    obstruction_msg = (
                        f"UNVERIFIED WITNESS: requested witness_id={requested_id!r} not found or does not "
                        f"certify k={claim.sieve_k} with M_k >= {claim.claimed_M_k} in {self.witnesses_path}."
                    )
                else:
                    obstruction_msg = (
                        f"UNVERIFIED WITNESS: no certified witness in {self.witnesses_path} backs "
                        f"k={claim.sieve_k} with M_k >= {claim.claimed_M_k}."
                    )

                self.harness.ledger.record(
                    claim_name=claim.name,
                    category="unverified_witness",
                    obstruction=obstruction_msg,
                    details={
                        "claim": asdict(claim),
                        "witnesses_path": str(self.witnesses_path),
                        "requested_witness_id": requested_id,
                    },
                )
                return RefereeVerdict(
                    status="REJECTED_UNVERIFIED_WITNESS",
                    claim_name=claim.name,
                    static_objections=[obstruction_msg],
                    kernel_result=None,
                    certified_M_k_override=None,
                    obstruction_category="unverified_witness",
                    minimal_obstruction=obstruction_msg,
                )

        verdict = super().review(claim)
        if certified_override is not None:
            verdict.certified_M_k_override = certified_override
        return verdict


# ---------------------------------------------------------------------------
# 2. Interactive JSON Step-by-Step Protocol (TrackBStepper)
# ---------------------------------------------------------------------------


class TrackBStepper:
    """Interactive JSON step-by-step protocol for external agents (Neon, subagents, LLM scripts)."""

    @staticmethod
    def get_context(
        goal: str,
        ledger_path: str | Path,
        witnesses_path: str | Path | None = None,
        max_obstructions: int = 20,
    ) -> dict[str, Any]:
        ledger = ObstructionLedger(ledger_path)
        all_obstructions = ledger.load_all()
        if max_obstructions <= 0:
            recent_obstructions: list[dict[str, Any]] = []
        else:
            recent_obstructions = all_obstructions[-max_obstructions:]

        witness_records = load_witnesses(witnesses_path)
        available_witnesses = summarize_witnesses(witness_records)

        return {
            "goal": goal,
            "available_regimes": {
                name: {
                    "description": info["description"],
                    "constraints": list(info["constraints"]),
                }
                for name, info in REGIME_AXIOMS.items()
            },
            "recent_obstructions": recent_obstructions,
            "available_witnesses": available_witnesses,
            "proof_step_claim_schema": PROOF_STEP_CLAIM_SCHEMA,
        }

    @staticmethod
    def submit_step(
        claim_data: dict[str, Any],
        ledger_path: str | Path,
        witnesses_path: str | Path | None = None,
        require_witness: bool = True,
        use_cli_subprocess: bool = False,
        allow_conditional: bool = True,
    ) -> dict[str, Any]:
        claim = validate_proof_step_claim(claim_data)
        harness = HL1Harness(ledger_path=ledger_path)
        referee = WitnessEnforcedReferee(
            harness=harness,
            witnesses_path=witnesses_path if witnesses_path is not None else "witnesses.jsonl",
            require_witness_for_M_k=require_witness,
            auto_certify_small_k=False,
            use_cli_subprocess=use_cli_subprocess,
            allow_conditional=allow_conditional,
        )
        verdict = referee.review(claim)
        ledger_count = len(harness.ledger.load_all())
        next_action = (
            "DONE"
            if verdict.status in ("ACCEPTED", "ACCEPTED_CONDITIONAL")
            else "REFRAME_AND_RETRY"
        )
        return {
            "verdict": verdict.to_dict(),
            "ledger_count": ledger_count,
            "next_action": next_action,
        }


# ---------------------------------------------------------------------------
# 3. LLM Prompt Formatting Helpers & ExternalCommandBackend
# ---------------------------------------------------------------------------


def format_decomposer_prompt(
    goal: str,
    obstructions: list[dict[str, Any]],
    history: list[TrackBRound] | list[dict[str, Any]],
    last_reframing: ReframingProposal | dict[str, Any] | None = None,
    available_witnesses: list[dict[str, Any]] | None = None,
) -> str:
    """Format a clean, structured prompt for an LLM Decomposer emitting ProofStepClaim JSON."""
    regimes_text = "\n".join(
        f"  - {name}: {info['description']} ({', '.join(info['constraints'])})"
        for name, info in REGIME_AXIOMS.items()
    )
    recent_obs = obstructions[-10:] if obstructions else []
    obs_text = (
        json.dumps(recent_obs, indent=2) if recent_obs else "[]"
    )
    history_dicts = [
        r.to_dict() if isinstance(r, TrackBRound) else r for r in history[-5:]
    ]
    history_text = json.dumps(history_dicts, indent=2) if history_dicts else "[]"
    reframing_dict = (
        last_reframing.to_dict()
        if isinstance(last_reframing, ReframingProposal)
        else last_reframing
    )
    reframing_text = json.dumps(reframing_dict, indent=2) if reframing_dict else "null"
    witnesses_text = (
        json.dumps(available_witnesses, indent=2) if available_witnesses else "[]"
    )
    schema_text = json.dumps(PROOF_STEP_CLAIM_SCHEMA, indent=2)

    return (
        "You are the Track B Decomposer for the First Hardy-Littlewood verification harness.\n"
        "Emit ONLY a single valid JSON object matching the ProofStepClaim schema below.\n"
        "Do not include markdown fences or prose outside the JSON object.\n\n"
        f"GOAL:\n{goal}\n\n"
        f"AVAILABLE REGIMES:\n{regimes_text}\n\n"
        f"AVAILABLE CERTIFIED WITNESSES (required if setting claimed_M_k):\n{witnesses_text}\n\n"
        f"RECENT OBSTRUCTIONS:\n{obs_text}\n\n"
        f"RECENT ROUND HISTORY:\n{history_text}\n\n"
        f"LAST REFRAMING PROPOSAL:\n{reframing_text}\n\n"
        f"REQUIRED JSON SCHEMA (ProofStepClaim):\n{schema_text}\n"
    )


def format_reframer_prompt(
    goal: str,
    failed_claim: ProofStepClaim | dict[str, Any],
    verdict: RefereeVerdict | dict[str, Any],
    obstructions: list[dict[str, Any]],
    available_witnesses: list[dict[str, Any]] | None = None,
) -> str:
    """Format a clean, structured prompt for an LLM Cross-Domain Reframer emitting ReframingProposal JSON."""
    claim_dict = asdict(failed_claim) if isinstance(failed_claim, ProofStepClaim) else failed_claim
    verdict_dict = verdict.to_dict() if isinstance(verdict, RefereeVerdict) else verdict
    recent_obs = obstructions[-10:] if obstructions else []
    witnesses_text = (
        json.dumps(available_witnesses, indent=2) if available_witnesses else "[]"
    )
    schema_text = json.dumps(REFRAMING_PROPOSAL_SCHEMA, indent=2)

    return (
        "You are the Track B Cross-Domain Reframer for the First Hardy-Littlewood verification harness.\n"
        "Analyze the Hostile Referee's rejection and propose a concrete mathematical reframing.\n"
        "Emit ONLY a single valid JSON object matching the ReframingProposal schema below.\n"
        "Do not include markdown fences or prose outside the JSON object.\n\n"
        f"GOAL:\n{goal}\n\n"
        f"FAILED CLAIM:\n{json.dumps(claim_dict, indent=2)}\n\n"
        f"REFEREE VERDICT:\n{json.dumps(verdict_dict, indent=2)}\n\n"
        f"AVAILABLE CERTIFIED WITNESSES:\n{witnesses_text}\n\n"
        f"RECENT OBSTRUCTIONS:\n{json.dumps(recent_obs, indent=2)}\n\n"
        f"REQUIRED JSON SCHEMA (ReframingProposal):\n{schema_text}\n"
    )


class ExternalCommandBackend:
    """TrackBBackend that delegates decompose/reframe to an external CLI/agent via strict stdin/stdout JSON."""

    def __init__(
        self,
        command: Sequence[str] | str,
        max_retries: int = 2,
        timeout_seconds: float | None = 120.0,
        witnesses_path: str | Path | None = None,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
    ):
        if isinstance(command, str):
            self.command: list[str] = shlex.split(command)
        else:
            self.command = [str(part) for part in command]
        if not self.command:
            raise ValueError("ExternalCommandBackend requires a non-empty command.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")

        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.witnesses_path = Path(witnesses_path) if witnesses_path is not None else None
        self.env = env
        self.cwd = str(cwd) if cwd is not None else None

    def _invoke_with_retries(
        self,
        role: str,
        base_payload: dict[str, Any],
        validator: Any,
    ) -> Any:
        last_error: str | None = None
        last_stdout: str = ""

        for attempt in range(self.max_retries + 1):
            payload = dict(base_payload)
            if attempt > 0:
                payload["retry_attempt"] = attempt
                payload["validation_error"] = last_error
                payload["previous_output"] = last_stdout

            request_obj = {"role": role, "payload": payload}
            request_json = json.dumps(request_obj)

            try:
                proc = subprocess.run(
                    self.command,
                    input=request_json,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=self.timeout_seconds,
                    env=self.env,
                    cwd=self.cwd,
                )
            except subprocess.TimeoutExpired as exc:
                last_error = f"External command timed out after {self.timeout_seconds}s: {exc}"
                last_stdout = ""
                continue

            last_stdout = proc.stdout or ""
            if proc.returncode != 0:
                last_error = (
                    f"External command exited with code {proc.returncode}: "
                    f"{(proc.stderr or '').strip()}"
                )
                continue

            raw_text = last_stdout.strip()
            if not raw_text:
                last_error = "External command produced empty stdout (expected strict JSON)."
                continue

            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                last_error = f"Malformed JSON on stdout: {exc}"
                continue

            try:
                return validator(parsed)
            except ValueError as exc:
                last_error = f"Schema validation error: {exc}"
                continue

        raise ExternalBackendError(
            f"ExternalCommandBackend ({role}) failed after {self.max_retries + 1} attempt(s). "
            f"Last error: {last_error}"
        )

    def decompose(
        self,
        goal: str,
        obstructions: list[dict[str, Any]],
        history: list[TrackBRound],
        last_reframing: ReframingProposal | None,
    ) -> ProofStepClaim:
        witnesses = summarize_witnesses(load_witnesses(self.witnesses_path))
        history_dicts = [r.to_dict() for r in history]
        last_reframing_dict = last_reframing.to_dict() if last_reframing is not None else None
        prompt = format_decomposer_prompt(
            goal=goal,
            obstructions=obstructions,
            history=history_dicts,
            last_reframing=last_reframing_dict,
            available_witnesses=witnesses,
        )
        payload: dict[str, Any] = {
            "goal": goal,
            "obstructions": obstructions,
            "history": history_dicts,
            "last_reframing": last_reframing_dict,
            "available_regimes": {
                name: {
                    "description": info["description"],
                    "constraints": list(info["constraints"]),
                }
                for name, info in REGIME_AXIOMS.items()
            },
            "available_witnesses": witnesses,
            "prompt": prompt,
            "schema": PROOF_STEP_CLAIM_SCHEMA,
        }
        return self._invoke_with_retries(
            role="decomposer",
            base_payload=payload,
            validator=validate_proof_step_claim,
        )

    def reframe(
        self,
        goal: str,
        failed_claim: ProofStepClaim,
        verdict: RefereeVerdict,
        obstructions: list[dict[str, Any]],
    ) -> ReframingProposal:
        witnesses = summarize_witnesses(load_witnesses(self.witnesses_path))
        claim_dict = asdict(failed_claim)
        verdict_dict = verdict.to_dict()
        prompt = format_reframer_prompt(
            goal=goal,
            failed_claim=claim_dict,
            verdict=verdict_dict,
            obstructions=obstructions,
            available_witnesses=witnesses,
        )
        payload: dict[str, Any] = {
            "goal": goal,
            "failed_claim": claim_dict,
            "verdict": verdict_dict,
            "obstructions": obstructions,
            "available_regimes": {
                name: {
                    "description": info["description"],
                    "constraints": list(info["constraints"]),
                }
                for name, info in REGIME_AXIOMS.items()
            },
            "available_witnesses": witnesses,
            "prompt": prompt,
            "schema": REFRAMING_PROPOSAL_SCHEMA,
        }
        return self._invoke_with_retries(
            role="reframer",
            base_payload=payload,
            validator=validate_reframing_proposal,
        )
