"""Phase 5 Workstream 3: Persistent Obstruction Graph & Autonomous Research Campaign Runner."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl1_harness.circle_method import CircleMethodConfig
from hl1_harness.dichotomy_checker import heath_brown_gap_preset
from hl1_harness.dispersion_axioms import DispersionClaim
from hl1_harness.exponent_checker import ProofStepClaim
from hl1_harness.harman_sieve import HarmanSieveEvaluator
from hl1_harness.harness import HL1Harness
from hl1_harness.high_precision_sieve import EngelsmaTupleSearcher
from hl1_harness.polymath8b_sieve import PiecewiseRadialSieve, Polymath8bSieve
from hl1_harness.track_b import (
    HeuristicANTBackend,
    ObstructionDrivenProofLoop,
    RefereeVerdict,
    ReframingProposal,
    TrackBBackend,
    TrackBRound,
)
from hl1_harness.witness_registry import render_frontier_html

VALID_NODE_TYPES: tuple[str, ...] = (
    "goal",
    "hypothesis",
    "obstruction",
    "reframing",
    "witness",
)

VALID_EDGE_TYPES: tuple[str, ...] = (
    "decomposed_to",
    "blocked_by",
    "reframed_to",
    "certified_by",
)

VALID_ROUTES: tuple[str, ...] = (
    "harman",
    "dispersion",
    "circle",
    "chowla",
    "dichotomy",
    "sieve_frontier",
    "track_b",
)

_CLAIM_SEMANTIC_KEYS: tuple[str, ...] = (
    "regime",
    "variables",
    "constraints",
    "sieve_k",
    "target_primes_m",
    "claimed_M_k",
    "uses_parity_breaking_input",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _sha256_hex(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _normalize_claim_dict(claim_dict: dict[str, Any] | ProofStepClaim) -> dict[str, Any]:
    """Normalize a ProofStepClaim or claim dict to its canonical mathematical semantics."""
    raw = asdict(claim_dict) if isinstance(claim_dict, ProofStepClaim) else dict(claim_dict)
    if any(k in raw for k in _CLAIM_SEMANTIC_KEYS):
        variables = raw.get("variables")
        norm_vars = sorted({str(v).strip() for v in variables}) if isinstance(variables, list) else ["theta"]
        constraints = raw.get("constraints")
        norm_constraints = (
            sorted(" ".join(str(c).split()) for c in constraints)
            if isinstance(constraints, list)
            else []
        )
        claimed_m = raw.get("claimed_M_k")
        norm_m = round(float(claimed_m), 6) if claimed_m is not None else None
        return {
            "regime": str(raw.get("regime", "unconditional_BV")),
            "variables": norm_vars,
            "constraints": norm_constraints,
            "sieve_k": int(raw["sieve_k"]) if raw.get("sieve_k") is not None else None,
            "target_primes_m": (
                int(raw["target_primes_m"]) if raw.get("target_primes_m") is not None else None
            ),
            "claimed_M_k": norm_m,
            "uses_parity_breaking_input": bool(raw.get("uses_parity_breaking_input", False)),
        }

    # Generic dict fallback: ignore cosmetic/volatile fields if substantive keys exist.
    volatile = {"timestamp", "name", "notes"}
    filtered = {k: v for k, v in raw.items() if k not in volatile}
    return filtered if filtered else raw


# ---------------------------------------------------------------------------
# 1. Persistent Obstruction Graph
# ---------------------------------------------------------------------------


class ObstructionGraph:
    """Persistent JSON graph of goals, hypotheses, obstructions, reframings, and witnesses.

    Provides deterministic SHA-256 node fingerprinting and dead-end deduplication so
    autonomous campaigns never re-submit already-refuted claims across rounds or sessions.
    """

    def __init__(self, path: str | Path = "campaign_graph.json"):
        self.path = Path(path)
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._edge_keys: set[tuple[str, str, str]] = set()
        self.failed_fingerprints: dict[str, dict[str, Any]] = {}
        self.dead_ends_avoided: int = 0

    @staticmethod
    def fingerprint_claim(claim_dict: dict[str, Any] | ProofStepClaim) -> str:
        """Compute deterministic SHA-256 fingerprint of a claim's canonical mathematical content."""
        return _sha256_hex(_normalize_claim_dict(claim_dict))

    def has_failed_fingerprint(self, claim_dict: dict[str, Any] | ProofStepClaim) -> bool:
        """Return True if an equivalent claim has already been refuted in this graph."""
        fp = self.fingerprint_claim(claim_dict)
        return fp in self.failed_fingerprints

    def get_failed_record(self, claim_dict: dict[str, Any] | ProofStepClaim) -> dict[str, Any] | None:
        """Return stored obstruction metadata for a previously failed claim, if present."""
        fp = self.fingerprint_claim(claim_dict)
        return self.failed_fingerprints.get(fp)

    def mark_claim_failed(
        self,
        claim_dict: dict[str, Any] | ProofStepClaim,
        category: str = "unknown",
        obstruction: str = "",
        node_id: str | None = None,
    ) -> str:
        """Record a refuted claim's canonical fingerprint for cross-round/cross-session deduplication."""
        fp = self.fingerprint_claim(claim_dict)
        self.failed_fingerprints[fp] = {
            "fingerprint": fp,
            "category": str(category),
            "obstruction": str(obstruction),
            "node_id": node_id,
            "timestamp": _utc_now_iso(),
            "canonical_claim": _normalize_claim_dict(claim_dict),
        }
        return fp

    def record_dead_end_avoided(self, claim_dict: dict[str, Any] | ProofStepClaim | None = None) -> int:
        """Increment counter when a previously refuted claim is intercepted before re-submission."""
        self.dead_ends_avoided += 1
        if claim_dict is not None:
            fp = self.fingerprint_claim(claim_dict)
            if fp in self.failed_fingerprints:
                rec = self.failed_fingerprints[fp]
                rec["avoided_count"] = int(rec.get("avoided_count", 0)) + 1
        return self.dead_ends_avoided

    def add_node(
        self,
        node_type: str,
        payload: dict[str, Any],
        status: str = "active",
        node_id: str | None = None,
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Add or update a typed node with a deterministic SHA-256 fingerprint ID."""
        if node_type not in VALID_NODE_TYPES:
            raise ValueError(f"Invalid node_type {node_type!r}. Must be one of {VALID_NODE_TYPES}.")

        fp = fingerprint or _sha256_hex({"node_type": node_type, "payload": payload})
        nid = node_id or f"{node_type}:{fp[:16]}"
        now = _utc_now_iso()

        if nid in self.nodes:
            existing = self.nodes[nid]
            existing["status"] = status
            existing["payload"] = dict(payload)
            existing["updated_at"] = now
            return existing

        node = {
            "id": nid,
            "node_type": node_type,
            "fingerprint": fp,
            "timestamp": now,
            "status": status,
            "payload": dict(payload),
        }
        self.nodes[nid] = node
        return node

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a directed edge between two nodes (deduplicated by source, target, edge_type)."""
        if edge_type not in VALID_EDGE_TYPES:
            raise ValueError(f"Invalid edge_type {edge_type!r}. Must be one of {VALID_EDGE_TYPES}.")
        key = (source, target, edge_type)
        if key in self._edge_keys:
            for existing in self.edges:
                if (existing["source"], existing["target"], existing["edge_type"]) == key:
                    return existing

        edge = {
            "source": source,
            "target": target,
            "edge_type": edge_type,
            "timestamp": _utc_now_iso(),
            "metadata": dict(metadata) if metadata else {},
        }
        self.edges.append(edge)
        self._edge_keys.add(key)
        return edge

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        return self.nodes.get(node_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "updated_at": _utc_now_iso(),
            "nodes": list(self.nodes.values()),
            "edges": list(self.edges),
            "failed_fingerprints": dict(self.failed_fingerprints),
            "dead_ends_avoided": self.dead_ends_avoided,
        }

    def save(self, path: str | Path | None = None) -> Path:
        """Persist the obstruction graph to JSON on disk."""
        target = Path(path) if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def load(self, path: str | Path | None = None) -> ObstructionGraph:
        """Load graph state from JSON on disk if it exists; returns self."""
        target = Path(path) if path is not None else self.path
        if not target.exists():
            return self

        data = json.loads(target.read_text(encoding="utf-8"))
        self.nodes = {}
        raw_nodes = data.get("nodes", [])
        if isinstance(raw_nodes, dict):
            for nid, node in raw_nodes.items():
                self.nodes[str(nid)] = dict(node)
        elif isinstance(raw_nodes, list):
            for node in raw_nodes:
                if isinstance(node, dict) and "id" in node:
                    self.nodes[str(node["id"])] = dict(node)

        self.edges = []
        self._edge_keys = set()
        for edge in data.get("edges", []):
            if isinstance(edge, dict) and {"source", "target", "edge_type"} <= set(edge.keys()):
                key = (str(edge["source"]), str(edge["target"]), str(edge["edge_type"]))
                if key not in self._edge_keys:
                    self.edges.append(dict(edge))
                    self._edge_keys.add(key)

        raw_failed = data.get("failed_fingerprints", {})
        self.failed_fingerprints = (
            {str(k): dict(v) for k, v in raw_failed.items()} if isinstance(raw_failed, dict) else {}
        )
        self.dead_ends_avoided = int(data.get("dead_ends_avoided", 0))

        # Ensure any failed hypothesis node is also reflected in failed_fingerprints.
        for nid, node in self.nodes.items():
            if node.get("node_type") == "hypothesis" and node.get("status") == "failed":
                payload = node.get("payload", {})
                if isinstance(payload, dict):
                    fp = self.fingerprint_claim(payload)
                    self.failed_fingerprints.setdefault(
                        fp,
                        {
                            "fingerprint": fp,
                            "category": "failed_hypothesis",
                            "obstruction": "",
                            "node_id": nid,
                            "timestamp": node.get("timestamp", _utc_now_iso()),
                            "canonical_claim": _normalize_claim_dict(payload),
                        },
                    )
        return self

    def summary(self) -> dict[str, Any]:
        """Return counts by node type, obstruction categories, and unique dead-ends avoided."""
        node_counts = Counter(str(n.get("node_type", "unknown")) for n in self.nodes.values())
        edge_counts = Counter(str(e.get("edge_type", "unknown")) for e in self.edges)
        obs_categories = Counter(
            str(n.get("payload", {}).get("category", "uncategorized"))
            for n in self.nodes.values()
            if n.get("node_type") == "obstruction"
        )
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_counts": {t: node_counts.get(t, 0) for t in VALID_NODE_TYPES},
            "edge_counts": {t: edge_counts.get(t, 0) for t in VALID_EDGE_TYPES},
            "obstruction_categories": dict(sorted(obs_categories.items(), key=lambda kv: (-kv[1], kv[0]))),
            "failed_fingerprints_count": len(self.failed_fingerprints),
            "unique_dead_ends_avoided": self.dead_ends_avoided,
            "dead_ends_avoided": self.dead_ends_avoided,
        }


# ---------------------------------------------------------------------------
# 2. Campaign Config & Report Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CampaignConfig:
    """Configuration for an autonomous multi-route HL1 / Twin Primes research campaign."""

    goal: str = "Prove Twin Primes / First Hardy-Littlewood Conjecture"
    routes: list[str] = field(default_factory=lambda: list(VALID_ROUTES))
    max_track_b_rounds: int = 4
    sieve_k: int = 3
    circle_x: int = 8192
    chowla_max_n: int = 20_000
    use_cli_subprocess: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        unknown = [r for r in self.routes if r not in VALID_ROUTES]
        if unknown:
            raise ValueError(
                f"Unknown campaign route(s): {unknown}. Valid routes are {list(VALID_ROUTES)}."
            )
        if self.max_track_b_rounds < 1:
            raise ValueError("max_track_b_rounds must be >= 1.")
        if self.sieve_k < 2:
            raise ValueError("sieve_k must be >= 2.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignReport:
    """Structured report produced by a ResearchCampaignRunner execution."""

    goal: str
    timestamp: str
    routes_executed: list[str]
    route_results: dict[str, Any]
    new_witnesses: list[str]
    new_obstructions: int
    dead_ends_avoided: int
    graph_summary: dict[str, Any]
    frontier_summary: dict[str, Any]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 3. Dead-End Deduplicating Track B Backend Adapter
# ---------------------------------------------------------------------------


class _GraphAwareTrackBBackend:
    """Wraps a TrackBBackend with ObstructionGraph dead-end deduplication.

    Before a ProofStepClaim reaches ObstructionDrivenProofLoop's HostileReferee,
    this adapter checks whether an equivalent claim has already been refuted in
    ObstructionGraph. If so, it intercepts the dead-end, invokes `reframe()` using
    the cached obstruction, and asks the backend for a novel claim instead.
    """

    def __init__(
        self,
        inner: TrackBBackend,
        graph: ObstructionGraph,
        max_skip_attempts: int = 3,
    ):
        self.inner = inner
        self.graph = graph
        self.max_skip_attempts = max_skip_attempts
        self.avoided_in_run: int = 0
        self.intercepted_reframings: list[dict[str, Any]] = []

    def decompose(
        self,
        goal: str,
        obstructions: list[dict[str, Any]],
        history: list[TrackBRound],
        last_reframing: ReframingProposal | None,
    ) -> ProofStepClaim:
        active_reframing = last_reframing
        claim = self.inner.decompose(
            goal=goal,
            obstructions=obstructions,
            history=history,
            last_reframing=active_reframing,
        )

        for _ in range(self.max_skip_attempts):
            if not self.graph.has_failed_fingerprint(claim):
                return claim

            self.avoided_in_run += 1
            self.graph.record_dead_end_avoided(claim)
            cached = self.graph.get_failed_record(claim) or {}
            cached_verdict = RefereeVerdict(
                status="REJECTED_PARITY"
                if cached.get("category") == "parity_barrier"
                else "REJECTED_EXPONENT",
                claim_name=claim.name,
                static_objections=[],
                kernel_result=None,
                obstruction_category=str(cached.get("category", "cached_dead_end")),
                minimal_obstruction=str(
                    cached.get("obstruction", "Previously refuted claim in ObstructionGraph.")
                ),
            )
            active_reframing = self.inner.reframe(
                goal=goal,
                failed_claim=claim,
                verdict=cached_verdict,
                obstructions=obstructions,
            )
            self.intercepted_reframings.append(
                {
                    "avoided_claim": asdict(claim),
                    "cached_obstruction": cached,
                    "reframing": active_reframing.to_dict(),
                }
            )
            claim = self.inner.decompose(
                goal=goal,
                obstructions=obstructions,
                history=history,
                last_reframing=active_reframing,
            )

        return claim

    def reframe(
        self,
        goal: str,
        failed_claim: ProofStepClaim,
        verdict: RefereeVerdict,
        obstructions: list[dict[str, Any]],
    ) -> ReframingProposal:
        # Mark the failed claim immediately so subsequent rounds in the same run also avoid it.
        self.graph.mark_claim_failed(
            failed_claim,
            category=verdict.obstruction_category or "unknown",
            obstruction=verdict.minimal_obstruction or "",
        )
        return self.inner.reframe(
            goal=goal,
            failed_claim=failed_claim,
            verdict=verdict,
            obstructions=obstructions,
        )


# ---------------------------------------------------------------------------
# 4. Autonomous Research Campaign Runner
# ---------------------------------------------------------------------------


class ResearchCampaignRunner:
    """Orchestrates multi-route HL1 / Twin Primes research campaigns with persistent graph memory."""

    def __init__(
        self,
        output_dir: str | Path = ".",
        harness: HL1Harness | None = None,
        graph_path: str | Path | None = None,
        ledger_path: str | Path | None = None,
        witnesses_path: str | Path | None = None,
        track_b_backend: TrackBBackend | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.graph_path = Path(graph_path) if graph_path is not None else self.output_dir / "campaign_graph.json"
        resolved_ledger = Path(ledger_path) if ledger_path is not None else self.output_dir / "obstructions.jsonl"
        resolved_witnesses = (
            Path(witnesses_path) if witnesses_path is not None else self.output_dir / "witnesses.jsonl"
        )
        self.harness = harness or HL1Harness(
            ledger_path=resolved_ledger,
            witnesses_path=resolved_witnesses,
        )
        self.graph = ObstructionGraph(self.graph_path).load()
        self.track_b_backend = track_b_backend

    # ------------------------------------------------------------------
    # Route Handlers
    # ------------------------------------------------------------------

    def _run_harman(self, goal_node_id: str) -> dict[str, Any]:
        chen_spec = HarmanSieveEvaluator.chen_baseline_spec()
        twin_spec = HarmanSieveEvaluator.twin_primes_naive_spec()
        chen_res = self.harness.evaluate_harman(chen_spec)
        twin_res = self.harness.evaluate_harman(twin_spec)

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "harman",
                "chen_target": chen_spec.name,
                "twin_target": twin_spec.name,
                "chen_net_lower_bound": chen_res.net_lower_bound,
                "twin_net_lower_bound": twin_res.net_lower_bound,
            },
            status="failed" if twin_res.deficit_to_zero > 0 else "accepted",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "harman"})

        if not twin_res.legal or twin_res.deficit_to_zero > 0:
            category = "harman_illegal_spec" if not twin_res.legal else "harman_buchstab_deficit"
            obs_node = self.graph.add_node(
                node_type="obstruction",
                payload={
                    "route": "harman",
                    "claim_name": twin_spec.name,
                    "category": category,
                    "net_lower_bound": twin_res.net_lower_bound,
                    "deficit_to_zero": twin_res.deficit_to_zero,
                    "diagnostics": list(twin_res.diagnostics),
                },
                status="recorded",
            )
            self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"route": "harman"})

        return {
            "chen_baseline": chen_res.to_dict(),
            "twin_primes_naive": twin_res.to_dict(),
        }

    def _run_dispersion(self, goal_node_id: str) -> dict[str, Any]:
        claims = [
            DispersionClaim(name="campaign_bfi_bilinear", regime="BFI_bilinear"),
            DispersionClaim(name="campaign_polymath8a", regime="Polymath8a_TypeI_II_III"),
            DispersionClaim(name="campaign_maynard_trilinear_ap", regime="Maynard_trilinear_AP"),
        ]
        results: dict[str, dict[str, Any]] = {}
        best_theta: float | None = None
        best_regime: str | None = None

        for claim in claims:
            res = self.harness.verify_dispersion(claim)
            results[claim.regime] = res.to_dict()
            if res.feasible and res.optimal_theta is not None:
                if best_theta is None or res.optimal_theta > best_theta:
                    best_theta = res.optimal_theta
                    best_regime = claim.regime

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "dispersion",
                "regimes_evaluated": [c.regime for c in claims],
                "best_regime": best_regime,
                "best_optimal_theta": best_theta,
            },
            status="accepted" if best_theta is not None else "failed",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "dispersion"})

        if best_theta is not None and best_theta < 1.0:
            obs_node = self.graph.add_node(
                node_type="obstruction",
                payload={
                    "route": "dispersion",
                    "category": "dispersion_theta_ceiling",
                    "best_regime": best_regime,
                    "best_optimal_theta": best_theta,
                    "gap_to_eh": round(1.0 - best_theta, 6),
                },
                status="recorded",
            )
            self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"route": "dispersion"})

        return {
            "regimes": results,
            "best_regime": best_regime,
            "best_optimal_theta": best_theta,
        }

    def _run_circle(self, config: CampaignConfig, goal_node_id: str) -> dict[str, Any]:
        circle_cfg = CircleMethodConfig(x=config.circle_x)
        comp = self.harness.run_circle_method(circle_cfg)
        vm = comp.von_mangoldt

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "circle",
                "x": config.circle_x,
                "parseval_barrier_ratio": comp.parseval_barrier_ratio,
                "phase_cancellation_ratio": vm.phase_cancellation_ratio,
                "major_to_hl1_ratio": vm.major_to_hl1_ratio,
            },
            status="failed" if comp.parseval_barrier_ratio > 1.0 else "accepted",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "circle"})

        if comp.parseval_barrier_ratio > 1.0:
            obs_node = self.graph.add_node(
                node_type="obstruction",
                payload={
                    "route": "circle",
                    "category": "circle_l2_parseval_wall",
                    "x": config.circle_x,
                    "parseval_barrier_ratio": comp.parseval_barrier_ratio,
                    "minor_arc_l2_wall": vm.minor_arc_l2_wall,
                    "phase_cancellation_ratio": vm.phase_cancellation_ratio,
                },
                status="recorded",
            )
            self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"route": "circle"})

        return comp.to_dict()

    def _run_chowla(self, config: CampaignConfig, goal_node_id: str) -> dict[str, Any]:
        short_h = min(500, max(50, config.chowla_max_n // 40))
        suite = self.harness.run_chowla_suite(max_n=config.chowla_max_n, shift_h=2, H=short_h)

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "chowla",
                "max_n": config.chowla_max_n,
                "chowla_2pt_correlation": suite["chowla_2pt"].get("correlation"),
                "mr_mean_abs_average": suite["matomaki_radziwill"].get("mean_abs_average"),
            },
            status="active",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "chowla"})
        return suite

    def _run_dichotomy(self, goal_node_id: str) -> dict[str, Any]:
        claim = heath_brown_gap_preset()
        res = self.harness.verify_dichotomy(claim)

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "dichotomy",
                "claim_name": claim.name,
                "exhaustive": res.exhaustive,
                "dichotomy_valid": res.dichotomy_valid,
            },
            status="accepted" if res.dichotomy_valid else "failed",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "dichotomy"})

        if not res.dichotomy_valid:
            cat = "dichotomy_gap" if not res.exhaustive else "dichotomy_unsound"
            obs_node = self.graph.add_node(
                node_type="obstruction",
                payload={
                    "route": "dichotomy",
                    "claim_name": claim.name,
                    "category": cat,
                    "gap_witness": res.gap_witness,
                    "diagnostics": list(res.diagnostics),
                },
                status="recorded",
            )
            self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"route": "dichotomy"})

        return res.to_dict()

    def _run_sieve_frontier(
        self,
        config: CampaignConfig,
        goal_node_id: str,
    ) -> tuple[dict[str, Any], str]:
        k = config.sieve_k
        if k <= 5:
            sieve_eval = Polymath8bSieve(k=k, degree=2, eps=None, piecewise_cap=True).optimize_certified()
            ansatz_type = f"polymath8b_{sieve_eval.support}_deg{sieve_eval.degree}"
            regime = "Generalized_EH" if sieve_eval.beats_eh_threshold else "unconditional_BV"
        else:
            sieve_eval = PiecewiseRadialSieve(k=k, degree=2).optimize_certified()
            ansatz_type = f"piecewise_radial_deg{sieve_eval.degree}"
            regime = "unconditional_BV" if sieve_eval.beats_bv_threshold else "Elliott_Halberstam"

        tuple_res = EngelsmaTupleSearcher(k=k, seed=config.seed).search(iterations=200, restarts=2)

        witness_rec = self.harness.witnesses.record(
            k=k,
            ansatz_type=ansatz_type,
            M_k_exact=sieve_eval.M_k_exact,
            M_k_float=sieve_eval.M_k_float,
            h_tuple=tuple_res.best_tuple,
            diameter=tuple_res.diameter,
            singular_series=tuple_res.singular_series,
            regime=regime,
            basis_labels=sieve_eval.basis_labels,
            coefficients_exact=sieve_eval.coefficients_exact,
            beats_bv_threshold=sieve_eval.beats_bv_threshold,
            beats_eh_threshold=sieve_eval.beats_eh_threshold,
            metadata={"route": "sieve_frontier", "seed": config.seed},
        )

        hyp_node = self.graph.add_node(
            node_type="hypothesis",
            payload={
                "route": "sieve_frontier",
                "k": k,
                "ansatz_type": ansatz_type,
                "M_k_float": sieve_eval.M_k_float,
                "diameter": tuple_res.diameter,
            },
            status="certified",
        )
        self.graph.add_edge(goal_node_id, hyp_node["id"], "decomposed_to", {"route": "sieve_frontier"})

        witness_node = self.graph.add_node(
            node_type="witness",
            payload={
                "witness_id": witness_rec.witness_id,
                "k": witness_rec.k,
                "ansatz_type": witness_rec.ansatz_type,
                "M_k_exact": witness_rec.M_k_exact,
                "M_k_float": witness_rec.M_k_float,
                "diameter": witness_rec.diameter,
                "h_tuple": witness_rec.h_tuple,
                "beats_bv_threshold": witness_rec.beats_bv_threshold,
                "beats_eh_threshold": witness_rec.beats_eh_threshold,
            },
            status="certified",
            node_id=f"witness:{witness_rec.witness_id}",
            fingerprint=witness_rec.sha256,
        )
        self.graph.add_edge(hyp_node["id"], witness_node["id"], "certified_by", {"route": "sieve_frontier"})

        return (
            {
                "sieve": sieve_eval.to_dict(),
                "tuple": tuple_res.to_dict(),
                "witness": witness_rec.to_dict(),
            },
            witness_rec.witness_id,
        )

    def _run_track_b(self, config: CampaignConfig, goal_node_id: str) -> tuple[dict[str, Any], int]:
        inner_backend: TrackBBackend = self.track_b_backend or HeuristicANTBackend()
        wrapped_backend = _GraphAwareTrackBBackend(inner=inner_backend, graph=self.graph)
        loop = ObstructionDrivenProofLoop(
            harness=self.harness,
            backend=wrapped_backend,
            use_cli_subprocess=config.use_cli_subprocess,
            allow_conditional=True,
        )
        tb_res = loop.run(goal=config.goal, max_rounds=config.max_track_b_rounds)

        # Record any intercepted reframings (from avoided dead-ends) in the graph.
        for item in wrapped_backend.intercepted_reframings:
            ref_payload = item["reframing"]
            ref_node = self.graph.add_node(
                node_type="reframing",
                payload=ref_payload,
                status="applied",
            )
            cached_node_id = item.get("cached_obstruction", {}).get("node_id")
            if cached_node_id and self.graph.get_node(str(cached_node_id)) is not None:
                self.graph.add_edge(str(cached_node_id), ref_node["id"], "reframed_to", {"cached": True})

        # Record every executed Track B round into ObstructionGraph.
        for rnd in tb_res.rounds:
            claim_dict = rnd.claim
            verdict_dict = rnd.verdict
            v_status = str(verdict_dict.get("status", ""))
            claim_fp = ObstructionGraph.fingerprint_claim(claim_dict)

            if v_status == "ACCEPTED":
                h_status = "accepted"
            elif v_status == "ACCEPTED_CONDITIONAL":
                h_status = "accepted_conditional"
            else:
                h_status = "failed"

            hyp_node = self.graph.add_node(
                node_type="hypothesis",
                payload=claim_dict,
                status=h_status,
                fingerprint=claim_fp,
            )
            self.graph.add_edge(
                goal_node_id,
                hyp_node["id"],
                "decomposed_to",
                {"route": "track_b", "round_index": rnd.round_index},
            )

            if h_status == "failed":
                category = str(verdict_dict.get("obstruction_category") or "track_b_rejection")
                minimal_obs = str(verdict_dict.get("minimal_obstruction") or "")
                obs_node = self.graph.add_node(
                    node_type="obstruction",
                    payload={
                        "route": "track_b",
                        "claim_name": claim_dict.get("name", ""),
                        "category": category,
                        "obstruction": minimal_obs,
                        "verdict_status": v_status,
                    },
                    status="recorded",
                )
                self.graph.add_edge(hyp_node["id"], obs_node["id"], "blocked_by", {"route": "track_b"})
                self.graph.mark_claim_failed(
                    claim_dict,
                    category=category,
                    obstruction=minimal_obs,
                    node_id=obs_node["id"],
                )

                if rnd.reframing is not None:
                    ref_node = self.graph.add_node(
                        node_type="reframing",
                        payload=rnd.reframing,
                        status="proposed",
                    )
                    self.graph.add_edge(obs_node["id"], ref_node["id"], "reframed_to", {"route": "track_b"})

        tb_dict = tb_res.to_dict()
        tb_dict["dead_ends_avoided"] = wrapped_backend.avoided_in_run
        return tb_dict, wrapped_backend.avoided_in_run

    # ------------------------------------------------------------------
    # Recommendations Builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_recommendations(
        route_results: dict[str, Any],
        frontier_summary: dict[str, Any],
        dead_ends_avoided: int,
    ) -> list[str]:
        recs: list[str] = []

        if "harman" in route_results:
            twin = route_results["harman"].get("twin_primes_naive", {})
            deficit = twin.get("deficit_to_zero")
            if isinstance(deficit, (int, float)) and deficit > 0:
                recs.append(
                    f"Harman Buchstab deficit remaining for Twin Primes under BV (theta=0.5): "
                    f"{deficit:.6f} (net_lower_bound={twin.get('net_lower_bound', 0.0):.6f}); "
                    f"closing this requires bilinear Type II coverage widening across [0.1, 0.5] "
                    f"or level of distribution theta > 1/2."
                )

        if "dichotomy" in route_results:
            dich = route_results["dichotomy"]
            if not dich.get("exhaustive", True):
                gw = dich.get("gap_witness") or {}
                se = gw.get("siegel_exp")
                se_str = f" (Z3 gap witness siegel_exp={se:.4f})" if isinstance(se, (int, float)) else ""
                recs.append(
                    f"Siegel-zero dichotomy leaves open gap (1, 3) on siegel_exp{se_str} between "
                    f"Page/Siegel-Walfisz (<= 1) and Heath-Brown 1983 (>= 3); target either "
                    f"improved zero-free regions or lowering Heath-Brown's exponent below 3."
                )

        if "dispersion" in route_results:
            disp = route_results["dispersion"]
            best_theta = disp.get("best_optimal_theta")
            best_regime = disp.get("best_regime")
            if isinstance(best_theta, (int, float)):
                recs.append(
                    f"Current dispersion frontier peaks at theta*={best_theta:.6f} ({best_regime}), "
                    f"leaving a gap of {max(0.0, 1.0 - best_theta):.6f} to full Elliott-Halberstam."
                )

        if "circle" in route_results:
            circ = route_results["circle"]
            ratio = circ.get("parseval_barrier_ratio")
            pcr = circ.get("von_mangoldt", {}).get("phase_cancellation_ratio")
            if isinstance(ratio, (int, float)):
                pcr_str = f", phase cancellation ratio={pcr:.4f}" if isinstance(pcr, (int, float)) else ""
                recs.append(
                    f"Circle method minor-arc L^2 Parseval wall is {ratio:.2f}x the HL1 main term"
                    f"{pcr_str}; overcoming this requires non-L^2 cancellation (bilinear/dispersion)."
                )

        if "sieve_frontier" in route_results:
            w = route_results["sieve_frontier"].get("witness", {})
            recs.append(
                f"Certified sieve witness {w.get('witness_id')} at k={w.get('k')}: "
                f"M_k={w.get('M_k_float', 0.0):.6f} with admissible diameter H(k)={w.get('diameter')} "
                f"(beats_eh={w.get('beats_eh_threshold')}, beats_bv={w.get('beats_bv_threshold')})."
            )
        elif frontier_summary.get("best_overall_M_k") is not None:
            recs.append(
                f"Best certified frontier witness so far achieves M_k={frontier_summary['best_overall_M_k']:.6f} "
                f"(EH gap={frontier_summary.get('best_eh_gap')}, BV gap={frontier_summary.get('best_bv_gap')})."
            )

        if dead_ends_avoided > 0:
            recs.append(
                f"ObstructionGraph dead-end deduplication bypassed {dead_ends_avoided} previously "
                f"refuted claim(s) without re-submitting them to Z3."
            )

        if not recs:
            recs.append("Run additional routes (harman, dichotomy, sieve_frontier, track_b) to map obstructions.")

        return recs

    # ------------------------------------------------------------------
    # Main Orchestrator
    # ------------------------------------------------------------------

    def run(
        self,
        config: CampaignConfig | None = None,
        write_outputs: bool = True,
    ) -> CampaignReport:
        """Execute all configured research routes, persist graph/reports, and return CampaignReport."""
        cfg = config or CampaignConfig()
        obstructions_before = len(self.harness.ledger.load_all())

        goal_node = self.graph.add_node(
            node_type="goal",
            payload={"goal": cfg.goal, "routes": list(cfg.routes)},
            status="active",
        )
        goal_node_id = goal_node["id"]

        route_results: dict[str, Any] = {}
        routes_executed: list[str] = []
        new_witnesses: list[str] = []
        dead_ends_avoided = 0

        for route in cfg.routes:
            if route == "harman":
                route_results["harman"] = self._run_harman(goal_node_id)
            elif route == "dispersion":
                route_results["dispersion"] = self._run_dispersion(goal_node_id)
            elif route == "circle":
                route_results["circle"] = self._run_circle(cfg, goal_node_id)
            elif route == "chowla":
                route_results["chowla"] = self._run_chowla(cfg, goal_node_id)
            elif route == "dichotomy":
                route_results["dichotomy"] = self._run_dichotomy(goal_node_id)
            elif route == "sieve_frontier":
                sf_res, witness_id = self._run_sieve_frontier(cfg, goal_node_id)
                route_results["sieve_frontier"] = sf_res
                new_witnesses.append(witness_id)
            elif route == "track_b":
                tb_res, avoided = self._run_track_b(cfg, goal_node_id)
                route_results["track_b"] = tb_res
                dead_ends_avoided += avoided
            routes_executed.append(route)

        new_obstructions = max(0, len(self.harness.ledger.load_all()) - obstructions_before)
        self.graph.save()

        frontier_summary = self.harness.frontier_summary()
        graph_summary = self.graph.summary()
        recommendations = self._build_recommendations(
            route_results=route_results,
            frontier_summary=frontier_summary,
            dead_ends_avoided=dead_ends_avoided,
        )

        report = CampaignReport(
            goal=cfg.goal,
            timestamp=_utc_now_iso(),
            routes_executed=routes_executed,
            route_results=route_results,
            new_witnesses=new_witnesses,
            new_obstructions=new_obstructions,
            dead_ends_avoided=dead_ends_avoided,
            graph_summary=graph_summary,
            frontier_summary=frontier_summary,
            recommendations=recommendations,
        )

        if write_outputs:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            render_frontier_html(frontier_summary, output_path=self.output_dir / "frontier.html")
            (self.output_dir / "campaign_report.json").write_text(
                json.dumps(report.to_dict(), indent=2),
                encoding="utf-8",
            )

        return report
