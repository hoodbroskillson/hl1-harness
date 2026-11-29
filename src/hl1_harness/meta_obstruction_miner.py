"""Phase 10 Workstream 5: Meta-Obstruction Miner & Structurally Safe Operator Synthesizer.

Mines persistent obstruction ledgers (`obstructions.jsonl`) and obstruction graphs
(`campaign_graph.json` / `ObstructionGraph`), clusters failures by canonical root cause,
extracts algebraic/geometric dead-end invariants (`DeadEndInvariant`), synthesizes
structurally safe search/mutation operators (`SafeOperatorLibrary`) that cannot emit
those dead-end classes by construction, and benchmarks search-space compression.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.exponent_checker import (
    ExponentFeasibilityChecker,
    ProofStepClaim,
    REGIME_AXIOMS,
)
from hl1_harness.harman_3d_trees import (
    Harman3DEvaluator,
    Harman3DRegion,
    Harman3DSpec,
    SUBPRODUCT_NAMES,
    _box2d_overlaps,
    build_disjoint_2d_gain_regions,
    check_3d_subproduct_legality,
)
from hl1_harness.harness import ObstructionLedger

REGIME_THETA_CAPS: dict[str, float] = {
    "unconditional_BV": 0.5,
    "Zhang_Polymath8a_smooth": 157.0 / 300.0,
    "Elliott_Halberstam": 1.0,
    "Generalized_EH": 1.0,
}


# ---------------------------------------------------------------------------
# 1. Data Structures: Records, Clusters, Invariants, Decisions
# ---------------------------------------------------------------------------


@dataclass
class ObstructionRecord:
    """Normalized obstruction record ingested from a ledger or ObstructionGraph."""

    source: str  # "ledger", "graph_node", "graph_fingerprint", "raw"
    category: str
    claim_name: str = ""
    regime: str = ""
    mode: str = ""
    obstruction: str = ""
    constraints: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    avoided_count: int = 0
    fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObstructionCluster:
    """Cluster of obstructions sharing a canonical algebraic/geometric root cause."""

    cluster_id: str
    canonical_cause: str
    category: str
    regimes: list[str]
    recurring_patterns: list[str]
    failure_count: int
    wasted_evaluations: int
    wasted_eval_ratio: float
    sample_messages: list[str]
    record_sources: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeadEndInvariant:
    """Extracted algebraic or geometric invariant forbidding a mined dead-end class."""

    invariant_id: str
    cluster_id: str
    category: str
    domain: str  # "claim", "harman_3d", "harman", "dichotomy", "dispersion", "general"
    description: str
    algebraic_condition: str
    enforcement_rule: str
    parameters: dict[str, Any] = field(default_factory=dict)
    support_count: int = 0
    wasted_eval_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PruneDecision:
    """Pre-flight branch pruning decision returned by `should_prune_search_branch`."""

    should_prune: bool
    reason: str
    matched_invariants: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.should_prune

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MiningReport:
    """Complete output of `MetaObstructionMiner.mine()`."""

    total_records: int
    total_wasted_evaluations: int
    clusters: list[ObstructionCluster]
    invariants: list[DeadEndInvariant]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "total_wasted_evaluations": self.total_wasted_evaluations,
            "clusters": [c.to_dict() for c in self.clusters],
            "invariants": [inv.to_dict() for inv in self.invariants],
        }

    def render_markdown(self) -> str:
        lines = [
            "# Meta-Obstruction Mining Report",
            "",
            f"- **Total Obstruction Records**: {self.total_records}",
            f"- **Total Wasted Evaluations**: {self.total_wasted_evaluations}",
            f"- **Distinct Root-Cause Clusters**: {len(self.clusters)}",
            f"- **Extracted Dead-End Invariants**: {len(self.invariants)}",
            "",
            "## Root-Cause Clusters",
            "",
            "| Cluster | Category | Failures | Wasted Evals | Wasted Ratio | Regimes |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
        for c in self.clusters:
            regimes_s = ", ".join(c.regimes) if c.regimes else "-"
            lines.append(
                f"| `{c.canonical_cause}` | `{c.category}` | {c.failure_count} | "
                f"{c.wasted_evaluations} | {c.wasted_eval_ratio:.1%} | {regimes_s} |"
            )
        lines.extend(
            [
                "",
                "## Extracted Dead-End Invariants",
                "",
                "| Invariant ID | Domain | Algebraic Condition | Enforcement Rule | Support |",
                "| :--- | :--- | :--- | :--- | ---: |",
            ]
        )
        for inv in self.invariants:
            lines.append(
                f"| `{inv.invariant_id}` | `{inv.domain}` | {inv.algebraic_condition} | "
                f"{inv.enforcement_rule} | {inv.support_count} |"
            )
        lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Canonical Root-Cause Classification & Invariant Extraction
# ---------------------------------------------------------------------------


def _eval_numeric_ast(node: ast.AST) -> float | None:
    """Safely evaluate a constant numeric AST expression (e.g. '1/2', '157/300', '0.6')."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        val = _eval_numeric_ast(node.operand)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_numeric_ast(node.left)
        right = _eval_numeric_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and abs(right) > 1e-15:
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
    return None


def _extract_theta_lower_bound(constraint: str) -> tuple[float | None, str | None]:
    """Return (bound_value, op_kind) if a constraint enforces theta >/>=/== val, else (None, None)."""
    try:
        tree = ast.parse(constraint.strip(), mode="eval")
    except SyntaxError:
        return None, None
    body = tree.body
    if not isinstance(body, ast.Compare) or len(body.ops) != 1:
        return None, None
    left = body.left
    right = body.comparators[0]
    op = body.ops[0]

    if isinstance(left, ast.Name) and left.id == "theta":
        val = _eval_numeric_ast(right)
        if val is None:
            return None, None
        if isinstance(op, ast.Gt):
            return val, ">"
        if isinstance(op, ast.GtE):
            return val, ">="
        if isinstance(op, ast.Eq):
            return val, "=="
    elif isinstance(right, ast.Name) and right.id == "theta":
        val = _eval_numeric_ast(left)
        if val is None:
            return None, None
        if isinstance(op, ast.Lt):
            return val, ">"
        if isinstance(op, ast.LtE):
            return val, ">="
        if isinstance(op, ast.Eq):
            return val, "=="
    return None, None


def _classify_canonical_cause(rec: ObstructionRecord) -> str:
    """Map an ObstructionRecord to its canonical algebraic/geometric root cause ID."""
    cat = rec.category.strip().lower()
    msg = rec.obstruction.lower()
    details = rec.details or {}

    # 1. 3D Harman obstructions
    if cat == "harman_3d_overlap_2d" or "overlapping 3d-vs-2d gain" in msg or "overlapping 2d gain" in msg:
        return "harman_3d_overlap_2d"
    if (
        cat == "harman_3d_illegal_subproduct"
        or "none of its 7 subproducts" in msg
        or "illegal 3d role-reversal" in msg
    ):
        return "harman_3d_illegal_subproduct"
    if (
        cat == "harman_3d_saturated_by_2d"
        or ("2*a_i" in msg and ">= m1" in msg)
        or "2d already covers" in msg
        or "2d already saturates" in msg
        or "no uncovered 3d region" in msg
    ):
        return "harman_3d_saturated_by_2d"

    # 2. Parity barrier (pure sieve at k=2, m=2 or parity-blind weights)
    canon_claim = details.get("canonical_claim", {})
    if isinstance(canon_claim, dict):
        if (
            canon_claim.get("sieve_k") == 2
            and canon_claim.get("target_primes_m") == 2
            and not canon_claim.get("uses_parity_breaking_input", False)
        ):
            return "parity_barrier_pure_sieve"
    if (
        cat in ("parity_barrier", "parity_blind_weight")
        or "parity barrier" in msg
        or "parity-blind" in msg
        or "m_2(f) < 2" in msg
    ):
        return "parity_barrier_pure_sieve"

    # 3. Bombieri-Vinogradov theta <= 0.5 cap
    if (
        cat == "exponent_infeasible"
        and (
            "unconditional_bv" in msg
            or "theta > 1/2" in msg
            or "theta > 0.5" in msg
            or rec.regime == "unconditional_BV"
        )
    ):
        return "bv_theta_cap"
    if rec.regime == "unconditional_BV":
        for c in rec.constraints:
            val, op_kind = _extract_theta_lower_bound(c)
            if val is not None and (
                (op_kind == ">" and val >= 0.5 - 1e-12)
                or (op_kind in (">=", "==") and val > 0.5 + 1e-12)
            ):
                return "bv_theta_cap"
    if "theta > 1/2" in msg or "theta > 0.5" in msg:
        return "bv_theta_cap"

    # 4. Other known HL1 harness obstruction categories
    if cat == "dichotomy_gap" or "dichotomy gap" in msg:
        return "dichotomy_gap"
    if cat == "harman_buchstab_deficit" or "buchstab deficit" in msg:
        return "harman_buchstab_deficit"
    if cat == "dispersion_theta_ceiling":
        return "dispersion_theta_ceiling"
    if cat == "inadmissible_tuple":
        return "inadmissible_tuple"
    if cat == "circle_l2_parseval_wall":
        return "circle_l2_parseval_wall"

    return cat or "unknown_obstruction"


def _extract_patterns(records: list[ObstructionRecord]) -> list[str]:
    """Extract recurring constraint, violation, or subproduct patterns from a cluster."""
    pattern_counts: Counter[str] = Counter()
    for r in records:
        for c in r.constraints:
            pattern_counts[f"constraint:{c}"] += 1
        violations = r.details.get("violations")
        if isinstance(violations, list):
            for v in violations[:3]:
                prefix = str(v).split(":")[0].strip()
                if prefix:
                    pattern_counts[f"violation:{prefix}"] += 1
        if r.mode:
            pattern_counts[f"mode:{r.mode}"] += 1
        if r.regime:
            pattern_counts[f"regime:{r.regime}"] += 1
    return [pat for pat, _ in pattern_counts.most_common(6)]


def _build_invariant_for_cluster(cluster: ObstructionCluster) -> DeadEndInvariant:
    """Synthesize a structured DeadEndInvariant from a clustered obstruction root cause."""
    cause = cluster.canonical_cause

    if cause == "parity_barrier_pure_sieve":
        return DeadEndInvariant(
            invariant_id="parity_barrier_pure_sieve",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="claim",
            description=(
                "Pure Maynard-Tao / Selberg sieving at k=2, m=2 cannot overcome Selberg's "
                "parity barrier (M_2(F) < 2 strictly on the simplex)."
            ),
            algebraic_condition="NOT (sieve_k == 2 AND target_primes_m == 2 AND NOT uses_parity_breaking_input)",
            enforcement_rule=(
                "Require uses_parity_breaking_input=True, or lift sieve_k >= 3 (k >= 5 under BV), "
                "or relax target to Chen P_2."
            ),
            parameters={
                "forbidden_k": 2,
                "forbidden_m": 2,
                "min_pure_sieve_k": 3,
                "require_parity_breaking_at_k2_m2": True,
            },
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "bv_theta_cap":
        return DeadEndInvariant(
            invariant_id="bv_theta_cap",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="claim",
            description=(
                "Unconditional Bombieri-Vinogradov strictly caps the level of distribution "
                "at theta <= 1/2; claims requiring theta > 0.5 are UNSAT under unconditional_BV."
            ),
            algebraic_condition="regime == 'unconditional_BV' => theta <= 0.5",
            enforcement_rule=(
                "Clamp theta <= 0.5 under unconditional_BV (or upgrade regime to "
                "Zhang_Polymath8a_smooth / Elliott_Halberstam)."
            ),
            parameters={
                "regime": "unconditional_BV",
                "theta_max": 0.5,
                "upgrade_regimes": ["Zhang_Polymath8a_smooth", "Elliott_Halberstam"],
            },
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "harman_3d_overlap_2d":
        return DeadEndInvariant(
            invariant_id="harman_3d_overlap_2d",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="harman_3d",
            description=(
                "A 3D role-reversal gain box whose (a1, a2) projection intersects an active 2D "
                "gain box double-counts 3D descendants of already-recovered 2D terms."
            ),
            algebraic_condition="(a1, a2)_3D INTERSECT union(active_2d_boxes) == EMPTY",
            enforcement_rule=(
                "Construct 3D boxes strictly inside the 2D set-complement of active_2d_boxes."
            ),
            parameters={
                "enforce_2d_disjointness": True,
                "tol": 1e-6,
            },
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "harman_3d_illegal_subproduct":
        return DeadEndInvariant(
            invariant_id="harman_3d_illegal_subproduct",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="harman_3d",
            description=(
                "A 3D role-reversal gain box is illegal if none of its 7 non-empty subproducts "
                "{a1, a2, a3, a1+a2, a1+a3, a2+a3, a1+a2+a3} lies completely inside [t_min, t_max]."
            ),
            algebraic_condition="EXISTS S in 2^{a1,a2,a3}\\empty : range(S) SUBSET [t_min, t_max]",
            enforcement_rule=(
                "Generate 3D boxes directly from valid subproduct-slice breakpoints inside [t_min, t_max]."
            ),
            parameters={
                "require_valid_7_subproduct": True,
                "subproducts": list(SUBPRODUCT_NAMES),
                "tol": 1e-6,
            },
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "harman_3d_saturated_by_2d":
        return DeadEndInvariant(
            invariant_id="harman_3d_saturated_by_2d",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="harman_3d",
            description=(
                "When 2 * alpha_I >= m_1 (equivalently 2 * sieve_alpha >= t_min), every pair "
                "(a1, a2) has a1 + a2 >= m_1, so 2D gains already saturate all legal 3D gain."
            ),
            algebraic_condition="2 * alpha_I < m_1 (equivalently 2 * sieve_alpha < t_min)",
            enforcement_rule="Prune 3D Harman search branch immediately whenever 2 * alpha_I >= m_1.",
            parameters={
                "prune_when_2_alpha_ge_t_min": True,
            },
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "dichotomy_gap":
        return DeadEndInvariant(
            invariant_id="dichotomy_gap",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="dichotomy",
            description=(
                "Siegel-zero vs. non-pretentious dichotomy leaves an uncovered gap between "
                "Case A and Case B thresholds."
            ),
            algebraic_condition="Case_A_domain UNION Case_B_domain == Full_Domain",
            enforcement_rule="Align Case A / Case B boundary thresholds with zero uncovered gap.",
            parameters={"require_exhaustive_partition": True},
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "harman_buchstab_deficit":
        return DeadEndInvariant(
            invariant_id="harman_buchstab_deficit",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="harman",
            description=(
                "Naive 1D Buchstab decomposition for twin primes yields a negative net lower bound "
                "without Type II role-reversal gains or Chen P_2 relaxation."
            ),
            algebraic_condition="net_lower_bound > 0 requires Type II gains or Chen P_2 target",
            enforcement_rule="Attach 2D/3D role-reversal gains or target Chen P_2 rather than naive 1D twin primes.",
            parameters={"require_role_reversal_or_chen": True},
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    if cause == "dispersion_theta_ceiling":
        return DeadEndInvariant(
            invariant_id="dispersion_theta_ceiling",
            cluster_id=cluster.cluster_id,
            category=cluster.category,
            domain="dispersion",
            description=(
                "Known unconditional dispersion regimes are capped strictly below Elliott-Halberstam "
                "(theta <= 0.6 for Maynard trilinear AP)."
            ),
            algebraic_condition="theta <= regime_dispersion_ceiling (< 1.0)",
            enforcement_rule="Clamp dispersion exponent claims to the certified regime ceiling.",
            parameters={"max_unconditional_dispersion_theta": 0.6},
            support_count=cluster.failure_count,
            wasted_eval_ratio=cluster.wasted_eval_ratio,
        )

    return DeadEndInvariant(
        invariant_id=cause,
        cluster_id=cluster.cluster_id,
        category=cluster.category,
        domain="general",
        description=f"Mined dead-end invariant for recurring obstruction category '{cluster.category}'.",
        algebraic_condition=f"avoid({cause})",
        enforcement_rule=f"Filter or project candidates away from '{cause}'.",
        parameters={"category": cluster.category},
        support_count=cluster.failure_count,
        wasted_eval_ratio=cluster.wasted_eval_ratio,
    )


# ---------------------------------------------------------------------------
# 3. MetaObstructionMiner
# ---------------------------------------------------------------------------


class MetaObstructionMiner:
    """Ingests ledgers and ObstructionGraphs, clusters dead-ends, and extracts invariants."""

    def __init__(self) -> None:
        self.records: list[ObstructionRecord] = []

    def ingest_ledger(self, path: str | Path) -> int:
        """Ingest obstruction records from a JSONL ledger file (e.g. `obstructions.jsonl`)."""
        ledger = ObstructionLedger(path)
        entries = ledger.load_all()
        added = 0
        for entry in entries:
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
            regime = str(details.get("regime", ""))
            mode = str(details.get("target", details.get("mode", "")))
            constraints: list[str] = []
            if isinstance(details.get("constraints"), list):
                constraints = [str(c) for c in details["constraints"]]
            self.records.append(
                ObstructionRecord(
                    source="ledger",
                    category=str(entry.get("category", "unknown")),
                    claim_name=str(entry.get("claim_name", "")),
                    regime=regime,
                    mode=mode,
                    obstruction=str(entry.get("obstruction", "")),
                    constraints=constraints,
                    details=details,
                    avoided_count=0,
                )
            )
            added += 1
        return added

    def ingest_graph(self, graph: ObstructionGraph) -> int:
        """Ingest obstruction nodes and `failed_fingerprints` from an in-memory `ObstructionGraph`."""
        added = 0
        seen_node_ids: set[str] = set()

        for nid, node in graph.nodes.items():
            if node.get("node_type") != "obstruction":
                continue
            seen_node_ids.add(str(nid))
            payload = node.get("payload") if isinstance(node.get("payload"), dict) else {}
            diagnostics = payload.get("diagnostics")
            reason = str(payload.get("reason", ""))
            if not reason and isinstance(diagnostics, list):
                reason = " | ".join(str(d) for d in diagnostics)
            self.records.append(
                ObstructionRecord(
                    source="graph_node",
                    category=str(payload.get("category", "uncategorized")),
                    claim_name=str(payload.get("claim_name", payload.get("attempt_name", ""))),
                    regime=str(payload.get("regime", payload.get("best_regime", ""))),
                    mode=str(payload.get("mode", payload.get("route", ""))),
                    obstruction=reason,
                    constraints=list(payload.get("constraints", []))
                    if isinstance(payload.get("constraints"), list)
                    else [],
                    details=dict(payload),
                    avoided_count=0,
                    fingerprint=str(node.get("fingerprint", "")) or None,
                )
            )
            added += 1

        for fp, rec in graph.failed_fingerprints.items():
            if not isinstance(rec, dict):
                continue
            linked_nid = rec.get("node_id")
            avoided = int(rec.get("avoided_count", 0))
            canon = rec.get("canonical_claim") if isinstance(rec.get("canonical_claim"), dict) else {}

            # If this fingerprint points to an already-ingested obstruction node, merge avoided_count
            # and canonical claim constraints onto that record rather than double-counting.
            if linked_nid is not None and str(linked_nid) in seen_node_ids:
                for existing in reversed(self.records):
                    if existing.source == "graph_node" and existing.category == str(
                        rec.get("category", existing.category)
                    ):
                        existing.avoided_count += avoided
                        if canon:
                            existing.details.setdefault("canonical_claim", canon)
                            if not existing.regime and canon.get("regime"):
                                existing.regime = str(canon["regime"])
                            if not existing.constraints and isinstance(canon.get("constraints"), list):
                                existing.constraints = [str(c) for c in canon["constraints"]]
                        break
                continue

            self.records.append(
                ObstructionRecord(
                    source="graph_fingerprint",
                    category=str(rec.get("category", "unknown")),
                    claim_name=str(canon.get("name", f"fp:{fp[:12]}")),
                    regime=str(canon.get("regime", "")),
                    mode=str(canon.get("mode", "")),
                    obstruction=str(rec.get("obstruction", "")),
                    constraints=[str(c) for c in canon.get("constraints", [])]
                    if isinstance(canon.get("constraints"), list)
                    else [],
                    details={"canonical_claim": canon, "node_id": linked_nid},
                    avoided_count=avoided,
                    fingerprint=str(fp),
                )
            )
            added += 1

        return added

    def ingest_graph_file(self, path: str | Path) -> int:
        """Load an `ObstructionGraph` from JSON (e.g. `campaign_graph.json`) and ingest it."""
        target = Path(path)
        if not target.exists():
            return 0
        graph = ObstructionGraph(target).load(target)
        return self.ingest_graph(graph)

    def ingest_records(self, records: Sequence[dict[str, Any] | ObstructionRecord]) -> int:
        """Ingest raw obstruction dicts or `ObstructionRecord` instances."""
        added = 0
        for item in records:
            if isinstance(item, ObstructionRecord):
                self.records.append(item)
            else:
                details = item.get("details") if isinstance(item.get("details"), dict) else {}
                self.records.append(
                    ObstructionRecord(
                        source=str(item.get("source", "raw")),
                        category=str(item.get("category", "unknown")),
                        claim_name=str(item.get("claim_name", "")),
                        regime=str(item.get("regime", details.get("regime", ""))),
                        mode=str(item.get("mode", details.get("mode", ""))),
                        obstruction=str(item.get("obstruction", item.get("reason", ""))),
                        constraints=[str(c) for c in item.get("constraints", [])]
                        if isinstance(item.get("constraints"), list)
                        else [],
                        details=details,
                        avoided_count=int(item.get("avoided_count", 0)),
                        fingerprint=item.get("fingerprint"),
                    )
                )
            added += 1
        return added

    def cluster_obstructions(self, total_evaluations: int | None = None) -> list[ObstructionCluster]:
        """Cluster ingested obstructions by canonical root cause with frequency & waste ratios."""
        grouped: dict[str, list[ObstructionRecord]] = defaultdict(list)
        for rec in self.records:
            cause = _classify_canonical_cause(rec)
            grouped[cause].append(rec)

        total_wasted = sum(1 + max(0, r.avoided_count) for r in self.records)
        denom = max(1, total_evaluations if total_evaluations is not None else total_wasted)

        clusters: list[ObstructionCluster] = []
        for cause, recs in grouped.items():
            cat_counts = Counter(r.category for r in recs)
            primary_category = cat_counts.most_common(1)[0][0]
            regimes = sorted({r.regime for r in recs if r.regime})
            sources = sorted({r.source for r in recs})
            wasted = sum(1 + max(0, r.avoided_count) for r in recs)
            samples: list[str] = []
            for r in recs:
                if r.obstruction and r.obstruction not in samples:
                    samples.append(r.obstruction)
                if len(samples) >= 3:
                    break
            clusters.append(
                ObstructionCluster(
                    cluster_id=f"cluster:{cause}",
                    canonical_cause=cause,
                    category=primary_category,
                    regimes=regimes,
                    recurring_patterns=_extract_patterns(recs),
                    failure_count=len(recs),
                    wasted_evaluations=wasted,
                    wasted_eval_ratio=round(wasted / denom, 6),
                    sample_messages=samples,
                    record_sources=sources,
                )
            )

        clusters.sort(key=lambda c: (-c.wasted_evaluations, -c.failure_count, c.canonical_cause))
        return clusters

    def extract_invariants(
        self,
        clusters: list[ObstructionCluster] | None = None,
        *,
        total_evaluations: int | None = None,
    ) -> list[DeadEndInvariant]:
        """Extract algebraic/geometric `DeadEndInvariant` objects from obstruction clusters."""
        active_clusters = (
            clusters if clusters is not None else self.cluster_obstructions(total_evaluations)
        )
        return [_build_invariant_for_cluster(c) for c in active_clusters]

    def mine(self, *, total_evaluations: int | None = None) -> MiningReport:
        """Run full clustering + invariant extraction and return a `MiningReport`."""
        clusters = self.cluster_obstructions(total_evaluations=total_evaluations)
        invariants = self.extract_invariants(clusters)
        total_wasted = sum(1 + max(0, r.avoided_count) for r in self.records)
        return MiningReport(
            total_records=len(self.records),
            total_wasted_evaluations=total_wasted,
            clusters=clusters,
            invariants=invariants,
        )

    def synthesize_operators(self) -> SafeOperatorLibrary:
        """Mine invariants from all ingested records and synthesize a `SafeOperatorLibrary`."""
        report = self.mine()
        return SafeOperatorLibrary.from_invariants(report.invariants)


# ---------------------------------------------------------------------------
# 4. Structurally Safe Operators
# ---------------------------------------------------------------------------


def _subtract_box2d(
    rect: tuple[float, float, float, float],
    blocker: tuple[float, float, float, float],
    tol: float = 1e-7,
) -> list[tuple[float, float, float, float]]:
    """Return pairwise-disjoint axis-aligned rectangles representing `rect \\ blocker`."""
    x0, x1, y0, y1 = rect
    bx0, bx1, by0, by1 = blocker

    if bx1 <= x0 + tol or bx0 >= x1 - tol or by1 <= y0 + tol or by0 >= y1 - tol:
        return [rect]

    ix0 = max(x0, bx0)
    ix1 = min(x1, bx1)
    pieces: list[tuple[float, float, float, float]] = []

    if ix0 > x0 + tol:
        pieces.append((x0, ix0, y0, y1))
    if x1 > ix1 + tol:
        pieces.append((ix1, x1, y0, y1))
    if by0 > y0 + tol and ix1 > ix0 + tol:
        pieces.append((ix0, ix1, y0, min(y1, by0)))
    if y1 > by1 + tol and ix1 > ix0 + tol:
        pieces.append((ix0, ix1, max(y0, by1), y1))
    return pieces


def _compute_2d_complement(
    domain: tuple[float, float, float, float],
    active_2d_boxes: Sequence[tuple[float, float, float, float]],
    tol: float = 1e-7,
) -> list[tuple[float, float, float, float]]:
    """Compute an exact pairwise-disjoint partition of `domain \\ union(active_2d_boxes)`."""
    free_rects: list[tuple[float, float, float, float]] = [domain]
    for blocker in active_2d_boxes:
        next_free: list[tuple[float, float, float, float]] = []
        for rect in free_rects:
            next_free.extend(_subtract_box2d(rect, blocker, tol=tol))
        free_rects = next_free
        if not free_rects:
            break
    return free_rects


def safe_harman_3d_box_generator(
    t_min: float,
    t_max: float,
    active_2d_boxes: Sequence[tuple[float, float, float, float]],
    alpha_0: float,
    *,
    a1_max: float = 0.25,
    a2_max: float = 1.0 / 3.0,
    n_a1: int = 4,
    n_a2: int = 3,
    n_a3: int = 6,
    weight_factor: float = 1.0,
    max_boxes: int | None = None,
    prefix: str = "safe_rr3d",
) -> list[Harman3DRegion]:
    """Construct legal, pairwise-disjoint 3D Harman role-reversal gain boxes by construction.

    Guarantees:
    1. Zero `harman_3d_overlap_2d` violations: `(a1, a2)` projections lie strictly inside
       the exact 2D set-complement of `active_2d_boxes`.
    2. Zero `harman_3d_illegal_subproduct` violations: every emitted 3D box is built from
       canonical subproduct-slice breakpoints and verified to have at least one of the 7
       non-empty subproducts `{a1, a2, a3, a1+a2, a1+a3, a2+a3, a1+a2+a3}` inside `[t_min, t_max]`.
    3. Zero 3D-vs-3D overlaps and all coordinates strictly >= `alpha_0` and <= `0.5`.
    """
    if t_max <= t_min + 1e-7 or alpha_0 <= 0.0 or alpha_0 >= 0.25:
        return []

    dom_a1_hi = min(0.25, float(a1_max))
    dom_a2_hi = min(1.0 / 3.0, float(a2_max), (1.0 - alpha_0) / 3.0)
    if dom_a1_hi <= alpha_0 + 1e-7 or dom_a2_hi <= alpha_0 + 1e-7:
        return []

    free_2d_rects = _compute_2d_complement(
        (alpha_0, dom_a1_hi, alpha_0, dom_a2_hi),
        active_2d_boxes,
        tol=1e-7,
    )
    if not free_2d_rects:
        return []

    regions: list[Harman3DRegion] = []
    idx = 0

    for rx0, rx1, ry0, ry1 in free_2d_rects:
        if rx1 <= rx0 + 1e-6 or ry1 <= ry0 + 1e-6:
            continue
        # Ordered 3D domain requires a2 >= a1 and a1 + 3*a2 <= 1.
        if ry1 <= rx0 + 1e-6:
            continue

        xs = np.linspace(rx0, rx1, max(1, n_a1) + 1)
        for i in range(len(xs) - 1):
            x0 = float(xs[i])
            x1 = float(xs[i + 1])
            if x1 <= x0 + 1e-6:
                continue

            cell_y0 = max(ry0, x0)
            cell_y1 = min(ry1, (1.0 - x0) / 3.0)
            if cell_y1 <= cell_y0 + 1e-6:
                continue

            ys = np.linspace(cell_y0, cell_y1, max(1, n_a2) + 1)
            for j in range(len(ys) - 1):
                y0 = float(ys[j])
                y1 = float(ys[j + 1])
                if y1 <= y0 + 1e-6:
                    continue

                # Double-check 2D disjointness invariant (always True by construction).
                if any(_box2d_overlaps((x0, x1, y0, y1), b2, tol=1e-7) for b2 in active_2d_boxes):
                    continue

                z_lo_all = max(alpha_0, y0)
                z_hi_all = min(0.5, 0.5 * (1.0 - x0 - y0))
                if z_hi_all <= z_lo_all + 1e-6:
                    continue

                # Canonical breakpoints where 7-subproduct legality transitions occur.
                bps = {z_lo_all, z_hi_all}
                for cand in (
                    t_min,
                    t_max,
                    t_min - y0,
                    t_max - y1,
                    t_min - x0,
                    t_max - x1,
                    t_min - x0 - y0,
                    t_max - x1 - y1,
                ):
                    if z_lo_all + 1e-7 < cand < z_hi_all - 1e-7:
                        bps.add(float(cand))
                for z_u in np.linspace(z_lo_all, z_hi_all, max(1, n_a3) + 1):
                    if z_lo_all + 1e-7 < float(z_u) < z_hi_all - 1e-7:
                        bps.add(float(z_u))

                sorted_bps = sorted(bps)
                for k in range(len(sorted_bps) - 1):
                    z0 = sorted_bps[k]
                    z1 = sorted_bps[k + 1]
                    if z1 <= z0 + 1e-6:
                        continue
                    box_bounds: dict[str, float] = {
                        "a1_min": x0,
                        "a1_max": x1,
                        "a2_min": y0,
                        "a2_max": y1,
                        "a3_min": z0,
                        "a3_max": z1,
                    }
                    ok, _, _ = check_3d_subproduct_legality(box_bounds, t_min, t_max, tol=1e-6)
                    if not ok:
                        eff_lo = max(x0 + y0 + z0, t_min)
                        eff_hi = min(x1 + y1 + z1, t_max)
                        if eff_hi > eff_lo + 1e-6:
                            cand_bounds = dict(box_bounds)
                            cand_bounds["sum_min"] = t_min
                            cand_bounds["sum_max"] = t_max
                            ok2, _, _ = check_3d_subproduct_legality(
                                cand_bounds, t_min, t_max, tol=1e-6
                            )
                            if ok2:
                                box_bounds = cand_bounds
                                ok = True
                    if ok:
                        regions.append(
                            Harman3DRegion(
                                name=f"{prefix}_{idx}",
                                kind="role_reversal_gain",
                                dim=3,
                                bounds=box_bounds,
                                sign=1,
                                weight_factor=weight_factor,
                            )
                        )
                        idx += 1
                        if max_boxes is not None and len(regions) >= max_boxes:
                            return regions

    return regions


def _invariant_ids(invariants: Sequence[DeadEndInvariant | str]) -> set[str]:
    return {inv.invariant_id if isinstance(inv, DeadEndInvariant) else str(inv) for inv in invariants}


def safe_claim_mutator(
    claim_dict: dict[str, Any] | ProofStepClaim,
    invariants: Sequence[DeadEndInvariant | str],
    *,
    strategy: str = "clamp",
) -> dict[str, Any]:
    """Project a mutated `ProofStepClaim` (or dict) onto the feasible invariant manifold.

    Enforces mined claim invariants:
    - `bv_theta_cap`: under `unconditional_BV`, clamps any `theta` lower/equality constraint
      above 0.5 down to a feasible value `<= 0.5` (or upgrades regime when `strategy='upgrade_regime'`).
    - `parity_barrier_pure_sieve`: eliminates parity-blind `(k=2, m=2, uses_parity_breaking_input=False)`
      proposals by lifting `sieve_k` to the minimal feasible integer for the active regime and
      adjusting `claimed_M_k` strictly inside `(2*(m-1)/theta_max, sieve_k)`.
    """
    claim = asdict(claim_dict) if isinstance(claim_dict, ProofStepClaim) else dict(claim_dict)
    claim.setdefault("name", "safe_mutated_claim")
    claim.setdefault("regime", "unconditional_BV")
    claim["variables"] = list(claim.get("variables") or ["theta"])
    claim["constraints"] = list(claim.get("constraints") or [])
    if "theta" not in claim["variables"]:
        claim["variables"].append("theta")

    if claim["regime"] not in REGIME_AXIOMS:
        claim["regime"] = "unconditional_BV"

    inv_ids = _invariant_ids(invariants)
    enforce_bv_cap = "bv_theta_cap" in inv_ids
    enforce_parity = "parity_barrier_pure_sieve" in inv_ids

    # 1. Enforce `bv_theta_cap` (and general regime theta cap) on explicit theta constraints.
    theta_cap = REGIME_THETA_CAPS.get(claim["regime"], 0.5)
    if enforce_bv_cap:
        max_req_theta = 0.0
        for c in claim["constraints"]:
            val, op_kind = _extract_theta_lower_bound(c)
            if val is not None:
                req = val + (1e-3 if op_kind == ">" else 0.0)
                max_req_theta = max(max_req_theta, req)

        if strategy == "upgrade_regime" and claim["regime"] == "unconditional_BV" and max_req_theta > 0.5:
            if max_req_theta <= REGIME_THETA_CAPS["Zhang_Polymath8a_smooth"] - 1e-6:
                claim["regime"] = "Zhang_Polymath8a_smooth"
            else:
                claim["regime"] = "Elliott_Halberstam"
            theta_cap = REGIME_THETA_CAPS[claim["regime"]]

        new_constraints: list[str] = []
        for c in claim["constraints"]:
            val, op_kind = _extract_theta_lower_bound(c)
            if val is not None:
                if (op_kind == ">" and val >= theta_cap - 1e-9) or (
                    op_kind in (">=", "==") and val > theta_cap + 1e-9
                ):
                    safe_val = round(max(0.05, theta_cap - 0.02), 4)
                    if op_kind == "==":
                        new_constraints.append(f"theta == {safe_val}")
                    elif op_kind == ">":
                        new_constraints.append(f"theta > {safe_val}")
                    else:
                        new_constraints.append(f"theta >= {safe_val}")
                    continue
            new_constraints.append(c)
        claim["constraints"] = new_constraints

    # 2. Enforce `parity_barrier_pure_sieve` & Maynard-Tao simplex feasibility.
    sieve_k = claim.get("sieve_k")
    target_m = claim.get("target_primes_m")
    claimed_m_k = claim.get("claimed_M_k")
    uses_pb = bool(claim.get("uses_parity_breaking_input", False))

    if sieve_k is not None:
        k_val = int(sieve_k)
        m_val = int(target_m) if target_m is not None else None

        # Effective maximum theta allowed by regime AND explicit constraints.
        eff_theta = theta_cap
        for c in claim["constraints"]:
            val, op_kind = _extract_theta_lower_bound(c)
            if val is not None and op_kind == "==":
                eff_theta = min(eff_theta, val)

        if enforce_parity and m_val is not None:
            # Never emit pure-sieve (k=2, m=2) without parity-breaking input.
            if k_val == 2 and m_val == 2 and not uses_pb:
                k_val = 3

        if m_val is not None and m_val >= 2 and (enforce_parity or enforce_bv_cap):
            # Maynard-Tao feasibility requires theta * M_k > 2 * (m - 1) and M_k < k,
            # so we need k > 2 * (m - 1) / eff_theta.
            min_m_k_needed = (2.0 * (m_val - 1)) / max(eff_theta, 1e-6)
            min_feasible_k = int(min_m_k_needed) + 1
            if enforce_parity and k_val == 2 and m_val == 2:
                min_feasible_k = max(min_feasible_k, 3)
            if k_val < min_feasible_k:
                k_val = min_feasible_k

            if claimed_m_k is not None:
                mk_f = float(claimed_m_k)
                if mk_f >= k_val - 1e-6 or mk_f <= min_m_k_needed + 1e-6:
                    # Place claimed_M_k strictly inside (min_m_k_needed, k_val).
                    claimed_m_k = round(0.5 * (min_m_k_needed + k_val), 4)
        elif claimed_m_k is not None and (enforce_parity or enforce_bv_cap):
            mk_f = float(claimed_m_k)
            if mk_f >= k_val - 1e-6 or mk_f <= 0.0:
                claimed_m_k = round(max(0.1, k_val - 0.5), 4)

        claim["sieve_k"] = k_val
        claim["claimed_M_k"] = claimed_m_k

    return claim


def should_prune_search_branch(
    context: dict[str, Any],
    invariants: Sequence[DeadEndInvariant | str],
) -> PruneDecision:
    """Pre-flight branch pruner using mined `DeadEndInvariant`s.

    Returns a truthy/falsy `PruneDecision` indicating whether the search branch
    is provably a dead-end (e.g., 3D Harman when `2 * alpha_I >= m_1`).
    """
    inv_ids = _invariant_ids(invariants)
    matched: list[str] = []
    reasons: list[str] = []

    # 1. 3D Harman saturated by 2D: 2 * alpha_I >= m_1 (or 2 * sieve_alpha >= t_min)
    if "harman_3d_saturated_by_2d" in inv_ids:
        alpha_val = context.get("alpha_I", context.get("sieve_alpha", context.get("alpha_0")))
        t_min_val = context.get("m_1", context.get("t_min", context.get("type_ii_min")))
        t_max_val = context.get("m_2", context.get("t_max", context.get("type_ii_max")))
        if alpha_val is not None and t_min_val is not None:
            a_f = float(alpha_val)
            m1_f = float(t_min_val)
            if 2.0 * a_f >= m1_f - 1e-9:
                matched.append("harman_3d_saturated_by_2d")
                reasons.append(
                    f"2*alpha_I={2.0 * a_f:.4f} >= m_1={m1_f:.4f}: 2D already saturates all 3D gain."
                )
        if t_min_val is not None and t_max_val is not None:
            if float(t_max_val) <= float(t_min_val) + 1e-9:
                if "harman_3d_saturated_by_2d" not in matched:
                    matched.append("harman_3d_saturated_by_2d")
                reasons.append("Empty Type II window [t_min, t_max]: no 3D role-reversal possible.")

    # 2. Parity barrier pure sieve at k=2, m=2
    if "parity_barrier_pure_sieve" in inv_ids:
        if (
            context.get("sieve_k") == 2
            and context.get("target_primes_m") == 2
            and not bool(context.get("uses_parity_breaking_input", False))
        ):
            matched.append("parity_barrier_pure_sieve")
            reasons.append("Pure sieve at k=2, m=2 without parity-breaking input hits Selberg's parity barrier.")

    # 3. BV theta > 0.5 cap
    if "bv_theta_cap" in inv_ids:
        regime = str(context.get("regime", ""))
        theta = context.get("theta", context.get("requested_theta"))
        if regime == "unconditional_BV" and theta is not None and float(theta) > 0.5 + 1e-9:
            matched.append("bv_theta_cap")
            reasons.append(f"theta={float(theta):.4f} > 0.5 violates unconditional_BV cap.")

    # 4. 3D box overlap with active 2D boxes
    cand_box = context.get("candidate_3d_box")
    active_2d = context.get("active_2d_boxes")
    if "harman_3d_overlap_2d" in inv_ids and isinstance(cand_box, dict) and active_2d:
        proj = (
            float(cand_box["a1_min"]),
            float(cand_box["a1_max"]),
            float(cand_box["a2_min"]),
            float(cand_box["a2_max"]),
        )
        if any(_box2d_overlaps(proj, b2, tol=1e-6) for b2 in active_2d):
            matched.append("harman_3d_overlap_2d")
            reasons.append("Candidate 3D box (a1, a2) projection overlaps an active 2D gain box.")

    # 5. 3D box illegal subproduct
    if "harman_3d_illegal_subproduct" in inv_ids and isinstance(cand_box, dict):
        t_min_val = context.get("m_1", context.get("t_min", context.get("type_ii_min")))
        t_max_val = context.get("m_2", context.get("t_max", context.get("type_ii_max")))
        if t_min_val is not None and t_max_val is not None:
            ok, _, _ = check_3d_subproduct_legality(cand_box, float(t_min_val), float(t_max_val))
            if not ok:
                matched.append("harman_3d_illegal_subproduct")
                reasons.append(
                    f"None of the 7 subproducts lies inside [{float(t_min_val):.4f}, {float(t_max_val):.4f}]."
                )

    return PruneDecision(
        should_prune=len(matched) > 0,
        reason=" | ".join(reasons) if reasons else "Branch satisfies all active dead-end invariants.",
        matched_invariants=matched,
    )


# ---------------------------------------------------------------------------
# 5. SynthesizedOperator & SafeOperatorLibrary
# ---------------------------------------------------------------------------


@dataclass
class SynthesizedOperator:
    """Executable structurally safe operator synthesized from mined dead-end invariants."""

    name: str
    domain: str
    enforced_invariants: list[str]
    declarative_spec: dict[str, Any]
    callable_fn: Callable[..., Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.callable_fn(*args, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "enforced_invariants": list(self.enforced_invariants),
            "declarative_spec": dict(self.declarative_spec),
            "callable_name": getattr(self.callable_fn, "__name__", str(self.callable_fn)),
        }


class SafeOperatorLibrary:
    """Collection of structurally safe search/mutation/pruning operators synthesized from invariants."""

    def __init__(
        self,
        invariants: Sequence[DeadEndInvariant],
        operators: dict[str, SynthesizedOperator],
    ) -> None:
        self.invariants: list[DeadEndInvariant] = list(invariants)
        self.operators: dict[str, SynthesizedOperator] = dict(operators)

    @classmethod
    def from_invariants(cls, invariants: Sequence[DeadEndInvariant]) -> SafeOperatorLibrary:
        inv_list = list(invariants)
        inv_ids = _invariant_ids(inv_list)
        ops: dict[str, SynthesizedOperator] = {}

        # Always synthesize the 3 core operator families, tagging which mined invariants they enforce.
        harman_invs = sorted(
            inv_ids
            & {
                "harman_3d_overlap_2d",
                "harman_3d_illegal_subproduct",
                "harman_3d_saturated_by_2d",
            }
        )
        ops["safe_harman_3d_box_generator"] = SynthesizedOperator(
            name="safe_harman_3d_box_generator",
            domain="harman_3d",
            enforced_invariants=harman_invs
            or ["harman_3d_overlap_2d", "harman_3d_illegal_subproduct"],
            declarative_spec={
                "inputs": ["t_min", "t_max", "active_2d_boxes", "alpha_0"],
                "guarantees": [
                    "0% overlap between emitted 3D (a1, a2) projections and active_2d_boxes",
                    "0% illegal-subproduct boxes (at least 1 of 7 subproducts inside [t_min, t_max])",
                    "pairwise-disjoint 3D boxes with all coordinates >= alpha_0",
                ],
            },
            callable_fn=safe_harman_3d_box_generator,
        )

        claim_invs = sorted(inv_ids & {"parity_barrier_pure_sieve", "bv_theta_cap"})
        bound_claim_invs = list(inv_list)

        def _bound_mutator(
            claim_dict: dict[str, Any] | ProofStepClaim, *, strategy: str = "clamp"
        ) -> dict[str, Any]:
            return safe_claim_mutator(claim_dict, bound_claim_invs, strategy=strategy)

        ops["safe_claim_mutator"] = SynthesizedOperator(
            name="safe_claim_mutator",
            domain="claim",
            enforced_invariants=claim_invs or ["parity_barrier_pure_sieve", "bv_theta_cap"],
            declarative_spec={
                "inputs": ["claim_dict", "strategy"],
                "guarantees": [
                    "enforces theta <= 0.5 under unconditional_BV (or upgrades regime)",
                    "prevents parity-blind k=2, m=2 pure-sieve claims",
                    "maintains Maynard-Tao simplex feasibility M_k < k and theta * M_k > 2*(m-1)",
                ],
            },
            callable_fn=_bound_mutator,
        )

        def _bound_pruner(context: dict[str, Any]) -> PruneDecision:
            return should_prune_search_branch(context, bound_claim_invs)

        ops["should_prune_search_branch"] = SynthesizedOperator(
            name="should_prune_search_branch",
            domain="branch_pruning",
            enforced_invariants=sorted(inv_ids),
            declarative_spec={
                "inputs": ["context"],
                "guarantees": [
                    "immediately prunes 3D Harman branches when 2 * alpha_I >= m_1",
                    "immediately prunes parity-blind k=2, m=2 branches and BV theta > 0.5 branches",
                ],
            },
            callable_fn=_bound_pruner,
        )

        return cls(invariants=inv_list, operators=ops)

    def generate_harman_3d_boxes(
        self,
        t_min: float,
        t_max: float,
        active_2d_boxes: Sequence[tuple[float, float, float, float]],
        alpha_0: float,
        **kwargs: Any,
    ) -> list[Harman3DRegion]:
        return self.operators["safe_harman_3d_box_generator"](
            t_min, t_max, active_2d_boxes, alpha_0, **kwargs
        )

    def mutate_claim(
        self,
        claim_dict: dict[str, Any] | ProofStepClaim,
        *,
        strategy: str = "clamp",
    ) -> dict[str, Any]:
        return self.operators["safe_claim_mutator"](claim_dict, strategy=strategy)

    def should_prune(self, context: dict[str, Any]) -> PruneDecision:
        return self.operators["should_prune_search_branch"](context)

    def list_operators(self) -> list[SynthesizedOperator]:
        return list(self.operators.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariants": [inv.to_dict() for inv in self.invariants],
            "operators": {k: v.to_dict() for k, v in self.operators.items()},
        }


# ---------------------------------------------------------------------------
# 6. Measured Search-Space Compression Benchmark
# ---------------------------------------------------------------------------


@dataclass
class DomainCompressionStats:
    """Quantitative comparison of naive proposals vs. synthesized safe operators in one domain."""

    domain: str
    total_proposals: int
    naive_rejected: int
    naive_accepted: int
    naive_rejection_rate: float
    safe_rejected: int
    safe_accepted: int
    safe_rejection_rate: float
    search_space_compression_ratio: float
    rejection_breakdown_naive: dict[str, int]
    rejection_breakdown_safe: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompressionBenchmarkResult:
    """End-to-end measured compression benchmark across claim mutation and 3D Harman boxes."""

    seed: int
    invariants_applied: list[str]
    claim_mutation: DomainCompressionStats
    harman_3d: DomainCompressionStats
    overall_naive_rejection_rate: float
    overall_safe_rejection_rate: float
    search_space_compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "invariants_applied": list(self.invariants_applied),
            "claim_mutation": self.claim_mutation.to_dict(),
            "harman_3d": self.harman_3d.to_dict(),
            "overall_naive_rejection_rate": self.overall_naive_rejection_rate,
            "overall_safe_rejection_rate": self.overall_safe_rejection_rate,
            "search_space_compression_ratio": self.search_space_compression_ratio,
        }

    def render_markdown(self) -> str:
        lines = [
            "# Phase 10 Workstream 5: Search-Space Compression Benchmark",
            "",
            f"- **Seed**: `{self.seed}`",
            f"- **Active Invariants**: {', '.join(f'`{i}`' for i in self.invariants_applied)}",
            f"- **Overall Naive Rejection Rate**: **{self.overall_naive_rejection_rate:.1%}**",
            f"- **Overall Safe Rejection Rate**: **{self.overall_safe_rejection_rate:.1%}**",
            f"- **Search-Space Compression Ratio**: **{self.search_space_compression_ratio:.2f}x**",
            "",
            "## Domain Breakdown",
            "",
            "| Domain | Proposals | Naive Rejected | Naive Rejection Rate | Safe Rejected | Safe Rejection Rate | Compression Ratio |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for st in (self.claim_mutation, self.harman_3d):
            lines.append(
                f"| `{st.domain}` | {st.total_proposals} | {st.naive_rejected} | "
                f"{st.naive_rejection_rate:.1%} | {st.safe_rejected} | "
                f"{st.safe_rejection_rate:.1%} | **{st.search_space_compression_ratio:.2f}x** |"
            )

        lines.extend(
            [
                "",
                "## Naive Failure Breakdown Eliminated by Safe Operators",
                "",
            ]
        )
        for st in (self.claim_mutation, self.harman_3d):
            lines.append(f"### `{st.domain}`")
            if st.rejection_breakdown_naive:
                for k, v in sorted(st.rejection_breakdown_naive.items(), key=lambda kv: (-kv[1], kv[0])):
                    lines.append(f"- `{k}`: {v} naive rejections -> {st.rejection_breakdown_safe.get(k, 0)} safe rejections")
            else:
                lines.append("- No naive rejections observed.")
            lines.append("")

        return "\n".join(lines)


def _default_canonical_invariants() -> list[DeadEndInvariant]:
    """Return the 5 canonical HL1 dead-end invariants when none are explicitly supplied."""
    miner = MetaObstructionMiner()
    miner.ingest_records(
        [
            {"category": "parity_barrier", "obstruction": "PARITY BARRIER VIOLATION: M_2(F) < 2"},
            {"category": "exponent_infeasible", "regime": "unconditional_BV", "obstruction": "UNSAT under 'unconditional_BV' (theta > 1/2)"},
            {"category": "harman_3d_overlap_2d", "obstruction": "OVERLAPPING 3D-VS-2D GAIN"},
            {"category": "harman_3d_illegal_subproduct", "obstruction": "NONE of its 7 subproducts contained in [t_min, t_max]"},
            {"category": "harman_3d_saturated_by_2d", "obstruction": "2*a_I >= m1: 2D already saturates 3D"},
        ]
    )
    return miner.extract_invariants()


def benchmark_search_compression(
    invariants: Sequence[DeadEndInvariant | str] | None = None,
    *,
    n_claim_trials: int = 50,
    n_harman_3d_trials: int = 50,
    seed: int = 42,
) -> CompressionBenchmarkResult:
    """Benchmark naive random/grid proposals vs. synthesized safe operators.

    Evaluates:
    1. `ProofStepClaim` proposals via `ExponentFeasibilityChecker`.
    2. 3D Harman role-reversal boxes via `Harman3DEvaluator` legality rules.
    """
    rng = random.Random(seed)
    active_invs: list[DeadEndInvariant | str] = (
        list(invariants) if invariants is not None else list(_default_canonical_invariants())
    )
    inv_names = sorted(_invariant_ids(active_invs))

    # ------------------------------------------------------------------
    # 1. Claim Mutation Benchmark
    # ------------------------------------------------------------------
    checker = ExponentFeasibilityChecker()
    naive_claim_rej = 0
    safe_claim_rej = 0
    naive_claim_break: Counter[str] = Counter()
    safe_claim_break: Counter[str] = Counter()

    regimes = ["unconditional_BV", "Zhang_Polymath8a_smooth", "Elliott_Halberstam"]
    for idx in range(n_claim_trials):
        regime = rng.choice(regimes)
        theta_req = round(rng.uniform(0.35, 0.85), 3)
        sieve_k = rng.choice([2, 2, 3, 4, 5, 6])
        target_m = rng.choice([2, 2, 3])
        uses_pb = rng.choice([False, False, True])
        raw_claim = {
            "name": f"bench_claim_{idx}",
            "regime": regime,
            "variables": ["theta"],
            "constraints": [f"theta >= {theta_req}"],
            "sieve_k": sieve_k,
            "target_primes_m": target_m,
            "uses_parity_breaking_input": uses_pb,
        }

        naive_res = checker.check(ProofStepClaim(**raw_claim))
        if not naive_res.feasible or naive_res.parity_barrier_flag:
            naive_claim_rej += 1
            if naive_res.parity_barrier_flag:
                naive_claim_break["parity_barrier_pure_sieve"] += 1
            elif regime == "unconditional_BV" and theta_req > 0.5:
                naive_claim_break["bv_theta_cap"] += 1
            else:
                naive_claim_break["exponent_infeasible"] += 1

        mutated = safe_claim_mutator(raw_claim, active_invs, strategy="clamp")
        safe_res = checker.check(ProofStepClaim(**mutated))
        if not safe_res.feasible or safe_res.parity_barrier_flag:
            safe_claim_rej += 1
            if safe_res.parity_barrier_flag:
                safe_claim_break["parity_barrier_pure_sieve"] += 1
            else:
                safe_claim_break["exponent_infeasible"] += 1

    naive_claim_rate = naive_claim_rej / max(1, n_claim_trials)
    safe_claim_rate = safe_claim_rej / max(1, n_claim_trials)
    claim_comp = (1.0 - safe_claim_rate) / max(1.0 - naive_claim_rate, 1e-9)

    claim_stats = DomainCompressionStats(
        domain="claim_mutation",
        total_proposals=n_claim_trials,
        naive_rejected=naive_claim_rej,
        naive_accepted=n_claim_trials - naive_claim_rej,
        naive_rejection_rate=round(naive_claim_rate, 6),
        safe_rejected=safe_claim_rej,
        safe_accepted=n_claim_trials - safe_claim_rej,
        safe_rejection_rate=round(safe_claim_rate, 6),
        search_space_compression_ratio=round(claim_comp, 4),
        rejection_breakdown_naive=dict(naive_claim_break),
        rejection_breakdown_safe=dict(safe_claim_break),
    )

    # ------------------------------------------------------------------
    # 2. 3D Harman Box Generation Benchmark
    # ------------------------------------------------------------------
    alpha_0 = 0.08
    t_min, t_max = 0.30, 0.45
    rr2d, active_2d_boxes = build_disjoint_2d_gain_regions(
        a1_lo=alpha_0,
        a1_hi=1.0 / 3.0,
        a2_lo_floor=alpha_0,
        a2_hi_cap=0.5,
        t_min=t_min,
        t_max=t_max,
        n_sum_strips=8,
        weight_factor=1.0,
    )
    base_1d = [
        Harman3DRegion(
            name="semiprime_and_buchstab_loss",
            kind="semiprime_loss",
            dim=1,
            bounds={"a1_min": alpha_0, "a1_max": 0.5},
            sign=-1,
            weight_factor=2.0,
        )
    ]
    evaluator = Harman3DEvaluator(n_nodes_3d=8)

    naive_3d_rej = 0
    naive_3d_break: Counter[str] = Counter()
    for idx in range(n_harman_3d_trials):
        a1_lo = round(rng.uniform(alpha_0, 0.22), 4)
        a1_hi = round(min(0.25, a1_lo + rng.uniform(0.01, 0.04)), 4)
        a2_lo = round(rng.uniform(a1_lo, 0.30), 4)
        a2_hi = round(min(0.33, a2_lo + rng.uniform(0.01, 0.05)), 4)
        a3_lo = round(rng.uniform(a2_lo, 0.40), 4)
        a3_hi = round(min(0.45, a3_lo + rng.uniform(0.01, 0.06)), 4)

        cand = Harman3DRegion(
            name=f"naive_3d_{idx}",
            kind="role_reversal_gain",
            dim=3,
            bounds={
                "a1_min": a1_lo,
                "a1_max": a1_hi,
                "a2_min": a2_lo,
                "a2_max": a2_hi,
                "a3_min": a3_lo,
                "a3_max": a3_hi,
            },
            sign=1,
            weight_factor=1.0,
        )
        # Fast legality check via Harman3DEvaluator rules.
        proj = (a1_lo, a1_hi, a2_lo, a2_hi)
        overlaps_2d = any(_box2d_overlaps(proj, b2, tol=1e-6) for b2 in active_2d_boxes)
        ok_sub, _, _ = check_3d_subproduct_legality(cand.bounds, t_min, t_max, tol=1e-6)
        if overlaps_2d or not ok_sub:
            naive_3d_rej += 1
            if overlaps_2d:
                naive_3d_break["harman_3d_overlap_2d"] += 1
            if not ok_sub:
                naive_3d_break["harman_3d_illegal_subproduct"] += 1

    safe_boxes = safe_harman_3d_box_generator(
        t_min=t_min,
        t_max=t_max,
        active_2d_boxes=active_2d_boxes,
        alpha_0=alpha_0,
        max_boxes=n_harman_3d_trials,
    )
    safe_3d_total = max(1, len(safe_boxes))
    safe_3d_rej = 0
    safe_3d_break: Counter[str] = Counter()

    # Verify the entire generated safe 3D box set directly through Harman3DEvaluator.
    safe_spec = Harman3DSpec(
        name="bench_safe_harman_3d",
        mode="twin_primes",
        theta=0.55,
        sieve_alpha=alpha_0,
        type_ii_min=t_min,
        type_ii_max=t_max,
        regime="BFI_bilinear",
        regions=base_1d + rr2d + safe_boxes,
    )
    safe_eval = evaluator.evaluate(safe_spec)
    if not safe_eval.legal:
        for v in safe_eval.violations:
            safe_3d_rej += 1
            if "OVERLAPPING 3D-VS-2D" in v:
                safe_3d_break["harman_3d_overlap_2d"] += 1
            elif "NONE of its 7 subproducts" in v:
                safe_3d_break["harman_3d_illegal_subproduct"] += 1
            else:
                safe_3d_break["other_violation"] += 1

    naive_3d_rate = naive_3d_rej / max(1, n_harman_3d_trials)
    safe_3d_rate = safe_3d_rej / safe_3d_total
    harman_comp = (1.0 - safe_3d_rate) / max(1.0 - naive_3d_rate, 1e-9)

    harman_stats = DomainCompressionStats(
        domain="harman_3d_boxes",
        total_proposals=n_harman_3d_trials,
        naive_rejected=naive_3d_rej,
        naive_accepted=n_harman_3d_trials - naive_3d_rej,
        naive_rejection_rate=round(naive_3d_rate, 6),
        safe_rejected=safe_3d_rej,
        safe_accepted=max(0, safe_3d_total - safe_3d_rej),
        safe_rejection_rate=round(safe_3d_rate, 6),
        search_space_compression_ratio=round(harman_comp, 4),
        rejection_breakdown_naive=dict(naive_3d_break),
        rejection_breakdown_safe=dict(safe_3d_break),
    )

    total_naive = n_claim_trials + n_harman_3d_trials
    total_naive_rej = naive_claim_rej + naive_3d_rej
    total_safe = n_claim_trials + safe_3d_total
    total_safe_rej = safe_claim_rej + safe_3d_rej

    overall_naive_rate = total_naive_rej / max(1, total_naive)
    overall_safe_rate = total_safe_rej / max(1, total_safe)
    overall_comp = (1.0 - overall_safe_rate) / max(1.0 - overall_naive_rate, 1e-9)

    return CompressionBenchmarkResult(
        seed=seed,
        invariants_applied=inv_names,
        claim_mutation=claim_stats,
        harman_3d=harman_stats,
        overall_naive_rejection_rate=round(overall_naive_rate, 6),
        overall_safe_rejection_rate=round(overall_safe_rate, 6),
        search_space_compression_ratio=round(overall_comp, 4),
    )
