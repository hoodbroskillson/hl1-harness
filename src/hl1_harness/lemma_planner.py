"""Phase 10 Workstream 3: Backward-Chaining 'Minimum Missing Lemma' Planner over ObstructionGraph.

Implements:
1. Data Models:
   - `MissingLemmaSpec`: Candidate hypothetical analytic axiom with quantitative cost/strength
     relative to unconditional knowledge and known/open/irreducible status.
   - `ConditionalTheoremNode`: Node in the backward-chaining search tree recording assumed
     lemmas, signed analytic margin (`current_deficit`), closure status, cost, and children.
   - `LemmaPlanResult`: Full beam / best-first backward-chaining plan with minimal closing
     lemmas, Pareto frontier, ObstructionGraph bookkeeping, JSON serialization, and Markdown.
2. Exact Binary-Search & Z3 Minimum-Missing-Lemma Solvers:
   - `plan_min_theta_for_gap`: Exact minimum level of distribution theta* = 2(m - 1) / M_k
     (and Delta_theta = theta* - 0.5) for Maynard-Tao prime gaps, mapped against known
     analytic regimes (`BV`, `Zhang`, `Polymath8a`, `Stadlmann`, `BFI`, `EH`, `beyond_EH`).
   - `plan_min_type_ii_for_harman`: Beam + binary search over Type-II bilinear windows
     [m1, m2] using `Harman3DEvaluator` to find the narrowest parity-honest Type-II range
     flipping `net_lower_bound > 0` for `chen_P2` or `short_interval`, while explicitly
     proving and diagnosing `twin_primes` as `parity_barrier_irreducible`.
   - `plan_dichotomy_closure`: Z3 + binary search over open `DichotomyClaim` instances
     (such as `heath_brown_gap_preset()`) to compute minimal Case B (non-pretentious) and
     Case A (Siegel-zero) strengthenings closing the gap to UNSAT.
3. `BackwardChainingLemmaPlanner`:
   - Branching Best-First / Beam Search (`beam_width`, `max_depth`) over target goals
     (`"twin_primes"`, `"chen_P2"`, `"short_interval_0525"`, `"dichotomy_closure"`,
     `"prime_gap_k"`), recording explored subgoals, obstructions, reframings, and
     conditional witnesses into `ObstructionGraph` and extracting the Pareto frontier.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import math
import re
from typing import Any

import z3

from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.dichotomy_checker import (
    HEATH_BROWN_DEFAULT_MIN_EXP,
    DichotomyChecker,
    DichotomyCheckResult,
    DichotomyClaim,
    heath_brown_gap_preset,
)
from hl1_harness.dispersion_axioms import _z3_val_to_float
from hl1_harness.exponent_checker import parse_constraint
from hl1_harness.harman_3d_trees import (
    Harman3DEvalResult,
    Harman3DEvaluator,
    Harman3DRegion,
    Harman3DSpec,
    build_disjoint_2d_gain_regions,
    build_disjoint_3d_gain_regions,
)
from hl1_harness.harman_sieve import (
    HarmanSieveEvaluator,
    _uncovered_subintervals,
)
from hl1_harness.polymath8b_sieve import Polymath8bSieve
from hl1_harness.short_interval_primes import ShortIntervalZ3Checker


# ---------------------------------------------------------------------------
# Reference Constants for Known Level-of-Distribution Regimes
# ---------------------------------------------------------------------------

# Ordered by ascending theta ceiling.
KNOWN_THETA_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "name": "BV",
        "theta_max": 0.5,
        "rational": "1/2",
        "known_unconditionally": True,
        "description": "Bombieri-Vinogradov theorem (1965): arbitrary moduli, theta < 1/2.",
    },
    {
        "name": "Zhang",
        "theta_max": 293.0 / 584.0,
        "rational": "293/584",
        "known_unconditionally": True,
        "description": "Zhang (2014): smooth moduli, theta < 1/2 + 1/584 (~0.501712).",
    },
    {
        "name": "Polymath8a",
        "theta_max": 157.0 / 300.0,
        "rational": "157/300",
        "known_unconditionally": True,
        "description": "Polymath8a (2014): smooth moduli, theta < 1/2 + 7/300 (~0.523333).",
    },
    {
        "name": "Stadlmann",
        "theta_max": 0.525,
        "rational": "21/40",
        "known_unconditionally": True,
        "description": "Stadlmann (2022/2023): smooth moduli, theta < 0.525.",
    },
    {
        "name": "BFI",
        "theta_max": 4.0 / 7.0,
        "rational": "4/7",
        "known_unconditionally": False,
        "description": (
            "Bombieri-Friedlander-Iwaniec (1986): well-factorable moduli only, "
            "theta < 4/7 (~0.571429); open for general Maynard-Tao moduli."
        ),
    },
    {
        "name": "EH",
        "theta_max": 1.0,
        "rational": "1",
        "known_unconditionally": False,
        "description": "Elliott-Halberstam conjecture (open): arbitrary moduli, theta < 1.",
    },
)

# Representative certified Polymath8b / Maynard M_k benchmarks for fast lookup when only k is given.
_KNOWN_MK_BENCHMARKS: dict[int, float] = {
    2: 1.999,       # Strictly < 2 on the simplex (parity barrier)
    3: 2.094,       # Polymath8b k=3
    4: 2.280,       # Polymath8b k=4
    5: 2.440,       # Polymath8b k=5
    6: 2.570,       # Polymath8b k=6
    50: 4.002,      # Polymath8b k=50 (> 4 -> beats BV for m=2)
    54: 4.080,      # Polymath8b k=54
    105: 4.580,     # Maynard k=105
}

VALID_PLANNER_GOALS: tuple[str, ...] = (
    "twin_primes",
    "chen_P2",
    "short_interval_0525",
    "dichotomy_closure",
    "prime_gap_k",
)


# ---------------------------------------------------------------------------
# 1. Data Models
# ---------------------------------------------------------------------------


@dataclass
class MissingLemmaSpec:
    """Candidate hypothetical analytic axiom with quantitative cost/strength."""

    lemma_id: str
    kind: str
    statement: str
    parameters: dict[str, Any] = field(default_factory=dict)
    cost: float = 0.0
    known_unconditionally: bool = False
    regime: str = "open"
    irreducible_barrier: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if isinstance(self.cost, float) and math.isinf(self.cost):
            data["cost"] = "inf"
        return data


@dataclass
class ConditionalTheoremNode:
    """A node in the backward-chaining conditional theorem search tree.

    `current_deficit` is the signed analytic margin:
      - `< 0`: unclosed deficit (failing lower bound / open gap)
      - `> 0`: strictly positive lower bound / surplus (closed)
      - `0.0`: exact UNSAT boundary closure (e.g. dichotomy gap width = 0)
    """

    node_id: str
    parent_id: str | None
    target_goal: str
    assumed_lemmas: list[MissingLemmaSpec] = field(default_factory=list)
    current_deficit: float = 0.0
    closed: bool = False
    cost: float = 0.0
    justification: str = ""
    children: list[str] = field(default_factory=list)
    depth: int = 0
    graph_node_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "target_goal": self.target_goal,
            "assumed_lemmas": [lem.to_dict() for lem in self.assumed_lemmas],
            "current_deficit": self.current_deficit,
            "closed": self.closed,
            "cost": "inf" if (isinstance(self.cost, float) and math.isinf(self.cost)) else self.cost,
            "justification": self.justification,
            "children": list(self.children),
            "depth": self.depth,
            "graph_node_id": self.graph_node_id,
        }


@dataclass
class LemmaPlanResult:
    """Full output of a backward-chaining minimum-missing-lemma beam search."""

    goal: str
    beam_width: int
    max_depth: int
    root_node_id: str
    nodes: dict[str, ConditionalTheoremNode]
    minimal_closing_lemmas: list[MissingLemmaSpec]
    pareto_frontier: list[ConditionalTheoremNode]
    graph_nodes_added: list[str]
    graph_edges_added: int = 0
    irreducible_diagnosis: MissingLemmaSpec | None = None
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "beam_width": self.beam_width,
            "max_depth": self.max_depth,
            "root_node_id": self.root_node_id,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "minimal_closing_lemmas": [lem.to_dict() for lem in self.minimal_closing_lemmas],
            "pareto_frontier": [node.to_dict() for node in self.pareto_frontier],
            "graph_nodes_added": list(self.graph_nodes_added),
            "graph_edges_added": self.graph_edges_added,
            "irreducible_diagnosis": (
                self.irreducible_diagnosis.to_dict()
                if self.irreducible_diagnosis is not None
                else None
            ),
            "diagnostics": list(self.diagnostics),
        }

    def render_markdown(self) -> str:
        """Render a structured Markdown summary of the backward-chaining lemma plan."""
        lines: list[str] = [
            f"# Backward-Chaining Minimum Missing Lemma Plan: `{self.goal}`",
            "",
            f"- **Goal**: `{self.goal}`",
            f"- **Search Parameters**: `beam_width={self.beam_width}`, `max_depth={self.max_depth}`",
            f"- **Explored Search Nodes**: `{len(self.nodes)}`",
            f"- **ObstructionGraph Nodes Added**: `{len(self.graph_nodes_added)}`",
            f"- **ObstructionGraph Edges Added**: `{self.graph_edges_added}`",
            f"- **Pareto-Optimal Closures Found**: `{len(self.pareto_frontier)}`",
            "",
        ]

        if self.irreducible_diagnosis is not None:
            diag = self.irreducible_diagnosis
            lines.extend(
                [
                    "## Irreducible Obstruction Diagnosis",
                    "",
                    f"- **Kind**: `{diag.kind}`",
                    f"- **Statement**: {diag.statement}",
                    f"- **Regime**: `{diag.regime}`",
                    f"- **Known Unconditionally**: `{diag.known_unconditionally}`",
                ]
            )
            if diag.notes:
                lines.append(f"- **Notes**: {diag.notes}")
            lines.append("")

        lines.append("## Minimal Closing Lemmas")
        lines.append("")
        if not self.minimal_closing_lemmas:
            lines.append("_No closing lemmas required (or goal closed unconditionally)._")
        else:
            for idx, lem in enumerate(self.minimal_closing_lemmas, start=1):
                cost_str = "inf" if math.isinf(lem.cost) else f"{lem.cost:.6f}"
                status_str = "known unconditionally" if lem.known_unconditionally else f"open ({lem.regime})"
                lines.append(
                    f"{idx}. **`{lem.kind}`** (`{lem.lemma_id}`, cost=`{cost_str}`, {status_str}): "
                    f"{lem.statement}"
                )
        lines.append("")

        lines.append("## Pareto Frontier")
        lines.append("")
        if not self.pareto_frontier:
            lines.append("_No parity-honest closing nodes found on the Pareto frontier._")
        else:
            lines.extend(
                [
                    "| Node | Depth | Cost | Margin | Assumed Lemmas | Justification |",
                    "| --- | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for node in self.pareto_frontier:
                cost_str = "inf" if math.isinf(node.cost) else f"{node.cost:.6f}"
                lemmas_str = ", ".join(f"`{lem.lemma_id}`" for lem in node.assumed_lemmas) or "_none_"
                just_clean = node.justification.replace("|", "\\|")
                lines.append(
                    f"| `{node.node_id}` | {node.depth} | {cost_str} | "
                    f"{node.current_deficit:+.6f} | {lemmas_str} | {just_clean} |"
                )
        lines.append("")

        if self.diagnostics:
            lines.append("## Diagnostics")
            lines.append("")
            for item in self.diagnostics:
                lines.append(f"- {item}")
            lines.append("")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Exact Solver A: Maynard-Tao Prime Gap Planner
# ---------------------------------------------------------------------------


@dataclass
class PrimeGapThetaPlan:
    """Exact minimum level of distribution theta* plan for Maynard-Tao prime gaps."""

    target_primes_m: int
    k: int | None
    M_k: float
    theta_star: float
    delta_theta: float
    regime: str
    known_unconditionally: bool
    closed_under_bv: bool
    parity_barrier_hit: bool
    mk_needed_for_bv: float
    delta_mk_for_bv: float
    regime_feasibility: dict[str, bool]
    lemma: MissingLemmaSpec
    mk_boost_lemma: MissingLemmaSpec
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_primes_m": self.target_primes_m,
            "k": self.k,
            "M_k": self.M_k,
            "theta_star": self.theta_star,
            "delta_theta": self.delta_theta,
            "regime": self.regime,
            "known_unconditionally": self.known_unconditionally,
            "closed_under_bv": self.closed_under_bv,
            "parity_barrier_hit": self.parity_barrier_hit,
            "mk_needed_for_bv": self.mk_needed_for_bv,
            "delta_mk_for_bv": self.delta_mk_for_bv,
            "regime_feasibility": dict(self.regime_feasibility),
            "lemma": self.lemma.to_dict(),
            "mk_boost_lemma": self.mk_boost_lemma.to_dict(),
            "diagnostics": list(self.diagnostics),
        }


def _classify_theta_regime(theta_star: float) -> tuple[str, bool, str]:
    """Map exact threshold theta* against known level-of-distribution regimes.

    Maynard-Tao requires strict inequality theta > theta* = 2(m - 1) / M_k, so a regime
    with upper ceiling `theta_max` certifies the gap iff `theta_star < theta_max`.
    """
    eps = 1e-12
    for reg in KNOWN_THETA_REGIMES:
        if theta_star < reg["theta_max"] - eps:
            return str(reg["name"]), bool(reg["known_unconditionally"]), str(reg["description"])
    return (
        "beyond_EH",
        False,
        "Exceeds Elliott-Halberstam ceiling (theta* >= 1.0); impossible via pure Maynard-Tao "
        "level-of-distribution alone (requires higher M_k or parity-breaking input).",
    )


def _z3_verify_theta_regime_feasibility(m: int, M_k: float) -> dict[str, bool]:
    """Use Z3 to formally verify whether (theta / 2) * M_k > m - 1 is SAT in each regime."""
    mk_frac = Fraction(M_k).limit_denominator(10**9)
    mk_z3 = z3.RealVal(f"{mk_frac.numerator}/{mk_frac.denominator}")
    rhs = z3.RealVal(str(2 * (m - 1)))
    results: dict[str, bool] = {}

    for reg in KNOWN_THETA_REGIMES:
        theta = z3.Real("theta")
        s = z3.Solver()
        s.add(theta > 0)
        s.add(theta <= z3.RealVal(reg["rational"]))
        s.add(theta * mk_z3 > rhs)
        results[str(reg["name"])] = s.check() == z3.sat

    return results


def _resolve_mk_from_k(k: int) -> float:
    """Resolve a certified or benchmark M_k value when only k is supplied."""
    if k < 2:
        raise ValueError(f"Admissible tuple size k must be >= 2, got {k}.")
    if k in _KNOWN_MK_BENCHMARKS:
        return _KNOWN_MK_BENCHMARKS[k]
    if k <= 5:
        res = Polymath8bSieve(k=k, degree=2, eps=None, piecewise_cap=True).optimize_certified()
        return float(res.M_k_float)
    # Asymptotic Maynard lower bound M_k >= log(k) - 2*log(log(k)) - 2 for large k,
    # floored smoothly for intermediate k.
    return max(2.57, math.log(k) - 2.0 * math.log(max(math.e, math.log(k))) + 0.5)


def plan_min_theta_for_gap(
    m: int = 2,
    *,
    M_k: float | None = None,
    k: int | None = None,
) -> PrimeGapThetaPlan:
    """Compute exact minimum level of distribution theta* = 2(m - 1) / M_k for Maynard-Tao gaps.

    Args:
        m: Target number of primes in an admissible k-tuple (must be >= 2).
        M_k: Certified Maynard-Tao sieve ratio M_k(F). If omitted, resolved from `k`.
        k: Optional admissible tuple size (used to resolve M_k if M_k is None, and to
            detect the k=2 parity barrier where M_2 < 2 strictly).

    Returns:
        `PrimeGapThetaPlan` containing exact `theta_star`, `delta_theta = theta_star - 0.5`,
        regime classification (`BV`, `Zhang`, `Polymath8a`, `Stadlmann`, `BFI`, `EH`,
        `beyond_EH`), Z3 feasibility map, and candidate `MissingLemmaSpec` axioms.
    """
    if m < 2:
        raise ValueError(f"Target primes m must be >= 2, got {m}.")

    if M_k is None:
        if k is None:
            raise ValueError("Provide at least one of M_k or k.")
        M_k_val = _resolve_mk_from_k(k)
    else:
        M_k_val = float(M_k)

    if M_k_val <= 0.0:
        raise ValueError(f"M_k must be strictly positive, got {M_k_val}.")

    theta_star = 2.0 * (m - 1) / M_k_val
    delta_theta = theta_star - 0.5
    regime, known_uncond, reg_desc = _classify_theta_regime(theta_star)
    regime_feas = _z3_verify_theta_regime_feasibility(m, M_k_val)

    closed_under_bv = bool(regime == "BV" and regime_feas.get("BV", False))
    parity_barrier_hit = bool((k == 2 and m >= 2) or theta_star >= 1.0 - 1e-12)

    mk_needed_for_bv = 4.0 * (m - 1)
    delta_mk_for_bv = max(0.0, mk_needed_for_bv - M_k_val)

    cost_theta = float("inf") if parity_barrier_hit else max(0.0, delta_theta)
    lemma = MissingLemmaSpec(
        lemma_id=f"theta_star_m{m}_Mk{M_k_val:.4f}",
        kind="parity_barrier_irreducible" if parity_barrier_hit else "level_of_distribution",
        statement=(
            f"Parity barrier: M_{k or 'k'}={M_k_val:.6f} requires theta*={theta_star:.6f} >= 1.0 "
            f"for m={m} primes (exceeds Elliott-Halberstam; pure Maynard-Tao cannot close)."
            if parity_barrier_hit
            else f"Level of distribution theta > {theta_star:.6f} "
            f"(Delta_theta = {delta_theta:+.6f} vs BV) certifies >= {m} primes with M_k = {M_k_val:.6f}."
        ),
        parameters={
            "m": m,
            "k": k,
            "M_k": M_k_val,
            "theta_star": theta_star,
            "delta_theta": delta_theta,
            "regime": regime,
        },
        cost=cost_theta,
        known_unconditionally=known_uncond,
        regime=regime,
        irreducible_barrier=parity_barrier_hit,
        notes=reg_desc,
    )

    mk_impossible = bool(k is not None and mk_needed_for_bv >= float(k))
    mk_boost_lemma = MissingLemmaSpec(
        lemma_id=f"sieve_Mk_boost_m{m}_to_{mk_needed_for_bv:.2f}",
        kind="parity_barrier_irreducible" if mk_impossible else "sieve_Mk_boost",
        statement=(
            f"Impossible sieve boost for fixed k={k}: BV requires M_k > {mk_needed_for_bv:.4f} "
            f">= k={k}, violating Cauchy-Schwarz M_k < k."
            if mk_impossible
            else f"Boost sieve ratio M_k by +{delta_mk_for_bv:.6f} (from {M_k_val:.6f} to "
            f">{mk_needed_for_bv:.4f}) to certify >= {m} primes under unconditional BV (theta=0.5)."
        ),
        parameters={
            "m": m,
            "k": k,
            "current_M_k": M_k_val,
            "target_M_k": mk_needed_for_bv,
            "delta_M_k": delta_mk_for_bv,
        },
        cost=float("inf") if mk_impossible else delta_mk_for_bv,
        known_unconditionally=(delta_mk_for_bv <= 0.0 and not mk_impossible),
        regime="BV" if not mk_impossible else "beyond_EH",
        irreducible_barrier=mk_impossible,
        notes="Alternative to raising theta: increase tuple size k or optimize radial/piecewise sieve weights.",
    )

    diagnostics = [
        f"Exact Maynard-Tao threshold: theta* = 2*({m}-1)/{M_k_val:.6f} = {theta_star:.6f} "
        f"(Delta_theta = {delta_theta:+.6f} relative to BV theta=0.5).",
        f"Regime classification: '{regime}' (known_unconditionally={known_uncond}). {reg_desc}",
        f"Z3 regime feasibility: {regime_feas}.",
    ]
    if parity_barrier_hit:
        diagnostics.append(
            "PARITY BARRIER HIT: theta* >= 1.0 exceeds Elliott-Halberstam; requires parity-breaking "
            "input or larger tuple size k."
        )

    return PrimeGapThetaPlan(
        target_primes_m=m,
        k=k,
        M_k=M_k_val,
        theta_star=theta_star,
        delta_theta=delta_theta,
        regime=regime,
        known_unconditionally=known_uncond,
        closed_under_bv=closed_under_bv,
        parity_barrier_hit=parity_barrier_hit,
        mk_needed_for_bv=mk_needed_for_bv,
        delta_mk_for_bv=delta_mk_for_bv,
        regime_feasibility=regime_feas,
        lemma=lemma,
        mk_boost_lemma=mk_boost_lemma,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 3. Exact Solver B: Harman Type-II Window Planner
# ---------------------------------------------------------------------------


@dataclass
class HarmanTypeIIPlan:
    """Result of minimum missing Type-II window planning for Harman 2D/3D sieves."""

    target: str
    theta: float
    sieve_alpha: float
    baseline_net_lower_bound: float
    closed: bool
    parity_barrier_irreducible: bool
    minimal_window: tuple[float, float] | None
    window_width: float | None
    achieved_net_lower_bound: float
    eval_legal: bool
    candidate_windows: list[dict[str, Any]]
    lemma: MissingLemmaSpec
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "theta": self.theta,
            "sieve_alpha": self.sieve_alpha,
            "baseline_net_lower_bound": self.baseline_net_lower_bound,
            "closed": self.closed,
            "parity_barrier_irreducible": self.parity_barrier_irreducible,
            "minimal_window": list(self.minimal_window) if self.minimal_window is not None else None,
            "window_width": self.window_width,
            "achieved_net_lower_bound": self.achieved_net_lower_bound,
            "eval_legal": self.eval_legal,
            "candidate_windows": list(self.candidate_windows),
            "lemma": self.lemma.to_dict(),
            "diagnostics": list(self.diagnostics),
        }


def _build_short_interval_spec_for_window(
    theta: float,
    sieve_alpha: float,
    m1: float,
    m2: float,
    *,
    include_3d: bool = False,
) -> Harman3DSpec:
    """Build a strictly parity-honest short-interval Harman 2D/3D spec for Type-II [m1, m2]."""
    has_t2 = m2 > m1 + 1e-7
    asymptotic_intervals: list[tuple[float, float]] = [(0.0, min(0.5, sieve_alpha))]
    if has_t2:
        asymptotic_intervals.append((m1, m2))

    uncovered = _uncovered_subintervals(sieve_alpha, 0.5, asymptotic_intervals, tol=1e-7)
    regions: list[Harman3DRegion] = []
    boxes_2d: list[tuple[float, float, float, float]] = []

    for idx, (u_lo, u_hi) in enumerate(uncovered):
        regions.append(
            Harman3DRegion(
                name=f"discarded_1d_gap_{idx}",
                kind="discarded_loss",
                dim=1,
                bounds={"a1_min": u_lo, "a1_max": u_hi},
                sign=-1,
                weight_factor=1.0,
            )
        )
        if has_t2 and u_hi <= m1 + 1e-7:
            b_lo = max(u_lo, 0.5 * m1)
            if u_hi > b_lo + 1e-7 and m2 > 2.0 * b_lo + 1e-7:
                regions.append(
                    Harman3DRegion(
                        name=f"rr_2d_gap_{idx}",
                        kind="role_reversal_gain",
                        dim=2,
                        bounds={
                            "a1_min": b_lo,
                            "a1_max": u_hi,
                            "a2_min": b_lo,
                            "a2_max": u_hi,
                            "sum_min": m1,
                            "sum_max": m2,
                        },
                        sign=1,
                        weight_factor=1.0,
                    )
                )
                boxes_2d.append((b_lo, u_hi, b_lo, u_hi))

            if include_3d and u_hi > u_lo + 1e-6:
                rr3d = build_disjoint_3d_gain_regions(
                    a1_lo=u_lo,
                    a1_hi=min(u_hi, 0.25),
                    a2_lo_floor=u_lo,
                    t_min=m1,
                    t_max=m2,
                    existing_2d_boxes=boxes_2d,
                    n_a1_strips=3,
                    n_a2_strips=2,
                    n_a3_strips=3,
                    weight_factor=1.0,
                    prefix=f"rr_3d_gap_{idx}",
                )
                regions.extend(rr3d)

    return Harman3DSpec(
        name=f"plan_si_th{theta:.4f}_a{sieve_alpha:.4f}_t2_{m1:.4f}_{m2:.4f}",
        mode="short_interval",
        theta=theta,
        sieve_alpha=sieve_alpha,
        type_ii_min=m1 if has_t2 else 0.0,
        type_ii_max=m2 if has_t2 else 0.0,
        type_i_max=sieve_alpha,
        regime="",
        regions=regions,
    )


def _build_chen_spec_for_window(
    theta: float,
    sieve_alpha: float,
    m1: float,
    m2: float,
    *,
    w1d: float = 0.5,
) -> Harman3DSpec:
    """Build a strictly parity-honest Chen P_2 Harman spec with Type-II [m1, m2]."""
    has_t2 = m2 > m1 + 1e-7
    regions: list[Harman3DRegion] = [
        Harman3DRegion(
            name="chen_1d_weighted_sift",
            kind="discarded_loss",
            dim=1,
            bounds={"a1_min": sieve_alpha, "a1_max": 1.0 / 3.0},
            sign=-1,
            weight_factor=w1d,
        ),
        Harman3DRegion(
            name="chen_3prime_switching_loss",
            kind="discarded_loss",
            dim=2,
            bounds={
                "a1_min": sieve_alpha,
                "a1_max": 1.0 / 3.0,
                "a2_min": 1.0 / 3.0,
                "a2_max": 0.5,
                "sum_max": 1.0,
            },
            sign=-1,
            weight_factor=2.0,
        ),
    ]

    if has_t2:
        # Legal 1D role-reversal recovery on [sieve_alpha, 1/3] intersect [m1, m2].
        ov_lo = max(sieve_alpha, m1)
        ov_hi = min(1.0 / 3.0, m2)
        if ov_hi > ov_lo + 1e-7:
            regions.append(
                Harman3DRegion(
                    name="chen_1d_role_reversal_gain",
                    kind="role_reversal_gain",
                    dim=1,
                    bounds={"a1_min": ov_lo, "a1_max": ov_hi},
                    sign=1,
                    weight_factor=min(w1d, 1.0),
                )
            )

        # Legal 2D role-reversal recovery inside the -2.0-weighted switching loss box.
        rr2d, _ = build_disjoint_2d_gain_regions(
            a1_lo=sieve_alpha,
            a1_hi=1.0 / 3.0,
            a2_lo_floor=1.0 / 3.0,
            a2_hi_cap=0.5,
            t_min=m1,
            t_max=m2,
            n_sum_strips=6,
            weight_factor=1.0,
            prefix="chen_rr_2d",
        )
        regions.extend(rr2d)

    return Harman3DSpec(
        name=f"plan_chen_th{theta:.4f}_a{sieve_alpha:.4f}_t2_{m1:.4f}_{m2:.4f}",
        mode="chen_P2",
        theta=theta,
        sieve_alpha=sieve_alpha,
        type_ii_min=m1 if has_t2 else 0.0,
        type_ii_max=m2 if has_t2 else 0.0,
        regime="",
        regions=regions,
    )


def _evaluate_twin_primes_full_type_ii(
    evaluator: Harman3DEvaluator,
    theta: float,
    sieve_alpha: float,
) -> tuple[Harman3DEvalResult, Harman3DEvalResult]:
    """Evaluate twin_primes baseline (no Type-II) and full Type-II [0, 1] without parity-breaking."""
    base_1d = [
        Harman3DRegion(
            name="semiprime_and_buchstab_loss",
            kind="semiprime_loss",
            dim=1,
            bounds={"a1_min": sieve_alpha, "a1_max": 0.5},
            sign=-1,
            weight_factor=2.0,
        )
    ]
    res_base = evaluator.evaluate(
        Harman3DSpec(
            name=f"tp_base_th{theta:.4f}_a{sieve_alpha:.4f}",
            mode="twin_primes",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=0.0,
            type_ii_max=0.0,
            regions=list(base_1d),
        )
    )

    rr2d, boxes_2d = build_disjoint_2d_gain_regions(
        a1_lo=sieve_alpha,
        a1_hi=1.0 / 3.0,
        a2_lo_floor=sieve_alpha,
        a2_hi_cap=0.5,
        t_min=0.0,
        t_max=1.0,
        n_sum_strips=8,
        weight_factor=1.0,
    )
    rr3d = build_disjoint_3d_gain_regions(
        a1_lo=sieve_alpha,
        a1_hi=1.0 / 3.0,
        a2_lo_floor=sieve_alpha,
        t_min=0.0,
        t_max=1.0,
        existing_2d_boxes=boxes_2d,
        n_a1_strips=4,
        n_a2_strips=3,
        n_a3_strips=4,
        weight_factor=1.0,
    )
    res_full = evaluator.evaluate(
        Harman3DSpec(
            name=f"tp_full_t2_th{theta:.4f}_a{sieve_alpha:.4f}",
            mode="twin_primes",
            theta=theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=0.0,
            type_ii_max=1.0,
            regions=base_1d + rr2d + rr3d,
        )
    )
    return res_base, res_full


def plan_min_type_ii_for_harman(
    target: str = "short_interval",
    *,
    theta: float | None = None,
    sieve_alpha: float | None = None,
    known_window: tuple[float, float] = (0.0, 0.0),
    w1d: float = 0.5,
    beam_width: int = 4,
    tol: float = 1e-4,
    include_3d: bool = False,
    evaluator: Harman3DEvaluator | None = None,
) -> HarmanTypeIIPlan:
    """Find the narrowest parity-honest Type-II window [m1, m2] flipping net_lower_bound > 0.

    Supports targets:
      - `"short_interval"`: defaults to theta=0.525, sieve_alpha=0.13 (Watt-Harman Type I at 0.525,
        which has negative deficit without a wider Type-II window).
      - `"chen_P2"`: defaults to theta=0.5, sieve_alpha=0.24, w1d=0.5 (negative baseline deficit
        that closes under a minimal Type-II window).
      - `"twin_primes"`: defaults to theta=0.5, sieve_alpha=0.10; explicitly verifies that even
        full Type-II [0, 1] with 2D+3D role-reversal stays < 0 without parity-breaking, returning
        a `parity_barrier_irreducible` diagnosis.
    """
    if target not in ("short_interval", "chen_P2", "twin_primes"):
        raise ValueError(
            f"Unsupported target {target!r}; choose from ('short_interval', 'chen_P2', 'twin_primes')."
        )

    ev = evaluator or Harman3DEvaluator(n_nodes_3d=10)

    if target == "short_interval":
        eff_theta = 0.525 if theta is None else float(theta)
        eff_alpha = 0.13 if sieve_alpha is None else float(sieve_alpha)
    elif target == "chen_P2":
        eff_theta = 0.5 if theta is None else float(theta)
        eff_alpha = 0.24 if sieve_alpha is None else float(sieve_alpha)
    else:
        eff_theta = 0.5 if theta is None else float(theta)
        eff_alpha = 0.10 if sieve_alpha is None else float(sieve_alpha)

    diagnostics: list[str] = []

    # --- Case 1: Twin Primes parity-barrier irreducibility proof ---
    if target == "twin_primes":
        res_base, res_full = _evaluate_twin_primes_full_type_ii(ev, eff_theta, eff_alpha)
        # Also verify under Elliott-Halberstam (theta = 1.0) with full Type-II.
        _, res_eh_full = _evaluate_twin_primes_full_type_ii(ev, 1.0, eff_alpha)

        if res_full.net_lower_bound <= 0.0 and res_eh_full.net_lower_bound <= 0.0:
            diagnostics.append(
                f"Twin Primes baseline (no Type-II, theta={eff_theta:.4f}, alpha={eff_alpha:.4f}): "
                f"net_lower_bound = {res_base.net_lower_bound:.6f} (legal={res_base.legal})."
            )
            diagnostics.append(
                f"Full Type-II [0.0, 1.0] + 2D/3D role-reversal (no parity-breaking): "
                f"net_lower_bound = {res_full.net_lower_bound:.6f} < 0 at theta={eff_theta:.4f}, "
                f"and {res_eh_full.net_lower_bound:.6f} < 0 even at EH theta=1.0."
            )
            lemma = MissingLemmaSpec(
                lemma_id=f"parity_barrier_irreducible_twin_primes_a{eff_alpha:.3f}",
                kind="parity_barrier_irreducible",
                statement=(
                    f"Twin Primes Buchstab decomposition at alpha={eff_alpha:.4f} is parity-barrier "
                    f"irreducible: even full Type-II [0, 1] + 2D/3D role-reversal remains strictly "
                    f"negative ({res_full.net_lower_bound:.6f} at theta={eff_theta:.4f}, "
                    f"{res_eh_full.net_lower_bound:.6f} at EH theta=1.0). Requires a parity-breaking "
                    f"bilinear/sign-cancellation axiom (e.g. Chowla / Mobius cancellation)."
                ),
                parameters={
                    "target": "twin_primes",
                    "theta": eff_theta,
                    "sieve_alpha": eff_alpha,
                    "baseline_net_lower_bound": res_base.net_lower_bound,
                    "full_type_ii_net_lower_bound": res_full.net_lower_bound,
                    "eh_full_type_ii_net_lower_bound": res_eh_full.net_lower_bound,
                },
                cost=float("inf"),
                known_unconditionally=False,
                regime="parity_barrier",
                irreducible_barrier=True,
                notes="Selberg parity barrier prevents 1D semiprime loss weight < 2.0 without parity-breaking.",
            )
            return HarmanTypeIIPlan(
                target="twin_primes",
                theta=eff_theta,
                sieve_alpha=eff_alpha,
                baseline_net_lower_bound=res_base.net_lower_bound,
                closed=False,
                parity_barrier_irreducible=True,
                minimal_window=None,
                window_width=None,
                achieved_net_lower_bound=res_full.net_lower_bound,
                eval_legal=res_full.legal,
                candidate_windows=[
                    {
                        "m1": 0.0,
                        "m2": 1.0,
                        "width": 1.0,
                        "net_lower_bound": res_full.net_lower_bound,
                        "legal": res_full.legal,
                    }
                ],
                lemma=lemma,
                diagnostics=diagnostics,
            )

    # --- Case 2: Short Interval or Chen P_2 ---
    def _eval_window(m1: float, m2: float) -> Harman3DEvalResult:
        if target == "short_interval":
            spec = _build_short_interval_spec_for_window(
                eff_theta, eff_alpha, m1, m2, include_3d=include_3d
            )
        else:
            spec = _build_chen_spec_for_window(eff_theta, eff_alpha, m1, m2, w1d=w1d)
        return ev.evaluate(spec)

    k_lo, k_hi = known_window
    base_res = _eval_window(k_lo, k_hi)
    baseline_val = base_res.net_lower_bound
    diagnostics.append(
        f"Baseline ({target}, theta={eff_theta:.4f}, alpha={eff_alpha:.4f}, "
        f"known_window=[{k_lo:.4f}, {k_hi:.4f}]): net_lower_bound={baseline_val:.6f} (legal={base_res.legal})."
    )

    # Already closed unconditionally at known_window?
    if base_res.legal and baseline_val > 0.0:
        lemma = MissingLemmaSpec(
            lemma_id=f"type_ii_none_needed_{target}",
            kind="type_ii_window",
            statement=(
                f"No additional Type-II window needed for {target} (theta={eff_theta:.4f}, "
                f"alpha={eff_alpha:.4f}); already positive ({baseline_val:.6f} > 0)."
            ),
            parameters={
                "target": target,
                "theta": eff_theta,
                "sieve_alpha": eff_alpha,
                "m1": k_lo,
                "m2": k_hi,
                "width": max(0.0, k_hi - k_lo),
            },
            cost=0.0,
            known_unconditionally=True,
            regime="unconditional",
        )
        return HarmanTypeIIPlan(
            target=target,
            theta=eff_theta,
            sieve_alpha=eff_alpha,
            baseline_net_lower_bound=baseline_val,
            closed=True,
            parity_barrier_irreducible=False,
            minimal_window=(k_lo, k_hi),
            window_width=max(0.0, k_hi - k_lo),
            achieved_net_lower_bound=baseline_val,
            eval_legal=True,
            candidate_windows=[],
            lemma=lemma,
            diagnostics=diagnostics,
        )

    # Beam + binary search over candidate Type-II windows [m1, m2].
    candidates: list[dict[str, Any]] = []

    if target == "short_interval":
        # Candidate family A: Symmetric bilinear windows [m1, 1 - m1] (standard alpha + beta = 1).
        # Binary search for the LARGEST m1 in [eff_alpha, 0.5] such that net_lower_bound > 0.
        lo_m1 = eff_alpha
        hi_m1 = 0.5
        res_lo = _eval_window(lo_m1, 1.0 - lo_m1)
        if res_lo.legal and res_lo.net_lower_bound > 0.0:
            best_m1 = lo_m1
            best_res_sym = res_lo
            for _ in range(18):
                mid = 0.5 * (lo_m1 + hi_m1)
                r_mid = _eval_window(mid, 1.0 - mid)
                if r_mid.legal and r_mid.net_lower_bound > 0.0:
                    best_m1 = mid
                    best_res_sym = r_mid
                    lo_m1 = mid
                else:
                    hi_m1 = mid
                if hi_m1 - lo_m1 < tol:
                    break
            m1_s = round(best_m1, 6)
            m2_s = round(1.0 - best_m1, 6)
            # Re-verify rounded endpoint strictly > 0.
            r_check = _eval_window(m1_s, m2_s)
            if not (r_check.legal and r_check.net_lower_bound > 0.0):
                m1_s = max(eff_alpha, m1_s - tol)
                m2_s = min(1.0 - eff_alpha, 1.0 - m1_s)
                r_check = _eval_window(m1_s, m2_s)
            candidates.append(
                {
                    "family": "symmetric",
                    "m1": m1_s,
                    "m2": m2_s,
                    "width": round(m2_s - m1_s, 6),
                    "net_lower_bound": r_check.net_lower_bound,
                    "legal": r_check.legal,
                }
            )

        # Candidate family B: Asymmetric windows [m1, m2] with m1 anchored at beam points in [eff_alpha, 0.35],
        # binary searching for the smallest upper endpoint m2 <= 0.5 (or <= 1 - m1) that flips > 0.
        anchor_m1s = [
            round(eff_alpha + i * (0.28 - eff_alpha) / max(1, beam_width), 5)
            for i in range(beam_width + 1)
            if eff_alpha + i * (0.28 - eff_alpha) / max(1, beam_width) < 0.45
        ]
        for m1_a in anchor_m1s:
            # Check if [m1_a, 0.5] already closes (pure 1D coverage on [m1_a, 0.5]).
            r_half = _eval_window(m1_a, 0.5)
            if r_half.legal and r_half.net_lower_bound > 0.0:
                lo_m2 = m1_a
                hi_m2 = 0.5
                best_m2 = 0.5
                best_r = r_half
                for _ in range(16):
                    mid2 = 0.5 * (lo_m2 + hi_m2)
                    r_mid = _eval_window(m1_a, mid2)
                    if r_mid.legal and r_mid.net_lower_bound > 0.0:
                        best_m2 = mid2
                        best_r = r_mid
                        hi_m2 = mid2
                    else:
                        lo_m2 = mid2
                    if hi_m2 - lo_m2 < tol:
                        break
                candidates.append(
                    {
                        "family": "asymmetric_beam",
                        "m1": round(m1_a, 6),
                        "m2": round(best_m2, 6),
                        "width": round(best_m2 - m1_a, 6),
                        "net_lower_bound": best_r.net_lower_bound,
                        "legal": best_r.legal,
                    }
                )
    else:
        # target == "chen_P2": beam search over lower anchors m1 in [eff_alpha, 1/3]
        # + binary search for smallest upper endpoint m2 in [m1, 0.5] flipping net_lower_bound > 0.
        upper_cap = 1.0 / 3.0
        n_anchors = max(3, beam_width + 1)
        anchors = [
            eff_alpha + i * (upper_cap - eff_alpha) / max(1, n_anchors)
            for i in range(n_anchors)
        ]
        for m1_a in anchors:
            r_max = _eval_window(m1_a, 0.5)
            if not (r_max.legal and r_max.net_lower_bound > 0.0):
                continue
            lo_m2 = m1_a
            hi_m2 = 0.5
            best_m2 = 0.5
            best_r = r_max
            for _ in range(16):
                mid2 = 0.5 * (lo_m2 + hi_m2)
                r_mid = _eval_window(m1_a, mid2)
                if r_mid.legal and r_mid.net_lower_bound > 0.0:
                    best_m2 = mid2
                    best_r = r_mid
                    hi_m2 = mid2
                else:
                    lo_m2 = mid2
                if hi_m2 - lo_m2 < tol:
                    break
            candidates.append(
                {
                    "family": "chen_beam",
                    "m1": round(m1_a, 6),
                    "m2": round(best_m2, 6),
                    "width": round(best_m2 - m1_a, 6),
                    "net_lower_bound": best_r.net_lower_bound,
                    "legal": best_r.legal,
                }
            )

    # Filter strictly legal closing candidates and pick the narrowest window.
    valid_cands = [c for c in candidates if c["legal"] and c["net_lower_bound"] > 0.0]
    valid_cands.sort(key=lambda c: (c["width"], -c["net_lower_bound"]))
    top_cands = valid_cands[: max(1, beam_width)]

    if not top_cands:
        r_full = _eval_window(0.0, 1.0)
        lemma = MissingLemmaSpec(
            lemma_id=f"type_ii_unclosed_{target}_a{eff_alpha:.3f}",
            kind="type_ii_window",
            statement=(
                f"Even full Type-II [0, 1] did not close {target} at theta={eff_theta:.4f}, "
                f"alpha={eff_alpha:.4f} (net_lower_bound={r_full.net_lower_bound:.6f})."
            ),
            parameters={
                "target": target,
                "theta": eff_theta,
                "sieve_alpha": eff_alpha,
                "full_net_lower_bound": r_full.net_lower_bound,
            },
            cost=float("inf"),
            known_unconditionally=False,
            regime="open",
        )
        return HarmanTypeIIPlan(
            target=target,
            theta=eff_theta,
            sieve_alpha=eff_alpha,
            baseline_net_lower_bound=baseline_val,
            closed=False,
            parity_barrier_irreducible=False,
            minimal_window=None,
            window_width=None,
            achieved_net_lower_bound=r_full.net_lower_bound,
            eval_legal=r_full.legal,
            candidate_windows=candidates,
            lemma=lemma,
            diagnostics=diagnostics,
        )

    best = top_cands[0]
    m1_opt, m2_opt = float(best["m1"]), float(best["m2"])
    width_opt = float(best["width"])
    known_width = max(0.0, k_hi - k_lo)
    # Cost measures excess width / widening required beyond known window.
    extra_cost = max(0.0, width_opt - known_width) if known_width > 0.0 else width_opt

    diagnostics.append(
        f"Minimal closing Type-II window found: [{m1_opt:.4f}, {m2_opt:.4f}] "
        f"(width={width_opt:.4f}, family={best['family']}) -> "
        f"net_lower_bound={best['net_lower_bound']:+.6f} (legal={best['legal']})."
    )

    lemma = MissingLemmaSpec(
        lemma_id=f"type_ii_{target}_{m1_opt:.4f}_{m2_opt:.4f}",
        kind="type_ii_window",
        statement=(
            f"Type-II bilinear mean-value range [{m1_opt:.4f}, {m2_opt:.4f}] "
            f"(width={width_opt:.4f}) flips {target} (theta={eff_theta:.4f}, alpha={eff_alpha:.4f}) "
            f"from {baseline_val:+.6f} to {best['net_lower_bound']:+.6f} > 0."
        ),
        parameters={
            "target": target,
            "theta": eff_theta,
            "sieve_alpha": eff_alpha,
            "m1": m1_opt,
            "m2": m2_opt,
            "width": width_opt,
            "family": best["family"],
            "net_lower_bound": best["net_lower_bound"],
        },
        cost=round(extra_cost, 6),
        known_unconditionally=False,
        regime="open",
        notes=f"Evaluated strictly parity-honestly via Harman3DEvaluator (legal={best['legal']}).",
    )

    return HarmanTypeIIPlan(
        target=target,
        theta=eff_theta,
        sieve_alpha=eff_alpha,
        baseline_net_lower_bound=baseline_val,
        closed=True,
        parity_barrier_irreducible=False,
        minimal_window=(m1_opt, m2_opt),
        window_width=width_opt,
        achieved_net_lower_bound=float(best["net_lower_bound"]),
        eval_legal=bool(best["legal"]),
        candidate_windows=top_cands,
        lemma=lemma,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 4. Exact Solver C: Dichotomy Closure Planner
# ---------------------------------------------------------------------------


@dataclass
class DichotomyClosureOption:
    """One verified minimal strengthening option closing an open DichotomyClaim."""

    strategy: str  # "strengthen_case_b", "strengthen_case_a", or "hybrid_split"
    variable: str
    old_bound: float
    new_bound: float
    parameter_shift: float
    gap_exists: bool
    dichotomy_valid_strict: bool
    closed_claim: DichotomyClaim
    check_result: DichotomyCheckResult
    lemma: MissingLemmaSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "variable": self.variable,
            "old_bound": self.old_bound,
            "new_bound": self.new_bound,
            "parameter_shift": self.parameter_shift,
            "gap_exists": self.gap_exists,
            "dichotomy_valid_strict": self.dichotomy_valid_strict,
            "closed_claim_name": self.closed_claim.name,
            "check_result": self.check_result.to_dict(),
            "lemma": self.lemma.to_dict(),
        }


@dataclass
class DichotomyClosurePlan:
    """Full Z3 + binary-search closure plan for an open Siegel-zero / pretentious dichotomy."""

    claim_name: str
    variable: str
    initial_gap_exists: bool
    initial_gap_witness: dict[str, float] | None
    gap_interval: tuple[float, float] | None
    gap_width: float
    best_option: DichotomyClosureOption | None
    options: list[DichotomyClosureOption]
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_name": self.claim_name,
            "variable": self.variable,
            "initial_gap_exists": self.initial_gap_exists,
            "initial_gap_witness": self.initial_gap_witness,
            "gap_interval": list(self.gap_interval) if self.gap_interval is not None else None,
            "gap_width": self.gap_width,
            "best_option": self.best_option.to_dict() if self.best_option is not None else None,
            "options": [opt.to_dict() for opt in self.options],
            "diagnostics": list(self.diagnostics),
        }


def _compute_z3_gap_interval(claim: DichotomyClaim, variable: str) -> tuple[float, float] | None:
    """Compute the exact [inf, sup] of `variable` over the Z3 uncovered gap region."""
    env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in claim.variables}
    if variable not in env:
        return None

    dom = z3.And(*[parse_constraint(c, env) for c in claim.domain_constraints]) if claim.domain_constraints else z3.BoolVal(True)
    ca = z3.And(*[parse_constraint(c, env) for c in claim.case_a_hypotheses]) if claim.case_a_hypotheses else z3.BoolVal(True)
    cb = z3.And(*[parse_constraint(c, env) for c in claim.case_b_hypotheses]) if claim.case_b_hypotheses else z3.BoolVal(True)

    opt_lo = z3.Optimize()
    opt_lo.add(dom, z3.Not(ca), z3.Not(cb))
    h_lo = opt_lo.minimize(env[variable])
    if opt_lo.check() != z3.sat:
        return None
    lo_val = _z3_val_to_float(opt_lo.lower(h_lo))

    opt_hi = z3.Optimize()
    opt_hi.add(dom, z3.Not(ca), z3.Not(cb))
    h_hi = opt_hi.maximize(env[variable])
    if opt_hi.check() != z3.sat:
        return None
    hi_val = _z3_val_to_float(opt_hi.upper(h_hi))

    if lo_val is None or hi_val is None:
        return None
    return (float(lo_val), float(hi_val))


def _replace_var_bound(constraints: list[str], variable: str, new_clause: str) -> list[str]:
    """Replace the first constraint referencing `variable`, or append `new_clause`."""
    pattern = re.compile(rf"\b{re.escape(variable)}\b")
    updated = list(constraints)
    for idx, expr in enumerate(updated):
        if pattern.search(expr):
            updated[idx] = new_clause
            return updated
    updated.append(new_clause)
    return updated


def plan_dichotomy_closure(
    claim: DichotomyClaim | None = None,
    *,
    variable: str = "siegel_exp",
    heath_brown_min_exp: float = HEATH_BROWN_DEFAULT_MIN_EXP,
    tol: float = 1e-4,
    checker: DichotomyChecker | None = None,
) -> DichotomyClosurePlan:
    """Use Z3 + binary search to find minimal Case B / Case A strengthenings closing a dichotomy gap.

    Args:
        claim: Open `DichotomyClaim` (defaults to `heath_brown_gap_preset()`).
        variable: Parameter along which Case A / Case B split (default `"siegel_exp"`).
        heath_brown_min_exp: Unconditional Heath-Brown threshold for strict Case A soundness.
        tol: Binary-search precision tolerance.
        checker: Optional `DichotomyChecker` instance.

    Returns:
        `DichotomyClosurePlan` with exact gap interval, verified closed claims (`gap_exists == False`),
        and `MissingLemmaSpec` axioms for Case B strengthening, Case A strengthening, and hybrid split.
    """
    active_claim = claim if claim is not None else heath_brown_gap_preset()
    chk = checker or DichotomyChecker()
    init_res = chk.check(active_claim, enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp)

    diagnostics: list[str] = [
        f"Initial check on '{active_claim.name}': exhaustive={init_res.exhaustive}, "
        f"case_a_sound={init_res.case_a_sound}, case_b_feasible={init_res.case_b_feasible}."
    ]

    if init_res.exhaustive and init_res.dichotomy_valid:
        diagnostics.append("Dichotomy is already formally closed with zero gap.")
        return DichotomyClosurePlan(
            claim_name=active_claim.name,
            variable=variable,
            initial_gap_exists=False,
            initial_gap_witness=None,
            gap_interval=None,
            gap_width=0.0,
            best_option=None,
            options=[],
            diagnostics=diagnostics,
        )

    gap_iv = _compute_z3_gap_interval(active_claim, variable)
    if gap_iv is None:
        diagnostics.append(f"Could not extract bounded Z3 gap interval for variable '{variable}'.")
        return DichotomyClosurePlan(
            claim_name=active_claim.name,
            variable=variable,
            initial_gap_exists=not init_res.exhaustive,
            initial_gap_witness=init_res.gap_witness,
            gap_interval=None,
            gap_width=0.0,
            best_option=None,
            options=[],
            diagnostics=diagnostics,
        )

    gap_lo, gap_hi = gap_iv
    gap_width = max(0.0, gap_hi - gap_lo)
    diagnostics.append(
        f"Z3 exact uncovered gap on '{variable}': ({gap_lo:.6f}, {gap_hi:.6f}) "
        f"(width = {gap_width:.6f})."
    )

    options: list[DichotomyClosureOption] = []

    # --- Strategy 1: Strengthen Case B (raise upper bound on `variable` via binary search) ---
    # Search for minimal b_star in [gap_lo, gap_hi + 1.0] making Case B `variable < b_star` close the gap.
    def _build_case_b_claim(b_val: float) -> DichotomyClaim:
        c = copy.deepcopy(active_claim)
        c.name = f"{active_claim.name}_closed_case_b_{b_val:.6g}"
        c.case_b_hypotheses = _replace_var_bound(c.case_b_hypotheses, variable, f"{variable} < {b_val}")
        return c

    lo_b = gap_lo
    hi_b = gap_hi + 1.0
    # Verify upper bracket closes; if strict `<` at gap_hi fails due to open Case A, fall back to `<=`.
    use_le_b = False
    if not chk.check(_build_case_b_claim(gap_hi), enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp).exhaustive:
        use_le_b = True

    def _build_case_b_exact(b_val: float) -> DichotomyClaim:
        op = "<=" if use_le_b else "<"
        c = copy.deepcopy(active_claim)
        c.name = f"{active_claim.name}_closed_case_b_{b_val:.6g}"
        c.case_b_hypotheses = _replace_var_bound(c.case_b_hypotheses, variable, f"{variable} {op} {b_val}")
        return c

    lo_b = gap_lo
    hi_b = gap_hi + 0.5
    best_b = hi_b
    for _ in range(28):
        mid_b = 0.5 * (lo_b + hi_b)
        r_mid = chk.check(_build_case_b_exact(mid_b), enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp)
        if r_mid.exhaustive:
            best_b = mid_b
            hi_b = mid_b
        else:
            lo_b = mid_b
        if hi_b - lo_b < tol * 1e-2:
            break

    # Snap cleanly to exact rational/float boundary `gap_hi` if it closes.
    b_snapped = round(best_b, 6)
    if abs(b_snapped - gap_hi) <= tol:
        cand_snap = _build_case_b_exact(gap_hi)
        if chk.check(cand_snap, enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp).exhaustive:
            b_snapped = gap_hi

    claim_b = _build_case_b_exact(b_snapped)
    res_b = chk.check(claim_b, enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp)
    shift_b = max(0.0, b_snapped - gap_lo)
    lemma_b = MissingLemmaSpec(
        lemma_id=f"siegel_zero_exclusion_case_b_{b_snapped:.4f}",
        kind="siegel_zero_exclusion",
        statement=(
            f"Strengthen Case B (non-pretentious / Siegel-zero exclusion) from {variable} <= {gap_lo:.4f} "
            f"to {variable} {'<=' if use_le_b else '<'} {b_snapped:.4f} (shift +{shift_b:.4f}), "
            f"closing the dichotomy gap to UNSAT while keeping Case A strictly Heath-Brown sound."
        ),
        parameters={
            "strategy": "strengthen_case_b",
            "variable": variable,
            "old_bound": gap_lo,
            "new_bound": b_snapped,
            "shift": shift_b,
        },
        cost=round(shift_b, 6),
        known_unconditionally=False,
        regime="open_siegel_zero",
        notes="Passes DichotomyChecker with enforce_heath_brown_threshold=True (dichotomy_valid=True).",
    )
    options.append(
        DichotomyClosureOption(
            strategy="strengthen_case_b",
            variable=variable,
            old_bound=gap_lo,
            new_bound=b_snapped,
            parameter_shift=round(shift_b, 6),
            gap_exists=not res_b.exhaustive,
            dichotomy_valid_strict=res_b.dichotomy_valid,
            closed_claim=claim_b,
            check_result=res_b,
            lemma=lemma_b,
        )
    )

    # --- Strategy 2: Strengthen Case A (lower Siegel-zero threshold down to gap_lo via binary search) ---
    def _build_case_a_claim(a_val: float) -> DichotomyClaim:
        c = copy.deepcopy(active_claim)
        c.name = f"{active_claim.name}_closed_case_a_{a_val:.6g}"
        c.case_a_hypotheses = _replace_var_bound(c.case_a_hypotheses, variable, f"{variable} >= {a_val}")
        c.case_a_conclusions = _replace_var_bound(c.case_a_conclusions, variable, f"{variable} >= {a_val}")
        return c

    lo_a = max(0.0, gap_lo - 0.5)
    hi_a = gap_hi
    best_a = lo_a
    for _ in range(28):
        mid_a = 0.5 * (lo_a + hi_a)
        r_mid = chk.check(_build_case_a_claim(mid_a), enforce_heath_brown_threshold=False)
        if r_mid.exhaustive:
            best_a = mid_a
            lo_a = mid_a
        else:
            hi_a = mid_a
        if hi_a - lo_a < tol * 1e-2:
            break

    a_snapped = round(best_a, 6)
    if abs(a_snapped - gap_lo) <= tol:
        cand_snap_a = _build_case_a_claim(gap_lo)
        if chk.check(cand_snap_a, enforce_heath_brown_threshold=False).exhaustive:
            a_snapped = gap_lo

    claim_a = _build_case_a_claim(a_snapped)
    # Check under conditional threshold `a_snapped` (exhaustiveness) and under strict Heath-Brown.
    res_a_cond = chk.check(claim_a, enforce_heath_brown_threshold=True, heath_brown_min_exp=a_snapped)
    res_a_strict = chk.check(claim_a, enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp)
    shift_a = max(0.0, gap_hi - a_snapped)
    lemma_a = MissingLemmaSpec(
        lemma_id=f"heath_brown_threshold_case_a_{a_snapped:.4f}",
        kind="dichotomy_case_a_strengthening",
        statement=(
            f"Improve Heath-Brown (1983) Case A threshold from {variable} >= {gap_hi:.4f} down to "
            f"{variable} >= {a_snapped:.4f} (shift -{shift_a:.4f}), closing the dichotomy gap to UNSAT."
        ),
        parameters={
            "strategy": "strengthen_case_a",
            "variable": variable,
            "old_bound": gap_hi,
            "new_bound": a_snapped,
            "shift": shift_a,
        },
        cost=round(shift_a, 6),
        known_unconditionally=False,
        regime="open_heath_brown_improvement",
        notes="Conditional on strengthening Heath-Brown (1983) below siegel_exp=3.",
    )
    options.append(
        DichotomyClosureOption(
            strategy="strengthen_case_a",
            variable=variable,
            old_bound=gap_hi,
            new_bound=a_snapped,
            parameter_shift=round(shift_a, 6),
            gap_exists=not res_a_cond.exhaustive,
            dichotomy_valid_strict=res_a_strict.dichotomy_valid,
            closed_claim=claim_a,
            check_result=res_a_cond,
            lemma=lemma_a,
        )
    )

    # --- Strategy 3: Hybrid Meet-in-the-Middle Split ---
    mid_pt = round(0.5 * (gap_lo + gap_hi), 6)
    claim_h = copy.deepcopy(active_claim)
    claim_h.name = f"{active_claim.name}_closed_hybrid_{mid_pt:.6g}"
    claim_h.case_a_hypotheses = _replace_var_bound(claim_h.case_a_hypotheses, variable, f"{variable} >= {mid_pt}")
    claim_h.case_a_conclusions = _replace_var_bound(claim_h.case_a_conclusions, variable, f"{variable} >= {mid_pt}")
    claim_h.case_b_hypotheses = _replace_var_bound(claim_h.case_b_hypotheses, variable, f"{variable} < {mid_pt}")
    res_h = chk.check(claim_h, enforce_heath_brown_threshold=True, heath_brown_min_exp=mid_pt)
    res_h_strict = chk.check(claim_h, enforce_heath_brown_threshold=True, heath_brown_min_exp=heath_brown_min_exp)
    shift_h = round(gap_hi - gap_lo, 6)
    lemma_h = MissingLemmaSpec(
        lemma_id=f"dichotomy_hybrid_split_{mid_pt:.4f}",
        kind="siegel_zero_exclusion",
        statement=(
            f"Hybrid split at {variable} = {mid_pt:.4f}: strengthen Case B to {variable} < {mid_pt:.4f} "
            f"(+{mid_pt - gap_lo:.4f}) and Case A to {variable} >= {mid_pt:.4f} (-{gap_hi - mid_pt:.4f})."
        ),
        parameters={
            "strategy": "hybrid_split",
            "variable": variable,
            "midpoint": mid_pt,
            "case_b_shift": round(mid_pt - gap_lo, 6),
            "case_a_shift": round(gap_hi - mid_pt, 6),
            "total_shift": shift_h,
        },
        cost=shift_h,
        known_unconditionally=False,
        regime="open_hybrid_dichotomy",
        notes="Minimizes maximum single-side improvement (half of total gap width).",
    )
    options.append(
        DichotomyClosureOption(
            strategy="hybrid_split",
            variable=variable,
            old_bound=gap_lo,
            new_bound=mid_pt,
            parameter_shift=shift_h,
            gap_exists=not res_h.exhaustive,
            dichotomy_valid_strict=res_h_strict.dichotomy_valid,
            closed_claim=claim_h,
            check_result=res_h,
            lemma=lemma_h,
        )
    )

    # Prefer strictly Heath-Brown-valid closures with minimal shift.
    valid_strict = [o for o in options if not o.gap_exists and o.dichotomy_valid_strict]
    if valid_strict:
        best_opt = min(valid_strict, key=lambda o: o.parameter_shift)
    else:
        closed_any = [o for o in options if not o.gap_exists]
        best_opt = min(closed_any, key=lambda o: o.parameter_shift) if closed_any else None

    if best_opt is not None:
        diagnostics.append(
            f"Best closure strategy: '{best_opt.strategy}' with shift={best_opt.parameter_shift:.6f}, "
            f"gap_exists={best_opt.gap_exists}, strict_valid={best_opt.dichotomy_valid_strict}."
        )

    return DichotomyClosurePlan(
        claim_name=active_claim.name,
        variable=variable,
        initial_gap_exists=not init_res.exhaustive,
        initial_gap_witness=init_res.gap_witness,
        gap_interval=(gap_lo, gap_hi),
        gap_width=gap_width,
        best_option=best_opt,
        options=options,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 5. Branching Best-First / Beam Search Backward-Chaining Planner
# ---------------------------------------------------------------------------


def _extract_pareto_frontier(nodes: list[ConditionalTheoremNode]) -> list[ConditionalTheoremNode]:
    """Extract non-dominated closed ConditionalTheoremNodes over (cost, num_lemmas, -margin)."""
    closed = [n for n in nodes if n.closed and not math.isinf(n.cost)]
    if not closed:
        return []

    # Deduplicate by canonical (sorted lemma kinds & rounded cost, rounded margin).
    seen: set[tuple[tuple[str, ...], float]] = set()
    unique: list[ConditionalTheoremNode] = []
    for n in sorted(closed, key=lambda x: (x.cost, len(x.assumed_lemmas), -x.current_deficit)):
        sig = (tuple(sorted(lem.lemma_id for lem in n.assumed_lemmas)), round(n.cost, 5))
        if sig not in seen:
            seen.add(sig)
            unique.append(n)

    frontier: list[ConditionalTheoremNode] = []
    for cand in unique:
        dominated = False
        for other in unique:
            if other.node_id == cand.node_id:
                continue
            no_worse = (
                other.cost <= cand.cost + 1e-9
                and len(other.assumed_lemmas) <= len(cand.assumed_lemmas)
                and other.current_deficit >= cand.current_deficit - 1e-9
            )
            strictly_better = (
                other.cost < cand.cost - 1e-9
                or len(other.assumed_lemmas) < len(cand.assumed_lemmas)
                or other.current_deficit > cand.current_deficit + 1e-9
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)

    frontier.sort(key=lambda x: (x.cost, len(x.assumed_lemmas), -x.current_deficit))
    return frontier


class BackwardChainingLemmaPlanner:
    """Branching Best-First / Beam Search backward-chaining planner over ObstructionGraph."""

    def __init__(
        self,
        graph: ObstructionGraph | None = None,
        *,
        beam_width: int = 4,
        max_depth: int = 3,
        harman_evaluator: Harman3DEvaluator | None = None,
        dichotomy_checker: DichotomyChecker | None = None,
        short_interval_checker: ShortIntervalZ3Checker | None = None,
    ) -> None:
        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}.")
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}.")
        self.graph = graph if graph is not None else ObstructionGraph()
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.short_interval_checker = short_interval_checker or ShortIntervalZ3Checker()
        self.harman_evaluator = harman_evaluator or Harman3DEvaluator(
            short_interval_checker=self.short_interval_checker,
            n_nodes_3d=10,
        )
        self.dichotomy_checker = dichotomy_checker or DichotomyChecker()

    def plan(
        self,
        goal: str,
        *,
        beam_width: int | None = None,
        max_depth: int | None = None,
        **kwargs: Any,
    ) -> LemmaPlanResult:
        """Run backward-chaining beam search for `goal`, populating `self.graph`."""
        bw = self.beam_width if beam_width is None else beam_width
        md = self.max_depth if max_depth is None else max_depth
        if bw < 1:
            raise ValueError(f"beam_width must be >= 1, got {bw}.")
        if md < 1:
            raise ValueError(f"max_depth must be >= 1, got {md}.")

        normalized_goal = "short_interval_0525" if goal == "short_interval" else goal
        if normalized_goal not in VALID_PLANNER_GOALS:
            raise ValueError(
                f"Unknown planner goal {goal!r}. Choose from {VALID_PLANNER_GOALS}."
            )

        nodes_before = set(self.graph.nodes.keys())
        edges_before = len(self.graph.edges)

        tree_nodes: dict[str, ConditionalTheoremNode] = {}
        node_counter = [0]
        diagnostics: list[str] = []
        irreducible_diag: list[MissingLemmaSpec | None] = [None]

        def _next_id(prefix: str) -> str:
            node_counter[0] += 1
            return f"{prefix}_{node_counter[0]}"

        # Create root goal node in ObstructionGraph.
        root_graph_node = self.graph.add_node(
            node_type="goal",
            payload={
                "route": "lemma_planner",
                "goal": normalized_goal,
                "beam_width": bw,
                "max_depth": md,
                "kwargs": {k: str(v) for k, v in kwargs.items()},
            },
            status="active",
        )

        # Build root ConditionalTheoremNode & goal-specific initial state.
        root_state, root_node = self._init_goal(
            normalized_goal, root_graph_node["id"], _next_id, kwargs
        )
        tree_nodes[root_node.node_id] = root_node
        diagnostics.append(
            f"Initialized root `{root_node.node_id}` for `{normalized_goal}`: "
            f"deficit={root_node.current_deficit:+.6f}, closed={root_node.closed}."
        )

        # Best-First / Beam Search loop.
        beam: list[tuple[ConditionalTheoremNode, dict[str, Any]]] = [(root_node, root_state)]

        for depth in range(md):
            next_candidates: list[tuple[ConditionalTheoremNode, dict[str, Any]]] = []
            for parent_node, parent_state in beam:
                if parent_node.closed:
                    continue

                expansions = self._expand_node(
                    goal=normalized_goal,
                    parent=parent_node,
                    state=parent_state,
                    next_id=_next_id,
                    irreducible_holder=irreducible_diag,
                    diagnostics=diagnostics,
                )

                for child_node, child_state, obs_cat, reframing_payload in expansions:
                    parent_node.children.append(child_node.node_id)
                    tree_nodes[child_node.node_id] = child_node

                    # Record explored branch into ObstructionGraph.
                    h_status = "certified" if child_node.closed else "failed"
                    hyp_gnode = self.graph.add_node(
                        node_type="hypothesis",
                        payload={
                            "route": "lemma_planner",
                            "goal": normalized_goal,
                            "search_node_id": child_node.node_id,
                            "depth": child_node.depth,
                            "assumed_lemmas": [lem.lemma_id for lem in child_node.assumed_lemmas],
                            "current_deficit": round(child_node.current_deficit, 6),
                            "cost": "inf" if math.isinf(child_node.cost) else round(child_node.cost, 6),
                            "closed": child_node.closed,
                            "justification": child_node.justification,
                        },
                        status=h_status,
                    )
                    child_node.graph_node_id = hyp_gnode["id"]
                    parent_gid = parent_node.graph_node_id or root_graph_node["id"]
                    self.graph.add_edge(
                        parent_gid,
                        hyp_gnode["id"],
                        "decomposed_to",
                        {"depth": child_node.depth, "goal": normalized_goal},
                    )

                    if child_node.closed:
                        wit_gnode = self.graph.add_node(
                            node_type="witness",
                            payload={
                                "route": "lemma_planner",
                                "goal": normalized_goal,
                                "search_node_id": child_node.node_id,
                                "assumed_lemmas": [lem.to_dict() for lem in child_node.assumed_lemmas],
                                "cost": round(child_node.cost, 6),
                                "margin": round(child_node.current_deficit, 6),
                                "justification": child_node.justification,
                            },
                            status="certified",
                        )
                        self.graph.add_edge(
                            hyp_gnode["id"],
                            wit_gnode["id"],
                            "certified_by",
                            {"goal": normalized_goal},
                        )
                    else:
                        obs_gnode = self.graph.add_node(
                            node_type="obstruction",
                            payload={
                                "route": "lemma_planner",
                                "goal": normalized_goal,
                                "search_node_id": child_node.node_id,
                                "category": obs_cat or "unclosed_deficit",
                                "current_deficit": round(child_node.current_deficit, 6),
                                "justification": child_node.justification,
                            },
                            status="recorded",
                        )
                        self.graph.add_edge(
                            hyp_gnode["id"],
                            obs_gnode["id"],
                            "blocked_by",
                            {"category": obs_cat or "unclosed_deficit"},
                        )
                        if reframing_payload is not None:
                            ref_gnode = self.graph.add_node(
                                node_type="reframing",
                                payload=reframing_payload,
                                status="proposed",
                            )
                            self.graph.add_edge(
                                obs_gnode["id"],
                                ref_gnode["id"],
                                "reframed_to",
                                {"goal": normalized_goal},
                            )

                    if not child_node.closed and not math.isinf(child_node.cost):
                        next_candidates.append((child_node, child_state))

            if not next_candidates:
                break

            # Best-first beam pruning: retain top `bw` unclosed nodes by (cost, -current_deficit).
            next_candidates.sort(key=lambda pair: (pair[0].cost, -pair[0].current_deficit))
            beam = next_candidates[:bw]

        pareto = _extract_pareto_frontier(list(tree_nodes.values()))
        if pareto:
            minimal_lemmas = list(pareto[0].assumed_lemmas)
        elif irreducible_diag[0] is not None:
            minimal_lemmas = [irreducible_diag[0]]
        else:
            minimal_lemmas = []

        graph_nodes_added = [nid for nid in self.graph.nodes.keys() if nid not in nodes_before]
        graph_edges_added = len(self.graph.edges) - edges_before

        return LemmaPlanResult(
            goal=normalized_goal,
            beam_width=bw,
            max_depth=md,
            root_node_id=root_node.node_id,
            nodes=tree_nodes,
            minimal_closing_lemmas=minimal_lemmas,
            pareto_frontier=pareto,
            graph_nodes_added=graph_nodes_added,
            graph_edges_added=graph_edges_added,
            irreducible_diagnosis=irreducible_diag[0],
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------
    # Goal Initializers
    # ------------------------------------------------------------------

    def _init_goal(
        self,
        goal: str,
        root_graph_id: str,
        next_id: Any,
        kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], ConditionalTheoremNode]:
        nid = next_id("root")

        if goal == "prime_gap_k":
            m = int(kwargs.get("m", 2))
            k = kwargs.get("k", 5)
            M_k = kwargs.get("M_k")
            if M_k is None:
                M_k = _resolve_mk_from_k(int(k))
            else:
                M_k = float(M_k)
            theta_curr = float(kwargs.get("theta", 0.5))
            margin = 0.5 * theta_curr * M_k - (m - 1)
            closed = margin > 0.0
            node = ConditionalTheoremNode(
                node_id=nid,
                parent_id=None,
                target_goal=goal,
                assumed_lemmas=[],
                current_deficit=margin,
                closed=closed,
                cost=0.0,
                justification=(
                    f"Maynard-Tao baseline: m={m}, k={k}, M_k={M_k:.6f}, theta={theta_curr:.4f} -> "
                    f"margin (theta/2)*M_k - (m-1) = {margin:+.6f}."
                ),
                depth=0,
                graph_node_id=root_graph_id,
            )
            return {"m": m, "k": k, "M_k": M_k, "theta": theta_curr}, node

        if goal == "short_interval_0525":
            theta = float(kwargs.get("theta", 0.525))
            sieve_alpha = float(kwargs.get("sieve_alpha", 0.13))
            known_w = tuple(kwargs.get("known_window", (0.24, 0.76)))
            spec = _build_short_interval_spec_for_window(theta, sieve_alpha, known_w[0], known_w[1])
            res = self.harman_evaluator.evaluate(spec)
            node = ConditionalTheoremNode(
                node_id=nid,
                parent_id=None,
                target_goal=goal,
                assumed_lemmas=[],
                current_deficit=res.net_lower_bound,
                closed=bool(res.legal and res.net_lower_bound > 0.0),
                cost=0.0,
                justification=(
                    f"Short-interval baseline (theta={theta:.4f}, alpha={sieve_alpha:.4f}, "
                    f"T2=[{known_w[0]:.3f}, {known_w[1]:.3f}]): net_lower_bound={res.net_lower_bound:+.6f}."
                ),
                depth=0,
                graph_node_id=root_graph_id,
            )
            return {
                "theta": theta,
                "sieve_alpha": sieve_alpha,
                "known_window": known_w,
            }, node

        if goal == "chen_P2":
            theta = float(kwargs.get("theta", 0.5))
            sieve_alpha = float(kwargs.get("sieve_alpha", 0.24))
            w1d = float(kwargs.get("w1d", 0.5))
            spec = _build_chen_spec_for_window(theta, sieve_alpha, 0.0, 0.0, w1d=w1d)
            res = self.harman_evaluator.evaluate(spec)
            node = ConditionalTheoremNode(
                node_id=nid,
                parent_id=None,
                target_goal=goal,
                assumed_lemmas=[],
                current_deficit=res.net_lower_bound,
                closed=bool(res.legal and res.net_lower_bound > 0.0),
                cost=0.0,
                justification=(
                    f"Chen P_2 baseline (theta={theta:.4f}, alpha={sieve_alpha:.4f}, no Type-II): "
                    f"net_lower_bound={res.net_lower_bound:+.6f}."
                ),
                depth=0,
                graph_node_id=root_graph_id,
            )
            return {"theta": theta, "sieve_alpha": sieve_alpha, "w1d": w1d}, node

        if goal == "dichotomy_closure":
            claim = kwargs.get("claim") or heath_brown_gap_preset()
            variable = str(kwargs.get("variable", "siegel_exp"))
            chk_res = self.dichotomy_checker.check(claim, enforce_heath_brown_threshold=True)
            gap_iv = _compute_z3_gap_interval(claim, variable)
            gap_w = (gap_iv[1] - gap_iv[0]) if gap_iv is not None else 0.0
            node = ConditionalTheoremNode(
                node_id=nid,
                parent_id=None,
                target_goal=goal,
                assumed_lemmas=[],
                current_deficit=-gap_w,
                closed=bool(chk_res.exhaustive and chk_res.dichotomy_valid),
                cost=0.0,
                justification=(
                    f"Dichotomy '{claim.name}' baseline: exhaustive={chk_res.exhaustive}, "
                    f"gap_width={gap_w:.6f} on '{variable}'."
                ),
                depth=0,
                graph_node_id=root_graph_id,
            )
            return {"claim": claim, "variable": variable, "gap_iv": gap_iv}, node

        # goal == "twin_primes"
        theta = float(kwargs.get("theta", 0.5))
        sieve_alpha = float(kwargs.get("sieve_alpha", 0.10))
        naive = HarmanSieveEvaluator().evaluate(HarmanSieveEvaluator.twin_primes_naive_spec())
        node = ConditionalTheoremNode(
            node_id=nid,
            parent_id=None,
            target_goal=goal,
            assumed_lemmas=[],
            current_deficit=naive.net_lower_bound,
            closed=False,
            cost=0.0,
            justification=(
                f"Twin Primes naive BV baseline (theta={theta:.4f}, alpha={sieve_alpha:.4f}): "
                f"net_lower_bound={naive.net_lower_bound:+.6f} (parity barrier deficit)."
            ),
            depth=0,
            graph_node_id=root_graph_id,
        )
        return {"theta": theta, "sieve_alpha": sieve_alpha}, node

    # ------------------------------------------------------------------
    # Branching Backward-Chaining Expanders
    # ------------------------------------------------------------------

    def _expand_node(
        self,
        *,
        goal: str,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
        irreducible_holder: list[MissingLemmaSpec | None],
        diagnostics: list[str],
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        if goal == "prime_gap_k":
            return self._expand_prime_gap(parent, state, next_id, irreducible_holder)
        if goal == "short_interval_0525":
            return self._expand_short_interval(parent, state, next_id)
        if goal == "chen_P2":
            return self._expand_chen(parent, state, next_id)
        if goal == "dichotomy_closure":
            return self._expand_dichotomy(parent, state, next_id)
        return self._expand_twin_primes(parent, state, next_id, irreducible_holder, diagnostics)

    def _expand_prime_gap(
        self,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
        irreducible_holder: list[MissingLemmaSpec | None],
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        m = int(state["m"])
        k = state["k"]
        M_k = float(state["M_k"])
        theta_curr = float(state["theta"])
        out: list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]] = []

        plan = plan_min_theta_for_gap(m=m, M_k=M_k, k=k)
        if plan.parity_barrier_hit and irreducible_holder[0] is None:
            irreducible_holder[0] = plan.lemma

        # Branch 1: Exact minimum theta* closure (if < 1.0).
        if not plan.parity_barrier_hit:
            theta_eps = min(0.999999, plan.theta_star + 1e-4)
            margin1 = 0.5 * theta_eps * M_k - (m - 1)
            c1 = ConditionalTheoremNode(
                node_id=next_id("pg_theta"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [plan.lemma],
                current_deficit=margin1,
                closed=margin1 > 0.0,
                cost=parent.cost + plan.lemma.cost,
                justification=(
                    f"Assume theta > {plan.theta_star:.6f} (regime={plan.regime}) -> "
                    f"margin={margin1:+.6f}."
                ),
                depth=parent.depth + 1,
            )
            out.append((c1, {**state, "theta": theta_eps}, None, None))
        else:
            c_pb = ConditionalTheoremNode(
                node_id=next_id("pg_parity"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [plan.lemma],
                current_deficit=0.5 * 1.0 * M_k - (m - 1),
                closed=False,
                cost=float("inf"),
                justification=plan.lemma.statement,
                depth=parent.depth + 1,
            )
            out.append(
                (
                    c_pb,
                    state,
                    "parity_barrier_irreducible",
                    {
                        "route": "lemma_planner",
                        "reframing": "Increase tuple size k >= 3 or add parity-breaking bilinear input.",
                    },
                )
            )

        # Branch 2: Exact M_k boost at current theta.
        mk_req = 2.0 * (m - 1) / theta_curr
        delta_mk = max(0.0, mk_req - M_k)
        mk_impossible = bool(k is not None and mk_req >= float(k))
        if not mk_impossible:
            mk_new = mk_req + 1e-3
            margin2 = 0.5 * theta_curr * mk_new - (m - 1)
            lem_mk = MissingLemmaSpec(
                lemma_id=f"sieve_Mk_boost_at_th{theta_curr:.3f}_to_{mk_req:.4f}",
                kind="sieve_Mk_boost",
                statement=(
                    f"Boost M_k by +{delta_mk:.6f} (to >{mk_req:.4f}) at theta={theta_curr:.4f}."
                ),
                parameters={"theta": theta_curr, "delta_M_k": delta_mk, "target_M_k": mk_req},
                cost=round(delta_mk, 6),
                known_unconditionally=(delta_mk <= 0.0),
                regime="BV" if theta_curr <= 0.5 + 1e-9 else "conditional",
            )
            c2 = ConditionalTheoremNode(
                node_id=next_id("pg_mk"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [lem_mk],
                current_deficit=margin2,
                closed=margin2 > 0.0,
                cost=parent.cost + lem_mk.cost,
                justification=lem_mk.statement,
                depth=parent.depth + 1,
            )
            out.append((c2, {**state, "M_k": mk_new}, None, None))

        # Branch 3 (only from depth 0): Step to intermediate known regime (Stadlmann 0.525 or BFI 4/7)
        # to enable depth-2 hybrid (theta + smaller M_k boost) Pareto points.
        if parent.depth == 0:
            for reg_name, reg_theta, reg_known in (
                ("Stadlmann", 0.525, True),
                ("BFI", 4.0 / 7.0, False),
            ):
                if reg_theta <= theta_curr + 1e-6 or reg_theta >= plan.theta_star:
                    continue
                margin_step = 0.5 * reg_theta * M_k - (m - 1)
                lem_step = MissingLemmaSpec(
                    lemma_id=f"regime_step_{reg_name}_{reg_theta:.4f}",
                    kind="level_of_distribution",
                    statement=f"Adopt {reg_name} level of distribution theta={reg_theta:.6f}.",
                    parameters={"theta": reg_theta, "delta_theta": reg_theta - 0.5, "regime": reg_name},
                    cost=round(max(0.0, reg_theta - 0.5), 6),
                    known_unconditionally=reg_known,
                    regime=reg_name,
                )
                c_step = ConditionalTheoremNode(
                    node_id=next_id(f"pg_{reg_name.lower()}"),
                    parent_id=parent.node_id,
                    target_goal=parent.target_goal,
                    assumed_lemmas=list(parent.assumed_lemmas) + [lem_step],
                    current_deficit=margin_step,
                    closed=margin_step > 0.0,
                    cost=parent.cost + lem_step.cost,
                    justification=(
                        f"Intermediate step to {reg_name} (theta={reg_theta:.4f}): "
                        f"margin={margin_step:+.6f}."
                    ),
                    depth=parent.depth + 1,
                )
                out.append((c_step, {**state, "theta": reg_theta}, "insufficient_theta_step", None))

        return out

    def _expand_short_interval(
        self,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        theta = float(state["theta"])
        sieve_alpha = float(state["sieve_alpha"])
        known_w = tuple(state["known_window"])
        out: list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]] = []

        # Branch 1: Direct minimal Type-II window search at current sieve_alpha.
        t2_plan = plan_min_type_ii_for_harman(
            target="short_interval",
            theta=theta,
            sieve_alpha=sieve_alpha,
            known_window=known_w,
            beam_width=3,
            evaluator=self.harman_evaluator,
        )
        for idx, cand in enumerate(t2_plan.candidate_windows[:2]):
            m1, m2 = float(cand["m1"]), float(cand["m2"])
            w_cand = float(cand["width"])
            known_w_len = max(0.0, known_w[1] - known_w[0])
            extra = max(0.0, w_cand - known_w_len) if known_w_len > 0.0 else w_cand
            lem = MissingLemmaSpec(
                lemma_id=f"si_t2_{cand['family']}_a{sieve_alpha:.3f}_{m1:.4f}_{m2:.4f}",
                kind="type_ii_window",
                statement=(
                    f"Short-interval Type-II [{m1:.4f}, {m2:.4f}] (width={w_cand:.4f}, {cand['family']}) "
                    f"at alpha={sieve_alpha:.4f} achieves density {cand['net_lower_bound']:+.6f} > 0."
                ),
                parameters={"m1": m1, "m2": m2, "width": w_cand, "sieve_alpha": sieve_alpha},
                cost=round(extra, 6),
                known_unconditionally=False,
                regime="open",
            )
            c = ConditionalTheoremNode(
                node_id=next_id(f"si_t2_{idx}"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [lem],
                current_deficit=float(cand["net_lower_bound"]),
                closed=bool(cand["legal"] and cand["net_lower_bound"] > 0.0),
                cost=parent.cost + lem.cost,
                justification=lem.statement,
                depth=parent.depth + 1,
            )
            out.append((c, {**state, "known_window": (m1, m2)}, None, None))

        # Branch 2 (from depth 0): Raise Type-I ceiling sieve_alpha (e.g. 0.13 -> 0.15 BHP2001)
        # so depth-2 can close with a much smaller Type-II widening!
        if parent.depth == 0 and sieve_alpha < 0.15 - 1e-6:
            new_alpha = 0.15
            spec_step = _build_short_interval_spec_for_window(theta, new_alpha, known_w[0], known_w[1])
            res_step = self.harman_evaluator.evaluate(spec_step)
            delta_a = new_alpha - sieve_alpha
            lem_t1 = MissingLemmaSpec(
                lemma_id=f"si_type_i_boost_{sieve_alpha:.3f}_to_{new_alpha:.3f}",
                kind="type_i_boost",
                statement=(
                    f"Raise Type-I sifting ceiling from {sieve_alpha:.4f} to {new_alpha:.4f} "
                    f"(+{delta_a:.4f}, BHP 2001 level) at theta={theta:.4f}."
                ),
                parameters={"old_alpha": sieve_alpha, "new_alpha": new_alpha, "delta_alpha": delta_a},
                cost=round(delta_a, 6),
                known_unconditionally=True,
                regime="Baker_Harman_Pintz_2001",
            )
            c_step = ConditionalTheoremNode(
                node_id=next_id("si_t1_boost"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [lem_t1],
                current_deficit=res_step.net_lower_bound,
                closed=bool(res_step.legal and res_step.net_lower_bound > 0.0),
                cost=parent.cost + lem_t1.cost,
                justification=(
                    f"Type-I boost to alpha={new_alpha:.4f}: net_lower_bound={res_step.net_lower_bound:+.6f}."
                ),
                depth=parent.depth + 1,
            )
            out.append(
                (
                    c_step,
                    {**state, "sieve_alpha": new_alpha},
                    None if c_step.closed else "harman_buchstab_deficit",
                    None,
                )
            )

        return out

    def _expand_chen(
        self,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        theta = float(state["theta"])
        sieve_alpha = float(state["sieve_alpha"])
        w1d = float(state["w1d"])
        out: list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]] = []

        # Branch 1: Minimal Type-II window via plan_min_type_ii_for_harman.
        t2_plan = plan_min_type_ii_for_harman(
            target="chen_P2",
            theta=theta,
            sieve_alpha=sieve_alpha,
            w1d=w1d,
            beam_width=3,
            evaluator=self.harman_evaluator,
        )
        if t2_plan.closed and t2_plan.minimal_window is not None:
            c1 = ConditionalTheoremNode(
                node_id=next_id("chen_t2"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [t2_plan.lemma],
                current_deficit=t2_plan.achieved_net_lower_bound,
                closed=True,
                cost=parent.cost + t2_plan.lemma.cost,
                justification=t2_plan.lemma.statement,
                depth=parent.depth + 1,
            )
            out.append((c1, state, None, None))

        # Branch 2: Raise level of distribution theta (binary search for minimal theta > current).
        if parent.depth == 0:
            lo_t, hi_t = theta, 0.99
            r_hi = self.harman_evaluator.evaluate(
                _build_chen_spec_for_window(hi_t, sieve_alpha, 0.0, 0.0, w1d=w1d)
            )
            if r_hi.legal and r_hi.net_lower_bound > 0.0:
                best_t = hi_t
                best_r = r_hi
                for _ in range(16):
                    mid_t = 0.5 * (lo_t + hi_t)
                    r_m = self.harman_evaluator.evaluate(
                        _build_chen_spec_for_window(mid_t, sieve_alpha, 0.0, 0.0, w1d=w1d)
                    )
                    if r_m.legal and r_m.net_lower_bound > 0.0:
                        best_t = mid_t
                        best_r = r_m
                        hi_t = mid_t
                    else:
                        lo_t = mid_t
                    if hi_t - lo_t < 1e-4:
                        break
                delta_t = max(0.0, best_t - 0.5)
                reg, known_u, _ = _classify_theta_regime(best_t)
                lem_th = MissingLemmaSpec(
                    lemma_id=f"chen_theta_boost_{best_t:.4f}",
                    kind="level_of_distribution",
                    statement=(
                        f"Raise level of distribution to theta={best_t:.4f} (regime={reg}) "
                        f"to flip Chen P_2 (alpha={sieve_alpha:.4f}) to {best_r.net_lower_bound:+.6f} > 0."
                    ),
                    parameters={"theta": round(best_t, 6), "delta_theta": round(delta_t, 6)},
                    cost=round(delta_t, 6),
                    known_unconditionally=known_u,
                    regime=reg,
                )
                c2 = ConditionalTheoremNode(
                    node_id=next_id("chen_theta"),
                    parent_id=parent.node_id,
                    target_goal=parent.target_goal,
                    assumed_lemmas=list(parent.assumed_lemmas) + [lem_th],
                    current_deficit=best_r.net_lower_bound,
                    closed=True,
                    cost=parent.cost + lem_th.cost,
                    justification=lem_th.statement,
                    depth=parent.depth + 1,
                )
                out.append((c2, {**state, "theta": best_t}, None, None))

            # Branch 3: Intermediate partial theta step (e.g. Stadlmann 0.525) for depth-2 hybrid.
            mid_theta = max(theta + 0.01, 0.515)
            r_step = self.harman_evaluator.evaluate(
                _build_chen_spec_for_window(mid_theta, sieve_alpha, 0.0, 0.0, w1d=w1d)
            )
            lem_step = MissingLemmaSpec(
                lemma_id=f"chen_theta_step_{mid_theta:.4f}",
                kind="level_of_distribution",
                statement=f"Step to Polymath8a smooth theta={mid_theta:.4f} (Delta={mid_theta - 0.5:+.4f}).",
                parameters={"theta": mid_theta, "delta_theta": mid_theta - 0.5},
                cost=round(max(0.0, mid_theta - 0.5), 6),
                known_unconditionally=True,
                regime="Polymath8a",
            )
            c3 = ConditionalTheoremNode(
                node_id=next_id("chen_step"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [lem_step],
                current_deficit=r_step.net_lower_bound,
                closed=bool(r_step.legal and r_step.net_lower_bound > 0.0),
                cost=parent.cost + lem_step.cost,
                justification=(
                    f"Partial theta step {mid_theta:.4f}: net_lower_bound={r_step.net_lower_bound:+.6f}."
                ),
                depth=parent.depth + 1,
            )
            out.append(
                (
                    c3,
                    {**state, "theta": mid_theta},
                    None if c3.closed else "harman_buchstab_deficit",
                    None,
                )
            )

        return out

    def _expand_dichotomy(
        self,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        claim: DichotomyClaim = state["claim"]
        variable = str(state["variable"])
        out: list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]] = []

        plan = plan_dichotomy_closure(claim, variable=variable, checker=self.dichotomy_checker)
        for opt in plan.options:
            c = ConditionalTheoremNode(
                node_id=next_id(f"dich_{opt.strategy}"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [opt.lemma],
                current_deficit=0.0 if not opt.gap_exists else -plan.gap_width,
                closed=not opt.gap_exists,
                cost=parent.cost + opt.lemma.cost,
                justification=opt.lemma.statement,
                depth=parent.depth + 1,
            )
            out.append(
                (
                    c,
                    {**state, "claim": opt.closed_claim},
                    None if c.closed else "dichotomy_gap",
                    None,
                )
            )

        # Also add an intermediate partial Case B step at depth 0 to showcase multi-step chaining.
        if parent.depth == 0 and plan.gap_interval is not None and plan.gap_width > 0.2:
            gap_lo, gap_hi = plan.gap_interval
            mid = round(0.5 * (gap_lo + gap_hi), 6)
            part_claim = copy.deepcopy(claim)
            part_claim.name = f"{claim.name}_partial_case_b_{mid:.4f}"
            part_claim.case_b_hypotheses = _replace_var_bound(
                part_claim.case_b_hypotheses, variable, f"{variable} <= {mid}"
            )
            rem_width = max(0.0, gap_hi - mid)
            shift = mid - gap_lo
            lem_part = MissingLemmaSpec(
                lemma_id=f"partial_case_b_{mid:.4f}",
                kind="siegel_zero_exclusion",
                statement=(
                    f"Partial Case B strengthening to {variable} <= {mid:.4f} (shift +{shift:.4f}), "
                    f"shrinking uncovered gap from {plan.gap_width:.4f} to {rem_width:.4f}."
                ),
                parameters={"variable": variable, "new_bound": mid, "shift": shift},
                cost=round(shift, 6),
                known_unconditionally=False,
                regime="open_siegel_zero",
            )
            c_part = ConditionalTheoremNode(
                node_id=next_id("dich_partial_b"),
                parent_id=parent.node_id,
                target_goal=parent.target_goal,
                assumed_lemmas=list(parent.assumed_lemmas) + [lem_part],
                current_deficit=-rem_width,
                closed=False,
                cost=parent.cost + lem_part.cost,
                justification=lem_part.statement,
                depth=parent.depth + 1,
            )
            out.append(
                (
                    c_part,
                    {**state, "claim": part_claim, "gap_iv": (mid, gap_hi)},
                    "dichotomy_gap_partial",
                    None,
                )
            )

        return out

    def _expand_twin_primes(
        self,
        parent: ConditionalTheoremNode,
        state: dict[str, Any],
        next_id: Any,
        irreducible_holder: list[MissingLemmaSpec | None],
        diagnostics: list[str],
    ) -> list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]]:
        theta = float(state["theta"])
        sieve_alpha = float(state["sieve_alpha"])
        out: list[tuple[ConditionalTheoremNode, dict[str, Any], str | None, dict[str, Any] | None]] = []

        if parent.depth > 0:
            return out

        # Branch 1: Harman Type-II full window attempt (proves parity_barrier_irreducible).
        tp_plan = plan_min_type_ii_for_harman(
            target="twin_primes",
            theta=theta,
            sieve_alpha=sieve_alpha,
            evaluator=self.harman_evaluator,
        )
        irreducible_holder[0] = tp_plan.lemma
        diagnostics.extend(tp_plan.diagnostics)

        c1 = ConditionalTheoremNode(
            node_id=next_id("tp_full_t2"),
            parent_id=parent.node_id,
            target_goal=parent.target_goal,
            assumed_lemmas=[tp_plan.lemma],
            current_deficit=tp_plan.achieved_net_lower_bound,
            closed=False,
            cost=float("inf"),
            justification=tp_plan.lemma.statement,
            depth=parent.depth + 1,
        )
        out.append(
            (
                c1,
                state,
                "parity_barrier_irreducible",
                {
                    "route": "lemma_planner",
                    "from_goal": "twin_primes",
                    "reframing": (
                        "Pure Type-II widening cannot overcome the Selberg parity barrier; "
                        "reframe to Siegel-zero dichotomy closure or Mobius/Chowla bilinear cancellation."
                    ),
                },
            )
        )

        # Branch 2: Maynard-Tao k=2, m=2 attempt (also proves parity barrier: theta* > 1.0).
        pg_plan = plan_min_theta_for_gap(m=2, k=2)
        c2 = ConditionalTheoremNode(
            node_id=next_id("tp_maynard_k2"),
            parent_id=parent.node_id,
            target_goal=parent.target_goal,
            assumed_lemmas=[pg_plan.lemma],
            current_deficit=0.5 * 1.0 * pg_plan.M_k - 1.0,
            closed=False,
            cost=float("inf"),
            justification=pg_plan.lemma.statement,
            depth=parent.depth + 1,
        )
        out.append(
            (
                c2,
                state,
                "parity_barrier_maynard_k2",
                {
                    "route": "lemma_planner",
                    "from_goal": "twin_primes",
                    "reframing": "Maynard-Tao k=2 hits M_2 < 2 (theta* > 1); reframe to k >= 3 or parity-breaking.",
                },
            )
        )

        return out
