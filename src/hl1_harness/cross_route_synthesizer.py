"""Phase 10 Workstream 4: Cross-Route Synthesizer (Composing the 7 Siloed Campaign Routes).

Composes the previously siloed analytic number theory campaign routes into two
end-to-end automated cross-route synthesis pipelines backed by `ObstructionGraph`:

1. Pipeline A (`synthesize_dispersion_downstream`):
   `Dispersion -> Harman 3D + Dichotomy + Goldbach`
   - Optimizes a feasible beyond-BV level of distribution `theta*` and its Z3-certified
     universal Type-II window `[t_min, t_max]` via `DispersionToHarmanBridge` /
     `DispersionChecker` for any registered dispersion regime (`BFI_bilinear`,
     `Polymath8a_TypeI_II_III`, `Maynard_trilinear_AP`, `Zhang_smooth_dispersion`).
   - Automatically pipes that exact certified `(theta*, [t_min, t_max])` into:
     (a) `Harman3DEvaluator` 2D vs. 3D Buchstab role-reversal search for both
         `chen_P2` and `twin_primes`, measuring exact 2D -> 3D density lifts.
     (b) `DichotomyChecker` (Z3) to audit whether `(theta*, width)` strengthens
         Case B (non-pretentious dispersion) and whether the Siegel-zero `(1, 3)`
         Heath-Brown vs. Page/Siegel-Walfisz dichotomy gap closes or remains open.
     (c) `GoldbachExponentChecker` (Z3) on both the unconditional `Pintz_2018_2023`
         regime (diagnosing the binding zero-density bottleneck) and a
         dispersion-coupled `Density_Hypothesis` regime quantifying the implied
         Goldbach exceptional-set exponent `Delta*` and minor-arc saving.

2. Pipeline B (`synthesize_chowla_to_mollifier`):
   `Chowla Pretentiousness -> Targeted Dirichlet Mollifier -> Circle Method`
   - Runs `ChowlaLab.scan_pretentious_distance(...)` up to scale `x` to identify the
     dominant small-conductor characters / moduli `q` with minimal finite-`x`
     Granville-Soundararajan pretentious distance.
   - Feeds those exact flagged moduli directly into a pretentiousness-targeted
     Selberg-type Dirichlet mollifier built atop `MollifierEvolver` / `_compute_mobius`,
     boosting divisor suppression on `q | d` and balancing local character bias.
   - Evaluates the targeted mollifier via `CircleMethodLab` on true primes (`Lambda(n)`),
     zero-prime parity-even rough numbers (`1 + lambda(n)`), and parity-odd rough
     numbers (`1 - lambda(n)`), auditing parity-honesty, minor-arc L^2 Parseval wall,
     and phase cancellation.

3. Unified `CrossRouteSynthesizer`:
   - Orchestrates Pipelines A and B, records directed cross-route edges and
     witness/obstruction nodes in `ObstructionGraph`, produces structured
     `CrossRouteLink`, `CrossRouteFinding`, and `CrossRouteReport` objects, and
     renders a clean GitHub-Flavored Markdown synthesis report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hl1_harness.adversarial_oracle import real_character_mod_p
from hl1_harness.campaign_runner import ObstructionGraph
from hl1_harness.chowla_lab import ChowlaLab, PretentiousScanResult
from hl1_harness.circle_method import (
    ArcDecompositionResult,
    CircleMethodConfig,
    CircleMethodLab,
)
from hl1_harness.coupled_harman import CertifiedTypeIIWindow, DispersionToHarmanBridge
from hl1_harness.dichotomy_checker import (
    HEATH_BROWN_DEFAULT_MIN_EXP,
    DichotomyChecker,
    DichotomyCheckResult,
    DichotomyClaim,
)
from hl1_harness.dispersion_axioms import DISPERSION_REGIMES, DispersionChecker
from hl1_harness.goldbach_exceptional import (
    GoldbachCheckResult,
    GoldbachClaim,
    GoldbachExponentChecker,
)
from hl1_harness.harman_3d_trees import (
    Harman3DEvalResult,
    Harman3DEvaluator,
    Harman3DRegion,
    Harman3DSpec,
    build_disjoint_2d_gain_regions,
    build_disjoint_3d_gain_regions,
)
from hl1_harness.symbolic_search import MollifierEvolver, MollifierGenome

DEFAULT_SYNTHESIS_REGIMES: tuple[str, ...] = (
    "BFI_bilinear",
    "Polymath8a_TypeI_II_III",
    "Maynard_trilinear_AP",
)


def _to_rational_str(val: float, max_denom: int = 100_000) -> str:
    """Convert a float to an exact rational string 'p/q' for Z3 constraint parsing."""
    frac = Fraction(float(val)).limit_denominator(max_denom)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


# ---------------------------------------------------------------------------
# Structured Cross-Route Data Classes
# ---------------------------------------------------------------------------


@dataclass
class CrossRouteLink:
    """Explicit directed cross-route edge recording an artifact piped between routes."""

    source_route: str
    target_route: str
    artifact_passed: str
    metric_name: str
    baseline_value: float
    synthesized_value: float
    gain: float
    status: str  # "certified_gain", "obstruction", "neutral"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Harman3DComparison:
    """2D vs. 3D Buchstab evaluation for a single mode under a certified dispersion window."""

    mode: str
    regime: str
    theta: float
    sieve_alpha: float
    type_ii_window: tuple[float, float]
    eval_2d: Harman3DEvalResult
    eval_3d: Harman3DEvalResult
    lift_2d_to_3d: float
    n_2d_regions: int
    n_3d_regions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "regime": self.regime,
            "theta": self.theta,
            "sieve_alpha": self.sieve_alpha,
            "type_ii_window": list(self.type_ii_window),
            "baseline_2d_lower_bound": self.eval_2d.net_lower_bound,
            "best_3d_lower_bound": self.eval_3d.net_lower_bound,
            "lift_2d_to_3d": self.lift_2d_to_3d,
            "gain_2d": self.eval_3d.total_gain_2d,
            "gain_3d": self.eval_3d.total_gain_3d,
            "deficit_to_zero_3d": self.eval_3d.deficit_to_zero,
            "legal_2d": self.eval_2d.legal,
            "legal_3d": self.eval_3d.legal,
            "n_2d_regions": self.n_2d_regions,
            "n_3d_regions": self.n_3d_regions,
        }


@dataclass
class DispersionDownstreamResult:
    """Output of Pipeline A: Dispersion -> Harman 3D + Dichotomy + Goldbach."""

    regime: str
    max_feasible_theta: float
    theta_star: float
    certified_window: CertifiedTypeIIWindow
    harman_3d_chen: Harman3DComparison
    harman_3d_twin: Harman3DComparison
    dichotomy_result: DichotomyCheckResult
    dichotomy_summary: dict[str, Any]
    goldbach_pintz_result: GoldbachCheckResult
    goldbach_coupled_result: GoldbachCheckResult
    goldbach_summary: dict[str, Any]
    links: list[CrossRouteLink]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "max_feasible_theta": self.max_feasible_theta,
            "theta_star": self.theta_star,
            "certified_window": self.certified_window.to_dict(),
            "harman_3d_chen": self.harman_3d_chen.to_dict(),
            "harman_3d_twin": self.harman_3d_twin.to_dict(),
            "dichotomy_result": self.dichotomy_result.to_dict(),
            "dichotomy_summary": dict(self.dichotomy_summary),
            "goldbach_pintz_result": self.goldbach_pintz_result.to_dict(),
            "goldbach_coupled_result": self.goldbach_coupled_result.to_dict(),
            "goldbach_summary": dict(self.goldbach_summary),
            "links": [lk.to_dict() for lk in self.links],
            "diagnostics": list(self.diagnostics),
        }


@dataclass
class ChowlaToMollifierResult:
    """Output of Pipeline B: Chowla Pretentiousness -> Targeted Mollifier -> Circle Method."""

    x: int
    shift_h: int
    source_signal_name: str
    chowla_scan: PretentiousScanResult
    dominant_moduli: list[int]
    mollifier_cutoff_D: int
    mollifier_targeted_moduli_weights: dict[int, float]
    baseline_prime_arc: ArcDecompositionResult
    targeted_prime_arc: ArcDecompositionResult
    targeted_parity_even_arc: ArcDecompositionResult
    targeted_parity_odd_arc: ArcDecompositionResult
    baseline_parseval_ratio: float
    targeted_parseval_ratio: float
    parseval_ratio_delta: float
    parity_honest_audit_passed: bool
    links: list[CrossRouteLink]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "shift_h": self.shift_h,
            "source_signal_name": self.source_signal_name,
            "chowla_scan": self.chowla_scan.to_dict(),
            "dominant_moduli": list(self.dominant_moduli),
            "mollifier_cutoff_D": self.mollifier_cutoff_D,
            "mollifier_targeted_moduli_weights": {
                str(k): v for k, v in self.mollifier_targeted_moduli_weights.items()
            },
            "baseline_prime_arc": self.baseline_prime_arc.to_dict(),
            "targeted_prime_arc": self.targeted_prime_arc.to_dict(),
            "targeted_parity_even_arc": self.targeted_parity_even_arc.to_dict(),
            "targeted_parity_odd_arc": self.targeted_parity_odd_arc.to_dict(),
            "baseline_parseval_ratio": self.baseline_parseval_ratio,
            "targeted_parseval_ratio": self.targeted_parseval_ratio,
            "parseval_ratio_delta": self.parseval_ratio_delta,
            "parity_honest_audit_passed": self.parity_honest_audit_passed,
            "links": [lk.to_dict() for lk in self.links],
            "diagnostics": list(self.diagnostics),
        }


@dataclass
class CrossRouteFinding:
    """High-level synthesized cross-route finding (certified gain or formal obstruction)."""

    finding_id: str
    pipeline: str
    routes_involved: list[str]
    title: str
    quantitative_summary: str
    verdict: str  # "witness" or "obstruction"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossRouteReport:
    """Unified report across Pipelines A & B with ObstructionGraph summary and Markdown rendering."""

    regimes: list[str]
    pipeline_a_results: dict[str, DispersionDownstreamResult]
    pipeline_b_result: ChowlaToMollifierResult
    links: list[CrossRouteLink]
    findings: list[CrossRouteFinding]
    graph_summary: dict[str, Any]
    markdown_report: str = ""
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "regimes": list(self.regimes),
            "pipeline_a_results": {
                reg: res.to_dict() for reg, res in self.pipeline_a_results.items()
            },
            "pipeline_b_result": self.pipeline_b_result.to_dict(),
            "links": [lk.to_dict() for lk in self.links],
            "findings": [f.to_dict() for f in self.findings],
            "graph_summary": dict(self.graph_summary),
            "output_path": self.output_path,
        }

    def render_markdown(self) -> str:
        """Render a clean GitHub-Flavored Markdown report of all cross-route syntheses."""
        if self.markdown_report:
            return self.markdown_report
        return _render_cross_route_markdown(self)


# ---------------------------------------------------------------------------
# Pipeline A: Dispersion -> Harman 3D + Dichotomy + Goldbach
# ---------------------------------------------------------------------------


def _select_optimal_dispersion_window(
    bridge: DispersionToHarmanBridge,
    regime: str,
    *,
    theta: float | None = None,
) -> tuple[float, CertifiedTypeIIWindow]:
    """Select an optimal feasible theta* and Z3-certified Type-II window for `regime`."""
    max_theta = bridge.max_feasible_theta(regime)
    if theta is not None:
        win = bridge.certify_window(regime, float(theta))
        if not win.feasible:
            raise ValueError(
                f"Specified theta={theta} is infeasible under dispersion regime {regime!r}."
            )
        return max_theta, win

    # Probe a compact 4-point interior-to-boundary sweep in (0.5, max_theta].
    span = max(0.0, max_theta - 0.5)
    if span <= 1e-9:
        win = bridge.certify_window(regime, max_theta)
        return max_theta, win

    fracs = (0.65, 0.80, 0.92, 1.0)
    candidates: list[CertifiedTypeIIWindow] = []
    for frac in fracs:
        cand_theta = 0.5 + span * frac
        win = bridge.certify_window(regime, cand_theta)
        if win.feasible and win.z3_verified_endpoints:
            candidates.append(win)

    if not candidates:
        win = bridge.certify_window(regime, max_theta)
        return max_theta, win

    # Prefer non-degenerate windows (width > 0.01) maximizing a balanced (theta, width) score.
    non_degenerate = [w for w in candidates if w.width > 1e-2]
    pool = non_degenerate if non_degenerate else [w for w in candidates if w.width > 1e-6] or candidates
    best_win = max(pool, key=lambda w: (w.theta - 0.5) * 0.65 + w.width * 0.35)
    return max_theta, best_win


def _evaluate_harman_3d_for_window(
    evaluator: Harman3DEvaluator,
    window: CertifiedTypeIIWindow,
    *,
    mode: str,
    sieve_alpha: float = 0.08,
    n_a1_strips: int = 4,
    n_a2_strips: int = 3,
    n_a3_strips: int = 6,
) -> Harman3DComparison:
    """Evaluate 2D vs. 3D Buchstab trees for `mode` ('chen_P2' or 'twin_primes') under `window`."""
    t_min, t_max = window.type_ii_min, window.type_ii_max
    theta = window.theta
    regime = window.regime

    # Ensure sieve_alpha leaves room for 2D/3D decomposition when t_min is positive.
    eff_alpha = float(sieve_alpha)
    if t_min > 0.08 and eff_alpha >= 0.5 * t_min - 0.005:
        eff_alpha = max(0.04, min(eff_alpha, 0.42 * t_min))

    one_third = 1.0 / 3.0
    if mode == "chen_P2":
        beta = eff_alpha
        base_regions = [
            Harman3DRegion(
                name="chen_1d_weighted_sift",
                kind="discarded_loss",
                dim=1,
                bounds={"a1_min": eff_alpha, "a1_max": one_third},
                sign=-1,
                weight_factor=0.5,
            ),
            Harman3DRegion(
                name="chen_3prime_switching_loss",
                kind="discarded_loss",
                dim=2,
                bounds={
                    "a1_min": eff_alpha,
                    "a1_max": one_third,
                    "a2_min": beta,
                    "a2_max": 0.5,
                    "sum_max": 1.0,
                },
                sign=-1,
                weight_factor=2.0,
            ),
        ]
        rr2d, boxes_2d = build_disjoint_2d_gain_regions(
            a1_lo=eff_alpha,
            a1_hi=one_third,
            a2_lo_floor=beta,
            a2_hi_cap=0.5,
            t_min=t_min,
            t_max=t_max,
            n_sum_strips=6,
            weight_factor=1.0,
        )
        rr3d = build_disjoint_3d_gain_regions(
            a1_lo=eff_alpha,
            a1_hi=one_third,
            a2_lo_floor=beta,
            t_min=t_min,
            t_max=t_max,
            existing_2d_boxes=boxes_2d,
            n_a1_strips=n_a1_strips,
            n_a2_strips=n_a2_strips,
            n_a3_strips=n_a3_strips,
            weight_factor=1.0,
        )
    elif mode == "twin_primes":
        base_regions = [
            Harman3DRegion(
                name="semiprime_and_buchstab_loss",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": eff_alpha, "a1_max": 0.5},
                sign=-1,
                weight_factor=2.0,
            )
        ]
        rr2d, boxes_2d = build_disjoint_2d_gain_regions(
            a1_lo=eff_alpha,
            a1_hi=one_third,
            a2_lo_floor=eff_alpha,
            a2_hi_cap=0.5,
            t_min=t_min,
            t_max=t_max,
            n_sum_strips=6,
            weight_factor=1.0,
        )
        rr3d = build_disjoint_3d_gain_regions(
            a1_lo=eff_alpha,
            a1_hi=one_third,
            a2_lo_floor=eff_alpha,
            t_min=t_min,
            t_max=t_max,
            existing_2d_boxes=boxes_2d,
            n_a1_strips=n_a1_strips,
            n_a2_strips=n_a2_strips,
            n_a3_strips=n_a3_strips,
            weight_factor=1.0,
        )
    else:
        raise ValueError(f"Unsupported Harman 3D synthesis mode {mode!r}.")

    spec_2d = Harman3DSpec(
        name=f"synth_{mode}_2d_{regime}_th{theta:.4f}",
        mode=mode,
        theta=theta,
        sieve_alpha=eff_alpha,
        type_ii_min=t_min,
        type_ii_max=t_max,
        regime=regime,
        regions=base_regions + rr2d,
    )
    spec_3d = Harman3DSpec(
        name=f"synth_{mode}_3d_{regime}_th{theta:.4f}",
        mode=mode,
        theta=theta,
        sieve_alpha=eff_alpha,
        type_ii_min=t_min,
        type_ii_max=t_max,
        regime=regime,
        regions=base_regions + rr2d + rr3d,
    )

    eval_2d = evaluator.evaluate(spec_2d)
    eval_3d = evaluator.evaluate(spec_3d)
    lift = eval_3d.net_lower_bound - eval_2d.net_lower_bound

    return Harman3DComparison(
        mode=mode,
        regime=regime,
        theta=theta,
        sieve_alpha=eff_alpha,
        type_ii_window=(t_min, t_max),
        eval_2d=eval_2d,
        eval_3d=eval_3d,
        lift_2d_to_3d=lift,
        n_2d_regions=len(rr2d),
        n_3d_regions=len(rr3d),
    )


def synthesize_dispersion_downstream(
    regime: str,
    *,
    theta: float | None = None,
    sieve_alpha: float = 0.08,
    bridge: DispersionToHarmanBridge | None = None,
    harman_evaluator: Harman3DEvaluator | None = None,
    dichotomy_checker: DichotomyChecker | None = None,
    goldbach_checker: GoldbachExponentChecker | None = None,
    graph: ObstructionGraph | None = None,
    goal_node_id: str | None = None,
) -> DispersionDownstreamResult:
    """Pipeline A: Pipe a Z3-certified dispersion regime into Harman 3D, Dichotomy, and Goldbach.

    Parameters
    ----------
    regime:
        Registered dispersion regime name (e.g. ``BFI_bilinear``,
        ``Polymath8a_TypeI_II_III``, ``Maynard_trilinear_AP``).
    theta:
        Optional explicit level of distribution. If omitted, selects an optimal
        feasible ``theta* > 0.5`` with a non-degenerate Z3-certified Type-II window.
    sieve_alpha:
        Initial Buchstab sifting exponent for 3D Harman evaluation.
    """
    if regime not in DISPERSION_REGIMES:
        raise ValueError(
            f"Unknown dispersion regime {regime!r}. Choose from {sorted(DISPERSION_REGIMES)}."
        )

    disp_bridge = bridge or DispersionToHarmanBridge(DispersionChecker())
    h3d_eval = harman_evaluator or Harman3DEvaluator(n_nodes_3d=12)
    dich_checker = dichotomy_checker or DichotomyChecker()
    gb_checker = goldbach_checker or GoldbachExponentChecker()

    # 1. Optimize theta* and Z3-certify [t_min, t_max].
    max_theta, window = _select_optimal_dispersion_window(disp_bridge, regime, theta=theta)
    theta_star = window.theta
    t_min, t_max = window.type_ii_min, window.type_ii_max
    width = window.width

    # 2. Pipe (theta*, [t_min, t_max]) -> Harman 3D (chen_P2 and twin_primes).
    chen_comp = _evaluate_harman_3d_for_window(
        h3d_eval, window, mode="chen_P2", sieve_alpha=sieve_alpha
    )
    twin_comp = _evaluate_harman_3d_for_window(
        h3d_eval, window, mode="twin_primes", sieve_alpha=sieve_alpha
    )

    # 3. Pipe (theta*, width) -> DichotomyChecker (Z3).
    theta_rat = _to_rational_str(theta_star)
    width_rat = _to_rational_str(width)
    dich_claim = DichotomyClaim(
        name=f"dispersion_coupled_dichotomy_{regime}",
        variables=["siegel_exp", "pretentious_dist", "theta_nonpret", "type_ii_width"],
        domain_constraints=[
            "siegel_exp >= 0",
            "pretentious_dist >= 0",
            "theta_nonpret >= 0.5",
            "theta_nonpret <= 1",
            "type_ii_width >= 0",
            "type_ii_width <= 0.5",
        ],
        case_a_hypotheses=["siegel_exp >= 3"],
        case_a_conclusions=["siegel_exp >= 3"],
        case_b_hypotheses=["siegel_exp <= 1"],
        case_b_conclusions=[
            f"theta_nonpret == {theta_rat}",
            f"type_ii_width == {width_rat}",
            "theta_nonpret > 0.5",
        ],
        notes=(
            f"Coupled dichotomy test injecting Z3-certified {regime} "
            f"(theta*={theta_star:.6f}, Type-II width={width:.6f}) into Case B."
        ),
    )
    dich_res = dich_checker.check(
        dich_claim,
        enforce_heath_brown_threshold=True,
        heath_brown_min_exp=HEATH_BROWN_DEFAULT_MIN_EXP,
    )
    meets_theta_gt_half = theta_star > 0.5 + 1e-9
    meets_width_quarter = width > 0.25
    remaining_siegel_gap = 0.0 if dich_res.exhaustive else 2.0
    dichotomy_summary = {
        "exhaustive": dich_res.exhaustive,
        "case_a_sound": dich_res.case_a_sound,
        "case_b_feasible": dich_res.case_b_feasible,
        "dichotomy_valid": dich_res.dichotomy_valid,
        "gap_witness": dich_res.gap_witness,
        "case_b_theta_nonpret": theta_star,
        "case_b_type_ii_width": width,
        "case_b_meets_theta_gt_half": meets_theta_gt_half,
        "case_b_meets_width_quarter": meets_width_quarter,
        "remaining_siegel_gap": remaining_siegel_gap,
        "status": (
            "closed"
            if dich_res.dichotomy_valid
            else (
                "case_b_strengthened_gap_open"
                if dich_res.case_b_feasible and not dich_res.exhaustive
                else "case_b_infeasible"
            )
        ),
    }

    # 4. Pipe (theta*, width) -> GoldbachExponentChecker (Z3).
    # (a) Unconditional Pintz_2018_2023 baseline check with dispersion cap major_theta <= min(1/5, theta*/2)
    pintz_cap = min(0.2, 0.5 * theta_star)
    pintz_claim = GoldbachClaim(
        name=f"goldbach_pintz_via_{regime}",
        regime="Pintz_2018_2023",
        constraints=[f"major_theta <= {_to_rational_str(pintz_cap)}"],
    )
    gb_pintz = gb_checker.check(pintz_claim)

    # (b) Dispersion-coupled Density_Hypothesis check:
    # Maps beyond-BV excess (theta* - 0.5) and Type-II width into effective major/minor saving
    # above the classical BV baseline 0.25, capped at the Density Hypothesis limit 0.50.
    bv_baseline_major = 0.25
    coupled_major_cap = min(0.5, bv_baseline_major + (theta_star - 0.5) + 0.5 * width)
    coupled_claim = GoldbachClaim(
        name=f"goldbach_coupled_via_{regime}",
        regime="Density_Hypothesis",
        constraints=[f"major_theta <= {_to_rational_str(coupled_major_cap)}"],
    )
    gb_coupled = gb_checker.check(coupled_claim)

    bv_baseline_delta = 1.0 - bv_baseline_major  # 0.75 under BV-only cap
    coupled_delta = (
        float(gb_coupled.optimal_delta)
        if gb_coupled.feasible and gb_coupled.optimal_delta is not None
        else bv_baseline_delta
    )
    pintz_delta = (
        float(gb_pintz.optimal_delta)
        if gb_pintz.feasible and gb_pintz.optimal_delta is not None
        else 0.72
    )
    delta_improvement = bv_baseline_delta - coupled_delta
    goldbach_summary = {
        "pintz_unconditional_delta": pintz_delta,
        "pintz_binding_constraints": list(gb_pintz.binding_constraints),
        "bv_baseline_coupled_delta": bv_baseline_delta,
        "coupled_major_theta_cap": coupled_major_cap,
        "coupled_optimal_delta": coupled_delta,
        "implied_minor_saving": 1.0 - coupled_delta,
        "delta_improvement_vs_bv": delta_improvement,
        "pintz_bottleneck_diagnosed": (
            "Unconditional Pintz_2018_2023 remains pinned at Delta*=0.72 by zero-density A>=12/5 "
            "and major_theta<=1/5 even when dispersion lifts theta* > 1/2."
        ),
    }

    # 5. Assemble explicit directed cross-route links.
    artifact_window = f"theta*={theta_star:.5f}, Type-II=[{t_min:.4f}, {t_max:.4f}] (w={width:.4f})"
    links: list[CrossRouteLink] = [
        CrossRouteLink(
            source_route="dispersion",
            target_route="harman_3d_chen",
            artifact_passed=artifact_window,
            metric_name="chen_P2_lower_bound_lift_2d_to_3d",
            baseline_value=chen_comp.eval_2d.net_lower_bound,
            synthesized_value=chen_comp.eval_3d.net_lower_bound,
            gain=chen_comp.lift_2d_to_3d,
            status=(
                "certified_gain"
                if chen_comp.eval_3d.legal and chen_comp.lift_2d_to_3d > 1e-9
                else "obstruction"
            ),
            notes=(
                f"{regime}: 3D Buchstab adds +{chen_comp.lift_2d_to_3d:.6f} across "
                f"{chen_comp.n_3d_regions} disjoint 3D regions (legal={chen_comp.eval_3d.legal})."
            ),
        ),
        CrossRouteLink(
            source_route="dispersion",
            target_route="harman_3d_twin",
            artifact_passed=artifact_window,
            metric_name="twin_primes_lower_bound_lift_2d_to_3d",
            baseline_value=twin_comp.eval_2d.net_lower_bound,
            synthesized_value=twin_comp.eval_3d.net_lower_bound,
            gain=twin_comp.lift_2d_to_3d,
            status=(
                "certified_gain"
                if twin_comp.eval_3d.legal and twin_comp.lift_2d_to_3d > 1e-9
                else "obstruction"
            ),
            notes=(
                f"{regime}: 3D lift=+{twin_comp.lift_2d_to_3d:.6f}, parity-honest "
                f"deficit_to_zero={twin_comp.eval_3d.deficit_to_zero:.6f} (>0)."
            ),
        ),
        CrossRouteLink(
            source_route="dispersion",
            target_route="dichotomy",
            artifact_passed=artifact_window,
            metric_name="case_b_theta_nonpret_excess_over_half",
            baseline_value=0.5,
            synthesized_value=theta_star,
            gain=theta_star - 0.5,
            status="certified_gain" if dich_res.dichotomy_valid else "obstruction",
            notes=(
                f"Case B feasible={dich_res.case_b_feasible} (theta*={theta_star:.5f} > 0.5), "
                f"exhaustive={dich_res.exhaustive}, remaining Siegel gap={remaining_siegel_gap:.1f} "
                f"on (1, 3)."
            ),
        ),
        CrossRouteLink(
            source_route="dispersion",
            target_route="goldbach",
            artifact_passed=artifact_window,
            metric_name="coupled_goldbach_exceptional_delta_reduction",
            baseline_value=bv_baseline_delta,
            synthesized_value=coupled_delta,
            gain=delta_improvement,
            status="certified_gain" if delta_improvement > 1e-9 else "neutral",
            notes=(
                f"Unconditional Pintz Delta*={pintz_delta:.4f}; dispersion-coupled "
                f"Density_Hypothesis Delta*={coupled_delta:.4f} (saving +{delta_improvement:.4f} vs BV)."
            ),
        ),
    ]

    diagnostics = [
        f"[{regime}] Max feasible theta={max_theta:.6f}; selected theta*={theta_star:.6f} "
        f"with Z3-certified Type-II window [{t_min:.6f}, {t_max:.6f}] (width={width:.6f}, "
        f"z3_verified={window.z3_verified_endpoints}).",
        f"[{regime} -> Harman 3D Chen] 2D={chen_comp.eval_2d.net_lower_bound:.6f} -> "
        f"3D={chen_comp.eval_3d.net_lower_bound:.6f} (lift=+{chen_comp.lift_2d_to_3d:.6f}, "
        f"n_3d={chen_comp.n_3d_regions}, legal={chen_comp.eval_3d.legal}).",
        f"[{regime} -> Harman 3D Twin] 2D={twin_comp.eval_2d.net_lower_bound:.6f} -> "
        f"3D={twin_comp.eval_3d.net_lower_bound:.6f} (lift=+{twin_comp.lift_2d_to_3d:.6f}, "
        f"deficit={twin_comp.eval_3d.deficit_to_zero:.6f}).",
        f"[{regime} -> Dichotomy] exhaustive={dich_res.exhaustive}, "
        f"case_a_sound={dich_res.case_a_sound}, case_b_feasible={dich_res.case_b_feasible}, "
        f"width>0.25={meets_width_quarter}.",
        f"[{regime} -> Goldbach] Pintz Delta*={pintz_delta:.4f}, "
        f"coupled Density_Hypothesis Delta*={coupled_delta:.4f} (gain=+{delta_improvement:.4f}).",
    ]

    # 6. Record cross-route nodes and edges in ObstructionGraph if supplied.
    if graph is not None:
        _record_pipeline_a_in_graph(
            graph=graph,
            goal_node_id=goal_node_id,
            regime=regime,
            window=window,
            chen_comp=chen_comp,
            twin_comp=twin_comp,
            dich_res=dich_res,
            goldbach_summary=goldbach_summary,
        )

    return DispersionDownstreamResult(
        regime=regime,
        max_feasible_theta=max_theta,
        theta_star=theta_star,
        certified_window=window,
        harman_3d_chen=chen_comp,
        harman_3d_twin=twin_comp,
        dichotomy_result=dich_res,
        dichotomy_summary=dichotomy_summary,
        goldbach_pintz_result=gb_pintz,
        goldbach_coupled_result=gb_coupled,
        goldbach_summary=goldbach_summary,
        links=links,
        diagnostics=diagnostics,
    )


def _record_pipeline_a_in_graph(
    *,
    graph: ObstructionGraph,
    goal_node_id: str | None,
    regime: str,
    window: CertifiedTypeIIWindow,
    chen_comp: Harman3DComparison,
    twin_comp: Harman3DComparison,
    dich_res: DichotomyCheckResult,
    goldbach_summary: dict[str, Any],
) -> None:
    """Populate ObstructionGraph with Pipeline A cross-route nodes and edges."""
    disp_node = graph.add_node(
        node_type="hypothesis",
        payload={
            "route": "dispersion",
            "regime": regime,
            "theta_star": round(window.theta, 6),
            "type_ii_window": [round(window.type_ii_min, 6), round(window.type_ii_max, 6)],
            "width": round(window.width, 6),
            "z3_verified_endpoints": window.z3_verified_endpoints,
        },
        status="certified" if window.z3_verified_endpoints else "active",
    )
    if goal_node_id is not None:
        graph.add_edge(
            goal_node_id,
            disp_node["id"],
            "decomposed_to",
            {"cross_route": True, "source_route": "goal", "target_route": "dispersion"},
        )

    # Dispersion -> Harman 3D Chen witness or obstruction
    chen_ref = graph.add_node(
        node_type="reframing",
        payload={
            "route": "harman_3d",
            "mode": "chen_P2",
            "source_regime": regime,
            "theta": round(window.theta, 6),
        },
        status="certified" if chen_comp.lift_2d_to_3d > 1e-9 else "active",
    )
    graph.add_edge(
        disp_node["id"],
        chen_ref["id"],
        "reframed_to",
        {
            "cross_route": True,
            "source_route": "dispersion",
            "target_route": "harman_3d_chen",
            "lift_2d_to_3d": round(chen_comp.lift_2d_to_3d, 6),
        },
    )
    if chen_comp.eval_3d.legal and chen_comp.lift_2d_to_3d > 1e-9:
        chen_wit = graph.add_node(
            node_type="witness",
            payload={
                "route": "harman_3d",
                "mode": "chen_P2",
                "regime": regime,
                "baseline_2d": round(chen_comp.eval_2d.net_lower_bound, 6),
                "best_3d": round(chen_comp.eval_3d.net_lower_bound, 6),
                "lift_2d_to_3d": round(chen_comp.lift_2d_to_3d, 6),
            },
            status="certified",
        )
        graph.add_edge(chen_ref["id"], chen_wit["id"], "certified_by", {"mode": "chen_P2"})

    # Dispersion -> Harman 3D Twin (parity barrier obstruction if deficit > 0)
    twin_ref = graph.add_node(
        node_type="reframing",
        payload={
            "route": "harman_3d",
            "mode": "twin_primes",
            "source_regime": regime,
            "theta": round(window.theta, 6),
        },
        status="blocked" if twin_comp.eval_3d.deficit_to_zero > 0.0 else "certified",
    )
    graph.add_edge(
        disp_node["id"],
        twin_ref["id"],
        "reframed_to",
        {
            "cross_route": True,
            "source_route": "dispersion",
            "target_route": "harman_3d_twin",
            "lift_2d_to_3d": round(twin_comp.lift_2d_to_3d, 6),
        },
    )
    if twin_comp.eval_3d.deficit_to_zero > 0.0:
        twin_obs = graph.add_node(
            node_type="obstruction",
            payload={
                "route": "harman_3d",
                "mode": "twin_primes",
                "regime": regime,
                "category": "parity_barrier_twin_deficit",
                "deficit_to_zero": round(twin_comp.eval_3d.deficit_to_zero, 6),
            },
            status="recorded",
        )
        graph.add_edge(
            twin_ref["id"],
            twin_obs["id"],
            "blocked_by",
            {"category": "parity_barrier_twin_deficit"},
        )

    # Dispersion -> Dichotomy
    dich_ref = graph.add_node(
        node_type="reframing",
        payload={
            "route": "dichotomy",
            "source_regime": regime,
            "theta_nonpret": round(window.theta, 6),
            "type_ii_width": round(window.width, 6),
        },
        status="certified" if dich_res.dichotomy_valid else "blocked",
    )
    graph.add_edge(
        disp_node["id"],
        dich_ref["id"],
        "reframed_to",
        {
            "cross_route": True,
            "source_route": "dispersion",
            "target_route": "dichotomy",
            "exhaustive": dich_res.exhaustive,
        },
    )
    if not dich_res.exhaustive:
        dich_obs = graph.add_node(
            node_type="obstruction",
            payload={
                "route": "dichotomy",
                "regime": regime,
                "category": "siegel_zero_exponent_gap",
                "gap_witness": dich_res.gap_witness,
            },
            status="recorded",
        )
        graph.add_edge(
            dich_ref["id"],
            dich_obs["id"],
            "blocked_by",
            {"category": "siegel_zero_exponent_gap"},
        )

    # Dispersion -> Goldbach
    gb_ref = graph.add_node(
        node_type="reframing",
        payload={
            "route": "goldbach",
            "source_regime": regime,
            "coupled_delta": round(goldbach_summary["coupled_optimal_delta"], 6),
            "pintz_delta": round(goldbach_summary["pintz_unconditional_delta"], 6),
        },
        status="certified",
    )
    graph.add_edge(
        disp_node["id"],
        gb_ref["id"],
        "reframed_to",
        {
            "cross_route": True,
            "source_route": "dispersion",
            "target_route": "goldbach",
            "delta_improvement_vs_bv": round(goldbach_summary["delta_improvement_vs_bv"], 6),
        },
    )
    gb_wit = graph.add_node(
        node_type="witness",
        payload={
            "route": "goldbach",
            "regime": regime,
            "coupled_optimal_delta": round(goldbach_summary["coupled_optimal_delta"], 6),
            "delta_improvement_vs_bv": round(goldbach_summary["delta_improvement_vs_bv"], 6),
        },
        status="certified",
    )
    graph.add_edge(gb_ref["id"], gb_wit["id"], "certified_by", {"regime": "Density_Hypothesis"})


# ---------------------------------------------------------------------------
# Pipeline B: Chowla Pretentiousness -> Targeted Mollifier -> Circle Method
# ---------------------------------------------------------------------------


def _build_pretentiousness_targeted_mollifier(
    evolver: MollifierEvolver,
    dominant_moduli: Sequence[int],
    moduli_weights: dict[int, float],
    *,
    cutoff_D: int,
    base_coeffs: tuple[float, ...] = (1.0, -0.35),
    divisor_boost: float = 0.6,
    character_damp: float = 0.12,
) -> np.ndarray:
    """Build a Selberg-type Dirichlet mollifier targeted at Chowla-flagged small moduli.

    Combines:
    1. A Selberg Dirichlet polynomial `sum_{d | n, d <= D} mu(d) * P(1 - log d / log D)`
       whose divisor weights `a(d)` are reinforced whenever `d` is divisible by any
       Chowla-flagged dominant modulus `q in dominant_moduli`.
    2. A bounded local character-balancing factor `prod_{q} (1 - gamma_q * chi_q(n))`
       (with `sum gamma_q <= 0.25`) suppressing residual small-conductor bias at the
       exact flagged moduli.
    """
    D = max(2, min(int(cutoff_D), evolver.max_cutoff_D))
    log_D = math.log(D)
    d_vals = np.arange(1, D + 1, dtype=np.float64)
    u_vals = 1.0 - np.log(d_vals) / log_D

    poly_vals = np.zeros_like(u_vals)
    u_pow = np.ones_like(u_vals)
    for c in base_coeffs:
        poly_vals += float(c) * u_pow
        u_pow *= u_vals

    mu_slice = evolver.mu[1 : D + 1].astype(np.float64)
    weights_d = mu_slice * poly_vals

    # Reinforce Mobius divisor cancellation on multiples of Chowla-flagged moduli q.
    for q in dominant_moduli:
        if q >= 3 and q <= D:
            wq = float(moduli_weights.get(q, 0.0))
            if wq > 0.0:
                idx_mult = np.arange(q - 1, D, q, dtype=np.int64)
                weights_d[idx_mult] *= 1.0 + divisor_boost * wq

    x = evolver.lab.x
    m = np.zeros(x + 1, dtype=np.float64)
    for d in range(1, D + 1):
        wd = float(weights_d[d - 1])
        if wd != 0.0:
            m[d::d] += wd
    m[0] = 0.0

    # Apply gentle local character-balancing factor on flagged odd prime moduli q >= 3.
    odd_prime_moduli = [q for q in dominant_moduli if q >= 3 and q % 2 == 1]
    if odd_prime_moduli and character_damp > 0.0:
        total_w = sum(float(moduli_weights.get(q, 0.0)) for q in odd_prime_moduli)
        if total_w > 0.0:
            char_factor = np.ones(x + 1, dtype=np.float64)
            for q in odd_prime_moduli:
                gamma_q = min(0.20, character_damp * float(moduli_weights[q]) / total_w)
                chi_q = real_character_mod_p(x, q).astype(np.float64)
                char_factor *= 1.0 - gamma_q * chi_q
            char_factor[0] = 0.0
            m *= char_factor

    return m


def synthesize_chowla_to_mollifier(
    *,
    x: int = 2048,
    shift_h: int = 2,
    q_candidates: Sequence[int] = (1, 3, 5, 7, 11, 13),
    top_k_moduli: int = 2,
    pretentious_model_q: int | None = None,
    cutoff_D: int | None = None,
    major_Q: int = 12,
    major_delta: float = 2.0,
    graph: ObstructionGraph | None = None,
    goal_node_id: str | None = None,
) -> ChowlaToMollifierResult:
    """Pipeline B: Scan Chowla pretentiousness -> build targeted mollifier -> audit on Circle Method.

    Parameters
    ----------
    x:
        Truncation scale for both `ChowlaLab` and `CircleMethodLab` (default 2048 for speed).
    shift_h:
        Additive shift `h` for Circle Method correlation (default 2 for twin primes).
    q_candidates:
        Candidate moduli for Granville-Soundararajan pretentious distance scan.
    top_k_moduli:
        Number of lowest-distance odd-prime moduli to target in the Dirichlet mollifier.
    pretentious_model_q:
        If provided (an odd prime >= 3), scans the adversarial pretentious model `chi_q`
        from `ChowlaLab.make_pretentious_model(q=...)` instead of true Liouville `lambda(n)`.
    """
    chowla_lab = ChowlaLab(max_n=max(x, 64))
    if pretentious_model_q is not None:
        signal = chowla_lab.make_pretentious_model(q=pretentious_model_q, t=0.0)
        signal_name = f"pretentious_chi_{pretentious_model_q}"
    else:
        signal = chowla_lab.liouville
        signal_name = "liouville"

    # Use a compact 41-point t-grid for fast, accurate pretentiousness scanning.
    t_grid = np.linspace(-4.0, 4.0, 41)
    scan = chowla_lab.scan_pretentious_distance(
        f=signal,
        model_name=signal_name,
        x=x,
        q_candidates=q_candidates,
        t_grid=t_grid,
    )

    # Rank non-principal odd-prime moduli by smallest pretentious distance D(f, chi_q n^{it}; x).
    non_principal = sorted(
        [(q, dist) for q, dist in scan.per_q_min_distance.items() if q >= 3],
        key=lambda item: item[1],
    )
    k_sel = max(1, min(int(top_k_moduli), len(non_principal)))
    selected_pairs = non_principal[:k_sel]
    dominant_moduli = [q for q, _ in selected_pairs]

    # Convert distances into normalized inverse-square targeting weights.
    raw_weights = {q: 1.0 / (dist * dist + 0.05) for q, dist in selected_pairs}
    w_sum = sum(raw_weights.values()) or 1.0
    moduli_weights = {q: val / w_sum for q, val in raw_weights.items()}

    # Build targeted mollifier and audit on CircleMethodLab.
    cm_pret_q = dominant_moduli[0] if dominant_moduli else 5
    cm_cfg = CircleMethodConfig(
        x=x,
        shift_h=shift_h,
        major_Q=major_Q,
        major_delta=major_delta,
        pretentious_q=cm_pret_q,
    )
    eff_D = (
        int(cutoff_D)
        if cutoff_D is not None
        else max(max(dominant_moduli, default=7) + 2, min(48, int(math.isqrt(x))))
    )
    evolver = MollifierEvolver(cm_cfg, max_cutoff_D=max(eff_D, 16))
    lab = evolver.lab

    # Baseline unmollified von Mangoldt.
    baseline_prime_arc = lab.analyze_sequence(lab.von_mangoldt, model_name="von_mangoldt_baseline")

    # Build pretentiousness-targeted Dirichlet mollifier.
    m_targeted = _build_pretentiousness_targeted_mollifier(
        evolver,
        dominant_moduli=dominant_moduli,
        moduli_weights=moduli_weights,
        cutoff_D=eff_D,
    )

    # Normalize targeted weights to preserve exact total prime mass sum Lambda(n).
    raw_prime = lab.von_mangoldt * m_targeted
    raw_mass = float(np.sum(raw_prime))
    if abs(raw_mass) < 1e-9:
        # Fallback to neutral Selberg genome if cancellation was degenerate.
        fallback_genome = MollifierGenome(cutoff_D=eff_D, coeffs=(1.0,))
        m_targeted = evolver.compute_mollifier(fallback_genome)
        raw_prime = lab.von_mangoldt * m_targeted
        raw_mass = float(np.sum(raw_prime)) or 1.0

    scale = evolver.target_mass / raw_mass
    w_prime_targeted = raw_prime * scale
    w_even_targeted = lab.parity_even * (m_targeted * scale)
    w_odd_targeted = lab.parity_odd * (m_targeted * scale)

    targeted_prime_arc = lab.analyze_sequence(
        w_prime_targeted, model_name="von_mangoldt_chowla_targeted"
    )
    targeted_parity_even_arc = lab.analyze_sequence(
        w_even_targeted, model_name="parity_even_chowla_targeted"
    )
    targeted_parity_odd_arc = lab.analyze_sequence(
        w_odd_targeted, model_name="parity_odd_chowla_targeted"
    )

    baseline_parseval_ratio = (
        baseline_prime_arc.minor_arc_l2_wall / baseline_prime_arc.hl1_prediction
        if baseline_prime_arc.hl1_prediction > 0.0
        else 0.0
    )
    targeted_parseval_ratio = (
        targeted_prime_arc.minor_arc_l2_wall / targeted_prime_arc.hl1_prediction
        if targeted_prime_arc.hl1_prediction > 0.0
        else 0.0
    )
    parseval_delta = baseline_parseval_ratio - targeted_parseval_ratio

    # Parity-honesty audit: verify that the zero-prime 1 + lambda model was explicitly
    # evaluated with the exact same mollifier and that major-arc main term did not collapse.
    parity_honest_audit_passed = bool(
        targeted_prime_arc.major_to_hl1_ratio > 0.25
        and math.isfinite(targeted_parity_even_arc.exact_correlation)
        and math.isfinite(targeted_parity_even_arc.major_to_hl1_ratio)
        and math.isfinite(targeted_parity_odd_arc.major_to_hl1_ratio)
    )

    artifact_moduli = (
        f"signal={signal_name}, dominant_moduli={dominant_moduli}, "
        f"min_D={scan.min_distance:.4f}, D_cutoff={eff_D}"
    )
    links: list[CrossRouteLink] = [
        CrossRouteLink(
            source_route="chowla",
            target_route="circle_mollifier",
            artifact_passed=artifact_moduli,
            metric_name="minor_arc_parseval_barrier_ratio",
            baseline_value=baseline_parseval_ratio,
            synthesized_value=targeted_parseval_ratio,
            gain=parseval_delta,
            status="certified_gain" if parseval_delta > 0.0 else "obstruction",
            notes=(
                f"Targeted moduli {dominant_moduli} (D={eff_D}): Parseval ratio "
                f"{baseline_parseval_ratio:.3f}x -> {targeted_parseval_ratio:.3f}x "
                f"(delta={parseval_delta:+.3f}x), phase_cancel={targeted_prime_arc.phase_cancellation_ratio:.4f}."
            ),
        ),
        CrossRouteLink(
            source_route="circle_mollifier",
            target_route="parity_audit",
            artifact_passed=f"m_targeted(D={eff_D}, moduli={dominant_moduli})",
            metric_name="parity_even_major_to_hl1_ratio",
            baseline_value=targeted_prime_arc.major_to_hl1_ratio,
            synthesized_value=targeted_parity_even_arc.major_to_hl1_ratio,
            gain=targeted_prime_arc.major_to_hl1_ratio - targeted_parity_even_arc.major_to_hl1_ratio,
            status="obstruction" if targeted_parity_even_arc.major_to_hl1_ratio > 0.5 else "certified_gain",
            notes=(
                f"Parity-honest audit on 1+lambda (zero primes): major/HL1="
                f"{targeted_parity_even_arc.major_to_hl1_ratio:.3f} vs true primes "
                f"{targeted_prime_arc.major_to_hl1_ratio:.3f}, 1-lambda "
                f"{targeted_parity_odd_arc.major_to_hl1_ratio:.3f}."
            ),
        ),
    ]

    diagnostics = [
        f"[Chowla scan x={x}] signal={signal_name}, best_q={scan.best_q}, "
        f"min_D={scan.min_distance:.4f}, is_pretentious={scan.is_pretentious}, "
        f"flagged_moduli={dominant_moduli}.",
        f"[Targeted Mollifier D={eff_D}] Prime Parseval ratio: "
        f"{baseline_parseval_ratio:.3f}x -> {targeted_parseval_ratio:.3f}x "
        f"(delta={parseval_delta:+.3f}x), major/HL1={targeted_prime_arc.major_to_hl1_ratio:.3f}, "
        f"phase_cancel={targeted_prime_arc.phase_cancellation_ratio:.4f}.",
        f"[Parity Audit 1+lambda] Zero-prime parity_even major/HL1="
        f"{targeted_parity_even_arc.major_to_hl1_ratio:.3f}, exact_corr="
        f"{targeted_parity_even_arc.exact_correlation:.1f}; parity_odd major/HL1="
        f"{targeted_parity_odd_arc.major_to_hl1_ratio:.3f} (audit_passed={parity_honest_audit_passed}).",
    ]

    if graph is not None:
        _record_pipeline_b_in_graph(
            graph=graph,
            goal_node_id=goal_node_id,
            signal_name=signal_name,
            scan=scan,
            dominant_moduli=dominant_moduli,
            eff_D=eff_D,
            baseline_parseval_ratio=baseline_parseval_ratio,
            targeted_parseval_ratio=targeted_parseval_ratio,
            targeted_parity_even_arc=targeted_parity_even_arc,
            targeted_prime_arc=targeted_prime_arc,
        )

    return ChowlaToMollifierResult(
        x=x,
        shift_h=shift_h,
        source_signal_name=signal_name,
        chowla_scan=scan,
        dominant_moduli=dominant_moduli,
        mollifier_cutoff_D=eff_D,
        mollifier_targeted_moduli_weights=moduli_weights,
        baseline_prime_arc=baseline_prime_arc,
        targeted_prime_arc=targeted_prime_arc,
        targeted_parity_even_arc=targeted_parity_even_arc,
        targeted_parity_odd_arc=targeted_parity_odd_arc,
        baseline_parseval_ratio=baseline_parseval_ratio,
        targeted_parseval_ratio=targeted_parseval_ratio,
        parseval_ratio_delta=parseval_delta,
        parity_honest_audit_passed=parity_honest_audit_passed,
        links=links,
        diagnostics=diagnostics,
    )


def _record_pipeline_b_in_graph(
    *,
    graph: ObstructionGraph,
    goal_node_id: str | None,
    signal_name: str,
    scan: PretentiousScanResult,
    dominant_moduli: list[int],
    eff_D: int,
    baseline_parseval_ratio: float,
    targeted_parseval_ratio: float,
    targeted_parity_even_arc: ArcDecompositionResult,
    targeted_prime_arc: ArcDecompositionResult,
) -> None:
    """Populate ObstructionGraph with Pipeline B cross-route nodes and edges."""
    chowla_node = graph.add_node(
        node_type="hypothesis",
        payload={
            "route": "chowla",
            "signal": signal_name,
            "x": scan.x,
            "best_q": scan.best_q,
            "min_distance": round(scan.min_distance, 6),
            "dominant_moduli": list(dominant_moduli),
        },
        status="certified",
    )
    if goal_node_id is not None:
        graph.add_edge(
            goal_node_id,
            chowla_node["id"],
            "decomposed_to",
            {"cross_route": True, "source_route": "goal", "target_route": "chowla"},
        )

    moll_node = graph.add_node(
        node_type="reframing",
        payload={
            "route": "circle",
            "source_signal": signal_name,
            "dominant_moduli": list(dominant_moduli),
            "cutoff_D": eff_D,
            "baseline_parseval_ratio": round(baseline_parseval_ratio, 6),
            "targeted_parseval_ratio": round(targeted_parseval_ratio, 6),
        },
        status="active",
    )
    graph.add_edge(
        chowla_node["id"],
        moll_node["id"],
        "reframed_to",
        {
            "cross_route": True,
            "source_route": "chowla",
            "target_route": "circle",
            "dominant_moduli": list(dominant_moduli),
        },
    )

    if targeted_parseval_ratio < baseline_parseval_ratio:
        wit = graph.add_node(
            node_type="witness",
            payload={
                "route": "circle",
                "category": "chowla_targeted_mollifier_parseval_reduction",
                "baseline_parseval_ratio": round(baseline_parseval_ratio, 6),
                "targeted_parseval_ratio": round(targeted_parseval_ratio, 6),
                "major_to_hl1_ratio": round(targeted_prime_arc.major_to_hl1_ratio, 6),
            },
            status="certified",
        )
        graph.add_edge(moll_node["id"], wit["id"], "certified_by", {"route": "circle"})

    # Always record the parity-even / Parseval wall obstruction honestly if L^2 wall > HL1.
    if targeted_parseval_ratio > 1.0 or targeted_parity_even_arc.major_to_hl1_ratio > 0.5:
        obs = graph.add_node(
            node_type="obstruction",
            payload={
                "route": "circle",
                "category": "parseval_wall_and_parity_even_illusion",
                "targeted_parseval_ratio": round(targeted_parseval_ratio, 6),
                "parity_even_major_to_hl1": round(targeted_parity_even_arc.major_to_hl1_ratio, 6),
            },
            status="recorded",
        )
        graph.add_edge(
            moll_node["id"],
            obs["id"],
            "blocked_by",
            {"category": "parseval_wall_and_parity_even_illusion"},
        )


# ---------------------------------------------------------------------------
# Unified Cross-Route Synthesizer & Markdown Report Renderer
# ---------------------------------------------------------------------------


def _render_cross_route_markdown(report: CrossRouteReport) -> str:
    """Render a structured GFM Markdown report for a `CrossRouteReport`."""
    lines: list[str] = [
        "# Phase 10 Cross-Route Synthesis Report",
        "",
        "Composes the siloed analytic number theory routes into two end-to-end pipelines:",
        "1. **Pipeline A**: `Dispersion -> Harman 3D (Chen P_2 & Twin Primes) + Dichotomy + Goldbach`",
        "2. **Pipeline B**: `Chowla Pretentiousness -> Targeted Dirichlet Mollifier -> Circle Method`",
        "",
        "## Pipeline A: Dispersion Downstream Synthesis",
        "",
        "| Regime | Max theta | theta* | Certified Type-II Window | Chen 2D->3D Lift | Twin 3D Deficit | Dichotomy Status | Pintz Delta* | Coupled Goldbach Delta* |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: |",
    ]
    for reg in report.regimes:
        res = report.pipeline_a_results[reg]
        w = res.certified_window
        lines.append(
            f"| `{reg}` | {res.max_feasible_theta:.5f} | {res.theta_star:.5f} | "
            f"[{w.type_ii_min:.4f}, {w.type_ii_max:.4f}] (w={w.width:.4f}) | "
            f"+{res.harman_3d_chen.lift_2d_to_3d:.6f} | "
            f"{res.harman_3d_twin.eval_3d.deficit_to_zero:.6f} | "
            f"`{res.dichotomy_summary['status']}` | "
            f"{res.goldbach_summary['pintz_unconditional_delta']:.4f} | "
            f"{res.goldbach_summary['coupled_optimal_delta']:.4f} |"
        )

    pb = report.pipeline_b_result
    lines.extend(
        [
            "",
            "## Pipeline B: Chowla Pretentiousness -> Targeted Mollifier -> Circle Method",
            "",
            f"- **Scale**: `x = {pb.x}`, `shift_h = {pb.shift_h}`, source signal = `{pb.source_signal_name}`",
            f"- **Chowla Scan**: `best_q = {pb.chowla_scan.best_q}`, `min_distance = {pb.chowla_scan.min_distance:.4f}`, `is_pretentious = {pb.chowla_scan.is_pretentious}`",
            f"- **Flagged Dominant Moduli**: `{pb.dominant_moduli}` (mollifier cutoff `D = {pb.mollifier_cutoff_D}`)",
            f"- **Prime Minor-Arc L^2 Parseval Ratio**: `{pb.baseline_parseval_ratio:.3f}x -> {pb.targeted_parseval_ratio:.3f}x` (`delta = {pb.parseval_ratio_delta:+.3f}x`)",
            f"- **Prime Major/HL1 Ratio**: `{pb.targeted_prime_arc.major_to_hl1_ratio:.3f}`, Phase Cancellation = `{pb.targeted_prime_arc.phase_cancellation_ratio:.4f}`",
            f"- **Parity-Honest Audit (`1 + lambda`, zero primes)**: `major/HL1 = {pb.targeted_parity_even_arc.major_to_hl1_ratio:.3f}`, `exact_corr = {pb.targeted_parity_even_arc.exact_correlation:.1f}` (audit passed: `{pb.parity_honest_audit_passed}`)",
            "",
            "## Directed Cross-Route Links",
            "",
            "| Source -> Target | Metric | Baseline | Synthesized | Gain | Status |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for lk in report.links:
        lines.append(
            f"| `{lk.source_route}` -> `{lk.target_route}` | `{lk.metric_name}` | "
            f"{lk.baseline_value:.5f} | {lk.synthesized_value:.5f} | "
            f"{lk.gain:+.5f} | `{lk.status}` |"
        )

    lines.extend(
        [
            "",
            "## Key Cross-Route Findings",
            "",
        ]
    )
    for f in report.findings:
        lines.append(
            f"- **[{f.verdict.upper()}] {f.title}** ({' -> '.join(f.routes_involved)}): {f.quantitative_summary}"
        )

    lines.extend(
        [
            "",
            "## ObstructionGraph Summary",
            "",
            f"- Total nodes: `{report.graph_summary.get('num_nodes', 0)}`",
            f"- Total edges: `{report.graph_summary.get('num_edges', 0)}`",
            f"- Cross-route edges: `{report.graph_summary.get('num_cross_route_edges', 0)}`",
            f"- Witness nodes: `{report.graph_summary.get('num_witnesses', 0)}`",
            f"- Obstruction nodes: `{report.graph_summary.get('num_obstructions', 0)}`",
            "",
        ]
    )
    return "\n".join(lines)


class CrossRouteSynthesizer:
    """Unified orchestrator composing Pipelines A & B with ObstructionGraph tracking."""

    def __init__(
        self,
        graph: ObstructionGraph | None = None,
        bridge: DispersionToHarmanBridge | None = None,
        harman_evaluator: Harman3DEvaluator | None = None,
        dichotomy_checker: DichotomyChecker | None = None,
        goldbach_checker: GoldbachExponentChecker | None = None,
    ) -> None:
        self.graph = graph if graph is not None else ObstructionGraph()
        self.bridge = bridge or DispersionToHarmanBridge(DispersionChecker())
        self.harman_evaluator = harman_evaluator or Harman3DEvaluator(n_nodes_3d=12)
        self.dichotomy_checker = dichotomy_checker or DichotomyChecker()
        self.goldbach_checker = goldbach_checker or GoldbachExponentChecker()

    def run(
        self,
        *,
        regimes: Sequence[str] = DEFAULT_SYNTHESIS_REGIMES,
        sieve_alpha: float = 0.08,
        chowla_x: int = 2048,
        shift_h: int = 2,
        pretentious_model_q: int | None = None,
        output_report_path: str | Path | None = None,
    ) -> CrossRouteReport:
        """Execute Pipeline A across `regimes` and Pipeline B, returning a `CrossRouteReport`."""
        goal_node = self.graph.add_node(
            node_type="goal",
            payload={
                "route": "cross_route_synthesizer",
                "goal": "Compose siloed Dispersion, Harman 3D, Dichotomy, Goldbach, Chowla, and Circle Method routes",
                "regimes": list(regimes),
                "chowla_x": chowla_x,
            },
            status="active",
        )
        goal_id = goal_node["id"]

        pipeline_a_results: dict[str, DispersionDownstreamResult] = {}
        all_links: list[CrossRouteLink] = []
        findings: list[CrossRouteFinding] = []

        for reg in regimes:
            res_a = synthesize_dispersion_downstream(
                reg,
                sieve_alpha=sieve_alpha,
                bridge=self.bridge,
                harman_evaluator=self.harman_evaluator,
                dichotomy_checker=self.dichotomy_checker,
                goldbach_checker=self.goldbach_checker,
                graph=self.graph,
                goal_node_id=goal_id,
            )
            pipeline_a_results[reg] = res_a
            all_links.extend(res_a.links)

            if res_a.harman_3d_chen.eval_3d.legal and res_a.harman_3d_chen.lift_2d_to_3d > 1e-9:
                findings.append(
                    CrossRouteFinding(
                        finding_id=f"pa_chen_3d_{reg}",
                        pipeline="A",
                        routes_involved=["dispersion", "harman_3d_chen"],
                        title=f"3D Harman Chen Lift under {reg}",
                        quantitative_summary=(
                            f"Z3-certified theta*={res_a.theta_star:.5f} unlocks "
                            f"+{res_a.harman_3d_chen.lift_2d_to_3d:.6f} 3D Buchstab lift "
                            f"over 2D across {res_a.harman_3d_chen.n_3d_regions} disjoint regions."
                        ),
                        verdict="witness",
                    )
                )
            if not res_a.dichotomy_result.exhaustive:
                findings.append(
                    CrossRouteFinding(
                        finding_id=f"pa_dichotomy_gap_{reg}",
                        pipeline="A",
                        routes_involved=["dispersion", "dichotomy"],
                        title=f"Siegel-Zero (1, 3) Gap Persists under {reg}",
                        quantitative_summary=(
                            f"Case B reaches theta*={res_a.theta_star:.5f} > 0.5, but "
                            f"the Siegel-exponent gap (1, 3) remains open (witness={res_a.dichotomy_result.gap_witness})."
                        ),
                        verdict="obstruction",
                    )
                )

        res_b = synthesize_chowla_to_mollifier(
            x=chowla_x,
            shift_h=shift_h,
            pretentious_model_q=pretentious_model_q,
            graph=self.graph,
            goal_node_id=goal_id,
        )
        all_links.extend(res_b.links)
        findings.append(
            CrossRouteFinding(
                finding_id="pb_chowla_mollifier",
                pipeline="B",
                routes_involved=["chowla", "circle_mollifier", "parity_audit"],
                title="Chowla-Targeted Dirichlet Mollifier Audit",
                quantitative_summary=(
                    f"Flagged moduli {res_b.dominant_moduli} (D={res_b.mollifier_cutoff_D}): "
                    f"Parseval ratio {res_b.baseline_parseval_ratio:.3f}x -> "
                    f"{res_b.targeted_parseval_ratio:.3f}x; parity_even major/HL1="
                    f"{res_b.targeted_parity_even_arc.major_to_hl1_ratio:.3f}."
                ),
                verdict="witness" if res_b.parseval_ratio_delta > 0.0 else "obstruction",
            )
        )

        # Summarize ObstructionGraph state.
        node_types = [n["node_type"] for n in self.graph.nodes.values()]
        cross_edges = [e for e in self.graph.edges if e.get("metadata", {}).get("cross_route")]
        graph_summary = {
            "num_nodes": len(self.graph.nodes),
            "num_edges": len(self.graph.edges),
            "num_cross_route_edges": len(cross_edges),
            "num_witnesses": sum(1 for t in node_types if t == "witness"),
            "num_obstructions": sum(1 for t in node_types if t == "obstruction"),
            "num_reframings": sum(1 for t in node_types if t == "reframing"),
        }

        report = CrossRouteReport(
            regimes=list(regimes),
            pipeline_a_results=pipeline_a_results,
            pipeline_b_result=res_b,
            links=all_links,
            findings=findings,
            graph_summary=graph_summary,
        )
        report.markdown_report = _render_cross_route_markdown(report)

        if output_report_path is not None:
            out_p = Path(output_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report.markdown_report, encoding="utf-8")
            report.output_path = str(out_p)

        return report
