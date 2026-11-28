"""Coupled Z3-Dispersion -> Harman/Chen P_2 Buchstab Optimizer (Phase 7 Workstream 3).

Bridges Z3-certified bilinear/trilinear dispersion exponent regions (`dispersion_axioms.py`)
directly into the hardened Harman/Chen Buchstab sieve evaluator (`harman_sieve.py`) and
symbolic tree evolver (`symbolic_search.py`).

Implements:
1. `DispersionToHarmanBridge`:
   - Uses Z3 `DispersionChecker` to derive and endpoint-verify the exact mathematically sound
     universal Type II window `[type_ii_min, type_ii_max]` at any target level `theta` in
     any registered dispersion regime (`BFI_bilinear`, `Zhang_smooth_dispersion`,
     `Polymath8a_TypeI_II_III`, `Maynard_trilinear_AP`, plus `unconditional_BV`).
2. `ChenP2Optimizer`:
   - Maximizes Chen's `p + 2 = P_2` lower-bound constant under Z3-certified dispersion regimes.
   - Maximizes the `P_2` smallest-prime-factor exponent `delta_max` in `[0.10, 1/3]` (squeezing
     `p + 2 = p_1 p_2` toward Twin Primes `P_1`) while maintaining `legal == True` and
     `net_lower_bound > 0`.
   - Minimizes the parity-honest Twin Primes Buchstab deficit (`target="twin_primes"`) using
     each regime's Z3-certified `(theta, type_ii_min, type_ii_max)` without violating the
     parity barrier (`deficit_to_zero > 0`).
   - Produces a full cross-regime `CoupledHarmanReport` and GFM Markdown report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from hl1_harness.dispersion_axioms import (
    DISPERSION_REGIMES,
    DispersionChecker,
    DispersionClaim,
)
from hl1_harness.harman_sieve import (
    DecompositionRegion,
    HarmanDecompositionSpec,
    HarmanEvaluationResult,
    HarmanSieveEvaluator,
)
from hl1_harness.symbolic_search import HarmanTreeEvolver

DEFAULT_SWEEP_REGIMES: tuple[str, ...] = (
    "unconditional_BV",
    "Zhang_smooth_dispersion",
    "Polymath8a_TypeI_II_III",
    "BFI_bilinear",
    "Maynard_trilinear_AP",
)


def _float_to_rational_str(val: float, max_denom: int = 100_000) -> str:
    """Format a float as an exact rational string 'p/q' for Z3 constraint parsing."""
    frac = Fraction(val).limit_denominator(max_denom)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CertifiedTypeIIWindow:
    """Z3-certified universal Type II exponent window [type_ii_min, type_ii_max] at a given theta."""

    regime: str
    theta: float
    type_ii_min: float
    type_ii_max: float
    width: float
    z3_verified_endpoints: bool
    diagnostics: list[str]
    feasible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChenConstantResult:
    """Result of maximizing Chen's p + 2 = P_2 lower-bound constant in a dispersion regime."""

    regime: str
    best_theta: float
    certified_window: CertifiedTypeIIWindow
    best_sieve_alpha: float
    best_net_lower_bound: float
    best_spec: HarmanDecompositionSpec
    best_evaluation: HarmanEvaluationResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeltaMaxResult:
    """Result of maximizing the P_2 smallest-prime-factor exponent delta_max in [0.10, 1/3]."""

    regime: str
    best_theta: float
    certified_window: CertifiedTypeIIWindow
    delta_max: float
    net_lower_bound_at_delta_max: float
    best_spec: HarmanDecompositionSpec
    best_evaluation: HarmanEvaluationResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TwinPrimesDeficitResult:
    """Result of minimizing the parity-honest Twin Primes Buchstab deficit in a dispersion regime."""

    regime: str
    best_theta: float
    certified_window: CertifiedTypeIIWindow
    best_sieve_alpha: float
    best_net_lower_bound: float
    best_deficit_to_zero: float
    naive_bv_deficit: float
    deficit_reduction_vs_naive_bv: float
    best_spec: HarmanDecompositionSpec
    best_evaluation: HarmanEvaluationResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegimeOptimizationSummary:
    """Combined Phase 7 optimization results for a single dispersion regime."""

    regime: str
    max_feasible_theta: float
    theta_sweep: list[CertifiedTypeIIWindow]
    chen_p2_constant: ChenConstantResult
    chen_p2_delta_max: DeltaMaxResult
    twin_primes_deficit: TwinPrimesDeficitResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CoupledHarmanReport:
    """Full cross-regime report coupling Z3 dispersion bounds into Harman/Chen sieve optimization."""

    regimes: list[str]
    chen_baseline_lower_bound: float
    naive_bv_twin_primes_deficit: float
    summaries: dict[str, RegimeOptimizationSummary]
    markdown_report: str
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Z3 Dispersion -> Harman Bridge
# ---------------------------------------------------------------------------


class DispersionToHarmanBridge:
    """Derives Z3-certified universal Type II windows [type_ii_min, type_ii_max] for Harman sieves."""

    def __init__(self, checker: DispersionChecker | None = None) -> None:
        self.checker = checker if checker is not None else DispersionChecker()

    @staticmethod
    def _validate_regime(regime: str) -> None:
        if regime != "unconditional_BV" and regime not in DISPERSION_REGIMES:
            valid = ["unconditional_BV"] + sorted(DISPERSION_REGIMES)
            raise ValueError(f"Unknown dispersion regime {regime!r}. Choose from {valid}.")

    @staticmethod
    def _base_alpha_constraints(
        regime: str,
        theta_str: str,
        extra_constraints: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Return (variables, constraints) pinning theta and linking Type II exponent alpha in (0, 1/2]."""
        variables: list[str] = ["theta", "alpha"]
        constraints: list[str] = [
            f"theta == {theta_str}",
            "alpha > 0",
            "alpha <= 1/2",
        ]
        if regime == "Polymath8a_TypeI_II_III":
            variables.append("sigma")
            constraints.append("alpha == sigma")
        if extra_constraints:
            constraints.extend(extra_constraints)
        return variables, constraints

    def max_feasible_theta(
        self,
        regime: str,
        *,
        extra_constraints: list[str] | None = None,
    ) -> float:
        """Return the Z3-certified maximum feasible level of distribution theta for a regime."""
        self._validate_regime(regime)
        if regime == "unconditional_BV":
            return 0.5
        claim = DispersionClaim(
            name=f"{regime}_max_theta",
            regime=regime,
            variables=["theta"],
            constraints=list(extra_constraints) if extra_constraints else [],
            objective_var="theta",
        )
        res = self.checker.check(claim)
        if not res.feasible or res.optimal_theta is None:
            raise ValueError(
                f"Dispersion regime {regime!r} is infeasible with constraints {extra_constraints}."
            )
        return float(res.optimal_theta)

    def _verify_endpoints_z3(
        self,
        regime: str,
        theta_str: str,
        lo: float,
        hi: float,
        extra_constraints: list[str] | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify via Z3 DispersionChecker that [lo, hi] is the exact feasible alpha interval."""
        diag: list[str] = []
        base_vars, base_cons = self._base_alpha_constraints(regime, theta_str, extra_constraints)

        def _check_alpha(label: str, constraint: str) -> bool:
            claim = DispersionClaim(
                name=f"{regime}_verify_{label}",
                regime=regime,
                variables=list(base_vars),
                constraints=base_cons + [constraint],
                objective_var="alpha",
            )
            return self.checker.check(claim).feasible

        eps_str = "1/1000000"
        eps_val = 1e-6
        lo_str = _float_to_rational_str(lo)
        hi_str = _float_to_rational_str(hi)

        if abs(hi - lo) <= 1e-9:
            mid_ok = _check_alpha("point", f"alpha == {lo_str}")
            below_unsat = True
            if lo > eps_val:
                below_unsat = not _check_alpha(
                    "below_point", f"alpha <= ({lo_str}) - {eps_str}"
                )
            above_unsat = True
            if hi < 0.5 - eps_val:
                above_unsat = not _check_alpha(
                    "above_point", f"alpha >= ({hi_str}) + {eps_str}"
                )
            verified = mid_ok and below_unsat and above_unsat
            diag.append(
                f"Z3 degenerate-window check at alpha={lo:.6f}: "
                f"point_sat={mid_ok}, below_unsat={below_unsat}, above_unsat={above_unsat}."
            )
            return verified, diag

        # Lower endpoint check: exact closed endpoint, or open infimum lo + 1e-6.
        lo_closed_sat = _check_alpha("lo_exact", f"alpha == {lo_str}")
        if lo_closed_sat:
            lo_sat = True
            lo_type = "closed"
        else:
            lo_sat = _check_alpha("lo_open", f"alpha == ({lo_str}) + {eps_str}")
            lo_type = "open"

        # Upper endpoint check: exact closed endpoint, or open supremum hi - 1e-6.
        hi_closed_sat = _check_alpha("hi_exact", f"alpha == {hi_str}")
        if hi_closed_sat:
            hi_sat = True
            hi_type = "closed"
        else:
            hi_sat = _check_alpha("hi_open", f"alpha == ({hi_str}) - {eps_str}")
            hi_type = "open"

        # Strict exterior UNSAT checks.
        below_unsat = True
        if lo > eps_val:
            below_unsat = not _check_alpha(
                "below_lo", f"alpha <= ({lo_str}) - {eps_str}"
            )
        above_unsat = True
        if hi < 0.5 - eps_val:
            above_unsat = not _check_alpha(
                "above_hi", f"alpha >= ({hi_str}) + {eps_str}"
            )

        verified = lo_sat and hi_sat and below_unsat and above_unsat
        diag.append(
            f"Z3 endpoint verification [{lo:.6f} ({lo_type}), {hi:.6f} ({hi_type})]: "
            f"lo_sat={lo_sat}, hi_sat={hi_sat}, below_unsat={below_unsat}, above_unsat={above_unsat}."
        )
        return verified, diag

    def certify_window(
        self,
        regime: str,
        theta: float,
        *,
        extra_constraints: list[str] | None = None,
    ) -> CertifiedTypeIIWindow:
        """Compute and Z3-verify the exact universal Type II window [type_ii_min, type_ii_max] at theta."""
        self._validate_regime(regime)

        if regime == "unconditional_BV":
            if theta <= 0.5 + 1e-12 and theta > 0.0:
                return CertifiedTypeIIWindow(
                    regime="unconditional_BV",
                    theta=float(theta),
                    type_ii_min=0.0,
                    type_ii_max=0.0,
                    width=0.0,
                    z3_verified_endpoints=True,
                    diagnostics=[
                        f"Bombieri-Vinogradov unconditional baseline at theta={theta:.6f}: "
                        "no beyond-BV Type II dispersion window."
                    ],
                    feasible=True,
                )
            return CertifiedTypeIIWindow(
                regime="unconditional_BV",
                theta=float(theta),
                type_ii_min=0.0,
                type_ii_max=0.0,
                width=0.0,
                z3_verified_endpoints=False,
                diagnostics=[
                    f"theta={theta:.6f} exceeds unconditional Bombieri-Vinogradov limit 1/2."
                ],
                feasible=False,
            )

        theta_str = _float_to_rational_str(theta)
        base_vars, base_cons = self._base_alpha_constraints(regime, theta_str, extra_constraints)

        # 1. Maximize alpha -> exact type_ii_max.
        max_claim = DispersionClaim(
            name=f"{regime}_type_ii_max_theta_{theta:.5f}",
            regime=regime,
            variables=list(base_vars),
            constraints=list(base_cons),
            objective_var="alpha",
        )
        res_max = self.checker.check(max_claim)
        if not res_max.feasible or res_max.optimal_theta is None:
            return CertifiedTypeIIWindow(
                regime=regime,
                theta=float(theta),
                type_ii_min=0.0,
                type_ii_max=0.0,
                width=0.0,
                z3_verified_endpoints=False,
                diagnostics=list(res_max.diagnostics),
                feasible=False,
            )
        type_ii_max = min(0.5, max(0.0, float(res_max.optimal_theta)))

        # 2. Maximize comp_alpha == 1 - alpha -> exact type_ii_min = 1 - max(comp_alpha).
        min_claim = DispersionClaim(
            name=f"{regime}_type_ii_min_theta_{theta:.5f}",
            regime=regime,
            variables=list(base_vars) + ["comp_alpha"],
            constraints=list(base_cons) + ["comp_alpha == 1 - alpha"],
            objective_var="comp_alpha",
        )
        res_min = self.checker.check(min_claim)
        if not res_min.feasible or res_min.optimal_theta is None:
            return CertifiedTypeIIWindow(
                regime=regime,
                theta=float(theta),
                type_ii_min=0.0,
                type_ii_max=0.0,
                width=0.0,
                z3_verified_endpoints=False,
                diagnostics=list(res_min.diagnostics),
                feasible=False,
            )
        type_ii_min = min(type_ii_max, max(0.0, 1.0 - float(res_min.optimal_theta)))

        if abs(type_ii_max - type_ii_min) <= 1e-11:
            type_ii_max = type_ii_min
            width = 0.0
        else:
            width = max(0.0, type_ii_max - type_ii_min)

        verified, verify_diag = self._verify_endpoints_z3(
            regime=regime,
            theta_str=theta_str,
            lo=type_ii_min,
            hi=type_ii_max,
            extra_constraints=extra_constraints,
        )
        diagnostics = [
            f"Z3 certified Type II window for '{regime}' at theta={theta:.6f} ({theta_str}): "
            f"[{type_ii_min:.6f}, {type_ii_max:.6f}] (width={width:.6f})."
        ]
        diagnostics.extend(verify_diag)

        return CertifiedTypeIIWindow(
            regime=regime,
            theta=float(theta),
            type_ii_min=type_ii_min,
            type_ii_max=type_ii_max,
            width=width,
            z3_verified_endpoints=verified,
            diagnostics=diagnostics,
            feasible=True,
        )

    def default_theta_grid(
        self,
        regime: str,
        *,
        extra_constraints: list[str] | None = None,
    ) -> list[float]:
        """Return a canonical, regime-specific grid of feasible theta values up to max_theta."""
        self._validate_regime(regime)
        if regime == "unconditional_BV":
            return [0.5]

        max_theta = self.max_feasible_theta(regime, extra_constraints=extra_constraints)

        if regime == "BFI_bilinear":
            candidates = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, max_theta]
        elif regime == "Zhang_smooth_dispersion":
            # Zhang requires varpi > 0 (theta > 0.5) and theta <= 293/584.
            span = max_theta - 0.5
            candidates = [0.5 + span * frac for frac in (0.25, 0.5, 0.75, 1.0)]
        elif regime == "Polymath8a_TypeI_II_III":
            # Polymath8a requires varpi > 0 (theta > 0.5) and theta <= 157/300.
            span = max_theta - 0.5
            candidates = [0.5 + span * frac for frac in (0.2, 0.4, 0.6, 0.8, 1.0)]
        elif regime == "Maynard_trilinear_AP":
            candidates = [0.50, 585.0 / 1168.0, 0.52, 0.54, 0.56, 0.58, max_theta]
        else:
            candidates = [0.5 + (max_theta - 0.5) * k / 5.0 for k in range(1, 6)]

        # Deduplicate and filter <= max_theta + tol.
        grid: list[float] = []
        for th in sorted(candidates):
            if th <= max_theta + 1e-12 and (not grid or abs(th - grid[-1]) > 1e-9):
                grid.append(min(th, max_theta))
        return grid

    def sweep_theta(
        self,
        regime: str,
        theta_values: list[float] | None = None,
        *,
        extra_constraints: list[str] | None = None,
    ) -> list[CertifiedTypeIIWindow]:
        """Certify Type II windows across a sequence of theta values for a dispersion regime."""
        self._validate_regime(regime)
        grid = (
            list(theta_values)
            if theta_values is not None
            else self.default_theta_grid(regime, extra_constraints=extra_constraints)
        )
        return [
            self.certify_window(regime, th, extra_constraints=extra_constraints)
            for th in grid
        ]


# ---------------------------------------------------------------------------
# 2. Coupled Chen P_2 & Twin Primes Optimizer
# ---------------------------------------------------------------------------


class ChenP2Optimizer:
    """Couples Z3-certified dispersion windows into Harman/Chen sieve Buchstab optimization."""

    def __init__(
        self,
        bridge: DispersionToHarmanBridge | None = None,
        evaluator: HarmanSieveEvaluator | None = None,
        *,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge if bridge is not None else DispersionToHarmanBridge()
        self.evaluator = evaluator if evaluator is not None else HarmanSieveEvaluator()
        self.seed = seed

    # ------------------------------------------------------------------
    # Strictly Legal Spec Builders
    # ------------------------------------------------------------------

    @staticmethod
    def build_chen_p2_spec(
        window: CertifiedTypeIIWindow,
        sieve_alpha: float,
        *,
        split_beta: float = 1.0 / 3.0,
        rr_weight: float = 1.0,
        name: str | None = None,
    ) -> HarmanDecompositionSpec:
        """Build a strictly legal Chen p + 2 = P_2 Buchstab spec with disjoint 2D Type II gains.

        Covers:
        - Mandatory 1D weighted Buchstab subtraction on [sieve_alpha, 1/3] with Richert weight 0.5.
        - Mandatory 2D 3-prime switching upper-sieve loss on [sieve_alpha, 1/3] x [beta, 0.5]
          with weight 2.0.
        - When `window.width > 0` and `rr_weight > 0`, adds pairwise-disjoint 2D
          `role_reversal_gain` subregions (weight <= 1.0) inside the 3-prime switching box where
          either `a1` or `a2` lies strictly within the Z3-certified Type II window
          `[type_ii_min, type_ii_max]`. Because the original 2D subtraction carries weight -2.0
          and the exact Richert 3-prime weight is -0.5, recovering <= +1.0 keeps the net weight
          <= -1.0 (strictly conservative, zero double-counting).
        """
        one_third = 1.0 / 3.0
        beta = max(sieve_alpha + 1e-4, min(one_third, split_beta))
        t2_min = window.type_ii_min
        t2_max = window.type_ii_max
        w_rr = max(0.0, min(1.0, rr_weight))

        regions: list[DecompositionRegion] = []
        if beta < one_third - 1e-6:
            regions.append(
                DecompositionRegion(
                    name="chen_1d_weighted_left",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": sieve_alpha, "a1_max": beta},
                    sign=-1,
                    weight_factor=0.5,
                )
            )
            regions.append(
                DecompositionRegion(
                    name="chen_1d_weighted_tail",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": beta, "a1_max": one_third},
                    sign=-1,
                    weight_factor=0.5,
                )
            )
        else:
            regions.append(
                DecompositionRegion(
                    name="chen_1d_weighted_sift",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": sieve_alpha, "a1_max": one_third},
                    sign=-1,
                    weight_factor=0.5,
                )
            )

        # Mandatory 2D 3-prime switching loss on [sieve_alpha, 1/3] x [beta, 0.5].
        regions.append(
            DecompositionRegion(
                name="chen_3prime_switching_loss",
                kind="discarded_loss",
                dim=2,
                bounds={
                    "a1_min": sieve_alpha,
                    "a1_max": one_third,
                    "a2_min": beta,
                    "a2_max": 0.5,
                    "sum_max": 1.0,
                },
                sign=-1,
                weight_factor=2.0,
            )
        )

        # Legal pairwise-disjoint 2D role-reversal gains backed by Z3-certified Type II window.
        if window.width > 1e-6 and w_rr > 1e-9:
            # Part A: a1 inside [t2_min, t2_max], a2 in [beta, 0.5].
            a1_lo_a = max(sieve_alpha, t2_min)
            a1_hi_a = min(one_third, t2_max)
            has_part_a = a1_hi_a > a1_lo_a + 1e-6
            if has_part_a:
                regions.append(
                    DecompositionRegion(
                        name="chen_2d_type_ii_gain_a1",
                        kind="role_reversal_gain",
                        dim=2,
                        bounds={
                            "a1_min": a1_lo_a,
                            "a1_max": a1_hi_a,
                            "a2_min": beta,
                            "a2_max": 0.5,
                            "sum_max": 1.0,
                        },
                        sign=1,
                        weight_factor=w_rr,
                    )
                )

            # Part B (disjoint in a1 from Part A): a2 inside [t2_min, t2_max].
            a2_lo_b = max(beta, t2_min)
            a2_hi_b = min(0.5, t2_max)
            if a2_hi_b > a2_lo_b + 1e-6:
                left_hi = min(one_third, t2_min) if has_part_a else one_third
                if left_hi > sieve_alpha + 1e-6:
                    regions.append(
                        DecompositionRegion(
                            name="chen_2d_type_ii_gain_a2_left",
                            kind="role_reversal_gain",
                            dim=2,
                            bounds={
                                "a1_min": sieve_alpha,
                                "a1_max": left_hi,
                                "a2_min": a2_lo_b,
                                "a2_max": a2_hi_b,
                                "sum_max": 1.0,
                            },
                            sign=1,
                            weight_factor=w_rr,
                        )
                    )
                if has_part_a and one_third > t2_max + 1e-6:
                    right_lo = max(sieve_alpha, t2_max)
                    if one_third > right_lo + 1e-6:
                        regions.append(
                            DecompositionRegion(
                                name="chen_2d_type_ii_gain_a2_right",
                                kind="role_reversal_gain",
                                dim=2,
                                bounds={
                                    "a1_min": right_lo,
                                    "a1_max": one_third,
                                    "a2_min": a2_lo_b,
                                    "a2_max": a2_hi_b,
                                    "sum_max": 1.0,
                                },
                                sign=1,
                                weight_factor=w_rr,
                            )
                        )

        spec_name = (
            name
            if name is not None
            else f"chen_P2_{window.regime}_th{window.theta:.4f}_a{sieve_alpha:.4f}"
        )
        return HarmanDecompositionSpec(
            name=spec_name,
            target="chen_P2",
            theta=window.theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=t2_min,
            type_ii_max=t2_max,
            regions=regions,
        )

    @staticmethod
    def build_parity_honest_twin_primes_spec(
        window: CertifiedTypeIIWindow,
        sieve_alpha: float,
        *,
        rr_weight: float = 1.0,
        rr_a1_hi_frac: float = 1.0,
        name: str | None = None,
    ) -> HarmanDecompositionSpec:
        """Build a strictly legal, parity-honest Twin Primes Buchstab spec.

        Respects Selberg's parity barrier:
        - Every 1D prime-factor subtraction across [sieve_alpha, 0.5] uses `semiprime_loss`
          with upper-bound linear sieve weight 2.0 (never claims asymptotic 1D semiprime
          cancellation for p + 2 = p_1 p_2).
        - When `window.width > 0` and `rr_weight > 0`, adds a legal 2D `role_reversal_gain`
          (weight <= 1.0) on 3-prime terms p_1 p_2 p_3 whose second factor `a2` lies strictly
          inside the Z3-certified Type II window `[type_ii_min, type_ii_max]`. This recovers
          only part of the 2x over-subtraction on 3-primes while leaving 2-primes parity-blocked.
        """
        t2_min = window.type_ii_min
        t2_max = window.type_ii_max
        w_rr = max(0.0, min(1.0, rr_weight))

        regions: list[DecompositionRegion] = [
            DecompositionRegion(
                name="semiprime_and_buchstab_loss",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": sieve_alpha, "a1_max": 0.5},
                sign=-1,
                weight_factor=2.0,
            )
        ]

        if window.width > 1e-6 and w_rr > 1e-9 and sieve_alpha < 1.0 / 3.0 - 1e-6:
            a2_lo = max(sieve_alpha, t2_min)
            a2_hi = min(0.5, t2_max)
            a1_cap = min(1.0 / 3.0, a2_hi)
            a1_hi = sieve_alpha + max(0.0, min(1.0, rr_a1_hi_frac)) * (a1_cap - sieve_alpha)
            if a2_hi > a2_lo + 1e-6 and a1_hi > sieve_alpha + 1e-6:
                regions.append(
                    DecompositionRegion(
                        name="harman_2d_role_reversal_gain",
                        kind="role_reversal_gain",
                        dim=2,
                        bounds={
                            "a1_min": sieve_alpha,
                            "a1_max": a1_hi,
                            "a2_min": a2_lo,
                            "a2_max": a2_hi,
                            "sum_max": 1.0,
                        },
                        sign=1,
                        weight_factor=w_rr,
                    )
                )

        spec_name = (
            name
            if name is not None
            else f"twin_primes_{window.regime}_th{window.theta:.4f}_a{sieve_alpha:.4f}"
        )
        return HarmanDecompositionSpec(
            name=spec_name,
            target="twin_primes",
            theta=window.theta,
            sieve_alpha=sieve_alpha,
            type_ii_min=t2_min,
            type_ii_max=t2_max,
            regions=regions,
        )

    # ------------------------------------------------------------------
    # Problem 1: Maximize Chen's p + 2 = P_2 Lower-Bound Constant
    # ------------------------------------------------------------------

    def maximize_chen_p2_constant(
        self,
        regime: str,
        *,
        theta_sweep: list[CertifiedTypeIIWindow] | None = None,
        alpha_min: float = 0.10,
        generations: int = 6,
        population_size: int = 8,
    ) -> ChenConstantResult:
        """Optimize (theta, sieve_alpha, Buchstab splits, 2D Type II gains) for Chen's P_2 constant."""
        windows = (
            theta_sweep
            if theta_sweep is not None
            else self.bridge.sweep_theta(regime)
        )
        feasible_windows = [w for w in windows if w.feasible]
        if not feasible_windows:
            raise ValueError(f"No feasible Z3-certified windows found for regime {regime!r}.")

        best_lb = -1e18
        best_window: CertifiedTypeIIWindow | None = None
        best_spec: HarmanDecompositionSpec | None = None
        best_eval: HarmanEvaluationResult | None = None

        evolver = HarmanTreeEvolver(self.evaluator, seed=self.seed)

        for window in feasible_windows:
            alpha_hi = min(1.0 / 3.0 - 0.005, 0.5 * window.theta - 0.005)
            if alpha_hi <= alpha_min:
                continue

            # 1. Structured sweep over (sieve_alpha, rr_weight) with disjoint 2D Type II gains.
            alpha_grid = [
                alpha_min + (alpha_hi - alpha_min) * k / 16.0
                for k in range(17)
            ]
            for alpha in alpha_grid:
                spec = self.build_chen_p2_spec(
                    window,
                    sieve_alpha=alpha,
                    split_beta=1.0 / 3.0,
                    rr_weight=1.0 if window.width > 1e-6 else 0.0,
                )
                ev_res = self.evaluator.evaluate(spec)
                if ev_res.legal and ev_res.net_lower_bound > best_lb:
                    best_lb = ev_res.net_lower_bound
                    best_window = window
                    best_spec = spec
                    best_eval = ev_res

            # 2. Cross-check with HarmanTreeEvolver (strictly respecting sieve_alpha >= alpha_min).
            evo = evolver.evolve(
                target="chen_P2",
                theta=window.theta,
                type_ii_min=window.type_ii_min,
                type_ii_max=window.type_ii_max,
                generations=generations,
                population_size=population_size,
            )
            if (
                evo.best_evaluation.legal
                and evo.best_spec.sieve_alpha >= alpha_min - 1e-9
                and evo.best_evaluation.net_lower_bound > best_lb
            ):
                best_lb = evo.best_evaluation.net_lower_bound
                best_window = window
                best_spec = evo.best_spec
                best_eval = evo.best_evaluation

        assert best_window is not None and best_spec is not None and best_eval is not None
        return ChenConstantResult(
            regime=regime,
            best_theta=best_window.theta,
            certified_window=best_window,
            best_sieve_alpha=best_spec.sieve_alpha,
            best_net_lower_bound=best_eval.net_lower_bound,
            best_spec=best_spec,
            best_evaluation=best_eval,
        )

    # ------------------------------------------------------------------
    # Problem 2: Maximize P_2 Smallest-Prime-Factor Exponent delta_max
    # ------------------------------------------------------------------

    def maximize_p2_delta_max(
        self,
        regime: str,
        *,
        theta_sweep: list[CertifiedTypeIIWindow] | None = None,
        delta_lo: float = 0.10,
        delta_hi: float = 1.0 / 3.0 - 1e-4,
        tol: float = 5e-4,
    ) -> DeltaMaxResult:
        """Find the largest sieve_alpha delta in [0.10, 1/3] with legal Chen P_2 net_lower_bound > 0."""
        windows = (
            theta_sweep
            if theta_sweep is not None
            else self.bridge.sweep_theta(regime)
        )
        feasible_windows = [w for w in windows if w.feasible]
        if not feasible_windows:
            raise ValueError(f"No feasible Z3-certified windows found for regime {regime!r}.")

        best_delta = 0.0
        best_window: CertifiedTypeIIWindow | None = None
        best_spec: HarmanDecompositionSpec | None = None
        best_eval: HarmanEvaluationResult | None = None

        for window in feasible_windows:
            # Linear sieve f(theta / delta) > 0 requires delta < theta / 2.
            hi_bound = min(delta_hi, 0.5 * window.theta - 1e-4)
            if hi_bound <= delta_lo:
                continue

            lo = delta_lo
            hi = hi_bound

            lo_spec = self.build_chen_p2_spec(
                window,
                sieve_alpha=lo,
                rr_weight=1.0 if window.width > 1e-6 else 0.0,
            )
            lo_eval = self.evaluator.evaluate(lo_spec)
            if not (lo_eval.legal and lo_eval.net_lower_bound > 0.0):
                continue

            win_delta = lo
            win_spec = lo_spec
            win_eval = lo_eval

            while hi - lo > tol:
                mid = 0.5 * (lo + hi)
                mid_spec = self.build_chen_p2_spec(
                    window,
                    sieve_alpha=mid,
                    rr_weight=1.0 if window.width > 1e-6 else 0.0,
                )
                mid_eval = self.evaluator.evaluate(mid_spec)
                if mid_eval.legal and mid_eval.net_lower_bound > 0.0:
                    lo = mid
                    win_delta = mid
                    win_spec = mid_spec
                    win_eval = mid_eval
                else:
                    hi = mid

            if win_delta > best_delta + 1e-9 or (
                abs(win_delta - best_delta) <= 1e-9
                and best_eval is not None
                and win_eval.net_lower_bound > best_eval.net_lower_bound
            ):
                best_delta = win_delta
                best_window = window
                best_spec = win_spec
                best_eval = win_eval

        if best_window is None or best_spec is None or best_eval is None:
            raise RuntimeError(
                f"Failed to find any legal positive Chen P_2 spec for regime {regime!r}."
            )

        return DeltaMaxResult(
            regime=regime,
            best_theta=best_window.theta,
            certified_window=best_window,
            delta_max=best_delta,
            net_lower_bound_at_delta_max=best_eval.net_lower_bound,
            best_spec=best_spec,
            best_evaluation=best_eval,
        )

    # ------------------------------------------------------------------
    # Problem 3: Minimize Parity-Honest Twin Primes Buchstab Deficit
    # ------------------------------------------------------------------

    def minimize_twin_primes_deficit(
        self,
        regime: str,
        *,
        theta_sweep: list[CertifiedTypeIIWindow] | None = None,
        generations: int = 6,
        population_size: int = 8,
    ) -> TwinPrimesDeficitResult:
        """Minimize the parity-honest Twin Primes Buchstab deficit under a Z3-certified regime."""
        windows = (
            theta_sweep
            if theta_sweep is not None
            else self.bridge.sweep_theta(regime)
        )
        feasible_windows = [w for w in windows if w.feasible]
        if not feasible_windows:
            raise ValueError(f"No feasible Z3-certified windows found for regime {regime!r}.")

        naive_bv_eval = self.evaluator.evaluate(self.evaluator.twin_primes_naive_spec())
        naive_bv_deficit = naive_bv_eval.deficit_to_zero

        best_deficit = 1e18
        best_window: CertifiedTypeIIWindow | None = None
        best_spec: HarmanDecompositionSpec | None = None
        best_eval: HarmanEvaluationResult | None = None

        evolver = HarmanTreeEvolver(self.evaluator, seed=self.seed)

        for window in feasible_windows:
            alpha_lo = 0.08
            alpha_hi = min(0.32, 0.5 * window.theta - 0.01)
            if alpha_hi <= alpha_lo:
                continue

            # Coarse-to-fine grid search over sieve_alpha for parity-honest Twin Primes spec.
            coarse_alphas = [
                alpha_lo + (alpha_hi - alpha_lo) * k / 24.0
                for k in range(25)
            ]
            local_best_a = alpha_lo
            local_best_def = 1e18
            for alpha in coarse_alphas:
                spec = self.build_parity_honest_twin_primes_spec(
                    window,
                    sieve_alpha=alpha,
                    rr_weight=1.0 if window.width > 1e-6 else 0.0,
                )
                ev_res = self.evaluator.evaluate(spec)
                if ev_res.legal and ev_res.deficit_to_zero < local_best_def:
                    local_best_def = ev_res.deficit_to_zero
                    local_best_a = alpha
                if ev_res.legal and ev_res.deficit_to_zero < best_deficit:
                    best_deficit = ev_res.deficit_to_zero
                    best_window = window
                    best_spec = spec
                    best_eval = ev_res

            # Fine local refinement around local_best_a.
            step = (alpha_hi - alpha_lo) / 24.0
            fine_lo = max(alpha_lo, local_best_a - step)
            fine_hi = min(alpha_hi, local_best_a + step)
            for k in range(11):
                alpha = fine_lo + (fine_hi - fine_lo) * k / 10.0
                spec = self.build_parity_honest_twin_primes_spec(
                    window,
                    sieve_alpha=alpha,
                    rr_weight=1.0 if window.width > 1e-6 else 0.0,
                )
                ev_res = self.evaluator.evaluate(spec)
                if ev_res.legal and ev_res.deficit_to_zero < best_deficit:
                    best_deficit = ev_res.deficit_to_zero
                    best_window = window
                    best_spec = spec
                    best_eval = ev_res

            # Also cross-check with HarmanTreeEvolver when window.width == 0 (pure 1D semiprime_loss).
            if window.width <= 1e-9:
                evo = evolver.evolve(
                    target="twin_primes",
                    theta=window.theta,
                    type_ii_min=0.0,
                    type_ii_max=0.0,
                    generations=generations,
                    population_size=population_size,
                )
                if evo.best_evaluation.legal and evo.best_evaluation.deficit_to_zero < best_deficit:
                    best_deficit = evo.best_evaluation.deficit_to_zero
                    best_window = window
                    best_spec = evo.best_spec
                    best_eval = evo.best_evaluation

        assert best_window is not None and best_spec is not None and best_eval is not None
        return TwinPrimesDeficitResult(
            regime=regime,
            best_theta=best_window.theta,
            certified_window=best_window,
            best_sieve_alpha=best_spec.sieve_alpha,
            best_net_lower_bound=best_eval.net_lower_bound,
            best_deficit_to_zero=best_eval.deficit_to_zero,
            naive_bv_deficit=naive_bv_deficit,
            deficit_reduction_vs_naive_bv=naive_bv_deficit - best_eval.deficit_to_zero,
            best_spec=best_spec,
            best_evaluation=best_eval,
        )

    # ------------------------------------------------------------------
    # Full Cross-Regime Sweep & GFM Report
    # ------------------------------------------------------------------

    def run_full_regime_sweep(
        self,
        *,
        regimes: list[str] | None = None,
        output_markdown_path: str | Path | None = None,
        generations: int = 6,
        population_size: int = 8,
    ) -> CoupledHarmanReport:
        """Run all three coupled optimization problems across all dispersion regimes."""
        regime_list = list(regimes) if regimes is not None else list(DEFAULT_SWEEP_REGIMES)
        chen_baseline_eval = self.evaluator.evaluate(self.evaluator.chen_baseline_spec())
        naive_bv_eval = self.evaluator.evaluate(self.evaluator.twin_primes_naive_spec())

        summaries: dict[str, RegimeOptimizationSummary] = {}
        for regime in regime_list:
            max_th = self.bridge.max_feasible_theta(regime)
            sweep = self.bridge.sweep_theta(regime)
            chen_res = self.maximize_chen_p2_constant(
                regime,
                theta_sweep=sweep,
                generations=generations,
                population_size=population_size,
            )
            delta_res = self.maximize_p2_delta_max(
                regime,
                theta_sweep=sweep,
            )
            tp_res = self.minimize_twin_primes_deficit(
                regime,
                theta_sweep=sweep,
                generations=generations,
                population_size=population_size,
            )
            summaries[regime] = RegimeOptimizationSummary(
                regime=regime,
                max_feasible_theta=max_th,
                theta_sweep=sweep,
                chen_p2_constant=chen_res,
                chen_p2_delta_max=delta_res,
                twin_primes_deficit=tp_res,
            )

        markdown = self._render_markdown_report(
            regimes=regime_list,
            chen_baseline_lb=chen_baseline_eval.net_lower_bound,
            naive_bv_deficit=naive_bv_eval.deficit_to_zero,
            summaries=summaries,
        )

        out_path_str: str | None = None
        if output_markdown_path is not None:
            out_path = Path(output_markdown_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(markdown, encoding="utf-8")
            out_path_str = str(out_path)

        return CoupledHarmanReport(
            regimes=regime_list,
            chen_baseline_lower_bound=chen_baseline_eval.net_lower_bound,
            naive_bv_twin_primes_deficit=naive_bv_eval.deficit_to_zero,
            summaries=summaries,
            markdown_report=markdown,
            output_path=out_path_str,
        )

    @staticmethod
    def _render_markdown_report(
        *,
        regimes: list[str],
        chen_baseline_lb: float,
        naive_bv_deficit: float,
        summaries: dict[str, RegimeOptimizationSummary],
    ) -> str:
        lines: list[str] = [
            "# Phase 7 Workstream 3: Coupled Z3-Dispersion -> Harman/Chen $P_2$ Optimization Report",
            "",
            "## Executive Summary",
            "",
            "This report couples Z3-certified bilinear/trilinear dispersion exponent regions "
            "(`DispersionChecker`) directly into the hardened Harman/Chen Buchstab sieve evaluator "
            "(`HarmanSieveEvaluator`) and symbolic tree evolver (`HarmanTreeEvolver`). "
            "Every reported decomposition passes all legality and parity-barrier anti-cheating checks "
            "(`legal == True`).",
            "",
            f"- **Canonical Chen $P_2$ BV Baseline (`sieve_alpha = 0.10`, $\\theta = 0.50$)**: "
            f"`net_lower_bound = {chen_baseline_lb:.6f}` (in units of $2 C_2 x / (\\log x)^2$).",
            f"- **Naive Twin Primes BV Baseline (`sieve_alpha = 0.10`, $\\theta = 0.50$)**: "
            f"`deficit_to_zero = {naive_bv_deficit:.6f}`.",
            "- **Parity-Barrier Honesty**: For `target=\"twin_primes\"`, 1D semiprime subtractions "
            "strictly retain the upper-sieve factor `2.0` across `[sieve_alpha, 0.5]`; Z3-certified "
            "Type II windows only unlock higher $\\theta$ and legal 2D Harman role-reversal gains "
            "on 3-prime terms $p_1 p_2 p_3$. Consequently, **every regime retains a strictly "
            "positive Twin Primes Buchstab deficit (`deficit > 0`)**, respecting Selberg's parity barrier.",
            "",
            "## Cross-Regime Optimization Summary",
            "",
            "| Regime | Max $\\theta$ | Best Chen $P_2$ LB | Chen $\\delta_{\\max}$ ($p_i \\ge x^\\delta$) | "
            "Twin Primes Deficit | Reduction vs Naive BV | Legal |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in regimes:
            s = summaries[r]
            c = s.chen_p2_constant
            d = s.chen_p2_delta_max
            tp = s.twin_primes_deficit
            all_legal = (
                c.best_evaluation.legal
                and d.best_evaluation.legal
                and tp.best_evaluation.legal
            )
            lines.append(
                f"| `{r}` | `{s.max_feasible_theta:.5f}` | "
                f"`{c.best_net_lower_bound:.6f}` ($\\theta={c.best_theta:.4f}$) | "
                f"`{d.delta_max:.4f}` ($\\theta={d.best_theta:.4f}$) | "
                f"`{tp.best_deficit_to_zero:.6f}` ($\\theta={tp.best_theta:.4f}$) | "
                f"`-{tp.deficit_reduction_vs_naive_bv:.6f}` ({100.0 * tp.deficit_reduction_vs_naive_bv / naive_bv_deficit:.1f}%) | "
                f"{'PASS' if all_legal else 'FAIL'} |"
            )

        lines.extend(
            [
                "",
                "## Z3-Certified Universal Type II Windows ($\\theta \\leftrightarrow \\text{Width}$ Tradeoff)",
                "",
                "| Regime | $\\theta$ | Type II Window $[\\alpha_{\\min}, \\alpha_{\\max}]$ | Width | Z3 Endpoints Verified |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )

        for r in regimes:
            s = summaries[r]
            for w in s.theta_sweep:
                lines.append(
                    f"| `{r}` | `{w.theta:.6f}` | "
                    f"`[{w.type_ii_min:.6f}, {w.type_ii_max:.6f}]` | "
                    f"`{w.width:.6f}` | `{'True' if w.z3_verified_endpoints else 'False'}` |"
                )

        lines.extend(
            [
                "",
                "## Detailed Per-Regime Breakdown",
                "",
            ]
        )

        for r in regimes:
            s = summaries[r]
            c = s.chen_p2_constant
            d = s.chen_p2_delta_max
            tp = s.twin_primes_deficit
            lines.extend(
                [
                    f"### `{r}` (max $\\theta = {s.max_feasible_theta:.6f}$)",
                    "",
                    f"- **Max Chen $P_2$ Constant**: `net_lower_bound = {c.best_net_lower_bound:.6f}` "
                    f"at $\\theta = {c.best_theta:.6f}$, `sieve_alpha = {c.best_sieve_alpha:.4f}`, "
                    f"Type II window `[{c.certified_window.type_ii_min:.4f}, {c.certified_window.type_ii_max:.4f}]` "
                    f"(main term `{c.best_evaluation.main_term_density:.6f}`, "
                    f"gain `+{c.best_evaluation.total_gain:.6f}`, loss `-{c.best_evaluation.total_loss:.6f}`).",
                    f"- **Max $P_2$ Smallest-Prime-Factor Exponent**: `$\\delta_{{\\max}} = {d.delta_max:.4f}$` "
                    f"(every $P_2 = p_1 p_2$ has $p_1, p_2 \\ge x^{{{d.delta_max:.4f}}}$, squeezing toward "
                    f"Twin Primes $1/3 = 0.3333$) at $\\theta = {d.best_theta:.6f}$, "
                    f"`net_lower_bound = {d.net_lower_bound_at_delta_max:.6f} > 0`.",
                    f"- **Min Twin Primes Buchstab Deficit**: `deficit_to_zero = {tp.best_deficit_to_zero:.6f}` "
                    f"(`net_lower_bound = {tp.best_net_lower_bound:.6f}`) at $\\theta = {tp.best_theta:.6f}$, "
                    f"`sieve_alpha = {tp.best_sieve_alpha:.4f}`, "
                    f"Type II window `[{tp.certified_window.type_ii_min:.4f}, {tp.certified_window.type_ii_max:.4f}]` "
                    f"(main term `{tp.best_evaluation.main_term_density:.6f}`, "
                    f"2D role-reversal gain `+{tp.best_evaluation.total_gain:.6f}`, "
                    f"1D semiprime loss `-{tp.best_evaluation.total_loss:.6f}`).",
                    "",
                ]
            )

        return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """CLI entry point to run the full Phase 7 sweep and write results/phase7/coupled_chen_report.md."""
    repo_root = Path(__file__).resolve().parents[2]
    out_path = repo_root / "results" / "phase7" / "coupled_chen_report.md"
    optimizer = ChenP2Optimizer(seed=42)
    report = optimizer.run_full_regime_sweep(output_markdown_path=out_path)
    print(f"Wrote coupled Harman/Chen report to {report.output_path}")
    for r in report.regimes:
        s = report.summaries[r]
        print(
            f"  {r:24s} | chen_LB={s.chen_p2_constant.best_net_lower_bound:.6f} "
            f"| delta_max={s.chen_p2_delta_max.delta_max:.4f} "
            f"| tp_deficit={s.twin_primes_deficit.best_deficit_to_zero:.6f}"
        )


if __name__ == "__main__":
    main()
