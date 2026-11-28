"""Z3-backed bilinear and trilinear dispersion exponent axiom checker."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from typing import Any

import z3

from hl1_harness.exponent_checker import _eval_z3_expr, parse_constraint


# Formal analytic number theory dispersion exponent regions (linear/rational Z3 axioms).
DISPERSION_REGIMES: dict[str, dict[str, Any]] = {
    "BFI_bilinear": {
        "description": (
            "Bombieri-Friedlander-Iwaniec (1986) bilinear Type I/II dispersion region "
            "(theta = 1/2 + delta, alpha + beta == 1). Yields theta <= 4/7 for well-factorable "
            "moduli; add 'delta <= 1/16' (or 'theta <= 9/16') for fixed residue classes."
        ),
        "variables": ["theta", "delta", "alpha", "beta"],
        "constraints": [
            "theta == 1/2 + delta",
            "delta >= 0",
            "theta > 0",
            "alpha + beta == 1",
            "alpha > 0",
            "beta > 0",
            # BFI Type II bilinear support window: 4*theta - 2 <= alpha <= 2 - 3*theta.
            # Combining both inequalities yields 7*theta <= 4 (theta <= 4/7, delta <= 1/14).
            "3*theta + alpha <= 2",
            "4*theta - alpha <= 2",
        ],
        "reference_bounds": {
            "well_factorable_theta": 4.0 / 7.0,
            "fixed_residue_theta": 9.0 / 16.0,
        },
    },
    "Zhang_smooth_dispersion": {
        "description": (
            "Zhang (2014) smooth-moduli dispersion region parameterized by smoothness varpi "
            "and level theta = 1/2 + 2*varpi, with Type I/II/III bilinear/trilinear bounds "
            "yielding varpi <= 1/1168 and theta <= 1/2 + 1/584."
        ),
        "variables": ["theta", "varpi", "alpha", "beta"],
        "constraints": [
            "theta == 1/2 + 2*varpi",
            "varpi > 0",
            "varpi <= 1/1168",
            "theta <= 293/584",
            "alpha + beta == 1",
            # Type II bilinear support inequalities for smooth moduli.
            "alpha >= 3/8 + 8*varpi",
            "alpha <= 1/2 - 2*varpi",
            # Type III / Deligne trilinear dispersion cap.
            "theta + 2*varpi <= 1/2 + 1/292",
        ],
        "reference_bounds": {
            "optimal_varpi": 1.0 / 1168.0,
            "optimal_theta": 293.0 / 584.0,
        },
    },
    "Polymath8a_TypeI_II_III": {
        "description": (
            "Polymath8a (2014) improved smooth-moduli dispersion region (varpi, delta, sigma, "
            "theta = 1/2 + 2*varpi) with Type I/II/III linear feasibility bounds yielding "
            "varpi <= 7/600 and theta <= 157/300."
        ),
        "variables": ["theta", "varpi", "delta", "sigma"],
        "constraints": [
            "theta == 1/2 + 2*varpi",
            "delta == 2*varpi",
            "varpi > 0",
            "delta > 0",
            "sigma > 0",
            "sigma < 1/2",
            # Polymath8a Type I/II/III linear feasibility region.
            "600*varpi <= 7",
            "theta <= 157/300",
            "sigma >= 1/4 + 2*varpi",
            "sigma <= 1/2 - 2*varpi",
            "2*theta + sigma <= 3/2",
            "3*delta + 2*sigma <= 1",
        ],
        "reference_bounds": {
            "optimal_varpi": 7.0 / 600.0,
            "optimal_theta": 157.0 / 300.0,
        },
    },
    "Maynard_trilinear_AP": {
        "description": (
            "Maynard (2020) trilinear/well-factorable primes-in-APs dispersion region. "
            "Set 'well_factorable == 0' for general moduli (theta <= 1/2 + 1/1168) or "
            "'well_factorable == 1' for well-factorable moduli (theta <= 3/5)."
        ),
        "variables": ["theta", "well_factorable", "alpha", "beta", "gamma"],
        "constraints": [
            "theta > 0",
            "well_factorable >= 0",
            "well_factorable <= 1",
            # Linear interpolation between 1/2 + 1/1168 (585/1168) and 3/5 (3504/5840).
            "theta <= 585/1168 + well_factorable * (579/5840)",
            # Trilinear decomposition alpha + beta + gamma == 1.
            "alpha + beta + gamma == 1",
            "alpha > 0",
            "beta > 0",
            "gamma > 0",
            "alpha <= 1/2",
            "beta <= 1/2",
            "gamma <= 1/2",
            "theta + alpha <= 1",
        ],
        "reference_bounds": {
            "general_theta": 585.0 / 1168.0,
            "well_factorable_theta": 3.0 / 5.0,
        },
    },
}


@dataclass
class DispersionClaim:
    """Structured dispersion-exponent claim to check and optimize in Z3."""

    name: str
    regime: str
    variables: list[str] = field(default_factory=lambda: ["theta"])
    constraints: list[str] = field(default_factory=list)
    objective_var: str = "theta"


@dataclass
class DispersionCheckResult:
    """Result of checking feasibility, optimal objective, and binding/UNSAT constraints."""

    claim_name: str
    regime: str
    feasible: bool
    optimal_theta: float | None
    witness: dict[str, float] | None
    binding_constraints: list[str]
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _z3_val_to_float(val: Any) -> float | None:
    """Convert a Z3 numeric value (rational, algebraic, or epsilon-shifted) to float."""
    if isinstance(val, z3.RatNumRef):
        return float(val.numerator_as_long()) / float(val.denominator_as_long())
    if isinstance(val, z3.AlgebraicNumRef):
        return float(val.approx(12).as_decimal(12).rstrip("?"))
    text = str(val)
    if "oo" in text:
        return None
    if "epsilon" in text and isinstance(val, z3.ArithRef):
        eps = z3.Real("epsilon")
        cleaned = z3.simplify(z3.substitute(val, (eps, z3.RealVal(0))))
        if isinstance(cleaned, z3.RatNumRef):
            return float(cleaned.numerator_as_long()) / float(cleaned.denominator_as_long())
        if isinstance(cleaned, z3.AlgebraicNumRef):
            return float(cleaned.approx(12).as_decimal(12).rstrip("?"))
        try:
            return float(str(cleaned))
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def _extract_witness(model: z3.ModelRef, env: dict[str, z3.ArithRef]) -> dict[str, float]:
    """Extract float values for all variables in env from a Z3 model."""
    witness: dict[str, float] = {}
    for name, sym in env.items():
        val = model.eval(sym, model_completion=True)
        fval = _z3_val_to_float(val)
        if fval is not None:
            witness[name] = fval
    return witness


def _extract_inequality_slacks(
    expr_str: str, env: dict[str, z3.ArithRef]
) -> list[z3.BoolRef]:
    """Return strict-slack Z3 formulas for <= or >= clauses in expr_str.

    For example, '3*theta + alpha <= 2' returns [3*theta + alpha < 2].
    If enforcing the strict slack at the optimal objective is UNSAT, the inequality is binding.
    """
    tree = ast.parse(expr_str, mode="eval").body
    if not isinstance(tree, ast.Compare):
        return []
    slacks: list[z3.BoolRef] = []
    left = _eval_z3_expr(tree.left, env)
    for op, comparator in zip(tree.ops, tree.comparators):
        right = _eval_z3_expr(comparator, env)
        if isinstance(op, ast.LtE):
            slacks.append(left < right)
        elif isinstance(op, ast.GtE):
            slacks.append(left > right)
        left = right
    return slacks


class DispersionChecker:
    """Checks bilinear/trilinear dispersion exponent regions, optimizes theta, and reports binding/UNSAT cores."""

    def check(self, claim: DispersionClaim) -> DispersionCheckResult:
        if claim.regime not in DISPERSION_REGIMES:
            raise ValueError(
                f"Unknown dispersion regime {claim.regime!r}. "
                f"Choose from {sorted(DISPERSION_REGIMES)}."
            )

        regime_def = DISPERSION_REGIMES[claim.regime]
        axiom_constraints: list[str] = list(regime_def["constraints"])
        claim_constraints: list[str] = list(claim.constraints)

        all_var_names = list(
            dict.fromkeys(
                list(regime_def.get("variables", []))
                + list(claim.variables)
                + [claim.objective_var, "theta"]
            )
        )

        # 1. Feasibility check with assert_and_track for UNSAT core diagnostics.
        env_sat: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        solver = z3.Solver()
        solver.set(unsat_core=True)

        tracker_labels: dict[str, str] = {}
        for idx, ax in enumerate(axiom_constraints):
            tag = f"axiom_{idx}"
            tracker_labels[tag] = f"[axiom] {ax}"
            solver.assert_and_track(parse_constraint(ax, env_sat), z3.Bool(tag))

        for idx, c in enumerate(claim_constraints):
            tag = f"claim_{idx}"
            tracker_labels[tag] = f"[claim] {c}"
            solver.assert_and_track(parse_constraint(c, env_sat), z3.Bool(tag))

        sat_status = solver.check()
        diagnostics: list[str] = []

        if sat_status == z3.unsat:
            core = solver.unsat_core()
            core_strs = [tracker_labels.get(str(t), str(t)) for t in core]
            diagnostics.append(
                f"Dispersion claim '{claim.name}' is INFEASIBLE (UNSAT) under regime '{claim.regime}'."
            )
            diagnostics.append(f"UNSAT core ({len(core_strs)} constraints): " + "; ".join(core_strs))
            return DispersionCheckResult(
                claim_name=claim.name,
                regime=claim.regime,
                feasible=False,
                optimal_theta=None,
                witness=None,
                binding_constraints=[],
                diagnostics=diagnostics,
            )

        if sat_status != z3.sat:
            diagnostics.append(
                f"Z3 returned {sat_status} for dispersion claim '{claim.name}' under '{claim.regime}'."
            )
            return DispersionCheckResult(
                claim_name=claim.name,
                regime=claim.regime,
                feasible=False,
                optimal_theta=None,
                witness=None,
                binding_constraints=[],
                diagnostics=diagnostics,
            )

        base_witness = _extract_witness(solver.model(), env_sat)

        # 2. Maximize objective_var via z3.Optimize, with binary-search fallback if needed.
        env_opt: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in env_sat}
        opt = z3.Optimize()
        for ax in axiom_constraints:
            opt.add(parse_constraint(ax, env_opt))
        for c in claim_constraints:
            opt.add(parse_constraint(c, env_opt))

        obj_sym = env_opt[claim.objective_var]
        handle = opt.maximize(obj_sym)
        opt_status = opt.check()

        opt_z3_exact: z3.ArithRef | None = None
        optimal_val: float | None = None
        witness: dict[str, float] = base_witness

        if opt_status == z3.sat:
            upper = opt.upper(handle)
            upper_text = str(upper)
            if "oo" in upper_text:
                diagnostics.append(
                    f"Objective '{claim.objective_var}' is UNBOUNDED above under '{claim.regime}'."
                )
                witness = _extract_witness(opt.model(), env_opt)
            else:
                if isinstance(upper, z3.RatNumRef):
                    opt_z3_exact = upper
                elif "epsilon" in upper_text and isinstance(upper, z3.ArithRef):
                    eps = z3.Real("epsilon")
                    cleaned = z3.simplify(z3.substitute(upper, (eps, z3.RealVal(0))))
                    if isinstance(cleaned, z3.RatNumRef):
                        opt_z3_exact = cleaned
                optimal_val = _z3_val_to_float(upper)
                witness = _extract_witness(opt.model(), env_opt)
                # If upper was epsilon-shifted, the model witness may sit slightly below sup;
                # report the exact supremum in optimal_theta.
        else:
            # Fallback binary search using z3.Solver for non-linear or Optimize-unknown systems.
            lo = base_witness.get(claim.objective_var, 0.0)
            optimal_val, witness = self._binary_search_max(
                all_var_names=list(env_sat.keys()),
                all_constraints=axiom_constraints + claim_constraints,
                objective_var=claim.objective_var,
                initial_val=lo,
                initial_witness=base_witness,
            )
            diagnostics.append(
                f"Used binary-search fallback to maximize '{claim.objective_var}'."
            )

        # 3. Identify necessarily binding inequality constraints at the optimum.
        binding: list[str] = []
        if optimal_val is not None:
            binding = self._find_binding_constraints(
                all_var_names=list(env_sat.keys()),
                axiom_constraints=axiom_constraints,
                claim_constraints=claim_constraints,
                objective_var=claim.objective_var,
                opt_z3_exact=opt_z3_exact,
                opt_float=optimal_val,
            )
            diagnostics.append(
                f"FEASIBLE under '{claim.regime}': max {claim.objective_var} = {optimal_val:.8f}."
            )
            if binding:
                diagnostics.append("Binding constraints: " + "; ".join(binding))

        return DispersionCheckResult(
            claim_name=claim.name,
            regime=claim.regime,
            feasible=True,
            optimal_theta=optimal_val,
            witness=witness,
            binding_constraints=binding,
            diagnostics=diagnostics,
        )

    def _binary_search_max(
        self,
        all_var_names: list[str],
        all_constraints: list[str],
        objective_var: str,
        initial_val: float,
        initial_witness: dict[str, float],
        iterations: int = 42,
    ) -> tuple[float | None, dict[str, float]]:
        """Fallback rational binary search when z3.Optimize returns unknown."""
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        base_solver = z3.Solver()
        for c in all_constraints:
            base_solver.add(parse_constraint(c, env))
        obj = env[objective_var]

        lo = initial_val
        hi = max(1.0, lo + 1.0)
        # Bracket upper bound up to a reasonable ceiling.
        for _ in range(16):
            base_solver.push()
            base_solver.add(obj >= z3.RealVal(f"{hi:.12f}"))
            res = base_solver.check()
            base_solver.pop()
            if res == z3.unsat:
                break
            lo = hi
            hi *= 2.0
        else:
            return None, initial_witness

        best_witness = initial_witness
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            base_solver.push()
            base_solver.add(obj >= z3.RealVal(f"{mid:.15f}"))
            if base_solver.check() == z3.sat:
                lo = mid
                best_witness = _extract_witness(base_solver.model(), env)
            else:
                hi = mid
            base_solver.pop()

        return lo, best_witness

    def _find_binding_constraints(
        self,
        all_var_names: list[str],
        axiom_constraints: list[str],
        claim_constraints: list[str],
        objective_var: str,
        opt_z3_exact: z3.ArithRef | None,
        opt_float: float,
    ) -> list[str]:
        """Identify inequality constraints that are necessarily tight at every optimal solution."""
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in all_var_names}
        solver = z3.Solver()
        for ax in axiom_constraints:
            solver.add(parse_constraint(ax, env))
        for c in claim_constraints:
            solver.add(parse_constraint(c, env))

        obj = env[objective_var]
        if opt_z3_exact is not None:
            solver.add(obj == opt_z3_exact)
        else:
            tol = z3.RealVal("1e-9")
            target = z3.RealVal(f"{opt_float:.12f}")
            solver.add(obj >= target - tol)
            solver.add(obj <= target + tol)

        # If exact equality at supremum is UNSAT (e.g. strict inequality like theta < 4/7), skip exact test.
        if solver.check() != z3.sat:
            return []

        binding: list[str] = []
        labeled = [(f"[axiom] {c}", c) for c in axiom_constraints] + [
            (f"[claim] {c}", c) for c in claim_constraints
        ]
        for label, expr_str in labeled:
            slacks = _extract_inequality_slacks(expr_str, env)
            if not slacks:
                continue
            for slack in slacks:
                solver.push()
                solver.add(slack)
                is_binding = solver.check() == z3.unsat
                solver.pop()
                if is_binding:
                    binding.append(label)
                    break
        return binding
