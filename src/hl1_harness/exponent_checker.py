"""Z3-backed exponent-feasibility and hypothesis checker for analytic number theory claims."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from typing import Any

import z3


# Standard analytic number theory regimes and their proved/conjectural level-of-distribution bounds.
REGIME_AXIOMS: dict[str, dict[str, Any]] = {
    "unconditional_BV": {
        "description": "Unconditional Bombieri-Vinogradov theorem (arbitrary moduli, theta <= 1/2).",
        "constraints": ["theta <= 1/2", "theta > 0"],
    },
    "Zhang_Polymath8a_smooth": {
        "description": "Polymath8a smooth-moduli level of distribution (theta <= 1/2 + 7/300).",
        "constraints": ["theta <= 157/300", "theta > 0"],
    },
    "Elliott_Halberstam": {
        "description": "Elliott-Halberstam conjecture (theta <= 1).",
        "constraints": ["theta <= 1", "theta > 0"],
    },
    "Generalized_EH": {
        "description": "Generalized Elliott-Halberstam conjecture (theta <= 1, general convolutions).",
        "constraints": ["theta <= 1", "theta > 0"],
    },
}


@dataclass
class ProofStepClaim:
    """Structured claim emitted by Neon for an analytic number theory step."""

    name: str
    regime: str = "unconditional_BV"
    variables: list[str] = field(default_factory=lambda: ["theta"])
    constraints: list[str] = field(default_factory=list)
    # Optional Maynard-Tao sieve parameters to check against known variational/parity bounds.
    sieve_k: int | None = None
    target_primes_m: int | None = None
    claimed_M_k: float | None = None
    uses_parity_breaking_input: bool = False
    notes: str = ""


@dataclass
class ExponentCheckResult:
    claim_name: str
    regime: str
    feasible: bool
    parity_barrier_flag: bool
    conditional_gap: str | None
    witness: dict[str, float] | None
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_z3_expr(node: ast.AST, env: dict[str, z3.ArithRef]) -> Any:
    """Safely parse a linear/polynomial arithmetic comparison or expression into Z3."""
    if isinstance(node, ast.Expression):
        return _eval_z3_expr(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return z3.RealVal(str(node.value))
    if isinstance(node, ast.Name):
        if node.id not in env:
            env[node.id] = z3.Real(node.id)
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _eval_z3_expr(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_z3_expr(node.left, env)
        right = _eval_z3_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_z3_expr(node.left, env)
        clauses = []
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_z3_expr(comparator, env)
            if isinstance(op, ast.Lt):
                clauses.append(left < right)
            elif isinstance(op, ast.LtE):
                clauses.append(left <= right)
            elif isinstance(op, ast.Gt):
                clauses.append(left > right)
            elif isinstance(op, ast.GtE):
                clauses.append(left >= right)
            elif isinstance(op, ast.Eq):
                clauses.append(left == right)
            elif isinstance(op, ast.NotEq):
                clauses.append(left != right)
            else:
                raise ValueError(f"Unsupported comparator: {type(op).__name__}")
            left = right
        return z3.And(*clauses) if len(clauses) > 1 else clauses[0]
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def parse_constraint(expr_str: str, env: dict[str, z3.ArithRef]) -> z3.BoolRef:
    """Parse an inequality string like '2*alpha + theta < 1' into a Z3 constraint."""
    tree = ast.parse(expr_str, mode="eval")
    result = _eval_z3_expr(tree, env)
    if not isinstance(result, z3.BoolRef):
        raise ValueError(f"Constraint must be a comparison, got: {expr_str!r}")
    return result


class ExponentFeasibilityChecker:
    """Checks analytic number theory exponent regions and Maynard-Tao sieve thresholds with Z3."""

    def check(self, claim: ProofStepClaim) -> ExponentCheckResult:
        if claim.regime not in REGIME_AXIOMS:
            raise ValueError(
                f"Unknown regime {claim.regime!r}. Choose from {sorted(REGIME_AXIOMS)}."
            )

        diagnostics: list[str] = []
        parity_flag = False

        # 1. Explicit parity-barrier check for Maynard-Tao pure-sieve claims.
        # For any smooth F supported on the k-simplex, M_k(F) < k (and specifically M_2(F) < 2).
        # The Maynard-Tao threshold for >= m primes in a k-tuple is (theta / 2) * M_k > m - 1.
        extra_constraints: list[str] = []
        if claim.sieve_k is not None:
            k = claim.sieve_k
            # Upper bound M_k < k holds strictly for all nonzero F on the standard simplex.
            if claim.claimed_M_k is not None:
                if claim.claimed_M_k >= k:
                    diagnostics.append(
                        f"IMPOSSIBLE SIEVE WEIGHT: claimed M_{k} = {claim.claimed_M_k} >= {k}, "
                        f"violating Cauchy-Schwarz upper bound M_k(F) < k on the simplex."
                    )
                    return ExponentCheckResult(
                        claim_name=claim.name,
                        regime=claim.regime,
                        feasible=False,
                        parity_barrier_flag=(k == 2 and not claim.uses_parity_breaking_input),
                        conditional_gap=None,
                        witness=None,
                        diagnostics=diagnostics,
                    )
                extra_constraints.append(f"M_k == {claim.claimed_M_k}")
            else:
                extra_constraints.append(f"M_k < {k}")
                extra_constraints.append("M_k > 0")

            if claim.target_primes_m is not None:
                m = claim.target_primes_m
                if k == 2 and m == 2 and not claim.uses_parity_breaking_input:
                    parity_flag = True
                    diagnostics.append(
                        "PARITY BARRIER VIOLATION: For k=2, M_2(F) < 2 strictly on the simplex, "
                        "so (theta/2)*M_2 < theta <= 1 = m - 1. Pure Maynard-Tao sieving cannot "
                        "prove Twin Primes (m=2, k=2) even under full Elliott-Halberstam."
                    )
                extra_constraints.append(f"theta * M_k > {2 * (m - 1)}")

        # 2. Solve under the claimed regime.
        sat_claimed, witness = self._solve_in_regime(
            claim.regime, claim.variables, claim.constraints + extra_constraints
        )

        conditional_gap: str | None = None
        if sat_claimed:
            diagnostics.append(f"Exponent system is FEASIBLE under regime '{claim.regime}'.")
            if claim.regime != "unconditional_BV":
                sat_bv, _ = self._solve_in_regime(
                    "unconditional_BV", claim.variables, claim.constraints + extra_constraints
                )
                if not sat_bv:
                    conditional_gap = (
                        f"Feasible under '{claim.regime}', but UNSAT under unconditional_BV."
                    )
                    diagnostics.append(f"CONDITIONAL GAP: {conditional_gap}")
        else:
            diagnostics.append(f"Exponent system is UNSAT under regime '{claim.regime}'.")
            # Check if it would become feasible under Elliott-Halberstam (helpful obstruction signal).
            if claim.regime != "Elliott_Halberstam":
                sat_eh, _ = self._solve_in_regime(
                    "Elliott_Halberstam", claim.variables, claim.constraints + extra_constraints
                )
                if sat_eh:
                    conditional_gap = (
                        f"UNSAT under '{claim.regime}', but becomes FEASIBLE under Elliott_Halberstam "
                        f"(requires level of distribution theta > 1/2)."
                    )
                    diagnostics.append(f"OBSTRUCTION IDENTIFIED: {conditional_gap}")
                else:
                    diagnostics.append(
                        "Remains UNSAT even under full Elliott-Halberstam (theta <= 1)."
                    )

        return ExponentCheckResult(
            claim_name=claim.name,
            regime=claim.regime,
            feasible=sat_claimed,
            parity_barrier_flag=parity_flag,
            conditional_gap=conditional_gap,
            witness=witness,
            diagnostics=diagnostics,
        )

    def _solve_in_regime(
        self, regime: str, variables: list[str], constraints: list[str]
    ) -> tuple[bool, dict[str, float] | None]:
        solver = z3.Solver()
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in variables}
        if "theta" not in env:
            env["theta"] = z3.Real("theta")

        for ax in REGIME_AXIOMS[regime]["constraints"]:
            solver.add(parse_constraint(ax, env))
        for c in constraints:
            solver.add(parse_constraint(c, env))

        if solver.check() != z3.sat:
            return False, None

        model = solver.model()
        witness: dict[str, float] = {}
        for name, sym in env.items():
            val = model.eval(sym, model_completion=True)
            if isinstance(val, z3.RatNumRef):
                witness[name] = float(val.numerator_as_long()) / float(val.denominator_as_long())
            elif isinstance(val, z3.AlgebraicNumRef):
                witness[name] = float(val.approx(10).as_decimal(10).rstrip("?"))
            else:
                witness[name] = float(str(val))
        return True, witness
