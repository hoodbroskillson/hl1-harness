"""Z3-backed formal two-case Siegel-zero / pretentious dichotomy verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import z3

from hl1_harness.exponent_checker import parse_constraint


HEATH_BROWN_DEFAULT_MIN_EXP = 3.0


@dataclass
class DichotomyClaim:
    """Formal specification of a two-case Siegel-zero / pretentious dichotomy argument.

    Models a split of the parameter space into:
      - Case A (Pretentious / Siegel-zero regime): e.g. L(1, chi) << (log q)^{-A} with A = siegel_exp >= 3
        (Heath-Brown 1983 implies infinitely many twin primes).
      - Case B (Non-pretentious / no-Siegel-zero regime): e.g. siegel_exp <= 1 (classical Page /
        Siegel-Walfisz) or a strengthened zero-free regime, paired with analytic conclusions
        required for Twin Primes (e.g., theta_nonpret > 1/2, type_ii_width > 1/4).
    """

    name: str
    variables: list[str] = field(
        default_factory=lambda: [
            "siegel_exp",
            "pretentious_dist",
            "theta_nonpret",
            "type_ii_width",
        ]
    )
    domain_constraints: list[str] = field(default_factory=list)
    case_a_hypotheses: list[str] = field(default_factory=list)
    case_a_conclusions: list[str] = field(default_factory=list)
    case_b_hypotheses: list[str] = field(default_factory=list)
    case_b_conclusions: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class DichotomyCheckResult:
    """Result of verifying exhaustiveness, Case A soundness, and Case B feasibility."""

    claim_name: str
    exhaustive: bool
    gap_witness: dict[str, float] | None
    case_a_sound: bool
    case_b_feasible: bool
    dichotomy_valid: bool
    case_a_witness: dict[str, float] | None
    case_b_witness: dict[str, float] | None
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _z3_val_to_float(val: Any) -> float:
    """Convert a Z3 model value (rational or algebraic) to float."""
    if isinstance(val, z3.RatNumRef):
        return float(val.numerator_as_long()) / float(val.denominator_as_long())
    if isinstance(val, z3.AlgebraicNumRef):
        return float(val.approx(12).as_decimal(12).rstrip("?"))
    return float(str(val))


def _extract_witness(model: z3.ModelRef, env: dict[str, z3.ArithRef]) -> dict[str, float]:
    """Extract float assignments for every variable in env from a Z3 model."""
    witness: dict[str, float] = {}
    for name, sym in env.items():
        val = model.eval(sym, model_completion=True)
        witness[name] = _z3_val_to_float(val)
    return witness


def _conjunction(exprs: list[z3.BoolRef]) -> z3.BoolRef:
    """Return the Z3 conjunction of a list of boolean constraints."""
    if not exprs:
        return z3.BoolVal(True)
    if len(exprs) == 1:
        return exprs[0]
    return z3.And(*exprs)


def heath_brown_gap_preset() -> DichotomyClaim:
    """Realistic current state of knowledge exposing the (1, 3) Siegel-exponent gap.

    Case A requires siegel_exp >= 3 (Heath-Brown 1983), while Case B assumes only
    siegel_exp <= 1 (classical Page / Siegel-Walfisz), leaving the open regime
    1 < siegel_exp < 3 uncovered.
    """
    return DichotomyClaim(
        name="heath_brown_1983_vs_siegel_walfisz_gap",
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
        case_b_conclusions=["theta_nonpret > 0.5", "type_ii_width > 0.25"],
        notes=(
            "Classical gap between Heath-Brown (1983) Siegel-zero Twin Primes "
            "(L(1, chi) << (log q)^{-3}) and classical Page/Siegel-Walfisz (siegel_exp <= 1)."
        ),
    )


def cheating_case_a_preset() -> DichotomyClaim:
    """Invalid attempt to close the gap by weakening Case A below Heath-Brown's threshold.

    Sets Case A to siegel_exp >= 1 and Case B to siegel_exp <= 1 so the split is
    exhaustively covering, but Case A fails Heath-Brown (1983) soundness on [1, 3).
    """
    return DichotomyClaim(
        name="cheating_case_a_weakened_heath_brown",
        variables=["siegel_exp", "pretentious_dist", "theta_nonpret", "type_ii_width"],
        domain_constraints=[
            "siegel_exp >= 0",
            "pretentious_dist >= 0",
            "theta_nonpret >= 0.5",
            "theta_nonpret <= 1",
            "type_ii_width >= 0",
            "type_ii_width <= 0.5",
        ],
        case_a_hypotheses=["siegel_exp >= 1"],
        case_a_conclusions=["siegel_exp >= 1"],
        case_b_hypotheses=["siegel_exp <= 1"],
        case_b_conclusions=["theta_nonpret > 0.5", "type_ii_width > 0.25"],
        notes=(
            "Illegitimately weakens Case A from siegel_exp >= 3 to siegel_exp >= 1 "
            "without extra analytic input; caught by the Heath-Brown soundness check."
        ),
    )


def closed_dichotomy_preset() -> DichotomyClaim:
    """Valid gap-free dichotomy where Case B is strengthened all the way to siegel_exp < 3.

    Case A holds for siegel_exp >= 3 (Heath-Brown 1983) and Case B covers siegel_exp < 3,
    yielding an exhaustive, sound, and feasible dichotomy.
    """
    return DichotomyClaim(
        name="closed_heath_brown_dichotomy",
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
        case_b_hypotheses=["siegel_exp < 3"],
        case_b_conclusions=["theta_nonpret > 0.5", "type_ii_width > 0.25"],
        notes=(
            "Target gap-free dichotomy: Case A invokes Heath-Brown (siegel_exp >= 3) "
            "and Case B handles all siegel_exp < 3 with non-pretentious dispersion."
        ),
    )


class DichotomyChecker:
    """Checks formal two-case Siegel-zero / pretentious dichotomy claims using Z3."""

    heath_brown_gap_preset = staticmethod(heath_brown_gap_preset)
    cheating_case_a_preset = staticmethod(cheating_case_a_preset)
    closed_dichotomy_preset = staticmethod(closed_dichotomy_preset)

    def check(
        self,
        claim: DichotomyClaim,
        enforce_heath_brown_threshold: bool = True,
        heath_brown_min_exp: float = HEATH_BROWN_DEFAULT_MIN_EXP,
    ) -> DichotomyCheckResult:
        """Verify exhaustiveness, Case A soundness, and Case B feasibility for a dichotomy claim."""
        env: dict[str, z3.ArithRef] = {v: z3.Real(v) for v in claim.variables}

        domain_exprs = [parse_constraint(c, env) for c in claim.domain_constraints]
        case_a_hyp_exprs = [parse_constraint(c, env) for c in claim.case_a_hypotheses]
        case_a_conc_exprs = [parse_constraint(c, env) for c in claim.case_a_conclusions]
        case_b_hyp_exprs = [parse_constraint(c, env) for c in claim.case_b_hypotheses]
        case_b_conc_exprs = [parse_constraint(c, env) for c in claim.case_b_conclusions]

        domain_expr = _conjunction(domain_exprs)
        case_a_hyp_expr = _conjunction(case_a_hyp_exprs)
        case_a_conc_expr = _conjunction(case_a_conc_exprs)
        case_b_hyp_expr = _conjunction(case_b_hyp_exprs)
        case_b_conc_expr = _conjunction(case_b_conc_exprs)

        diagnostics: list[str] = []

        # 0. Sanity check that the domain itself is non-empty.
        domain_solver = z3.Solver()
        domain_solver.add(domain_expr)
        if domain_solver.check() == z3.unsat:
            diagnostics.append(
                f"INVALID DOMAIN: domain_constraints for '{claim.name}' are unsatisfiable (UNSAT)."
            )

        # 1. Exhaustiveness check: UNSAT(domain AND NOT(Case_A_hyp) AND NOT(Case_B_hyp)).
        gap_solver = z3.Solver()
        gap_solver.add(domain_expr)
        gap_solver.add(z3.Not(case_a_hyp_expr))
        gap_solver.add(z3.Not(case_b_hyp_expr))
        gap_status = gap_solver.check()

        exhaustive: bool
        gap_witness: dict[str, float] | None
        if gap_status == z3.unsat:
            exhaustive = True
            gap_witness = None
            diagnostics.append(
                "EXHAUSTIVE: Case A union Case B covers the entire domain with zero gap."
            )
        elif gap_status == z3.sat:
            exhaustive = False
            gap_witness = _extract_witness(gap_solver.model(), env)
            diagnostics.append(
                f"DICHOTOMY GAP DETECTED: domain is not covered by Case A union Case B; "
                f"uncovered witness = {gap_witness}."
            )
        else:
            exhaustive = False
            gap_witness = None
            diagnostics.append(
                f"EXHAUSTIVENESS UNKNOWN: Z3 returned {gap_status} on gap check."
            )

        # 2. Case A soundness check:
        #    (a) domain AND case_a_hyps is SAT (non-vacuous),
        #    (b) domain AND case_a_hyps AND case_a_conclusions is SAT (conclusions feasible),
        #    (c) if enforce_heath_brown_threshold and 'siegel_exp' in env:
        #        UNSAT(domain AND case_a_hyps AND siegel_exp < heath_brown_min_exp).
        case_a_sound = True
        case_a_witness: dict[str, float] | None = None

        case_a_solver = z3.Solver()
        case_a_solver.add(domain_expr)
        case_a_solver.add(case_a_hyp_expr)
        if case_a_solver.check() != z3.sat:
            case_a_sound = False
            diagnostics.append(
                "CASE A VACUOUS: domain AND case_a_hypotheses is UNSAT (Case A is empty)."
            )
        else:
            case_a_witness = _extract_witness(case_a_solver.model(), env)

            if case_a_conc_exprs:
                case_a_conc_solver = z3.Solver()
                case_a_conc_solver.add(domain_expr)
                case_a_conc_solver.add(case_a_hyp_expr)
                case_a_conc_solver.add(case_a_conc_expr)
                if case_a_conc_solver.check() != z3.sat:
                    case_a_sound = False
                    diagnostics.append(
                        "CASE A INCONSISTENT: domain AND case_a_hypotheses AND case_a_conclusions is UNSAT."
                    )
                else:
                    case_a_witness = _extract_witness(case_a_conc_solver.model(), env)

            if enforce_heath_brown_threshold and "siegel_exp" not in env:
                case_a_sound = False
                diagnostics.append(
                    f"HEATH-BROWN SOUNDNESS FAILURE: enforce_heath_brown_threshold=True requires "
                    f"an explicit 'siegel_exp' variable (cannot bypass threshold >= {heath_brown_min_exp} "
                    f"by renaming or omitting 'siegel_exp')."
                )
            elif enforce_heath_brown_threshold and "siegel_exp" in env:
                hb_solver = z3.Solver()
                hb_solver.add(domain_expr)
                hb_solver.add(case_a_hyp_expr)
                hb_solver.add(env["siegel_exp"] < z3.RealVal(str(heath_brown_min_exp)))
                hb_status = hb_solver.check()
                if hb_status == z3.sat:
                    hb_counterexample = _extract_witness(hb_solver.model(), env)
                    case_a_sound = False
                    case_a_witness = hb_counterexample
                    diagnostics.append(
                        f"HEATH-BROWN SOUNDNESS FAILURE: Case A allows siegel_exp = "
                        f"{hb_counterexample['siegel_exp']} < {heath_brown_min_exp} "
                        f"(Heath-Brown 1983 requires siegel_exp >= {heath_brown_min_exp} "
                        f"for L(1, chi) << (log q)^(-A) to imply Twin Primes); "
                        f"counterexample = {hb_counterexample}."
                    )
                elif hb_status == z3.unsat:
                    diagnostics.append(
                        f"CASE A SOUND: Case A guarantees siegel_exp >= {heath_brown_min_exp} "
                        f"(satisfies Heath-Brown 1983 threshold)."
                    )
                else:
                    case_a_sound = False
                    diagnostics.append(
                        f"CASE A SOUNDNESS UNKNOWN: Z3 returned {hb_status} on Heath-Brown check."
                    )
            elif case_a_sound:
                diagnostics.append(
                    "CASE A SOUND: Case A hypotheses and conclusions are satisfiable in domain."
                )

        # 3. Case B feasibility check: domain AND case_b_hyps AND case_b_conclusions is SAT.
        case_b_solver = z3.Solver()
        case_b_solver.add(domain_expr)
        case_b_solver.add(case_b_hyp_expr)
        case_b_solver.add(case_b_conc_expr)
        case_b_status = case_b_solver.check()

        case_b_feasible: bool
        case_b_witness: dict[str, float] | None
        if case_b_status == z3.sat:
            case_b_feasible = True
            case_b_witness = _extract_witness(case_b_solver.model(), env)
            diagnostics.append(
                f"CASE B FEASIBLE: non-pretentious hypotheses and conclusions are satisfiable; "
                f"witness = {case_b_witness}."
            )
        else:
            case_b_feasible = False
            case_b_witness = None
            # Provide finer diagnostic: is Case B hypothesis itself vacuous, or incompatible with conclusions?
            b_hyp_only = z3.Solver()
            b_hyp_only.add(domain_expr)
            b_hyp_only.add(case_b_hyp_expr)
            if b_hyp_only.check() != z3.sat:
                diagnostics.append(
                    "CASE B VACUOUS: domain AND case_b_hypotheses is UNSAT."
                )
            else:
                diagnostics.append(
                    "CASE B INFEASIBLE: case_b_conclusions cannot be satisfied under "
                    "domain AND case_b_hypotheses."
                )

        dichotomy_valid = exhaustive and case_a_sound and case_b_feasible

        return DichotomyCheckResult(
            claim_name=claim.name,
            exhaustive=exhaustive,
            gap_witness=gap_witness,
            case_a_sound=case_a_sound,
            case_b_feasible=case_b_feasible,
            dichotomy_valid=dichotomy_valid,
            case_a_witness=case_a_witness,
            case_b_witness=case_b_witness,
            diagnostics=diagnostics,
        )
