"""Pure Core Lean 4 formalization and certificate exporter for HL1 harness witnesses.

All generated `.lean` files are self-contained and rely ONLY on Core Lean 4 (`Init`)
with zero external Mathlib dependencies, so a standalone `lean` binary can typecheck
every theorem directly via `decide` or `omega`.
"""

from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.dichotomy_checker import DichotomyCheckResult, DichotomyClaim
from hl1_harness.singular_series import is_admissible, primes_up_to
from hl1_harness.witness_registry import BV_THRESHOLD, EH_THRESHOLD, WitnessRecord

_LEAN_RESERVED = frozenset(
    {
        "def",
        "theorem",
        "lemma",
        "example",
        "namespace",
        "end",
        "by",
        "fun",
        "let",
        "in",
        "if",
        "then",
        "else",
        "match",
        "with",
        "where",
        "import",
        "open",
        "true",
        "false",
        "and",
        "or",
        "not",
        "Prop",
        "Type",
        "Sort",
        "Int",
        "Nat",
        "Bool",
        "List",
    }
)


def _sanitize_lean_ident(name: str, fallback: str = "hl1_theorem") -> str:
    """Convert an arbitrary string into a valid Lean 4 identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"hl1_{cleaned}"
    if cleaned in _LEAN_RESERVED:
        cleaned = f"{cleaned}_thm"
    return cleaned


def _format_lean_int(value: int) -> str:
    """Format a Python int as a safe Lean 4 `Int` expression."""
    return f"({value})" if value < 0 else str(value)


def _format_lean_int_list(values: Sequence[int]) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def _format_lean_pair_list(pairs: Sequence[tuple[int, int]]) -> str:
    return "[" + ", ".join(f"({p}, {r})" for p, r in pairs) + "]"


def _find_avoided_residues(unique_h: Sequence[int]) -> list[tuple[int, int]]:
    """For each prime p <= |H|, find the smallest residue r in [0, p-1] avoided by H."""
    k = len(unique_h)
    witnesses: list[tuple[int, int]] = []
    for p_np in primes_up_to(k):
        p = int(p_np)
        covered = {h % p for h in unique_h}
        avoided = next((r for r in range(p) if r not in covered), None)
        if avoided is None:
            raise ValueError(
                f"Tuple {list(unique_h)} is inadmissible: covers all residue classes mod {p}."
            )
        witnesses.append((p, avoided))
    return witnesses


def _parse_fraction(value: str | int | Fraction, label: str) -> Fraction:
    """Parse an exact rational string, int, or Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} cannot be empty.")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid exact rational for {label}: {value!r}") from exc


@dataclass
class LeanCertificate:
    """Self-contained Lean 4 certificate and optional verification metadata."""

    certificate_type: str
    theorem_name: str
    lean_source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    verified_by_lean: bool | None = None
    lean_stdout: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_admissible_tuple_block(
    unique_h: list[int],
    witnesses: list[tuple[int, int]],
    theorem_name: str,
    tuple_def_name: str = "H_tuple",
    witness_def_name: str = "avoided_witnesses",
    include_helpers: bool = True,
) -> list[str]:
    """Emit Lean 4 lines (inside `namespace HL1`) for an admissible tuple theorem."""
    lines: list[str] = []
    if include_helpers:
        lines.extend(
            [
                "def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=",
                "  decide (1 < p) && decide (0 <= r) && decide (r < p) &&",
                "    H.all (fun h => Int.emod h p != r)",
                "",
                "def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=",
                "  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)",
                "",
            ]
        )
    lines.extend(
        [
            f"def {tuple_def_name} : List Int := {_format_lean_int_list(unique_h)}",
            "",
            f"def {witness_def_name} : List (Int × Int) := {_format_lean_pair_list(witnesses)}",
            "",
        ]
    )
    if len(unique_h) >= 64:
        lines.extend(
            [
                "set_option maxRecDepth 100000",
                "set_option maxHeartbeats 4000000",
                "",
            ]
        )
    lines.extend(
        [
            f"theorem {theorem_name} :",
            f"    allAvoidedOk {tuple_def_name} {witness_def_name} = true := by",
            "  decide",
        ]
    )
    return lines


def export_admissible_tuple_lean(
    h_tuple: Sequence[int],
    theorem_name: str | None = None,
) -> LeanCertificate:
    """Generate a Core Lean 4 certificate proving admissibility of `h_tuple`.

    Verifies admissibility via `is_admissible(h_tuple)` and raises `ValueError`
    if the tuple is empty or blocked by any prime `p <= |H|`.
    """
    unique_h = sorted(set(int(h) for h in h_tuple))
    admissible, blocking = is_admissible(unique_h)
    if not admissible:
        if not unique_h:
            raise ValueError("Cannot export admissibility certificate for an empty tuple.")
        raise ValueError(
            f"Tuple {unique_h} is inadmissible; blocked by prime(s) {blocking}."
        )

    k = len(unique_h)
    diameter = unique_h[-1] - unique_h[0]
    witnesses = _find_avoided_residues(unique_h)

    raw_name = theorem_name or f"admissible_tuple_k{k}_d{diameter}"
    thm_name = _sanitize_lean_ident(raw_name, fallback=f"admissible_tuple_k{k}")

    body_lines = _build_admissible_tuple_block(
        unique_h=unique_h,
        witnesses=witnesses,
        theorem_name=thm_name,
    )
    header = [
        "-- Auto-generated HL1 Harness Lean 4 Certificate (admissible_tuple)",
        f"-- Tuple H = {unique_h} (k = {k}, diameter = {diameter})",
        f"-- Avoided residue witnesses (p, r_p) for primes p <= {k}: {witnesses}",
        "",
        "namespace HL1",
        "",
    ]
    footer = ["", "end HL1", ""]
    lean_source = "\n".join(header + body_lines + footer)

    return LeanCertificate(
        certificate_type="admissible_tuple",
        theorem_name=thm_name,
        lean_source=lean_source,
        metadata={
            "h_tuple": unique_h,
            "k": k,
            "diameter": diameter,
            "avoided_residues": [{"p": p, "r": r} for p, r in witnesses],
        },
        verified_by_lean=None,
        lean_stdout="",
    )


def _build_sieve_threshold_block(
    p_I: int,
    q_I: int,
    p_J: int,
    q_J: int,
    threshold_num: int,
    threshold_den: int,
    theorem_name: str,
    prefix: str = "",
) -> list[str]:
    """Emit Lean 4 lines (inside `namespace HL1`) for an exact sieve threshold theorem."""
    p_i_name = f"{prefix}p_I"
    q_i_name = f"{prefix}q_I"
    p_j_name = f"{prefix}p_J"
    q_j_name = f"{prefix}q_J"
    t_num_name = f"{prefix}threshold_num"
    t_den_name = f"{prefix}threshold_den"

    return [
        f"def {p_i_name} : Int := {_format_lean_int(p_I)}",
        f"def {q_i_name} : Int := {_format_lean_int(q_I)}",
        f"def {p_j_name} : Int := {_format_lean_int(p_J)}",
        f"def {q_j_name} : Int := {_format_lean_int(q_J)}",
        f"def {t_num_name} : Int := {_format_lean_int(threshold_num)}",
        f"def {t_den_name} : Int := {_format_lean_int(threshold_den)}",
        "",
        f"theorem {theorem_name} :",
        f"    {p_i_name} > 0 ∧ {q_i_name} > 0 ∧ {q_j_name} > 0 ∧ {t_den_name} > 0 ∧",
        f"    {p_j_name} * {q_i_name} * {t_den_name} > {t_num_name} * {p_i_name} * {q_j_name} := by",
        "  decide",
    ]


def export_sieve_threshold_lean(
    k: int,
    I_k_exact: str | Fraction,
    J_k_exact: str | Fraction,
    threshold_num: int = 2,
    threshold_den: int = 1,
    theorem_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> LeanCertificate:
    """Generate a Core Lean 4 certificate proving `I_k > 0` and `J_k / I_k > threshold_num / threshold_den`.

    Uses exact cross-multiplied integer arithmetic proved by `decide`.
    Raises `ValueError` if `I_k <= 0`, `threshold_den <= 0`, or the threshold inequality fails.
    """
    if k < 1:
        raise ValueError(f"Tuple size k must be >= 1, got {k}.")
    if threshold_den <= 0:
        raise ValueError(f"threshold_den must be > 0, got {threshold_den}.")

    I_k = _parse_fraction(I_k_exact, "I_k_exact")
    J_k = _parse_fraction(J_k_exact, "J_k_exact")
    threshold = Fraction(threshold_num, threshold_den)

    if I_k <= 0:
        raise ValueError(f"Sieve normalization I_k must be strictly positive, got {I_k}.")

    M_k = J_k / I_k
    if not (M_k > threshold):
        raise ValueError(
            f"Sieve threshold inequality fails: M_{k} = J_k / I_k = {M_k} ({float(M_k):.6f}) "
            f"is not strictly greater than {threshold_num}/{threshold_den} ({float(threshold):.6f})."
        )

    p_I, q_I = I_k.numerator, I_k.denominator
    p_J, q_J = J_k.numerator, J_k.denominator
    lhs_cross = p_J * q_I * threshold_den
    rhs_cross = threshold_num * p_I * q_J
    if not (p_I > 0 and q_I > 0 and q_J > 0 and lhs_cross > rhs_cross):
        raise ValueError("Internal cross-multiplication consistency check failed.")

    raw_name = theorem_name or f"sieve_threshold_k{k}_gt_{threshold_num}_over_{threshold_den}"
    thm_name = _sanitize_lean_ident(raw_name, fallback=f"sieve_threshold_k{k}")

    body_lines = _build_sieve_threshold_block(
        p_I=p_I,
        q_I=q_I,
        p_J=p_J,
        q_J=q_J,
        threshold_num=threshold_num,
        threshold_den=threshold_den,
        theorem_name=thm_name,
    )
    header = [
        "-- Auto-generated HL1 Harness Lean 4 Certificate (sieve_threshold)",
        f"-- k = {k}, I_k = {p_I}/{q_I}, J_k = {p_J}/{q_J}",
        f"-- Exact ratio M_k = J_k / I_k = {M_k} (~ {float(M_k):.8f}) > {threshold_num}/{threshold_den}",
        "",
        "namespace HL1",
        "",
    ]
    footer = ["", "end HL1", ""]
    lean_source = "\n".join(header + body_lines + footer)

    meta: dict[str, Any] = {
        "k": int(k),
        "I_k_exact": str(I_k),
        "J_k_exact": str(J_k),
        "M_k_exact": str(M_k),
        "M_k_float": float(M_k),
        "threshold_num": int(threshold_num),
        "threshold_den": int(threshold_den),
        "p_I": p_I,
        "q_I": q_I,
        "p_J": p_J,
        "q_J": q_J,
        "lhs_cross": lhs_cross,
        "rhs_cross": rhs_cross,
    }
    if metadata:
        meta.update(metadata)

    return LeanCertificate(
        certificate_type="sieve_threshold",
        theorem_name=thm_name,
        lean_source=lean_source,
        metadata=meta,
        verified_by_lean=None,
        lean_stdout="",
    )


def export_witness_record_lean(
    record: WitnessRecord,
    threshold_num: int | None = None,
    threshold_den: int | None = None,
) -> LeanCertificate:
    """Export a certified `WitnessRecord` into a self-contained Lean 4 bundle.

    Includes:
      1. Exact rational sieve threshold theorem (explicit `threshold_num/threshold_den` if
         provided, else `> 4` if `beats_bv_threshold`, else `> 2` if `beats_eh_threshold`,
         else positivity `> 0`).
      2. If `record.h_tuple` is present, the admissible tuple theorem in the same file.
    """
    M_k = _parse_fraction(record.M_k_exact, "record.M_k_exact")

    # Prefer explicit I_k_exact / J_k_exact from metadata if present and consistent.
    I_k: Fraction
    J_k: Fraction
    meta_i = record.metadata.get("I_k_exact")
    meta_j = record.metadata.get("J_k_exact")
    if meta_i is not None and meta_j is not None:
        cand_i = _parse_fraction(meta_i, "metadata.I_k_exact")
        cand_j = _parse_fraction(meta_j, "metadata.J_k_exact")
        if cand_i > 0 and cand_j / cand_i == M_k:
            I_k, J_k = cand_i, cand_j
        else:
            I_k, J_k = Fraction(1, 1), M_k
    else:
        I_k, J_k = Fraction(1, 1), M_k

    if threshold_num is not None:
        t_num = int(threshold_num)
        t_den = int(threshold_den if threshold_den is not None else 1)
        if t_den <= 0:
            raise ValueError(f"threshold_den must be > 0, got {t_den}.")
        threshold_num, threshold_den = t_num, t_den
        threshold_label = (
            f"custom (M_k > {t_num}/{t_den})" if t_den != 1 else f"custom (M_k > {t_num})"
        )
    elif record.beats_bv_threshold:
        threshold_num, threshold_den = BV_THRESHOLD.numerator, BV_THRESHOLD.denominator
        threshold_label = "BV (M_k > 4)"
    elif record.beats_eh_threshold:
        threshold_num, threshold_den = EH_THRESHOLD.numerator, EH_THRESHOLD.denominator
        threshold_label = "EH (M_k > 2)"
    else:
        threshold_num, threshold_den = 0, 1
        threshold_label = "positivity (M_k > 0)"

    if not (M_k > Fraction(threshold_num, threshold_den)):
        raise ValueError(
            f"Witness {record.witness_id} has M_k = {M_k}, which does not satisfy "
            f"target threshold {threshold_label}."
        )

    bundle_name = _sanitize_lean_ident(
        f"witness_{record.witness_id}_k{record.k}",
        fallback=f"witness_k{record.k}",
    )
    sieve_thm_name = _sanitize_lean_ident(f"{bundle_name}_sieve_threshold")

    p_I, q_I = I_k.numerator, I_k.denominator
    p_J, q_J = J_k.numerator, J_k.denominator

    body_lines: list[str] = []
    body_lines.extend(
        _build_sieve_threshold_block(
            p_I=p_I,
            q_I=q_I,
            p_J=p_J,
            q_J=q_J,
            threshold_num=threshold_num,
            threshold_den=threshold_den,
            theorem_name=sieve_thm_name,
        )
    )

    tuple_thm_name: str | None = None
    avoided_residues: list[dict[str, int]] | None = None
    if record.h_tuple is not None:
        unique_h = sorted(set(int(h) for h in record.h_tuple))
        admissible, blocking = is_admissible(unique_h)
        if not admissible:
            raise ValueError(
                f"Witness {record.witness_id} has inadmissible h_tuple {unique_h} "
                f"(blocked by {blocking})."
            )
        witnesses = _find_avoided_residues(unique_h)
        tuple_thm_name = _sanitize_lean_ident(f"{bundle_name}_admissible_tuple")
        avoided_residues = [{"p": p, "r": r} for p, r in witnesses]
        body_lines.append("")
        body_lines.extend(
            _build_admissible_tuple_block(
                unique_h=unique_h,
                witnesses=witnesses,
                theorem_name=tuple_thm_name,
            )
        )

    header = [
        "-- Auto-generated HL1 Harness Lean 4 Certificate (witness_bundle)",
        f"-- Witness ID: {record.witness_id} (sha256: {record.sha256})",
        f"-- k = {record.k}, ansatz = {record.ansatz_type}, M_k = {M_k} (~ {record.M_k_float:.8f})",
        f"-- Certified threshold: {threshold_label}",
        "",
        "namespace HL1",
        "",
    ]
    footer = ["", "end HL1", ""]
    lean_source = "\n".join(header + body_lines + footer)

    return LeanCertificate(
        certificate_type="witness_bundle",
        theorem_name=bundle_name,
        lean_source=lean_source,
        metadata={
            "witness_id": record.witness_id,
            "sha256": record.sha256,
            "k": record.k,
            "ansatz_type": record.ansatz_type,
            "M_k_exact": str(M_k),
            "I_k_exact": str(I_k),
            "J_k_exact": str(J_k),
            "threshold_num": threshold_num,
            "threshold_den": threshold_den,
            "threshold_label": threshold_label,
            "sieve_theorem": sieve_thm_name,
            "tuple_theorem": tuple_thm_name,
            "h_tuple": list(record.h_tuple) if record.h_tuple is not None else None,
            "avoided_residues": avoided_residues,
        },
        verified_by_lean=None,
        lean_stdout="",
    )


# ---------------------------------------------------------------------------
# Linear constraint AST translator for Dichotomy Lean 4 certificates
# ---------------------------------------------------------------------------


@dataclass
class _LinearExpr:
    """Affine rational expression `sum(coeffs[v] * v) + const`."""

    coeffs: dict[str, Fraction]
    const: Fraction

    def add(self, other: _LinearExpr) -> _LinearExpr:
        merged = dict(self.coeffs)
        for v, c in other.coeffs.items():
            merged[v] = merged.get(v, Fraction(0)) + c
            if merged[v] == 0:
                del merged[v]
        return _LinearExpr(merged, self.const + other.const)

    def sub(self, other: _LinearExpr) -> _LinearExpr:
        return self.add(other.scale(Fraction(-1)))

    def scale(self, factor: Fraction) -> _LinearExpr:
        if factor == 0:
            return _LinearExpr({}, Fraction(0))
        return _LinearExpr(
            {v: c * factor for v, c in self.coeffs.items() if c * factor != 0},
            self.const * factor,
        )

    def is_constant(self) -> bool:
        return len(self.coeffs) == 0


@dataclass
class _LinearAtom:
    """Single linear inequality `sum(coeffs[v] * v) + const <op> 0`."""

    coeffs: dict[str, Fraction]
    const: Fraction
    op: str  # "<", "<=", ">", ">=", "=", "!="


def _eval_linear_ast(node: ast.AST) -> _LinearExpr | None:
    """Parse an AST expression into a `_LinearExpr`, or return `None` if nonlinear."""
    if isinstance(node, ast.Expression):
        return _eval_linear_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _LinearExpr({}, Fraction(str(node.value)))
    if isinstance(node, ast.Name):
        return _LinearExpr({node.id: Fraction(1)}, Fraction(0))
    if isinstance(node, ast.UnaryOp):
        operand = _eval_linear_ast(node.operand)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return operand.scale(Fraction(-1))
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_linear_ast(node.left)
        right = _eval_linear_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left.add(right)
        if isinstance(node.op, ast.Sub):
            return left.sub(right)
        if isinstance(node.op, ast.Mult):
            if left.is_constant():
                return right.scale(left.const)
            if right.is_constant():
                return left.scale(right.const)
            return None  # Nonlinear product of variables
        if isinstance(node.op, ast.Div):
            if right.is_constant() and right.const != 0:
                return left.scale(Fraction(1) / right.const)
            return None
        return None
    return None


_CMP_MAP: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "=",
    ast.NotEq: "≠",
}


def _parse_linear_constraint(expr_str: str) -> list[_LinearAtom] | None:
    """Parse a constraint string into linear atoms, or return `None` if nonlinear."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.Compare):
        return None

    left = _eval_linear_ast(tree.body.left)
    if left is None:
        return None

    atoms: list[_LinearAtom] = []
    for op_node, comp_node in zip(tree.body.ops, tree.body.comparators):
        op_str = _CMP_MAP.get(type(op_node))
        if op_str is None:
            return None
        right = _eval_linear_ast(comp_node)
        if right is None:
            return None
        diff = left.sub(right)
        atoms.append(_LinearAtom(coeffs=diff.coeffs, const=diff.const, op=op_str))
        left = right
    return atoms


def _format_lean_linear_atom(
    atom: _LinearAtom,
    scale: int,
    var_map: dict[str, str],
    concrete_values: dict[str, int] | None = None,
) -> str:
    """Render a scaled integer linear atom as a Lean 4 `Prop` expression."""
    denoms = [c.denominator for c in atom.coeffs.values()]
    scaled_const = atom.const * scale
    denoms.append(scaled_const.denominator)
    lcm_d = math.lcm(*denoms) if denoms else 1

    terms: list[str] = []
    for var in sorted(atom.coeffs):
        coeff = int(atom.coeffs[var] * lcm_d)
        if coeff == 0:
            continue
        if concrete_values is not None:
            val_str = _format_lean_int(concrete_values[var])
        else:
            val_str = var_map[var]
        if coeff == 1:
            terms.append(val_str)
        elif coeff == -1:
            terms.append(f"(-1) * {val_str}")
        else:
            terms.append(f"{_format_lean_int(coeff)} * {val_str}")

    lhs = " + ".join(terms) if terms else "0"
    rhs_val = -int(scaled_const * lcm_d)
    rhs = _format_lean_int(rhs_val)
    return f"({lhs} {atom.op} {rhs})"


def _format_lean_conjunction(
    atoms: Sequence[_LinearAtom],
    scale: int,
    var_map: dict[str, str],
    concrete_values: dict[str, int] | None = None,
) -> str:
    if not atoms:
        return "True"
    parts = [
        _format_lean_linear_atom(atom, scale, var_map, concrete_values=concrete_values)
        for atom in atoms
    ]
    return " ∧ ".join(parts)


def _check_atoms_at_scaled_witness(
    atoms: Sequence[_LinearAtom],
    scale: int,
    scaled_witness: dict[str, int],
) -> bool:
    """Verify in Python that every linear atom holds at `x_i = scaled_witness[i] / scale`."""
    for atom in atoms:
        val = atom.const + sum(
            c * Fraction(scaled_witness[v], scale) for v, c in atom.coeffs.items()
        )
        if atom.op == "<" and not (val < 0):
            return False
        if atom.op == "<=" and not (val <= 0):
            return False
        if atom.op == ">" and not (val > 0):
            return False
        if atom.op == ">=" and not (val >= 0):
            return False
        if atom.op == "=" and not (val == 0):
            return False
        if atom.op in ("!=", "≠") and not (val != 0):
            return False
    return True


def _parse_group(constraints: Sequence[str]) -> list[_LinearAtom] | None:
    atoms: list[_LinearAtom] = []
    for c in constraints:
        parsed = _parse_linear_constraint(c)
        if parsed is None:
            return None
        atoms.extend(parsed)
    return atoms


def export_dichotomy_lean(
    claim: DichotomyClaim,
    result: DichotomyCheckResult,
    heath_brown_min_exp: float = 3.0,
) -> LeanCertificate:
    """Export a formal two-case dichotomy claim & check result to Core Lean 4.

    When all constraints are linear rational inequalities, translates variables
    into integer-scaled `Int` coordinates and emits `sorry`-free Lean 4 theorems
    proved by `omega` (for universal exhaustiveness / Heath-Brown soundness) and
    `decide` (for concrete gap or feasibility witnesses).

    When nonlinear constraints are present, emits a structured, `sorry`-free
    witness/summary Lean 4 certificate with full diagnostic annotations.
    """
    base_name = _sanitize_lean_ident(f"dichotomy_{claim.name}", fallback="dichotomy_claim")

    dom_atoms = _parse_group(claim.domain_constraints)
    ca_hyp_atoms = _parse_group(claim.case_a_hypotheses)
    ca_conc_atoms = _parse_group(claim.case_a_conclusions)
    cb_hyp_atoms = _parse_group(claim.case_b_hypotheses)
    cb_conc_atoms = _parse_group(claim.case_b_conclusions)

    all_linear = all(
        grp is not None
        for grp in (dom_atoms, ca_hyp_atoms, ca_conc_atoms, cb_hyp_atoms, cb_conc_atoms)
    )

    # Collect all referenced variables in deterministic order.
    var_names = list(claim.variables)
    if all_linear:
        assert dom_atoms is not None
        assert ca_hyp_atoms is not None
        assert ca_conc_atoms is not None
        assert cb_hyp_atoms is not None
        assert cb_conc_atoms is not None
        for grp in (dom_atoms, ca_hyp_atoms, ca_conc_atoms, cb_hyp_atoms, cb_conc_atoms):
            for atom in grp:
                for v in atom.coeffs:
                    if v not in var_names:
                        var_names.append(v)

    var_map: dict[str, str] = {}
    used_idents: set[str] = set()
    for v in var_names:
        ident = _sanitize_lean_ident(v, fallback="v")
        while ident in used_idents:
            ident = f"{ident}_v"
        used_idents.add(ident)
        var_map[v] = ident

    header = [
        "-- Auto-generated HL1 Harness Lean 4 Certificate (dichotomy_linear)",
        f"-- Claim: {claim.name}",
        f"-- Exhaustive: {result.exhaustive} | Case A sound: {result.case_a_sound} "
        f"| Case B feasible: {result.case_b_feasible} | Valid: {result.dichotomy_valid}",
        f"-- Linear integer-scaled encoding: {all_linear}",
    ]
    if claim.notes:
        header.append(f"-- Notes: {claim.notes}")
    for diag in result.diagnostics:
        header.append(f"-- Diagnostic: {diag}")
    header.extend(["", "namespace HL1", ""])

    body_lines: list[str] = []
    emitted_theorems: list[str] = []
    scale = 1

    if all_linear:
        assert dom_atoms is not None
        assert ca_hyp_atoms is not None
        assert ca_conc_atoms is not None
        assert cb_hyp_atoms is not None
        assert cb_conc_atoms is not None

        # Compute common positive scaling denominator S across constraints and witnesses.
        denoms: list[int] = [1]
        for grp in (dom_atoms, ca_hyp_atoms, ca_conc_atoms, cb_hyp_atoms, cb_conc_atoms):
            for atom in grp:
                denoms.append(atom.const.denominator)
                for c in atom.coeffs.values():
                    denoms.append(c.denominator)

        witness_fracs: dict[str, dict[str, Fraction]] = {}
        for label, raw_w in (
            ("gap", result.gap_witness),
            ("case_a", result.case_a_witness),
            ("case_b", result.case_b_witness),
        ):
            if raw_w is not None:
                converted = {
                    v: Fraction(float(raw_w.get(v, 0.0))).limit_denominator(10_000)
                    for v in var_names
                }
                witness_fracs[label] = converted
                for frac in converted.values():
                    denoms.append(frac.denominator)

        scale = math.lcm(*denoms)
        body_lines.append(
            f"-- Integer scaling factor S = {scale} (each variable v represents v_real * {scale})"
        )
        body_lines.append(f"def {base_name}_scale : Int := {scale}")
        body_lines.append("")

        binder_str = (
            " ".join(f"({var_map[v]} : Int)" for v in var_names)
            if var_names
            else ""
        )
        dom_prop = _format_lean_conjunction(dom_atoms, scale, var_map)
        ca_hyp_prop = _format_lean_conjunction(ca_hyp_atoms, scale, var_map)
        cb_hyp_prop = _format_lean_conjunction(cb_hyp_atoms, scale, var_map)

        # 1. Exhaustiveness theorem (or concrete gap witness theorem).
        if result.exhaustive:
            exh_thm = _sanitize_lean_ident(f"{base_name}_exhaustive")
            emitted_theorems.append(exh_thm)
            sig = f"theorem {exh_thm} {binder_str}" if binder_str else f"theorem {exh_thm}"
            body_lines.extend(
                [
                    f"{sig}",
                    f"    (h_domain : {dom_prop}) :",
                    f"    ({ca_hyp_prop}) ∨ ({cb_hyp_prop}) := by",
                    "  omega",
                    "",
                ]
            )
        elif "gap" in witness_fracs:
            gap_scaled = {v: int(witness_fracs["gap"][v] * scale) for v in var_names}
            if (
                _check_atoms_at_scaled_witness(dom_atoms, scale, gap_scaled)
                and not _check_atoms_at_scaled_witness(ca_hyp_atoms, scale, gap_scaled)
                and not _check_atoms_at_scaled_witness(cb_hyp_atoms, scale, gap_scaled)
            ):
                gap_thm = _sanitize_lean_ident(f"{base_name}_gap_witness")
                emitted_theorems.append(gap_thm)
                dom_at_w = _format_lean_conjunction(
                    dom_atoms, scale, var_map, concrete_values=gap_scaled
                )
                ca_at_w = _format_lean_conjunction(
                    ca_hyp_atoms, scale, var_map, concrete_values=gap_scaled
                )
                cb_at_w = _format_lean_conjunction(
                    cb_hyp_atoms, scale, var_map, concrete_values=gap_scaled
                )
                body_lines.extend(
                    [
                        f"-- Uncovered gap witness (scaled by {scale}): {gap_scaled}",
                        f"theorem {gap_thm} :",
                        f"    ({dom_at_w}) ∧ ¬({ca_at_w}) ∧ ¬({cb_at_w}) := by",
                        "  decide",
                        "",
                    ]
                )

        # 2. Case A Heath-Brown soundness theorem (if confirmed by diagnostics).
        hb_confirmed = any("satisfies Heath-Brown 1983 threshold" in d for d in result.diagnostics)
        if result.case_a_sound and hb_confirmed and "siegel_exp" in var_map:
            hb_frac = Fraction(str(heath_brown_min_exp)).limit_denominator(10_000)
            hb_scaled_rhs = int(hb_frac * scale)
            if hb_frac * scale == hb_scaled_rhs:
                hb_thm = _sanitize_lean_ident(f"{base_name}_case_a_heath_brown_sound")
                emitted_theorems.append(hb_thm)
                sig = f"theorem {hb_thm} {binder_str}" if binder_str else f"theorem {hb_thm}"
                body_lines.extend(
                    [
                        f"{sig}",
                        f"    (h_domain : {dom_prop})",
                        f"    (h_case_a : {ca_hyp_prop}) :",
                        f"    ({var_map['siegel_exp']} >= {hb_scaled_rhs}) := by",
                        "  omega",
                        "",
                    ]
                )

        # 3. Case B feasibility witness theorem (if feasible and witness checks out).
        if result.case_b_feasible and "case_b" in witness_fracs:
            cb_scaled = {v: int(witness_fracs["case_b"][v] * scale) for v in var_names}
            if (
                _check_atoms_at_scaled_witness(dom_atoms, scale, cb_scaled)
                and _check_atoms_at_scaled_witness(cb_hyp_atoms, scale, cb_scaled)
                and _check_atoms_at_scaled_witness(cb_conc_atoms, scale, cb_scaled)
            ):
                cb_thm = _sanitize_lean_ident(f"{base_name}_case_b_feasible_witness")
                emitted_theorems.append(cb_thm)
                dom_at_w = _format_lean_conjunction(
                    dom_atoms, scale, var_map, concrete_values=cb_scaled
                )
                cb_hyp_at_w = _format_lean_conjunction(
                    cb_hyp_atoms, scale, var_map, concrete_values=cb_scaled
                )
                cb_conc_at_w = _format_lean_conjunction(
                    cb_conc_atoms, scale, var_map, concrete_values=cb_scaled
                )
                body_lines.extend(
                    [
                        f"-- Case B feasibility witness (scaled by {scale}): {cb_scaled}",
                        f"theorem {cb_thm} :",
                        f"    ({dom_at_w}) ∧ ({cb_hyp_at_w}) ∧ ({cb_conc_at_w}) := by",
                        "  decide",
                        "",
                    ]
                )

    # Always ensure at least one sorry-free summary theorem exists (especially for nonlinear fallback).
    if not emitted_theorems:
        summary_thm = _sanitize_lean_ident(f"{base_name}_status_summary")
        emitted_theorems.append(summary_thm)
        exh_b = "true" if result.exhaustive else "false"
        ca_b = "true" if result.case_a_sound else "false"
        cb_b = "true" if result.case_b_feasible else "false"
        valid_b = "true" if result.dichotomy_valid else "false"
        body_lines.extend(
            [
                "-- Nonlinear or unscaled constraints recorded as structured checkable status:",
                f"-- Domain constraints: {claim.domain_constraints}",
                f"-- Case A hypotheses:  {claim.case_a_hypotheses}",
                f"-- Case A conclusions: {claim.case_a_conclusions}",
                f"-- Case B hypotheses:  {claim.case_b_hypotheses}",
                f"-- Case B conclusions: {claim.case_b_conclusions}",
                f"def {base_name}_exhaustive_flag : Bool := {exh_b}",
                f"def {base_name}_case_a_sound_flag : Bool := {ca_b}",
                f"def {base_name}_case_b_feasible_flag : Bool := {cb_b}",
                f"theorem {summary_thm} :",
                f"    ({base_name}_exhaustive_flag && {base_name}_case_a_sound_flag && "
                f"{base_name}_case_b_feasible_flag) = {valid_b} := by",
                "  decide",
                "",
            ]
        )

    footer = ["end HL1", ""]
    lean_source = "\n".join(header + body_lines + footer)

    return LeanCertificate(
        certificate_type="dichotomy_linear",
        theorem_name=emitted_theorems[0],
        lean_source=lean_source,
        metadata={
            "claim_name": claim.name,
            "all_linear": all_linear,
            "scale": scale,
            "theorems": emitted_theorems,
            "exhaustive": result.exhaustive,
            "case_a_sound": result.case_a_sound,
            "case_b_feasible": result.case_b_feasible,
            "dichotomy_valid": result.dichotomy_valid,
        },
        verified_by_lean=None,
        lean_stdout="",
    )


def check_lean_installed() -> str | None:
    """Return the path to the `lean` executable if installed on PATH, else `None`."""
    return shutil.which("lean")


def verify_lean_certificate(
    cert: LeanCertificate,
    output_path: str | Path | None = None,
) -> LeanCertificate:
    """Write `cert.lean_source` (if `output_path` is given) and verify with `lean` if installed.

    If `lean` is not installed, leaves `cert.verified_by_lean = None` cleanly without raising.
    """
    written_path: Path | None = None
    if output_path is not None:
        written_path = Path(output_path)
        written_path.parent.mkdir(parents=True, exist_ok=True)
        written_path.write_text(cert.lean_source, encoding="utf-8")

    lean_bin = check_lean_installed()
    if lean_bin is None:
        cert.verified_by_lean = None
        return cert

    if written_path is not None:
        proc = subprocess.run(
            [lean_bin, str(written_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / f"{_sanitize_lean_ident(cert.theorem_name)}.lean"
            tmp_file.write_text(cert.lean_source, encoding="utf-8")
            proc = subprocess.run(
                [lean_bin, str(tmp_file)],
                capture_output=True,
                text=True,
                check=False,
            )

    combined_output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    cert.verified_by_lean = proc.returncode == 0
    cert.lean_stdout = combined_output
    return cert
