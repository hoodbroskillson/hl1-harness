"""Phase 12 Workstream 4: Core Lean 4 Formalizations for Flagship k=3,409 & LP Weak Duality.

Provides two standalone, zero-Mathlib, `sorry`-free, `axiom`-free, `native_decide`-free
Core Lean 4 (`Init`-only) certificate exporters:

1. `export_large_tuple_witness_lean`:
   Chunked modular-witness admissibility formalization designed for large admissible
   tuples such as the flagship `k = 3,409`, diameter `30,634` tuple
   (`results/classical-bv-30634/tuple-3409.txt`) with all 479 primes `p <= 3,409`.
   Instead of a monolithic `decide` over a 3,409-element list, the tuple is partitioned
   into small chunks (`chunk_00`, `chunk_01`, ...), each verified with first-order `Nat`
   recursion, and glued into the full-tuple theorem via universally quantified inductive
   lemmas (`chunkAvoids_append`, `allWitnessesAvoid_append`, `strictlyInc_append`,
   `concatChunks_length`).

2. `export_lp_weak_duality_lean`:
   Universally quantified Core Lean 4 formalization of Linear Programming Weak Duality
   and the Farkas Primal-Infeasibility Certificate Theorem over arbitrary `List Int`
   vectors and `List (List Int)` matrices:
     - `dot_vecAdd_left`, `dot_vecScale_left`, `dot_matTVec_eq_dot_matVec`
     - `dot_le_of_nonneg_left`, `dot_le_of_nonneg_right`, `dot_nonneg_of_nonneg`
     - `lp_weak_duality`: `x >= 0`, `Ax <= b`, `y >= 0`, `A^T y >= c` => `c . x <= y . b`
     - `farkas_primal_infeasible`: `x >= 0`, `Ax <= b`, `y >= 0`, `A^T y >= 0`, `y . b < 0` => `False`
     - `harman_lp_dual_concrete_sanity`: concrete finite `decide` check on an integer
       Harman-packing LP dual instance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from hl1_harness.lean_export import (
    LeanCertificate,
    _find_avoided_residues,
    _format_lean_int_list,
    _format_lean_pair_list,
    _sanitize_lean_ident,
    verify_lean_certificate,
)
from hl1_harness.singular_series import is_admissible

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TUPLE_3409_PATH = REPO_ROOT / "results" / "classical-bv-30634" / "tuple-3409.txt"
DEFAULT_PHASE12_LEAN_DIR = REPO_ROOT / "results" / "phase12" / "lean_3409"
DEFAULT_PHASE13_LEAN_DIR = REPO_ROOT / "results" / "phase13" / "lean_h2_barrier"

# Default integer-scaled Harman-packing LP dual sanity instance:
#   Maximize c . x  subject to  A x <= b, x >= 0
#   Dual:    Minimize y . b  subject to  A^T y >= c, y >= 0
#   Primal x = [40, 60, 60] => A x = [100, 120, 160] = b, c . x = 8800
#   Dual   y = [20, 30, 20] => A^T y = [40, 50, 70] = c, y . b = 8800
DEFAULT_HARMAN_LP_A: tuple[tuple[int, ...], ...] = (
    (1, 1, 0),
    (0, 1, 1),
    (1, 0, 2),
)
DEFAULT_HARMAN_LP_B: tuple[int, ...] = (100, 120, 160)
DEFAULT_HARMAN_LP_C: tuple[int, ...] = (40, 50, 70)
DEFAULT_HARMAN_LP_X: tuple[int, ...] = (40, 60, 60)
DEFAULT_HARMAN_LP_Y: tuple[int, ...] = (20, 30, 20)


# ---------------------------------------------------------------------------
# 1. Flagship Large-Tuple Chunked Admissibility Formalization (k = 3,409)
# ---------------------------------------------------------------------------


def load_tuple_file(path: str | Path = DEFAULT_TUPLE_3409_PATH) -> list[int]:
    """Load a newline-delimited integer tuple from disk and validate strict monotonicity."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Tuple file not found: {p}")
    values = [int(line.strip()) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not values:
        raise ValueError(f"Tuple file {p} is empty.")
    if any(v < 0 for v in values):
        raise ValueError(f"Tuple file {p} contains negative offsets.")
    if any(values[i] >= values[i + 1] for i in range(len(values) - 1)):
        raise ValueError(f"Tuple file {p} is not strictly increasing.")
    return values


def _format_lean_nat_list_wrapped(values: Sequence[int], indent: str = "  ", per_line: int = 16) -> str:
    """Format a list of `Nat` literals cleanly across lines."""
    if not values:
        return "[]"
    if len(values) <= per_line:
        return "[" + ", ".join(str(v) for v in values) + "]"
    rows: list[str] = []
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        row = ", ".join(str(v) for v in chunk)
        if i + per_line < len(values):
            row += ","
        rows.append(f"{indent}{row}")
    return "[\n" + "\n".join(rows) + "\n]"


def _format_lean_pair_list_wrapped(
    pairs: Sequence[tuple[int, int]],
    indent: str = "  ",
    per_line: int = 10,
) -> str:
    """Format a list of `(Nat × Nat)` pairs cleanly across lines."""
    if not pairs:
        return "[]"
    if len(pairs) <= per_line:
        return _format_lean_pair_list(pairs)
    rows: list[str] = []
    for i in range(0, len(pairs), per_line):
        chunk = pairs[i : i + per_line]
        row = ", ".join(f"({p}, {r})" for p, r in chunk)
        if i + per_line < len(pairs):
            row += ","
        rows.append(f"{indent}{row}")
    return "[\n" + "\n".join(rows) + "\n]"


def export_large_tuple_witness_lean(
    h_tuple: Sequence[int] | None = None,
    *,
    tuple_path: str | Path | None = None,
    chunk_size: int = 54,
    theorem_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> LeanCertificate:
    """Emit a chunked, zero-Mathlib, `sorry`-free, `native_decide`-free Core Lean 4
    certificate proving admissibility, exact length, diameter, and strict monotonicity
    of a large tuple (default: flagship `k = 3,409`, diameter `30,634`).

    Each chunk is checked independently against all prime witnesses `p <= k` via
    first-order `Nat` recursion, and glued into the full tuple theorem using
    universally quantified inductive lemmas.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    if h_tuple is None:
        src_path = Path(tuple_path) if tuple_path is not None else DEFAULT_TUPLE_3409_PATH
        offsets = load_tuple_file(src_path)
    else:
        offsets = [int(h) for h in h_tuple]
        if not offsets:
            raise ValueError("Cannot export admissibility certificate for an empty tuple.")
        if any(h < 0 for h in offsets):
            raise ValueError("All tuple offsets must be non-negative for Nat encoding.")
        if any(offsets[i] >= offsets[i + 1] for i in range(len(offsets) - 1)):
            raise ValueError("Tuple offsets must be strictly increasing.")

    admissible, blocking = is_admissible(offsets)
    if not admissible:
        raise ValueError(
            f"Tuple of length {len(offsets)} is inadmissible; blocked by prime(s) {blocking}."
        )

    k = len(offsets)
    first_val = offsets[0]
    last_val = offsets[-1]
    diameter = last_val - first_val
    witnesses = _find_avoided_residues(offsets)
    num_primes = len(witnesses)

    chunks = [offsets[i : i + chunk_size] for i in range(0, k, chunk_size)]
    num_chunks = len(chunks)
    pad_width = max(2, len(str(num_chunks - 1)))

    tuple_def = f"tuple{k}"
    raw_name = theorem_name or f"admissible_k{k}_d{diameter}"
    thm_name = _sanitize_lean_ident(raw_name, fallback=f"admissible_k{k}")

    chunk_names = [f"chunk_{idx:0{pad_width}d}" for idx in range(num_chunks)]

    lines: list[str] = [
        "-- Auto-generated by hl1-harness (Phase 12: Flagship Large-Tuple Core Lean 4)",
        "-- Pure Core Lean 4 (`Init` only): zero Mathlib, zero sorry, zero axiom, zero native_decide.",
        f"-- Tuple size k = {k}, first = {first_val}, last = {last_val}, diameter = {diameter}",
        f"-- Partitioned into {num_chunks} chunks (max chunk size {chunk_size}) with {num_primes} prime witnesses (p <= {k}).",
        "",
        "namespace HL1",
        "",
        "-- First-order Nat modular avoidance check on a single chunk.",
        "def chunkAvoids (p r : Nat) : List Nat → Bool",
        "  | [] => true",
        "  | h :: hs =>",
        "    match h % p == r with",
        "    | true => false",
        "    | false => chunkAvoids p r hs",
        "",
        "-- Check all (p, r) witness pairs against a list of offsets.",
        "def allWitnessesAvoid (H : List Nat) : List (Nat × Nat) → Bool",
        "  | [] => true",
        "  | (p, r) :: ws =>",
        "    match chunkAvoids p r H with",
        "    | true => allWitnessesAvoid H ws",
        "    | false => false",
        "",
        "-- Check that every witness pair (p, r) satisfies 1 < p and r < p.",
        "def allWitnessesValid : List (Nat × Nat) → Bool",
        "  | [] => true",
        "  | (p, r) :: ws =>",
        "    match Nat.blt 1 p with",
        "    | false => false",
        "    | true =>",
        "      match Nat.blt r p with",
        "      | false => false",
        "      | true => allWitnessesValid ws",
        "",
        "-- Version-independent list flattening and length summation.",
        "def concatChunks : List (List Nat) → List Nat",
        "  | [] => []",
        "  | c :: cs => c ++ concatChunks cs",
        "",
        "def sumLengths : List (List Nat) → Nat",
        "  | [] => 0",
        "  | c :: cs => c.length + sumLengths cs",
        "",
        "def firstElem : List Nat → Nat",
        "  | [] => 0",
        "  | x :: _ => x",
        "",
        "def lastElem : List Nat → Nat",
        "  | [] => 0",
        "  | [x] => x",
        "  | _ :: xs => lastElem xs",
        "",
        "def strictlyInc : List Nat → Bool",
        "  | [] => true",
        "  | [_] => true",
        "  | a :: b :: rest =>",
        "    match Nat.blt a b with",
        "    | true => strictlyInc (b :: rest)",
        "    | false => false",
        "",
        "def boundaryLt : List Nat → List Nat → Bool",
        "  | [], _ => true",
        "  | _, [] => true",
        "  | x :: xs, y :: _ => Nat.blt (lastElem (x :: xs)) y",
        "",
        "-- ============================================================================",
        "-- Universal Inductive Gluing Lemmas (Init-only)",
        "-- ============================================================================",
        "",
        "theorem chunkAvoids_append (p r : Nat) (xs ys : List Nat)",
        "    (hx : chunkAvoids p r xs = true)",
        "    (hy : chunkAvoids p r ys = true) :",
        "    chunkAvoids p r (xs ++ ys) = true := by",
        "  induction xs with",
        "  | nil => exact hy",
        "  | cons h hs ih =>",
        "    change (match h % p == r with | true => false | false => chunkAvoids p r hs) = true at hx",
        "    change (match h % p == r with | true => false | false => chunkAvoids p r (hs ++ ys)) = true",
        "    cases hmod : (h % p == r) with",
        "    | false =>",
        "      rw [hmod] at hx",
        "      exact ih hx",
        "    | true =>",
        "      rw [hmod] at hx",
        "      cases hx",
        "",
        "theorem allWitnessesAvoid_nil (ws : List (Nat × Nat)) :",
        "    allWitnessesAvoid [] ws = true := by",
        "  induction ws with",
        "  | nil => rfl",
        "  | cons w ws' ih =>",
        "    cases w with",
        "    | mk p r => exact ih",
        "",
        "theorem allWitnessesAvoid_append (xs ys : List Nat) (ws : List (Nat × Nat))",
        "    (hx : allWitnessesAvoid xs ws = true)",
        "    (hy : allWitnessesAvoid ys ws = true) :",
        "    allWitnessesAvoid (xs ++ ys) ws = true := by",
        "  induction ws with",
        "  | nil => rfl",
        "  | cons w ws' ih =>",
        "    cases w with",
        "    | mk p r =>",
        "      change (match chunkAvoids p r xs with | true => allWitnessesAvoid xs ws' | false => false) = true at hx",
        "      change (match chunkAvoids p r ys with | true => allWitnessesAvoid ys ws' | false => false) = true at hy",
        "      change (match chunkAvoids p r (xs ++ ys) with | true => allWitnessesAvoid (xs ++ ys) ws' | false => false) = true",
        "      cases hxc : chunkAvoids p r xs with",
        "      | false =>",
        "        rw [hxc] at hx",
        "        cases hx",
        "      | true =>",
        "        rw [hxc] at hx",
        "        cases hyc : chunkAvoids p r ys with",
        "        | false =>",
        "          rw [hyc] at hy",
        "          cases hy",
        "        | true =>",
        "          rw [hyc] at hy",
        "          have happ : chunkAvoids p r (xs ++ ys) = true :=",
        "            chunkAvoids_append p r xs ys hxc hyc",
        "          rw [happ]",
        "          exact ih hx hy",
        "",
        "theorem allWitnessesAvoid_cons_chunk (c : List Nat) (cs : List (List Nat)) (ws : List (Nat × Nat))",
        "    (hc : allWitnessesAvoid c ws = true)",
        "    (hcs : allWitnessesAvoid (concatChunks cs) ws = true) :",
        "    allWitnessesAvoid (concatChunks (c :: cs)) ws = true :=",
        "  allWitnessesAvoid_append c (concatChunks cs) ws hc hcs",
        "",
        "theorem concatChunks_length (cs : List (List Nat)) :",
        "    (concatChunks cs).length = sumLengths cs := by",
        "  induction cs with",
        "  | nil => rfl",
        "  | cons c cs' ih =>",
        "    change (c ++ concatChunks cs').length = c.length + sumLengths cs'",
        "    rw [List.length_append, ih]",
        "",
        "theorem strictlyInc_append (xs ys : List Nat)",
        "    (hx : strictlyInc xs = true)",
        "    (hy : strictlyInc ys = true)",
        "    (hlink : boundaryLt xs ys = true) :",
        "    strictlyInc (xs ++ ys) = true := by",
        "  induction xs with",
        "  | nil => exact hy",
        "  | cons a xs' ih =>",
        "    cases xs' with",
        "    | nil =>",
        "      cases ys with",
        "      | nil => rfl",
        "      | cons b ys' =>",
        "        change (match Nat.blt a b with | true => strictlyInc (b :: ys') | false => false) = true",
        "        change Nat.blt a b = true at hlink",
        "        rw [hlink]",
        "        exact hy",
        "    | cons a' xs'' =>",
        "      change (match Nat.blt a a' with | true => strictlyInc (a' :: xs'') | false => false) = true at hx",
        "      change (match Nat.blt a a' with | true => strictlyInc ((a' :: xs'') ++ ys) | false => false) = true",
        "      cases hlt : Nat.blt a a' with",
        "      | false =>",
        "        rw [hlt] at hx",
        "        cases hx",
        "      | true =>",
        "        rw [hlt] at hx",
        "        exact ih hx (by cases ys <;> exact hlink)",
        "",
        "theorem strictlyInc_cons_chunk (c : List Nat) (cs : List (List Nat))",
        "    (hc : strictlyInc c = true)",
        "    (hcs : strictlyInc (concatChunks cs) = true)",
        "    (hlink : boundaryLt c (concatChunks cs) = true) :",
        "    strictlyInc (concatChunks (c :: cs)) = true :=",
        "  strictlyInc_append c (concatChunks cs) hc hcs hlink",
        "",
        "-- ============================================================================",
        f"-- Chunked Tuple Definitions (k = {k}, diameter = {diameter})",
        "-- ============================================================================",
        "",
    ]

    for cname, chunk in zip(chunk_names, chunks):
        lines.append(f"def {cname} : List Nat := {_format_lean_nat_list_wrapped(chunk)}")
        lines.append("")

    lines.extend(
        [
            "def allChunks : List (List Nat) := [",
            "  " + ", ".join(chunk_names),
            "]",
            "",
            f"def {tuple_def} : List Nat := concatChunks allChunks",
            "",
            f"-- Explicit avoided residue witnesses (p, r_p) for all {num_primes} primes p <= {k}.",
            f"def avoided_witnesses : List (Nat × Nat) := {_format_lean_pair_list_wrapped(witnesses)}",
            "",
            "set_option maxRecDepth 2000000",
            "set_option maxHeartbeats 8000000",
            "",
            "-- ============================================================================",
            "-- Structural Theorems: Length, Endpoints, Diameter, Strict Monotonicity",
            "-- ============================================================================",
            "",
            f"theorem {tuple_def}_length : {tuple_def}.length = {k} := by",
            f"  rw [{tuple_def}, concatChunks_length]",
            "  decide",
            "",
            f"theorem {tuple_def}_first : firstElem {tuple_def} = {first_val} := rfl",
            "",
            f"theorem {tuple_def}_last : lastElem {tuple_def} = {last_val} := by",
            "  decide",
            "",
            f"theorem {tuple_def}_diameter : lastElem {tuple_def} - firstElem {tuple_def} = {diameter} := by",
            f"  rw [{tuple_def}_last, {tuple_def}_first]",
            "",
        ]
    )

    for cname in chunk_names:
        lines.append(f"theorem {cname}_strictly_inc : strictlyInc {cname} = true := by decide")
    lines.append("")

    lines.append(f"theorem {tuple_def}_strictly_increasing : strictlyInc {tuple_def} = true := by")
    lines.append(f"  rw [{tuple_def}, allChunks]")
    for idx, cname in enumerate(chunk_names):
        if idx < num_chunks - 1:
            lines.append(
                f"  refine strictlyInc_cons_chunk {cname} _ {cname}_strictly_inc ?_ (by decide)"
            )
        else:
            lines.append(
                f"  refine strictlyInc_cons_chunk {cname} [] {cname}_strictly_inc rfl (by decide)"
            )
    lines.append("")

    lines.extend(
        [
            "-- ============================================================================",
            f"-- Witness Validity & Per-Chunk Modular Avoidance ({num_chunks} chunks x {num_primes} primes)",
            "-- ============================================================================",
            "",
            "theorem avoided_witnesses_valid : allWitnessesValid avoided_witnesses = true := by",
            "  decide",
            "",
            f"theorem avoided_witnesses_length : avoided_witnesses.length = {num_primes} := by",
            "  decide",
            "",
        ]
    )

    for cname in chunk_names:
        lines.append(
            f"theorem {cname}_avoids : allWitnessesAvoid {cname} avoided_witnesses = true := by decide"
        )
    lines.append("")

    lines.append(
        f"theorem {tuple_def}_avoids_all_witnesses : allWitnessesAvoid {tuple_def} avoided_witnesses = true := by"
    )
    lines.append(f"  rw [{tuple_def}, allChunks]")
    for idx, cname in enumerate(chunk_names):
        if idx < num_chunks - 1:
            lines.append(
                f"  refine allWitnessesAvoid_cons_chunk {cname} _ avoided_witnesses {cname}_avoids ?_"
            )
        else:
            lines.append(
                f"  refine allWitnessesAvoid_cons_chunk {cname} [] avoided_witnesses {cname}_avoids ?_"
            )
    lines.append("  exact allWitnessesAvoid_nil avoided_witnesses")
    lines.append("")

    lines.extend(
        [
            "-- ============================================================================",
            "-- Master Admissibility Certificate Theorem",
            "-- ============================================================================",
            "",
            f"theorem {thm_name} :",
            f"    {tuple_def}.length = {k} ∧",
            f"    firstElem {tuple_def} = {first_val} ∧",
            f"    lastElem {tuple_def} = {last_val} ∧",
            f"    lastElem {tuple_def} - firstElem {tuple_def} = {diameter} ∧",
            f"    strictlyInc {tuple_def} = true ∧",
            "    allWitnessesValid avoided_witnesses = true ∧",
            f"    avoided_witnesses.length = {num_primes} ∧",
            f"    allWitnessesAvoid {tuple_def} avoided_witnesses = true :=",
            f"  ⟨{tuple_def}_length, {tuple_def}_first, {tuple_def}_last, {tuple_def}_diameter,",
            f"   {tuple_def}_strictly_increasing, avoided_witnesses_valid, avoided_witnesses_length,",
            f"   {tuple_def}_avoids_all_witnesses⟩",
            "",
            "end HL1",
            "",
        ]
    )

    meta: dict[str, Any] = {
        "k": k,
        "first": first_val,
        "last": last_val,
        "diameter": diameter,
        "num_primes": num_primes,
        "max_prime": witnesses[-1][0] if witnesses else 0,
        "num_chunks": num_chunks,
        "chunk_size": chunk_size,
        "avoided_residues": [{"p": p, "r": r} for p, r in witnesses],
        "theorems": [
            "chunkAvoids_append",
            "allWitnessesAvoid_nil",
            "allWitnessesAvoid_append",
            "allWitnessesAvoid_cons_chunk",
            "concatChunks_length",
            "strictlyInc_append",
            "strictlyInc_cons_chunk",
            f"{tuple_def}_length",
            f"{tuple_def}_first",
            f"{tuple_def}_last",
            f"{tuple_def}_diameter",
            f"{tuple_def}_strictly_increasing",
            "avoided_witnesses_valid",
            "avoided_witnesses_length",
            f"{tuple_def}_avoids_all_witnesses",
            thm_name,
        ],
    }
    if metadata:
        meta.update(metadata)

    return LeanCertificate(
        certificate_type="large_admissible_tuple",
        theorem_name=thm_name,
        lean_source="\n".join(lines),
        metadata=meta,
        verified_by_lean=None,
        lean_stdout="",
    )


# ---------------------------------------------------------------------------
# 2. Core Lean 4 LP Weak Duality & Farkas Infeasibility Certificate
# ---------------------------------------------------------------------------


def _validate_lp_sample(
    A: Sequence[Sequence[int]],
    b: Sequence[int],
    c: Sequence[int],
    x: Sequence[int],
    y: Sequence[int],
) -> tuple[list[list[int]], list[int], list[int], list[int], list[int], int, int]:
    """Validate a concrete integer LP primal-dual witness pair (A, b, c, x, y)."""
    mat_A = [[int(v) for v in row] for row in A]
    vec_b = [int(v) for v in b]
    vec_c = [int(v) for v in c]
    vec_x = [int(v) for v in x]
    vec_y = [int(v) for v in y]

    if not mat_A or not mat_A[0]:
        raise ValueError("Matrix A must be non-empty.")
    m = len(mat_A)
    n = len(mat_A[0])
    if any(len(row) != n for row in mat_A):
        raise ValueError("All rows of matrix A must have equal length.")
    if len(vec_b) != m or len(vec_y) != m:
        raise ValueError(f"Vectors b (len {len(vec_b)}) and y (len {len(vec_y)}) must have length {m}.")
    if len(vec_c) != n or len(vec_x) != n:
        raise ValueError(f"Vectors c (len {len(vec_c)}) and x (len {len(vec_x)}) must have length {n}.")
    if any(v < 0 for v in vec_x):
        raise ValueError("Primal vector x must be non-negative.")
    if any(v < 0 for v in vec_y):
        raise ValueError("Dual vector y must be non-negative.")

    ax = [sum(row[j] * vec_x[j] for j in range(n)) for row in mat_A]
    if any(ax[i] > vec_b[i] for i in range(m)):
        raise ValueError(f"Primal infeasibility: A x = {ax} violates <= b = {vec_b}.")

    aty = [sum(mat_A[i][j] * vec_y[i] for i in range(m)) for j in range(n)]
    if any(vec_c[j] > aty[j] for j in range(n)):
        raise ValueError(f"Dual infeasibility: c = {vec_c} violates <= A^T y = {aty}.")

    primal_obj = sum(vec_c[j] * vec_x[j] for j in range(n))
    dual_obj = sum(vec_y[i] * vec_b[i] for i in range(m))
    if primal_obj > dual_obj:
        raise ValueError(f"Weak duality violated: c . x = {primal_obj} > y . b = {dual_obj}.")

    return mat_A, vec_b, vec_c, vec_x, vec_y, primal_obj, dual_obj


def _format_lean_int_matrix(mat: Sequence[Sequence[int]]) -> str:
    rows = ", ".join(_format_lean_int_list(row) for row in mat)
    return f"[{rows}]"


def export_lp_weak_duality_lean(
    *,
    sample_A: Sequence[Sequence[int]] | None = None,
    sample_b: Sequence[int] | None = None,
    sample_c: Sequence[int] | None = None,
    sample_x: Sequence[int] | None = None,
    sample_y: Sequence[int] | None = None,
    theorem_name: str = "lp_weak_duality",
    metadata: dict[str, Any] | None = None,
) -> LeanCertificate:
    """Emit a zero-Mathlib, `sorry`-free, `axiom`-free, `native_decide`-free Core Lean 4
    formalization of LP Weak Duality and the Farkas Primal-Infeasibility Theorem over
    arbitrary `List Int` vectors and `List (List Int)` matrices, plus a concrete
    finite `decide` check on an integer Harman-packing LP dual instance.
    """
    mat_A, vec_b, vec_c, vec_x, vec_y, primal_obj, dual_obj = _validate_lp_sample(
        DEFAULT_HARMAN_LP_A if sample_A is None else sample_A,
        DEFAULT_HARMAN_LP_B if sample_b is None else sample_b,
        DEFAULT_HARMAN_LP_C if sample_c is None else sample_c,
        DEFAULT_HARMAN_LP_X if sample_x is None else sample_x,
        DEFAULT_HARMAN_LP_Y if sample_y is None else sample_y,
    )
    primary_thm = _sanitize_lean_ident(theorem_name, fallback="lp_weak_duality")

    lines: list[str] = [
        "-- Auto-generated by hl1-harness (Phase 12: Core Lean 4 LP Weak Duality & Farkas Certificate)",
        "-- Pure Core Lean 4 (`Init` only): zero Mathlib, zero sorry, zero axiom, zero native_decide.",
        "-- Universally quantified structural induction proofs over arbitrary `List Int` vectors",
        "-- and `List (List Int)` matrices, plus a concrete integer Harman-packing LP dual check.",
        "",
        "namespace HL1",
        "",
        "-- ============================================================================",
        "-- Core Vector & Matrix Definitions over `List Int`",
        "-- ============================================================================",
        "",
        "def dot : List Int → List Int → Int",
        "  | [], _ => 0",
        "  | _, [] => 0",
        "  | x :: xs, y :: ys => x * y + dot xs ys",
        "",
        "def vecScale (s : Int) : List Int → List Int",
        "  | [] => []",
        "  | x :: xs => (s * x) :: vecScale s xs",
        "",
        "def vecAdd : List Int → List Int → List Int",
        "  | [], ys => ys",
        "  | xs, [] => xs",
        "  | x :: xs, y :: ys => (x + y) :: vecAdd xs ys",
        "",
        "-- Matrix-vector product A x (where A is stored row-by-row).",
        "def matVec : List (List Int) → List Int → List Int",
        "  | [], _ => []",
        "  | row :: rows, x => dot row x :: matVec rows x",
        "",
        "-- Transpose-matrix-vector product A^T y = sum_i y_i * row_i.",
        "def matTVec : List (List Int) → List Int → List Int",
        "  | [], _ => []",
        "  | _, [] => []",
        "  | row :: rows, yi :: ys => vecAdd (vecScale yi row) (matTVec rows ys)",
        "",
        "-- Pointwise non-negativity predicate on `List Int`.",
        "def AllNonneg : List Int → Prop",
        "  | [] => True",
        "  | x :: xs => 0 ≤ x ∧ AllNonneg xs",
        "",
        "-- Pointwise vector inequality (u <= v) requiring equal lengths.",
        "def VecLe : List Int → List Int → Prop",
        "  | [], [] => True",
        "  | u :: us, v :: vs => u ≤ v ∧ VecLe us vs",
        "  | _, _ => False",
        "",
        "-- ============================================================================",
        "-- Elementary Integer Order Helpers (Init-only)",
        "-- ============================================================================",
        "",
        "theorem int_mul_le_mul_of_nonneg_left {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :",
        "    c * a ≤ c * b := by",
        "  have hdiff : 0 ≤ b - a := by omega",
        "  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff",
        "  rw [Int.mul_sub] at hprod",
        "  omega",
        "",
        "theorem int_mul_le_mul_of_nonneg_right {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :",
        "    a * c ≤ b * c := by",
        "  have hdiff : 0 ≤ b - a := by omega",
        "  have hprod : 0 ≤ (b - a) * c := Int.mul_nonneg hdiff hc",
        "  rw [Int.sub_mul] at hprod",
        "  omega",
        "",
        "-- ============================================================================",
        "-- Bilinearity & Adjoint Identity: (A^T y) . x = y . (A x)",
        "-- ============================================================================",
        "",
        "theorem dot_vecAdd_left (u v x : List Int) :",
        "    dot (vecAdd u v) x = dot u x + dot v x := by",
        "  induction u generalizing v x with",
        "  | nil =>",
        "    have h1 : vecAdd [] v = v := rfl",
        "    have h2 : dot [] x = 0 := rfl",
        "    rw [h1, h2]",
        "    omega",
        "  | cons a us ih =>",
        "    cases v with",
        "    | nil =>",
        "      have h1 : vecAdd (a :: us) [] = a :: us := rfl",
        "      have h2 : dot [] x = 0 := rfl",
        "      rw [h1, h2]",
        "      omega",
        "    | cons b vs =>",
        "      cases x with",
        "      | nil =>",
        "        have h1 : dot (vecAdd (a :: us) (b :: vs)) [] = 0 := by",
        "          change dot ((a + b) :: vecAdd us vs) [] = 0",
        "          rfl",
        "        have h2 : dot (a :: us) [] = 0 := rfl",
        "        have h3 : dot (b :: vs) [] = 0 := rfl",
        "        rw [h1, h2, h3]",
        "        omega",
        "      | cons c xs =>",
        "        have h1 : dot (vecAdd (a :: us) (b :: vs)) (c :: xs) =",
        "            (a + b) * c + dot (vecAdd us vs) xs := rfl",
        "        have h2 : dot (a :: us) (c :: xs) = a * c + dot us xs := rfl",
        "        have h3 : dot (b :: vs) (c :: xs) = b * c + dot vs xs := rfl",
        "        have h_ih := ih vs xs",
        "        rw [h1, h2, h3, Int.add_mul, h_ih]",
        "        omega",
        "",
        "theorem dot_vecScale_left (s : Int) (u x : List Int) :",
        "    dot (vecScale s u) x = s * dot u x := by",
        "  induction u generalizing x with",
        "  | nil =>",
        "    have h1 : dot (vecScale s []) x = 0 := rfl",
        "    have h2 : dot [] x = 0 := rfl",
        "    rw [h1, h2, Int.mul_zero]",
        "  | cons a us ih =>",
        "    cases x with",
        "    | nil =>",
        "      have h1 : dot (vecScale s (a :: us)) [] = 0 := rfl",
        "      have h2 : dot (a :: us) [] = 0 := rfl",
        "      rw [h1, h2, Int.mul_zero]",
        "    | cons c xs =>",
        "      have h1 : dot (vecScale s (a :: us)) (c :: xs) =",
        "          (s * a) * c + dot (vecScale s us) xs := rfl",
        "      have h2 : dot (a :: us) (c :: xs) = a * c + dot us xs := rfl",
        "      have h_ih := ih xs",
        "      rw [h1, h2, h_ih, Int.mul_add, Int.mul_assoc]",
        "",
        "theorem dot_matTVec_eq_dot_matVec (A : List (List Int)) (y x : List Int) :",
        "    dot (matTVec A y) x = dot y (matVec A x) := by",
        "  induction A generalizing y with",
        "  | nil =>",
        "    have h1 : matTVec [] y = [] := rfl",
        "    have h2 : matVec [] x = [] := rfl",
        "    have h3 : dot [] x = 0 := rfl",
        "    have h4 : dot y [] = 0 := by cases y <;> rfl",
        "    rw [h1, h2, h3, h4]",
        "  | cons row rows ih =>",
        "    cases y with",
        "    | nil =>",
        "      have h1 : matTVec (row :: rows) [] = [] := rfl",
        "      have h2 : dot [] x = 0 := rfl",
        "      have h3 : dot [] (matVec (row :: rows) x) = 0 := rfl",
        "      rw [h1, h2, h3]",
        "    | cons yi ys =>",
        "      have h1 : matTVec (row :: rows) (yi :: ys) =",
        "          vecAdd (vecScale yi row) (matTVec rows ys) := rfl",
        "      have h2 : dot (yi :: ys) (matVec (row :: rows) x) =",
        "          yi * dot row x + dot ys (matVec rows x) := rfl",
        "      rw [h1, h2, dot_vecAdd_left, dot_vecScale_left, ih ys]",
        "",
        "-- ============================================================================",
        "-- Monotonicity of Inner Product under Non-Negative Weights",
        "-- ============================================================================",
        "",
        "theorem dot_le_of_nonneg_left (xs us vs : List Int)",
        "    (hx : AllNonneg xs)",
        "    (hle : VecLe us vs) :",
        "    dot xs us ≤ dot xs vs := by",
        "  induction us generalizing xs vs with",
        "  | nil =>",
        "    cases vs with",
        "    | nil => omega",
        "    | cons v vs' => exact False.elim hle",
        "  | cons u us' ih =>",
        "    cases vs with",
        "    | nil => exact False.elim hle",
        "    | cons v vs' =>",
        "      cases xs with",
        "      | nil =>",
        "        have h1 : dot [] (u :: us') = 0 := rfl",
        "        have h2 : dot [] (v :: vs') = 0 := rfl",
        "        omega",
        "      | cons x xs' =>",
        "        have h1 : dot (x :: xs') (u :: us') = x * u + dot xs' us' := rfl",
        "        have h2 : dot (x :: xs') (v :: vs') = x * v + dot xs' vs' := rfl",
        "        have hmul : x * u ≤ x * v := int_mul_le_mul_of_nonneg_left hle.1 hx.1",
        "        have hrest : dot xs' us' ≤ dot xs' vs' := ih xs' vs' hx.2 hle.2",
        "        omega",
        "",
        "theorem dot_le_of_nonneg_right (us vs ys : List Int)",
        "    (hy : AllNonneg ys)",
        "    (hle : VecLe us vs) :",
        "    dot us ys ≤ dot vs ys := by",
        "  induction us generalizing vs ys with",
        "  | nil =>",
        "    cases vs with",
        "    | nil =>",
        "      have h1 : dot [] ys = 0 := rfl",
        "      omega",
        "    | cons v vs' => exact False.elim hle",
        "  | cons u us' ih =>",
        "    cases vs with",
        "    | nil => exact False.elim hle",
        "    | cons v vs' =>",
        "      cases ys with",
        "      | nil =>",
        "        have h1 : dot (u :: us') [] = 0 := rfl",
        "        have h2 : dot (v :: vs') [] = 0 := rfl",
        "        omega",
        "      | cons y ys' =>",
        "        have h1 : dot (u :: us') (y :: ys') = u * y + dot us' ys' := rfl",
        "        have h2 : dot (v :: vs') (y :: ys') = v * y + dot vs' ys' := rfl",
        "        have hmul : u * y ≤ v * y := int_mul_le_mul_of_nonneg_right hle.1 hy.1",
        "        have hrest : dot us' ys' ≤ dot vs' ys' := ih vs' ys' hy.2 hle.2",
        "        omega",
        "",
        "theorem dot_nonneg_of_nonneg (us vs : List Int)",
        "    (hu : AllNonneg us)",
        "    (hv : AllNonneg vs) :",
        "    0 ≤ dot us vs := by",
        "  induction us generalizing vs with",
        "  | nil =>",
        "    have h0 : dot [] vs = 0 := rfl",
        "    omega",
        "  | cons u us' ih =>",
        "    cases vs with",
        "    | nil =>",
        "      have h0 : dot (u :: us') [] = 0 := rfl",
        "      omega",
        "    | cons v vs' =>",
        "      have h1 : dot (u :: us') (v :: vs') = u * v + dot us' vs' := rfl",
        "      have hmul : 0 ≤ u * v := Int.mul_nonneg hu.1 hv.1",
        "      have hrest : 0 ≤ dot us' vs' := ih vs' hu.2 hv.2",
        "      omega",
        "",
        "-- ============================================================================",
        "-- Main Universal Theorems: LP Weak Duality & Farkas Infeasibility Certificate",
        "-- ============================================================================",
        "",
        f"theorem {primary_thm}",
        "    (A : List (List Int)) (b c x y : List Int)",
        "    (hx_nonneg : AllNonneg x)",
        "    (h_primal : VecLe (matVec A x) b)",
        "    (hy_nonneg : AllNonneg y)",
        "    (h_dual : VecLe c (matTVec A y)) :",
        "    dot c x ≤ dot y b := by",
        "  have h1 : dot c x ≤ dot (matTVec A y) x :=",
        "    dot_le_of_nonneg_right c (matTVec A y) x hx_nonneg h_dual",
        "  have h2 : dot (matTVec A y) x = dot y (matVec A x) :=",
        "    dot_matTVec_eq_dot_matVec A y x",
        "  have h3 : dot y (matVec A x) ≤ dot y b :=",
        "    dot_le_of_nonneg_left y (matVec A x) b hy_nonneg h_primal",
        "  omega",
        "",
        "theorem farkas_primal_infeasible",
        "    (A : List (List Int)) (b x y : List Int)",
        "    (hx_nonneg : AllNonneg x)",
        "    (h_primal : VecLe (matVec A x) b)",
        "    (hy_nonneg : AllNonneg y)",
        "    (h_dual_nonneg : AllNonneg (matTVec A y))",
        "    (h_neg_rhs : dot y b < 0) :",
        "    False := by",
        "  have h1 : 0 ≤ dot (matTVec A y) x :=",
        "    dot_nonneg_of_nonneg (matTVec A y) x h_dual_nonneg hx_nonneg",
        "  have h2 : dot (matTVec A y) x = dot y (matVec A x) :=",
        "    dot_matTVec_eq_dot_matVec A y x",
        "  have h3 : dot y (matVec A x) ≤ dot y b :=",
        "    dot_le_of_nonneg_left y (matVec A x) b hy_nonneg h_primal",
        "  omega",
        "",
        "-- ============================================================================",
        "-- Concrete Finite `decide` Sanity Check (Integer Harman-Packing LP Dual)",
        "-- ============================================================================",
        "",
        "def allNonnegB : List Int → Bool",
        "  | [] => true",
        "  | x :: xs => decide (0 ≤ x) && allNonnegB xs",
        "",
        "def vecLeB : List Int → List Int → Bool",
        "  | [], [] => true",
        "  | u :: us, v :: vs => decide (u ≤ v) && vecLeB us vs",
        "  | _, _ => false",
        "",
        f"def sample_A : List (List Int) := {_format_lean_int_matrix(mat_A)}",
        f"def sample_b : List Int := {_format_lean_int_list(vec_b)}",
        f"def sample_c : List Int := {_format_lean_int_list(vec_c)}",
        f"def sample_x : List Int := {_format_lean_int_list(vec_x)}",
        f"def sample_y : List Int := {_format_lean_int_list(vec_y)}",
        "",
        "theorem harman_lp_dual_concrete_sanity :",
        "    allNonnegB sample_x = true ∧",
        "    allNonnegB sample_y = true ∧",
        "    vecLeB (matVec sample_A sample_x) sample_b = true ∧",
        "    vecLeB sample_c (matTVec sample_A sample_y) = true ∧",
        f"    dot sample_c sample_x = {primal_obj} ∧",
        f"    dot sample_y sample_b = {dual_obj} ∧",
        "    dot sample_c sample_x ≤ dot sample_y sample_b := by",
        "  decide",
        "",
        "end HL1",
        "",
    ]

    meta: dict[str, Any] = {
        "theorems": [
            "int_mul_le_mul_of_nonneg_left",
            "int_mul_le_mul_of_nonneg_right",
            "dot_vecAdd_left",
            "dot_vecScale_left",
            "dot_matTVec_eq_dot_matVec",
            "dot_le_of_nonneg_left",
            "dot_le_of_nonneg_right",
            "dot_nonneg_of_nonneg",
            primary_thm,
            "farkas_primal_infeasible",
            "harman_lp_dual_concrete_sanity",
        ],
        "universal_inductive_proofs": [
            "dot_vecAdd_left",
            "dot_vecScale_left",
            "dot_matTVec_eq_dot_matVec",
            "dot_le_of_nonneg_left",
            "dot_le_of_nonneg_right",
            "dot_nonneg_of_nonneg",
            primary_thm,
            "farkas_primal_infeasible",
        ],
        "sample_A": mat_A,
        "sample_b": vec_b,
        "sample_c": vec_c,
        "sample_x": vec_x,
        "sample_y": vec_y,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
    }
    if metadata:
        meta.update(metadata)

    return LeanCertificate(
        certificate_type="lp_weak_duality",
        theorem_name=primary_thm,
        lean_source="\n".join(lines),
        metadata=meta,
        verified_by_lean=None,
        lean_stdout="",
    )


def generate_phase12_lean_certificates(
    output_dir: str | Path = DEFAULT_PHASE12_LEAN_DIR,
    *,
    tuple_path: str | Path = DEFAULT_TUPLE_3409_PATH,
    chunk_size: int = 54,
    verify: bool = True,
) -> dict[str, LeanCertificate]:
    """Generate and write both Phase 12 Core Lean 4 certificates to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tuple_cert = export_large_tuple_witness_lean(
        tuple_path=tuple_path,
        chunk_size=chunk_size,
    )
    lp_cert = export_lp_weak_duality_lean()

    tuple_path_out = out / f"{tuple_cert.theorem_name}.lean"
    lp_path_out = out / "lp_dual_certificate.lean"

    if verify:
        verify_lean_certificate(tuple_cert, output_path=tuple_path_out)
        verify_lean_certificate(lp_cert, output_path=lp_path_out)
    else:
        tuple_path_out.write_text(tuple_cert.lean_source, encoding="utf-8")
        lp_path_out.write_text(lp_cert.lean_source, encoding="utf-8")

    return {
        "admissible_k3409_d30634": tuple_cert,
        "lp_dual_certificate": lp_cert,
    }


# ---------------------------------------------------------------------------
# 3. Phase 13: Core Lean 4 Long-Pair Indicator Lemma & 20,232 Barrier
# ---------------------------------------------------------------------------


def export_long_pair_and_barrier_lean(
    *,
    theorem_name: str = "long_pair_indicator_bound",
    metadata: dict[str, Any] | None = None,
) -> LeanCertificate:
    """Emit a zero-Mathlib, `sorry`-free, `axiom`-free, `native_decide`-free Core Lean 4
    (`Init`-only) formalization of:

    1. `long_pair_indicator_bound`: universally quantified structural induction over
       arbitrary `ps : List Nat` and `D : Nat` proving that if `NoCloseTriple D ps`
       holds, then `ps.length - 2 <= countLongPairs ps D`.
    2. `standard_simplex_barrier_20232` and `h2_10k_block_chaining_barrier`: exact
       integer arithmetic proofs of the 20,232 standard-simplex barrier and the
       10,000 block-chaining barrier.
    """
    primary_thm = _sanitize_lean_ident(theorem_name, fallback="long_pair_indicator_bound")

    lines: list[str] = [
        "-- Auto-generated by hl1-harness (Phase 13: Long-Pair Indicator Lemma & H_2 Barrier)",
        "-- Pure Core Lean 4 (`Init` only): zero Mathlib, zero sorry, zero axiom, zero native_decide.",
        "-- Universally quantified structural induction over arbitrary `ps : List Nat` and `D : Nat`,",
        "-- plus exact integer barrier arithmetic theorems for the 20,232 and 10,000 H_2 barriers.",
        "",
        "namespace HL1",
        "",
        "-- ============================================================================",
        "-- Long-Pair Counting & No-Close-Triple Definitions",
        "-- ============================================================================",
        "",
        "-- Count elements y in ys satisfying y > x + D.",
        "def countLongPairsWith (x : Nat) : List Nat → Nat → Nat",
        "  | [], _ => 0",
        "  | y :: ys, D => (if y > x + D then 1 else 0) + countLongPairsWith x ys D",
        "",
        "-- Count all ordered pairs (p_i, p_j) with i < j in ps satisfying p_j > p_i + D.",
        "def countLongPairs : List Nat → Nat → Nat",
        "  | [], _ => 0",
        "  | x :: xs, D => countLongPairsWith x xs D + countLongPairs xs D",
        "",
        "-- No 3 consecutive elements fit inside an interval of diameter D:",
        "-- every triple a :: b :: c :: rest satisfies c > a + D recursively.",
        "def NoCloseTriple (D : Nat) : List Nat → Prop",
        "  | [] => True",
        "  | [_] => True",
        "  | [_, _] => True",
        "  | a :: b :: c :: rest => c > a + D ∧ NoCloseTriple D (b :: c :: rest)",
        "",
        "-- ============================================================================",
        "-- Universal Inductive Proof: Long-Pair Indicator Bound",
        "-- ============================================================================",
        "",
        "theorem countLongPairsWith_ge_one_of_second",
        "    (a b c : Nat) (rest : List Nat) (D : Nat)",
        "    (hc : c > a + D) :",
        "    1 ≤ countLongPairsWith a (b :: c :: rest) D := by",
        "  have hdef : countLongPairsWith a (b :: c :: rest) D =",
        "      (if b > a + D then 1 else 0) +",
        "      ((if c > a + D then 1 else 0) + countLongPairsWith a rest D) := rfl",
        "  rw [hdef, if_pos hc]",
        "  omega",
        "",
        f"theorem {primary_thm} (D : Nat) (ps : List Nat) :",
        "    NoCloseTriple D ps → ps.length - 2 ≤ countLongPairs ps D := by",
        "  induction ps with",
        "  | nil =>",
        "    intro _",
        "    have h0 : ([] : List Nat).length = 0 := rfl",
        "    omega",
        "  | cons a xs ih =>",
        "    intro h",
        "    cases xs with",
        "    | nil =>",
        "      have h1 : ([a] : List Nat).length = 1 := rfl",
        "      omega",
        "    | cons b xs' =>",
        "      cases xs' with",
        "      | nil =>",
        "        have h2 : ([a, b] : List Nat).length = 2 := rfl",
        "        omega",
        "      | cons c rest =>",
        "        have h' : c > a + D ∧ NoCloseTriple D (b :: c :: rest) := h",
        "        have h_ih : (b :: c :: rest).length - 2 ≤ countLongPairs (b :: c :: rest) D :=",
        "          ih h'.2",
        "        have h_step : 1 ≤ countLongPairsWith a (b :: c :: rest) D :=",
        "          countLongPairsWith_ge_one_of_second a b c rest D h'.1",
        "        have h_def : countLongPairs (a :: b :: c :: rest) D =",
        "            countLongPairsWith a (b :: c :: rest) D + countLongPairs (b :: c :: rest) D := rfl",
        "        have h_len1 : (a :: b :: c :: rest).length = (b :: c :: rest).length + 1 := rfl",
        "        have h_len2 : (b :: c :: rest).length = (c :: rest).length + 1 := rfl",
        "        have h_len3 : (c :: rest).length = rest.length + 1 := rfl",
        "        omega",
        "",
        "-- ============================================================================",
        "-- Exact Integer H_2 Barrier Arithmetic Theorems",
        "-- ============================================================================",
        "",
        "theorem standard_simplex_barrier_20232 :",
        "    6 * 340 + 2 * 341 + 250 = 2972 ∧",
        "    6 * 2322 + 2 * 2328 + 1644 = 20232 ∧",
        "    20232 > 19844 := by",
        "  decide",
        "",
        "theorem h2_10k_block_chaining_barrier :",
        "    4 * 341 + 105 = 1469 ∧",
        "    4 * 2322 + 600 = 9888 ∧",
        "    9888 ≤ 10000 ∧",
        "    5 * 2322 = 11610 ∧",
        "    11610 > 10000 ∧",
        "    1469 < 2972 := by",
        "  decide",
        "",
        "theorem long_pair_concrete_sanity :",
        "    countLongPairs [0, 6, 12, 18, 24] 10 = 6 ∧",
        "    [0, 6, 12, 18, 24].length - 2 ≤ countLongPairs [0, 6, 12, 18, 24] 10 := by",
        "  decide",
        "",
        "end HL1",
        "",
    ]

    meta: dict[str, Any] = {
        "theorems": [
            "countLongPairsWith_ge_one_of_second",
            primary_thm,
            "standard_simplex_barrier_20232",
            "h2_10k_block_chaining_barrier",
            "long_pair_concrete_sanity",
        ],
        "universal_inductive_proofs": [
            "countLongPairsWith_ge_one_of_second",
            primary_thm,
        ],
        "barrier_20232": {
            "k_total": 2972,
            "diameter_total": 20232,
            "target_threshold": 19844,
        },
        "barrier_10k": {
            "four_block_plus_tail_k": 1469,
            "four_block_plus_tail_diameter": 9888,
            "five_block_diameter": 11610,
            "target_diameter": 10000,
        },
    }
    if metadata:
        meta.update(metadata)

    return LeanCertificate(
        certificate_type="long_pair_barrier",
        theorem_name=primary_thm,
        lean_source="\n".join(lines),
        metadata=meta,
        verified_by_lean=None,
        lean_stdout="",
    )


def generate_phase13_lean_long_pair(
    output_dir: str | Path = DEFAULT_PHASE13_LEAN_DIR,
    *,
    verify: bool = True,
) -> LeanCertificate:
    """Generate and write the Phase 13 Long-Pair Indicator & H_2 Barrier Core Lean 4 certificate."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cert = export_long_pair_and_barrier_lean()
    out_path = out / "long_pair_lemma.lean"

    if verify:
        verify_lean_certificate(cert, output_path=out_path)
    else:
        out_path.write_text(cert.lean_source, encoding="utf-8")

    return cert
