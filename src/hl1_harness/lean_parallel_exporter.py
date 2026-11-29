"""Parallel Lean 4 Verification Runner & Sharded / Balanced-Tree Chunk Exporter.

Provides two Core Lean 4 (`Init`-only) productivity accelerators for large
admissible k-tuple certificates and multi-file CI verification:

1. `export_sharded_admissible_tuple_lean`:
   Partitions any admissible k-tuple into disjoint, contiguous, standalone
   Core Lean 4 shard files (`<prefix>_00.lean`, ..., `<prefix>_N.lean`) that
   can each be typechecked independently in parallel across CPU cores.
   Shards larger than the balanced-tree leaf threshold automatically use a
   balanced binary split glued with universally quantified `Init`-only
   inductive lemmas (`allWitnessesAvoid_append`, `strictlyInc_append`).
   Returns a lightweight `ShardManifest` with SHA-256 hashes, prime coverage
   verification across all primes `p <= k`, disjoint contiguous index ranges,
   JSON serialization (`to_dict()`), and Markdown reporting (`render_markdown()`).

2. `verify_lean_files_parallel`:
   Uses `concurrent.futures.ThreadPoolExecutor` to invoke `lean` concurrently
   across multiple `.lean` files, returning a `ParallelLeanReport` with wall
   time, cumulative CPU time, parallel speedup, and per-file diagnostics.
   Gracefully reports `lean_installed=False` when `lean` is absent locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from hl1_harness.lean_export import (
    _find_avoided_residues,
    _format_lean_int,
    _format_lean_int_list,
    _format_lean_pair_list,
    _sanitize_lean_ident,
    check_lean_installed,
)
from hl1_harness.lean_formal_3409 import (
    _format_lean_nat_list_wrapped,
    _format_lean_pair_list_wrapped,
)
from hl1_harness.singular_series import is_admissible, primes_up_to

BALANCED_TREE_LEAF_SIZE = 64


# ---------------------------------------------------------------------------
# Dataclasses: ShardEntry, ShardManifest, LeanFileResult, ParallelLeanReport
# ---------------------------------------------------------------------------


@dataclass
class ShardEntry:
    """Metadata and generated Core Lean 4 source for a single tuple shard."""

    shard_index: int
    filename: str
    path: str | None
    start_index: int
    end_index: int
    length: int
    first_elem: int
    last_elem: int
    prev_boundary_elem: int | None
    theorem_name: str
    sha256: str
    lean_source: str = field(repr=False)

    def to_dict(self, *, include_source: bool = False) -> dict[str, Any]:
        data = {
            "shard_index": self.shard_index,
            "filename": self.filename,
            "path": self.path,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "length": self.length,
            "first_elem": self.first_elem,
            "last_elem": self.last_elem,
            "prev_boundary_elem": self.prev_boundary_elem,
            "theorem_name": self.theorem_name,
            "sha256": self.sha256,
        }
        if include_source:
            data["lean_source"] = self.lean_source
        return data


@dataclass
class ShardManifest:
    """Manifest describing a sharded admissible k-tuple Lean 4 export."""

    k: int
    diameter: int
    first_elem: int
    last_elem: int
    shard_size: int
    num_shards: int
    prefix: str
    output_dir: str | None
    num_primes: int
    max_prime: int
    prime_coverage_ok: bool
    index_ranges_valid: bool
    avoided_residues: list[dict[str, int]]
    shards: list[ShardEntry]
    manifest_sha256: str

    @property
    def shard_paths(self) -> list[Path]:
        """Return written shard file paths (empty if exported in memory only)."""
        return [Path(s.path) for s in self.shards if s.path is not None]

    def to_dict(self, *, include_source: bool = False) -> dict[str, Any]:
        return {
            "k": self.k,
            "diameter": self.diameter,
            "first_elem": self.first_elem,
            "last_elem": self.last_elem,
            "shard_size": self.shard_size,
            "num_shards": self.num_shards,
            "prefix": self.prefix,
            "output_dir": self.output_dir,
            "num_primes": self.num_primes,
            "max_prime": self.max_prime,
            "prime_coverage_ok": self.prime_coverage_ok,
            "index_ranges_valid": self.index_ranges_valid,
            "avoided_residues": list(self.avoided_residues),
            "shards": [s.to_dict(include_source=include_source) for s in self.shards],
            "manifest_sha256": self.manifest_sha256,
        }

    def render_markdown(self) -> str:
        """Render a concise Markdown summary of the sharded Lean 4 export."""
        lines = [
            f"# Sharded Lean 4 Admissibility Manifest (`k = {self.k}`, `d = {self.diameter}`)",
            "",
            f"- **Tuple size (`k`)**: {self.k} (`[{self.first_elem}, ..., {self.last_elem}]`)",
            f"- **Diameter**: {self.diameter}",
            f"- **Shards**: {self.num_shards} (max shard size: {self.shard_size})",
            f"- **Prime coverage (`p <= {self.k}`)**: {self.num_primes} primes "
            f"(max prime `{self.max_prime}`) — `{'PASS' if self.prime_coverage_ok else 'FAIL'}`",
            f"- **Contiguous index ranges**: `{'PASS' if self.index_ranges_valid else 'FAIL'}`",
            f"- **Manifest SHA-256**: `{self.manifest_sha256}`",
            "",
            "| Shard | File | Range `[start, end)` | Length | Bounds | SHA-256 (prefix) |",
            "|---:|---|---|---:|---|---|",
        ]
        for s in self.shards:
            lines.append(
                f"| {s.shard_index} | `{s.filename}` | `[{s.start_index}, {s.end_index})` "
                f"| {s.length} | `{s.first_elem}..{s.last_elem}` | `{s.sha256[:12]}` |"
            )
        lines.append("")
        return "\n".join(lines)


@dataclass
class LeanFileResult:
    """Verification outcome for a single `.lean` file."""

    path: str
    passed: bool | None
    returncode: int | None
    elapsed_seconds: float
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParallelLeanReport:
    """Aggregate report from `verify_lean_files_parallel`."""

    lean_installed: bool
    lean_binary: str | None
    max_workers: int
    timeout_seconds: float
    total_files: int
    passed: int
    failed: int
    skipped: int
    wall_seconds: float
    sum_cpu_seconds: float
    parallel_speedup: float
    results: list[LeanFileResult]

    @property
    def all_passed(self) -> bool:
        return self.lean_installed and self.failed == 0 and self.passed == self.total_files

    def to_dict(self) -> dict[str, Any]:
        return {
            "lean_installed": self.lean_installed,
            "lean_binary": self.lean_binary,
            "max_workers": self.max_workers,
            "timeout_seconds": self.timeout_seconds,
            "total_files": self.total_files,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "all_passed": self.all_passed,
            "wall_seconds": self.wall_seconds,
            "sum_cpu_seconds": self.sum_cpu_seconds,
            "parallel_speedup": self.parallel_speedup,
            "results": [r.to_dict() for r in self.results],
        }

    def render_markdown(self) -> str:
        """Render a concise Markdown table of parallel Lean 4 verification results."""
        status_label = (
            "SKIPPED (`lean` not installed)"
            if not self.lean_installed
            else ("PASS" if self.all_passed else "FAIL")
        )
        lines = [
            f"# Parallel Lean 4 Verification Report ({status_label})",
            "",
            f"- **Lean binary**: `{self.lean_binary or 'not installed'}`",
            f"- **Workers**: {self.max_workers} | **Timeout**: {self.timeout_seconds:.1f}s",
            f"- **Files**: {self.total_files} total | {self.passed} passed | "
            f"{self.failed} failed | {self.skipped} skipped",
            f"- **Wall time**: {self.wall_seconds:.3f}s | "
            f"**Cumulative CPU time**: {self.sum_cpu_seconds:.3f}s | "
            f"**Parallel speedup**: {self.parallel_speedup:.2f}x",
            "",
            "| File | Status | Return Code | Time (s) | Note |",
            "|---|---|---:|---:|---|",
        ]
        for r in self.results:
            if r.passed is True:
                st = "PASS"
            elif r.passed is False:
                st = "TIMEOUT" if r.timed_out else "FAIL"
            else:
                st = "SKIPPED"
            rc = "-" if r.returncode is None else str(r.returncode)
            note = r.error or (r.stderr.splitlines()[0] if r.stderr else "")
            lines.append(
                f"| `{Path(r.path).name}` | {st} | {rc} | {r.elapsed_seconds:.3f} | {note} |"
            )
        lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core Lean 4 Code Generation Helpers (Init-only, standalone shards)
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _emit_nat_balanced_tree_helpers() -> list[str]:
    """Emit Init-only inductive gluing lemmas for balanced-tree shard proofs."""
    return [
        "def boundaryLt : List Nat → List Nat → Bool",
        "  | [], _ => true",
        "  | _, [] => true",
        "  | x :: xs, y :: _ => Nat.blt (lastElem (x :: xs)) y",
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
    ]


def _render_nat_shard_lean(
    *,
    shard_values: list[int],
    witnesses: list[tuple[int, int]],
    shard_def: str,
    theorem_name: str,
    shard_index: int,
    num_shards: int,
    start_index: int,
    end_index: int,
    total_k: int,
    prev_boundary_elem: int | None,
) -> str:
    """Render a standalone Core Lean 4 (`Nat`, `Init`-only) shard certificate."""
    shard_len = len(shard_values)
    first_val = shard_values[0]
    last_val = shard_values[-1]
    num_primes = len(witnesses)
    use_balanced_tree = shard_len > BALANCED_TREE_LEAF_SIZE
    needs_limits = (shard_len * max(1, num_primes) >= 128) or shard_len >= 32 or total_k >= 50

    lines: list[str] = [
        "-- Auto-generated by hl1-harness (Parallel Sharded Core Lean 4 Exporter)",
        "-- Pure Core Lean 4 (Init only): standalone self-contained admissibility shard.",
        f"-- Shard {shard_index + 1}/{num_shards}: indices [{start_index}, {end_index}) of k = {total_k}",
        f"-- Bounds: first = {first_val}, last = {last_val}, length = {shard_len}, primes checked = {num_primes}",
        "",
        "namespace HL1",
        "",
        "def chunkAvoids (p r : Nat) : List Nat → Bool",
        "  | [] => true",
        "  | h :: hs =>",
        "    match h % p == r with",
        "    | true => false",
        "    | false => chunkAvoids p r hs",
        "",
        "def allWitnessesAvoid (H : List Nat) : List (Nat × Nat) → Bool",
        "  | [] => true",
        "  | (p, r) :: ws =>",
        "    match chunkAvoids p r H with",
        "    | true => allWitnessesAvoid H ws",
        "    | false => false",
        "",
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
    ]

    if use_balanced_tree:
        lines.extend(_emit_nat_balanced_tree_helpers())

    lines.extend(
        [
            f"def avoided_witnesses : List (Nat × Nat) := {_format_lean_pair_list_wrapped(witnesses)}",
            "",
        ]
    )

    if needs_limits:
        lines.extend(
            [
                "set_option maxRecDepth 2000000",
                "set_option maxHeartbeats 8000000",
                "",
            ]
        )

    lines.extend(
        [
            "theorem avoided_witnesses_valid : allWitnessesValid avoided_witnesses = true := by",
            "  decide",
            "",
            f"theorem avoided_witnesses_length : avoided_witnesses.length = {num_primes} := by",
            "  decide",
            "",
        ]
    )

    if not use_balanced_tree:
        lines.extend(
            [
                f"def {shard_def} : List Nat := {_format_lean_nat_list_wrapped(shard_values)}",
                "",
                f"theorem {shard_def}_length : {shard_def}.length = {shard_len} := by",
                "  decide",
                "",
                f"theorem {shard_def}_first : firstElem {shard_def} = {first_val} := rfl",
                "",
                f"theorem {shard_def}_last : lastElem {shard_def} = {last_val} := by",
                "  decide",
                "",
                f"theorem {shard_def}_strictly_inc : strictlyInc {shard_def} = true := by",
                "  decide",
                "",
                f"theorem {shard_def}_avoids : allWitnessesAvoid {shard_def} avoided_witnesses = true := by",
                "  decide",
                "",
            ]
        )
    else:
        # Balanced binary tree decomposition for oversized shards (> BALANCED_TREE_LEAF_SIZE).
        leaves = [
            shard_values[i : i + BALANCED_TREE_LEAF_SIZE]
            for i in range(0, shard_len, BALANCED_TREE_LEAF_SIZE)
        ]
        node_counter = 0

        def _emit_tree(sub_leaves: list[list[int]], is_root: bool = False) -> str:
            nonlocal node_counter
            if len(sub_leaves) == 1:
                leaf_name = shard_def if is_root else f"{shard_def}_leaf_{node_counter}"
                node_counter += 1
                lines.append(
                    f"def {leaf_name} : List Nat := {_format_lean_nat_list_wrapped(sub_leaves[0])}"
                )
                lines.append(
                    f"theorem {leaf_name}_strictly_inc : strictlyInc {leaf_name} = true := by decide"
                )
                lines.append(
                    f"theorem {leaf_name}_avoids : allWitnessesAvoid {leaf_name} avoided_witnesses = true := by decide"
                )
                lines.append("")
                return leaf_name
            mid = len(sub_leaves) // 2
            left_name = _emit_tree(sub_leaves[:mid], is_root=False)
            right_name = _emit_tree(sub_leaves[mid:], is_root=False)
            node_name = shard_def if is_root else f"{shard_def}_node_{node_counter}"
            node_counter += 1
            lines.append(f"def {node_name} : List Nat := {left_name} ++ {right_name}")
            lines.append(
                f"theorem {node_name}_strictly_inc : strictlyInc {node_name} = true :="
            )
            lines.append(
                f"  strictlyInc_append {left_name} {right_name} {left_name}_strictly_inc {right_name}_strictly_inc (by decide)"
            )
            lines.append(
                f"theorem {node_name}_avoids : allWitnessesAvoid {node_name} avoided_witnesses = true :="
            )
            lines.append(
                f"  allWitnessesAvoid_append {left_name} {right_name} avoided_witnesses {left_name}_avoids {right_name}_avoids"
            )
            lines.append("")
            return node_name

        _emit_tree(leaves, is_root=True)
        lines.extend(
            [
                f"theorem {shard_def}_length : {shard_def}.length = {shard_len} := by",
                "  decide",
                "",
                f"theorem {shard_def}_first : firstElem {shard_def} = {first_val} := by",
                "  decide",
                "",
                f"theorem {shard_def}_last : lastElem {shard_def} = {last_val} := by",
                "  decide",
                "",
            ]
        )

    master_props = [
        f"{shard_def}.length = {shard_len}",
        f"firstElem {shard_def} = {first_val}",
        f"lastElem {shard_def} = {last_val}",
        f"strictlyInc {shard_def} = true",
        "allWitnessesValid avoided_witnesses = true",
        f"avoided_witnesses.length = {num_primes}",
        f"allWitnessesAvoid {shard_def} avoided_witnesses = true",
    ]
    master_terms = [
        f"{shard_def}_length",
        f"{shard_def}_first",
        f"{shard_def}_last",
        f"{shard_def}_strictly_inc",
        "avoided_witnesses_valid",
        "avoided_witnesses_length",
        f"{shard_def}_avoids",
    ]

    if prev_boundary_elem is not None:
        lines.extend(
            [
                f"theorem {shard_def}_boundary_gt_prev : Nat.blt {prev_boundary_elem} (firstElem {shard_def}) = true := by",
                "  decide",
                "",
            ]
        )
        master_props.append(f"Nat.blt {prev_boundary_elem} (firstElem {shard_def}) = true")
        master_terms.append(f"{shard_def}_boundary_gt_prev")

    lines.append(f"theorem {theorem_name} :")
    for idx, prop in enumerate(master_props):
        sep = " ∧" if idx < len(master_props) - 1 else " :="
        lines.append(f"    {prop}{sep}")
    lines.append("  ⟨" + ", ".join(master_terms) + "⟩")
    lines.extend(["", "end HL1", ""])
    return "\n".join(lines)


def _render_int_shard_lean(
    *,
    shard_values: list[int],
    witnesses: list[tuple[int, int]],
    shard_def: str,
    theorem_name: str,
    shard_index: int,
    num_shards: int,
    start_index: int,
    end_index: int,
    total_k: int,
    prev_boundary_elem: int | None,
) -> str:
    """Render a standalone Core Lean 4 (`Int`, `Init`-only) shard for tuples with negative offsets."""
    shard_len = len(shard_values)
    first_val = shard_values[0]
    last_val = shard_values[-1]
    num_primes = len(witnesses)
    needs_limits = (shard_len * max(1, num_primes) >= 128) or shard_len >= 32 or total_k >= 50

    lines: list[str] = [
        "-- Auto-generated by hl1-harness (Parallel Sharded Core Lean 4 Exporter, Int mode)",
        "-- Pure Core Lean 4 (Init only): standalone self-contained admissibility shard.",
        f"-- Shard {shard_index + 1}/{num_shards}: indices [{start_index}, {end_index}) of k = {total_k}",
        f"-- Bounds: first = {first_val}, last = {last_val}, length = {shard_len}, primes checked = {num_primes}",
        "",
        "namespace HL1",
        "",
        "def avoidedResidueOk (H : List Int) (p r : Int) : Bool :=",
        "  decide (1 < p) && decide (0 <= r) && decide (r < p) &&",
        "    H.all (fun h => Int.emod h p != r)",
        "",
        "def allAvoidedOk (H : List Int) (witnesses : List (Int × Int)) : Bool :=",
        "  witnesses.all (fun pr => avoidedResidueOk H pr.1 pr.2)",
        "",
        "def firstElemInt : List Int → Int",
        "  | [] => 0",
        "  | x :: _ => x",
        "",
        "def lastElemInt : List Int → Int",
        "  | [] => 0",
        "  | [x] => x",
        "  | _ :: xs => lastElemInt xs",
        "",
        "def strictlyIncInt : List Int → Bool",
        "  | [] => true",
        "  | [_] => true",
        "  | a :: b :: rest => decide (a < b) && strictlyIncInt (b :: rest)",
        "",
        f"def {shard_def} : List Int := {_format_lean_int_list(shard_values)}",
        "",
        f"def avoided_witnesses : List (Int × Int) := {_format_lean_pair_list(witnesses)}",
        "",
    ]

    if needs_limits:
        lines.extend(
            [
                "set_option maxRecDepth 2000000",
                "set_option maxHeartbeats 8000000",
                "",
            ]
        )

    lines.extend(
        [
            f"theorem {shard_def}_length : {shard_def}.length = {shard_len} := by",
            "  decide",
            "",
            f"theorem {shard_def}_first : firstElemInt {shard_def} = {_format_lean_int(first_val)} := rfl",
            "",
            f"theorem {shard_def}_last : lastElemInt {shard_def} = {_format_lean_int(last_val)} := by",
            "  decide",
            "",
            f"theorem {shard_def}_strictly_inc : strictlyIncInt {shard_def} = true := by",
            "  decide",
            "",
            f"theorem {shard_def}_avoids : allAvoidedOk {shard_def} avoided_witnesses = true := by",
            "  decide",
            "",
        ]
    )

    master_props = [
        f"{shard_def}.length = {shard_len}",
        f"firstElemInt {shard_def} = {_format_lean_int(first_val)}",
        f"lastElemInt {shard_def} = {_format_lean_int(last_val)}",
        f"strictlyIncInt {shard_def} = true",
        f"avoided_witnesses.length = {num_primes}",
        f"allAvoidedOk {shard_def} avoided_witnesses = true",
    ]
    master_terms = [
        f"{shard_def}_length",
        f"{shard_def}_first",
        f"{shard_def}_last",
        f"{shard_def}_strictly_inc",
        "(by decide)",
        f"{shard_def}_avoids",
    ]

    if prev_boundary_elem is not None:
        lines.extend(
            [
                f"theorem {shard_def}_boundary_gt_prev : decide ({_format_lean_int(prev_boundary_elem)} < firstElemInt {shard_def}) = true := by",
                "  decide",
                "",
            ]
        )
        master_props.append(
            f"decide ({_format_lean_int(prev_boundary_elem)} < firstElemInt {shard_def}) = true"
        )
        master_terms.append(f"{shard_def}_boundary_gt_prev")

    lines.append(f"theorem {theorem_name} :")
    for idx, prop in enumerate(master_props):
        sep = " ∧" if idx < len(master_props) - 1 else " :="
        lines.append(f"    {prop}{sep}")
    lines.append("  ⟨" + ", ".join(master_terms) + "⟩")
    lines.extend(["", "end HL1", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Public API: export_sharded_admissible_tuple_lean
# ---------------------------------------------------------------------------


def export_sharded_admissible_tuple_lean(
    h_tuple: Sequence[int],
    *,
    shard_size: int = 64,
    output_dir: str | Path | None = None,
    prefix: str = "shard",
) -> ShardManifest:
    """Split an admissible k-tuple into standalone, parallel-compilable Core Lean 4 shards.

    Each emitted shard (`<prefix>_00.lean`, ..., `<prefix>_N.lean`) is completely
    self-contained (`Init`-only) and proves length, endpoints, strict monotonicity,
    boundary linkage with the preceding shard, witness validity, and modular avoidance
    for all primes `p <= k`.

    Parameters
    ----------
    h_tuple:
        Sequence of integer offsets defining the admissible k-tuple.
    shard_size:
        Maximum number of elements per shard (must be >= 1).
    output_dir:
        Optional directory where shard `.lean` files and `<prefix>_manifest.json`
        are written. When `None`, shards are returned in memory on `ShardManifest`.
    prefix:
        Filename and Lean identifier prefix for generated shards (default: `"shard"`).
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}.")

    unique_h = sorted(set(int(h) for h in h_tuple))
    admissible, blocking = is_admissible(unique_h)
    if not admissible:
        if not unique_h:
            raise ValueError("Cannot export sharded admissibility certificate for an empty tuple.")
        raise ValueError(
            f"Tuple of length {len(unique_h)} is inadmissible; blocked by prime(s) {blocking}."
        )

    k = len(unique_h)
    first_elem = unique_h[0]
    last_elem = unique_h[-1]
    diameter = last_elem - first_elem
    witnesses = _find_avoided_residues(unique_h)
    expected_primes = [int(p) for p in primes_up_to(k)]
    witness_primes = [p for p, _ in witnesses]
    prime_coverage_ok = (
        witness_primes == expected_primes
        and all(1 < p and 0 <= r < p for p, r in witnesses)
        and all(all((h % p) != r for h in unique_h) for p, r in witnesses)
    )

    clean_prefix = _sanitize_lean_ident(prefix, fallback="shard")
    raw_ranges = [(i, min(i + shard_size, k)) for i in range(0, k, shard_size)]
    num_shards = len(raw_ranges)
    pad_width = max(2, len(str(num_shards - 1)))

    out_dir_path: Path | None = None
    if output_dir is not None:
        out_dir_path = Path(output_dir)
        out_dir_path.mkdir(parents=True, exist_ok=True)

    use_nat_mode = first_elem >= 0
    shards: list[ShardEntry] = []

    for shard_idx, (start_idx, end_idx) in enumerate(raw_ranges):
        shard_values = unique_h[start_idx:end_idx]
        prev_boundary = unique_h[start_idx - 1] if start_idx > 0 else None
        idx_tag = f"{shard_idx:0{pad_width}d}"
        filename = f"{clean_prefix}_{idx_tag}.lean"
        shard_def = _sanitize_lean_ident(f"{clean_prefix}_{idx_tag}", fallback=f"shard_{idx_tag}")
        theorem_name = _sanitize_lean_ident(
            f"{clean_prefix}_{idx_tag}_admissible_k{k}",
            fallback=f"shard_{idx_tag}_admissible",
        )

        if use_nat_mode:
            lean_source = _render_nat_shard_lean(
                shard_values=shard_values,
                witnesses=witnesses,
                shard_def=shard_def,
                theorem_name=theorem_name,
                shard_index=shard_idx,
                num_shards=num_shards,
                start_index=start_idx,
                end_index=end_idx,
                total_k=k,
                prev_boundary_elem=prev_boundary,
            )
        else:
            lean_source = _render_int_shard_lean(
                shard_values=shard_values,
                witnesses=witnesses,
                shard_def=shard_def,
                theorem_name=theorem_name,
                shard_index=shard_idx,
                num_shards=num_shards,
                start_index=start_idx,
                end_index=end_idx,
                total_k=k,
                prev_boundary_elem=prev_boundary,
            )

        written_path: str | None = None
        if out_dir_path is not None:
            file_path = out_dir_path / filename
            file_path.write_text(lean_source, encoding="utf-8")
            written_path = str(file_path)

        shards.append(
            ShardEntry(
                shard_index=shard_idx,
                filename=filename,
                path=written_path,
                start_index=start_idx,
                end_index=end_idx,
                length=len(shard_values),
                first_elem=shard_values[0],
                last_elem=shard_values[-1],
                prev_boundary_elem=prev_boundary,
                theorem_name=theorem_name,
                sha256=_sha256_text(lean_source),
                lean_source=lean_source,
            )
        )

    # Verify disjoint contiguous index ranges covering [0, k).
    index_ranges_valid = (
        len(shards) > 0
        and shards[0].start_index == 0
        and shards[-1].end_index == k
        and sum(s.length for s in shards) == k
        and all(
            s.end_index - s.start_index == s.length and s.length > 0
            for s in shards
        )
        and all(
            shards[i].end_index == shards[i + 1].start_index
            for i in range(len(shards) - 1)
        )
    )

    manifest_hash_payload = json.dumps(
        {
            "k": k,
            "diameter": diameter,
            "first_elem": first_elem,
            "last_elem": last_elem,
            "shard_size": shard_size,
            "avoided_residues": [{"p": p, "r": r} for p, r in witnesses],
            "shard_hashes": [s.sha256 for s in shards],
        },
        sort_keys=True,
    )
    manifest_sha256 = _sha256_text(manifest_hash_payload)

    manifest = ShardManifest(
        k=k,
        diameter=diameter,
        first_elem=first_elem,
        last_elem=last_elem,
        shard_size=shard_size,
        num_shards=num_shards,
        prefix=clean_prefix,
        output_dir=str(out_dir_path) if out_dir_path is not None else None,
        num_primes=len(witnesses),
        max_prime=witnesses[-1][0] if witnesses else 0,
        prime_coverage_ok=prime_coverage_ok,
        index_ranges_valid=index_ranges_valid,
        avoided_residues=[{"p": p, "r": r} for p, r in witnesses],
        shards=shards,
        manifest_sha256=manifest_sha256,
    )

    if out_dir_path is not None:
        manifest_file = out_dir_path / f"{clean_prefix}_manifest.json"
        manifest_file.write_text(
            json.dumps(manifest.to_dict(include_source=False), indent=2) + "\n",
            encoding="utf-8",
        )

    return manifest


# ---------------------------------------------------------------------------
# 2. Public API: verify_lean_files_parallel
# ---------------------------------------------------------------------------


def _run_single_lean_file(
    lean_bin: str,
    file_path: Path,
    timeout_seconds: float,
) -> LeanFileResult:
    """Invoke `lean` on one `.lean` file and capture timing & diagnostics."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [lean_bin, str(file_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
        elapsed = time.perf_counter() - t0
        return LeanFileResult(
            path=str(file_path),
            passed=proc.returncode == 0,
            returncode=proc.returncode,
            elapsed_seconds=elapsed,
            stdout=(proc.stdout or "").strip(),
            stderr=(proc.stderr or "").strip(),
            timed_out=False,
            error=None if proc.returncode == 0 else f"lean exited with code {proc.returncode}",
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return LeanFileResult(
            path=str(file_path),
            passed=False,
            returncode=None,
            elapsed_seconds=elapsed,
            stdout=out.strip(),
            stderr=err.strip(),
            timed_out=True,
            error=f"Timed out after {timeout_seconds}s",
        )
    except OSError as exc:
        elapsed = time.perf_counter() - t0
        return LeanFileResult(
            path=str(file_path),
            passed=False,
            returncode=None,
            elapsed_seconds=elapsed,
            stdout="",
            stderr="",
            timed_out=False,
            error=str(exc),
        )


def verify_lean_files_parallel(
    paths: Sequence[str | Path],
    *,
    max_workers: int | None = None,
    timeout_seconds: float = 120,
) -> ParallelLeanReport:
    """Verify multiple standalone `.lean` files concurrently using `ThreadPoolExecutor`.

    When `lean` is not installed on `PATH`, returns a `ParallelLeanReport` with
    `lean_installed=False` and `skipped=len(paths)` without raising.
    """
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}.")
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}.")

    file_paths = [Path(p) for p in paths]
    total_files = len(file_paths)
    default_workers = max(1, os.cpu_count() or 1)
    workers = (
        max_workers
        if max_workers is not None
        else (min(total_files, default_workers) if total_files > 0 else 1)
    )

    lean_bin = check_lean_installed()
    if lean_bin is None:
        return ParallelLeanReport(
            lean_installed=False,
            lean_binary=None,
            max_workers=workers,
            timeout_seconds=float(timeout_seconds),
            total_files=total_files,
            passed=0,
            failed=0,
            skipped=total_files,
            wall_seconds=0.0,
            sum_cpu_seconds=0.0,
            parallel_speedup=0.0,
            results=[
                LeanFileResult(
                    path=str(fp),
                    passed=None,
                    returncode=None,
                    elapsed_seconds=0.0,
                    error="lean binary not installed",
                )
                for fp in file_paths
            ],
        )

    if total_files == 0:
        return ParallelLeanReport(
            lean_installed=True,
            lean_binary=lean_bin,
            max_workers=workers,
            timeout_seconds=float(timeout_seconds),
            total_files=0,
            passed=0,
            failed=0,
            skipped=0,
            wall_seconds=0.0,
            sum_cpu_seconds=0.0,
            parallel_speedup=1.0,
            results=[],
        )

    ordered_results: list[LeanFileResult | None] = [None] * total_files
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_idx = {
            executor.submit(_run_single_lean_file, lean_bin, fp, float(timeout_seconds)): idx
            for idx, fp in enumerate(file_paths)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            ordered_results[idx] = future.result()
    wall_seconds = time.perf_counter() - wall_start

    results = [r for r in ordered_results if r is not None]
    passed = sum(1 for r in results if r.passed is True)
    failed = sum(1 for r in results if r.passed is False)
    skipped = sum(1 for r in results if r.passed is None)
    sum_cpu_seconds = sum(r.elapsed_seconds for r in results)
    parallel_speedup = (sum_cpu_seconds / wall_seconds) if wall_seconds > 0 else 1.0

    return ParallelLeanReport(
        lean_installed=True,
        lean_binary=lean_bin,
        max_workers=workers,
        timeout_seconds=float(timeout_seconds),
        total_files=total_files,
        passed=passed,
        failed=failed,
        skipped=skipped,
        wall_seconds=wall_seconds,
        sum_cpu_seconds=sum_cpu_seconds,
        parallel_speedup=parallel_speedup,
        results=results,
    )
