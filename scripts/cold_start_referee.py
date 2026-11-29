#!/usr/bin/env python3
"""Independent Zero-Shared-Code Hostile Referee Script (Phase 15 Track E2).

This script intentionally imports NOTHING from ``hl1_harness`` or any project
module. It uses only the Python standard library plus ``mpmath.iv`` to
independently re-verify from raw files and first-principles parameters:

1. Admissibility & diameter of ``results/classical-bv-30634/tuple-3409.txt``
   (all 3,409 elements, diameter 30,634, all 479 primes <= 3,409) AND its
   prefix subtuple ``[0:3408]`` (3,408 elements, diameter 30,628).
2. The 20,232 standard-simplex classical-BV barrier and the 10,000 barrier
   (MIT+parity ``k_max = 1,507`` and tightened ``k_max = 1,498``,
   ``theta_min >= 0.546689``) via independent outward-rounded ``mpmath.iv``
   and exact integer block-chaining dynamic programming.
3. Exact rational Guth-Maynard (2024) zero-density identities
   (``30/13 -> 17/30``, ``15/7``, ``2/15``, ``1/60``, etc.) using
   ``fractions.Fraction``.
4. Lean 4 hygiene audit (zero ``sorry``, ``axiom``, ``native_decide``,
   ``admit``, ``sorryAx`` in non-comment code) across ALL ``.lean`` files
   in ``results/``.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from mpmath import iv, mp


def _iv_lo_str(x: iv.mpf, digits: int = 20) -> str:
    """Format the exact lower endpoint of an iv.mpf without interval brackets."""
    return mp.nstr(mp.mpf(x.a), digits)


def _iv_hi_str(x: iv.mpf, digits: int = 20) -> str:
    """Format the exact upper endpoint of an iv.mpf without interval brackets."""
    return mp.nstr(mp.mpf(x.b), digits)


# ---------------------------------------------------------------------------
# Self-audit: guarantee zero imports from hl1_harness
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZeroSharedCodeAudit:
    script_path: str
    imported_modules: list[str]
    forbidden_imports: list[str]
    dynamic_import_calls: list[str]
    passed: bool


def audit_zero_shared_code(script_path: Path) -> ZeroSharedCodeAudit:
    """AST-verify that this referee script has zero imports from hl1_harness."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))

    imported: list[str] = []
    forbidden: list[str] = []
    dynamic_calls: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
                if alias.name == "hl1_harness" or alias.name.startswith("hl1_harness."):
                    forbidden.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.append(mod)
            if mod == "hl1_harness" or mod.startswith("hl1_harness."):
                forbidden.append(mod)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "__import__":
                dynamic_calls.append("__import__")
            elif isinstance(func, ast.Attribute) and func.attr == "import_module":
                dynamic_calls.append("import_module")

    passed = (len(forbidden) == 0) and (len(dynamic_calls) == 0)
    return ZeroSharedCodeAudit(
        script_path=str(script_path),
        imported_modules=sorted(set(imported)),
        forbidden_imports=sorted(set(forbidden)),
        dynamic_import_calls=dynamic_calls,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Pillar 1: Independent Tuple Admissibility & Diameter Re-Verification
# ---------------------------------------------------------------------------

def sieve_primes_up_to(limit: int) -> list[int]:
    """Independent deterministic Sieve of Eratosthenes for all primes <= limit."""
    if limit < 2:
        return []
    is_prime = bytearray(b"\x01") * (limit + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    p = 2
    while p * p <= limit:
        if is_prime[p]:
            start = p * p
            step = p
            count = ((limit - start) // step) + 1
            is_prime[start : limit + 1 : step] = bytearray(count)
        p += 1
    return [i for i, flag in enumerate(is_prime) if flag]


def load_raw_tuple_file(path: Path) -> tuple[list[int], str]:
    """Parse raw integer-per-line tuple file and return (values, sha256_hex)."""
    raw_bytes = path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    values: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            values.append(int(stripped))
        except ValueError as exc:
            raise ValueError(f"Non-integer entry on line {lineno} of {path}: {stripped!r}") from exc
    return values, sha256_hex


@dataclass(frozen=True)
class TupleVerificationResult:
    label: str
    k: int
    first_element: int
    last_element: int
    diameter: int
    strictly_increasing: bool
    primes_checked_count: int
    largest_prime_checked: int
    blocking_primes: list[int]
    min_avoided_residues: int
    sample_witnesses: list[tuple[int, int]]
    admissible: bool
    passed: bool


def verify_admissible_tuple_independent(
    values: list[int],
    *,
    label: str,
    expected_k: int | None = None,
    expected_diameter: int | None = None,
) -> TupleVerificationResult:
    """Independently check strict monotonicity, diameter, and admissibility for all p <= k."""
    k = len(values)
    if k == 0:
        raise ValueError(f"Tuple {label!r} is empty")

    strictly_increasing = all(values[i] < values[i + 1] for i in range(k - 1))
    first_element = values[0]
    last_element = values[-1]
    diameter = last_element - first_element

    primes = sieve_primes_up_to(k)
    blocking: list[int] = []
    min_avoided = k + 1
    sample_witnesses: list[tuple[int, int]] = []

    for p in primes:
        seen = [False] * p
        distinct = 0
        for h in values:
            r = h % p
            if not seen[r]:
                seen[r] = True
                distinct += 1
                if distinct == p:
                    break
        avoided = p - distinct
        if avoided < min_avoided:
            min_avoided = avoided
        if avoided == 0:
            blocking.append(p)
        elif len(sample_witnesses) < 10:
            witness_r = seen.index(False)
            sample_witnesses.append((p, witness_r))

    admissible = strictly_increasing and (len(blocking) == 0)
    passed = admissible
    if expected_k is not None and k != expected_k:
        passed = False
    if expected_diameter is not None and diameter != expected_diameter:
        passed = False

    return TupleVerificationResult(
        label=label,
        k=k,
        first_element=first_element,
        last_element=last_element,
        diameter=diameter,
        strictly_increasing=strictly_increasing,
        primes_checked_count=len(primes),
        largest_prime_checked=primes[-1] if primes else 0,
        blocking_primes=blocking,
        min_avoided_residues=min_avoided if primes else 0,
        sample_witnesses=sample_witnesses,
        admissible=admissible,
        passed=passed,
    )


def verify_tuple_3409_and_subtuple(repo_root: Path) -> dict[str, Any]:
    """Re-verify tuple-3409.txt (k=3409, diam=30634) and [0:3408] (diam=30628)."""
    tuple_path = repo_root / "results" / "classical-bv-30634" / "tuple-3409.txt"
    values, sha256_hex = load_raw_tuple_file(tuple_path)

    full_res = verify_admissible_tuple_independent(
        values,
        label="tuple-3409 (full)",
        expected_k=3409,
        expected_diameter=30634,
    )
    sub_res = verify_admissible_tuple_independent(
        values[:3408],
        label="tuple-3409[0:3408]",
        expected_k=3408,
        expected_diameter=30628,
    )

    prime_count_ok = (full_res.primes_checked_count == 479) and (sub_res.primes_checked_count == 479)
    passed = full_res.passed and sub_res.passed and prime_count_ok
    return {
        "source_file": str(tuple_path.relative_to(repo_root).as_posix()),
        "sha256": sha256_hex,
        "full": asdict(full_res),
        "subtuple_3408": asdict(sub_res),
        "prime_count_479_ok": prime_count_ok,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Pillar 2: Independent mpmath.iv Verification of 20,232 & 10,000 Barriers
# ---------------------------------------------------------------------------

# MIT optimality table exact values (Engelsma / Sutherland / Polymath8b §10.2)
MIT_OPTIMAL_BLOCKS: dict[int, int] = {
    2: 2,
    50: 246,
    105: 600,
    251: 1644,
    341: 2322,
    342: 2328,
}

# Tightened block table adding elementary H(3) = 6
TIGHTENED_OPTIMAL_BLOCKS: dict[int, int] = {
    **MIT_OPTIMAL_BLOCKS,
    3: 6,
}


def verify_elementary_h2_h3() -> dict[str, Any]:
    """Independently prove H(2) = 2 and H(3) = 6 by exhaustive finite search."""
    # H(2): {0, 2} is admissible (avoids 1 mod 2), any 2-tuple with diam <= 1 is {0, 1} which covers mod 2.
    h2_witness_ok = verify_admissible_tuple_independent([0, 2], label="H(2) witness").admissible
    h2_smaller_impossible = not verify_admissible_tuple_independent([0, 1], label="H(2) diam=1").admissible

    # H(3): {0, 2, 6} is admissible (avoids 1 mod 2 and 1 mod 3).
    # Exhaustively check every 3-tuple 0 < a < b <= 5 has a blocking prime in {2, 3}.
    h3_witness_ok = verify_admissible_tuple_independent([0, 2, 6], label="H(3) witness").admissible
    h3_smaller_impossible = True
    for a in range(1, 5):
        for b in range(a + 1, 6):
            if verify_admissible_tuple_independent([0, a, b], label=f"H(3) [0,{a},{b}]").admissible:
                h3_smaller_impossible = False
                break

    passed = h2_witness_ok and h2_smaller_impossible and h3_witness_ok and h3_smaller_impossible
    return {
        "H2_eq_2_proved": h2_witness_ok and h2_smaller_impossible,
        "H3_eq_6_proved": h3_witness_ok and h3_smaller_impossible,
        "passed": passed,
    }


def cor37_cap_iv(k: int, *, dps: int = 50) -> iv.mpf:
    """Outward-rounded mpmath.iv enclosure of Polymath8b Corollary 37: k * ln(k) / (k - 1)."""
    if k < 2:
        raise ValueError("k must be >= 2")
    old_dps = iv.dps
    iv.dps = dps
    try:
        iv_k = iv.mpf(k)
        return (iv_k * iv.log(iv_k)) / (iv_k - 1)
    finally:
        iv.dps = old_dps


def block_chain_lower_bound_dp(
    max_gaps: int,
    blocks: dict[int, int],
) -> tuple[list[int], list[dict[int, int]]]:
    """Exact integer DP for admissible block-chaining diameter lower bounds.

    Each block of size j consumes (j - 1) consecutive gaps and contributes at
    least H(j) to the total diameter (sharing endpoints between adjacent blocks).
    Returns (dp, counts) where dp[m] <= H(m + 1) for all 0 <= m <= max_gaps.
    """
    dp = [-1] * (max_gaps + 1)
    parent: list[int | None] = [None] * (max_gaps + 1)
    dp[0] = 0

    sorted_blocks = sorted((j - 1, h_j, j) for j, h_j in blocks.items())
    for m in range(1, max_gaps + 1):
        best_val = -1
        best_j: int | None = None
        for step, h_j, j in sorted_blocks:
            if step <= m and dp[m - step] >= 0:
                cand = dp[m - step] + h_j
                if cand > best_val:
                    best_val = cand
                    best_j = j
        dp[m] = best_val
        parent[m] = best_j

    def reconstruct(m: int) -> dict[int, int]:
        counts: dict[int, int] = {}
        cur = m
        while cur > 0:
            j = parent[cur]
            if j is None:
                break
            counts[j] = counts.get(j, 0) + 1
            cur -= j - 1
        return dict(sorted(counts.items(), reverse=True))

    # Only reconstruct on demand via helper; return dp and lightweight table for target indices
    return dp, [reconstruct(m) if m == max_gaps else {} for m in range(max_gaps + 1)]


def reconstruct_block_chain(max_gaps: int, blocks: dict[int, int]) -> tuple[int, dict[int, int]]:
    """Compute exact DP lower bound at m = max_gaps and reconstruct block counts."""
    dp = [-1] * (max_gaps + 1)
    parent: list[int | None] = [None] * (max_gaps + 1)
    dp[0] = 0

    sorted_blocks = sorted((j - 1, h_j, j) for j, h_j in blocks.items())
    for m in range(1, max_gaps + 1):
        best_val = -1
        best_j: int | None = None
        for step, h_j, j in sorted_blocks:
            if step <= m and dp[m - step] >= 0:
                cand = dp[m - step] + h_j
                if cand > best_val:
                    best_val = cand
                    best_j = j
        dp[m] = best_val
        parent[m] = best_j

    counts: dict[int, int] = {}
    cur = max_gaps
    while cur > 0:
        j = parent[cur]
        assert j is not None, f"No decomposition found at m={cur}"
        counts[j] = counts.get(j, 0) + 1
        cur -= j - 1
    return dp[max_gaps], dict(sorted(counts.items(), reverse=True))


def find_k_max_for_diameter_cap(
    diameter_cap: int,
    blocks: dict[int, int],
    *,
    search_limit_gaps: int = 2000,
) -> dict[str, Any]:
    """Find largest k such that DP cannot rule out H(k) <= diameter_cap, and certify k_max + 1."""
    dp = [-1] * (search_limit_gaps + 1)
    parent: list[int | None] = [None] * (search_limit_gaps + 1)
    dp[0] = 0

    sorted_blocks = sorted((j - 1, h_j, j) for j, h_j in blocks.items())
    for m in range(1, search_limit_gaps + 1):
        best_val = -1
        best_j: int | None = None
        for step, h_j, j in sorted_blocks:
            if step <= m and dp[m - step] >= 0:
                cand = dp[m - step] + h_j
                if cand > best_val:
                    best_val = cand
                    best_j = j
        dp[m] = best_val
        parent[m] = best_j

    # Largest m where dp[m] <= diameter_cap
    max_feasible_m = max(m for m, val in enumerate(dp) if val <= diameter_cap)
    k_max = max_feasible_m + 1
    k_forbidden = k_max + 1
    m_forbidden = k_forbidden - 1

    # Verify all m >= m_forbidden up to search_limit_gaps strictly exceed diameter_cap
    all_above_exceed = all(dp[m] > diameter_cap for m in range(m_forbidden, search_limit_gaps + 1))

    # Reconstruct witness chain for k_forbidden
    counts: dict[int, int] = {}
    cur = m_forbidden
    while cur > 0:
        j = parent[cur]
        assert j is not None
        counts[j] = counts.get(j, 0) + 1
        cur -= j - 1

    # Independently check witness chain arithmetic
    witness_gaps = sum(c * (j - 1) for j, c in counts.items())
    witness_diam = sum(c * blocks[j] for j, c in counts.items())
    assert witness_gaps == m_forbidden
    assert witness_diam == dp[m_forbidden]
    assert witness_diam > diameter_cap

    return {
        "diameter_cap": diameter_cap,
        "k_max": k_max,
        "dp_at_k_max": dp[max_feasible_m],
        "k_forbidden": k_forbidden,
        "m_forbidden": m_forbidden,
        "dp_at_k_forbidden": witness_diam,
        "witness_chain": dict(sorted(counts.items(), reverse=True)),
        "all_above_exceed_cap": all_above_exceed,
    }


def verify_barriers_iv(*, dps: int = 50) -> dict[str, Any]:
    """Independently re-verify the 20,232 and 10,000 barriers in outward-rounded mpmath.iv."""
    old_dps = iv.dps
    iv.dps = dps
    try:
        elem = verify_elementary_h2_h3()

        # --- Barrier 2A: 20,232 standard-simplex classical BV barrier ---
        m_2972 = cor37_cap_iv(2972, dps=dps)
        m_2973 = cor37_cap_iv(2973, dps=dps)
        k_2972_below_8 = bool(m_2972.b < iv.mpf(8))
        k_2973_above_8 = bool(m_2973.a > iv.mpf(8))

        # Exact block chain for k = 2,973 (m = 2,972 gaps):
        # 6*H(341) + 2*H(342) + 1*H(251) = 6*2322 + 2*2328 + 1644 = 20,232
        chain_20232_gaps = 6 * (341 - 1) + 2 * (342 - 1) + 1 * (251 - 1)
        chain_20232_diam = 6 * 2322 + 2 * 2328 + 1 * 1644
        dp_2972_diam, dp_2972_chain = reconstruct_block_chain(2972, MIT_OPTIMAL_BLOCKS)

        # Also check k = 2,305 enlarged-simplex epsilon barrier from PROOF.md
        m_2305 = cor37_cap_iv(2305, dps=dps)
        eps_2305 = iv.mpf(8) / m_2305 - iv.mpf(1)
        eps_2305_ok = bool(eps_2305.a > iv.mpf("0.0327649"))

        barrier_20232_ok = (
            k_2972_below_8
            and k_2973_above_8
            and (chain_20232_gaps == 2972)
            and (chain_20232_diam == 20232)
            and (dp_2972_diam >= 20232)
            and eps_2305_ok
        )

        # --- Barrier 2B: 10,000 barrier (MIT+parity k_max=1,507 and tightened k_max=1,498) ---
        dp_mit = find_k_max_for_diameter_cap(10000, MIT_OPTIMAL_BLOCKS, search_limit_gaps=1600)
        dp_tight = find_k_max_for_diameter_cap(10000, TIGHTENED_OPTIMAL_BLOCKS, search_limit_gaps=1600)

        # Explicit witness chain checks
        mit_witness_gaps = 4 * (341 - 1) + 3 * (50 - 1)
        mit_witness_diam = 4 * 2322 + 3 * 246
        tight_witness_gaps = 4 * (342 - 1) + 1 * (105 - 1) + 15 * (3 - 1)
        tight_witness_diam = 4 * 2328 + 1 * 600 + 15 * 6

        # Outward-rounded iv bounds at k = 1,507 (MIT+parity) and k = 1,498 (tightened)
        m_1507 = cor37_cap_iv(1507, dps=dps)
        theta_1507 = iv.mpf(4) / m_1507
        eps_bv_1507 = iv.mpf(8) / m_1507 - iv.mpf(1)
        eps_stadl_1507 = (iv.mpf(160) / iv.mpf(21)) / m_1507 - iv.mpf(1)

        m_1498 = cor37_cap_iv(1498, dps=dps)
        theta_1498 = iv.mpf(4) / m_1498
        eps_bv_1498 = iv.mpf(8) / m_1498 - iv.mpf(1)
        eps_stadl_1498 = (iv.mpf(160) / iv.mpf(21)) / m_1498 - iv.mpf(1)

        barrier_10000_ok = (
            elem["passed"]
            and (dp_mit["k_max"] == 1507)
            and (dp_mit["dp_at_k_forbidden"] == 10026)
            and (mit_witness_gaps == 1507)
            and (mit_witness_diam == 10026)
            and dp_mit["all_above_exceed_cap"]
            and (dp_tight["k_max"] == 1498)
            and (dp_tight["dp_at_k_forbidden"] == 10002)
            and (tight_witness_gaps == 1498)
            and (tight_witness_diam == 10002)
            and dp_tight["all_above_exceed_cap"]
            and bool(theta_1507.a >= iv.mpf("0.54624396"))
            and bool(theta_1498.a >= iv.mpf("0.546689"))
            and bool(theta_1498.a >= iv.mpf("0.54668927"))
            and bool(eps_bv_1498.a >= iv.mpf("0.0933785"))
            and bool(eps_stadl_1498.a >= iv.mpf("0.0413129"))
        )

        return {
            "dps": dps,
            "elementary_h2_h3": elem,
            "barrier_20232": {
                "M_max_2972_lo": _iv_lo_str(m_2972),
                "M_max_2972_hi": _iv_hi_str(m_2972),
                "M_max_2973_lo": _iv_lo_str(m_2973),
                "M_max_2973_hi": _iv_hi_str(m_2973),
                "k_2972_strictly_below_8": k_2972_below_8,
                "k_2973_strictly_above_8": k_2973_above_8,
                "explicit_chain_gaps": chain_20232_gaps,
                "explicit_chain_diameter": chain_20232_diam,
                "dp_diameter_at_2972_gaps": dp_2972_diam,
                "dp_chain_at_2972_gaps": dp_2972_chain,
                "k_2305_eps_min_lo": _iv_lo_str(eps_2305),
                "k_2305_eps_min_gt_0_0327649": eps_2305_ok,
                "passed": barrier_20232_ok,
            },
            "barrier_10000": {
                "mit_parity": {
                    **dp_mit,
                    "M_max_lo": _iv_lo_str(m_1507),
                    "M_max_hi": _iv_hi_str(m_1507),
                    "theta_min_lo": _iv_lo_str(theta_1507),
                    "theta_min_hi": _iv_hi_str(theta_1507),
                    "eps_min_bv_lo": _iv_lo_str(eps_bv_1507),
                    "eps_min_stadl_lo": _iv_lo_str(eps_stadl_1507),
                },
                "tightened_h3": {
                    **dp_tight,
                    "M_max_lo": _iv_lo_str(m_1498),
                    "M_max_hi": _iv_hi_str(m_1498),
                    "theta_min_lo": _iv_lo_str(theta_1498),
                    "theta_min_hi": _iv_hi_str(theta_1498),
                    "eps_min_bv_lo": _iv_lo_str(eps_bv_1498),
                    "eps_min_stadl_lo": _iv_lo_str(eps_stadl_1498),
                },
                "passed": barrier_10000_ok,
            },
            "passed": barrier_20232_ok and barrier_10000_ok,
        }
    finally:
        iv.dps = old_dps


# ---------------------------------------------------------------------------
# Pillar 3: Exact Rational Guth-Maynard (30/13 -> 17/30) Identities
# ---------------------------------------------------------------------------

def a_ingham(sigma: Fraction) -> Fraction:
    """Ingham (1940): A(sigma) = 3 / (2 - sigma) on [1/2, 1]."""
    return Fraction(3, 1) / (Fraction(2, 1) - sigma)


def a_huxley(sigma: Fraction) -> Fraction:
    """Huxley (1972): A(sigma) = 3 / (3*sigma - 1) on [3/4, 1]."""
    return Fraction(3, 1) / (Fraction(3, 1) * sigma - Fraction(1, 1))


def a_guth_maynard(sigma: Fraction) -> Fraction:
    """Guth-Maynard (2024): A(sigma) = 15 / (5*sigma + 3) on [7/10, 1]."""
    return Fraction(15, 1) / (Fraction(5, 1) * sigma + Fraction(3, 1))


def a_heath_brown(sigma: Fraction) -> Fraction:
    """Heath-Brown (1979): A(sigma) = 9 / (7*sigma - 1) on [11/14, 1]."""
    return Fraction(9, 1) / (Fraction(7, 1) * sigma - Fraction(1, 1))


def verify_guth_maynard_identities() -> dict[str, Any]:
    """Independently verify exact rational Guth-Maynard 30/13 -> 17/30 identities."""
    s_gm_lo = Fraction(7, 10)
    s_gm_hi = Fraction(4, 5)
    s_cl_pk = Fraction(3, 4)
    s_bourg = Fraction(25, 32)
    s_hb = Fraction(11, 14)

    # Exact intersection values
    ing_7_10 = a_ingham(s_gm_lo)
    gm_7_10 = a_guth_maynard(s_gm_lo)
    gm_4_5 = a_guth_maynard(s_gm_hi)
    hux_4_5 = a_huxley(s_gm_hi)
    ing_3_4 = a_ingham(s_cl_pk)
    hux_3_4 = a_huxley(s_cl_pk)
    gm_25_32 = a_guth_maynard(s_bourg)
    gm_9_10 = a_guth_maynard(Fraction(9, 10))
    hb_11_14 = a_heath_brown(s_hb)

    # Global maxima and downward deduction cascade
    a_max_classical = ing_3_4  # 12/5
    a_max_gm = gm_7_10         # 30/13

    theta_zd_classical = Fraction(1, 1) - Fraction(1, 1) / a_max_classical  # 7/12
    theta_zd_gm = Fraction(1, 1) - Fraction(1, 1) / a_max_gm                # 17/30
    delta_zd = theta_zd_classical - theta_zd_gm                             # 1/60

    theta_aa_classical = Fraction(1, 1) - Fraction(2, 1) / a_max_classical  # 1/6
    theta_aa_gm = Fraction(1, 1) - Fraction(2, 1) / a_max_gm                # 2/15
    delta_aa = theta_aa_classical - theta_aa_gm                             # 1/30

    delta_a_max = a_max_classical - a_max_gm                                # 6/65

    # Inscribed Type II bilinear half-width at BHP theta = 21/40:
    # delta_TypeII(theta, A) = theta/2 - (1 - theta) * (A - 2) / 4
    theta_bhp = Fraction(21, 40)
    delta_type2_classical = theta_bhp / 2 - (1 - theta_bhp) * (a_max_classical - 2) / 4  # 43/200
    delta_type2_gm = theta_bhp / 2 - (1 - theta_bhp) * (a_max_gm - 2) / 4                # 47/208
    delta_type2_gain = delta_type2_gm - delta_type2_classical                             # 57/5200

    # Strict monotonicity sanity checks on each piece:
    # Ingham increases on [1/2, 7/10]: A(1/2)=2 < A(7/10)=30/13
    # GM decreases on [7/10, 4/5]: A(7/10)=30/13 > A(4/5)=15/7
    # Huxley decreases on [4/5, 1]: A(4/5)=15/7 > A(1)=3/2
    monotonicity_ok = (
        a_ingham(Fraction(1, 2)) == Fraction(2, 1)
        and a_ingham(Fraction(1, 2)) < ing_7_10
        and gm_7_10 > gm_4_5
        and hux_4_5 > a_huxley(Fraction(1, 1))
        and a_huxley(Fraction(1, 1)) == Fraction(3, 2)
    )

    checks = {
        "A_Ingham(7/10) == 30/13": ing_7_10 == Fraction(30, 13),
        "A_GM(7/10) == 30/13": gm_7_10 == Fraction(30, 13),
        "A_GM(4/5) == 15/7": gm_4_5 == Fraction(15, 7),
        "A_Huxley(4/5) == 15/7": hux_4_5 == Fraction(15, 7),
        "A_Ingham(3/4) == A_Huxley(3/4) == 12/5": (ing_3_4 == Fraction(12, 5) and hux_3_4 == Fraction(12, 5)),
        "A_GM(25/32) == 480/221": gm_25_32 == Fraction(480, 221),
        "A_GM(9/10) == 2": gm_9_10 == Fraction(2, 1),
        "A_HB(11/14) == 2": hb_11_14 == Fraction(2, 1),
        "theta_ZD_classical == 7/12": theta_zd_classical == Fraction(7, 12),
        "theta_ZD_GM == 17/30": theta_zd_gm == Fraction(17, 30),
        "Delta_GM_ZD == 1/60": delta_zd == Fraction(1, 60),
        "theta_aa_classical == 1/6": theta_aa_classical == Fraction(1, 6),
        "theta_aa_GM == 2/15": theta_aa_gm == Fraction(2, 15),
        "Delta_GM_aa == 1/30": delta_aa == Fraction(1, 30),
        "Delta_A_max == 6/65": delta_a_max == Fraction(6, 65),
        "delta_TypeII_classical(21/40) == 43/200": delta_type2_classical == Fraction(43, 200),
        "delta_TypeII_GM(21/40) == 47/208": delta_type2_gm == Fraction(47, 208),
        "delta_TypeII_gain == 57/5200": delta_type2_gain == Fraction(57, 5200),
        "piecewise_monotonicity_peak_at_7_10": monotonicity_ok,
    }

    return {
        "A_max_classical": str(a_max_classical),
        "A_max_GM": str(a_max_gm),
        "A_GM_at_4_5": str(gm_4_5),
        "theta_ZD_classical": str(theta_zd_classical),
        "theta_ZD_GM": str(theta_zd_gm),
        "Delta_GM": str(delta_zd),
        "theta_aa_GM": str(theta_aa_gm),
        "delta_TypeII_GM": str(delta_type2_gm),
        "checks": checks,
        "passed": all(checks.values()),
    }


# ---------------------------------------------------------------------------
# Pillar 4: Lean 4 Hygiene Audit of ALL .lean Files in results/
# ---------------------------------------------------------------------------

FORBIDDEN_LEAN_TOKENS = ("sorry", "axiom", "native_decide", "admit", "sorryAx")
FORBIDDEN_LEAN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in FORBIDDEN_LEAN_TOKENS) + r")\b"
)
LEAN_DECL_PATTERN = re.compile(r"\b(theorem|lemma|def|structure|inductive)\b")


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean 4 `--` line comments, nested `/- ... -/` block comments, and string literals.

    Newlines are preserved so line numbers remain exact for violation reporting.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("\n")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
            elif ch == "\n":
                out.append("\n")
            i += 1
            continue

        # Normal code state
        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


@dataclass(frozen=True)
class LeanFileAudit:
    rel_path: str
    line_count: int
    has_declaration: bool
    violations: list[dict[str, Any]]
    passed: bool


def audit_lean_file(path: Path, *, base_dir: Path) -> LeanFileAudit:
    """Audit a single Lean 4 file for forbidden tokens outside comments/strings."""
    text = path.read_text(encoding="utf-8")
    stripped = strip_lean_comments_and_strings(text)
    lines = stripped.splitlines()

    violations: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        for match in FORBIDDEN_LEAN_PATTERN.finditer(line):
            violations.append({"line": lineno, "token": match.group(1)})

    has_decl = bool(LEAN_DECL_PATTERN.search(stripped))
    passed = (len(violations) == 0) and has_decl
    return LeanFileAudit(
        rel_path=str(path.relative_to(base_dir).as_posix()),
        line_count=len(text.splitlines()),
        has_declaration=has_decl,
        violations=violations,
        passed=passed,
    )


def audit_all_lean_files(repo_root: Path) -> dict[str, Any]:
    """Recursively audit ALL .lean files under results/."""
    results_dir = repo_root / "results"
    lean_paths = sorted(results_dir.rglob("*.lean"))
    file_audits = [audit_lean_file(p, base_dir=repo_root) for p in lean_paths]

    total_violations = sum(len(fa.violations) for fa in file_audits)
    failed_files = [fa.rel_path for fa in file_audits if not fa.passed]
    passed = (len(file_audits) > 0) and (total_violations == 0) and (len(failed_files) == 0)

    return {
        "files_audited": len(file_audits),
        "total_lines": sum(fa.line_count for fa in file_audits),
        "total_violations": total_violations,
        "failed_files": failed_files,
        "files": [asdict(fa) for fa in file_audits],
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Full Cold-Start Referee Run & Markdown Report Formatter
# ---------------------------------------------------------------------------

def run_full_audit(repo_root: Path, *, dps: int = 50) -> dict[str, Any]:
    """Execute all four independent verification pillars plus self-audit."""
    t0 = time.perf_counter()
    script_path = Path(__file__).resolve()

    zero_shared = audit_zero_shared_code(script_path)
    p1_tuples = verify_tuple_3409_and_subtuple(repo_root)
    p2_barriers = verify_barriers_iv(dps=dps)
    p3_gm = verify_guth_maynard_identities()
    p4_lean = audit_all_lean_files(repo_root)

    elapsed = time.perf_counter() - t0
    overall_passed = (
        zero_shared.passed
        and p1_tuples["passed"]
        and p2_barriers["passed"]
        and p3_gm["passed"]
        and p4_lean["passed"]
    )
    return {
        "overall_passed": overall_passed,
        "elapsed_seconds": round(elapsed, 4),
        "zero_shared_code": asdict(zero_shared),
        "pillar1_tuples": p1_tuples,
        "pillar2_barriers": p2_barriers,
        "pillar3_guth_maynard": p3_gm,
        "pillar4_lean_hygiene": p4_lean,
    }


def format_markdown_report(result: dict[str, Any]) -> str:
    """Format the full cold-start audit result as a publication-grade Markdown report."""
    p1 = result["pillar1_tuples"]
    p2 = result["pillar2_barriers"]
    b20 = p2["barrier_20232"]
    b10_mit = p2["barrier_10000"]["mit_parity"]
    b10_tight = p2["barrier_10000"]["tightened_h3"]
    p3 = result["pillar3_guth_maynard"]
    p4 = result["pillar4_lean_hygiene"]
    zsc = result["zero_shared_code"]

    status = "PASS" if result["overall_passed"] else "FAIL"

    lines = [
        "# Phase 15 Track E2: Cold-Start Zero-Shared-Code Hostile Referee Audit Report",
        "",
        f"- **Overall Verdict:** **{status}**",
        f"- **Referee Script:** `scripts/cold_start_referee.py` (ZERO imports from `hl1_harness`)",
        f"- **AST Self-Audit Imported Modules:** `{', '.join(zsc['imported_modules'])}`",
        f"- **Forbidden Imports / Dynamic Imports:** `{len(zsc['forbidden_imports'])}` / `{len(zsc['dynamic_import_calls'])}`",
        f"- **Interval Precision:** `mpmath.iv` at `{p2['dps']}` decimal digits",
        f"- **Total Wall-Clock Runtime:** `{result['elapsed_seconds']}s`",
        "",
        "---",
        "",
        "## Summary Matrix",
        "",
        "| Audit Pillar | Target / Claim | Independent Cold-Start Result | Verdict |",
        "|:---|:---|:---|:---:|",
        f"| **0. Zero-Shared-Code** | Zero imports from `hl1_harness` | `forbidden_imports=[]`, `dynamic_import_calls=[]` | **{'PASS' if zsc['passed'] else 'FAIL'}** |",
        f"| **1a. Full Tuple** | `tuple-3409.txt` (`k=3,409`, `D=30,634`, 479 primes) | `k={p1['full']['k']}`, `D={p1['full']['diameter']}`, `{p1['full']['primes_checked_count']}` primes, `0` blocking | **{'PASS' if p1['full']['passed'] else 'FAIL'}** |",
        f"| **1b. Subtuple `[0:3408]`** | `tuple-3409[0:3408]` (`k=3,408`, `D=30,628`, 479 primes) | `k={p1['subtuple_3408']['k']}`, `D={p1['subtuple_3408']['diameter']}`, `{p1['subtuple_3408']['primes_checked_count']}` primes, `0` blocking | **{'PASS' if p1['subtuple_3408']['passed'] else 'FAIL'}** |",
        f"| **2a. 20,232 Barrier** | Classical BV standard-simplex (`k >= 2,973`, `D >= 20,232`) | `M_max(2972).b < 8 < M_max(2973).a`, chain `= {b20['explicit_chain_diameter']}` | **{'PASS' if b20['passed'] else 'FAIL'}** |",
        f"| **2b. 10,000 Barrier** | `k_max = 1,498` (tightened) / `1,507` (MIT), `theta_min >= 0.546689` | `k_max={b10_tight['k_max']}`, `theta_min.a = {b10_tight['theta_min_lo'][:12]}` | **{'PASS' if p2['barrier_10000']['passed'] else 'FAIL'}** |",
        f"| **3. Guth–Maynard Identities** | Exact `30/13 -> 17/30`, `15/7`, `2/15`, `1/60`, `47/208` | `{sum(1 for v in p3['checks'].values() if v)}/{len(p3['checks'])}` exact `Fraction` identities verified | **{'PASS' if p3['passed'] else 'FAIL'}** |",
        f"| **4. Lean 4 Hygiene Audit** | Zero `sorry`/`axiom`/`native_decide` across ALL `results/**/*.lean` | `{p4['files_audited']}` files, `{p4['total_lines']}` lines, `{p4['total_violations']}` violations | **{'PASS' if p4['passed'] else 'FAIL'}** |",
        "",
        "---",
        "",
        "## 1. Raw Admissible Tuple Re-Verification (`tuple-3409.txt`)",
        "",
        f"- **Source file:** `{p1['source_file']}`",
        f"- **SHA-256:** `{p1['sha256']}`",
        f"- **Full tuple (`k = {p1['full']['k']}`):** range `[{p1['full']['first_element']}, {p1['full']['last_element']}]`, diameter **`{p1['full']['diameter']}`**, strictly increasing = `{p1['full']['strictly_increasing']}`, all `{p1['full']['primes_checked_count']}` primes $\\le 3,409$ (max prime `{p1['full']['largest_prime_checked']}`) checked, blocking primes = `{p1['full']['blocking_primes']}`, minimum avoided residues = `{p1['full']['min_avoided_residues']}`.",
        f"- **Prefix subtuple `[0:3408]` (`k = {p1['subtuple_3408']['k']}`):** range `[{p1['subtuple_3408']['first_element']}, {p1['subtuple_3408']['last_element']}]`, diameter **`{p1['subtuple_3408']['diameter']}`**, strictly increasing = `{p1['subtuple_3408']['strictly_increasing']}`, all `{p1['subtuple_3408']['primes_checked_count']}` primes $\\le 3,408$ checked, blocking primes = `{p1['subtuple_3408']['blocking_primes']}`.",
        "",
        "---",
        "",
        "## 2. Independent `mpmath.iv` Barrier Verification (`20,232` and `10,000`)",
        "",
        "### 2A. Classical Bombieri–Vinogradov Standard-Simplex Barrier (`20,232`)",
        "",
        "- Polymath8b Corollary 37 cap $M_{\\max}(k) = \\frac{k \\ln k}{k - 1}$ in 50-dps outward-rounded `mpmath.iv`:",
        f"  - $M_{{\\max}}(2972) \\in [{b20['M_max_2972_lo'][:16]},\\; {b20['M_max_2972_hi'][:16]}] < 8$ (`{b20['k_2972_strictly_below_8']}`)",
        f"  - $M_{{\\max}}(2973) \\in [{b20['M_max_2973_lo'][:16]},\\; {b20['M_max_2973_hi'][:16]}] > 8$ (`{b20['k_2973_strictly_above_8']}`)",
        f"- Explicit MIT block chain at $k = 2,973$ ($m = 2,972$ gaps): `6*H(341) + 2*H(342) + 1*H(251) = 6*2322 + 2*2328 + 1644 = {b20['explicit_chain_diameter']}` (DP bound = `{b20['dp_diameter_at_2972_gaps']}`).",
        f"- Enlarged-simplex minimum $\\epsilon$ at $k = 2,305$: $\\epsilon_{{\\min}} \\ge {b20['k_2305_eps_min_lo'][:14]} > 0.0327649$ (`{b20['k_2305_eps_min_gt_0_0327649']}`).",
        "",
        "### 2B. The `10,000` Barrier (`k_max = 1,498`, `theta_min >= 0.546689`)",
        "",
        f"- Exhaustive elementary proofs: $H(2) = 2$ (`{p2['elementary_h2_h3']['H2_eq_2_proved']}`), $H(3) = 6$ (`{p2['elementary_h2_h3']['H3_eq_6_proved']}`).",
        "",
        "| Block Basis | $k_{\\max}(10{,}000)$ | Witness at $k_{\\max}+1$ | $M_{\\max}$ (upper) | $\\theta_{\\min}$ (lower) | $\\epsilon_{\\min}(\\theta=0.50)$ | $\\epsilon_{\\min}(\\theta=0.525)$ |",
        "|:---|---:|:---|---:|---:|---:|---:|",
        f"| MIT + parity | **{b10_mit['k_max']}** | `{b10_mit['witness_chain']}` $\\to$ `{b10_mit['dp_at_k_forbidden']}` | `{b10_mit['M_max_hi'][:11]}` | **`{b10_mit['theta_min_lo'][:11]}`** | `{b10_mit['eps_min_bv_lo'][:11]}` | `{b10_mit['eps_min_stadl_lo'][:11]}` |",
        f"| MIT + $H(3)=6$ | **{b10_tight['k_max']}** | `{b10_tight['witness_chain']}` $\\to$ `{b10_tight['dp_at_k_forbidden']}` | `{b10_tight['M_max_hi'][:11]}` | **`{b10_tight['theta_min_lo'][:11]}`** | `{b10_tight['eps_min_bv_lo'][:11]}` | `{b10_tight['eps_min_stadl_lo'][:11]}` |",
        "",
        "---",
        "",
        "## 3. Exact Rational Guth–Maynard (2024) Zero-Density Identities",
        "",
        "| Identity | Exact Verified Value | Status |",
        "|:---|:---:|:---:|",
    ]
    for name, ok in p3["checks"].items():
        lines.append(f"| `{name}` | exact `Fraction` | **{'PASS' if ok else 'FAIL'}** |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Lean 4 Hygiene Audit (`results/**/*.lean`)",
        "",
        f"- **Files audited:** `{p4['files_audited']}`",
        f"- **Total lines scanned:** `{p4['total_lines']}`",
        f"- **Forbidden tokens checked (outside comments/strings):** `{', '.join(FORBIDDEN_LEAN_TOKENS)}`",
        f"- **Total violations:** `{p4['total_violations']}`",
        f"- **Failed files:** `{p4['failed_files']}`",
        "",
        "<details>",
        f"<summary>Full audited Lean 4 file manifest ({p4['files_audited']} files)</summary>",
        "",
        "| File | Lines | Has Decl | Violations | Status |",
        "|:---|---:|:---:|---:|:---:|",
    ])
    for fa in p4["files"]:
        lines.append(
            f"| `{fa['rel_path']}` | {fa['line_count']} | `{fa['has_declaration']}` | {len(fa['violations'])} | **{'PASS' if fa['passed'] else 'FAIL'}** |"
        )
    lines.extend([
        "",
        "</details>",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent zero-shared-code hostile referee for HL1 Harness."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the repository root (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=50,
        help="Decimal precision for mpmath.iv interval arithmetic (default: 50).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON result to stdout instead of human summary.",
    )
    parser.add_argument(
        "--write-report",
        type=Path,
        default=None,
        help="Optional path to write the Markdown audit report.",
    )
    args = parser.parse_args(argv)

    result = run_full_audit(args.repo_root.resolve(), dps=args.dps)
    if args.write_report is not None:
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(format_markdown_report(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["overall_passed"] else "FAIL"
        p1 = result["pillar1_tuples"]
        p2 = result["pillar2_barriers"]
        p3 = result["pillar3_guth_maynard"]
        p4 = result["pillar4_lean_hygiene"]
        print(f"[cold_start_referee] OVERALL: {status} ({result['elapsed_seconds']}s)")
        print(
            f"  Pillar 1 (Tuples): PASS={p1['passed']} | "
            f"k={p1['full']['k']} D={p1['full']['diameter']} (p={p1['full']['primes_checked_count']}) | "
            f"sub k={p1['subtuple_3408']['k']} D={p1['subtuple_3408']['diameter']}"
        )
        print(
            f"  Pillar 2 (Barriers iv): PASS={p2['passed']} | "
            f"20232={p2['barrier_20232']['explicit_chain_diameter']} | "
            f"k_max(10k)={p2['barrier_10000']['tightened_h3']['k_max']} "
            f"(MIT={p2['barrier_10000']['mit_parity']['k_max']}) | "
            f"theta_min>={p2['barrier_10000']['tightened_h3']['theta_min_lo'][:12]}"
        )
        print(
            f"  Pillar 3 (Guth-Maynard): PASS={p3['passed']} | "
            f"A_max={p3['A_max_GM']} -> theta_ZD={p3['theta_ZD_GM']} (Delta={p3['Delta_GM']})"
        )
        print(
            f"  Pillar 4 (Lean Hygiene): PASS={p4['passed']} | "
            f"files={p4['files_audited']} lines={p4['total_lines']} violations={p4['total_violations']}"
        )

    return 0 if result["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
