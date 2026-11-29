#!/usr/bin/env python3
"""Independent Zero-Shared-Code Hostile Referee v2 (Phase 16B Track 17).

This script intentionally imports NOTHING from ``hl1_harness`` or any project
module. It uses ONLY the Python standard library plus ``mpmath`` to
independently re-verify from raw files and first-principles mathematics:

1. Admissibility & diameter of ``results/classical-bv-30634/tuple-3409.txt``:
   - full tuple ``[0:3409]`` (k = 3,409, diameter 30,634, all 479 primes <= 3,409),
   - ``[0:3408]`` (k = 3,408, diameter 30,628, all 479 primes <= 3,408),
   - ``[2:3409]`` (k = 3,407, diameter 30,612, all 479 primes <= 3,407),
   - ``[2:3408]`` (k = 3,406, diameter 30,606, all 478 primes <= 3,406).
2. Independent 50-dps outward-rounded ``mpmath.iv`` verification of
   Rosser-Schoenfeld (1962) and Dusart (2010) prime-window diameter bounds for:
   - H_4 (k = 11,030,000),
   - H_5 (k = 612,500,000),
   - H_6 (k = 34,200,000,000).
3. Independent exact ``fractions.Fraction`` verification of:
   - 2-parameter Guth-Maynard (2024, Thm 1.1) large-values energy advantage
     ``5/39`` at ``(sigma, eta) = (4/5, 5/6)`` (triple-branch equilibrium
     ``E_GM = 1/3`` vs ``E_{30/13} = 6/13``), plus ``5/63`` at ``(79/105, 5/6)``,
   - Fouvry-Kowalski-Michel (FKM 2015) ternary divisor ``d_3`` dispersion
     exponents ``12/23 = 1/2 + 1/46`` (individual prime q) and
     ``9/17 = 1/2 + 1/34`` (fixed-residue average), plus KMS ``1/32``.
4. Complete Lean 4 hygiene audit (zero ``sorry``, ``axiom``, ``native_decide``,
   ``admit``, ``sorryAx`` outside comments) of ALL ``.lean`` files across
   ``results/phase6`` .. ``results/phase17`` (and all subdirectories of ``results/``).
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

import mpmath
from mpmath import iv, mp

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
TUPLE_3409_REL = Path("results") / "classical-bv-30634" / "tuple-3409.txt"
DEFAULT_REPORT_REL = Path("results") / "phase16" / "cold_start_v2_report.md"

FORBIDDEN_LEAN_TOKENS: tuple[str, ...] = (
    "sorry",
    "axiom",
    "native_decide",
    "admit",
    "sorryAx",
)
_FORBIDDEN_LEAN_RE = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in FORBIDDEN_LEAN_TOKENS) + r")\b"
)


def _frac_str(val: Fraction) -> str:
    return f"{val.numerator}" if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


# ---------------------------------------------------------------------------
# Self-Audit: Zero Shared Code (AST Verification)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroSharedCodeAuditV2:
    script_path: str
    imported_modules: list[str]
    forbidden_imports: list[str]
    dynamic_import_calls: list[str]
    passed: bool


def audit_zero_shared_code(script_path: Path | None = None) -> ZeroSharedCodeAuditV2:
    """AST-verify that this referee script imports ZERO modules from hl1_harness."""
    target = Path(__file__).resolve() if script_path is None else Path(script_path).resolve()
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(target))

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
    return ZeroSharedCodeAuditV2(
        script_path=str(target),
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
            step = p
            start = p * p
            count = ((limit - start) // step) + 1
            is_prime[start : limit + 1 : step] = bytearray(count)
        p += 1
    return [i for i, flag in enumerate(is_prime) if flag]


def load_raw_tuple(path: Path) -> tuple[list[int], str]:
    """Load integer-per-line tuple file and return (values, sha256_hex)."""
    raw = path.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    values: list[int] = []
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            values.append(int(s))
        except ValueError as exc:
            raise ValueError(f"Non-integer on line {lineno} of {path}: {s!r}") from exc
    return values, sha256_hex


@dataclass(frozen=True)
class TupleSliceAudit:
    label: str
    slice_spec: str
    k: int
    expected_k: int
    first_element: int
    last_element: int
    diameter: int
    expected_diameter: int
    strictly_increasing: bool
    primes_checked: int
    expected_primes_checked: int
    largest_prime_checked: int
    blocking_primes: list[int]
    min_avoided_residues: int
    admissible: bool
    passed: bool


def verify_tuple_slice(
    values: list[int],
    *,
    label: str,
    slice_spec: str,
    expected_k: int,
    expected_diameter: int,
    expected_primes_checked: int,
) -> TupleSliceAudit:
    """Independently check strict monotonicity, diameter, and admissibility for all p <= k."""
    k = len(values)
    strictly_increasing = all(values[i] < values[i + 1] for i in range(k - 1))
    diameter = values[-1] - values[0]
    primes = sieve_primes_up_to(k)

    blocking: list[int] = []
    min_avoided = k + 1
    for p in primes:
        seen = bytearray(p)
        distinct = 0
        for v in values:
            r = v % p
            if not seen[r]:
                seen[r] = 1
                distinct += 1
                if distinct == p:
                    blocking.append(p)
                    break
        avoided = p - distinct
        if avoided < min_avoided:
            min_avoided = avoided

    admissible = strictly_increasing and len(blocking) == 0
    passed = (
        admissible
        and k == expected_k
        and diameter == expected_diameter
        and len(primes) == expected_primes_checked
    )
    return TupleSliceAudit(
        label=label,
        slice_spec=slice_spec,
        k=k,
        expected_k=expected_k,
        first_element=values[0],
        last_element=values[-1],
        diameter=diameter,
        expected_diameter=expected_diameter,
        strictly_increasing=strictly_increasing,
        primes_checked=len(primes),
        expected_primes_checked=expected_primes_checked,
        largest_prime_checked=primes[-1] if primes else 0,
        blocking_primes=blocking,
        min_avoided_residues=min_avoided,
        admissible=admissible,
        passed=passed,
    )


def run_pillar1_tuples(repo_root: Path) -> tuple[str, list[TupleSliceAudit]]:
    """Independently verify full tuple-3409.txt and slices [0:3408], [2:3409], [2:3408]."""
    tuple_path = repo_root / TUPLE_3409_REL
    raw_vals, sha256_hex = load_raw_tuple(tuple_path)

    slices = [
        ("tuple-3409 full", "[0:3409]", raw_vals, 3409, 30634, 479),
        ("tuple-3409 prefix [0:3408]", "[0:3408]", raw_vals[0:3408], 3408, 30628, 479),
        ("tuple-3409 suffix [2:3409]", "[2:3409]", raw_vals[2:3409], 3407, 30612, 479),
        ("tuple-3409 interior [2:3408]", "[2:3408]", raw_vals[2:3408], 3406, 30606, 478),
    ]
    audits = [
        verify_tuple_slice(
            sub,
            label=lbl,
            slice_spec=spec,
            expected_k=ek,
            expected_diameter=ed,
            expected_primes_checked=ep,
        )
        for lbl, spec, sub, ek, ed, ep in slices
    ]
    return sha256_hex, audits


# ---------------------------------------------------------------------------
# Pillar 2: Independent 50-dps mpmath.iv Dusart (2010) & RS (1962) Diameter Bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrimeWindowDiameterAudit:
    label: str
    k: int
    dps: int
    rs_pi_k_upper: int
    rs_diameter_upper: int
    expected_rs_diameter: int
    dusart_pi_k_upper: int
    dusart_diameter_upper: int
    expected_dusart_diameter: int
    dusart_strictly_tighter: bool
    passed: bool


def independent_rs1962_diameter_iv(k: int, *, dps: int = 50) -> tuple[int, int]:
    """Independent 50-dps outward-rounded Rosser-Schoenfeld (1962) diameter upper bound.

    Uses:
      - RS (1962, Thm 1): pi(k) < 1.25506 * k / ln(k) for k >= 2
      - RS (1962, Thm 3): p_n < n * (ln(n) + ln(ln(n))) for n >= 6
    """
    old_iv_dps = iv.dps
    old_mp_dps = mp.dps
    iv.dps = max(50, int(dps))
    mp.dps = max(60, int(dps) + 10)
    try:
        k_iv = iv.mpf(k)
        c_rs = iv.mpf(125506) / iv.mpf(100000)
        pi_iv = c_rs * k_iv / iv.log(k_iv)
        pi_upper = int(mpmath.ceil(pi_iv.b))

        n = k + pi_upper
        n_iv = iv.mpf(n)
        ln_n = iv.log(n_iv)
        p_n_iv = n_iv * (ln_n + iv.log(ln_n))
        p_n_upper = int(mpmath.ceil(p_n_iv.b))
        return pi_upper, p_n_upper - (k + 1)
    finally:
        iv.dps = old_iv_dps
        mp.dps = old_mp_dps


def independent_dusart2010_diameter_iv(k: int, *, dps: int = 50) -> tuple[int, int]:
    """Independent 50-dps outward-rounded Dusart (2010) diameter upper bound.

    Uses:
      - Dusart (2010, Thm 6.9): pi(k) <= (k / ln k) * (1 + 1.2762 / ln k) for k > 1
      - Dusart (2010, Prop 6.6): p_n <= n * (ln n + ln ln n - 1 + (ln ln n - 2) / ln n)
        for n >= 688,383.
    """
    if k < 688_383:
        raise ValueError(f"Dusart (2010) Proposition 6.6 requires k >= 688,383 (got {k}).")
    old_iv_dps = iv.dps
    old_mp_dps = mp.dps
    iv.dps = max(50, int(dps))
    mp.dps = max(60, int(dps) + 10)
    try:
        k_iv = iv.mpf(k)
        ln_k = iv.log(k_iv)
        c_du = iv.mpf(12762) / iv.mpf(10000)
        pi_iv = (k_iv / ln_k) * (iv.mpf(1) + c_du / ln_k)
        pi_upper = int(mpmath.ceil(pi_iv.b))

        n = k + pi_upper
        n_iv = iv.mpf(n)
        ln_n = iv.log(n_iv)
        ln_ln_n = iv.log(ln_n)
        p_n_iv = n_iv * (ln_n + ln_ln_n - iv.mpf(1) + (ln_ln_n - iv.mpf(2)) / ln_n)
        p_n_upper = int(mpmath.ceil(p_n_iv.b))
        return pi_upper, p_n_upper - (k + 1)
    finally:
        iv.dps = old_iv_dps
        mp.dps = old_mp_dps


def run_pillar2_higher_gaps(*, dps: int = 50) -> list[PrimeWindowDiameterAudit]:
    """Independently re-verify H_4, H_5, H_6 Dusart (2010) & RS (1962) diameter bounds at 50 dps."""
    targets = [
        ("H_4 (m=5)", 11_030_000, 215_725_620, 202_117_076),
        ("H_5 (m=6)", 612_500_000, 14_546_294_065, 13_792_200_895),
        ("H_6 (m=7)", 34_200_000_000, 954_844_516_686, 912_763_750_397),
    ]
    results: list[PrimeWindowDiameterAudit] = []
    for label, k, exp_rs, exp_du in targets:
        rs_pi, rs_diam = independent_rs1962_diameter_iv(k, dps=dps)
        du_pi, du_diam = independent_dusart2010_diameter_iv(k, dps=dps)
        tighter = du_diam < rs_diam
        passed = tighter and (rs_diam == exp_rs) and (du_diam == exp_du)
        results.append(
            PrimeWindowDiameterAudit(
                label=label,
                k=k,
                dps=dps,
                rs_pi_k_upper=rs_pi,
                rs_diameter_upper=rs_diam,
                expected_rs_diameter=exp_rs,
                dusart_pi_k_upper=du_pi,
                dusart_diameter_upper=du_diam,
                expected_dusart_diameter=exp_du,
                dusart_strictly_tighter=tighter,
                passed=passed,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Pillar 3: Independent Exact Fraction Verification of 2-Param GM & FKM d_3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactRationalIdentityCheck:
    name: str
    computed: str
    expected: str
    passed: bool
    detail: str


def _gm_2param_energy(sigma: Fraction, eta: Fraction) -> tuple[Fraction, tuple[Fraction, Fraction, Fraction]]:
    """Exact Guth-Maynard (2024, Thm 1.1) 2-parameter large-values energy exponent.

    R << T^{o(1)} (N^{2 - 2*sigma} + N^{18/5 - 4*sigma} + T * N^{12/5 - 4*sigma}),
    with N = T^eta:
        E_GM(sigma, eta) = max(eta*(2 - 2*sigma), eta*(18/5 - 4*sigma), 1 + eta*(12/5 - 4*sigma)).
    """
    b1 = eta * (Fraction(2, 1) - Fraction(2, 1) * sigma)
    b2 = eta * (Fraction(18, 5) - Fraction(4, 1) * sigma)
    b3 = Fraction(1, 1) + eta * (Fraction(12, 5) - Fraction(4, 1) * sigma)
    return max(b1, b2, b3), (b1, b2, b3)


def _global_30_13_energy(sigma: Fraction) -> Fraction:
    """Global Guth-Maynard A_max = 30/13 zero-density envelope: (30/13) * (1 - sigma)."""
    return Fraction(30, 13) * (Fraction(1, 1) - sigma)


def run_pillar3_exact_identities() -> list[ExactRationalIdentityCheck]:
    """Independently verify 2-parameter GM advantage (5/39, 5/63) and FKM d_3 (12/23, 9/17)."""
    checks: list[ExactRationalIdentityCheck] = []

    # 1. Peak 2-param GM advantage at (sigma, eta) = (4/5, 5/6): triple-branch equilibrium = 1/3
    e_gm_peak, branches = _gm_2param_energy(Fraction(4, 5), Fraction(5, 6))
    e_30_13_peak = _global_30_13_energy(Fraction(4, 5))
    adv_peak = e_30_13_peak - e_gm_peak
    triple_eq = branches[0] == branches[1] == branches[2] == Fraction(1, 3)

    checks.append(
        ExactRationalIdentityCheck(
            name="GM_2param_triple_equilibrium_(4/5,5/6)",
            computed=_frac_str(e_gm_peak),
            expected="1/3",
            passed=triple_eq and e_gm_peak == Fraction(1, 3),
            detail=(
                f"branches=({_frac_str(branches[0])}, {_frac_str(branches[1])}, "
                f"{_frac_str(branches[2])}), E_30/13(4/5)={_frac_str(e_30_13_peak)}"
            ),
        )
    )
    checks.append(
        ExactRationalIdentityCheck(
            name="GM_2param_max_advantage_(4/5,5/6)",
            computed=_frac_str(adv_peak),
            expected="5/39",
            passed=adv_peak == Fraction(5, 39),
            detail=f"6/13 - 1/3 = {_frac_str(adv_peak)} (~{float(adv_peak):.8f})",
        )
    )

    # 2. Simultaneous GM-vs-(30/13 & Huxley) advantage at (79/105, 5/6): 5/63
    e_gm_both, _ = _gm_2param_energy(Fraction(79, 105), Fraction(5, 6))
    e_30_13_both = _global_30_13_energy(Fraction(79, 105))
    adv_both = e_30_13_both - e_gm_both
    checks.append(
        ExactRationalIdentityCheck(
            name="GM_2param_advantage_vs_both_(79/105,5/6)",
            computed=_frac_str(adv_both),
            expected="5/63",
            passed=(e_gm_both == Fraction(31, 63) and adv_both == Fraction(5, 63)),
            detail=f"E_30/13={_frac_str(e_30_13_both)}, E_GM={_frac_str(e_gm_both)}, diff={_frac_str(adv_both)}",
        )
    )

    # 3. Additional GM 2-param exact grid points: (7/10, 5/6) -> 1/39, (3/4, 5/6) -> 1/13
    adv_7_10 = _global_30_13_energy(Fraction(7, 10)) - _gm_2param_energy(Fraction(7, 10), Fraction(5, 6))[0]
    adv_3_4 = _global_30_13_energy(Fraction(3, 4)) - _gm_2param_energy(Fraction(3, 4), Fraction(5, 6))[0]
    checks.append(
        ExactRationalIdentityCheck(
            name="GM_2param_advantage_(7/10,5/6)_and_(3/4,5/6)",
            computed=f"({_frac_str(adv_7_10)}, {_frac_str(adv_3_4)})",
            expected="(1/39, 1/13)",
            passed=(adv_7_10 == Fraction(1, 39) and adv_3_4 == Fraction(1, 13)),
            detail="Exact Fraction advantage at (7/10, 5/6) and (3/4, 5/6)",
        )
    )

    # 4. FKM (2015) ternary divisor d_3(n) exact dispersion exponents
    fkm_indiv = Fraction(1, 2) + Fraction(1, 46)
    fkm_avg = Fraction(1, 2) + Fraction(1, 34)
    fi_1985 = Fraction(1, 2) + Fraction(1, 230)
    hb_1986 = Fraction(1, 2) + Fraction(1, 82)
    kms_half = Fraction(1, 8) * (Fraction(1, 2) + Fraction(1, 2) - Fraction(3, 4))

    checks.append(
        ExactRationalIdentityCheck(
            name="FKM_2015_d3_individual_prime_q",
            computed=_frac_str(fkm_indiv),
            expected="12/23",
            passed=fkm_indiv == Fraction(12, 23),
            detail=f"1/2 + 1/46 = {_frac_str(fkm_indiv)} (~{float(fkm_indiv):.8f})",
        )
    )
    checks.append(
        ExactRationalIdentityCheck(
            name="FKM_2015_d3_fixed_residue_avg",
            computed=_frac_str(fkm_avg),
            expected="9/17",
            passed=fkm_avg == Fraction(9, 17),
            detail=f"1/2 + 1/34 = {_frac_str(fkm_avg)} (~{float(fkm_avg):.8f})",
        )
    )
    checks.append(
        ExactRationalIdentityCheck(
            name="FKM_d3_hierarchy_and_KMS_1/32",
            computed=f"{_frac_str(fi_1985)} < {_frac_str(hb_1986)} < {_frac_str(fkm_indiv)} < {_frac_str(fkm_avg)} | KMS={_frac_str(kms_half)}",
            expected="58/115 < 21/41 < 12/23 < 9/17 | KMS=1/32",
            passed=(
                fi_1985 == Fraction(58, 115)
                and hb_1986 == Fraction(21, 41)
                and Fraction(1, 2) < fi_1985 < hb_1986 < fkm_indiv < fkm_avg < Fraction(4, 7) < Fraction(3, 5)
                and (fkm_avg - fkm_indiv) == Fraction(3, 391)
                and kms_half == Fraction(1, 32)
            ),
            detail=f"9/17 - 12/23 = {_frac_str(fkm_avg - fkm_indiv)}, KMS(1/2, 1/2) = {_frac_str(kms_half)}",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# Pillar 4: Complete Lean 4 Hygiene Audit Across results/ (phase6..phase17)
# ---------------------------------------------------------------------------


def strip_lean_comments(source: str) -> str:
    """Strip Lean 4 `-- ...` line comments and nested `/- ... -/` block comments."""
    out: list[str] = []
    i = 0
    n = len(source)
    depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


@dataclass(frozen=True)
class LeanFileHygieneAudit:
    rel_path: str
    phase_bucket: str
    line_count: int
    sha256_prefix: str
    forbidden_hits: list[str]
    passed: bool


def run_pillar4_lean_hygiene(repo_root: Path) -> list[LeanFileHygieneAudit]:
    """Scan ALL .lean files under results/ (including phase6..phase17) for forbidden tokens."""
    results_dir = repo_root / "results"
    lean_files = sorted(results_dir.rglob("*.lean"))
    audits: list[LeanFileHygieneAudit] = []

    for lf in lean_files:
        raw_bytes = lf.read_bytes()
        sha_pref = hashlib.sha256(raw_bytes).hexdigest()[:12]
        text = raw_bytes.decode("utf-8")
        cleaned = strip_lean_comments(text)
        rel = lf.relative_to(repo_root).as_posix()
        parts = lf.relative_to(results_dir).parts
        bucket = parts[0] if parts else "results"

        hits: list[str] = []
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            for match in _FORBIDDEN_LEAN_RE.finditer(line):
                hits.append(f"L{lineno}:{match.group(1)}")

        audits.append(
            LeanFileHygieneAudit(
                rel_path=rel,
                phase_bucket=bucket,
                line_count=len(text.splitlines()),
                sha256_prefix=sha_pref,
                forbidden_hits=hits,
                passed=len(hits) == 0,
            )
        )
    return audits


# ---------------------------------------------------------------------------
# Unified Report & CLI
# ---------------------------------------------------------------------------


@dataclass
class ColdStartRefereeV2Report:
    zero_shared_code: ZeroSharedCodeAuditV2
    tuple_3409_sha256: str
    tuple_audits: list[TupleSliceAudit]
    higher_gap_audits: list[PrimeWindowDiameterAudit]
    identity_checks: list[ExactRationalIdentityCheck]
    lean_audits: list[LeanFileHygieneAudit]
    all_passed: bool
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "zero_shared_code": asdict(self.zero_shared_code),
            "tuple_3409_sha256": self.tuple_3409_sha256,
            "tuple_audits": [asdict(a) for a in self.tuple_audits],
            "higher_gap_audits": [asdict(a) for a in self.higher_gap_audits],
            "identity_checks": [asdict(c) for c in self.identity_checks],
            "lean_audits": [asdict(a) for a in self.lean_audits],
            "lean_files_count": len(self.lean_audits),
            "lean_total_violations": sum(len(a.forbidden_hits) for a in self.lean_audits),
            "all_passed": self.all_passed,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }

    def render_markdown(self) -> str:
        lines: list[str] = [
            "# Phase 16B Track 17: Independent Zero-Shared-Code Cold-Start Hostile Referee v2 Report",
            "",
            f"- **Overall Verdict**: **{'PASS (ALL PILLARS VERIFIED)' if self.all_passed else 'FAIL'}**",
            f"- **Zero-Shared-Code AST Audit**: `passed={self.zero_shared_code.passed}`, "
            f"`forbidden_imports={self.zero_shared_code.forbidden_imports}`, "
            f"`imported_modules={self.zero_shared_code.imported_modules}`.",
            f"- **Elapsed Time**: `{self.elapsed_seconds:.3f}s`.",
            "",
            "---",
            "",
            "## Pillar 1: Independent Tuple Admissibility & Diameter Audit (`tuple-3409.txt`)",
            "",
            f"- Raw file SHA-256: `{self.tuple_3409_sha256}`",
            "",
            "| Slice | Spec | $k$ | Diameter | Primes Checked ($p \\le k$) | Blocking Primes | Min Avoided | Verdict |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for a in self.tuple_audits:
            lines.append(
                f"| `{a.label}` | `{a.slice_spec}` | {a.k:,} | **{a.diameter:,}** "
                f"| {a.primes_checked} (max {a.largest_prime_checked}) "
                f"| {len(a.blocking_primes)} | {a.min_avoided_residues} "
                f"| **{'PASS' if a.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## Pillar 2: Independent 50-dps `mpmath.iv` Dusart (2010) & RS (1962) Diameter Bounds",
                "",
                "| Gap | $k$ | Precision | RS (1962) Diameter Upper | Dusart (2010) Diameter Upper | Dusart < RS | Verdict |",
                "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for h in self.higher_gap_audits:
            lines.append(
                f"| `{h.label}` | {h.k:,} | {h.dps} dps | {h.rs_diameter_upper:,} "
                f"| **{h.dusart_diameter_upper:,}** | `{h.dusart_strictly_tighter}` "
                f"| **{'PASS' if h.passed else 'FAIL'}** |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## Pillar 3: Independent Exact `Fraction` Verification (2-Param GM & FKM $d_3$)",
                "",
                "| Identity | Computed | Expected | Detail | Verdict |",
                "| :--- | :---: | :---: | :--- | :---: |",
            ]
        )
        for c in self.identity_checks:
            lines.append(
                f"| `{c.name}` | `{c.computed}` | `{c.expected}` | {c.detail} "
                f"| **{'PASS' if c.passed else 'FAIL'}** |"
            )

        total_lean = len(self.lean_audits)
        total_violations = sum(len(a.forbidden_hits) for a in self.lean_audits)
        buckets = sorted({a.phase_bucket for a in self.lean_audits})
        lines.extend(
            [
                "",
                "---",
                "",
                "## Pillar 4: Complete Lean 4 Hygiene Audit (`results/` across `phase6..phase17`)",
                "",
                f"- **Total `.lean` Files Audited**: `{total_lean}` across `{buckets}`",
                f"- **Forbidden Tokens Checked (outside comments)**: `{list(FORBIDDEN_LEAN_TOKENS)}`",
                f"- **Total Violations**: **`{total_violations}`**",
                "",
                "| File | Bucket | Lines | SHA-256 (12) | Violations | Verdict |",
                "| :--- | :--- | ---: | :---: | ---: | :---: |",
            ]
        )
        for la in self.lean_audits:
            lines.append(
                f"| `{la.rel_path}` | `{la.phase_bucket}` | {la.line_count} "
                f"| `{la.sha256_prefix}` | {len(la.forbidden_hits)} "
                f"| **{'PASS' if la.passed else 'FAIL'}** |"
            )

        return "\n".join(lines) + "\n"


def run_cold_start_referee_v2(
    repo_root: Path | None = None,
    *,
    dps: int = 50,
    write_report: bool = False,
    report_path: Path | None = None,
) -> ColdStartRefereeV2Report:
    """Execute all 4 independent hostile-referee pillars and return the full report."""
    t0 = time.perf_counter()
    root = REPO_ROOT_DEFAULT if repo_root is None else Path(repo_root).resolve()

    zsc = audit_zero_shared_code(Path(__file__).resolve())
    sha256_hex, tuple_audits = run_pillar1_tuples(root)
    higher_gap_audits = run_pillar2_higher_gaps(dps=dps)
    identity_checks = run_pillar3_exact_identities()
    lean_audits = run_pillar4_lean_hygiene(root)

    all_ok = (
        zsc.passed
        and all(a.passed for a in tuple_audits)
        and all(h.passed for h in higher_gap_audits)
        and all(c.passed for c in identity_checks)
        and len(lean_audits) > 0
        and all(la.passed for la in lean_audits)
    )
    elapsed = time.perf_counter() - t0

    report = ColdStartRefereeV2Report(
        zero_shared_code=zsc,
        tuple_3409_sha256=sha256_hex,
        tuple_audits=tuple_audits,
        higher_gap_audits=higher_gap_audits,
        identity_checks=identity_checks,
        lean_audits=lean_audits,
        all_passed=all_ok,
        elapsed_seconds=elapsed,
    )

    if write_report:
        target = (root / DEFAULT_REPORT_REL) if report_path is None else Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.render_markdown(), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent Cold-Start Hostile Referee v2")
    parser.add_argument("--write-report", action="store_true", help="Write Markdown report")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    parser.add_argument("--dps", type=int, default=50, help="mpmath.iv precision in digits")
    args = parser.parse_args(argv)

    rep = run_cold_start_referee_v2(dps=args.dps, write_report=args.write_report)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(
            f"Cold-Start Referee v2: all_passed={rep.all_passed} "
            f"(tuples={len(rep.tuple_audits)}, gaps={len(rep.higher_gap_audits)}, "
            f"identities={len(rep.identity_checks)}, lean_files={len(rep.lean_audits)}, "
            f"elapsed={rep.elapsed_seconds:.3f}s)"
        )
    return 0 if rep.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
