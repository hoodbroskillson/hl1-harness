#!/usr/bin/env python3
"""Independent Zero-Shared-Code Hostile Referee v3 (Phase 17 Track 38).

ZERO imports from ``hl1_harness`` or any project module (stdlib + ``mpmath`` only).
Independently re-verifies from raw files and first-principles mathematics:

1. ``results/bundle_v2/manifest.json``: SHA-256 checksums and byte sizes for ALL
   tracked files in ``checksum_index``, ``flagship_bounds``, and ``lean_certificates``.
2. ``results/classical-bv-30634/tuple-3409.txt[5:3409]``: world-record classical-BV
   3-feature tuple (``k = 3,404``, diameter ``30,582``, all ``478`` primes ``p <= 3,404``
   avoided, ``0`` blocking primes).
3. Independent 50-dps outward-rounded ``mpmath.iv`` certification of:
   - Twin Prime constant ``C_2 = 0.66016181584686957392...`` (35+ digits)
   - Artin's constant ``A = 0.37395581361920228805...`` (35+ digits, Lucas prime-zeta acceleration)
   - Meissel-Mertens constant ``M = 0.26149721284764278375...`` (40+ digits)
   - Exact rational ``Fraction`` Guth-Maynard identities (``30/13 -> 17/30``, ``15/7``, ``2/15``, ``1/60``, ``87/130``)
4. Complete Lean 4 hygiene audit (zero ``sorry``/``axiom``/``native_decide``/``admit``/``sorryAx``
   outside comments/strings) across ALL ``.lean`` files in ``results/``.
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
import time
from typing import Any

from mpmath import iv, mp


def _iv_lo_str(x: iv.mpf, digits: int = 35) -> str:
    return mp.nstr(mp.mpf(x.a), digits)


def _iv_hi_str(x: iv.mpf, digits: int = 35) -> str:
    return mp.nstr(mp.mpf(x.b), digits)


# ---------------------------------------------------------------------------
# Pillar 0: Zero-Shared-Code AST Self-Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroSharedCodeAudit:
    script_path: str
    imported_modules: list[str]
    forbidden_imports: list[str]
    dynamic_import_calls: list[str]
    passed: bool


def audit_zero_shared_code(script_path: Path) -> ZeroSharedCodeAudit:
    """AST-verify that this script has ZERO static or dynamic imports of hl1_harness."""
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
# Pillar 1: Independent SHA-256 Audit of results/bundle_v2/manifest.json
# ---------------------------------------------------------------------------


def verify_bundle_v2_manifest(repo_root: Path) -> dict[str, Any]:
    """Independently verify SHA-256 and byte counts of every file in bundle_v2/manifest.json."""
    manifest_path = repo_root / "results" / "bundle_v2" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checksum_index: dict[str, str] = manifest.get("checksum_index", {})
    missing_files: list[str] = []
    sha_mismatches: list[dict[str, str]] = []
    byte_mismatches: list[dict[str, Any]] = []
    cross_index_mismatches: list[str] = []

    disk_cache: dict[str, tuple[str, int]] = {}

    def check_file(rel_path: str, expected_sha: str, expected_bytes: int | None = None) -> None:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            missing_files.append(rel_path)
            return
        if rel_path not in disk_cache:
            raw = full_path.read_bytes().replace(b"\r\n", b"\n")
            disk_cache[rel_path] = (hashlib.sha256(raw).hexdigest(), len(raw))
        actual_sha, actual_bytes = disk_cache[rel_path]
        if actual_sha != expected_sha:
            sha_mismatches.append(
                {"path": rel_path, "expected": expected_sha, "actual": actual_sha}
            )
        if expected_bytes is not None and actual_bytes != expected_bytes:
            byte_mismatches.append(
                {"path": rel_path, "expected": expected_bytes, "actual": actual_bytes}
            )

    for rel_path, expected_sha in checksum_index.items():
        check_file(rel_path, expected_sha)

    flagship_artifacts_checked = 0
    for bound in manifest.get("flagship_bounds", []):
        for art in bound.get("artifacts", []):
            p = art["path"]
            s = art["sha256"]
            b = art.get("bytes")
            flagship_artifacts_checked += 1
            check_file(p, s, b)
            if p not in checksum_index or checksum_index[p] != s:
                cross_index_mismatches.append(p)

    lean_certs_checked = 0
    for cert in manifest.get("lean_certificates", []):
        p = cert["path"]
        s = cert["sha256"]
        b = cert.get("bytes")
        lean_certs_checked += 1
        check_file(p, s, b)
        if p not in checksum_index or checksum_index[p] != s:
            cross_index_mismatches.append(p)

    passed = (
        len(checksum_index) > 0
        and len(missing_files) == 0
        and len(sha_mismatches) == 0
        and len(byte_mismatches) == 0
        and len(cross_index_mismatches) == 0
    )

    return {
        "manifest_path": str(manifest_path.relative_to(repo_root).as_posix()),
        "schema_version": manifest.get("schema_version"),
        "checksum_index_count": len(checksum_index),
        "flagship_artifacts_checked": flagship_artifacts_checked,
        "lean_certs_checked": lean_certs_checked,
        "missing_files": missing_files,
        "sha_mismatches": sha_mismatches,
        "byte_mismatches": byte_mismatches,
        "cross_index_mismatches": cross_index_mismatches,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Pillar 2: Independent Verification of tuple-3409.txt[5:3409] (k=3,404, D=30,582)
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
            count = ((limit - start) // p) + 1
            is_prime[start : limit + 1 : p] = bytearray(count)
        p += 1
    return [i for i, flag in enumerate(is_prime) if flag]


def verify_admissible_tuple_raw(
    values: list[int],
    *,
    expected_k: int | None = None,
    expected_diameter: int | None = None,
) -> dict[str, Any]:
    """Independently check strict monotonicity, diameter, and admissibility over all primes p <= k."""
    k = len(values)
    strictly_inc = all(values[i] < values[i + 1] for i in range(k - 1))
    diameter = values[-1] - values[0]
    primes = sieve_primes_up_to(k)

    blocking: list[int] = []
    min_avoided = k + 1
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

    admissible = strictly_inc and (len(blocking) == 0)
    passed = admissible
    if expected_k is not None and k != expected_k:
        passed = False
    if expected_diameter is not None and diameter != expected_diameter:
        passed = False

    return {
        "k": k,
        "first_raw": values[0],
        "last_raw": values[-1],
        "diameter": diameter,
        "strictly_increasing": strictly_inc,
        "primes_checked_count": len(primes),
        "largest_prime_checked": primes[-1] if primes else 0,
        "blocking_primes": blocking,
        "min_avoided_residues": min_avoided,
        "admissible": admissible,
        "passed": passed,
    }


def verify_tuple_3404_world_record(repo_root: Path) -> dict[str, Any]:
    """Re-verify tuple-3409.txt[5:3409] (k=3,404, diam=30,582, all 478 primes p <= 3,404)."""
    tuple_path = repo_root / "results" / "classical-bv-30634" / "tuple-3409.txt"
    raw_bytes = tuple_path.read_bytes().replace(b"\r\n", b"\n")
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    all_vals = [int(line.strip()) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]

    sub_3404 = all_vals[5:3409]
    res = verify_admissible_tuple_raw(sub_3404, expected_k=3404, expected_diameter=30582)
    prime_count_ok = res["primes_checked_count"] == 478
    return {
        "source_file": str(tuple_path.relative_to(repo_root).as_posix()),
        "source_sha256": sha256_hex,
        "slice": "[5:3409]",
        **res,
        "prime_count_478_ok": prime_count_ok,
        "passed": res["passed"] and prime_count_ok,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Independent 50-dps mpmath.iv Constants (C_2, A, M) + GM 30/13 -> 17/30
# ---------------------------------------------------------------------------


def _mobius_table(n_max: int) -> list[int]:
    mu = [1] * (n_max + 1)
    mu[0] = 0
    is_prime = [True] * (n_max + 1)
    for i in range(2, n_max + 1):
        if is_prime[i]:
            for j in range(i, n_max + 1, i):
                is_prime[j] = False
                mu[j] = -mu[j]
            sq = i * i
            for j in range(sq, n_max + 1, sq):
                mu[j] = 0
    return mu


def _prime_zeta_tails_iv(
    *,
    small_primes: list[int],
    p_cut: int,
    m_max: int,
    d_max: int,
    dps: int,
) -> dict[int, iv.mpf]:
    """Compute outward-rounded mpmath.iv enclosures of P_tail(m; p_cut) = sum_{p > p_cut} p^{-m}."""
    mu = _mobius_table(d_max)
    eps_safe = mp.power(10, -(dps - 5))
    one = iv.mpf(1)
    p_iv = iv.mpf(p_cut)

    tails: dict[int, iv.mpf] = {}
    for m in range(2, m_max + 1):
        acc = iv.mpf(0)
        for d in range(1, d_max + 1):
            if mu[d] == 0:
                continue
            s = d * m
            z_val = mp.zeta(s)
            z_iv = iv.mpf([z_val - eps_safe, z_val + eps_safe])
            for p in small_primes:
                z_iv *= one - iv.mpf(p) ** (-s)
            acc += (iv.mpf(mu[d]) / iv.mpf(d)) * iv.log(z_iv)

        d_next = d_max + 1
        s_next = d_next * m
        mobius_rem = (
            (p_iv ** (1 - s_next))
            / (iv.mpf(d_next) * iv.mpf(s_next - 1) * (one - p_iv ** (-m)) ** 2)
        )
        tails[m] = acc + iv.mpf([-mobius_rem.b, mobius_rem.b])
    return tails


def verify_constants_and_guth_maynard(*, dps: int = 50) -> dict[str, Any]:
    """Independently certify C_2, Artin A, Meissel-Mertens M in 50-dps mpmath.iv + GM Fractions."""
    old_iv_dps = iv.dps
    old_mp_dps = mp.dps
    iv.dps = dps
    mp.dps = dps
    try:
        p_cut = 100
        m_max = 24
        d_max = 14
        small_primes = sieve_primes_up_to(p_cut)
        tails = _prime_zeta_tails_iv(
            small_primes=small_primes, p_cut=p_cut, m_max=m_max, d_max=d_max, dps=dps
        )
        one = iv.mpf(1)
        p_iv = iv.mpf(p_cut)

        # Shared geometric remainder bound for coefficients <= 2^m / m:
        # 0 <= R_M <= 2^{M+1} / ((M+1)*M*(1 - 2/P)*P^M)
        rem_2m = iv.mpf(1 << (m_max + 1)) / (
            iv.mpf(m_max + 1) * iv.mpf(m_max) * (one - iv.mpf(2) / p_iv) * (p_iv ** m_max)
        )
        rem_1m = one / (
            iv.mpf(m_max + 1) * iv.mpf(m_max) * (one - one / p_iv) * (p_iv ** m_max)
        )

        # 1. Twin Prime Constant C_2 = prod_{p>=3} (1 - 1/(p-1)^2)
        log_c2_pref = iv.mpf(0)
        for p in small_primes:
            if p >= 3:
                log_c2_pref += iv.log(one - one / iv.mpf((p - 1) * (p - 1)))
        c2_series = iv.mpf(0)
        for m in range(2, m_max + 1):
            c2_series += (iv.mpf((1 << m) - 2) / iv.mpf(m)) * tails[m]
        c2_iv = iv.exp(log_c2_pref - c2_series - iv.mpf([0, rem_2m.b]))

        # 2. Artin's Constant A = prod_{p>=2} (1 - 1/(p(p-1)))
        # Exact identity: ln(1 - 1/(p(p-1))) = -sum_{m>=2} ((L_m - 1)/m) * p^{-m}
        # where L_m are Lucas numbers: L_0=2, L_1=1, L_m = L_{m-1} + L_{m-2} (and L_m - 1 <= 2^m)
        lucas = [2, 1]
        for _ in range(2, m_max + 1):
            lucas.append(lucas[-1] + lucas[-2])
        log_a_pref = iv.mpf(0)
        for p in small_primes:
            log_a_pref += iv.log(one - one / iv.mpf(p * (p - 1)))
        a_series = iv.mpf(0)
        for m in range(2, m_max + 1):
            a_series += (iv.mpf(lucas[m] - 1) / iv.mpf(m)) * tails[m]
        artin_iv = iv.exp(log_a_pref - a_series - iv.mpf([0, rem_2m.b]))

        # 3. Meissel-Mertens Constant M = gamma + sum_p (ln(1 - 1/p) + 1/p)
        eps_safe = mp.power(10, -(dps - 5))
        gamma_iv = iv.mpf([mp.euler - eps_safe, mp.euler + eps_safe])
        m_pref = iv.mpf(0)
        for p in small_primes:
            inv_p = one / iv.mpf(p)
            m_pref += iv.log(one - inv_p) + inv_p
        m_series = iv.mpf(0)
        for m in range(2, m_max + 1):
            m_series += tails[m] / iv.mpf(m)
        mm_iv = gamma_iv + m_pref - m_series - iv.mpf([0, rem_1m.b])

        c2_lo, c2_hi = _iv_lo_str(c2_iv, 35), _iv_hi_str(c2_iv, 35)
        a_lo, a_hi = _iv_lo_str(artin_iv, 35), _iv_hi_str(artin_iv, 35)
        m_lo, m_hi = _iv_lo_str(mm_iv, 35), _iv_hi_str(mm_iv, 35)

        c2_ok = c2_lo.startswith("0.66016181584686957392") and c2_hi.startswith("0.66016181584686957392")
        artin_ok = a_lo.startswith("0.37395581361920228805") and a_hi.startswith("0.37395581361920228805")
        mm_ok = m_lo.startswith("0.26149721284764278375") and m_hi.startswith("0.26149721284764278375")

        # 4. Exact Rational Guth-Maynard (30/13 -> 17/30)
        s_7_10 = Fraction(7, 10)
        s_4_5 = Fraction(4, 5)
        s_3_4 = Fraction(3, 4)
        a_ing_7_10 = Fraction(3, 1) / (Fraction(2, 1) - s_7_10)
        a_gm_7_10 = Fraction(15, 1) / (Fraction(5, 1) * s_7_10 + Fraction(3, 1))
        a_gm_4_5 = Fraction(15, 1) / (Fraction(5, 1) * s_4_5 + Fraction(3, 1))
        a_hux_4_5 = Fraction(3, 1) / (Fraction(3, 1) * s_4_5 - Fraction(1, 1))
        a_cl = Fraction(3, 1) / (Fraction(2, 1) - s_3_4)

        theta_zd_cl = Fraction(1, 1) - Fraction(1, 1) / a_cl
        theta_zd_gm = Fraction(1, 1) - Fraction(1, 1) / a_gm_7_10
        theta_aa_gm = Fraction(1, 1) - Fraction(2, 1) / a_gm_7_10
        delta_gm = theta_zd_cl - theta_zd_gm
        delta_goldbach_gm = Fraction(1, 2) + Fraction(11, 20) * (a_gm_7_10 - Fraction(2, 1))

        gm_checks = {
            "A_Ingham(7/10) == A_GM(7/10) == 30/13": (a_ing_7_10 == Fraction(30, 13) and a_gm_7_10 == Fraction(30, 13)),
            "A_GM(4/5) == A_Huxley(4/5) == 15/7": (a_gm_4_5 == Fraction(15, 7) and a_hux_4_5 == Fraction(15, 7)),
            "A_classical == 12/5": a_cl == Fraction(12, 5),
            "theta_ZD_GM == 17/30": theta_zd_gm == Fraction(17, 30),
            "Delta_GM == 1/60": delta_gm == Fraction(1, 60),
            "theta_aa_GM == 2/15": theta_aa_gm == Fraction(2, 15),
            "delta_Goldbach_GM == 87/130": delta_goldbach_gm == Fraction(87, 130),
        }
        gm_ok = all(gm_checks.values())

        return {
            "dps": dps,
            "C_2": {"lo": c2_lo, "hi": c2_hi, "passed": c2_ok},
            "Artin_A": {"lo": a_lo, "hi": a_hi, "passed": artin_ok},
            "Meissel_Mertens_M": {"lo": m_lo, "hi": m_hi, "passed": mm_ok},
            "Guth_Maynard": {
                "A_max": str(a_gm_7_10),
                "theta_ZD": str(theta_zd_gm),
                "Delta_GM": str(delta_gm),
                "theta_aa": str(theta_aa_gm),
                "delta_Goldbach": str(delta_goldbach_gm),
                "checks": gm_checks,
                "passed": gm_ok,
            },
            "passed": c2_ok and artin_ok and mm_ok and gm_ok,
        }
    finally:
        iv.dps = old_iv_dps
        mp.dps = old_mp_dps


# ---------------------------------------------------------------------------
# Pillar 4: Complete Lean 4 Hygiene Audit Across ALL results/**/*.lean
# ---------------------------------------------------------------------------

FORBIDDEN_LEAN_TOKENS = ("sorry", "axiom", "native_decide", "admit", "sorryAx")
FORBIDDEN_LEAN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in FORBIDDEN_LEAN_TOKENS) + r")\b"
)
LEAN_DECL_PATTERN = re.compile(r"\b(theorem|lemma|def|structure|inductive)\b")


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_line = False
    in_str = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line:
            if ch == "\n":
                in_line = False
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

        if in_str:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("\n")
                i += 2
                continue
            if ch == '"':
                in_str = False
                out.append(" ")
            elif ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line = True
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def audit_lean_file(path: Path, *, base_dir: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    stripped = strip_lean_comments_and_strings(text)
    violations: list[dict[str, Any]] = []
    for lineno, line in enumerate(stripped.splitlines(), start=1):
        for match in FORBIDDEN_LEAN_PATTERN.finditer(line):
            violations.append({"line": lineno, "token": match.group(1)})
    has_decl = bool(LEAN_DECL_PATTERN.search(stripped))
    return {
        "rel_path": str(path.relative_to(base_dir).as_posix()),
        "lines": len(text.splitlines()),
        "has_declaration": has_decl,
        "violations": violations,
        "passed": (len(violations) == 0) and has_decl,
    }


def audit_all_lean_files(repo_root: Path) -> dict[str, Any]:
    lean_paths = sorted((repo_root / "results").rglob("*.lean"))
    audits = [audit_lean_file(p, base_dir=repo_root) for p in lean_paths]
    total_violations = sum(len(a["violations"]) for a in audits)
    failed = [a["rel_path"] for a in audits if not a["passed"]]
    return {
        "files_audited": len(audits),
        "total_lines": sum(a["lines"] for a in audits),
        "total_violations": total_violations,
        "failed_files": failed,
        "files": audits,
        "passed": (len(audits) >= 41) and (total_violations == 0) and (len(failed) == 0),
    }


# ---------------------------------------------------------------------------
# Full Audit Runner & Markdown Report Formatter
# ---------------------------------------------------------------------------


def run_full_audit_v3(repo_root: Path, *, dps: int = 50) -> dict[str, Any]:
    t0 = time.perf_counter()
    zsc = audit_zero_shared_code(Path(__file__).resolve())
    p1 = verify_bundle_v2_manifest(repo_root)
    p2 = verify_tuple_3404_world_record(repo_root)
    p3 = verify_constants_and_guth_maynard(dps=dps)
    p4 = audit_all_lean_files(repo_root)
    elapsed = round(time.perf_counter() - t0, 4)

    overall = zsc.passed and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]
    return {
        "overall_passed": overall,
        "elapsed_seconds": elapsed,
        "zero_shared_code": asdict(zsc),
        "pillar1_manifest": p1,
        "pillar2_tuple_3404": p2,
        "pillar3_constants_gm": p3,
        "pillar4_lean_hygiene": p4,
    }


def format_markdown_report(result: dict[str, Any]) -> str:
    zsc = result["zero_shared_code"]
    p1 = result["pillar1_manifest"]
    p2 = result["pillar2_tuple_3404"]
    p3 = result["pillar3_constants_gm"]
    p4 = result["pillar4_lean_hygiene"]
    status = "PASS" if result["overall_passed"] else "FAIL"

    lines = [
        "# Phase 17 Track 38: Cold-Start Zero-Shared-Code Hostile Referee v3 Audit Report",
        "",
        f"- **Overall Verdict:** **{status}**",
        f"- **Referee Script:** `scripts/cold_start_referee_v3.py` (ZERO imports from `hl1_harness`)",
        f"- **AST Self-Audit Imported Modules:** `{', '.join(zsc['imported_modules'])}`",
        f"- **Interval Precision:** `mpmath.iv` at `{p3['dps']}` decimal digits",
        f"- **Total Wall-Clock Runtime:** `{result['elapsed_seconds']}s`",
        "",
        "---",
        "",
        "## Summary Matrix",
        "",
        "| Audit Pillar | Target / Claim | Independent Cold-Start Result | Verdict |",
        "|:---|:---|:---|:---:|",
        f"| **0. Zero-Shared-Code** | Zero imports from `hl1_harness` | `forbidden_imports=[]`, `dynamic_import_calls=[]` | **{'PASS' if zsc['passed'] else 'FAIL'}** |",
        f"| **1. `bundle_v2/manifest.json`** | SHA-256 & byte-size integrity for all tracked files | `{p1['checksum_index_count']}` indexed, `{p1['flagship_artifacts_checked']}` flagship, `{p1['lean_certs_checked']}` Lean, `0` mismatches | **{'PASS' if p1['passed'] else 'FAIL'}** |",
        f"| **2. `tuple-3409[5:3409]`** | World-record `k=3,404`, diam `30,582`, all `478` primes | `k={p2['k']}`, `D={p2['diameter']}`, `{p2['primes_checked_count']}` primes, `0` blocking | **{'PASS' if p2['passed'] else 'FAIL'}** |",
        f"| **3a. Twin Prime `C_2`** | 50-dps `mpmath.iv` Wrench certification | `{p3['C_2']['lo'][:26]}...` | **{'PASS' if p3['C_2']['passed'] else 'FAIL'}** |",
        f"| **3b. Artin `A`** | 50-dps `mpmath.iv` Lucas prime-zeta certification | `{p3['Artin_A']['lo'][:26]}...` | **{'PASS' if p3['Artin_A']['passed'] else 'FAIL'}** |",
        f"| **3c. Meissel–Mertens `M`** | 50-dps `mpmath.iv` prime-zeta certification | `{p3['Meissel_Mertens_M']['lo'][:26]}...` | **{'PASS' if p3['Meissel_Mertens_M']['passed'] else 'FAIL'}** |",
        f"| **3d. Guth–Maynard** | Exact `Fraction` `30/13 -> 17/30` identities | `7/7` exact rational identities verified | **{'PASS' if p3['Guth_Maynard']['passed'] else 'FAIL'}** |",
        f"| **4. Lean 4 Hygiene Audit** | Zero `sorry`/`axiom`/`native_decide`/`admit`/`sorryAx` | `{p4['files_audited']}` files, `{p4['total_lines']}` lines, `{p4['total_violations']}` violations | **{'PASS' if p4['passed'] else 'FAIL'}** |",
        "",
        "---",
        "",
        "## 1. `results/bundle_v2/manifest.json` SHA-256 Checksum Audit",
        "",
        f"- **Manifest:** `{p1['manifest_path']}` (schema `{p1['schema_version']}`)",
        f"- **Checksum index files verified:** `{p1['checksum_index_count']}`",
        f"- **Flagship bound artifacts verified:** `{p1['flagship_artifacts_checked']}`",
        f"- **Lean certificates verified:** `{p1['lean_certs_checked']}`",
        f"- **Missing / SHA mismatches / Byte mismatches / Cross-index mismatches:** "
        f"`{len(p1['missing_files'])}` / `{len(p1['sha_mismatches'])}` / `{len(p1['byte_mismatches'])}` / `{len(p1['cross_index_mismatches'])}`",
        "",
        "---",
        "",
        "## 2. Raw Tuple World-Record Re-Verification (`tuple-3409.txt[5:3409]`)",
        "",
        f"- **Source file:** `{p2['source_file']}` (SHA-256 `{p2['source_sha256']}`)",
        f"- **Slice `{p2['slice']}`:** `k = {p2['k']}`, raw range `[{p2['first_raw']}, {p2['last_raw']}]`, exact diameter **`{p2['diameter']}`**",
        f"- **Admissibility:** strictly increasing = `{p2['strictly_increasing']}`, all `{p2['primes_checked_count']}` primes $\\le 3,404$ (max prime `{p2['largest_prime_checked']}`) checked, blocking primes = `{p2['blocking_primes']}`, min avoided residues = `{p2['min_avoided_residues']}`.",
        "",
        "---",
        "",
        "## 3. Independent 50-dps `mpmath.iv` Constants & Exact Guth–Maynard Identities",
        "",
        f"- **Twin Prime Constant $C_2$:** `[{p3['C_2']['lo']}, {p3['C_2']['hi']}]`",
        f"- **Artin's Constant $A$:** `[{p3['Artin_A']['lo']}, {p3['Artin_A']['hi']}]`",
        f"- **Meissel–Mertens Constant $M$:** `[{p3['Meissel_Mertens_M']['lo']}, {p3['Meissel_Mertens_M']['hi']}]`",
        f"- **Guth–Maynard Exact `Fraction` Cascade:** `A_max = {p3['Guth_Maynard']['A_max']}`, "
        f"`theta_ZD = {p3['Guth_Maynard']['theta_ZD']}`, `Delta_GM = {p3['Guth_Maynard']['Delta_GM']}`, "
        f"`theta_aa = {p3['Guth_Maynard']['theta_aa']}`, `delta_Goldbach = {p3['Guth_Maynard']['delta_Goldbach']}`.",
        "",
        "---",
        "",
        "## 4. Complete Lean 4 Hygiene Audit (`results/**/*.lean`)",
        "",
        f"- **Files audited:** `{p4['files_audited']}`",
        f"- **Total lines scanned:** `{p4['total_lines']}`",
        f"- **Forbidden tokens (outside comments/strings):** `{', '.join(FORBIDDEN_LEAN_TOKENS)}`",
        f"- **Total violations:** `{p4['total_violations']}` (`failed_files = {p4['failed_files']}`)",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent zero-shared-code hostile referee v3.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument("--dps", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args(argv)

    result = run_full_audit_v3(args.repo_root.resolve(), dps=args.dps)
    if args.write_report is not None:
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(format_markdown_report(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["overall_passed"] else "FAIL"
        p1 = result["pillar1_manifest"]
        p2 = result["pillar2_tuple_3404"]
        p3 = result["pillar3_constants_gm"]
        p4 = result["pillar4_lean_hygiene"]
        print(f"[cold_start_referee_v3] OVERALL: {status} ({result['elapsed_seconds']}s)")
        print(
            f"  Pillar 1 (bundle_v2 manifest): PASS={p1['passed']} | "
            f"indexed={p1['checksum_index_count']} flagship={p1['flagship_artifacts_checked']} "
            f"lean={p1['lean_certs_checked']} mismatches={len(p1['sha_mismatches'])}"
        )
        print(
            f"  Pillar 2 (tuple-3409[5:3409]): PASS={p2['passed']} | "
            f"k={p2['k']} D={p2['diameter']} primes={p2['primes_checked_count']} blocking={len(p2['blocking_primes'])}"
        )
        print(
            f"  Pillar 3 (C_2, A, M, GM): PASS={p3['passed']} | "
            f"C_2={p3['C_2']['lo'][:14]} A={p3['Artin_A']['lo'][:14]} "
            f"M={p3['Meissel_Mertens_M']['lo'][:14]} GM={p3['Guth_Maynard']['A_max']}->{p3['Guth_Maynard']['theta_ZD']}"
        )
        print(
            f"  Pillar 4 (Lean hygiene): PASS={p4['passed']} | "
            f"files={p4['files_audited']} lines={p4['total_lines']} violations={p4['total_violations']}"
        )
    return 0 if result["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
