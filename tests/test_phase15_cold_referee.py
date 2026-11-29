"""Phase 15 Track E2 tests for the zero-shared-code cold-start hostile referee."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "cold_start_referee.py"
REPORT_PATH = REPO_ROOT / "results" / "phase15" / "cold_start_audit_report.md"


def _load_referee_module():
    """Load scripts/cold_start_referee.py directly by file path (no hl1_harness import)."""
    spec = importlib.util.spec_from_file_location("cold_start_referee", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


referee = _load_referee_module()


def test_zero_shared_code_ast_and_runtime() -> None:
    """Referee script must have ZERO static or dynamic imports of hl1_harness."""
    audit = referee.audit_zero_shared_code(SCRIPT_PATH)
    assert audit.passed is True
    assert audit.forbidden_imports == []
    assert audit.dynamic_import_calls == []
    assert "mpmath" in audit.imported_modules
    assert all(not m.startswith("hl1_harness") for m in audit.imported_modules)

    # Verify in a fresh subprocess that executing the script never loads hl1_harness
    check_code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('ref', r'{SCRIPT_PATH}'); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['ref'] = mod; "
        "spec.loader.exec_module(mod); "
        f"res = mod.run_full_audit(mod.Path(r'{REPO_ROOT}')); "
        "assert res['overall_passed'], 'audit failed'; "
        "loaded = [k for k in sys.modules if k == 'hl1_harness' or k.startswith('hl1_harness.')]; "
        "assert not loaded, f'hl1_harness leaked into sys.modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess isolation check failed:\n{proc.stderr}"


def test_pillar1_tuple_3409_and_subtuple_3408() -> None:
    """Independently re-verify tuple-3409.txt (30,634) and [0:3408] (30,628) over all 479 primes."""
    res = referee.verify_tuple_3409_and_subtuple(REPO_ROOT)
    assert res["passed"] is True
    assert res["prime_count_479_ok"] is True

    full = res["full"]
    assert full["k"] == 3409
    assert full["first_element"] == 0
    assert full["last_element"] == 30634
    assert full["diameter"] == 30634
    assert full["strictly_increasing"] is True
    assert full["primes_checked_count"] == 479
    assert full["largest_prime_checked"] == 3407
    assert full["blocking_primes"] == []
    assert full["admissible"] is True

    sub = res["subtuple_3408"]
    assert sub["k"] == 3408
    assert sub["first_element"] == 0
    assert sub["last_element"] == 30628
    assert sub["diameter"] == 30628
    assert sub["strictly_increasing"] is True
    assert sub["primes_checked_count"] == 479
    assert sub["blocking_primes"] == []
    assert sub["admissible"] is True


def test_pillar1_hostile_negative_controls() -> None:
    """Hostile referee must reject inadmissible, unsorted, or duplicate tuples."""
    # {0, 2, 4} covers all residues mod 3
    bad_mod3 = referee.verify_admissible_tuple_independent([0, 2, 4], label="bad-mod3")
    assert bad_mod3.admissible is False
    assert bad_mod3.blocking_primes == [3]

    # Unsorted tuple must fail
    unsorted = referee.verify_admissible_tuple_independent([0, 6, 2], label="unsorted")
    assert unsorted.strictly_increasing is False
    assert unsorted.admissible is False

    # Duplicate element must fail
    dup = referee.verify_admissible_tuple_independent([0, 2, 2, 6], label="dup")
    assert dup.strictly_increasing is False
    assert dup.admissible is False


def test_pillar2_barriers_20232_and_10000_iv() -> None:
    """Independently re-verify 20,232 and 10,000 barriers in outward-rounded mpmath.iv."""
    res = referee.verify_barriers_iv(dps=50)
    assert res["passed"] is True
    assert res["elementary_h2_h3"]["passed"] is True

    b20 = res["barrier_20232"]
    assert b20["passed"] is True
    assert b20["k_2972_strictly_below_8"] is True
    assert b20["k_2973_strictly_above_8"] is True
    assert b20["explicit_chain_gaps"] == 2972
    assert b20["explicit_chain_diameter"] == 20232
    assert b20["dp_diameter_at_2972_gaps"] == 20232
    assert b20["k_2305_eps_min_gt_0_0327649"] is True

    b10 = res["barrier_10000"]
    assert b10["passed"] is True

    mit = b10["mit_parity"]
    assert mit["k_max"] == 1507
    assert mit["dp_at_k_forbidden"] == 10026
    assert mit["all_above_exceed_cap"] is True
    assert float(mit["theta_min_lo"]) >= 0.54624396

    tight = b10["tightened_h3"]
    assert tight["k_max"] == 1498
    assert tight["dp_at_k_forbidden"] == 10002
    assert tight["all_above_exceed_cap"] is True
    assert float(tight["theta_min_lo"]) >= 0.546689
    assert float(tight["eps_min_bv_lo"]) >= 0.0933785
    assert float(tight["eps_min_stadl_lo"]) >= 0.0413129


def test_pillar3_guth_maynard_exact_rational_identities() -> None:
    """Independently re-verify exact Guth-Maynard 30/13 -> 17/30 rational identities."""
    res = referee.verify_guth_maynard_identities()
    assert res["passed"] is True
    assert res["A_max_classical"] == "12/5"
    assert res["A_max_GM"] == "30/13"
    assert res["A_GM_at_4_5"] == "15/7"
    assert res["theta_ZD_classical"] == "7/12"
    assert res["theta_ZD_GM"] == "17/30"
    assert res["Delta_GM"] == "1/60"
    assert res["theta_aa_GM"] == "2/15"
    assert res["delta_TypeII_GM"] == "47/208"
    assert all(res["checks"].values())


def test_pillar4_lean_hygiene_audit_all_results() -> None:
    """Audit ALL .lean files under results/ for zero sorry/axiom/native_decide."""
    res = referee.audit_all_lean_files(REPO_ROOT)
    assert res["passed"] is True
    assert res["files_audited"] >= 32
    assert res["total_violations"] == 0
    assert res["failed_files"] == []


def test_pillar4_lean_hygiene_hostile_negative_controls(tmp_path: Path) -> None:
    """Comment stripper must ignore comments/strings but catch real forbidden tokens."""
    clean = tmp_path / "clean.lean"
    clean.write_text(
        "-- zero sorry, zero axiom, zero native_decide\n"
        "/- outer /- nested sorry axiom native_decide -/ still comment -/\n"
        'def note : String := "sorry axiom native_decide"\n'
        "theorem ok : 1 + 1 = 2 := by decide\n",
        encoding="utf-8",
    )
    clean_audit = referee.audit_lean_file(clean, base_dir=tmp_path)
    assert clean_audit.passed is True
    assert clean_audit.violations == []

    for token, body in [
        ("sorry", "theorem bad : 1 = 2 := by sorry\n"),
        ("axiom", "axiom fake_rh : True\n"),
        ("native_decide", "theorem fast : 1 + 1 = 2 := by native_decide\n"),
    ]:
        bad = tmp_path / f"bad_{token}.lean"
        bad.write_text(body, encoding="utf-8")
        bad_audit = referee.audit_lean_file(bad, base_dir=tmp_path)
        assert bad_audit.passed is False
        assert any(v["token"] == token for v in bad_audit.violations)


def test_cli_json_execution_and_audit_report() -> None:
    """CLI exits 0 with valid JSON and cold_start_audit_report.md records all key numbers."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["overall_passed"] is True
    assert payload["pillar1_tuples"]["full"]["diameter"] == 30634
    assert payload["pillar1_tuples"]["subtuple_3408"]["diameter"] == 30628
    assert payload["pillar2_barriers"]["barrier_20232"]["explicit_chain_diameter"] == 20232
    assert payload["pillar2_barriers"]["barrier_10000"]["tightened_h3"]["k_max"] == 1498
    assert payload["pillar3_guth_maynard"]["theta_ZD_GM"] == "17/30"
    assert payload["pillar4_lean_hygiene"]["total_violations"] == 0

    assert REPORT_PATH.exists(), f"Missing audit report at {REPORT_PATH}"
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    for expected_snippet in (
        "Overall Verdict:** **PASS**",
        "30634",
        "30628",
        "20232",
        "1498",
        "0.546689",
        "30/13",
        "17/30",
        "Total violations:** `0`",
    ):
        assert expected_snippet in report_text, f"Missing {expected_snippet!r} in audit report"
