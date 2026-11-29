"""Phase 17 Track 38 tests for Zero-Shared-Code Cold-Start Hostile Referee v3."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "cold_start_referee_v3.py"
REPORT_PATH = REPO_ROOT / "results" / "phase17" / "cold_start_v3_report.md"


def _load_referee_v3():
    spec = importlib.util.spec_from_file_location("cold_start_referee_v3", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ref_v3 = _load_referee_v3()


def test_zero_shared_code_ast_and_isolated_subprocess() -> None:
    """Referee v3 must have ZERO static or dynamic imports from hl1_harness."""
    audit = ref_v3.audit_zero_shared_code(SCRIPT_PATH)
    assert audit.passed is True
    assert audit.forbidden_imports == []
    assert audit.dynamic_import_calls == []
    assert all(not m.startswith("hl1_harness") for m in audit.imported_modules)

    check_code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('ref3', r'{SCRIPT_PATH}'); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['ref3'] = mod; "
        "spec.loader.exec_module(mod); "
        f"res = mod.run_full_audit_v3(mod.Path(r'{REPO_ROOT}')); "
        "assert res['overall_passed'], 'audit v3 failed'; "
        "leaked = [k for k in sys.modules if k == 'hl1_harness' or k.startswith('hl1_harness.')]; "
        "assert not leaked, f'hl1_harness leaked: {leaked}'"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess isolation failed:\n{proc.stderr}"


def test_pillar1_bundle_v2_manifest_sha256() -> None:
    """Verify SHA-256 and byte sizes of all tracked files in results/bundle_v2/manifest.json."""
    res = ref_v3.verify_bundle_v2_manifest(REPO_ROOT)
    assert res["passed"] is True
    assert res["checksum_index_count"] >= 61
    assert res["lean_certs_checked"] >= 41
    assert res["missing_files"] == []
    assert res["sha_mismatches"] == []
    assert res["byte_mismatches"] == []
    assert res["cross_index_mismatches"] == []


def test_pillar2_tuple_3404_world_record_and_negative_control() -> None:
    """Independently re-verify tuple-3409.txt[5:3409] (k=3,404, diam=30,582, 478 primes)."""
    res = ref_v3.verify_tuple_3404_world_record(REPO_ROOT)
    assert res["passed"] is True
    assert res["k"] == 3404
    assert res["diameter"] == 30582
    assert res["strictly_increasing"] is True
    assert res["primes_checked_count"] == 478
    assert res["blocking_primes"] == []
    assert res["admissible"] is True

    bad = ref_v3.verify_admissible_tuple_raw([0, 2, 4])
    assert bad["admissible"] is False
    assert bad["blocking_primes"] == [3]


def test_pillar3_constants_iv_and_guth_maynard() -> None:
    """Verify 50-dps mpmath.iv C_2, Artin A, Meissel-Mertens M, and exact GM 30/13 -> 17/30."""
    res = ref_v3.verify_constants_and_guth_maynard(dps=50)
    assert res["passed"] is True
    assert res["C_2"]["passed"] is True
    assert res["C_2"]["lo"].startswith("0.66016181584686957392")
    assert res["Artin_A"]["passed"] is True
    assert res["Artin_A"]["lo"].startswith("0.37395581361920228805")
    assert res["Meissel_Mertens_M"]["passed"] is True
    assert res["Meissel_Mertens_M"]["lo"].startswith("0.26149721284764278375")
    assert res["Guth_Maynard"]["passed"] is True
    assert res["Guth_Maynard"]["A_max"] == "30/13"
    assert res["Guth_Maynard"]["theta_ZD"] == "17/30"
    assert res["Guth_Maynard"]["Delta_GM"] == "1/60"


def test_pillar4_lean_hygiene_and_cli_report(tmp_path: Path) -> None:
    """Verify all Lean files in results/ have 0 violations, negative controls fail, and CLI/report pass."""
    lean_res = ref_v3.audit_all_lean_files(REPO_ROOT)
    assert lean_res["passed"] is True
    assert lean_res["files_audited"] >= 41
    assert lean_res["total_violations"] == 0
    assert lean_res["failed_files"] == []

    # Hostile negative control: real sorry must fail, comment-only sorry must pass
    bad = tmp_path / "bad.lean"
    bad.write_text("theorem bad : 1 = 2 := by sorry\n", encoding="utf-8")
    assert ref_v3.audit_lean_file(bad, base_dir=tmp_path)["passed"] is False

    clean = tmp_path / "clean.lean"
    clean.write_text("-- zero sorry axiom native_decide\ntheorem ok : 1 = 1 := rfl\n", encoding="utf-8")
    assert ref_v3.audit_lean_file(clean, base_dir=tmp_path)["passed"] is True

    # CLI JSON smoke test + report artifact check
    proc = subprocess.run([sys.executable, str(SCRIPT_PATH), "--json"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["overall_passed"] is True

    assert REPORT_PATH.exists(), f"Missing report at {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    for snippet in (
        "Overall Verdict:** **PASS**",
        "30582",
        "478",
        "0.66016181584686957392",
        "0.37395581361920228805",
        "0.26149721284764278375",
        "30/13",
        "17/30",
        "Total violations:** `0`",
    ):
        assert snippet in text, f"Missing {snippet!r} in {REPORT_PATH}"
