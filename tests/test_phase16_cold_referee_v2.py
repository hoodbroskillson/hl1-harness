"""Phase 16B Track 17 tests: Independent Zero-Shared-Code Cold-Start Hostile Referee v2."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "cold_start_referee_v2.py"
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "cold_start_v2_report.md"


def _load_referee_v2_module() -> Any:
    spec = importlib.util.spec_from_file_location("cold_start_referee_v2", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ref_mod() -> Any:
    return _load_referee_v2_module()


@pytest.fixture(scope="module")
def ref_report(ref_mod: Any) -> Any:
    return ref_mod.run_cold_start_referee_v2(repo_root=REPO_ROOT, dps=50, write_report=False)


def test_zero_shared_code_ast_hygiene(ref_mod: Any, ref_report: Any) -> None:
    """Verify scripts/cold_start_referee_v2.py has ZERO imports from hl1_harness."""
    zsc = ref_report.zero_shared_code
    assert zsc.passed is True
    assert zsc.forbidden_imports == []
    assert zsc.dynamic_import_calls == []
    assert not any(m == "hl1_harness" or m.startswith("hl1_harness.") for m in zsc.imported_modules)


def test_pillar1_tuple_3409_and_subtuples(ref_report: Any) -> None:
    """Verify full tuple-3409 (30,634), [0:3408] (30,628), [2:3409] (30,612), and [2:3408] (30,606)."""
    assert len(ref_report.tuple_3409_sha256) == 64
    by_spec = {a.slice_spec: a for a in ref_report.tuple_audits}
    assert set(by_spec) == {"[0:3409]", "[0:3408]", "[2:3409]", "[2:3408]"}

    expected = {
        "[0:3409]": (3409, 30634, 479),
        "[0:3408]": (3408, 30628, 479),
        "[2:3409]": (3407, 30612, 479),
        "[2:3408]": (3406, 30606, 478),
    }
    for spec, (ek, ed, ep) in expected.items():
        a = by_spec[spec]
        assert a.passed is True
        assert a.admissible is True
        assert a.strictly_increasing is True
        assert a.k == ek
        assert a.diameter == ed
        assert a.primes_checked == ep
        assert a.blocking_primes == []
        assert a.min_avoided_residues >= 1


def test_pillar2_50dps_dusart_and_rs_diameter_bounds(ref_report: Any) -> None:
    """Verify independent 50-dps mpmath.iv Dusart (2010) & RS (1962) diameter bounds for H_4, H_5, H_6."""
    by_k = {h.k: h for h in ref_report.higher_gap_audits}
    assert set(by_k) == {11_030_000, 612_500_000, 34_200_000_000}

    assert by_k[11_030_000].rs_diameter_upper == 215_725_620
    assert by_k[11_030_000].dusart_diameter_upper == 202_117_076
    assert by_k[612_500_000].rs_diameter_upper == 14_546_294_065
    assert by_k[612_500_000].dusart_diameter_upper == 13_792_200_895
    assert by_k[34_200_000_000].rs_diameter_upper == 954_844_516_686
    assert by_k[34_200_000_000].dusart_diameter_upper == 912_763_750_397

    for h in ref_report.higher_gap_audits:
        assert h.dps == 50
        assert h.dusart_strictly_tighter is True
        assert h.passed is True


def test_pillar3_exact_gm_2param_and_fkm_d3_identities(ref_report: Any) -> None:
    """Verify exact Fraction 2-param GM advantage (5/39, 5/63) and FKM d_3 (12/23, 9/17)."""
    by_name = {c.name: c for c in ref_report.identity_checks}
    assert by_name["GM_2param_max_advantage_(4/5,5/6)"].computed == "5/39"
    assert by_name["GM_2param_advantage_vs_both_(79/105,5/6)"].computed == "5/63"
    assert by_name["FKM_2015_d3_individual_prime_q"].computed == "12/23"
    assert by_name["FKM_2015_d3_fixed_residue_avg"].computed == "9/17"
    assert all(c.passed for c in ref_report.identity_checks)


def test_pillar4_lean_hygiene_and_comment_stripper(ref_mod: Any, ref_report: Any) -> None:
    """Verify zero forbidden tokens across ALL .lean files in results/ and test comment stripper."""
    assert len(ref_report.lean_audits) >= 5
    for la in ref_report.lean_audits:
        assert la.passed is True, f"Forbidden tokens in {la.rel_path}: {la.forbidden_hits}"
        assert la.forbidden_hits == []

    # Verify comment stripper ignores comments while catching real code tokens
    fake_clean = "-- sorry axiom native_decide\n/- nested /- admit sorryAx -/ -/\ntheorem ok : 1 = 1 := rfl\n"
    assert ref_mod._FORBIDDEN_LEAN_RE.findall(ref_mod.strip_lean_comments(fake_clean)) == []
    fake_dirty = "-- ok\ntheorem bad : 1 = 1 := by sorry\n"
    assert ref_mod._FORBIDDEN_LEAN_RE.findall(ref_mod.strip_lean_comments(fake_dirty)) == ["sorry"]


def test_overall_verdict_serialization_and_report_file(ref_report: Any) -> None:
    """Verify overall PASS verdict, JSON serialization, and generated Phase 16B report artifact."""
    assert ref_report.all_passed is True
    assert ref_report.elapsed_seconds < 10.0

    encoded = json.dumps(ref_report.to_dict())
    assert len(encoded) > 500

    assert REPORT_PATH.exists(), f"Missing generated report at {REPORT_PATH}"
    disk_text = REPORT_PATH.read_text(encoding="utf-8")
    for token in ("30,634", "30,628", "30,612", "30,606", "202,117,076", "912,763,750,397", "5/39", "12/23", "9/17"):
        assert token in disk_text
