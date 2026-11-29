"""Phase 16B Track 16: Tests for FLINT/Arb & mpmath.iv Cross-Certification Runner."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "flint_arb_cross_certify.py"
REPORT_PATH = REPO_ROOT / "results" / "phase16" / "flint_arb_cross_cert_report.md"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("flint_arb_cross_certify", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flint_arb_cross_certify"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_backend_detection_and_target_registry() -> None:
    """Verify auto backend resolution, flint fallback/error behavior, and 10-target registry."""
    mod = _load_runner_module()

    assert len(mod.ALL_TARGET_IDS) == 10
    for expected_id in (
        "H2_BV_30634",
        "H2_BV_30606_3FEAT",
        "H3_BV_2623238",
        "H4_BV_202117076",
        "H5_BV_13792200895",
        "H6_BV_912763750397",
        "H2_EH_270",
        "H3_EH_3210",
        "H4_EH_31890",
        "H5_EH_297280",
    ):
        assert expected_id in mod.ALL_TARGET_IDS

    active = mod.resolve_backend("auto")
    if mod.HAS_FLINT:
        assert active == "flint"
    else:
        assert active == "iv"
        with pytest.raises(RuntimeError, match="python-flint is not installed"):
            mod.resolve_backend("flint")

    assert mod.resolve_backend("iv") == "iv"


def test_quick_cli_json_cross_certification() -> None:
    """Run standalone CLI `--quick --json` end-to-end and verify all 3 quick targets certify."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--quick", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout)
    assert payload["mode"] == "quick"
    assert payload["active_backend"] in ("flint", "iv")
    assert payload["all_passed"] is True
    assert payload["passed_targets"] == payload["total_targets"] == 3

    by_id = {e["target_id"]: e for e in payload["entries"]}
    assert by_id["H4_BV_202117076"]["M_lower"] > 16.0
    assert by_id["H4_BV_202117076"]["diameter_bound"] == 202_117_076
    assert by_id["H2_EH_270"]["M_lower"] > 4.0
    assert by_id["H2_EH_270"]["diameter_bound"] == 270
    assert by_id["H3_EH_3210"]["M_lower"] > 6.0
    assert by_id["H3_EH_3210"]["diameter_bound"] == 3_210


def test_report_artifact_exists_and_contains_all_ten_targets() -> None:
    """Verify results/phase16/flint_arb_cross_cert_report.md exists and documents all 10 flagship bounds."""
    assert REPORT_PATH.is_file(), f"Missing report artifact: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "## Cross-Certification Results Matrix" in text
    assert "Active Backend:" in text
    for tid in (
        "H2_BV_30634",
        "H2_BV_30606_3FEAT",
        "H3_BV_2623238",
        "H4_BV_202117076",
        "H5_BV_13792200895",
        "H6_BV_912763750397",
        "H2_EH_270",
        "H3_EH_3210",
        "H4_EH_31890",
        "H5_EH_297280",
    ):
        assert f"`{tid}`" in text, f"Missing target {tid} in {REPORT_PATH}"
