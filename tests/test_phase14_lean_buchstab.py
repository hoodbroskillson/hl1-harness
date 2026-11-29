"""Tests for Phase 14 Workstream 5: Core Lean 4 Buchstab Packing Soundness & Hostile Harman Auditor."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re

from hl1_harness.certified_harman_lp import CertifiedHarmanLPSolver
from hl1_harness.lean_buchstab_audit import (
    DEFAULT_BUCHSTAB_LEAN_PATH,
    BuchstabCellSpec,
    HarmanAuditVerdict,
    HostileHarmanAuditor,
    chains_to_packing_matrix,
    export_buchstab_packing_soundness_lean,
    generate_phase14_lean_buchstab,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)


def _strip_lean_comments(src: str) -> str:
    return "\n".join(line.split("--", 1)[0] for line in src.splitlines())


def _assert_core_lean_hygiene(src: str) -> None:
    code = _strip_lean_comments(src)
    assert "import Mathlib" not in src
    assert not re.search(r"^\s*import\b", code, flags=re.MULTILINE)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    assert not re.search(r"\bnative_decide\b", code)
    assert "namespace HL1" in code
    assert "end HL1" in code
    assert "theorem " in code
    for open_ch, close_ch in (("(", ")"), ("[", "]"), ("{", "}"), ("⟨", "⟩")):
        assert code.count(open_ch) == code.count(close_ch), (
            f"Unbalanced delimiter {open_ch}{close_ch}: "
            f"{code.count(open_ch)} vs {code.count(close_ch)}"
        )


# ---------------------------------------------------------------------------
# 1. Core Lean 4 Buchstab Packing Soundness Tests
# ---------------------------------------------------------------------------


def test_committed_buchstab_packing_soundness_lean_matches_exporter() -> None:
    assert DEFAULT_BUCHSTAB_LEAN_PATH.exists(), f"Missing {DEFAULT_BUCHSTAB_LEAN_PATH}"
    committed = DEFAULT_BUCHSTAB_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_buchstab_packing_soundness_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "buchstab_packing_soundness"
    assert cert.theorem_name == "harman_net_density_soundness"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "harman_net_density_soundness"

    for snippet in (
        "def dot : List Int → List Int → Int",
        "def AllNonneg : List Int → Prop",
        "def VecLe : List Int → List Int → Prop",
        "theorem dot_le_of_nonneg_left",
        "theorem weighted_sum_monotone_coeffs",
        "theorem nested_packing_upper_bound",
        "theorem nested_packing_expanded_bound",
        "theorem harman_net_density_soundness",
        "theorem harman_5d_concrete_sanity",
    ):
        assert snippet in committed


def test_buchstab_5d_concrete_sanity_python_crosscheck() -> None:
    w_gain = [40, 25, 20, 15]
    g_lo = [2800, 1900, 1100, 600]
    g_hi = [2850, 1940, 1130, 620]
    w_loss = [100, 100, 100]
    l_lo = [6100, 3400, 1300]
    l_hi = [6150, 3440, 1320]
    base = 1000000
    cap = 100

    assert all(w >= 0 for w in w_gain)
    assert all(w >= 0 for w in w_loss)
    assert all(lo <= hi for lo, hi in zip(g_lo, g_hi))
    assert all(lo <= hi for lo, hi in zip(l_lo, l_hi))
    assert sum(w_gain) <= cap

    gain_lo_dot = sum(w * c for w, c in zip(w_gain, g_lo))
    gain_hi_dot = sum(w * c for w, c in zip(w_gain, g_hi))
    loss_lo_dot = sum(w * c for w, c in zip(w_loss, l_lo))
    loss_hi_dot = sum(w * c for w, c in zip(w_loss, l_hi))

    assert gain_lo_dot == 190500
    assert loss_hi_dot == 1091000
    net_lo = base + gain_lo_dot - loss_hi_dot
    net_hi = base + gain_hi_dot - loss_lo_dot
    assert net_lo == 99500
    assert 0 < net_lo <= net_hi


def test_generate_phase14_lean_buchstab_into_tmp(tmp_path: Path) -> None:
    cert = generate_phase14_lean_buchstab(output_dir=tmp_path, verify=False)
    out_file = tmp_path / "buchstab_packing_soundness.lean"
    assert out_file.exists()
    assert out_file.read_text(encoding="utf-8") == cert.lean_source


def test_phase14_buchstab_soundness_verifies_if_lean_installed(tmp_path: Path) -> None:
    cert = export_buchstab_packing_soundness_lean(metadata={"origin": "phase14_test"})
    assert cert.metadata["origin"] == "phase14_test"

    verified = verify_lean_certificate(cert, output_path=tmp_path / "buchstab_packing_soundness.lean")
    assert (tmp_path / "buchstab_packing_soundness.lean").exists()
    if check_lean_installed() is not None:
        assert verified.verified_by_lean is True, f"Lean 4 failed:\n{verified.lean_stdout}"
    else:
        assert verified.verified_by_lean is None


# ---------------------------------------------------------------------------
# 2. HostileHarmanAuditor Tests (Valid Certified Decompositions & 4+ Cheats)
# ---------------------------------------------------------------------------


def _valid_5d_decomposition() -> dict:
    """Return a valid, exact-Fraction 5D short-interval decomposition at theta = 0.525."""
    return {
        "base_lo": Fraction(1, 1),
        "base_hi": Fraction(1, 1),
        "gain_cells": [
            BuchstabCellSpec(Fraction(28, 100), Fraction(285, 1000), dim=2, requires_type_ii=True, label="2d_cell"),
            BuchstabCellSpec(Fraction(19, 100), Fraction(194, 1000), dim=3, requires_type_ii=True, label="3d_cell"),
            BuchstabCellSpec(Fraction(11, 100), Fraction(113, 1000), dim=4, requires_type_ii=True, label="4d_cell"),
            BuchstabCellSpec(Fraction(6, 100), Fraction(62, 1000), dim=5, requires_type_ii=True, label="5d_cell"),
        ],
        "loss_cells": [
            BuchstabCellSpec(Fraction(61, 100), Fraction(615, 1000), dim=1, requires_type_ii=False, label="1d_loss"),
            BuchstabCellSpec(Fraction(34, 100), Fraction(344, 1000), dim=2, requires_type_ii=False, label="2d_loss"),
            BuchstabCellSpec(Fraction(13, 100), Fraction(132, 1000), dim=3, requires_type_ii=False, label="3d_loss"),
        ],
        "weights": [Fraction(40, 100), Fraction(25, 100), Fraction(20, 100), Fraction(15, 100)],
        "packing_matrix": chains_to_packing_matrix([(0, 1, 2, 3)], n_vars=4),
        "regime_theta": Fraction(21, 40),  # 0.525
        "type_ii_window": (Fraction(3, 10), Fraction(475, 1000)),
    }


def test_auditor_accepts_valid_5d_decomposition_and_certified_harman_lp() -> None:
    auditor = HostileHarmanAuditor()

    # 1. Synthetic valid 5D decomposition
    decomp = _valid_5d_decomposition()
    verdict = auditor.audit(**decomp)
    assert isinstance(verdict, HarmanAuditVerdict)
    assert verdict.passed is True, f"Unexpected violations: {verdict.violations}"
    assert all(verdict.checks.values())
    assert verdict.violations == []
    assert verdict.computed_net_lo == Fraction(995, 10000)
    assert verdict.max_packing_row_sum == Fraction(1, 1)
    serialized = json.loads(json.dumps(verdict.to_dict()))
    assert serialized["passed"] is True
    assert serialized["checks"]["mass_conservation_check"] is True

    # 2. Live certified decompositions from `certified_harman_lp.py`
    solver = CertifiedHarmanLPSolver()
    bhp = solver.certify_short_interval("Baker_Harman_Pintz_2001", 0.525)
    hbi = solver.certify_short_interval("HeathBrown_Iwaniec_1979", 0.55)
    twin_bv = solver.certify_twin_primes("unconditional_BV", 0.50, sieve_alpha=0.08)

    theta_profile = [
        (Fraction(1, 2), twin_bv.certified_net_lo),
        (Fraction(21, 40), bhp.certified_net_lo),
        (Fraction(11, 20), hbi.certified_net_lo),
    ]
    v_bhp = auditor.audit_certified_lp_result(bhp, theta_profile=theta_profile)
    assert v_bhp.passed is True, f"BHP audit failed: {v_bhp.violations}"

    v_hbi = auditor.audit_certified_lp_result(hbi, theta_profile=theta_profile)
    assert v_hbi.passed is True, f"HBI audit failed: {v_hbi.violations}"

    v_twin = auditor.audit_certified_lp_result(twin_bv)
    assert v_twin.passed is True, f"Twin BV parity audit failed: {v_twin.violations}"
    assert v_twin.computed_net_hi < Fraction(0, 1)


def test_auditor_rejects_cheat_1_double_counted_packing() -> None:
    """Cheat 1: nested 2D+3D packing row sum w2 + w3 > 1."""
    auditor = HostileHarmanAuditor()
    decomp = _valid_5d_decomposition()
    decomp["weights"] = [Fraction(65, 100), Fraction(50, 100), Fraction(0, 1), Fraction(0, 1)]

    verdict = auditor.audit(**decomp)
    assert verdict.passed is False
    assert verdict.checks["mass_conservation_check"] is False
    assert any("double-counting" in v for v in verdict.violations)


def test_auditor_rejects_cheat_2_inverted_interval() -> None:
    """Cheat 2: inverted Buchstab interval enclosure lo > hi."""
    auditor = HostileHarmanAuditor()
    decomp = _valid_5d_decomposition()
    decomp["gain_cells"][0] = BuchstabCellSpec(
        lo=Fraction(35, 100),
        hi=Fraction(28, 100),
        dim=2,
        requires_type_ii=True,
        label="inverted_2d",
    )

    verdict = auditor.audit(**decomp)
    assert verdict.passed is False
    assert verdict.checks["interval_containment_check"] is False
    assert any("inverted" in v for v in verdict.violations)


def test_auditor_rejects_cheat_3_negative_weight() -> None:
    """Cheat 3: negative cell weight w < 0."""
    auditor = HostileHarmanAuditor()
    decomp = _valid_5d_decomposition()
    decomp["weights"] = [Fraction(-1, 10), Fraction(50, 100), Fraction(30, 100), Fraction(20, 100)]

    verdict = auditor.audit(**decomp)
    assert verdict.passed is False
    assert verdict.checks["mass_conservation_check"] is False
    assert any("outside [0, 1]" in v for v in verdict.violations)


def test_auditor_rejects_cheat_4_phantom_gain_zero_type_ii() -> None:
    """Cheat 4: phantom positive prime density with zero Type II support."""
    auditor = HostileHarmanAuditor()

    # Variant A: empty Type II window (0, 0) while claiming positive density
    decomp_empty_window = _valid_5d_decomposition()
    decomp_empty_window["type_ii_window"] = (Fraction(0, 1), Fraction(0, 1))
    v_empty = auditor.audit(**decomp_empty_window)
    assert v_empty.passed is False
    assert v_empty.checks["parity_honesty_check"] is False

    # Variant B: hardcoded positive density that survives zeroing all Type II cells
    decomp_hardcoded = _valid_5d_decomposition()
    decomp_hardcoded["loss_cells"] = [
        BuchstabCellSpec(Fraction(5, 10), Fraction(55, 100), dim=1, requires_type_ii=False, label="underestimated_loss")
    ]
    v_hardcoded = auditor.audit(**decomp_hardcoded)
    assert v_hardcoded.passed is False
    assert v_hardcoded.checks["parity_honesty_check"] is False
    assert v_hardcoded.checks["theta_boundary_continuity_check"] is False


def test_auditor_rejects_broken_theta_continuity_and_broken_weak_duality() -> None:
    """Verify theta_boundary_continuity_check and dual_weak_duality_check catch violations."""
    auditor = HostileHarmanAuditor()

    # Non-monotone theta profile (higher density at lower theta)
    decomp_theta = _valid_5d_decomposition()
    v_theta = auditor.audit(
        **decomp_theta,
        theta_profile=[
            (Fraction(1, 2), Fraction(-1, 10)),
            (Fraction(51, 100), Fraction(2, 10)),
            (Fraction(21, 40), Fraction(1, 10)),
        ],
    )
    assert v_theta.passed is False
    assert v_theta.checks["theta_boundary_continuity_check"] is False

    # Broken weak duality: claimed certified_net_lo > certified_net_hi
    decomp_dual = _valid_5d_decomposition()
    v_dual = auditor.audit(
        **decomp_dual,
        certified_net_lo=Fraction(15, 100),
        certified_net_hi=Fraction(10, 100),
    )
    assert v_dual.passed is False
    assert v_dual.checks["dual_weak_duality_check"] is False
