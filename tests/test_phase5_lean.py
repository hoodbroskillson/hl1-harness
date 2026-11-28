"""Tests for Phase 5 Workstream 1: Core Lean 4 formalization and certificate exporter."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hl1_harness.dichotomy_checker import (
    DichotomyChecker,
    DichotomyClaim,
    cheating_case_a_preset,
    closed_dichotomy_preset,
    heath_brown_gap_preset,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    export_admissible_tuple_lean,
    export_dichotomy_lean,
    export_sieve_threshold_lean,
    export_witness_record_lean,
    verify_lean_certificate,
)
from hl1_harness.witness_registry import WitnessRegistry


def _assert_core_lean_hygiene(cert: LeanCertificate) -> None:
    """Assert generated Lean 4 code is standalone, Core-only, and sorry-free."""
    src = cert.lean_source
    assert "import Mathlib" not in src
    assert "sorry" not in src
    assert "namespace HL1" in src
    assert "end HL1" in src
    assert "theorem " in src
    # to_dict must be cleanly JSON-serializable
    d = cert.to_dict()
    assert json.loads(json.dumps(d))["theorem_name"] == cert.theorem_name


# ---------------------------------------------------------------------------
# 1. Admissible tuple certificate generator
# ---------------------------------------------------------------------------


def test_export_admissible_tuple_twin_and_sextuplet() -> None:
    for h_tuple in [(0, 2), (0, 2, 6), (0, 4, 6, 10, 12, 16)]:
        cert = export_admissible_tuple_lean(h_tuple)
        _assert_core_lean_hygiene(cert)
        assert cert.certificate_type == "admissible_tuple"
        assert cert.verified_by_lean is None
        assert "allAvoidedOk" in cert.lean_source
        assert "decide" in cert.lean_source

        witnesses = cert.metadata["avoided_residues"]
        assert cert.metadata["k"] == len(h_tuple)
        assert cert.metadata["diameter"] == max(h_tuple) - min(h_tuple)
        for item in witnesses:
            p, r = item["p"], item["r"]
            assert 0 <= r < p
            assert all(h % p != r for h in h_tuple)


def test_export_admissible_tuple_negative_unsorted_and_singleton() -> None:
    cert_neg = export_admissible_tuple_lean([6, -2, 0, -2], theorem_name="123-custom name!")
    _assert_core_lean_hygiene(cert_neg)
    assert cert_neg.metadata["h_tuple"] == [-2, 0, 6]
    assert cert_neg.theorem_name == "hl1_123_custom_name"
    assert "Int.emod h p != r" in cert_neg.lean_source
    for item in cert_neg.metadata["avoided_residues"]:
        p, r = item["p"], item["r"]
        assert all(h % p != r for h in [-2, 0, 6])

    cert_single = export_admissible_tuple_lean([42], theorem_name="theorem")
    _assert_core_lean_hygiene(cert_single)
    assert cert_single.theorem_name == "theorem_thm"
    assert cert_single.metadata["avoided_residues"] == []


@pytest.mark.parametrize("bad_tuple", [[], [0, 1], [0, 2, 4], [0, 1, 2, 3]])
def test_export_admissible_tuple_rejects_inadmissible(bad_tuple: list[int]) -> None:
    with pytest.raises(ValueError):
        export_admissible_tuple_lean(bad_tuple)


# ---------------------------------------------------------------------------
# 2. Sieve threshold certificate generator
# ---------------------------------------------------------------------------


def test_export_sieve_threshold_exact_cross_multiplication() -> None:
    cert = export_sieve_threshold_lean(
        k=3,
        I_k_exact="7/120",
        J_k_exact="19/80",
        threshold_num=4,
        threshold_den=1,
        metadata={"ansatz": "symmetric_poly"},
    )
    _assert_core_lean_hygiene(cert)
    assert cert.certificate_type == "sieve_threshold"
    assert cert.metadata["ansatz"] == "symmetric_poly"

    # Verify exact Fraction and cross-multiplication arithmetic
    I_k = Fraction(7, 120)
    J_k = Fraction(19, 80)
    assert J_k / I_k == Fraction(57, 14)
    assert cert.metadata["p_I"] == 7
    assert cert.metadata["q_I"] == 120
    assert cert.metadata["p_J"] == 19
    assert cert.metadata["q_J"] == 80
    assert cert.metadata["lhs_cross"] == 19 * 120 * 1
    assert cert.metadata["rhs_cross"] == 4 * 7 * 80
    assert cert.metadata["lhs_cross"] > cert.metadata["rhs_cross"]
    assert "p_J * q_I * threshold_den > threshold_num * p_I * q_J" in cert.lean_source
    assert "decide" in cert.lean_source


def test_export_sieve_threshold_large_exact_integers() -> None:
    big_i = f"{10**25 + 7}/{10**26 + 3}"
    big_j = f"{5 * (10**25) + 99}/{10**26 + 3}"
    cert = export_sieve_threshold_lean(
        k=50,
        I_k_exact=big_i,
        J_k_exact=big_j,
        threshold_num=4,
        threshold_den=1,
    )
    _assert_core_lean_hygiene(cert)
    assert cert.metadata["lhs_cross"] > cert.metadata["rhs_cross"]


@pytest.mark.parametrize(
    "k, i_val, j_val, t_num, t_den",
    [
        (3, "0", "1", 2, 1),          # I_k == 0
        (3, "-1/2", "-2", 2, 1),      # I_k < 0
        (3, "1/2", "1", 2, 1),        # equality M_k == 2 (not strictly >)
        (3, "1/2", "3/4", 2, 1),      # M_k = 3/2 < 2
        (3, "1/4", "1", 4, 1),        # equality M_k == 4
        (0, "1/2", "3", 2, 1),        # invalid k < 1
        (3, "1/2", "3", 2, 0),        # invalid threshold_den <= 0
        (3, "not_a_frac", "3", 2, 1), # unparseable rational
    ],
)
def test_export_sieve_threshold_rejects_invalid(
    k: int, i_val: str, j_val: str, t_num: int, t_den: int
) -> None:
    with pytest.raises(ValueError):
        export_sieve_threshold_lean(
            k=k,
            I_k_exact=i_val,
            J_k_exact=j_val,
            threshold_num=t_num,
            threshold_den=t_den,
        )


# ---------------------------------------------------------------------------
# 3. WitnessRecord bundle certificate generator
# ---------------------------------------------------------------------------


def test_export_witness_record_bv_with_tuple(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    rec = reg.record(
        k=6,
        ansatz_type="maynard_poly",
        M_k_exact="17/4",
        h_tuple=[0, 4, 6, 10, 12, 16],
        metadata={"I_k_exact": "1/12", "J_k_exact": "17/48"},
    )
    assert rec.beats_bv_threshold is True

    cert = export_witness_record_lean(rec)
    _assert_core_lean_hygiene(cert)
    assert cert.certificate_type == "witness_bundle"
    assert cert.metadata["threshold_num"] == 4
    assert cert.metadata["threshold_den"] == 1
    assert cert.metadata["I_k_exact"] == "1/12"
    assert cert.metadata["J_k_exact"] == "17/48"
    assert cert.metadata["tuple_theorem"] is not None
    assert "allAvoidedOk" in cert.lean_source
    assert "p_J * q_I * threshold_den > threshold_num * p_I * q_J" in cert.lean_source


def test_export_witness_record_eh_without_tuple(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    rec = reg.record(
        k=3,
        ansatz_type="symmetric_poly",
        M_k_exact="5/2",
        h_tuple=None,
    )
    assert rec.beats_bv_threshold is False
    assert rec.beats_eh_threshold is True

    cert = export_witness_record_lean(rec)
    _assert_core_lean_hygiene(cert)
    assert cert.metadata["threshold_num"] == 2
    assert cert.metadata["threshold_den"] == 1
    assert cert.metadata["tuple_theorem"] is None
    assert "allAvoidedOk" not in cert.lean_source


def test_export_witness_record_positivity_only(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    rec = reg.record(
        k=2,
        ansatz_type="selberg_k2",
        M_k_exact="3/2",
        h_tuple=[0, 2],
    )
    assert rec.beats_bv_threshold is False
    assert rec.beats_eh_threshold is False

    cert = export_witness_record_lean(rec)
    _assert_core_lean_hygiene(cert)
    assert cert.metadata["threshold_num"] == 0
    assert cert.metadata["threshold_den"] == 1
    assert cert.metadata["tuple_theorem"] is not None


def test_export_witness_record_rejects_inconsistent_or_inadmissible(tmp_path: Path) -> None:
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    bad_bv = reg.record(
        k=2,
        ansatz_type="bogus",
        M_k_exact="3/2",
        beats_bv_threshold=True,
    )
    with pytest.raises(ValueError):
        export_witness_record_lean(bad_bv)

    bad_tuple = reg.record(
        k=3,
        ansatz_type="bogus",
        M_k_exact="5/2",
        h_tuple=[0, 2, 4],
    )
    with pytest.raises(ValueError):
        export_witness_record_lean(bad_tuple)


# ---------------------------------------------------------------------------
# 4. Dichotomy certificate generator
# ---------------------------------------------------------------------------


def test_export_dichotomy_closed_preset() -> None:
    checker = DichotomyChecker()
    claim = closed_dichotomy_preset()
    result = checker.check(claim)
    assert result.dichotomy_valid is True

    cert = export_dichotomy_lean(claim, result)
    _assert_core_lean_hygiene(cert)
    assert cert.certificate_type == "dichotomy_linear"
    assert cert.metadata["all_linear"] is True
    assert cert.metadata["exhaustive"] is True
    assert "omega" in cert.lean_source
    assert "decide" in cert.lean_source
    assert any(t.endswith("_exhaustive") for t in cert.metadata["theorems"])
    assert any(t.endswith("_case_a_heath_brown_sound") for t in cert.metadata["theorems"])
    assert any(t.endswith("_case_b_feasible_witness") for t in cert.metadata["theorems"])


def test_export_dichotomy_gap_preset() -> None:
    checker = DichotomyChecker()
    claim = heath_brown_gap_preset()
    result = checker.check(claim)
    assert result.exhaustive is False

    cert = export_dichotomy_lean(claim, result)
    _assert_core_lean_hygiene(cert)
    assert cert.metadata["all_linear"] is True
    assert any(t.endswith("_gap_witness") for t in cert.metadata["theorems"])
    assert not any(t.endswith("_exhaustive") for t in cert.metadata["theorems"])


def test_export_dichotomy_cheating_preset() -> None:
    checker = DichotomyChecker()
    claim = cheating_case_a_preset()
    result = checker.check(claim)
    assert result.exhaustive is True
    assert result.case_a_sound is False

    cert = export_dichotomy_lean(claim, result)
    _assert_core_lean_hygiene(cert)
    assert any(t.endswith("_exhaustive") for t in cert.metadata["theorems"])
    assert not any(t.endswith("_case_a_heath_brown_sound") for t in cert.metadata["theorems"])


def test_export_dichotomy_nonlinear_fallback() -> None:
    checker = DichotomyChecker()
    claim = DichotomyClaim(
        name="nonlinear_test",
        variables=["siegel_exp", "pretentious_dist"],
        domain_constraints=["siegel_exp >= 0", "pretentious_dist >= 0"],
        case_a_hypotheses=["siegel_exp * pretentious_dist >= 9"],
        case_a_conclusions=["siegel_exp >= 3"],
        case_b_hypotheses=["siegel_exp * pretentious_dist < 9"],
        case_b_conclusions=["pretentious_dist >= 0"],
    )
    result = checker.check(claim, enforce_heath_brown_threshold=False)
    cert = export_dichotomy_lean(claim, result)
    _assert_core_lean_hygiene(cert)
    assert cert.metadata["all_linear"] is False
    assert any(t.endswith("_status_summary") for t in cert.metadata["theorems"])


# ---------------------------------------------------------------------------
# 5. File writing and Lean verification (mocked + optional real Lean)
# ---------------------------------------------------------------------------


def test_verify_lean_certificate_writes_file_and_handles_missing_lean(tmp_path: Path) -> None:
    cert = export_admissible_tuple_lean([0, 2, 6])
    out_file = tmp_path / "nested" / "tuple.lean"

    with patch("hl1_harness.lean_export.shutil.which", return_value=None):
        assert check_lean_installed() is None
        verified = verify_lean_certificate(cert, output_path=out_file)

    assert out_file.exists()
    assert out_file.read_text(encoding="utf-8") == cert.lean_source
    assert verified.verified_by_lean is None


def test_verify_lean_certificate_mocked_success_and_failure(tmp_path: Path) -> None:
    cert_ok = export_sieve_threshold_lean(k=3, I_k_exact="1/6", J_k_exact="1/2")
    ok_proc = MagicMock(spec=subprocess.CompletedProcess, returncode=0, stdout="OK\n", stderr="")

    with (
        patch("hl1_harness.lean_export.shutil.which", return_value="/usr/bin/lean"),
        patch("hl1_harness.lean_export.subprocess.run", return_value=ok_proc) as mock_run,
    ):
        assert check_lean_installed() == "/usr/bin/lean"
        res = verify_lean_certificate(cert_ok)

    assert res.verified_by_lean is True
    assert res.lean_stdout == "OK"
    assert mock_run.call_count == 1
    invoked_cmd = mock_run.call_args[0][0]
    assert invoked_cmd[0] == "/usr/bin/lean"
    assert invoked_cmd[1].endswith(".lean")

    # Failure case with explicit output_path
    cert_fail = export_admissible_tuple_lean([0, 2])
    out_file = tmp_path / "check.lean"
    fail_proc = MagicMock(
        spec=subprocess.CompletedProcess,
        returncode=1,
        stdout="",
        stderr="error: tactic 'decide' failed\n",
    )
    with (
        patch("hl1_harness.lean_export.shutil.which", return_value="/usr/bin/lean"),
        patch("hl1_harness.lean_export.subprocess.run", return_value=fail_proc) as mock_run_fail,
    ):
        res_fail = verify_lean_certificate(cert_fail, output_path=out_file)

    assert out_file.exists()
    assert res_fail.verified_by_lean is False
    assert "tactic 'decide' failed" in res_fail.lean_stdout
    assert mock_run_fail.call_args[0][0] == ["/usr/bin/lean", str(out_file)]


@pytest.mark.skipif(check_lean_installed() is None, reason="Lean 4 binary not installed")
def test_verify_lean_certificate_real_lean() -> None:
    certs = [
        export_admissible_tuple_lean([0, 2, 6]),
        export_sieve_threshold_lean(k=3, I_k_exact="1/6", J_k_exact="1/2"),
        export_dichotomy_lean(
            closed_dichotomy_preset(),
            DichotomyChecker().check(closed_dichotomy_preset()),
        ),
    ]
    for cert in certs:
        res = verify_lean_certificate(cert)
        assert res.verified_by_lean is True, f"Real Lean failed:\n{res.lean_stdout}\n{res.lean_source}"
