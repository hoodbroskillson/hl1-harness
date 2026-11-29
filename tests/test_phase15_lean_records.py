"""Tests for Phase 15 Track E1: Core Lean 4 Guth-Maynard Identities & Record Tuple Certificates."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re

import pytest

from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)
from hl1_harness.lean_gm_and_records import (
    DEFAULT_GM_IDENTITIES_LEAN_PATH,
    DEFAULT_K54_LEAN_PATH,
    DEFAULT_K1223_LEAN_PATH,
    export_admissible_k54_d276_lean,
    export_admissible_k1223_d9996_lean,
    export_guth_maynard_identities_lean,
    generate_phase15_lean_records,
    get_eh_k54_record_tuple,
    get_theta_05714_k1223_record_tuple,
)
from hl1_harness.singular_series import primes_up_to
from hl1_harness.zero_density_antedb import (
    LITERATURE_ZD_BOUNDS,
    compute_zero_density_cascade,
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


def _extract_chunks_from_lean(src: str) -> list[int]:
    pattern = re.compile(r"def\s+chunk_\d+\s*:\s*List\s+Nat\s*:=\s*\[([^\]]*)\]", re.DOTALL)
    matches = pattern.findall(src)
    assert matches, "No chunk_XX definitions found in Lean source."
    offsets: list[int] = []
    for body in matches:
        offsets.extend(int(tok) for tok in re.findall(r"\d+", body))
    return offsets


def _extract_witnesses_from_lean(src: str) -> list[tuple[int, int]]:
    m = re.search(
        r"def\s+avoided_witnesses\s*:\s*List\s*\(Nat\s*×\s*Nat\)\s*:=\s*\[([^\]]*)\]",
        src,
        re.DOTALL,
    )
    assert m is not None, "avoided_witnesses definition not found."
    return [(int(p), int(r)) for p, r in re.findall(r"\((\d+),\s*(\d+)\)", m.group(1))]


# ---------------------------------------------------------------------------
# 1. Guth-Maynard (2024) Exact Cross-Multiplied Integer Zero-Density Proofs
# ---------------------------------------------------------------------------


def test_committed_guth_maynard_identities_lean_matches_exporter() -> None:
    assert DEFAULT_GM_IDENTITIES_LEAN_PATH.exists(), f"Missing {DEFAULT_GM_IDENTITIES_LEAN_PATH}"
    committed = DEFAULT_GM_IDENTITIES_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_guth_maynard_identities_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "guth_maynard_identities"
    assert cert.theorem_name == "guth_maynard_identities"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "guth_maynard_identities"

    for snippet in (
        "structure Q where",
        "def A_Ing (s : Q) : Q",
        "def A_Hux (s : Q) : Q",
        "def A_GM  (s : Q) : Q",
        "def thetaZD (a : Q) : Q",
        "def thetaAA (a : Q) : Q",
        "theorem gm_lt_ingham_of_gt_seven_tenths",
        "theorem gm_lt_huxley_of_lt_four_fifths",
        "theorem thetaZD_lt_of_lt",
        "theorem thetaAA_lt_of_lt",
        "theorem A_GM_7_10_eq_30_13",
        "theorem A_GM_4_5_eq_15_7",
        "theorem theta_ZD_GM_eq_17_30",
        "theorem theta_aa_GM_eq_2_15",
        "theorem Delta_GM_eq_1_60",
        "theorem guth_maynard_identities",
    ):
        assert snippet in committed


def test_guth_maynard_identities_exact_fraction_crosscheck() -> None:
    """Cross-check every formalized integer identity against `zero_density_antedb`."""
    ing = LITERATURE_ZD_BOUNDS["Ingham_1940"]
    hux = LITERATURE_ZD_BOUNDS["Huxley_1972"]
    gm = LITERATURE_ZD_BOUNDS["Guth_Maynard_2024"]

    assert gm.evaluate(Fraction(7, 10)) == Fraction(30, 13)
    assert ing.evaluate(Fraction(7, 10)) == Fraction(30, 13)
    assert 150 * 13 == 30 * 65 == 1950

    assert gm.evaluate(Fraction(4, 5)) == Fraction(15, 7)
    assert hux.evaluate(Fraction(4, 5)) == Fraction(15, 7)
    assert 75 * 7 == 15 * 35 == 525

    assert gm.evaluate(Fraction(9, 10)) == Fraction(2, 1)
    assert 150 * 1 == 2 * 75 == 150

    report = compute_zero_density_cascade()
    gm_entry = report.entries["Ingham+Guth_Maynard+Huxley"]
    hux_entry = report.entries["Ingham+Huxley"]

    assert gm_entry.a_max == Fraction(30, 13)
    assert hux_entry.a_max == Fraction(12, 5)
    assert gm_entry.theta_zd == Fraction(17, 30)
    assert hux_entry.theta_zd == Fraction(7, 12)
    assert gm_entry.theta_almost_all == Fraction(2, 15)
    assert hux_entry.theta_almost_all == Fraction(1, 6)
    assert hux_entry.theta_zd - gm_entry.theta_zd == Fraction(1, 60)
    assert hux_entry.theta_almost_all - gm_entry.theta_almost_all == Fraction(1, 30)
    assert 4 * 15 == 2 * 30 == 60
    assert 6 * 60 == 1 * 360 == 360


# ---------------------------------------------------------------------------
# 2. Elliott-Halberstam k = 54, H_2 <= 276 Admissible Tuple Certificate
# ---------------------------------------------------------------------------


def test_committed_admissible_k54_d276_lean_verified() -> None:
    assert DEFAULT_K54_LEAN_PATH.exists(), f"Missing {DEFAULT_K54_LEAN_PATH}"
    committed = DEFAULT_K54_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    expected_offsets = get_eh_k54_record_tuple()
    assert len(expected_offsets) == 54
    assert expected_offsets[0] == 0
    assert expected_offsets[-1] == 270
    assert expected_offsets[-1] <= 276

    cert = export_admissible_k54_d276_lean()
    assert cert.certificate_type == "large_admissible_tuple"
    assert cert.theorem_name == "admissible_k54_d276"
    assert cert.metadata["k"] == 54
    assert cert.metadata["diameter"] == 270
    assert cert.metadata["target_diameter_bound"] == 276
    assert cert.metadata["num_primes"] == 16
    assert cert.lean_source == committed

    parsed_offsets = _extract_chunks_from_lean(committed)
    assert parsed_offsets == expected_offsets
    assert all(parsed_offsets[i] < parsed_offsets[i + 1] for i in range(53))

    witnesses = _extract_witnesses_from_lean(committed)
    expected_primes = [int(p) for p in primes_up_to(54)]
    assert len(witnesses) == len(expected_primes) == 16
    assert [p for p, _ in witnesses] == expected_primes
    for p, r in witnesses:
        assert 1 < p and 0 <= r < p
        assert all(h % p != r for h in parsed_offsets)

    for thm in (
        "tuple54_length",
        "tuple54_first",
        "tuple54_last",
        "tuple54_diameter",
        "tuple54_diameter_le_276",
        "tuple54_strictly_increasing",
        "tuple54_avoids_all_witnesses",
        "admissible_k54_d276",
    ):
        assert f"theorem {thm}" in committed


# ---------------------------------------------------------------------------
# 3. Conditional theta* = 0.5714 (H_2 < 10,000) k = 1,223, diam = 9,996 Certificate
# ---------------------------------------------------------------------------


def test_committed_admissible_k1223_d9996_lean_verified() -> None:
    assert DEFAULT_K1223_LEAN_PATH.exists(), f"Missing {DEFAULT_K1223_LEAN_PATH}"
    committed = DEFAULT_K1223_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    expected_offsets = get_theta_05714_k1223_record_tuple()
    assert len(expected_offsets) == 1223
    assert expected_offsets[0] == 0
    assert expected_offsets[-1] == 9996

    cert = export_admissible_k1223_d9996_lean()
    assert cert.certificate_type == "large_admissible_tuple"
    assert cert.theorem_name == "admissible_k1223_d9996"
    assert cert.metadata["k"] == 1223
    assert cert.metadata["diameter"] == 9996
    assert cert.metadata["num_primes"] == 200
    assert cert.metadata["num_chunks"] == 23
    assert cert.lean_source == committed

    parsed_offsets = _extract_chunks_from_lean(committed)
    assert parsed_offsets == expected_offsets
    assert all(parsed_offsets[i] < parsed_offsets[i + 1] for i in range(1222))

    witnesses = _extract_witnesses_from_lean(committed)
    expected_primes = [int(p) for p in primes_up_to(1223)]
    assert len(witnesses) == len(expected_primes) == 200
    assert [p for p, _ in witnesses] == expected_primes
    for p, r in witnesses:
        assert 1 < p and 0 <= r < p
        assert all(h % p != r for h in parsed_offsets)

    for thm in (
        "chunkAvoids_append",
        "allWitnessesAvoid_append",
        "strictlyInc_append",
        "concatChunks_length",
        "tuple1223_length",
        "tuple1223_first",
        "tuple1223_last",
        "tuple1223_diameter",
        "tuple1223_strictly_increasing",
        "tuple1223_avoids_all_witnesses",
        "admissible_k1223_d9996",
    ):
        assert f"theorem {thm}" in committed


# ---------------------------------------------------------------------------
# 4. Batch Generation, Validation & Optional Live Lean 4 Verification
# ---------------------------------------------------------------------------


def test_generate_phase15_lean_records_and_validation(tmp_path: Path) -> None:
    generated = generate_phase15_lean_records(output_dir=tmp_path, verify=False)
    assert set(generated.keys()) == {
        "guth_maynard_identities",
        "admissible_k54_d276",
        "admissible_k1223_d9996",
    }
    for filename, key in (
        ("guth_maynard_identities.lean", "guth_maynard_identities"),
        ("admissible_k54_d276.lean", "admissible_k54_d276"),
        ("admissible_k1223_d9996.lean", "admissible_k1223_d9996"),
    ):
        p = tmp_path / filename
        assert p.exists()
        assert p.read_text(encoding="utf-8") == generated[key].lean_source

    with pytest.raises(ValueError, match="k=54"):
        export_admissible_k54_d276_lean([0, 2, 6])
    with pytest.raises(ValueError, match="k=1223"):
        export_admissible_k1223_d9996_lean([0, 2, 6])


def test_phase15_lean_records_verify_if_lean_installed(tmp_path: Path) -> None:
    for filename, cert in (
        ("guth_maynard_identities.lean", export_guth_maynard_identities_lean()),
        ("admissible_k54_d276.lean", export_admissible_k54_d276_lean()),
        ("admissible_k1223_d9996.lean", export_admissible_k1223_d9996_lean()),
    ):
        verified = verify_lean_certificate(cert, output_path=tmp_path / filename)
        assert (tmp_path / filename).exists()
        if check_lean_installed() is not None:
            assert verified.verified_by_lean is True, f"Lean 4 failed on {filename}:\n{verified.lean_stdout}"
        else:
            assert verified.verified_by_lean is None
