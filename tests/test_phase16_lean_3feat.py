"""Tests for Phase 16 Track 15: Core Lean 4 k=3,406 World Record & 3-Feature Telescoping."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from hl1_harness.lean_3feat_and_3406 import (
    DEFAULT_K3406_LEAN_PATH,
    DEFAULT_TELESCOPING_LEAN_PATH,
    export_admissible_k3406_d30606_lean,
    export_three_feature_telescoping_lean,
    generate_phase16_lean_3feat,
    load_bv_k3406_record_tuple,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)
from hl1_harness.lean_formal_3409 import DEFAULT_TUPLE_3409_PATH, load_tuple_file
from hl1_harness.singular_series import primes_up_to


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
# 1. Classical-BV World Record k = 3,406, Diameter 30,606 Certificate
# ---------------------------------------------------------------------------


def test_committed_admissible_k3406_d30606_lean_verified() -> None:
    assert DEFAULT_TUPLE_3409_PATH.exists(), f"Missing {DEFAULT_TUPLE_3409_PATH}"
    assert DEFAULT_K3406_LEAN_PATH.exists(), f"Missing {DEFAULT_K3406_LEAN_PATH}"

    raw_3409 = load_tuple_file(DEFAULT_TUPLE_3409_PATH)
    expected_shifted = [x - raw_3409[2] for x in raw_3409[2:3408]]
    assert load_bv_k3406_record_tuple() == expected_shifted
    assert len(expected_shifted) == 3406
    assert expected_shifted[0] == 0
    assert expected_shifted[-1] == 30606

    committed = DEFAULT_K3406_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_admissible_k3406_d30606_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "large_admissible_tuple"
    assert cert.theorem_name == "admissible_k3406_d30606"
    assert cert.metadata["k"] == 3406
    assert cert.metadata["diameter"] == 30606
    assert cert.metadata["num_primes"] == 478
    assert cert.metadata["num_chunks"] == 64
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "admissible_k3406_d30606"

    parsed_offsets = _extract_chunks_from_lean(committed)
    assert parsed_offsets == expected_shifted
    assert all(parsed_offsets[i] < parsed_offsets[i + 1] for i in range(3405))

    witnesses = _extract_witnesses_from_lean(committed)
    expected_primes = [int(p) for p in primes_up_to(3406)]
    assert len(witnesses) == len(expected_primes) == 478
    assert [p for p, _ in witnesses] == expected_primes
    for p, r in witnesses:
        assert 1 < p and 0 <= r < p
        assert all(h % p != r for h in parsed_offsets), f"Offset hit avoided residue {r} mod {p}"

    for thm in (
        "chunkAvoids_append",
        "allWitnessesAvoid_append",
        "strictlyInc_append",
        "concatChunks_length",
        "tuple3406_length",
        "tuple3406_first",
        "tuple3406_last",
        "tuple3406_diameter",
        "tuple3406_strictly_increasing",
        "tuple3406_avoids_all_witnesses",
        "admissible_k3406_d30606",
    ):
        assert f"theorem {thm}" in committed


# ---------------------------------------------------------------------------
# 2. 3-Feature (M_1, M_2, S) Order-Statistic Telescoping Proof
# ---------------------------------------------------------------------------


def test_committed_three_feature_telescoping_lean_matches_exporter() -> None:
    assert DEFAULT_TELESCOPING_LEAN_PATH.exists(), f"Missing {DEFAULT_TELESCOPING_LEAN_PATH}"
    committed = DEFAULT_TELESCOPING_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_three_feature_telescoping_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "three_feature_telescoping"
    assert cert.theorem_name == "telescopeSum_eq_boundary_diff"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "telescopeSum_eq_boundary_diff"

    for snippet in (
        "def telescopeSum (lo : Int) : List Int → Int",
        "def scaledTelescopeSum (scale lo : Int) : List Int → Int",
        "def lastOr (lo : Int) : List Int → Int",
        "def MonotoneFrom (lo : Int) : List Int → Prop",
        "theorem telescopeSum_eq_boundary_diff",
        "theorem scaledTelescopeSum_eq_scale_mul_diff",
        "theorem scaledTelescopeSum_eq_boundary_diff",
        "theorem three_feature_shell_conservation",
        "theorem telescopeSum_nonneg_of_monotone",
        "theorem three_feature_concrete_sanity",
    ):
        assert snippet in committed


def test_three_feature_telescoping_python_crosscheck() -> None:
    """Independent Python verification of the telescoping and shell-conservation identities."""
    def telescope_sum(lo: int, xs: list[int]) -> int:
        total = 0
        prev = lo
        for x in xs:
            total += x - prev
            prev = x
        return total

    def scaled_telescope_sum(scale: int, lo: int, xs: list[int]) -> int:
        total = 0
        prev = lo
        for x in xs:
            total += scale * (x - prev)
            prev = x
        return total

    mu_prev = [1200, 3100, 6400]
    mu_curr = [800, 2900, 6100, 10000]
    scale = 3

    assert telescope_sum(0, mu_prev) == mu_prev[-1] - 0 == 6400
    assert scaled_telescope_sum(scale, 0, mu_prev) == scale * mu_prev[-1] == 19200
    diag = (mu_curr[3] - mu_curr[2]) - scale * mu_prev[-1]
    assert scaled_telescope_sum(scale, 0, mu_prev) + diag == mu_curr[3] - mu_curr[2] == 3900
    assert telescope_sum(0, mu_curr) == mu_curr[-1] - 0 == 10000
    assert telescope_sum(42, []) == 0


# ---------------------------------------------------------------------------
# 3. Batch Generation, Validation & Optional Live Lean 4 Verification
# ---------------------------------------------------------------------------


def test_generate_phase16_lean_3feat_and_validation(tmp_path: Path) -> None:
    generated = generate_phase16_lean_3feat(output_dir=tmp_path, verify=False)
    assert set(generated.keys()) == {
        "admissible_k3406_d30606",
        "three_feature_telescoping",
    }
    for filename, key in (
        ("admissible_k3406_d30606.lean", "admissible_k3406_d30606"),
        ("three_feature_telescoping.lean", "three_feature_telescoping"),
    ):
        p = tmp_path / filename
        assert p.exists()
        assert p.read_text(encoding="utf-8") == generated[key].lean_source

    with pytest.raises(ValueError, match="k=3406"):
        export_admissible_k3406_d30606_lean([0, 2, 6])


def test_phase16_lean_3feat_verifies_if_lean_installed(tmp_path: Path) -> None:
    for filename, cert in (
        ("admissible_k3406_d30606.lean", export_admissible_k3406_d30606_lean()),
        ("three_feature_telescoping.lean", export_three_feature_telescoping_lean()),
    ):
        verified = verify_lean_certificate(cert, output_path=tmp_path / filename)
        assert (tmp_path / filename).exists()
        if check_lean_installed() is not None:
            assert verified.verified_by_lean is True, f"Lean 4 failed on {filename}:\n{verified.lean_stdout}"
        else:
            assert verified.verified_by_lean is None
