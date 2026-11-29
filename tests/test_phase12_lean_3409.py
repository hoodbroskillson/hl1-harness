"""Tests for Phase 12 Workstream 4: Core Lean 4 Flagship k=3,409 & LP Weak Duality Certificates."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)
from hl1_harness.lean_formal_3409 import (
    DEFAULT_PHASE12_LEAN_DIR,
    DEFAULT_TUPLE_3409_PATH,
    export_large_tuple_witness_lean,
    export_lp_weak_duality_lean,
    generate_phase12_lean_certificates,
    load_tuple_file,
)
from hl1_harness.singular_series import primes_up_to

ADMISSIBLE_3409_LEAN = DEFAULT_PHASE12_LEAN_DIR / "admissible_k3409_d30634.lean"
LP_DUAL_LEAN = DEFAULT_PHASE12_LEAN_DIR / "lp_dual_certificate.lean"


def _strip_lean_comments(src: str) -> str:
    """Remove `-- ...` single-line comments from Lean 4 source."""
    return "\n".join(line.split("--", 1)[0] for line in src.splitlines())


def _assert_core_lean_hygiene(src: str) -> None:
    """Verify zero Mathlib, zero sorry, zero axiom, zero native_decide, and balanced syntax."""
    code = _strip_lean_comments(src)
    assert "import Mathlib" not in src
    assert not re.search(r"^\s*import\b", code, flags=re.MULTILINE)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    assert not re.search(r"\bnative_decide\b", code)
    assert "namespace HL1" in code
    assert "end HL1" in code
    assert "theorem " in code

    # Balanced delimiters across code (excluding comments)
    for open_ch, close_ch in (("(", ")"), ("[", "]"), ("{", "}"), ("⟨", "⟩")):
        assert code.count(open_ch) == code.count(close_ch), (
            f"Unbalanced delimiter {open_ch}{close_ch}: "
            f"{code.count(open_ch)} vs {code.count(close_ch)}"
        )


def _extract_chunks_from_lean(src: str) -> list[int]:
    """Parse all `def chunk_XX : List Nat := [...]` blocks from a generated Lean file."""
    pattern = re.compile(r"def\s+chunk_\d+\s*:\s*List\s+Nat\s*:=\s*\[([^\]]*)\]", re.DOTALL)
    matches = pattern.findall(src)
    assert matches, "No chunk_XX definitions found in Lean source."
    offsets: list[int] = []
    for body in matches:
        nums = [int(tok) for tok in re.findall(r"\d+", body)]
        offsets.extend(nums)
    return offsets


def _extract_witnesses_from_lean(src: str) -> list[tuple[int, int]]:
    """Parse `def avoided_witnesses : List (Nat × Nat) := [...]` from Lean source."""
    m = re.search(
        r"def\s+avoided_witnesses\s*:\s*List\s*\(Nat\s*×\s*Nat\)\s*:=\s*\[([^\]]*)\]",
        src,
        re.DOTALL,
    )
    assert m is not None, "avoided_witnesses definition not found."
    return [(int(p), int(r)) for p, r in re.findall(r"\((\d+),\s*(\d+)\)", m.group(1))]


# ---------------------------------------------------------------------------
# 1. Flagship k = 3,409 Tuple Admissibility Formalization
# ---------------------------------------------------------------------------


def test_committed_admissible_k3409_lean_matches_tuple_file() -> None:
    assert DEFAULT_TUPLE_3409_PATH.exists(), f"Missing {DEFAULT_TUPLE_3409_PATH}"
    assert ADMISSIBLE_3409_LEAN.exists(), f"Missing {ADMISSIBLE_3409_LEAN}"

    expected_offsets = load_tuple_file(DEFAULT_TUPLE_3409_PATH)
    assert len(expected_offsets) == 3409
    assert expected_offsets[0] == 0
    assert expected_offsets[-1] == 30634
    assert all(expected_offsets[i] < expected_offsets[i + 1] for i in range(3408))

    src = ADMISSIBLE_3409_LEAN.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(src)

    parsed_offsets = _extract_chunks_from_lean(src)
    assert parsed_offsets == expected_offsets

    witnesses = _extract_witnesses_from_lean(src)
    expected_primes = [int(p) for p in primes_up_to(3409)]
    assert len(witnesses) == len(expected_primes) == 479
    assert [p for p, _ in witnesses] == expected_primes

    # Independently verify every prime witness avoids all 3,409 offsets
    for p, r in witnesses:
        assert 1 < p
        assert 0 <= r < p
        assert all(h % p != r for h in parsed_offsets), f"Offset hit avoided residue {r} mod {p}"

    # Verify key theorems exist
    for thm in (
        "chunkAvoids_append",
        "allWitnessesAvoid_nil",
        "allWitnessesAvoid_append",
        "allWitnessesAvoid_cons_chunk",
        "concatChunks_length",
        "strictlyInc_append",
        "strictlyInc_cons_chunk",
        "tuple3409_length",
        "tuple3409_first",
        "tuple3409_last",
        "tuple3409_diameter",
        "tuple3409_strictly_increasing",
        "avoided_witnesses_valid",
        "avoided_witnesses_length",
        "tuple3409_avoids_all_witnesses",
        "admissible_k3409_d30634",
    ):
        assert f"theorem {thm}" in src


def test_export_large_tuple_witness_lean_reproduces_committed_file() -> None:
    cert = export_large_tuple_witness_lean(tuple_path=DEFAULT_TUPLE_3409_PATH, chunk_size=54)
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "large_admissible_tuple"
    assert cert.theorem_name == "admissible_k3409_d30634"
    assert cert.metadata["k"] == 3409
    assert cert.metadata["diameter"] == 30634
    assert cert.metadata["num_primes"] == 479
    assert cert.metadata["num_chunks"] == 64
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "admissible_k3409_d30634"

    committed = ADMISSIBLE_3409_LEAN.read_text(encoding="utf-8")
    assert cert.lean_source == committed


def test_export_large_tuple_witness_lean_small_custom_and_validation() -> None:
    cert = export_large_tuple_witness_lean([0, 2, 6, 8, 12], chunk_size=2)
    _assert_core_lean_hygiene(cert.lean_source)
    assert cert.metadata["k"] == 5
    assert cert.metadata["diameter"] == 12
    assert cert.metadata["num_chunks"] == 3
    assert _extract_chunks_from_lean(cert.lean_source) == [0, 2, 6, 8, 12]

    with pytest.raises(ValueError, match="chunk_size"):
        export_large_tuple_witness_lean([0, 2], chunk_size=0)
    with pytest.raises(ValueError, match="empty"):
        export_large_tuple_witness_lean([])
    with pytest.raises(ValueError, match="non-negative"):
        export_large_tuple_witness_lean([-2, 0, 4])
    with pytest.raises(ValueError, match="strictly increasing"):
        export_large_tuple_witness_lean([0, 6, 2])
    with pytest.raises(ValueError, match="inadmissible"):
        export_large_tuple_witness_lean([0, 1])


# ---------------------------------------------------------------------------
# 2. Core Lean 4 LP Weak Duality & Farkas Certificate
# ---------------------------------------------------------------------------


def test_committed_lp_dual_certificate_lean_universal_proofs() -> None:
    assert LP_DUAL_LEAN.exists(), f"Missing {LP_DUAL_LEAN}"
    src = LP_DUAL_LEAN.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(src)

    cert = export_lp_weak_duality_lean()
    assert cert.certificate_type == "lp_weak_duality"
    assert cert.theorem_name == "lp_weak_duality"
    assert cert.lean_source == src
    assert cert.metadata["primal_obj"] == 8800
    assert cert.metadata["dual_obj"] == 8800
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "lp_weak_duality"

    # Definitions and universal inductive proofs over List Int
    for snippet in (
        "def dot : List Int → List Int → Int",
        "def vecScale (s : Int) : List Int → List Int",
        "def vecAdd : List Int → List Int → List Int",
        "def matVec : List (List Int) → List Int → List Int",
        "def matTVec : List (List Int) → List Int → List Int",
        "def AllNonneg : List Int → Prop",
        "def VecLe : List Int → List Int → Prop",
        "theorem int_mul_le_mul_of_nonneg_left",
        "theorem int_mul_le_mul_of_nonneg_right",
        "theorem dot_vecAdd_left",
        "theorem dot_vecScale_left",
        "theorem dot_matTVec_eq_dot_matVec",
        "theorem dot_le_of_nonneg_left",
        "theorem dot_le_of_nonneg_right",
        "theorem dot_nonneg_of_nonneg",
        "theorem lp_weak_duality",
        "theorem farkas_primal_infeasible",
        "theorem harman_lp_dual_concrete_sanity",
    ):
        assert snippet in src


def test_export_lp_weak_duality_lean_custom_sample_and_validation() -> None:
    cert = export_lp_weak_duality_lean(
        sample_A=[[2, 1], [1, 3]],
        sample_b=[10, 15],
        sample_c=[3, 4],
        sample_x=[3, 4],
        sample_y=[1, 1],
        metadata={"origin": "unit_test"},
    )
    _assert_core_lean_hygiene(cert.lean_source)
    # primal: 3*3 + 4*4 = 25; dual: 1*10 + 1*15 = 25
    assert cert.metadata["primal_obj"] == 25
    assert cert.metadata["dual_obj"] == 25
    assert cert.metadata["origin"] == "unit_test"

    with pytest.raises(ValueError, match="Primal infeasibility"):
        export_lp_weak_duality_lean(
            sample_A=[[1, 1]],
            sample_b=[5],
            sample_c=[1, 1],
            sample_x=[4, 4],
            sample_y=[1],
        )
    with pytest.raises(ValueError, match="Dual infeasibility"):
        export_lp_weak_duality_lean(
            sample_A=[[1, 1]],
            sample_b=[10],
            sample_c=[5, 5],
            sample_x=[1, 1],
            sample_y=[1],
        )
    with pytest.raises(ValueError, match="non-negative"):
        export_lp_weak_duality_lean(
            sample_A=[[1, 1]],
            sample_b=[10],
            sample_c=[1, 1],
            sample_x=[-1, 2],
            sample_y=[1],
        )


# ---------------------------------------------------------------------------
# 3. Lean 4 Binary Verification Integration (CI & Local Graceful Skip)
# ---------------------------------------------------------------------------


def test_phase12_lean_certificates_verify_if_lean_installed(tmp_path: Path) -> None:
    # Small chunked tuple (fast even in CI) + full LP weak duality certificate
    small_tuple_cert = export_large_tuple_witness_lean([0, 2, 6, 8, 12, 18, 20], chunk_size=3)
    lp_cert = export_lp_weak_duality_lean()

    v_tuple = verify_lean_certificate(small_tuple_cert, output_path=tmp_path / "small_chunked.lean")
    v_lp = verify_lean_certificate(lp_cert, output_path=tmp_path / "lp_dual.lean")

    assert (tmp_path / "small_chunked.lean").exists()
    assert (tmp_path / "lp_dual.lean").exists()

    if check_lean_installed() is not None:
        assert v_tuple.verified_by_lean is True, f"Lean 4 failed on small_chunked:\n{v_tuple.lean_stdout}"
        assert v_lp.verified_by_lean is True, f"Lean 4 failed on lp_dual:\n{v_lp.lean_stdout}"
    else:
        assert v_tuple.verified_by_lean is None
        assert v_lp.verified_by_lean is None


def test_generate_phase12_lean_certificates_into_tmp(tmp_path: Path) -> None:
    certs = generate_phase12_lean_certificates(output_dir=tmp_path, verify=False)
    assert set(certs.keys()) == {"admissible_k3409_d30634", "lp_dual_certificate"}
    assert (tmp_path / "admissible_k3409_d30634.lean").exists()
    assert (tmp_path / "lp_dual_certificate.lean").exists()
