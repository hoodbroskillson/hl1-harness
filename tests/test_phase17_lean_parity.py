"""Tests for Phase 17 Track 36: Core Lean 4 EH k=445 Tuple & Selberg Parity Barrier."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from hl1_harness.lean_eh445_and_bounds import (
    DEFAULT_K445_LEAN_PATH,
    DEFAULT_PARITY_LEAN_PATH,
    export_admissible_k445_d3210_lean,
    export_sieve_parity_barrier_lean,
    generate_phase17_lean_parity,
    get_eh_k445_record_tuple,
)
from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)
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
# 1. Elliott-Halberstam H_3 <= 3,210 (k = 445) Admissible Tuple Certificate
# ---------------------------------------------------------------------------


def test_committed_admissible_k445_d3210_lean_verified() -> None:
    assert DEFAULT_K445_LEAN_PATH.exists(), f"Missing {DEFAULT_K445_LEAN_PATH}"
    committed = DEFAULT_K445_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    expected_offsets = get_eh_k445_record_tuple()
    assert len(expected_offsets) == 445
    assert expected_offsets[0] == 0
    assert expected_offsets[-1] == 3210

    cert = export_admissible_k445_d3210_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "large_admissible_tuple"
    assert cert.theorem_name == "admissible_k445_d3210"
    assert cert.metadata["k"] == 445
    assert cert.metadata["diameter"] == 3210
    assert cert.metadata["num_primes"] == 86
    assert cert.metadata["num_chunks"] == 9
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "admissible_k445_d3210"

    parsed_offsets = _extract_chunks_from_lean(committed)
    assert parsed_offsets == expected_offsets
    assert all(parsed_offsets[i] < parsed_offsets[i + 1] for i in range(444))

    witnesses = _extract_witnesses_from_lean(committed)
    expected_primes = [int(p) for p in primes_up_to(445)]
    assert len(witnesses) == len(expected_primes) == 86
    assert [p for p, _ in witnesses] == expected_primes
    for p, r in witnesses:
        assert 1 < p and 0 <= r < p
        assert all(h % p != r for h in parsed_offsets), f"Offset hit avoided residue {r} mod {p}"

    for thm in (
        "tuple445_length",
        "tuple445_first",
        "tuple445_last",
        "tuple445_diameter",
        "tuple445_strictly_increasing",
        "tuple445_avoids_all_witnesses",
        "admissible_k445_d3210",
    ):
        assert f"theorem {thm}" in committed


# ---------------------------------------------------------------------------
# 2. Selberg Parity-Blindness Theorem (`sieve_parity_barrier.lean`)
# ---------------------------------------------------------------------------


def test_committed_sieve_parity_barrier_lean_matches_exporter() -> None:
    assert DEFAULT_PARITY_LEAN_PATH.exists(), f"Missing {DEFAULT_PARITY_LEAN_PATH}"
    committed = DEFAULT_PARITY_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_sieve_parity_barrier_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "sieve_parity_barrier"
    assert cert.theorem_name == "selberg_parity_blindness_even"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "selberg_parity_blindness_even"

    for snippet in (
        "def dot : List Int → List Int → Int",
        "def vecAdd : List Int → List Int → List Int",
        "def vecNeg : List Int → List Int",
        "def SameLen : List Int → List Int → Prop",
        "theorem sameLen_vecNeg_right",
        "theorem dot_vecAdd_right",
        "theorem dot_vecNeg_right",
        "theorem selberg_parity_blindness_even",
        "theorem selberg_parity_blindness_odd",
        "theorem selberg_parity_barrier_no_lower_bound",
        "theorem selberg_parity_barrier_contradiction",
        "theorem selberg_parity_concrete_sanity",
    ):
        assert snippet in committed


def test_sieve_parity_barrier_python_crosscheck() -> None:
    sample_a = [1, 1, 1, 1, 1, 1]
    sample_lam = [1, -1, -1, 1, -1, 1]  # Liouville lambda(1..6)
    sample_w = [1, 1, 1, 1, 1, 1]

    a_even = [x + y for x, y in zip(sample_a, sample_lam)]
    a_odd = [x - y for x, y in zip(sample_a, sample_lam)]
    assert a_even == [2, 0, 0, 2, 0, 2]
    assert a_odd == [0, 2, 2, 0, 2, 0]

    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    assert dot(sample_w, sample_lam) == 0
    assert dot(sample_w, sample_a) == 6
    assert dot(sample_w, a_even) == dot(sample_w, sample_a) == 6
    assert dot(sample_w, a_odd) == dot(sample_w, sample_a) == 6


# ---------------------------------------------------------------------------
# 3. Batch Generation, Validation & Optional Live Lean 4 Verification
# ---------------------------------------------------------------------------


def test_generate_phase17_lean_parity_and_verify_if_installed(tmp_path: Path) -> None:
    generated = generate_phase17_lean_parity(output_dir=tmp_path, verify=False)
    assert set(generated.keys()) == {"admissible_k445_d3210", "sieve_parity_barrier"}
    for filename, key in (
        ("admissible_k445_d3210.lean", "admissible_k445_d3210"),
        ("sieve_parity_barrier.lean", "sieve_parity_barrier"),
    ):
        p = tmp_path / filename
        assert p.exists()
        assert p.read_text(encoding="utf-8") == generated[key].lean_source

        verified = verify_lean_certificate(generated[key], output_path=p)
        if check_lean_installed() is not None:
            assert verified.verified_by_lean is True, f"Lean 4 failed on {filename}:\n{verified.lean_stdout}"
        else:
            assert verified.verified_by_lean is None

    with pytest.raises(ValueError, match="k=445"):
        export_admissible_k445_d3210_lean([0, 2, 6])
