"""Tests for Phase 13 Workstream 4: Core Lean 4 Long-Pair Indicator Lemma & H_2 Barriers."""

from __future__ import annotations

import json
import re
from pathlib import Path

from hl1_harness.lean_export import (
    LeanCertificate,
    check_lean_installed,
    verify_lean_certificate,
)
from hl1_harness.lean_formal_3409 import (
    DEFAULT_PHASE13_LEAN_DIR,
    export_long_pair_and_barrier_lean,
    generate_phase13_lean_long_pair,
)

LONG_PAIR_LEAN = DEFAULT_PHASE13_LEAN_DIR / "long_pair_lemma.lean"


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


def test_committed_long_pair_lemma_lean_matches_exporter() -> None:
    assert LONG_PAIR_LEAN.exists(), f"Missing {LONG_PAIR_LEAN}"
    committed = LONG_PAIR_LEAN.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_long_pair_and_barrier_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "long_pair_barrier"
    assert cert.theorem_name == "long_pair_indicator_bound"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "long_pair_indicator_bound"

    for snippet in (
        "def countLongPairsWith (x : Nat) : List Nat → Nat → Nat",
        "def countLongPairs : List Nat → Nat → Nat",
        "def NoCloseTriple (D : Nat) : List Nat → Prop",
        "theorem countLongPairsWith_ge_one_of_second",
        "theorem long_pair_indicator_bound (D : Nat) (ps : List Nat)",
        "theorem standard_simplex_barrier_20232",
        "6 * 340 + 2 * 341 + 250 = 2972",
        "6 * 2322 + 2 * 2328 + 1644 = 20232",
        "20232 > 19844",
        "theorem h2_10k_block_chaining_barrier",
        "4 * 2322 + 600 = 9888",
        "5 * 2322 = 11610",
        "theorem long_pair_concrete_sanity",
    ):
        assert snippet in committed


def test_long_pair_indicator_bound_python_crosscheck() -> None:
    """Independently cross-check the exact recurrence on diverse sequences."""

    def count_long_pairs(ps: list[int], D: int) -> int:
        total = 0
        for i, a in enumerate(ps):
            for b in ps[i + 1 :]:
                if b > a + D:
                    total += 1
        return total

    def no_close_triple(ps: list[int], D: int) -> bool:
        return all(ps[i + 2] > ps[i] + D for i in range(len(ps) - 2))

    samples = [
        ([], 10),
        ([5], 10),
        ([5, 8], 10),
        ([0, 6, 12, 18, 24], 10),
        ([0, 1, 12, 13, 24, 25, 36], 10),
        ([0, 100, 200, 300], 50),
    ]
    for ps, D in samples:
        assert no_close_triple(ps, D)
        assert max(0, len(ps) - 2) <= count_long_pairs(ps, D)

    # Exact barrier arithmetic checks
    assert 6 * 340 + 2 * 341 + 250 == 2972
    assert 6 * 2322 + 2 * 2328 + 1644 == 20232
    assert 20232 > 19844
    assert 4 * 341 + 105 == 1469
    assert 4 * 2322 + 600 == 9888 <= 10000
    assert 5 * 2322 == 11610 > 10000


def test_generate_phase13_lean_long_pair_into_tmp(tmp_path: Path) -> None:
    cert = generate_phase13_lean_long_pair(output_dir=tmp_path, verify=False)
    out_file = tmp_path / "long_pair_lemma.lean"
    assert out_file.exists()
    assert out_file.read_text(encoding="utf-8") == cert.lean_source


def test_phase13_long_pair_verifies_if_lean_installed(tmp_path: Path) -> None:
    cert = export_long_pair_and_barrier_lean(metadata={"origin": "phase13_test"})
    assert cert.metadata["origin"] == "phase13_test"

    verified = verify_lean_certificate(cert, output_path=tmp_path / "long_pair_lemma.lean")
    assert (tmp_path / "long_pair_lemma.lean").exists()
    if check_lean_installed() is not None:
        assert verified.verified_by_lean is True, f"Lean 4 failed:\n{verified.lean_stdout}"
    else:
        assert verified.verified_by_lean is None
