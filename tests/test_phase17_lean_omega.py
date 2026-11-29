"""Tests for Phase 17 Track 35: Core Lean 4 4-Feature Telescoping & Exponent-Pair Algebra."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re

from hl1_harness.lean_4feat_and_dusart import (
    DEFAULT_EXPONENT_PAIR_LEAN_PATH,
    DEFAULT_FOUR_FEAT_LEAN_PATH,
    export_exponent_pair_algebra_lean,
    export_four_feature_telescoping_lean,
    generate_phase17_lean_omega,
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
# 1. Nested 4-Feature (M_1, M_2, M_3, S) Telescoping Proof Tests
# ---------------------------------------------------------------------------


def test_committed_four_feature_telescoping_lean_matches_exporter() -> None:
    assert DEFAULT_FOUR_FEAT_LEAN_PATH.exists(), f"Missing {DEFAULT_FOUR_FEAT_LEAN_PATH}"
    committed = DEFAULT_FOUR_FEAT_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_four_feature_telescoping_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "four_feature_telescoping"
    assert cert.theorem_name == "nestedTelescopeSum_eq_boundary_diff"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "nestedTelescopeSum_eq_boundary_diff"

    for snippet in (
        "def nestedTelescopeSum (lo : Int) : List (List Int) → Int",
        "def nestedLastOr (lo : Int) : List (List Int) → Int",
        "def scaledNestedTelescopeSum (scale lo : Int) : List (List Int) → Int",
        "def NestedMonotoneFrom (lo : Int) : List (List Int) → Prop",
        "theorem telescopeSum_eq_boundary_diff",
        "theorem nestedTelescopeSum_eq_boundary_diff",
        "theorem scaledNestedTelescopeSum_eq_scale_mul_diff",
        "theorem scaledNestedTelescopeSum_eq_boundary_diff",
        "theorem four_feature_shell_conservation",
        "theorem nestedTelescopeSum_nonneg_of_monotone",
        "theorem four_feature_concrete_sanity",
    ):
        assert snippet in committed


def test_four_feature_telescoping_python_crosscheck() -> None:
    def telescope_sum(lo: int, xs: list[int]) -> int:
        total, prev = 0, lo
        for x in xs:
            total += x - prev
            prev = x
        return total

    def last_or(lo: int, xs: list[int]) -> int:
        return xs[-1] if xs else lo

    def nested_telescope_sum(lo: int, rows: list[list[int]]) -> int:
        total, cur = 0, lo
        for r in rows:
            total += telescope_sum(cur, r)
            cur = last_or(cur, r)
        return total

    def nested_last_or(lo: int, rows: list[list[int]]) -> int:
        cur = lo
        for r in rows:
            cur = last_or(cur, r)
        return cur

    rows = [[400, 1200], [2100, 3500], [5000, 7200]]
    scale = 4
    assert nested_last_or(0, rows) == 7200
    assert nested_telescope_sum(0, rows) == 7200
    assert scale * nested_telescope_sum(0, rows) == 28800
    diag = (10000 - 5800) - scale * nested_last_or(0, rows)
    assert scale * nested_telescope_sum(0, rows) + diag == 4200
    assert nested_telescope_sum(17, []) == 0
    assert nested_telescope_sum(17, [[], [20, 25], []]) == 25 - 17


# ---------------------------------------------------------------------------
# 2. Exact Exponent-Pair Algebra (A/B, Bourgain, Huxley, BAA) Tests
# ---------------------------------------------------------------------------


def test_committed_exponent_pair_algebra_lean_matches_exporter() -> None:
    assert DEFAULT_EXPONENT_PAIR_LEAN_PATH.exists(), f"Missing {DEFAULT_EXPONENT_PAIR_LEAN_PATH}"
    committed = DEFAULT_EXPONENT_PAIR_LEAN_PATH.read_text(encoding="utf-8")
    _assert_core_lean_hygiene(committed)

    cert = export_exponent_pair_algebra_lean()
    assert isinstance(cert, LeanCertificate)
    assert cert.certificate_type == "exponent_pair_algebra"
    assert cert.theorem_name == "exponent_pair_algebra_master"
    assert cert.lean_source == committed
    assert json.loads(json.dumps(cert.to_dict()))["theorem_name"] == "exponent_pair_algebra_master"

    for snippet in (
        "structure ExpPair where",
        "def B_proc (p : ExpPair) : ExpPair",
        "def A_proc (p : ExpPair) : ExpPair",
        "def muHalf (p : ExpPair) : Q",
        "def deltaDiv (p : ExpPair) : Q",
        "theorem B_proc_involution",
        "theorem B_proc_valid",
        "theorem A_proc_valid",
        "theorem Bourgain_mu_eq_13_84",
        "theorem Huxley_mu_eq_32_205",
        "theorem Bourgain_mu_lt_Huxley",
        "theorem BAA_Bourgain_eq_76_207_110_207",
        "theorem BAA_Bourgain_delta_eq_93_283",
        "theorem exponent_pair_algebra_master",
    ):
        assert snippet in committed


def test_exponent_pair_algebra_exact_fraction_crosscheck() -> None:
    def a_proc(k: Fraction, ell: Fraction) -> tuple[Fraction, Fraction]:
        return (k / (2 * k + 2), (k + ell + 1) / (2 * k + 2))

    def b_proc(k: Fraction, ell: Fraction) -> tuple[Fraction, Fraction]:
        return (ell - Fraction(1, 2), k + Fraction(1, 2))

    def mu_half(k: Fraction, ell: Fraction) -> Fraction:
        return (k + ell - Fraction(1, 2)) / 2

    def delta_div(k: Fraction, ell: Fraction) -> Fraction:
        return (k + ell) / (2 * k + 2)

    bourgain = (Fraction(13, 84), Fraction(55, 84))
    huxley = (Fraction(32, 205), Fraction(269, 410))

    assert b_proc(*b_proc(*bourgain)) == bourgain
    assert b_proc(*b_proc(*huxley)) == huxley

    assert mu_half(*bourgain) == Fraction(13, 84)
    assert mu_half(*huxley) == Fraction(32, 205)
    assert mu_half(*bourgain) < mu_half(*huxley)

    assert delta_div(*bourgain) == Fraction(34, 97)
    assert delta_div(*huxley) == Fraction(111, 316)

    baa = b_proc(*a_proc(*a_proc(*bourgain)))
    assert baa == (Fraction(76, 207), Fraction(110, 207))
    assert delta_div(*baa) == Fraction(93, 283)
    assert delta_div(*baa) < delta_div(*bourgain)


# ---------------------------------------------------------------------------
# 3. Batch Generation & Optional Live Lean 4 Verification
# ---------------------------------------------------------------------------


def test_generate_phase17_lean_omega_and_verify_if_installed(tmp_path: Path) -> None:
    generated = generate_phase17_lean_omega(output_dir=tmp_path, verify=False)
    assert set(generated.keys()) == {"four_feature_telescoping", "exponent_pair_algebra"}
    for filename, key in (
        ("four_feature_telescoping.lean", "four_feature_telescoping"),
        ("exponent_pair_algebra.lean", "exponent_pair_algebra"),
    ):
        p = tmp_path / filename
        assert p.exists()
        assert p.read_text(encoding="utf-8") == generated[key].lean_source

        verified = verify_lean_certificate(generated[key], output_path=p)
        if check_lean_installed() is not None:
            assert verified.verified_by_lean is True, f"Lean 4 failed on {filename}:\n{verified.lean_stdout}"
        else:
            assert verified.verified_by_lean is None
