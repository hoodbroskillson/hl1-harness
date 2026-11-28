"""Phase 6 tests: Narrow admissible k-tuple H(k) optimizer and multi-prime (m >= 2) bounded gaps certifier."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.cli import main as cli_main
from hl1_harness.harness import HL1Harness
from hl1_harness.lean_export import export_witness_record_lean
from hl1_harness.multi_prime_gaps import (
    MultiPrimeGapCertificate,
    MultiPrimeGapCertifier,
    find_min_k_separable,
    render_multi_prime_markdown,
    run_multi_prime_campaign,
    threshold_for_m,
)
from hl1_harness.polymath8b_sieve import PiecewiseRadialSieve
from hl1_harness.singular_series import is_admissible
from hl1_harness.tuple_records import (
    KNOWN_H_K_RECORDS,
    NarrowTupleOptimizer,
    NarrowTupleResult,
    render_tuple_records_markdown,
    rosser_schoenfeld_prime_window_bound,
    scan_prime_window_tuple,
    sweep_admissible_records,
)
from hl1_harness.witness_registry import WitnessRegistry


# ---------------------------------------------------------------------------
# 1. Problem 1: Narrow Admissible k-Tuple Optimizer & H(k) Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k,expected_diam", [(2, 2), (3, 6), (4, 8), (5, 12), (6, 16), (10, 32), (20, 80), (50, 246), (54, 270)])
def test_narrow_tuple_optimizer_hits_exact_known_records(k: int, expected_diam: int):
    res = NarrowTupleOptimizer(k=k, seed=42).optimize(ils_kicks=6)
    assert isinstance(res, NarrowTupleResult)
    assert res.k == k
    assert res.admissible is True
    assert res.best_tuple is not None
    assert len(res.best_tuple) == k
    assert res.best_tuple[0] == 0
    assert res.best_tuple == sorted(set(res.best_tuple))
    assert res.diameter == res.best_tuple[-1] - res.best_tuple[0]
    assert res.diameter == expected_diam
    assert res.matches_or_beats_record is True
    assert res.gap_to_record == 0
    adm, blocking = is_admissible(res.best_tuple)
    assert adm is True and blocking == []


def test_scan_prime_window_tuple_materialized_and_unmaterialized():
    diam_m, tup_m, p1, p2 = scan_prime_window_tuple(k=25, max_windows=200, materialize_tuple=True)
    diam_u, tup_u, p1_u, p2_u = scan_prime_window_tuple(k=25, max_windows=200, materialize_tuple=False)
    assert diam_m == diam_u == (p2 - p1)
    assert p1 == p1_u and p2 == p2_u
    assert tup_u is None
    assert tup_m is not None and len(tup_m) == 25
    adm, _ = is_admissible(tup_m)
    assert adm is True

    with pytest.raises(ValueError):
        scan_prime_window_tuple(k=1)
    with pytest.raises(ValueError):
        scan_prime_window_tuple(k=5, max_windows=0)


def test_rosser_schoenfeld_bound_is_rigorous_upper_bound():
    for k in (50, 200, 1000):
        actual_pw, _, _, _ = scan_prime_window_tuple(k=k, max_windows=10, materialize_tuple=False)
        rs_bound = rosser_schoenfeld_prime_window_bound(k)
        assert rs_bound >= actual_pw

    # Also verify fallback triggers cleanly when k > sieve_max_k.
    res = NarrowTupleOptimizer(k=500, seed=42).optimize(sieve_max_k=100)
    assert res.best_tuple is None
    assert res.admissible is True
    assert res.diameter == rosser_schoenfeld_prime_window_bound(500)
    assert "rosser_schoenfeld" in res.tuple_construction

    with pytest.raises(ValueError):
        rosser_schoenfeld_prime_window_bound(5)


def test_sweep_admissible_records_with_lean_export(tmp_path: Path):
    lean_dir = tmp_path / "lean_tuples"
    sweep = sweep_admissible_records(
        ks=[3, 5, 10, 50],
        seed=42,
        ils_kicks=4,
        export_lean_dir=lean_dir,
        lean_max_k=50,
    )
    assert sweep["benchmarked_count"] == 4
    assert sweep["matched_or_beat_record_count"] == 4
    assert len(sweep["lean_certificates"]) == 4

    for cert_info in sweep["lean_certificates"]:
        p = Path(cert_info["path"])
        assert p.exists()
        src = p.read_text(encoding="utf-8")
        assert "namespace HL1" in src
        assert "allAvoidedOk" in src
        assert "decide" in src
        assert "sorry" not in src

    md = render_tuple_records_markdown(sweep)
    assert "| 50 | 246 | 246 (exact) | +0 | YES |" in md


def test_narrow_tuple_optimizer_invalid_args():
    with pytest.raises(ValueError):
        NarrowTupleOptimizer(k=1)


# ---------------------------------------------------------------------------
# 2. Problem 2: Multi-Prime Bounded Gaps (m >= 2) & High-Precision Sieves
# ---------------------------------------------------------------------------


def test_threshold_for_m_bv_eh_and_custom_theta():
    assert threshold_for_m(2, "BV")[0] == Fraction(4, 1)
    assert threshold_for_m(3, "BV")[0] == Fraction(8, 1)
    assert threshold_for_m(4, "BV")[0] == Fraction(12, 1)
    assert threshold_for_m(5, "BV")[0] == Fraction(16, 1)

    assert threshold_for_m(2, "EH")[0] == Fraction(2, 1)
    assert threshold_for_m(3, "EH")[0] == Fraction(4, 1)
    assert threshold_for_m(4, "EH")[0] == Fraction(6, 1)
    assert threshold_for_m(5, "EH")[0] == Fraction(8, 1)

    thresh_custom, theta_c, label = threshold_for_m(3, regime="custom", theta=Fraction(3, 4))
    assert theta_c == Fraction(3, 4)
    assert thresh_custom == Fraction(16, 3)
    assert label == "custom"

    with pytest.raises(ValueError):
        threshold_for_m(1, "BV")
    with pytest.raises(ValueError):
        threshold_for_m(3, "UNKNOWN")
    with pytest.raises(ValueError):
        threshold_for_m(3, theta=Fraction(0, 1))
    with pytest.raises(ValueError):
        threshold_for_m(3, theta=Fraction(3, 2))


def test_piecewise_radial_sieve_high_precision_mpmath():
    pr = PiecewiseRadialSieve(k=50, degree=2, knots=(Fraction(0), Fraction(1, 2), Fraction(1)))
    res_f64 = pr.optimize_certified(max_denominator=10_000)
    res_mp = pr.optimize_certified(max_denominator=100_000, dps=60)

    assert res_mp.M_k_float >= res_f64.M_k_float - 1e-6
    assert Fraction(res_mp.M_k_exact) == Fraction(res_mp.J_k_exact) / Fraction(res_mp.I_k_exact)
    assert res_mp.beats_eh_threshold is True

    with pytest.raises(ValueError):
        pr.optimize_certified(dps=10)


def test_find_min_k_separable_thresholds():
    r2 = find_min_k_separable(2.0, dps=50, refine_mpmath=False)
    assert r2.certified_lower_bound > 2.0
    assert 20 <= r2.k <= 40

    r4 = find_min_k_separable(4.0, dps=50, refine_mpmath=False)
    assert r4.certified_lower_bound > 4.0
    assert 300 <= r4.k <= 450

    with pytest.raises(ValueError):
        find_min_k_separable(0.0)
    with pytest.raises(ValueError):
        find_min_k_separable(10.0, k_max=50)


def test_multi_prime_certifier_eh_and_bv_with_lean_and_witnesses(tmp_path: Path):
    reg = WitnessRegistry(tmp_path / "witnesses.jsonl")
    lean_dir = tmp_path / "lean_gaps"
    certifier = MultiPrimeGapCertifier(witnesses=reg)

    # 1. m=2, EH (M_k > 2): exact rational HighPrecisionMaynardSieve at k=5, H(5)=12.
    c_m2_eh = certifier.certify(
        m=2, regime="EH", method="auto", dps=60, export_lean_dir=lean_dir, ils_kicks=4
    )
    assert isinstance(c_m2_eh, MultiPrimeGapCertificate)
    assert c_m2_eh.beats_threshold is True
    assert c_m2_eh.admissible is True
    assert c_m2_eh.k == 5
    assert c_m2_eh.diameter == 12
    assert c_m2_eh.implied_gap_bound == 12
    assert c_m2_eh.witness_id is not None
    assert c_m2_eh.lean_certificate_path is not None
    lean_src_m2 = Path(c_m2_eh.lean_certificate_path).read_text(encoding="utf-8")
    assert "allAvoidedOk" in lean_src_m2 and "decide" in lean_src_m2 and "sorry" not in lean_src_m2

    # 2. m=3, EH (M_k > 4): rigorous SeparableProductSieve Chernoff bound.
    c_m3_eh = certifier.certify(
        m=3,
        regime="EH",
        method="auto",
        dps=60,
        refine_mpmath=False,
        ils_kicks=2,
        export_lean_dir=lean_dir,
    )
    assert c_m3_eh.beats_threshold is True
    assert c_m3_eh.admissible is True
    assert c_m3_eh.M_k_float > 4.0
    assert c_m3_eh.implied_gap_bound == c_m3_eh.diameter
    assert c_m3_eh.lean_certificate_path is not None
    lean_src_m3 = Path(c_m3_eh.lean_certificate_path).read_text(encoding="utf-8")
    assert "def threshold_num : Int := 4" in lean_src_m3 and "sorry" not in lean_src_m3

    # 3. m=3, BV (M_k > 8): rigorous SeparableProductSieve Chernoff bound, k ~ 29,162.
    c_m3_bv = certifier.certify(
        m=3,
        regime="BV",
        method="auto",
        dps=60,
        refine_mpmath=False,
        export_lean_dir=lean_dir,
    )
    assert c_m3_bv.beats_threshold is True
    assert c_m3_bv.admissible is True
    assert c_m3_bv.M_k_float > 8.0
    assert c_m3_bv.implied_gap_bound is not None
    assert c_m3_bv.implied_gap_bound < 400_000  # Beats Polymath8b's 398,130 baseline!
    assert c_m3_bv.lean_certificate_path is not None
    lean_src_m3_bv = Path(c_m3_bv.lean_certificate_path).read_text(encoding="utf-8")
    assert "def threshold_num : Int := 8" in lean_src_m3_bv and "sorry" not in lean_src_m3_bv

    # 4. Witness integrity + multi_prime_frontier aggregation.
    all_recs = reg.load_all()
    assert len(all_recs) == 3
    assert all(reg.verify_integrity(r) for r in all_recs)

    mp_frontier = reg.multi_prime_frontier(max_m=5)
    assert len(mp_frontier) == 4  # m = 2, 3, 4, 5
    row_m2 = mp_frontier[0]
    row_m3 = mp_frontier[1]
    row_m5 = mp_frontier[3]
    assert row_m2["best_eh_gap"] == 12
    assert row_m2["best_bv_gap"] == c_m3_eh.diameter  # M_k > 4 beats m=2 BV too
    assert row_m3["best_eh_gap"] == c_m3_eh.diameter
    assert row_m3["best_bv_gap"] == c_m3_bv.diameter
    assert row_m5["best_eh_gap"] == c_m3_bv.diameter  # M_k > 8 also beats m=5 EH!

    # 5. export_witness_record_lean with explicit custom threshold.
    rec_bv = reg.get(c_m3_bv.witness_id)
    assert rec_bv is not None
    custom_cert = export_witness_record_lean(rec_bv, threshold_num=8, threshold_den=1)
    assert "def threshold_num : Int := 8" in custom_cert.lean_source
    with pytest.raises(ValueError):
        export_witness_record_lean(rec_bv, threshold_num=100, threshold_den=1)


def test_multi_prime_certifier_piecewise_radial_and_invalid_method(tmp_path: Path):
    certifier = MultiPrimeGapCertifier(witnesses=WitnessRegistry(tmp_path / "w.jsonl"))
    c = certifier.certify(
        m=2, regime="EH", method="piecewise_radial", k=50, degree=2, dps=60, ils_kicks=2
    )
    assert c.beats_threshold is True
    assert c.admissible is True
    assert c.diameter == 246

    with pytest.raises(ValueError):
        certifier.certify(m=2, regime="EH", method="nonexistent")


def test_cli_narrow_tuple_and_multi_prime_gaps(tmp_path: Path, capsys):
    w_path = tmp_path / "cli_witnesses.jsonl"
    l_path = tmp_path / "cli_obstructions.jsonl"

    rc1 = cli_main(
        [
            "--ledger",
            str(l_path),
            "--witnesses",
            str(w_path),
            "narrow-tuple",
            "--ks",
            "3",
            "5",
            "10",
            "--ils-kicks",
            "2",
        ]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["matched_or_beat_record_count"] == 3

    rc2 = cli_main(
        [
            "--ledger",
            str(l_path),
            "--witnesses",
            str(w_path),
            "multi-prime-gaps",
            "--m-values",
            "2",
            "--regimes",
            "EH",
            "--dps",
            "50",
            "--format",
            "markdown",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Bounded Prime Gaps" in out2
    assert "| 2 | EH | $> 2$ | 5 |" in out2


def test_phase6_regression_edge_cases(tmp_path: Path):
    """Regression tests for Phase 6 review findings."""
    from hl1_harness.high_precision_sieve import HighPrecisionMaynardSieve
    from hl1_harness.multi_prime_gaps import _floor_rational

    # 1. Custom fractional theta must NOT create nested subdirs in export_lean_dir
    #    and must include fractional denominator in sieve_threshold theorem names.
    lean_dir = tmp_path / "lean_custom"
    certifier = MultiPrimeGapCertifier(witnesses=WitnessRegistry(tmp_path / "w_custom.jsonl"))
    c_custom = certifier.certify(
        m=2,
        regime="EH",
        theta=Fraction(3, 5),
        dps=50,
        refine_mpmath=False,
        export_lean_dir=lean_dir,
        lean_max_k=10,  # Force sieve_threshold branch so theorem_name includes threshold
    )
    assert c_custom.beats_threshold is True
    assert c_custom.lean_certificate_path is not None
    lean_path = Path(c_custom.lean_certificate_path)
    assert lean_path.parent == lean_dir
    assert lean_path.exists()
    assert c_custom.lean_theorem_name is not None
    assert "gt_10_over_3" in c_custom.lean_theorem_name
    lean_src = lean_path.read_text(encoding="utf-8")
    assert "def threshold_num : Int := 10" in lean_src
    assert "def threshold_den : Int := 3" in lean_src

    # 2. threshold_for_m must not label custom theta as 'bv' or 'UNCONDITIONAL'.
    _, _, lbl_bv = threshold_for_m(3, regime="bv", theta=Fraction(3, 5))
    _, _, lbl_unc = threshold_for_m(3, regime="UNCONDITIONAL", theta=Fraction(3, 5))
    assert lbl_bv == "theta=3/5"
    assert lbl_unc == "theta=3/5"

    # 3. _floor_rational must strictly satisfy r <= Fraction(v) even when v*scale rounds up in float64.
    for v in (0.29, 4.29, 8.29, 12.29, 16.29):
        r = _floor_rational(v, scale=10**9)
        assert r <= Fraction(v)

    # 4. find_min_k_separable validates k_max >= k_min and safety_margin >= 0,
    #    and respects refine_mpmath=True when checking k_max.
    with pytest.raises(ValueError, match="k_max"):
        find_min_k_separable(2.0, dps=40, k_min=50, k_max=10, refine_mpmath=False)
    with pytest.raises(ValueError, match="safety_margin"):
        find_min_k_separable(2.0, dps=40, safety_margin=-1e-5, refine_mpmath=False)
    r_385 = find_min_k_separable(4.0, dps=60, k_max=385, refine_mpmath=True)
    assert r_385.k == 385
    assert r_385.certified_lower_bound > 4.0

    # 5. NarrowTupleOptimizer must be lazy about check_primes for gigantic k
    #    and must not crash when sieve_max_k < 6 for small k.
    opt_huge = NarrowTupleOptimizer(k=109_257_179)
    assert opt_huge._check_primes is None
    res_huge = opt_huge.optimize()
    assert opt_huge._check_primes is None
    assert res_huge.admissible is True
    assert res_huge.diameter == rosser_schoenfeld_prime_window_bound(109_257_179)

    res_small = NarrowTupleOptimizer(k=4).optimize(sieve_max_k=2, ils_kicks=2)
    assert res_small.admissible is True
    assert res_small.diameter == 8

    # 6. HighPrecisionMaynardSieve at k=1600 must not crash on Python's 4300-digit int->str limit.
    hp = HighPrecisionMaynardSieve(k=1600, degree=1, dps=50)
    hp_res = hp.optimize_certified()
    assert hp_res.certified_M_k > 0.0
    assert "/" in hp_res.I_k_exact
