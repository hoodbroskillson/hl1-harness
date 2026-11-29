"""Phase 15 Track C1 tests: Exact Published Piecewise Large-Value & Mean-Value Oracle."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.bhp_exact_large_values import (
    CORE_COMPARISON_REGIMES,
    EXACT_LV_REGIMES,
    EXACT_REGIME_ORDER,
    _eval_min_bound_at_sigma,
    check_exact_asymptotic_formula,
    compare_exact_vs_linear_coverage,
    eval_lv_bound_log_t,
    generate_phase15_exact_lv_report,
    make_exact_asymptotic_predicate,
    verify_exact_lv_theorems_z3,
)


def test_z3_formal_exact_large_value_theorems() -> None:
    checks = verify_exact_lv_theorems_z3()
    for name, ok in checks.items():
        assert ok is True, f"Z3 theorem check failed: {name}"
    assert checks["all_verified"] is True


def test_exact_published_bound_spot_checks() -> None:
    # 1. Guth-Maynard (2024) Thm 1.1 at sigma = 3/4, eta = 5/6:
    #    E_GM(3/4, 5/6) = max(5/12, 1/2, 1/2) = 1/2 vs Huxley = 7/12 (exact gain 1/12)
    assert eval_lv_bound_log_t("GM", Fraction(3, 4), Fraction(5, 6)) == Fraction(1, 2)
    assert eval_lv_bound_log_t("HUX", Fraction(3, 4), Fraction(5, 6)) == Fraction(7, 12)
    assert eval_lv_bound_log_t("MVT", Fraction(3, 4), Fraction(5, 6)) == Fraction(7, 12)

    # 2. Halasz-Montgomery domain boundary: eta*(4*sigma - 2) >= 1
    assert eval_lv_bound_log_t("HM", Fraction(3, 4), Fraction(1, 1)) == Fraction(1, 2)
    assert eval_lv_bound_log_t("HM", Fraction(3, 4), Fraction(9, 10)) is None

    # 3. Heath-Brown (1979, Thm 1) strictly beats Huxley at sigma = 4/5, eta = 1/2
    hb79 = eval_lv_bound_log_t("HB79", Fraction(4, 5), Fraction(1, 2))
    hux = eval_lv_bound_log_t("HUX", Fraction(4, 5), Fraction(1, 2))
    assert hb79 == Fraction(8, 15)
    assert hux == Fraction(3, 5)
    assert hb79 < hux
    assert eval_lv_bound_log_t("HB79", Fraction(3, 4), Fraction(1, 2)) is None

    # 4. Heath-Brown 12th moment beats Huxley at sigma = 9/10, eta = 1/2
    hb12 = eval_lv_bound_log_t("HB12", Fraction(9, 10), Fraction(1, 2))
    hux_90 = eval_lv_bound_log_t("HUX", Fraction(9, 10), Fraction(1, 2))
    assert hb12 == Fraction(3, 20)
    assert hux_90 == Fraction(3, 10)
    assert hb12 < hux_90


def test_watt_1995_exact_type_i2_and_trilinear_polytope() -> None:
    th = Fraction(21, 40)  # 0.525
    # Exact Watt Type I_2 ceiling: (3*theta - 1)/4 = 23/160 = 0.14375
    assert EXACT_LV_REGIMES["BHP_2001_Watt"].watt_type_i2_max(th) == Fraction(23, 160)

    # Pure 1-factor + cofactor: a1 = 23/160 passes Watt Type I_2, while 24/160 = 0.15 fails!
    v_pass = check_exact_asymptotic_formula((Fraction(23, 160),), th, "BHP_2001_Watt")
    v_fail = check_exact_asymptotic_formula((Fraction(24, 160),), th, "BHP_2001_Watt")
    assert v_pass.holds is True
    assert bool(v_pass) is True
    assert v_pass.winning_mechanism == "watt_1995_twisted_fourth_moment"
    assert v_fail.holds is False
    assert bool(v_fail) is False

    # Trilinear point (0.14, 0.45) with cofactor 0.41: outside MVT [0.475, 0.525],
    # passes exact Watt (a=0.45 <= 0.525, b=0.14 <= 0.14375, a+2b=0.73 <= 0.7625)
    v_mvt = check_exact_asymptotic_formula((Fraction(14, 100), Fraction(45, 100)), th, "MVT_classical")
    v_bhp = check_exact_asymptotic_formula((Fraction(14, 100), Fraction(45, 100)), th, "BHP_2001_Watt")
    assert not v_mvt
    assert bool(v_bhp) is True
    assert v_bhp.winning_mechanism == "watt_1995_twisted_fourth_moment"


def test_guth_maynard_strict_3factor_separation_and_counterexample_audit() -> None:
    th = Fraction(57, 100)  # 17/30 < 0.57 < 7/12
    for tup in (
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(3, 10), Fraction(7, 20), Fraction(7, 20)),
    ):
        v_hux = check_exact_asymptotic_formula(tup, th, "Huxley_1972", allow_smooth_cofactor=False)
        v_hb = check_exact_asymptotic_formula(tup, th, "HeathBrown_1979", allow_smooth_cofactor=False)
        v_gm = check_exact_asymptotic_formula(tup, th, "Guth_Maynard_2024", allow_smooth_cofactor=False)

        assert not v_hux
        assert not v_hb
        assert v_gm.holds is True

        # Independently audit the returned counterexample sigma* in exact Fraction arithmetic!
        assert v_hux.counterexample_sigma is not None
        ce_fracs = tuple(Fraction(x).limit_denominator(10**7) for x in v_hux.counterexample_sigma)
        min_b, target = _eval_min_bound_at_sigma(
            tup, ce_fracs, th, EXACT_LV_REGIMES["Huxley_1972"].lv_bounds, max_k=3
        )
        assert min_b > target, f"Counterexample audit failed: {min_b} <= {target}"


def test_parity_honesty_at_theta_half_and_below() -> None:
    for rname in EXACT_REGIME_ORDER:
        for th in (Fraction(1, 2), Fraction(49, 100)):
            v = check_exact_asymptotic_formula((0.25, 0.25, 0.25), th, rname)
            assert v.holds is False
            assert v.winning_mechanism == "parity_wall_theta_le_half"
            pred = make_exact_asymptotic_predicate(th, rname)
            assert pred((0.25, 0.25, 0.25)) is False


def test_exact_monotonicity_across_all_7_regimes_and_theta() -> None:
    sample_tuples = [
        (0.14, 0.45),
        (0.20, 0.40, 0.40),
        (0.30, 0.35, 0.35),
        (0.12, 0.19, 0.22, 0.23),
    ]
    for tup in sample_tuples:
        for th in (Fraction(21, 40), Fraction(11, 20), Fraction(57, 100)):
            verdicts = [bool(check_exact_asymptotic_formula(tup, th, r)) for r in EXACT_REGIME_ORDER]
            for i in range(len(verdicts) - 1):
                if verdicts[i]:
                    assert verdicts[i + 1], f"Regime monotonicity broken at {tup}, th={th}, idx={i}"

        for rname in CORE_COMPARISON_REGIMES:
            v_lo = bool(check_exact_asymptotic_formula(tup, Fraction(21, 40), rname))
            v_hi = bool(check_exact_asymptotic_formula(tup, Fraction(57, 100), rname))
            if v_lo:
                assert v_hi


def test_dropin_predicate_matches_exact_checker() -> None:
    pts = [
        (0.14, 0.45),
        (0.20, 0.40),
        (0.10, 0.15, 0.20, 0.25),
    ]
    for rname in CORE_COMPARISON_REGIMES:
        pred = make_exact_asymptotic_predicate(Fraction(21, 40), rname)
        for pt in pts:
            v = check_exact_asymptotic_formula(pt, Fraction(21, 40), rname)
            assert pred(pt) == v.holds


def test_2d_to_5d_exact_vs_linear_comparison_and_report(tmp_path: Path) -> None:
    rows = compare_exact_vs_linear_coverage(
        dims=(2, 3, 4, 5),
        thetas=(0.525, 0.570),
        regimes=CORE_COMPARISON_REGIMES,
        n_samples=20,
        max_k=2,
    )
    by_key = {(r.dim, r.theta, r.regime): r for r in rows}
    for d in (2, 3, 4, 5):
        for th in (0.525, 0.570):
            # Nested regime ordering on exact coverage
            assert by_key[(d, th, "MVT_classical")].exact_covered <= by_key[(d, th, "BHP_2001_Watt")].exact_covered
            assert by_key[(d, th, "BHP_2001_Watt")].exact_covered <= by_key[(d, th, "Guth_Maynard_2024")].exact_covered
            assert (
                by_key[(d, th, "Guth_Maynard_2024")].exact_covered
                <= by_key[(d, th, "Density_Hypothesis_benchmark")].exact_covered
            )

    out_md = tmp_path / "exact_lv_report.md"
    summary = generate_phase15_exact_lv_report(output_path=out_md, n_samples=15)
    assert summary["z3_checks"]["all_verified"] is True
    assert out_md.exists()
    text = out_md.read_text(encoding="utf-8")
    assert "Guth–Maynard" in text or "Guth_Maynard_2024" in text
    assert "23/160" in text or "0.14375" in text
    assert "Lin FP" in text
