"""Phase 8 Workstream 3 tests: Primes in Short Intervals Harman-Sieve & Z3 Mean-Value Engine."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hl1_harness.short_interval_primes import (
    SHORT_INTERVAL_REGIMES,
    ShortIntervalHarmanEvaluator,
    ShortIntervalOptimizer,
    ShortIntervalRegion,
    ShortIntervalSpec,
    ShortIntervalZ3Checker,
    generate_short_intervals_report,
    verify_short_interval_empirical,
)


class TestShortIntervalZ3Checker:
    def test_all_four_regimes_registered(self) -> None:
        expected = {
            "Huxley_1972",
            "HeathBrown_Iwaniec_1979",
            "Watt_Harman_1995",
            "Baker_Harman_Pintz_2001",
        }
        assert set(SHORT_INTERVAL_REGIMES.keys()) == expected

    def test_huxley_threshold_at_seven_twelfths(self) -> None:
        checker = ShortIntervalZ3Checker()
        # At theta <= 7/12, Huxley Type II is infeasible (empty window).
        assert checker.type_ii_window("Huxley_1972", 0.58) == (0.0, 0.0)
        assert checker.type_ii_window("Huxley_1972", 7.0 / 12.0) == (0.0, 0.0)
        # Strictly above 7/12, Huxley Type II opens cleanly.
        lo, hi = checker.type_ii_window("Huxley_1972", 0.585)
        assert lo == pytest.approx(2.0 * 0.585 - 1.0, abs=1e-6)
        assert hi == pytest.approx(2.0 - 2.0 * 0.585, abs=1e-6)
        assert hi > lo

    def test_hbi_1979_explicit_linear_bounds(self) -> None:
        checker = ShortIntervalZ3Checker()
        bounds = checker.check_bounds("HeathBrown_Iwaniec_1979", 0.55)
        assert bounds.type_i_feasible is True
        assert bounds.type_i_max == pytest.approx(0.15, abs=1e-6)
        assert bounds.type_ii_feasible is True
        assert bounds.type_ii_min == pytest.approx(0.22, abs=1e-6)
        assert bounds.type_ii_max == pytest.approx(0.78, abs=1e-6)
        d = bounds.to_dict()
        assert d["regime"] == "HeathBrown_Iwaniec_1979"
        assert d["theta"] == 0.55

    def test_regime_hierarchy_monotonicity(self) -> None:
        checker = ShortIntervalZ3Checker()
        theta = 0.55
        ti_hux = checker.type_i_max("Huxley_1972", theta)
        ti_hbi = checker.type_i_max("HeathBrown_Iwaniec_1979", theta)
        ti_wh = checker.type_i_max("Watt_Harman_1995", theta)
        ti_bhp = checker.type_i_max("Baker_Harman_Pintz_2001", theta)
        assert ti_hux < ti_hbi < ti_wh < ti_bhp

        m1_hbi, m2_hbi = checker.type_ii_window("HeathBrown_Iwaniec_1979", theta)
        m1_wh, m2_wh = checker.type_ii_window("Watt_Harman_1995", theta)
        m1_bhp, m2_bhp = checker.type_ii_window("Baker_Harman_Pintz_2001", theta)
        assert (m2_hbi - m1_hbi) < (m2_wh - m1_wh) < (m2_bhp - m1_bhp)

    def test_invalid_inputs_raise(self) -> None:
        checker = ShortIntervalZ3Checker()
        with pytest.raises(ValueError, match="Unknown short-interval regime"):
            checker.type_i_max("NonExistent_2099", 0.55)
        with pytest.raises(ValueError, match="must lie in"):
            checker.type_i_max("Baker_Harman_Pintz_2001", 0.50)
        with pytest.raises(ValueError, match="must lie in"):
            checker.type_i_max("Baker_Harman_Pintz_2001", 0.80)


class TestShortIntervalHarmanEvaluator:
    def test_bhp_2001_world_record_0525_legal_and_positive(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        spec = ev.build_canonical_spec("Baker_Harman_Pintz_2001", 0.525)
        res = ev.evaluate(spec)

        assert res.legal is True
        assert res.violations == []
        assert res.prime_detected is True
        assert res.asymptotic_baseline == pytest.approx(1.0, abs=1e-6)
        assert res.lower_bound_density > 0.0
        assert res.total_role_reversal_gain > 0.0
        assert res.type_ii_window == pytest.approx((0.22, 0.78), abs=1e-6)

        # Verify 2D role-reversal gain is genuinely essential at theta = 0.525.
        spec_no_rr = ev.build_canonical_spec(
            "Baker_Harman_Pintz_2001", 0.525, include_role_reversal=False
        )
        res_no_rr = ev.evaluate(spec_no_rr)
        assert res_no_rr.legal is True
        assert res_no_rr.lower_bound_density < 0.0
        assert res_no_rr.prime_detected is False

        # Verify .to_dict() structure.
        d = res.to_dict()
        for key in (
            "regime",
            "theta",
            "legal",
            "violations",
            "lower_bound_density",
            "prime_detected",
            "type_ii_window",
            "diagnostics",
        ):
            assert key in d

    def test_historical_regime_thresholds(self) -> None:
        ev = ShortIntervalHarmanEvaluator()

        # Huxley 1972: fails at 0.583, asymptotic 1.0 at 0.585
        r_hux_lo = ev.evaluate(ev.build_canonical_spec("Huxley_1972", 0.583))
        r_hux_hi = ev.evaluate(ev.build_canonical_spec("Huxley_1972", 0.585))
        assert r_hux_lo.legal is True and r_hux_lo.prime_detected is False
        assert r_hux_hi.legal is True and r_hux_hi.prime_detected is True
        assert r_hux_hi.lower_bound_density == pytest.approx(1.0, abs=1e-6)

        # HeathBrown_Iwaniec_1979: fails at 0.545, succeeds at 0.550
        r_hbi_lo = ev.evaluate(ev.build_canonical_spec("HeathBrown_Iwaniec_1979", 0.545))
        r_hbi_hi = ev.evaluate(ev.build_canonical_spec("HeathBrown_Iwaniec_1979", 0.550))
        assert r_hbi_lo.legal is True and r_hbi_lo.prime_detected is False
        assert r_hbi_hi.legal is True and r_hbi_hi.prime_detected is True

        # Watt_Harman_1995: fails at 0.530, succeeds at 0.535
        r_wh_lo = ev.evaluate(ev.build_canonical_spec("Watt_Harman_1995", 0.530))
        r_wh_hi = ev.evaluate(ev.build_canonical_spec("Watt_Harman_1995", 0.535))
        assert r_wh_lo.legal is True and r_wh_lo.prime_detected is False
        assert r_wh_hi.legal is True and r_wh_hi.prime_detected is True

        # Baker_Harman_Pintz_2001: fails at 0.520, succeeds at 0.525
        r_bhp_lo = ev.evaluate(ev.build_canonical_spec("Baker_Harman_Pintz_2001", 0.520))
        r_bhp_hi = ev.evaluate(ev.build_canonical_spec("Baker_Harman_Pintz_2001", 0.525))
        assert r_bhp_lo.legal is True and r_bhp_lo.prime_detected is False
        assert r_bhp_hi.legal is True and r_bhp_hi.prime_detected is True


class TestParityHonestAntiCheat:
    def test_reject_1d_role_reversal_outside_type_ii(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        # Under HBI at theta=0.54: Type I <= 0.13, Type II = [0.24, 0.76].
        # Claiming a 1D role_reversal_gain on [0.15, 0.22] is strictly outside Type II!
        spec = ShortIntervalSpec(
            name="cheat_1d_outside_type_ii",
            regime="HeathBrown_Iwaniec_1979",
            theta=0.54,
            sieve_alpha=0.13,
            regions=[
                ShortIntervalRegion(
                    name="valid_loss",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": 0.13, "a1_max": 0.24},
                    sign=-1,
                    weight_factor=1.0,
                ),
                ShortIntervalRegion(
                    name="illegal_1d_gain",
                    kind="role_reversal_gain",
                    dim=1,
                    bounds={"a1_min": 0.15, "a1_max": 0.22},
                    sign=1,
                    weight_factor=1.0,
                ),
            ],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert res.prime_detected is False
        assert any("OUTSIDE TYPE II" in v for v in res.violations)

    def test_reject_2d_role_reversal_outside_type_ii(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        # Under BHP at theta=0.52: Type I <= 0.14, Type II = [0.23, 0.77].
        # Box [0.14, 0.20]^2 has a1+a2 starting at 0.28? Wait: use [0.10, 0.11] or [0.14, 0.15]
        # Wait: 0.14 + 0.14 = 0.28 >= 0.23; to violate Type II [0.23, 0.77], test Huxley at 0.55
        # (Type II empty) AND test BHP at 0.51 (Type I <= 0.12, Type II = [0.25, 0.75]) with
        # box [0.12, 0.14]^2 where a1 + a2 = 0.24 < 0.25!
        spec = ShortIntervalSpec(
            name="cheat_2d_outside_type_ii",
            regime="Baker_Harman_Pintz_2001",
            theta=0.51,
            sieve_alpha=0.12,
            regions=[
                ShortIntervalRegion(
                    name="valid_loss",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": 0.12, "a1_max": 0.25},
                    sign=-1,
                    weight_factor=1.0,
                ),
                ShortIntervalRegion(
                    name="illegal_2d_gain",
                    kind="role_reversal_gain",
                    dim=2,
                    bounds={
                        "a1_min": 0.12,
                        "a1_max": 0.14,
                        "a2_min": 0.12,
                        "a2_max": 0.14,
                        "sum_max": 0.75,
                    },
                    sign=1,
                    weight_factor=1.0,
                ),
            ],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert res.prime_detected is False
        assert any("OUTSIDE TYPE II" in v for v in res.violations)

    def test_reject_role_reversal_when_type_ii_unsat(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        # Huxley at theta=0.55 has empty Type II window (0.0, 0.0).
        spec = ShortIntervalSpec(
            name="cheat_huxley_no_type_ii",
            regime="Huxley_1972",
            theta=0.55,
            sieve_alpha=0.10,
            regions=[
                ShortIntervalRegion(
                    name="valid_loss",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": 0.10, "a1_max": 0.50},
                    sign=-1,
                    weight_factor=1.0,
                ),
                ShortIntervalRegion(
                    name="illegal_gain_no_type_ii",
                    kind="role_reversal_gain",
                    dim=2,
                    bounds={
                        "a1_min": 0.20,
                        "a1_max": 0.30,
                        "a2_min": 0.20,
                        "a2_max": 0.30,
                        "sum_max": 0.60,
                    },
                    sign=1,
                    weight_factor=1.0,
                ),
            ],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert res.prime_detected is False
        assert any("non-empty Z3 Type II strip" in v for v in res.violations)

    def test_reject_omitted_1d_discarded_loss(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        # Dropping the mandatory discarded_loss on [0.15, 0.22] to cheat parity must fail.
        spec = ShortIntervalSpec(
            name="cheat_drop_loss",
            regime="Baker_Harman_Pintz_2001",
            theta=0.525,
            sieve_alpha=0.15,
            regions=[],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert res.prime_detected is False
        assert any("PARITY BARRIER CHEATING" in v for v in res.violations)

    def test_reject_underweighted_discarded_loss_and_overweighted_gain(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        spec = ShortIntervalSpec(
            name="cheat_weights",
            regime="Baker_Harman_Pintz_2001",
            theta=0.525,
            sieve_alpha=0.15,
            regions=[
                ShortIntervalRegion(
                    name="underweighted_loss",
                    kind="discarded_loss",
                    dim=1,
                    bounds={"a1_min": 0.15, "a1_max": 0.22},
                    sign=-1,
                    weight_factor=0.5,
                ),
                ShortIntervalRegion(
                    name="overweighted_gain",
                    kind="role_reversal_gain",
                    dim=2,
                    bounds={
                        "a1_min": 0.15,
                        "a1_max": 0.22,
                        "a2_min": 0.15,
                        "a2_max": 0.22,
                        "sum_max": 0.78,
                    },
                    sign=1,
                    weight_factor=1.5,
                ),
            ],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert any("weight_factor=0.5000 < 1.0" in v for v in res.violations)
        assert any("weight_factor=1.5000 > 1.0" in v for v in res.violations)

    def test_reject_sieve_alpha_above_type_i_max(self) -> None:
        ev = ShortIntervalHarmanEvaluator()
        spec = ShortIntervalSpec(
            name="cheat_sieve_alpha",
            regime="Baker_Harman_Pintz_2001",
            theta=0.525,
            sieve_alpha=0.22,  # Exceeds Z3 Type I ceiling 0.15
            regions=[],
        )
        res = ev.evaluate(spec)
        assert res.legal is False
        assert any("ILLEGAL SIEVE ALPHA" in v for v in res.violations)


class TestOptimizerAndEmpiricalVerifier:
    def test_optimizer_sweep_recovers_historical_ordering(self) -> None:
        opt = ShortIntervalOptimizer()
        summaries = opt.sweep_all_regimes(
            theta_min=0.525, theta_max=0.60, n_points=31, refine_tol=2e-4
        )
        t_hux = summaries["Huxley_1972"].min_theta_detected
        t_hbi = summaries["HeathBrown_Iwaniec_1979"].min_theta_detected
        t_wh = summaries["Watt_Harman_1995"].min_theta_detected
        t_bhp = summaries["Baker_Harman_Pintz_2001"].min_theta_detected

        assert t_hux is not None and t_hux == pytest.approx(7.0 / 12.0, abs=0.002)
        assert t_hbi is not None and t_hbi == pytest.approx(0.55, abs=0.002)
        assert t_wh is not None and t_wh == pytest.approx(0.535, abs=0.002)
        assert t_bhp is not None and t_bhp == pytest.approx(0.525, abs=0.001)
        assert t_bhp < t_wh < t_hbi < t_hux

    def test_empirical_short_interval_verification(self) -> None:
        emp = verify_short_interval_empirical(x=200_000, theta=0.525, n_samples=50)
        assert emp["n_samples"] == 50
        assert len(emp["samples"]) == 50
        assert emp["all_nonempty"] is True
        assert emp["min_actual"] > 0
        assert 0.75 <= emp["mean_ratio"] <= 1.25
        expected_first_len = 200_000**0.525
        assert emp["samples"][0]["predicted_primes"] == pytest.approx(
            expected_first_len / math.log(200_000), rel=1e-2
        )

    def test_generate_report_writes_markdown(self, tmp_path: Path) -> None:
        out_file = tmp_path / "short_intervals_report.md"
        text = generate_short_intervals_report(out_file)
        assert out_file.exists()
        assert "Baker_Harman_Pintz_2001" in text
        assert "0.525" in text
        assert "Empirical Short-Interval Prime Verification" in text
