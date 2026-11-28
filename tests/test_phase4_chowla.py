"""Unit tests for Phase 4 Workstream 3: Chowla correlations, MR short intervals, pretentious distance, and Tao entropy decrement."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hl1_harness.chowla_lab import (
    ChowlaCorrelationResult,
    ChowlaLab,
    ChowlaScalePoint,
    EntropyDecrementResult,
    PretentiousScanResult,
    ShortIntervalVarianceResult,
    pretentious_distance_sq,
)
from hl1_harness.singular_series import primes_up_to


@pytest.fixture(scope="module")
def lab() -> ChowlaLab:
    return ChowlaLab(max_n=50_000)


class TestChowlaCorrelations:
    def test_liouville_2point_cancellation(self, lab: ChowlaLab) -> None:
        res = lab.evaluate_chowla(shifts=(0, 2), model_name="liouville")
        assert isinstance(res, ChowlaCorrelationResult)
        assert res.shifts == [0, 2]
        assert res.model_name == "liouville"
        assert res.max_x == lab.max_n - 2
        assert abs(res.final_cesaro) < 0.05
        # Logarithmic average decays at O(1 / log x) due to small-n terms; verify decay across scales.
        assert abs(res.final_log_avg) < 0.20
        assert abs(res.final_log_avg) < abs(res.scale_trajectory[0].log_avg)
        assert len(res.scale_trajectory) >= 5
        assert all(isinstance(pt, ChowlaScalePoint) for pt in res.scale_trajectory)
        xs = [pt.x for pt in res.scale_trajectory]
        assert xs == sorted(xs)
        assert xs[-1] == res.max_x
        assert res.scale_trajectory[-1].cesaro_avg == pytest.approx(res.final_cesaro)
        assert res.scale_trajectory[-1].log_avg == pytest.approx(res.final_log_avg)
        assert res.cesaro_to_log_ratio >= 0.0

        d = res.to_dict()
        assert d["shifts"] == [0, 2]
        assert len(d["scale_trajectory"]) == len(res.scale_trajectory)

    def test_liouville_3point_cancellation(self, lab: ChowlaLab) -> None:
        res = lab.evaluate_chowla(shifts=(0, 2, 6), model_name="liouville_3pt")
        assert res.shifts == [0, 2, 6]
        assert abs(res.final_cesaro) < 0.05
        # Logarithmic average decays at O(1 / log x) due to small-n terms; verify decay across scales.
        assert abs(res.final_log_avg) < 0.20
        assert abs(res.final_log_avg) < abs(res.scale_trajectory[0].log_avg)

    def test_constant_and_diagonal_models_do_not_cancel(self, lab: ChowlaLab) -> None:
        ones = lab.make_pretentious_model(q=1, t=0.0)
        res_ones = lab.evaluate_chowla(shifts=(0, 2), f=ones, model_name="const_1")
        assert res_ones.final_cesaro == pytest.approx(1.0, abs=1e-12)
        # (1 / log x) * sum_{n<=x} 1/n = 1 + gamma / log x + O(1 / (x log x))
        assert res_ones.final_log_avg == pytest.approx(1.0 + 0.5772156649 / math.log(res_ones.max_x), abs=1e-3)

        # Diagonal (0, 0): lambda(n)^2 == 1 for all n >= 1.
        res_diag = lab.evaluate_chowla(shifts=(0, 0), model_name="liouville_diag")
        assert res_diag.final_cesaro == pytest.approx(1.0, abs=1e-12)


class TestMatomakiRadziwillShortIntervals:
    def test_liouville_exhibits_mr_cancellation(self, lab: ChowlaLab) -> None:
        res = lab.evaluate_mr_short_intervals(X=20_000, H=200, model_name="liouville")
        assert isinstance(res, ShortIntervalVarianceResult)
        assert res.X == 20_000
        assert res.H == 200
        assert res.mean_sq_short_avg < 0.02
        assert res.global_avg_sq < 0.01
        assert 0.2 < res.variance_ratio < 3.5
        assert res.exhibits_mr_cancellation is True

        d = res.to_dict()
        assert d["exhibits_mr_cancellation"] is True

    def test_pretentious_models_fail_mr_cancellation(self, lab: ChowlaLab) -> None:
        # 1) Constant f == 1
        ones = lab.make_pretentious_model(q=1, t=0.0)
        res_ones = lab.evaluate_mr_short_intervals(X=20_000, H=200, f=ones, model_name="const_1")
        assert res_ones.mean_sq_short_avg == pytest.approx(1.0, abs=1e-12)
        assert res_ones.global_avg_sq == pytest.approx(1.0, abs=1e-12)
        assert res_ones.variance_ratio == pytest.approx(200.0, abs=1e-9)
        assert res_ones.exhibits_mr_cancellation is False

        # 2) Slowly varying Archimedean twist n^{0.5 i}
        twist_c = lab.make_pretentious_model(q=1, t=0.5, complex_twist=True)
        res_tc = lab.evaluate_mr_short_intervals(X=20_000, H=200, f=twist_c, model_name="n_0.5i")
        assert res_tc.mean_sq_short_avg > 0.95
        assert res_tc.exhibits_mr_cancellation is False

        # 3) Real part cos(0.5 log n) — slowly varying on (X, 2X], variance_ratio >> 1
        twist_r = lab.make_pretentious_model(q=1, t=0.5, complex_twist=False)
        res_tr = lab.evaluate_mr_short_intervals(X=20_000, H=200, f=twist_r, model_name="cos_0.5_log")
        assert res_tr.mean_sq_short_avg > 0.1
        assert res_tr.variance_ratio > 20.0
        assert res_tr.exhibits_mr_cancellation is False

        # 4) Character pretentious model mod 5 (mean 1/5 => mean_sq ~ 0.04, variance_ratio ~ 8.0)
        chi5 = lab.make_pretentious_model(q=5, t=0.0)
        res_chi5 = lab.evaluate_mr_short_intervals(X=20_000, H=200, f=chi5, model_name="pretentious_q5")
        assert res_chi5.mean_sq_short_avg == pytest.approx(0.04, abs=0.005)
        assert res_chi5.variance_ratio > 6.0
        assert res_chi5.exhibits_mr_cancellation is False


class TestPretentiousDistance:
    def test_pretentious_distance_sq_exact_identities(self) -> None:
        primes = primes_up_to(500)
        ones = np.ones_like(primes, dtype=np.float64)
        assert pretentious_distance_sq(ones, primes, chi_q=None, t=0.0) == pytest.approx(0.0, abs=1e-12)

        # Liouville on primes is -1 everywhere => D(lambda, 1; x)^2 = 2 * sum_{p<=x} 1/p
        neg_ones = -ones
        expected = float(2.0 * np.sum(1.0 / primes.astype(np.float64)))
        assert pretentious_distance_sq(neg_ones, primes, chi_q=1, t=0.0) == pytest.approx(expected, rel=1e-12)

        # Exact Archimedean match: f(p) = p^{i * 1.25}
        f_twist = np.exp(1j * 1.25 * np.log(primes.astype(np.float64)))
        assert pretentious_distance_sq(f_twist, primes, chi_q=1, t=1.25) == pytest.approx(0.0, abs=1e-12)

    def test_scan_separates_liouville_from_pretentious_models(self, lab: ChowlaLab) -> None:
        res_lio = lab.scan_pretentious_distance(model_name="liouville", x=30_000)
        assert isinstance(res_lio, PretentiousScanResult)
        assert res_lio.min_distance > 1.2
        assert res_lio.is_pretentious is False
        assert set(res_lio.per_q_min_distance.keys()) == {1, 3, 5, 7, 11, 13}

        # Pretentious mod 5 model: D^2 = 1/5 = 0.2 => D = sqrt(0.2) ~= 0.4472
        chi5 = lab.make_pretentious_model(q=5, t=0.0)
        res_chi5 = lab.scan_pretentious_distance(f=chi5, model_name="pretentious_q5", x=30_000)
        assert res_chi5.best_q == 5
        assert res_chi5.best_t == pytest.approx(0.0, abs=1e-12)
        assert res_chi5.min_distance_sq == pytest.approx(0.2, abs=1e-12)
        assert res_chi5.min_distance == pytest.approx(math.sqrt(0.2), abs=1e-12)
        assert res_chi5.is_pretentious is True
        assert res_chi5.min_distance < res_lio.min_distance

        # Exact Archimedean twist n^{1.5 i}
        twist = lab.make_pretentious_model(q=1, t=1.5, complex_twist=True)
        res_twist = lab.scan_pretentious_distance(f=twist, model_name="n_1.5i", x=30_000)
        assert res_twist.best_q == 1
        assert res_twist.best_t == pytest.approx(1.5, abs=1e-12)
        assert res_twist.min_distance == pytest.approx(0.0, abs=1e-9)
        assert res_twist.is_pretentious is True

        d = res_chi5.to_dict()
        assert d["best_q"] == 5
        assert d["is_pretentious"] is True


class TestTaoEntropyDecrement:
    def test_liouville_entropy_decrement_bounds(self, lab: ChowlaLab) -> None:
        res = lab.evaluate_entropy_decrement(shift_h=2, primes_list=[2, 3, 5, 7, 11, 13, 17, 19])
        assert isinstance(res, EntropyDecrementResult)
        assert res.shift_h == 2
        assert res.total_entropy_decrement_bound_bits == pytest.approx(2.0)

        # Nearly uniform 4-state distribution => base entropy close to 2.0 bits.
        assert 1.95 < res.base_entropy_bits <= 2.0 + 1e-12
        assert sum(res.state_distribution.values()) == pytest.approx(1.0, abs=1e-12)
        for prob in res.state_distribution.values():
            assert 0.20 < prob < 0.30

        assert len(res.prime_diagnostics) == 8
        for pt in res.prime_diagnostics:
            assert 0.0 <= pt.mutual_info_shift <= res.base_entropy_bits + 1e-9
            assert 0.0 <= pt.conditional_entropy_shift <= res.base_entropy_bits + 1e-9
            assert pt.conditional_entropy_shift + pt.mutual_info_shift == pytest.approx(
                res.base_entropy_bits, abs=1e-3
            )
            assert 0.0 <= pt.mutual_info_dilation <= 2.0 + 1e-9
            assert 0.0 <= pt.conditional_entropy_dilation <= 2.0 + 1e-9

        # When p == shift_h == 2, X(n) and X(n+2) share lambda(n+2) => ~1.0 bit of mutual info.
        p2_pt = next(pt for pt in res.prime_diagnostics if pt.p == 2)
        assert p2_pt.mutual_info_shift == pytest.approx(1.0, abs=0.05)

        # For all primes p != shift_h, mutual information is near 0 (Tao entropy-decrement mechanism).
        non_overlapping = [pt.mutual_info_shift for pt in res.prime_diagnostics if pt.p != 2]
        assert max(non_overlapping) < 0.02
        assert res.min_mutual_info < 0.01

        d = res.to_dict()
        assert d["shift_h"] == 2
        assert len(d["prime_diagnostics"]) == 8

    def test_constant_model_zero_entropy(self, lab: ChowlaLab) -> None:
        ones = lab.make_pretentious_model(q=1, t=0.0)
        res = lab.evaluate_entropy_decrement(shift_h=2, primes_list=[2, 3, 5], f=ones)
        assert res.base_entropy_bits == pytest.approx(0.0, abs=1e-12)
        assert res.state_distribution["(+1,+1)"] == pytest.approx(1.0, abs=1e-12)
        assert res.mean_mutual_info == pytest.approx(0.0, abs=1e-12)


class TestValidationErrors:
    def test_invalid_inputs_raise_value_error(self, lab: ChowlaLab) -> None:
        with pytest.raises(ValueError):
            ChowlaLab(max_n=5)
        with pytest.raises(ValueError):
            lab.evaluate_chowla(shifts=())
        with pytest.raises(ValueError):
            lab.evaluate_chowla(shifts=(-1, 2))
        with pytest.raises(ValueError):
            lab.evaluate_mr_short_intervals(X=30_000, H=100)
        with pytest.raises(ValueError):
            lab.make_pretentious_model(q=4)
        with pytest.raises(ValueError):
            pretentious_distance_sq([1.0, 1.0], [2, 3, 5])
