"""Tests for Phase 13 Workstream 2: Pair-Penalty & Short-Subcluster Sieve Engine."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from hl1_harness.pair_penalty_sieve import (
    best_subtuple_from_base,
    certify_pair_penalty_bound_iv,
    compute_long_pair_stats,
    count_long_pairs,
    load_tuple_3409,
    optimal_sieve_alpha,
    pair_sieve_constant_iv,
    singular_series_pair_factor,
    sweep_long_pairs_on_tuple,
    sweep_pair_penalty_h2,
    verify_long_pair_lemma_z3,
)


def test_long_pair_lemma_z3_and_exhaustive() -> None:
    """Verify Long-Pair Indicator Lemma (linear & quadratic) via Z3 and exhaustive check."""
    res = verify_long_pair_lemma_z3(
        k_values=(3, 4, 5, 6, 7, 8),
        verify_quadratic=True,
        exhaustive_max_k=5,
    )
    assert res.all_passed is True
    assert res.z3_verified_ks == [3, 4, 5, 6, 7, 8]
    assert res.z3_quadratic_verified_ks == [3, 4, 5, 6, 7, 8]
    assert res.exhaustive_cases_checked > 500


def test_singular_series_pair_factor_exact() -> None:
    """Verify exact local Hardy-Littlewood pair factors prod_{p|d, p>2} (p-1)/(p-2)."""
    assert singular_series_pair_factor(2) == pytest.approx(1.0)
    assert singular_series_pair_factor(4) == pytest.approx(1.0)
    assert singular_series_pair_factor(8) == pytest.approx(1.0)
    assert singular_series_pair_factor(6) == pytest.approx(2.0)
    assert singular_series_pair_factor(30) == pytest.approx(2.0 * 4.0 / 3.0)
    assert singular_series_pair_factor(210) == pytest.approx(2.0 * (4.0 / 3.0) * (6.0 / 5.0))


def test_count_long_pairs_and_stats_on_tuple_3409() -> None:
    """Verify O(k) long-pair counter against brute-force and check tuple-3409.txt stats."""
    small = [0, 2, 6, 8, 12, 18, 20]
    for D in (0, 5, 8, 12, 19, 20, 25):
        brute = sum(
            1
            for i in range(len(small))
            for j in range(i + 1, len(small))
            if small[j] - small[i] > D
        )
        assert count_long_pairs(small, D) == brute

    H3409 = load_tuple_3409()
    assert len(H3409) == 3409
    assert H3409[0] == 0
    assert H3409[-1] == 30634

    stats = sweep_long_pairs_on_tuple(H3409, [30634, 30630, 30628, 30600])
    assert stats[0].long_pair_count == 0
    assert stats[0].singular_series_pair_sum == 0.0
    assert stats[1].long_pair_count == 1
    assert stats[2].long_pair_count == 2
    assert stats[3].long_pair_count == 16
    for st in stats:
        assert st.singular_series_pair_sum >= st.long_pair_count - 1e-12
        assert st.avg_pair_factor >= 1.0 - 1e-12

    sub500 = best_subtuple_from_base(H3409, 500)
    assert len(sub500) == 500
    assert sub500[0] == 0
    assert sub500[-1] < 5000


def test_pair_sieve_constant_iv_exact() -> None:
    """Verify exact outward-rounded 2D Selberg pair constant C_pair(alpha, eps)."""
    c_half = pair_sieve_constant_iv(Fraction(1, 2), Fraction(0))
    assert float(c_half.a) <= 2.0 <= float(c_half.b)
    assert float(c_half.b - c_half.a) < 1e-12

    eps = Fraction(9, 2048)
    c_enlarged = pair_sieve_constant_iv(Fraction(1, 2), eps)
    exact_val = Fraction(2, 1) * Fraction(1, 4) / ((Fraction(1, 1) - Fraction(1, 2) * (Fraction(1, 1) + eps)) ** 2)
    from mpmath import iv as _iv
    exact_iv = _iv.mpf(exact_val.numerator) / _iv.mpf(exact_val.denominator)
    assert c_enlarged.a <= exact_iv.b and exact_iv.a <= c_enlarged.b

    with pytest.raises(ValueError):
        pair_sieve_constant_iv(Fraction(1, 1), Fraction(0))
    with pytest.raises(ValueError):
        pair_sieve_constant_iv(Fraction(9, 10), Fraction(1, 5))


def test_certify_pair_penalty_bound_iv_separable() -> None:
    """Verify 100% outward-rounded mpmath.iv upper bound on K_k(F)/I_k(F)."""
    res = certify_pair_penalty_bound_iv(
        k=3409,
        A1="25000",
        B1="20",
        beta1="1",
        T="1/10",
        theta=Fraction(3, 5),
        alpha=Fraction(3, 5),
        epsilon=0,
        M_k_lo="6.673",
        n_lin=128,
        n_log=32,
        dps=35,
    )
    assert res.P_k_lo > 0.5
    assert 0.0 < res.P_km2_hi <= 1.0
    assert 0.0 < res.K_over_I_hi < 1e-4
    # C_pair(0.6, 0) = 2 * 0.36 / 0.16 = 4.5
    assert res.C_pair_hi == pytest.approx(4.5, rel=1e-10)
    assert res.single_pair_penalty_hi >= res.C_pair_hi * res.K_over_I_hi * (1.0 - 1e-12)
    assert res.excess_margin_lo is not None and res.excess_margin_lo > 0.0
    assert res.max_long_pairs_certified is not None and res.max_long_pairs_certified > 0


def test_sweep_pair_penalty_h2_trims_diameter() -> None:
    """Verify pair-penalty sweep trims tuple-3409.txt at theta=0.60 and handles EH theta=1.0."""
    H3409 = load_tuple_3409()
    sw = sweep_pair_penalty_h2(
        k=3409,
        H=H3409,
        theta=0.60,
        M_k_lo="6.67326",
        K_over_I_hi="4.557e-6",
        epsilon=0.0,
        alpha=None,
        dps=35,
        tuple_source="tuple-3409.txt",
    )
    assert sw.certified is True
    assert sw.max_long_pairs_certified > 50
    assert sw.certified_H2_wtrick < 30634
    assert sw.certified_H2_singular_series < 30634
    assert sw.certified_H2_wtrick <= sw.certified_H2_singular_series
    assert sw.net_margin_wtrick > 0.0
    assert sw.net_margin_ss > 0.0

    # Test Elliott-Halberstam (theta = 1.0): optimal_sieve_alpha picks alpha < 1 automatically
    sub500 = best_subtuple_from_base(H3409, 500)
    alpha_opt = optimal_sieve_alpha(4.87, 1.0, 0.0)
    assert 0.82 < float(alpha_opt) < 0.99
    sw_eh = sweep_pair_penalty_h2(
        k=500,
        H=sub500,
        theta=1.0,
        M_k_lo="4.87276",
        K_over_I_hi="1.144e-4",
        epsilon=0.0,
        alpha=None,
        dps=35,
    )
    assert sw_eh.certified is True
    assert sw_eh.alpha < 1.0
    assert sw_eh.certified_H2_wtrick <= sw_eh.tuple_diameter
    assert sw_eh.net_margin_wtrick > 0.0


def test_sweep_pair_penalty_unmet_threshold() -> None:
    """When M_k_lo <= 4/theta, no pair penalty is certified."""
    H3409 = load_tuple_3409()
    sw = sweep_pair_penalty_h2(
        k=3409,
        H=H3409,
        theta=0.50,
        M_k_lo="7.99",
        K_over_I_hi="5e-6",
        epsilon=0.0,
        alpha=0.50,
        dps=35,
    )
    assert sw.certified is False
    assert sw.max_long_pairs_certified == 0
    assert sw.certified_H2_wtrick == 30634
    assert sw.diameter_saved_wtrick == 0
