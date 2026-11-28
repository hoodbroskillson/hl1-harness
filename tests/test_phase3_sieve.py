"""Phase 3 Workstream 1 tests: HighPrecisionMaynardSieve, SeparableProductSieve, EngelsmaTupleSearcher."""

from __future__ import annotations

import time
from fractions import Fraction

import mpmath
import pytest

from hl1_harness.high_precision_sieve import (
    EngelsmaSearchResult,
    EngelsmaTupleSearcher,
    HighPrecisionMaynardSieve,
    HighPrecisionSieveResult,
    SeparableProductSieve,
    SeparableSieveResult,
)
from hl1_harness.sieve_optimizer import MaynardTaoSieve
from hl1_harness.singular_series import is_admissible


# ---------------------------------------------------------------------------
# 1. HighPrecisionMaynardSieve Tests
# ---------------------------------------------------------------------------


def test_high_precision_sieve_matches_exact_k3_deg2():
    hp = HighPrecisionMaynardSieve(k=3, degree=2, dps=60)
    res = hp.optimize_certified(max_denominator=10**6)
    base = MaynardTaoSieve(k=3, degree=2).optimize_certified(max_denominator=10**6)

    assert isinstance(res, HighPrecisionSieveResult)
    assert res.k == 3
    assert res.degree == 2
    assert res.dps == 60
    assert abs(res.certified_M_k - res.mpmath_eigenvalue) < 1e-8
    assert res.certified_M_k >= base.certified_M_k - 1e-7
    assert res.certified_M_k > 1.3
    assert Fraction(res.certified_M_k_exact) == Fraction(res.J_k_exact) / Fraction(res.I_k_exact)
    d = res.to_dict()
    assert d["k"] == 3 and "certified_M_k_exact" in d


def test_high_precision_sieve_k105_no_underflow():
    # k=105 has 1/105! ~ 1e-168; float64 without exact scaling would fail completely.
    hp = HighPrecisionMaynardSieve(k=105, degree=3, dps=80)
    res = hp.optimize_certified(max_denominator=10**6)

    assert res.k == 105
    assert res.degree == 3
    assert res.num_basis == 7
    assert res.certified_M_k > 3.0
    assert res.beats_eh_threshold is True
    assert abs(res.certified_M_k - res.mpmath_eigenvalue) < 1e-6
    assert Fraction(res.certified_M_k_exact) == Fraction(res.J_k_exact) / Fraction(res.I_k_exact)


def test_high_precision_sieve_monotonic_in_degree_k50():
    r2 = HighPrecisionMaynardSieve(k=50, degree=2, dps=80).optimize_certified()
    r4 = HighPrecisionMaynardSieve(k=50, degree=4, dps=80).optimize_certified()
    assert r4.certified_M_k > r2.certified_M_k
    assert r4.beats_eh_threshold is True


def test_high_precision_sieve_invalid_args():
    with pytest.raises(ValueError):
        HighPrecisionMaynardSieve(k=1, degree=2)
    with pytest.raises(ValueError):
        HighPrecisionMaynardSieve(k=5, degree=-1)
    with pytest.raises(ValueError):
        HighPrecisionMaynardSieve(k=5, degree=2, dps=10)


# ---------------------------------------------------------------------------
# 2. SeparableProductSieve Tests
# ---------------------------------------------------------------------------


def test_separable_mgf_closed_form_matches_quadrature():
    with mpmath.workdps(50):
        A = mpmath.mpf("45.0")
        T = mpmath.mpf("0.12")
        theta = mpmath.mpf("3.5")
        closed = SeparableProductSieve._mgf_exact_mp(A, T, theta)
        gamma2 = T / (1 + A * T)
        quad_val = mpmath.quad(lambda t: mpmath.exp(theta * t) / (1 + A * t) ** 2, [0, T]) / gamma2
        assert abs(closed - quad_val) < mpmath.mpf("1e-35")


def test_separable_product_sieve_k105_and_k400():
    sep = SeparableProductSieve(dps=60)

    # At k=105: rigorous Chernoff lower bound > 2.8 (beats EH) and exact FFT simplex M_105 > 4.0 (beats BV).
    res105_rig = sep.optimize_separable(105, objective="rigorous")
    assert isinstance(res105_rig, SeparableSieveResult)
    assert res105_rig.certified_lower_bound > 2.8
    assert res105_rig.cantelli_lower_bound >= res105_rig.chebyshev_lower_bound
    assert res105_rig.chernoff_lower_bound >= res105_rig.cantelli_lower_bound
    assert res105_rig.certified_lower_bound <= res105_rig.unconstrained_ratio
    assert res105_rig.certified_lower_bound <= res105_rig.numerical_M_k + 1e-2
    assert res105_rig.beats_eh_rigorous is True

    res105_num = sep.optimize_separable(105, objective="numerical")
    assert res105_num.numerical_M_k > 4.0
    assert res105_num.beats_bv_numerical is True

    # At k=400: rigorous analytic Chernoff lower bound cleanly certifies M_400 > 4.0!
    res400 = sep.optimize_separable(400, objective="rigorous")
    assert res400.certified_lower_bound > 4.0
    assert res400.chernoff_lower_bound > 4.0
    assert res400.beats_bv_rigorous is True
    assert res400.numerical_M_k >= res400.certified_lower_bound - 1e-2

    d = res400.to_dict()
    assert d["k"] == 400 and d["beats_bv_rigorous"] is True


def test_separable_product_sieve_k600_chebyshev_beats_4():
    sep = SeparableProductSieve(dps=60)
    res600 = sep.optimize_separable(600, objective="rigorous")
    assert res600.chebyshev_lower_bound > 4.0
    assert res600.cantelli_lower_bound > 4.0
    assert res600.certified_lower_bound > 4.3
    assert res600.beats_bv_rigorous is True


# ---------------------------------------------------------------------------
# 3. EngelsmaTupleSearcher Tests
# ---------------------------------------------------------------------------


def test_engelsma_small_k_exact_optima():
    r3 = EngelsmaTupleSearcher(k=3, seed=42).search(iterations=150)
    assert isinstance(r3, EngelsmaSearchResult)
    assert r3.admissible is True
    assert len(r3.best_tuple) == 3
    assert r3.diameter == 6
    assert r3.singular_series > 0

    r5 = EngelsmaTupleSearcher(k=5, seed=42).search(iterations=200)
    assert r5.admissible is True
    assert len(r5.best_tuple) == 5
    assert r5.diameter == 12

    r10 = EngelsmaTupleSearcher(k=10, seed=42).search(iterations=300)
    assert r10.admissible is True
    assert len(r10.best_tuple) == 10
    assert r10.diameter <= 32
    assert r10.to_dict()["k"] == 10


def test_engelsma_k50_narrow_and_fast():
    t0 = time.perf_counter()
    res = EngelsmaTupleSearcher(k=50, seed=42).search(iterations=600, restarts=4)
    dt = time.perf_counter() - t0

    assert res.admissible is True
    admissible_check, blocking = is_admissible(res.best_tuple)
    assert admissible_check is True and blocking == []
    assert len(res.best_tuple) == 50
    assert res.best_tuple[0] == 0
    assert res.best_tuple == sorted(set(res.best_tuple))
    assert res.diameter <= 260, f"Expected H(50) <= 260, got {res.diameter}"
    assert dt < 2.0, f"Expected < 2.0s for k=50 search, took {dt:.3f}s"
    assert res.singular_series > 0
