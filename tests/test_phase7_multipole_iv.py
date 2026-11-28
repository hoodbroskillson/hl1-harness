"""Phase 7 tests: Cubic-Taylor O(1/N^4) outward-rounded mpmath.iv certifier & MultiPoleSeparableSieve."""

from __future__ import annotations

import time
from fractions import Fraction

import mpmath
import pytest

from hl1_harness.high_precision_sieve import SeparableProductSieve
from hl1_harness.interval_certifier import certify_separable_interval
from hl1_harness.multipole_interval_sieve import (
    MultiPoleSeparableSieve,
    certify_generalized_separable_iv,
    certify_single_pole_cubic_iv,
    search_best_k_for_threshold,
)


# ---------------------------------------------------------------------------
# 1. Cubic-Taylor O(1/N^4) Single-Pole Outward-Rounded Certifier (m = 2, 3, 4, 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("m_primes", "k", "A", "T", "theta", "threshold"),
    [
        (2, 385, "2340.767336", "0.06523153722", "20.47168015", 4.0),
        (3, 29158, "290912.2204", "0.02904886608", "40.88492981", 8.0),
        (4, 1772604, "24508976.1", "0.01768233039", "65.51412586", 12.0),
        (5, 109257179, "1945002178", "0.01240671612", "92.4678392", 16.0),
    ],
)
def test_cubic_iv_certifies_bv_milestones_m2_to_m5(
    m_primes: int,
    k: int,
    A: str,
    T: str,
    theta: str,
    threshold: float,
) -> None:
    """Certify m=2,3,4,5 BV milestones in outward-rounded mpmath.iv in < 1s each."""
    t0 = time.perf_counter()
    res = certify_single_pole_cubic_iv(
        k=k,
        A=A,
        T=T,
        theta=theta,
        threshold=threshold,
        n_subintervals=512,
        dps=60,
    )
    elapsed = time.perf_counter() - t0

    assert res.certified_above_threshold is True, (
        f"m={m_primes} (k={k}) failed to certify > {threshold}: got {res.M_k_lower_bound_str}"
    )
    assert res.M_k_lower_bound > threshold
    assert elapsed < 1.0, f"m={m_primes} certification took {elapsed:.3f}s (>= 1.0s)"
    assert "[" not in res.M_k_lower_bound_str
    d = res.to_dict()
    assert d["k"] == k
    assert d["certified_above_threshold"] is True


def test_cubic_iv_strictly_tighter_than_linear_secant_and_sound() -> None:
    """At coarse N=32, cubic Taylor O(1/N^4) strictly beats linear secant O(1/N^2) and stays <= exact Ei bound."""
    k = 385
    A = "2340.767336"
    T = "0.06523153722"
    theta = "20.47168015"

    linear = certify_separable_interval(
        k=k, A=A, T=T, theta=theta, threshold=4.0, n_subintervals=32, dps=60
    )
    cubic = certify_single_pole_cubic_iv(
        k=k, A=A, T=T, theta=theta, threshold=4.0, n_subintervals=32, dps=60
    )

    # Independent exact analytic Chernoff bound via mpmath.ei.
    with mpmath.workdps(60):
        A_mp = mpmath.mpf(A)
        T_mp = mpmath.mpf(T)
        th_mp = mpmath.mpf(theta)
        g1 = mpmath.log(1 + A_mp * T_mp) / A_mp
        g2 = T_mp / (1 + A_mp * T_mp)
        mgf = SeparableProductSieve._mgf_exact_mp(A_mp, T_mp, th_mp)
        tail = mpmath.exp(-th_mp * (1 - T_mp) + (k - 1) * mpmath.log(mgf))
        exact_chernoff = float(k * (g1 ** 2) / g2 * (1 - tail))

    assert cubic.M_k_lower_bound > linear.M_k_lower_bound
    assert cubic.M_k_lower_bound <= exact_chernoff + 1e-15
    assert cubic.certified_above_threshold is True


def test_cubic_iv_validation_errors() -> None:
    with pytest.raises(ValueError):
        certify_single_pole_cubic_iv(1, "10", "0.1", "5", 4.0)
    with pytest.raises(ValueError):
        certify_single_pole_cubic_iv(385, "10", "0.1", "5", 4.0, n_subintervals=2)
    with pytest.raises(ValueError):
        certify_single_pole_cubic_iv(385, "-1", "0.1", "5", 4.0)
    with pytest.raises(ValueError):
        certify_single_pole_cubic_iv(385, "10", "1.0", "5", 4.0)
    with pytest.raises(ValueError):
        certify_single_pole_cubic_iv(385, "10", "0.1", "0", 4.0)


# ---------------------------------------------------------------------------
# 2. Generalized Separable Product Sieve g(t) = exp(-B*t) / (1 + A*t)^beta
# ---------------------------------------------------------------------------


def test_generalized_iv_reduces_to_single_pole_at_B0_beta1() -> None:
    """At B=0, beta=1, generalized certifier matches single-pole certifier and certifies k=385 > 4."""
    res_gen = certify_generalized_separable_iv(
        k=385,
        A="2340.767336",
        B="0",
        beta="1",
        T="0.06523153722",
        theta="20.47168015",
        threshold=4.0,
        n_subintervals=512,
        dps=50,
    )
    res_cub = certify_single_pole_cubic_iv(
        k=385,
        A="2340.767336",
        T="0.06523153722",
        theta="20.47168015",
        threshold=4.0,
        n_subintervals=512,
        dps=50,
    )
    assert res_gen.certified_above_threshold is True
    assert res_gen.M_k_lower_bound > 4.0
    assert abs(res_gen.M_k_lower_bound - res_cub.M_k_lower_bound) < 1e-4


@pytest.mark.parametrize(
    ("beta_val", "T_str"),
    [
        (Fraction(1, 2), "0.008"),
        (Fraction(1), "0.06"),
        (Fraction(7, 8), "0.04"),
    ],
)
def test_generalized_iv_soundness_against_mpmath_quad(beta_val: Fraction, T_str: str) -> None:
    """Verify outward-rounded generalized certifier enclosures against 50-digit mpmath.quad."""
    k = 385
    A = "2000"
    B = "10"
    theta = "20"

    res = certify_generalized_separable_iv(
        k=k,
        A=A,
        B=B,
        beta=beta_val,
        T=T_str,
        theta=theta,
        threshold=1.0,
        n_subintervals=512,
        dps=50,
    )

    with mpmath.workdps(50):
        Af = mpmath.mpf(A)
        Bf = mpmath.mpf(B)
        betaf = mpmath.mpf(beta_val.numerator) / mpmath.mpf(beta_val.denominator)
        Tf = mpmath.mpf(T_str)
        thf = mpmath.mpf(theta)
        alpha = mpmath.log(1 + Af * Tf)

        g1 = mpmath.quad(lambda u: mpmath.exp(-Bf * (mpmath.exp(u) - 1) / Af + (1 - betaf) * u), [0, alpha]) / Af
        g2 = mpmath.quad(lambda u: mpmath.exp(-2 * Bf * (mpmath.exp(u) - 1) / Af + (1 - 2 * betaf) * u), [0, alpha]) / Af
        num = mpmath.quad(lambda u: mpmath.exp((thf - 2 * Bf) * (mpmath.exp(u) - 1) / Af + (1 - 2 * betaf) * u), [0, alpha]) / Af

        base = k * (g1 ** 2) / g2
        mgf = num / g2
        tail = mpmath.exp(-thf * (1 - Tf) + (k - 1) * mpmath.log(mgf))
        true_chernoff = float(base * (1 - tail))

    assert float(res.gamma1_lo) <= float(g1) + 1e-15
    assert float(res.gamma2_lo) <= float(g2) + 1e-15
    assert float(res.gamma2_hi) >= float(g2) - 1e-15
    assert float(res.mgf_hi) >= float(mgf) - 1e-15
    assert res.M_k_lower_bound > 0.0
    assert res.M_k_lower_bound <= true_chernoff + 1e-12
    assert true_chernoff - res.M_k_lower_bound < 0.01


def test_multipole_search_certifies_strictly_smaller_k_for_threshold_8() -> None:
    """Generalized g(t) = exp(-B*t) / (1 + A*t)^beta must certify M_k > 8.0 for k < 29,158."""
    res = search_best_k_for_threshold(
        threshold=8.0,
        k_upper=29158,
        n_subintervals=2048,
        dps=50,
    )
    assert res.improved_over_k_upper is True
    assert res.best_certified_k < 29158
    assert res.cert_result.certified_above_threshold is True
    assert res.cert_result.M_k_lower_bound > 8.0
    assert len(res.tried_k_history) >= 2
    d = res.to_dict()
    assert d["best_certified_k"] == res.best_certified_k
    assert d["cert_result"]["certified_above_threshold"] is True


def test_generalized_iv_validation_errors() -> None:
    with pytest.raises(ValueError):
        certify_generalized_separable_iv(385, "100", "-1", "1", "0.05", "10", 4.0)
    with pytest.raises(ValueError):
        certify_generalized_separable_iv(385, "100", "0", "0", "0.05", "10", 4.0)
    with pytest.raises(ValueError):
        certify_generalized_separable_iv(385, "100", "0", "1", "1.0", "10", 4.0)
    with pytest.raises(ValueError):
        certify_generalized_separable_iv(1, "100", "0", "1", "0.05", "10", 4.0)
    with pytest.raises(ValueError):
        MultiPoleSeparableSieve(quad_nodes=4)
