"""Unit tests for Phase 4 Workstream 1: Buchstab/Dickman/linear-sieve & Harman-sieve evaluator."""

from __future__ import annotations

import math

import pytest

from hl1_harness.harman_sieve import (
    E_GAMMA,
    E_NEG_GAMMA,
    DecompositionRegion,
    HarmanDecompositionSpec,
    HarmanSieveEvaluator,
    buchstab_omega,
    dickman_rho,
    integrate_buchstab_1d,
    integrate_buchstab_2d,
    linear_sieve_F,
    linear_sieve_f,
)


# ---------------------------------------------------------------------------
# 1. Buchstab omega(u), Dickman rho(u), and Linear Sieve F(s), f(s)
# ---------------------------------------------------------------------------


def test_buchstab_omega_exact_and_asymptotic() -> None:
    assert buchstab_omega(0.5) == 0.0
    assert buchstab_omega(0.999) == 0.0
    assert math.isclose(buchstab_omega(1.0), 1.0, rel_tol=1e-12)
    assert math.isclose(buchstab_omega(1.5), 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(buchstab_omega(2.0), 0.5, rel_tol=1e-12)
    assert math.isclose(buchstab_omega(2.5), (1.0 + math.log(1.5)) / 2.5, rel_tol=1e-12)
    assert math.isclose(buchstab_omega(3.0), (1.0 + math.log(2.0)) / 3.0, rel_tol=1e-12)

    # DDE accuracy check: (u * omega(u))' = omega(u - 1) via central difference at u = 3.5, 4.5
    for u in (3.5, 4.5, 5.5):
        h = 1e-5
        deriv = ((u + h) * buchstab_omega(u + h) - (u - h) * buchstab_omega(u - h)) / (2.0 * h)
        assert abs(deriv - buchstab_omega(u - 1.0)) < 1e-6

    # Convergence to e^{-gamma} = 0.56145948...
    assert abs(buchstab_omega(8.0) - E_NEG_GAMMA) < 1e-5
    assert abs(buchstab_omega(12.0) - E_NEG_GAMMA) < 1e-8
    assert abs(buchstab_omega(25.0) - E_NEG_GAMMA) < 1e-12


def test_dickman_rho_exact_and_dde() -> None:
    assert dickman_rho(-1.0) == 0.0
    assert dickman_rho(0.0) == 1.0
    assert dickman_rho(0.5) == 1.0
    assert dickman_rho(1.0) == 1.0
    assert math.isclose(dickman_rho(1.5), 1.0 - math.log(1.5), rel_tol=1e-12)
    assert math.isclose(dickman_rho(2.0), 1.0 - math.log(2.0), rel_tol=1e-12)

    # Known reference values for Dickman rho(3), rho(4), rho(5)
    assert abs(dickman_rho(3.0) - 0.048608388) < 1e-6
    assert abs(dickman_rho(4.0) - 0.004910926) < 1e-6
    assert abs(dickman_rho(5.0) - 0.000354725) < 1e-6

    # Monotonic decay and DDE check u * rho'(u) = -rho(u - 1)
    assert dickman_rho(2.0) > dickman_rho(3.0) > dickman_rho(4.0) > dickman_rho(5.0) > 0.0
    h = 1e-5
    for u in (2.5, 3.5):
        deriv = (dickman_rho(u + h) - dickman_rho(u - h)) / (2.0 * h)
        assert abs(u * deriv + dickman_rho(u - 1.0)) < 1e-6


def test_linear_sieve_F_and_f_identities() -> None:
    with pytest.raises(ValueError):
        linear_sieve_F(0.0)

    assert linear_sieve_f(1.5) == 0.0
    assert linear_sieve_f(2.0) == 0.0
    assert math.isclose(linear_sieve_F(1.0), 2.0 * E_GAMMA, rel_tol=1e-12)
    assert math.isclose(linear_sieve_F(3.0), 2.0 * E_GAMMA / 3.0, rel_tol=1e-12)
    assert math.isclose(linear_sieve_f(3.0), 2.0 * E_GAMMA * math.log(2.0) / 3.0, rel_tol=1e-12)
    assert math.isclose(linear_sieve_f(4.0), 2.0 * E_GAMMA * math.log(3.0) / 4.0, rel_tol=1e-12)

    # Exact identity: F(s) + f(s) == 2 * e^gamma * omega(s) for all s >= 2
    for s in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.5, 9.0, 12.0):
        assert abs((linear_sieve_F(s) + linear_sieve_f(s)) - 2.0 * E_GAMMA * buchstab_omega(s)) < 1e-8

    # Convergence to 1 from above (F) and below (f)
    assert linear_sieve_F(5.0) > 1.0 > linear_sieve_f(5.0)
    assert abs(linear_sieve_F(12.0) - 1.0) < 1e-8
    assert abs(linear_sieve_f(12.0) - 1.0) < 1e-8


def test_buchstab_integral_exact_identities() -> None:
    # 1D Buchstab identity: omega(1/a)/a - int_a^{1/2} omega((1-x)/x)/x^2 dx == 1.0
    for alpha in (0.1, 0.2, 0.25, 1.0 / 3.0):
        integral = integrate_buchstab_1d(alpha, 0.5)
        lhs = buchstab_omega(1.0 / alpha) / alpha - integral
        assert abs(lhs - 1.0) < 1e-6

    # 2D Chen 3-prime integral on [1/10, 1/3] x [1/3, (1-a1)/2] ~ 0.4909952
    i3 = integrate_buchstab_2d(0.1, 1.0 / 3.0, 1.0 / 3.0, 0.5, sum_max=1.0)
    assert abs(i3 - 0.4909952) < 1e-5


# ---------------------------------------------------------------------------
# 2. Harman-Sieve / Chen-Sieve Evaluator & Presets
# ---------------------------------------------------------------------------


def test_chen_baseline_preset_is_legal_and_strictly_positive() -> None:
    evaluator = HarmanSieveEvaluator()
    spec = evaluator.chen_baseline_spec()
    res = evaluator.evaluate(spec)

    assert res.legal is True
    assert res.violations == []
    assert res.target == "chen_P2"
    assert res.main_term_density > 5.0
    assert res.net_lower_bound > 0.0
    assert res.deficit_to_zero == 0.0

    # Serialization sanity check
    payload = res.to_dict()
    assert payload["spec_name"] == spec.name
    assert payload["legal"] is True
    assert len(payload["region_contributions"]) == 2


def test_twin_primes_naive_preset_is_legal_with_negative_buchstab_deficit() -> None:
    evaluator = HarmanSieveEvaluator()
    spec = evaluator.twin_primes_naive_spec()
    res = evaluator.evaluate(spec)

    assert res.legal is True
    assert res.violations == []
    assert res.target == "twin_primes"
    assert res.net_lower_bound < 0.0
    assert res.deficit_to_zero > 0.0
    assert math.isclose(res.deficit_to_zero, -res.net_lower_bound, rel_tol=1e-12)


def test_hypothetical_type_ii_widening_shrinks_deficit_monotonically() -> None:
    evaluator = HarmanSieveEvaluator()
    ranges = [
        (0.30, 0.30),  # empty Type II
        (0.25, 0.35),  # narrow Type II
        (0.20, 0.40),  # medium Type II
        (0.15, 0.45),  # wide Type II
        (0.10, 0.50),  # full coverage -> breaks parity barrier
    ]

    results = [
        evaluator.evaluate(evaluator.twin_primes_hypothetical_type_ii_spec(lo, hi))
        for lo, hi in ranges
    ]

    for res in results:
        assert res.legal is True
        assert res.violations == []

    # Net lower bound strictly increases as Type II widens
    net_bounds = [r.net_lower_bound for r in results]
    for prev, curr in zip(net_bounds, net_bounds[1:]):
        assert curr > prev

    # Deficit to zero shrinks monotonically and reaches 0 at full coverage
    deficits = [r.deficit_to_zero for r in results]
    for prev, curr in zip(deficits, deficits[1:]):
        assert curr <= prev
    assert deficits[0] > deficits[1] > deficits[2] > deficits[3]
    assert results[-1].net_lower_bound > 0.0
    assert results[-1].deficit_to_zero == 0.0


def test_legality_catches_out_of_range_type_ii() -> None:
    evaluator = HarmanSieveEvaluator()
    bad_spec = HarmanDecompositionSpec(
        name="illegal_type_ii_range",
        target="twin_primes",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.25,
        type_ii_max=0.35,
        regions=[
            DecompositionRegion(
                name="overreaching_type_ii",
                kind="type_ii",
                dim=1,
                bounds={"a1_min": 0.1, "a1_max": 0.5},
                sign=-1,
                weight_factor=1.0,
            ),
        ],
    )
    res = evaluator.evaluate(bad_spec)
    assert res.legal is False
    assert any("exceeds legal Type II range" in v for v in res.violations)


def test_legality_catches_parity_barrier_cheating_omitted_semiprimes() -> None:
    evaluator = HarmanSieveEvaluator()
    cheating_spec = HarmanDecompositionSpec(
        name="cheating_omit_semiprimes",
        target="twin_primes",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.0,
        type_ii_max=0.0,
        regions=[
            # Only subtracts [0.1, 0.3], illegally omitting semiprimes on [0.3, 0.5]!
            DecompositionRegion(
                name="partial_subtraction",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": 0.1, "a1_max": 0.3},
                sign=-1,
                weight_factor=2.0,
            ),
        ],
    )
    res = evaluator.evaluate(cheating_spec)
    assert res.legal is False
    assert any("PARITY BARRIER CHEATING" in v for v in res.violations)


def test_legality_catches_chen_half_weighting_on_twin_primes() -> None:
    evaluator = HarmanSieveEvaluator()
    cheating_spec = HarmanDecompositionSpec(
        name="cheating_half_weight",
        target="twin_primes",
        theta=0.5,
        sieve_alpha=0.1,
        type_ii_min=0.0,
        type_ii_max=0.0,
        regions=[
            DecompositionRegion(
                name="illegal_half_weight",
                kind="semiprime_loss",
                dim=1,
                bounds={"a1_min": 0.1, "a1_max": 0.5},
                sign=-1,
                weight_factor=0.5,
            ),
        ],
    )
    res = evaluator.evaluate(cheating_spec)
    assert res.legal is False
    assert any("PARITY BARRIER CHEATING" in v for v in res.violations)
