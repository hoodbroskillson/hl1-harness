"""Phase 8 Workstream 2 unit tests: outward-rounded layer-cake/2-pole iv certification & H_2 <= 168,828."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.large_k_tuples import LargeKTupleCompressor, verify_admissible_large_k
from hl1_harness.multipole_interval_sieve import certify_generalized_separable_iv
from hl1_harness.piecewise_h2_pusher import (
    TwoPoleLayerCakeSieve,
    _residue_swap_polish,
    _run_sutherland_with_residues,
    certify_two_pole_separable_iv,
    polish_large_k_tuple,
)


def test_certify_record_k_15707_outward_rounded_iv() -> None:
    """Certify M_{15,707}(F) > 8.0 in 100% outward-rounded mpmath.iv via 192-layer layer-cake Chernoff."""
    sieve = TwoPoleLayerCakeSieve()
    cert = sieve.certify_from_params(
        k=15707,
        A1=Fraction(85513491, 625),
        B1=Fraction(461026999, 20000000),
        beta1=Fraction(4929875029, 5000000000),
        T=Fraction(603394487, 5000000000),
        threshold=8.0,
        n_layers=192,
        n_lin=512,
        dps=45,
    )
    assert cert.certified_above_threshold is True
    assert cert.M_k_lower_bound > 8.0
    assert cert.k == 15707
    assert cert.k < 23787
    assert cert.n_layers >= 100


def test_certify_two_pole_nonzero_c_outward_rounded_iv() -> None:
    """Verify the true 2-pole (c > 0) outward-rounded mpmath.iv code path certifies M_400(F) > 4.0."""
    sieve = TwoPoleLayerCakeSieve()
    cert = sieve.certify_from_params(
        k=400,
        A1="2020.310914",
        B1="14.45864606",
        beta1="0.9394563805",
        T="0.1883888993",
        c=Fraction(1290989521, 50000000000),
        A2="1789.907126",
        B2="11.048204",
        beta2="1.20885204",
        threshold=4.0,
        n_layers=32,
        n_lin=128,
        n_log=128,
        dps=40,
    )
    assert cert.certified_above_threshold is True
    assert cert.M_k_lower_bound > 4.4
    assert Fraction(cert.c_str) > 0


def test_single_layer_matches_generalized_separable_iv() -> None:
    """With n_layers=1 and c=0, certify_two_pole_separable_iv matches certify_generalized_separable_iv."""
    A = Fraction(1971173137, 10000)
    B = Fraction(1354772973, 50000000)
    beta = Fraction(9964776079, 10000000000)
    T = Fraction(402799419, 10000000000)
    theta = Fraction(2388333883, 50000000)

    ref = certify_generalized_separable_iv(
        k=23787, A=A, B=B, beta=beta, T=T, theta=theta, threshold=8.0, n_subintervals=512, dps=45
    )
    new = certify_two_pole_separable_iv(
        k=23787,
        A1=A,
        B1=B,
        beta1=beta,
        T=T,
        layer_u=[T],
        layer_theta=[theta],
        threshold=8.0,
        n_lin=512,
        n_log=0,
        dps=45,
    )
    assert abs(new.M_k_lower_bound - ref.M_k_lower_bound) < 1e-8
    assert new.certified_above_threshold == ref.certified_above_threshold
    assert new.M_k_lower_bound > 7.99


def test_record_admissible_tuple_k_15707_diameter_168828() -> None:
    """Deterministically verify the new H_2 <= 168,828 admissible 15,707-tuple."""
    k = 15707
    comp = LargeKTupleCompressor()
    primes_le_k = comp._get_primes_up_to(k)
    res = _run_sutherland_with_residues(
        k=k,
        width=169500,
        x_min=-82250,
        prime_cutoff=250,
        primes_le_k=primes_le_k,
    )
    assert res is not None
    diam, best_tuple, _avoided, _ws, _we = res
    assert len(best_tuple) == k
    assert diam == 168828
    assert diam < 266024

    admissible, blocking = verify_admissible_large_k(best_tuple)
    assert admissible is True
    assert blocking == []


def test_polish_large_k_tuple_improves_and_is_admissible() -> None:
    """Verify polish_large_k_tuple improves over baseline Sutherland and passes deterministic verification."""
    res = polish_large_k_tuple(300, n_polish_primes=30, max_polish_rounds=2)
    assert res.k == 300
    assert res.admissible is True
    assert res.blocking_primes == []
    assert len(res.best_tuple) == 300
    assert res.diameter <= res.baseline_sutherland_diameter
    assert res.improvement_over_sutherland >= 0
    assert res.best_tuple[-1] - res.best_tuple[0] == res.diameter


def test_residue_swap_polish_preserves_admissibility() -> None:
    """Verify _residue_swap_polish never breaks admissibility and never worsens diameter."""
    k = 150
    comp = LargeKTupleCompressor()
    primes_le_k = comp._get_primes_up_to(k)
    res = _run_sutherland_with_residues(k, 1050, -525, 29, primes_le_k)
    assert res is not None
    d0, arr0, av0, ws, we = res
    d1, arr1, _swaps = _residue_swap_polish(
        k=k,
        width=1050,
        x_min=-525,
        primes_le_k=primes_le_k,
        avoided=av0.copy(),
        current_diam=d0,
        current_tuple=arr0,
        win_start=ws,
        win_end=we,
        polish_prime_indices=list(range(0, min(25, len(primes_le_k)))),
        max_rounds=2,
    )
    assert d1 <= d0
    assert len(arr1) == k
    adm, blk = verify_admissible_large_k(arr1)
    assert adm is True
    assert blk == []


def test_input_validation() -> None:
    """Verify invalid parameters raise ValueError."""
    with pytest.raises(ValueError):
        certify_two_pole_separable_iv(
            k=1, A1="10", B1="1", beta1="1", T="0.1", layer_u=["0.1"], layer_theta=["5"]
        )
    with pytest.raises(ValueError):
        certify_two_pole_separable_iv(
            k=100, A1="10", B1="1", beta1="1", T="0.1", layer_u=["0.05"], layer_theta=["5"]
        )
    with pytest.raises(ValueError):
        polish_large_k_tuple(1)
