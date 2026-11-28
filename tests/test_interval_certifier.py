"""Rigorous outward-rounded interval-arithmetic (mpmath.iv) certification tests."""

from __future__ import annotations

import numpy as np

from hl1_harness.interval_certifier import certify_separable_interval
from hl1_harness.singular_series import primes_up_to


def test_interval_certifier_proves_M385_gt_4_outward_rounded() -> None:
    res = certify_separable_interval(
        k=385,
        A="2301.3722166325356",
        T="0.06297251969169329",
        theta="21.012247",
        threshold=4.0,
        n_subintervals=1024,
        dps=50,
    )
    assert res.certified_above_threshold is True
    assert res.M_k_lower_bound > 4.0007


def test_interval_certifier_proves_M29158_gt_8_outward_rounded() -> None:
    """Outward-rounded mpmath.iv proof of M_29158(F) > 8 (m=3 unconditional BV)."""
    res = certify_separable_interval(
        k=29158,
        A="290583.4315323681",
        T="0.028865289176534803",
        theta="41.116351",
        threshold=8.0,
        n_subintervals=8192,
        dps=50,
    )
    assert res.certified_above_threshold is True
    assert res.M_k_lower_bound > 8.000005


def test_admissible_k29158_shifted_prime_window_diameter_343360() -> None:
    """Deterministically verify that the 29,158 consecutive primes starting at 5563 are admissible."""
    k = 29158
    ps = primes_up_to(350000)
    idx = int(np.searchsorted(ps, 5563))
    window = ps[idx : idx + k]
    assert len(window) == k
    assert int(window[0]) == 5563
    assert int(window[-1]) == 348923
    assert int(window[-1] - window[0]) == 343360

    # Verify admissibility against EVERY prime p <= k (2..29153):
    # - For p < 5563: every element of window is a prime >= 5563 > p, so 0 mod p is avoided!
    # - For 5563 <= p <= 29158: directly verify len(set(window % p)) < p.
    for p in primes_up_to(k):
        p_int = int(p)
        if p_int >= 5563:
            assert len(set((window % p_int).tolist())) < p_int
