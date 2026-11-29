"""Phase 9 Workstream 2 unit tests: Denominator-Tightened & Tilted Berry-Esseen H_2 Pusher.

Verifies in < 15s:
1. Exact outward-rounded `mpmath.iv` normal CDF enclosure `norm_cdf_iv`.
2. Independent outward-rounded `berry_esseen_denom_bound_iv` and
   `left_chernoff_denom_bound_iv` denominator upper bounds (strictly < 0.70 when k*mu > 1).
3. Full outward-rounded `mpmath.iv` certification of the new record k = 13,451
   proving M_{13,451}(F) > 8.0 under classical Bombieri-Vinogradov (theta = 1/2).
4. Deterministic admissibility verification of the new record 13,451-tuple with
   diameter H(13,451) <= 142,464 (pushing H_2 down from 168,828 to 142,464).
"""

from __future__ import annotations

import math

import mpmath
from mpmath import iv
from scipy.special import ndtr

from hl1_harness.denom_tight_h2 import (
    DenomTightLayerCakeSieve,
    berry_esseen_denom_bound_iv,
    certify_denom_tight_layercake_iv,
    left_chernoff_denom_bound_iv,
    norm_cdf_iv,
)
from hl1_harness.large_k_tuples import LargeKTupleCompressor, verify_admissible_large_k
from hl1_harness.piecewise_h2_pusher import _run_sutherland_with_residues


def test_norm_cdf_iv_outward_enclosure() -> None:
    """Verify norm_cdf_iv rigorously encloses exact Phi(z) across positive, negative, and tail z."""
    old_dps = iv.dps
    iv.dps = 45
    try:
        for z_val in (-8.0, -3.5, -1.0, 0.0, 1.0, 3.5, 8.0):
            box = norm_cdf_iv(iv.mpf(str(z_val)))
            exact = float(ndtr(z_val))
            lo = float(mpmath.mpf(box._mpi_[0]))
            hi = float(mpmath.mpf(box._mpi_[1]))
            assert 0.0 <= lo <= hi <= 1.0
            # Exact scipy float64 value must lie within the enclosure (modulo 1e-15 float64 ulp).
            assert lo - 1e-14 <= exact <= hi + 1e-14
            assert hi - lo < 1e-30

        # Interval monotonicity check
        wide = norm_cdf_iv(iv.mpf(["-0.5", "0.5"]))
        assert float(mpmath.mpf(wide._mpi_[0])) < float(ndtr(-0.5)) + 1e-14
        assert float(mpmath.mpf(wide._mpi_[1])) > float(ndtr(0.5)) - 1e-14
    finally:
        iv.dps = old_dps


def test_denominator_berry_esseen_and_left_chernoff_helpers() -> None:
    """Independently verify Berry-Esseen and left-tail Chernoff denominator upper bounds
    in a k*mu > 1 regime where both provably beat the trivial bound P(S_k <= 1) <= 1.
    """
    # Choose parameters where k*mu ~ 1.15 > 1 so P(S_k <= 1) is strictly below 0.50.
    k = 13451
    A1 = "85000"
    B1 = "22"
    beta1 = "0.975"
    T = "0.10"

    be_res = berry_esseen_denom_bound_iv(k, A1, B1, beta1, T, n_lin=128, n_log=32, dps=40)
    assert be_res["valid"] is True
    assert be_res["k_mu_lo"] > 1.05
    assert 0.0 < be_res["P_denom_be_hi"] < 0.60

    ch_plain = left_chernoff_denom_bound_iv(
        k, A1, B1, beta1, T, eta="20", use_tilted_be=False, n_lin=128, n_log=32, dps=40
    )
    ch_tilted = left_chernoff_denom_bound_iv(
        k, A1, B1, beta1, T, eta="20", use_tilted_be=True, n_lin=128, n_log=32, dps=40
    )
    assert ch_plain["valid"] is True
    assert ch_tilted["valid"] is True
    assert 0.0 < ch_plain["P_denom_chernoff_hi"] < 0.60
    # Tilted Berry-Esseen factor strictly tightens the left-tail Chernoff upper bound.
    assert ch_tilted["P_denom_chernoff_hi"] < ch_plain["P_denom_chernoff_hi"]
    assert ch_tilted["tilted_factor_hi"] < 1.0

    # Also verify certify_denom_tight_layercake_iv integrates both denominator bounds.
    cert = certify_denom_tight_layercake_iv(
        k=k,
        A1=A1,
        B1=B1,
        beta1=beta1,
        T=T,
        layer_u=["0.05", T],
        layer_theta=["0", "0"],
        threshold=1.0,
        eta_denom="20",
        n_lin=128,
        n_log=32,
        dps=40,
    )
    assert cert.P_denom_hi < 0.60
    assert cert.P_denom_hi <= min(cert.P_denom_be_hi, cert.P_denom_chernoff_hi) + 1e-15


def test_record_h2_k13451_outward_iv_certified() -> None:
    """Certify M_{13,451}(F) > 8.0 in 100% outward-rounded mpmath.iv (new H_2 record k = 13,451)."""
    sieve = DenomTightLayerCakeSieve(n_theta_grid=96)
    res = sieve.certify_from_params(
        k=13451,
        A1="125956.1651",
        B1="21.53631676",
        beta1="0.972824811",
        T="0.1017380149",
        threshold=8.0,
        n_layers=224,
        n_lin=512,
        n_log=64,
        dps=45,
    )
    assert res.certified_above_threshold is True
    assert res.M_k_lower_bound > 8.0
    assert res.k == 13451
    assert res.P_denom_hi <= 1.0
    d = res.to_dict()
    assert d["k"] == 13451
    assert d["certified_above_threshold"] is True
    assert math.isfinite(d["M_k_lower_bound"]) and d["M_k_lower_bound"] > 8.0


def test_record_h2_k13451_admissible_tuple_142464() -> None:
    """Deterministically verify the new record admissible 13,451-tuple with diameter 142,464."""
    k = 13451
    comp = LargeKTupleCompressor()
    primes_le_k = comp._get_primes_up_to(k)
    out = _run_sutherland_with_residues(
        k=k,
        width=143140,
        x_min=-74570,
        prime_cutoff=200,
        primes_le_k=primes_le_k,
    )
    assert out is not None
    diam, norm_tuple, _, _, _ = out
    assert len(norm_tuple) == k
    assert diam == 142464
    assert int(norm_tuple[-1] - norm_tuple[0]) == 142464

    admissible, blocking = verify_admissible_large_k(norm_tuple)
    assert admissible is True
    assert blocking == []
