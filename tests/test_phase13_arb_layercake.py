"""Phase 13 Suggestion #1 tests: FLINT/Arb & optimized mpmath.iv layer-cake certifier."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from hl1_harness.arb_layercake_fast import (
    DEFAULT_K15707_PARAMS,
    FastIntervalCertResult,
    LayerCakeBenchmarkResult,
    _POWER_TABLE_CACHE,
    _compute_layer_schedule,
    benchmark_layercake_backends,
    certify_layercake_fast,
    clear_power_integral_cache,
    has_flint,
)
from hl1_harness.piecewise_h2_pusher import certify_two_pole_separable_iv


def test_has_flint_returns_bool() -> None:
    val = has_flint()
    assert isinstance(val, bool)


def test_exact_agreement_with_baseline_k15707() -> None:
    """Fast certifier matches certify_two_pole_separable_iv to < 1e-12 on k=15707."""
    k = 15707
    A1 = DEFAULT_K15707_PARAMS["A1"]
    B1 = DEFAULT_K15707_PARAMS["B1"]
    beta1 = DEFAULT_K15707_PARAMS["beta1"]
    T = DEFAULT_K15707_PARAMS["T"]

    u_fracs, th_fracs = _compute_layer_schedule(k, A1, B1, beta1, T, n_layers=192)

    clear_power_integral_cache()
    fast_iv = certify_layercake_fast(
        k,
        A1,
        B1,
        beta1,
        T,
        threshold=8.0,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        n_subintervals=512,
        prec_bits=128,
        backend="mpmath_iv",
    )
    baseline = certify_two_pole_separable_iv(
        k,
        A1,
        B1,
        beta1,
        T,
        u_fracs,
        th_fracs,
        threshold=8.0,
        n_lin=512,
        n_log=0,
        dps=40,
    )

    assert fast_iv.backend_used == "mpmath_iv"
    assert fast_iv.n_layers == baseline.n_layers
    assert fast_iv.n_subintervals == baseline.n_subintervals
    assert fast_iv.certified_above_threshold is True
    assert baseline.certified_above_threshold is True
    assert fast_iv.M_k_lower_bound > 8.0
    assert abs(fast_iv.M_k_lower_bound - baseline.M_k_lower_bound) < 1e-12
    assert float(fast_iv.gamma1_lo) > 0.0
    assert 0.0 < float(fast_iv.gamma2_lo) <= float(fast_iv.gamma2_hi)


def test_special_branches_b1_zero_and_beta1_one() -> None:
    """Verify exact closed-form alpha=1 (log) and alpha=0 (linear) and B1=0 branches."""
    k = 400
    A1 = Fraction(2000)
    B1 = Fraction(0)
    beta1 = Fraction(1)
    T = Fraction(1, 5)
    u_fracs = [Fraction(1, 20), Fraction(1, 10), T]
    th_fracs = [Fraction(20), Fraction(10), Fraction(5)]

    fast = certify_layercake_fast(
        k,
        A1,
        B1,
        beta1,
        T,
        threshold=1.0,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        n_subintervals=64,
        prec_bits=128,
        backend="auto",
    )
    base = certify_two_pole_separable_iv(
        k,
        A1,
        B1,
        beta1,
        T,
        u_fracs,
        th_fracs,
        threshold=1.0,
        n_lin=64,
        n_log=0,
        dps=40,
    )
    assert abs(fast.M_k_lower_bound - base.M_k_lower_bound) < 1e-12
    assert fast.certified_above_threshold == base.certified_above_threshold


def test_zero_net_exponent_branch_theta_equals_2B1() -> None:
    """Verify exact c1_num == 0 branch when layer_theta == 2 * B1."""
    k = 200
    A1 = Fraction(500)
    B1 = Fraction(5)
    beta1 = Fraction(1)
    T = Fraction(1, 4)
    u_fracs = [Fraction(1, 8), T]
    th_fracs = [Fraction(10), Fraction(10)]  # th_f == 2 * B1

    fast = certify_layercake_fast(
        k,
        A1,
        B1,
        beta1,
        T,
        threshold=0.5,
        layer_u=u_fracs,
        layer_theta=th_fracs,
        n_subintervals=32,
        prec_bits=128,
        backend="auto",
    )
    base = certify_two_pole_separable_iv(
        k,
        A1,
        B1,
        beta1,
        T,
        u_fracs,
        th_fracs,
        threshold=0.5,
        n_lin=32,
        n_log=0,
        dps=40,
    )
    assert abs(fast.M_k_lower_bound - base.M_k_lower_bound) < 1e-12


def test_auto_and_explicit_backend_selection() -> None:
    """Verify backend='auto', 'mpmath_iv', and 'flint_arb' (real or ImportError guard)."""
    k = 15707
    A1 = DEFAULT_K15707_PARAMS["A1"]
    B1 = DEFAULT_K15707_PARAMS["B1"]
    beta1 = DEFAULT_K15707_PARAMS["beta1"]
    T = DEFAULT_K15707_PARAMS["T"]

    res_auto = certify_layercake_fast(
        k, A1, B1, beta1, T, threshold=7.98, n_layers=48, n_subintervals=128, prec_bits=128, backend="auto"
    )
    expected_backend = "flint_arb" if has_flint() else "mpmath_iv"
    assert res_auto.backend_used == expected_backend
    assert res_auto.certified_above_threshold is True
    assert res_auto.M_k_lower_bound > 7.98

    # Strict threshold above bound must not certify.
    res_high_thr = certify_layercake_fast(
        k, A1, B1, beta1, T, threshold=99.0, n_layers=32, n_subintervals=64, prec_bits=128, backend="mpmath_iv"
    )
    assert res_high_thr.certified_above_threshold is False

    if has_flint():
        res_arb = certify_layercake_fast(
            k,
            A1,
            B1,
            beta1,
            T,
            threshold=8.0,
            n_layers=192,
            n_subintervals=512,
            prec_bits=128,
            backend="flint_arb",
        )
        res_iv = certify_layercake_fast(
            k,
            A1,
            B1,
            beta1,
            T,
            threshold=8.0,
            n_layers=192,
            n_subintervals=512,
            prec_bits=128,
            backend="mpmath_iv",
        )
        assert res_arb.backend_used == "flint_arb"
        assert res_arb.certified_above_threshold is True
        assert res_arb.M_k_lower_bound > 8.0
        assert abs(res_arb.M_k_lower_bound - res_iv.M_k_lower_bound) < 1e-12
    else:
        with pytest.raises(ImportError, match="python-flint"):
            certify_layercake_fast(
                k,
                A1,
                B1,
                beta1,
                T,
                threshold=8.0,
                n_layers=16,
                n_subintervals=32,
                prec_bits=128,
                backend="flint_arb",
            )


def test_validation_errors() -> None:
    A1 = DEFAULT_K15707_PARAMS["A1"]
    B1 = DEFAULT_K15707_PARAMS["B1"]
    beta1 = DEFAULT_K15707_PARAMS["beta1"]
    T = DEFAULT_K15707_PARAMS["T"]

    with pytest.raises(ValueError, match="Unsupported backend"):
        certify_layercake_fast(100, A1, B1, beta1, T, threshold=4.0, backend="bogus")
    with pytest.raises(ValueError, match="k must be >= 2"):
        certify_layercake_fast(1, A1, B1, beta1, T, threshold=4.0)
    with pytest.raises(ValueError, match="n_subintervals must be >= 16"):
        certify_layercake_fast(100, A1, B1, beta1, T, threshold=4.0, n_subintervals=8)
    with pytest.raises(ValueError, match="prec_bits must be >= 64"):
        certify_layercake_fast(100, A1, B1, beta1, T, threshold=4.0, prec_bits=32)
    with pytest.raises(ValueError, match="either both be provided"):
        certify_layercake_fast(100, A1, B1, beta1, T, threshold=4.0, layer_u=[T])


def test_power_integral_cache_reuse_and_clear() -> None:
    clear_power_integral_cache()
    assert len(_POWER_TABLE_CACHE) == 0

    args = (
        400,
        Fraction(2000),
        Fraction(10),
        Fraction(95, 100),
        Fraction(1, 5),
    )
    r1 = certify_layercake_fast(*args, threshold=2.0, n_layers=16, n_subintervals=32, prec_bits=128, use_cache=True)
    assert len(_POWER_TABLE_CACHE) == 1
    r2 = certify_layercake_fast(*args, threshold=2.0, n_layers=16, n_subintervals=32, prec_bits=128, use_cache=True)
    assert r1.M_k_lower_bound == r2.M_k_lower_bound
    assert r1.M_k_lower_bound_str == r2.M_k_lower_bound_str

    clear_power_integral_cache()
    assert len(_POWER_TABLE_CACHE) == 0


def test_benchmark_and_serialization() -> None:
    bench = benchmark_layercake_backends(
        k=15707,
        threshold=8.0,
        n_layers=32,
        n_subintervals=64,
        prec_bits=128,
        backend="auto",
    )
    assert isinstance(bench, LayerCakeBenchmarkResult)
    assert bench.k == 15707
    assert bench.abs_diff < 1e-11
    assert bench.speedup > 0.0
    assert bench.fast_elapsed_seconds > 0.0
    assert bench.baseline_elapsed_seconds > 0.0

    bench_dict = bench.to_dict()
    assert json.loads(json.dumps(bench_dict))["k"] == 15707
    bench_md = bench.render_markdown()
    assert "Layer-Cake Backend Benchmark" in bench_md
    assert bench.fast_backend in bench_md

    cert = certify_layercake_fast(
        15707,
        DEFAULT_K15707_PARAMS["A1"],
        DEFAULT_K15707_PARAMS["B1"],
        DEFAULT_K15707_PARAMS["beta1"],
        DEFAULT_K15707_PARAMS["T"],
        threshold=8.0,
        n_layers=32,
        n_subintervals=64,
        prec_bits=128,
    )
    assert isinstance(cert, FastIntervalCertResult)
    cert_dict = cert.to_dict()
    assert json.loads(json.dumps(cert_dict))["backend_used"] == cert.backend_used
    cert_md = cert.render_markdown()
    assert "Fast Layer-Cake Interval Certificate" in cert_md
    assert cert.backend_used in cert_md
    assert "M_15707(F)" in cert_md
