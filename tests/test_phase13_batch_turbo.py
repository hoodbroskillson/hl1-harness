"""Tests for Phase 13 Ultra Instinct Speedup: BatchSieveProxy & FastRealFFTCircleLab."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from hl1_harness.batch_vectorized_engine import (
    BatchEvolutionResult,
    BatchSieveProxy,
    FastRealFFTCircleLab,
    RFFTBenchmarkResult,
    benchmark_rfft_vs_fft,
)
from hl1_harness.circle_method import CircleMethodConfig, CircleMethodLab
from hl1_harness.functional_sieve_evolver import (
    FunctionalSieveProgram,
    compute_layers_and_thetas_program,
)


# ---------------------------------------------------------------------------
# 1. BatchSieveProxy Exactness & Speedup Tests
# ---------------------------------------------------------------------------


def test_score_batch_matches_scalar_reference_to_machine_precision() -> None:
    """BatchSieveProxy.score_batch matches compute_layers_and_thetas_program to < 1e-10."""
    proxy = BatchSieveProxy()
    rng = np.random.default_rng(12345)

    # Diverse mix: B=0 edge case, large A pole, small A, varying beta and T.
    fixed_cases = np.array(
        [
            [25.0, 0.0, 1.0, 0.25],
            [120.0, 2.5, 1.3, 0.18],
            [5.0, 0.5, 0.7, 0.45],
            [250.0, 8.0, 1.8, 0.12],
        ],
        dtype=np.float64,
    )
    random_cases = np.column_stack(
        [
            np.exp(rng.uniform(np.log(1.5), np.log(200.0), size=16)),
            rng.uniform(0.0, 10.0, size=16),
            rng.uniform(0.4, 2.2, size=16),
            rng.uniform(0.05, 0.65, size=16),
        ]
    )
    params = np.vstack((fixed_cases, random_cases))

    for k in (5, 50):
        batch_scores = proxy.score_batch(k, params, n_layers=32, n_quad=12)
        scalar_scores = np.array(
            [
                compute_layers_and_thetas_program(
                    FunctionalSieveProgram.from_single_pole(
                        A=float(row[0]),
                        B=float(row[1]),
                        beta=float(row[2]),
                        T=float(row[3]),
                    ),
                    k,
                    n_layers=32,
                    quad_nodes=12,
                )[0]
                for row in params
            ],
            dtype=np.float64,
        )

        max_diff = float(np.max(np.abs(batch_scores - scalar_scores)))
        assert max_diff < 1e-10, f"k={k}: max abs diff {max_diff:.3e} >= 1e-10"
        assert float(np.max(batch_scores)) > 0.0


def test_score_batch_handles_invalid_and_empty_inputs() -> None:
    """Invalid rows return 0.0 cleanly without NaN/Inf; empty batch returns empty array."""
    proxy = BatchSieveProxy()
    assert proxy.score_batch(10, np.empty((0, 4))).shape == (0,)

    mixed = np.array(
        [
            [30.0, 1.0, 1.0, 0.25],   # valid
            [-5.0, 1.0, 1.0, 0.25],   # invalid A <= 0
            [30.0, -1.0, 1.0, 0.25],  # invalid B < 0
            [30.0, 1.0, 0.0, 0.25],   # invalid beta <= 0
            [30.0, 1.0, 1.0, 1.05],   # invalid T >= 1
            [np.nan, 1.0, 1.0, 0.25], # NaN
        ],
        dtype=np.float64,
    )
    scores = proxy.score_batch(10, mixed, n_layers=24, n_quad=10)
    assert np.all(np.isfinite(scores))
    assert scores[0] > 0.0
    assert np.all(scores[1:] == 0.0)


def test_score_batch_demonstrates_measurable_speedup_over_scalar() -> None:
    """Vectorized batch evaluation is measurably faster than scalar loop over P=32 candidates."""
    proxy = BatchSieveProxy()
    rng = np.random.default_rng(7)
    P = 32
    params = np.column_stack(
        [
            np.exp(rng.uniform(np.log(5.0), np.log(150.0), size=P)),
            rng.uniform(0.0, 5.0, size=P),
            rng.uniform(0.6, 1.8, size=P),
            rng.uniform(0.08, 0.45, size=P),
        ]
    )

    # Warm-up
    _ = proxy.score_batch(20, params[:4], n_layers=32, n_quad=12)

    t0 = time.perf_counter()
    batch_scores = proxy.score_batch(20, params, n_layers=32, n_quad=12)
    t_batch = time.perf_counter() - t0

    t1 = time.perf_counter()
    scalar_scores = proxy.score_scalar_reference(20, params, n_layers=32, n_quad=12)
    t_scalar = time.perf_counter() - t1

    assert float(np.max(np.abs(batch_scores - scalar_scores))) < 1e-10
    speedup = t_scalar / max(t_batch, 1e-9)
    assert speedup > 1.5, f"Expected batch speedup > 1.5x, got {speedup:.2f}x"


# ---------------------------------------------------------------------------
# 2. Deterministic Batch Evolution Tests
# ---------------------------------------------------------------------------


def test_evolve_batch_deterministic_improves_and_renders() -> None:
    """evolve_batch is deterministic with seed=42, improves fitness, and renders JSON/Markdown."""
    proxy = BatchSieveProxy()
    res1 = proxy.evolve_batch(k=10, generations=10, pop_size=32, seed=42, n_layers=32, n_quad=12)
    res2 = proxy.evolve_batch(k=10, generations=10, pop_size=32, seed=42, n_layers=32, n_quad=12)

    assert isinstance(res1, BatchEvolutionResult)
    assert res1.best_score == pytest.approx(res2.best_score, rel=0.0, abs=0.0)
    assert res1.best_params == res2.best_params
    assert res1.best_score >= res1.initial_best_score
    assert res1.best_score > 0.0
    assert res1.evals_per_sec > 0.0
    assert res1.speedup_vs_scalar > 1.0
    assert len(res1.history) == 11

    # Verify best_params matches scalar certifier proxy to < 1e-10.
    bp = res1.best_params
    prog = FunctionalSieveProgram.from_single_pole(
        A=bp["A"], B=bp["B"], beta=bp["beta"], T=bp["T"]
    )
    scalar_best, _, _ = compute_layers_and_thetas_program(prog, 10, n_layers=32, quad_nodes=12)
    assert abs(res1.best_score - scalar_best) < 1e-10

    # Valid JSON and Markdown serialization.
    payload = res1.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["k"] == 10
    assert decoded["seed"] == 42
    assert "best_params" in decoded

    md = res1.render_markdown()
    assert "Batch-Vectorized Sieve Evolution" in md
    assert "Speedup vs scalar loop" in md
    assert "`A`" in md


# ---------------------------------------------------------------------------
# 3. FastRealFFTCircleLab Exactness, Parity Auditing & Benchmark Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x,shift_h", [(2048, 2), (4096, 6)])
def test_fast_rfft_circle_lab_matches_reference_across_all_models(x: int, shift_h: int) -> None:
    """FastRealFFTCircleLab matches CircleMethodLab to < 1e-9 on Lambda, 1+lambda, 1-lambda, chi."""
    cfg = CircleMethodConfig(x=x, shift_h=shift_h, major_Q=10, major_delta=2.0)
    ref_lab = CircleMethodLab(cfg)
    fast_lab = FastRealFFTCircleLab(cfg)

    assert fast_lab.fft_size == ref_lab.fft_size
    assert fast_lab.rfft_bins == ref_lab.fft_size // 2 + 1
    assert abs(fast_lab.major_fraction - float(np.mean(ref_lab.major_mask))) < 1e-15

    # Verify custom 1 + lambda and 1 - lambda raw sequences too (unnormalized).
    plus_lam = 1.0 + ref_lab.liouville.astype(np.float64)
    minus_lam = 1.0 - ref_lab.liouville.astype(np.float64)

    ref_cmp = ref_lab.run_adversarial_comparison(custom_weights=plus_lam, custom_name="raw_1_plus_lambda")
    fast_cmp = fast_lab.run_adversarial_comparison(custom_weights=plus_lam, custom_name="raw_1_plus_lambda")

    model_pairs = [
        ("von_mangoldt", ref_cmp.von_mangoldt, fast_cmp.von_mangoldt),
        ("parity_even", ref_cmp.parity_even, fast_cmp.parity_even),
        ("parity_odd", ref_cmp.parity_odd, fast_cmp.parity_odd),
        ("pretentious_chi", ref_cmp.pretentious_chi, fast_cmp.pretentious_chi),
        ("raw_1_plus_lambda", ref_cmp.custom, fast_cmp.custom),
        (
            "raw_1_minus_lambda",
            ref_lab.analyze_sequence(minus_lam, model_name="raw_1_minus_lambda"),
            fast_lab.analyze_sequence(minus_lam, model_name="raw_1_minus_lambda"),
        ),
    ]

    for name, r_res, f_res in model_pairs:
        assert r_res is not None and f_res is not None
        assert abs(r_res.exact_correlation - f_res.exact_correlation) < 1e-12, name
        assert abs(r_res.parseval_total - f_res.parseval_total) < 1e-9, name
        assert abs(r_res.major_arc_integral - f_res.major_arc_integral) < 1e-9, name
        assert abs(r_res.minor_arc_signed - f_res.minor_arc_signed) < 1e-9, name
        assert abs(r_res.minor_arc_l2_wall - f_res.minor_arc_l2_wall) < 1e-9, name
        assert abs(r_res.phase_cancellation_ratio - f_res.phase_cancellation_ratio) < 1e-12, name
        assert abs(r_res.major_to_hl1_ratio - f_res.major_to_hl1_ratio) < 1e-12, name
        # Discrete Parseval identity holds to < 1e-9.
        assert abs(f_res.parseval_total - f_res.exact_correlation) < 1e-9, name

    # Parity-honesty auditing diagnostics preserved.
    assert len(fast_cmp.diagnostics) == len(ref_cmp.diagnostics)
    assert any("PARITY BARRIER" in d for d in fast_cmp.diagnostics)
    assert any("L^2 PARSEVAL WALL" in d for d in fast_cmp.diagnostics)
    assert abs(fast_cmp.parseval_barrier_ratio - ref_cmp.parseval_barrier_ratio) < 1e-12


def test_benchmark_rfft_vs_fft_output_and_rendering() -> None:
    """benchmark_rfft_vs_fft returns exact match, half memory ratio, and valid JSON/Markdown."""
    res = FastRealFFTCircleLab.benchmark_rfft_vs_fft(x=4096, shift_h=2, repeats=3)
    assert isinstance(res, RFFTBenchmarkResult)
    assert res.exact_match is True
    assert res.max_abs_diff_parseval < 1e-9
    assert res.max_abs_diff_major < 1e-9
    assert res.max_abs_diff_minor_signed < 1e-9
    assert res.max_abs_diff_minor_l2 < 1e-9
    assert res.memory_ratio == pytest.approx((res.fft_size // 2 + 1) / res.fft_size)
    assert res.memory_ratio < 0.51
    assert res.fft_time_ms > 0.0
    assert res.rfft_time_ms > 0.0
    assert res.speedup > 0.0

    # Module-level function agrees.
    res_fn = benchmark_rfft_vs_fft(x=2048, shift_h=2, repeats=2)
    assert res_fn.exact_match is True

    # JSON & Markdown rendering.
    encoded = json.dumps(res.to_dict())
    decoded = json.loads(encoded)
    assert decoded["exact_match"] is True
    assert set(decoded["model_diffs"].keys()) == {
        "von_mangoldt",
        "parity_even",
        "parity_odd",
        "pretentious_chi",
    }

    md = res.render_markdown()
    assert "Real-FFT (`scipy.fft.rfft`) vs Full-FFT" in md
    assert "PASS" in md
    assert "`von_mangoldt`" in md
