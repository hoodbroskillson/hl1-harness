"""Phase 8 Workstream 4 unit tests: Goldbach Exceptional Set Z3 Checker & FFT Circle-Method Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from hl1_harness.goldbach_exceptional import (
    GOLDBACH_REGIMES,
    GoldbachCheckResult,
    GoldbachCircleLab,
    GoldbachClaim,
    GoldbachExponentChecker,
    GoldbachLabConfig,
    generate_goldbach_report,
    goldbach_singular_series,
    goldbach_singular_series_array,
)
from hl1_harness.singular_series import singular_series


# ---------------------------------------------------------------------------
# Z3 GoldbachExponentChecker tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("regime", "expected_delta"),
    [
        ("Montgomery_Vaughan_1975", 0.99),
        ("Li_2000", 0.914),
        ("Lu_2010", 0.879),
        ("Pintz_2018_2023", 0.72),
        ("Density_Hypothesis", 0.50),
        ("GRH", 0.0),
    ],
)
def test_goldbach_checker_all_regimes(regime: str, expected_delta: float) -> None:
    checker = GoldbachExponentChecker()
    claim = GoldbachClaim(name=f"test_{regime}", regime=regime)
    res = checker.check(claim)

    assert isinstance(res, GoldbachCheckResult)
    assert res.feasible is True
    assert res.optimal_delta is not None
    assert math.isclose(res.optimal_delta, expected_delta, abs_tol=1e-9)
    assert res.witness is not None
    assert len(res.binding_constraints) > 0
    assert res.unsat_core == []

    # Verify JSON-serializable .to_dict()
    as_dict = res.to_dict()
    assert as_dict["regime"] == regime
    assert math.isclose(as_dict["optimal_delta"], expected_delta, abs_tol=1e-9)
    json.dumps(as_dict)


def test_goldbach_checker_compare_all_regimes_monotone() -> None:
    checker = GoldbachExponentChecker()
    results = checker.compare_all_regimes()
    assert set(results.keys()) == set(GOLDBACH_REGIMES.keys())

    ordered = [
        "Montgomery_Vaughan_1975",
        "Li_2000",
        "Lu_2010",
        "Pintz_2018_2023",
        "Density_Hypothesis",
        "GRH",
    ]
    deltas = [results[r].optimal_delta for r in ordered]
    assert all(d is not None for d in deltas)
    for earlier, later in zip(deltas, deltas[1:]):
        assert earlier > later  # type: ignore[operator]


def test_goldbach_checker_pintz_sensitivity_and_unsat_core() -> None:
    checker = GoldbachExponentChecker()

    # Disabling Deuring-Heilbronn repulsion degrades Pintz's Delta* from 0.72 to 0.80.
    no_dh = checker.check(
        GoldbachClaim(
            name="pintz_no_dh",
            regime="Pintz_2018_2023",
            constraints=["dh_repulsion == 0"],
        )
    )
    assert no_dh.feasible is True
    assert no_dh.optimal_delta is not None
    assert math.isclose(no_dh.optimal_delta, 0.80, abs_tol=1e-9)

    # Weakening zero-density from A = 12/5 to A >= 3 degrades Delta* from 0.72 to 0.87.
    weak_zd = checker.check(
        GoldbachClaim(
            name="pintz_weak_zd",
            regime="Pintz_2018_2023",
            constraints=["A >= 3"],
        )
    )
    assert weak_zd.feasible is True
    assert weak_zd.optimal_delta is not None
    assert math.isclose(weak_zd.optimal_delta, 0.87, abs_tol=1e-9)

    # Claiming Delta <= 0.70 under Pintz axioms is UNSAT with an informative core.
    impossible = checker.check(
        GoldbachClaim(
            name="pintz_impossible",
            regime="Pintz_2018_2023",
            constraints=["Delta <= 7/10"],
        )
    )
    assert impossible.feasible is False
    assert impossible.optimal_delta is None
    assert impossible.witness is None
    assert len(impossible.unsat_core) >= 2
    assert any("[claim] Delta <= 7/10" in c for c in impossible.unsat_core)


def test_goldbach_checker_unknown_regime_raises() -> None:
    checker = GoldbachExponentChecker()
    with pytest.raises(ValueError, match="Unknown Goldbach regime"):
        checker.check(GoldbachClaim(name="bad", regime="NonExistent_2099"))


# ---------------------------------------------------------------------------
# Hardy-Littlewood Goldbach singular series tests
# ---------------------------------------------------------------------------


def test_goldbach_singular_series_matches_hl1_singular_series() -> None:
    assert goldbach_singular_series(0) == 0.0
    assert goldbach_singular_series(-4) == 0.0
    assert goldbach_singular_series(15) == 0.0

    c2_doubled = singular_series([0, 2])
    even_targets, s_arr = goldbach_singular_series_array(210, c2_doubled=c2_doubled)

    for two_n in [4, 6, 10, 14, 30, 100, 210]:
        s_direct = goldbach_singular_series(two_n, c2_doubled=c2_doubled)
        s_hl1 = singular_series([0, two_n])
        assert math.isclose(s_direct, s_hl1, rel_tol=1e-6)

        idx = (two_n - 4) // 2
        assert int(even_targets[idx]) == two_n
        assert math.isclose(float(s_arr[idx]), s_direct, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Zero-padded FFT Binary Goldbach Circle-Method Lab tests
# ---------------------------------------------------------------------------


def test_goldbach_fft_parseval_exact_and_arc_decomposition() -> None:
    lab = GoldbachCircleLab(GoldbachLabConfig(x=512, major_Q=8, major_delta=6.0))
    arrays = lab.compute_representation_arrays(lab.von_mangoldt)

    # Exact decomposition: R_total == R_major + R_minor everywhere.
    recon = arrays["r2_major"] + arrays["r2_minor"]
    assert float(np.max(np.abs(arrays["r2_total"] - recon))) < 1e-10

    # Exact Parseval match against direct convolution for EVERY even 2n in [4, 512].
    w = lab.von_mangoldt
    for idx, two_n in enumerate(arrays["even_targets"]):
        m = int(two_n)
        direct = float(np.dot(w[1:m], w[m - 1 : 0 : -1]))
        assert abs(float(arrays["r2_total"][idx]) - direct) < 1e-6


def test_goldbach_circle_lab_x16384_zero_exceptions_and_parity_illusion() -> None:
    lab = GoldbachCircleLab(GoldbachLabConfig(x=16_384, major_Q=12, major_delta=8.0))
    comp = lab.run_adversarial_comparison()

    # Exact Parseval identity (< 1e-6) across all four models.
    for model_res in [
        comp.von_mangoldt,
        comp.parity_even,
        comp.parity_odd,
        comp.pretentious_chi,
    ]:
        assert model_res.max_parseval_error < 1e-6
        assert model_res.mean_square_minor_error > 0.0

    # Zero empirical Goldbach exceptions for true primes up to X = 16,384!
    vm = comp.von_mangoldt
    assert vm.exceptional_count == 0
    assert vm.bulk_exceptional_count == 0
    assert 0.95 <= vm.total_to_hl_ratio <= 1.05
    assert 0.95 <= vm.major_to_hl_ratio <= 1.05
    assert vm.major_hl_correlation > 0.95

    # Parity-even Goldbach illusion: ZERO primes, yet matches Goldbach major-arc singular series!
    pe = comp.parity_even
    assert pe.nonzero_prime_support == 0
    assert 0.90 <= pe.major_to_hl_ratio <= 1.10
    assert pe.major_hl_correlation > 0.95
    assert 0.90 <= comp.parity_even_illusion_ratio <= 1.10

    # Pretentious Siegel-zero twist (mod 5) drops major/HL ratio to ~0.25 and creates exceptions.
    pret = comp.pretentious_chi
    assert 0.20 <= pret.major_to_hl_ratio <= 0.30
    assert pret.exceptional_count > 0

    # Verify JSON serialization of full comparison.
    json.dumps(comp.to_dict())


def test_goldbach_circle_lab_custom_weights_and_report_generation(tmp_path: Path) -> None:
    cfg = GoldbachLabConfig(x=1024, major_Q=8, major_delta=6.0)
    lab = GoldbachCircleLab(cfg)
    custom = np.ones(cfg.x, dtype=np.float64)
    comp = lab.run_adversarial_comparison(custom_weights=custom, custom_name="uniform_ones")
    assert comp.custom is not None
    assert comp.custom.model_name == "uniform_ones"
    assert comp.custom.max_parseval_error < 1e-6
    assert comp.custom.exceptional_count == 0

    report_file = tmp_path / "goldbach_report.md"
    text = generate_goldbach_report(report_file, config=cfg)
    assert report_file.exists()
    assert "Pintz_2018_2023" in text
    assert "PARITY-EVEN GOLDBACH ILLUSION" in text
    assert "ZERO EMPIRICAL EXCEPTIONS" in text
