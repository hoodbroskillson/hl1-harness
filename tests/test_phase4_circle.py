"""Phase 4 tests for the Hardy-Littlewood Circle Method Laboratory."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hl1_harness.circle_method import (
    ArcDecompositionResult,
    CircleMethodComparison,
    CircleMethodConfig,
    CircleMethodLab,
)
from hl1_harness.singular_series import singular_series


@pytest.fixture(scope="module")
def default_lab() -> CircleMethodLab:
    return CircleMethodLab(CircleMethodConfig(x=32_768, shift_h=2, major_Q=12, major_delta=2.0))


@pytest.fixture(scope="module")
def default_comparison(default_lab: CircleMethodLab) -> CircleMethodComparison:
    return default_lab.run_adversarial_comparison()


def test_parseval_identity_exact(default_comparison: CircleMethodComparison) -> None:
    """FFT Parseval integral must match exact correlation to < 1e-6 relative error for all models."""
    for res in (
        default_comparison.von_mangoldt,
        default_comparison.parity_even,
        default_comparison.parity_odd,
        default_comparison.pretentious_chi,
    ):
        assert res.exact_correlation > 0.0
        rel_err = abs(res.parseval_total - res.exact_correlation) / abs(res.exact_correlation)
        assert rel_err < 1e-6, f"{res.model_name}: rel_err={rel_err}"
        # Major + minor signed must also sum to parseval_total.
        sum_err = abs((res.major_arc_integral + res.minor_arc_signed) - res.parseval_total)
        assert sum_err < 1e-6 * abs(res.parseval_total)


def test_major_arcs_capture_hl1_main_term(default_comparison: CircleMethodComparison) -> None:
    """Major arcs should capture the HL1 main term 2 * C_2 * x within reasonable finite-x tolerance."""
    vm = default_comparison.von_mangoldt
    expected_s2 = singular_series([0, 2])
    assert math.isclose(vm.hl1_prediction, expected_s2 * vm.x, rel_tol=1e-9)
    # Finite-x (x=32768, Q=12, delta=2.0): major arcs capture the bulk of the HL1 main term.
    assert 0.65 <= vm.major_to_hl1_ratio <= 1.35, f"major_to_hl1_ratio={vm.major_to_hl1_ratio}"
    assert 0.0 < vm.major_fraction < 0.05


def test_minor_arc_l2_parseval_wall(default_comparison: CircleMethodComparison) -> None:
    """Unsigned minor-arc L^2 mass must strictly exceed HL1 prediction (the O(log x) Parseval wall)."""
    vm = default_comparison.von_mangoldt
    assert vm.minor_arc_l2_wall > vm.hl1_prediction
    assert default_comparison.parseval_barrier_ratio > 3.0
    assert math.isclose(
        default_comparison.parseval_barrier_ratio,
        vm.minor_arc_l2_wall / vm.hl1_prediction,
        rel_tol=1e-9,
    )


def test_phase_cancellation_essential(default_comparison: CircleMethodComparison) -> None:
    """Signed minor-arc integral must show strong cancellation (< 25% of unsigned L^2 wall)."""
    vm = default_comparison.von_mangoldt
    assert 0.0 <= vm.phase_cancellation_ratio < 0.25, (
        f"phase_cancellation_ratio={vm.phase_cancellation_ratio}"
    )


def test_parity_even_zero_primes_illuminates_parity_barrier(
    default_lab: CircleMethodLab,
    default_comparison: CircleMethodComparison,
) -> None:
    """Parity-even model (1 + lambda, ZERO primes) still exhibits positive correlation and major-arc signal."""
    # Verify parity_even truly has zero mass on primes.
    is_prime = np.zeros(default_lab.x + 1, dtype=bool)
    is_prime[2:] = default_lab.spf[2:] == np.arange(2, default_lab.x + 1)
    assert float(np.sum(default_lab.parity_even[is_prime])) == 0.0

    even = default_comparison.parity_even
    odd = default_comparison.parity_odd
    assert even.exact_correlation > 0.0
    assert even.major_arc_integral > 0.0
    assert odd.exact_correlation > 0.0
    assert odd.major_arc_integral > 0.0
    # Both parity-even (zero primes) and parity-odd recover comparable major-arc HL1 signals.
    assert 0.5 <= even.major_to_hl1_ratio <= 1.5
    assert 0.5 <= odd.major_to_hl1_ratio <= 1.5


def test_custom_weights_and_serialization(default_lab: CircleMethodLab) -> None:
    """Custom smoothed/mollified weights can be evaluated and results serialize cleanly to dict."""
    # Simple smooth bump weight on [1..x]
    n = np.arange(default_lab.x + 1, dtype=np.float64)
    smooth_w = np.sin(np.pi * n / default_lab.x) ** 2
    smooth_w[0] = 0.0

    comp = default_lab.run_adversarial_comparison(
        custom_weights=smooth_w,
        custom_name="sin2_smooth",
    )
    assert comp.custom is not None
    assert comp.custom.model_name == "sin2_smooth"
    rel_err = abs(comp.custom.parseval_total - comp.custom.exact_correlation) / abs(
        comp.custom.exact_correlation
    )
    assert rel_err < 1e-6

    payload = comp.to_dict()
    assert isinstance(payload, dict)
    assert payload["von_mangoldt"]["model_name"] == "von_mangoldt"
    assert payload["custom"]["model_name"] == "sin2_smooth"
    assert len(payload["diagnostics"]) >= 4


def test_inadmissible_odd_shift_zero_hl1() -> None:
    """Odd shift h=1 is inadmissible (S({0, 1}) = 0) and should still satisfy exact Parseval."""
    lab = CircleMethodLab(CircleMethodConfig(x=4_096, shift_h=1, major_Q=8, major_delta=2.0))
    res = lab.analyze_sequence(lab.von_mangoldt, model_name="von_mangoldt_h1")
    assert res.hl1_prediction == 0.0
    assert res.major_to_hl1_ratio == 0.0
    # Only (2, 3) and prime powers (2^a, 2^a+1) or (p^b, 2^c) contribute, still exact Parseval.
    assert abs(res.parseval_total - res.exact_correlation) < 1e-6 * max(1.0, abs(res.exact_correlation))


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        CircleMethodLab(CircleMethodConfig(x=2))
    with pytest.raises(ValueError):
        CircleMethodLab(CircleMethodConfig(x=100, shift_h=0))
    with pytest.raises(ValueError):
        CircleMethodLab(CircleMethodConfig(x=100, major_Q=0))
    with pytest.raises(ValueError):
        CircleMethodLab(CircleMethodConfig(x=100, major_delta=-1.0))
