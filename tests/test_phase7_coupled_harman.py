"""Tests for Phase 7 Workstream 3: Coupled Z3-Dispersion -> Harman/Chen P_2 Optimizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.coupled_harman import (
    CertifiedTypeIIWindow,
    ChenP2Optimizer,
    DispersionToHarmanBridge,
)
from hl1_harness.harman_sieve import HarmanSieveEvaluator


class TestDispersionToHarmanBridge:
    """Verify exact Z3-certified universal Type II windows across dispersion regimes."""

    def test_bfi_exact_window_at_theta_052(self) -> None:
        bridge = DispersionToHarmanBridge()
        win = bridge.certify_window("BFI_bilinear", 0.52)

        assert isinstance(win, CertifiedTypeIIWindow)
        assert win.feasible is True
        assert win.z3_verified_endpoints is True
        # 4*0.52 - 2 = 0.08, 2 - 3*0.52 = 0.44, width = 0.36
        assert win.type_ii_min == pytest.approx(0.08, abs=1e-9)
        assert win.type_ii_max == pytest.approx(0.44, abs=1e-9)
        assert win.width == pytest.approx(0.36, abs=1e-9)

        as_dict = win.to_dict()
        assert as_dict["regime"] == "BFI_bilinear"
        assert as_dict["z3_verified_endpoints"] is True

    def test_bfi_collapses_to_width_zero_at_theta_4_7(self) -> None:
        bridge = DispersionToHarmanBridge()
        win = bridge.certify_window("BFI_bilinear", 4.0 / 7.0)

        assert win.feasible is True
        assert win.z3_verified_endpoints is True
        assert win.type_ii_min == pytest.approx(2.0 / 7.0, abs=1e-7)
        assert win.type_ii_max == pytest.approx(2.0 / 7.0, abs=1e-7)
        assert win.width == pytest.approx(0.0, abs=1e-9)

    def test_bfi_infeasible_above_4_7(self) -> None:
        bridge = DispersionToHarmanBridge()
        win = bridge.certify_window("BFI_bilinear", 0.60)

        assert win.feasible is False
        assert win.z3_verified_endpoints is False
        assert win.width == 0.0

    def test_zhang_polymath8a_and_maynard_windows(self) -> None:
        bridge = DispersionToHarmanBridge()

        zhang = bridge.certify_window("Zhang_smooth_dispersion", 293.0 / 584.0)
        assert zhang.feasible is True
        assert zhang.z3_verified_endpoints is True
        assert zhang.type_ii_min == pytest.approx(3.0 / 8.0 + 8.0 / 1168.0, abs=1e-7)
        assert zhang.type_ii_max == pytest.approx(0.5 - 2.0 / 1168.0, abs=1e-7)
        assert zhang.width > 0.10

        poly = bridge.certify_window("Polymath8a_TypeI_II_III", 157.0 / 300.0)
        assert poly.feasible is True
        assert poly.z3_verified_endpoints is True
        assert poly.type_ii_min == pytest.approx(82.0 / 300.0, abs=1e-7)
        assert poly.type_ii_max == pytest.approx(136.0 / 300.0, abs=1e-7)
        assert poly.width == pytest.approx(54.0 / 300.0, abs=1e-7)

        maynard = bridge.certify_window("Maynard_trilinear_AP", 0.60)
        assert maynard.feasible is True
        assert maynard.z3_verified_endpoints is True
        assert maynard.type_ii_min == pytest.approx(0.0, abs=1e-7)
        assert maynard.type_ii_max == pytest.approx(0.40, abs=1e-7)
        assert maynard.width == pytest.approx(0.40, abs=1e-7)

    def test_sweep_theta_produces_verified_windows(self) -> None:
        bridge = DispersionToHarmanBridge()
        sweep = bridge.sweep_theta("BFI_bilinear")
        assert len(sweep) >= 5
        assert all(w.feasible and w.z3_verified_endpoints for w in sweep)
        # Width should decrease monotonically as theta increases in BFI.
        widths = [w.width for w in sweep]
        for a, b in zip(widths, widths[1:]):
            assert a >= b - 1e-9


class TestChenP2Optimizer:
    """Verify coupled Chen P_2 constant, delta_max, and Twin Primes Buchstab deficit optimization."""

    def test_chen_p2_lower_bounds_strictly_positive_and_legal(self) -> None:
        evaluator = HarmanSieveEvaluator()
        baseline_lb = evaluator.evaluate(evaluator.chen_baseline_spec()).net_lower_bound
        optimizer = ChenP2Optimizer(evaluator=evaluator, seed=42)

        for regime in ("unconditional_BV", "BFI_bilinear", "Maynard_trilinear_AP"):
            res = optimizer.maximize_chen_p2_constant(regime, generations=4, population_size=6)
            re_eval = evaluator.evaluate(res.best_spec)
            assert re_eval.legal is True
            assert res.best_evaluation.legal is True
            assert res.best_net_lower_bound > 0.0
            assert res.best_net_lower_bound >= baseline_lb - 1e-6

        bfi_res = optimizer.maximize_chen_p2_constant("BFI_bilinear", generations=4, population_size=6)
        maynard_res = optimizer.maximize_chen_p2_constant(
            "Maynard_trilinear_AP", generations=4, population_size=6
        )
        assert bfi_res.best_net_lower_bound > baseline_lb
        assert maynard_res.best_net_lower_bound > baseline_lb

    def test_p2_delta_max_exceeds_010_and_improves_under_dispersion(self) -> None:
        evaluator = HarmanSieveEvaluator()
        optimizer = ChenP2Optimizer(evaluator=evaluator, seed=42)

        bv = optimizer.maximize_p2_delta_max("unconditional_BV")
        bfi = optimizer.maximize_p2_delta_max("BFI_bilinear")
        maynard = optimizer.maximize_p2_delta_max("Maynard_trilinear_AP")

        for res in (bv, bfi, maynard):
            re_eval = evaluator.evaluate(res.best_spec)
            assert re_eval.legal is True
            assert re_eval.net_lower_bound > 0.0
            assert res.delta_max > 0.10
            assert res.delta_max < 1.0 / 3.0

        assert bfi.delta_max > bv.delta_max
        assert maynard.delta_max > bfi.delta_max

    def test_twin_primes_deficit_shrinks_while_respecting_parity_barrier(self) -> None:
        evaluator = HarmanSieveEvaluator()
        naive_deficit = evaluator.evaluate(evaluator.twin_primes_naive_spec()).deficit_to_zero
        assert naive_deficit == pytest.approx(3.6244668, abs=1e-4)

        optimizer = ChenP2Optimizer(evaluator=evaluator, seed=42)
        bv = optimizer.minimize_twin_primes_deficit("unconditional_BV", generations=4, population_size=6)
        bfi = optimizer.minimize_twin_primes_deficit("BFI_bilinear", generations=4, population_size=6)
        maynard = optimizer.minimize_twin_primes_deficit(
            "Maynard_trilinear_AP", generations=4, population_size=6
        )

        for res in (bv, bfi, maynard):
            re_eval = evaluator.evaluate(res.best_spec)
            assert re_eval.legal is True
            # Parity barrier: every legal Twin Primes decomposition keeps deficit > 0.
            assert res.best_deficit_to_zero > 0.0
            assert res.best_net_lower_bound < 0.0
            assert res.best_deficit_to_zero < naive_deficit

        # Beyond-BV dispersion regimes strictly shrink the Twin Primes deficit vs BV.
        assert bfi.best_deficit_to_zero < bv.best_deficit_to_zero
        assert maynard.best_deficit_to_zero < bfi.best_deficit_to_zero

    def test_full_regime_sweep_writes_report_and_serializes(self, tmp_path: Path) -> None:
        out_md = tmp_path / "coupled_chen_report.md"
        optimizer = ChenP2Optimizer(seed=42)
        report = optimizer.run_full_regime_sweep(
            output_markdown_path=out_md,
            generations=4,
            population_size=6,
        )

        assert out_md.exists()
        text = out_md.read_text(encoding="utf-8")
        assert "Cross-Regime Optimization Summary" in text
        assert "BFI_bilinear" in text
        assert "Maynard_trilinear_AP" in text
        assert "Zhang_smooth_dispersion" in text
        assert "Polymath8a_TypeI_II_III" in text

        payload = report.to_dict()
        assert len(payload["summaries"]) == 5
        for regime, summary in payload["summaries"].items():
            assert summary["chen_p2_constant"]["best_evaluation"]["legal"] is True
            assert summary["chen_p2_delta_max"]["best_evaluation"]["legal"] is True
            assert summary["twin_primes_deficit"]["best_evaluation"]["legal"] is True
            assert summary["twin_primes_deficit"]["best_deficit_to_zero"] > 0.0
