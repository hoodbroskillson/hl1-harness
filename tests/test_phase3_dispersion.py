"""Tests for Phase 3 Workstream 2: dispersion_axioms and bilinear_oracle."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hl1_harness.bilinear_oracle import (
    BilinearOracleEvaluator,
    BilinearOracleResult,
    WeightSpec,
    make_chen_switching_weight,
    make_selberg_weight,
    make_vaughan_type_ii_weight,
)
from hl1_harness.dispersion_axioms import (
    DISPERSION_REGIMES,
    DispersionCheckResult,
    DispersionChecker,
    DispersionClaim,
)


# ---------------------------------------------------------------------------
# Dispersion axioms & Z3 optimization tests
# ---------------------------------------------------------------------------


class TestDispersionAxioms:
    def setup_method(self) -> None:
        self.checker = DispersionChecker()

    def test_all_four_regimes_registered(self) -> None:
        expected = {
            "BFI_bilinear",
            "Zhang_smooth_dispersion",
            "Polymath8a_TypeI_II_III",
            "Maynard_trilinear_AP",
        }
        assert expected.issubset(set(DISPERSION_REGIMES.keys()))

    def test_bfi_bilinear_well_factorable_optimum(self) -> None:
        claim = DispersionClaim(name="bfi_default", regime="BFI_bilinear")
        res = self.checker.check(claim)

        assert isinstance(res, DispersionCheckResult)
        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(4.0 / 7.0, rel=1e-9)
        assert res.witness is not None
        assert res.witness["theta"] == pytest.approx(4.0 / 7.0, rel=1e-9)
        assert res.witness["delta"] == pytest.approx(1.0 / 14.0, rel=1e-9)
        assert res.witness["alpha"] == pytest.approx(2.0 / 7.0, rel=1e-9)
        assert res.witness["beta"] == pytest.approx(5.0 / 7.0, rel=1e-9)
        assert "[axiom] 3*theta + alpha <= 2" in res.binding_constraints
        assert "[axiom] 4*theta - alpha <= 2" in res.binding_constraints

    def test_bfi_bilinear_fixed_residue_class(self) -> None:
        claim = DispersionClaim(
            name="bfi_fixed_residue",
            regime="BFI_bilinear",
            constraints=["delta <= 1/16"],
        )
        res = self.checker.check(claim)

        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(0.5 + 1.0 / 16.0, rel=1e-9)
        assert "[claim] delta <= 1/16" in res.binding_constraints

    def test_bfi_bilinear_infeasible_unsat_core(self) -> None:
        claim = DispersionClaim(
            name="bfi_too_strong",
            regime="BFI_bilinear",
            constraints=["theta > 4/7"],
        )
        res = self.checker.check(claim)

        assert res.feasible is False
        assert res.optimal_theta is None
        assert res.witness is None
        assert res.binding_constraints == []
        joined = " ".join(res.diagnostics)
        assert "UNSAT core" in joined
        assert "[claim] theta > 4/7" in joined
        assert "3*theta + alpha <= 2" in joined
        assert "4*theta - alpha <= 2" in joined

    def test_zhang_smooth_dispersion_optimum_and_unsat(self) -> None:
        claim = DispersionClaim(name="zhang_opt", regime="Zhang_smooth_dispersion")
        res = self.checker.check(claim)

        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(0.5 + 1.0 / 584.0, rel=1e-9)
        assert res.witness is not None
        assert res.witness["varpi"] == pytest.approx(1.0 / 1168.0, rel=1e-9)
        assert any("varpi <= 1/1168" in c for c in res.binding_constraints)

        bad = DispersionClaim(
            name="zhang_overclaim",
            regime="Zhang_smooth_dispersion",
            constraints=["varpi >= 1/1000"],
        )
        res_bad = self.checker.check(bad)
        assert res_bad.feasible is False
        joined = " ".join(res_bad.diagnostics)
        assert "UNSAT core" in joined
        assert "varpi >= 1/1000" in joined

    def test_polymath8a_optimum_and_unsat(self) -> None:
        claim = DispersionClaim(name="polymath8a_opt", regime="Polymath8a_TypeI_II_III")
        res = self.checker.check(claim)

        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(157.0 / 300.0, rel=1e-9)
        assert res.witness is not None
        assert res.witness["varpi"] == pytest.approx(7.0 / 600.0, rel=1e-9)
        assert res.witness["delta"] == pytest.approx(7.0 / 300.0, rel=1e-9)
        assert any("600*varpi <= 7" in c or "theta <= 157/300" in c for c in res.binding_constraints)

        bad = DispersionClaim(
            name="polymath8a_overclaim",
            regime="Polymath8a_TypeI_II_III",
            constraints=["theta >= 16/30"],
        )
        res_bad = self.checker.check(bad)
        assert res_bad.feasible is False
        assert any("UNSAT core" in d for d in res_bad.diagnostics)

    def test_maynard_trilinear_general_vs_well_factorable(self) -> None:
        gen_claim = DispersionClaim(
            name="maynard_general",
            regime="Maynard_trilinear_AP",
            constraints=["well_factorable == 0"],
        )
        res_gen = self.checker.check(gen_claim)
        assert res_gen.feasible is True
        assert res_gen.optimal_theta == pytest.approx(0.5 + 1.0 / 1168.0, rel=1e-9)

        wf_claim = DispersionClaim(
            name="maynard_well_factorable",
            regime="Maynard_trilinear_AP",
            constraints=["well_factorable == 1"],
        )
        res_wf = self.checker.check(wf_claim)
        assert res_wf.feasible is True
        assert res_wf.optimal_theta == pytest.approx(3.0 / 5.0, rel=1e-9)

        infeasible_gen = DispersionClaim(
            name="maynard_gen_too_high",
            regime="Maynard_trilinear_AP",
            constraints=["well_factorable == 0", "theta >= 0.51"],
        )
        res_bad = self.checker.check(infeasible_gen)
        assert res_bad.feasible is False
        assert any("UNSAT core" in d for d in res_bad.diagnostics)

    def test_strict_inequality_supremum_and_serialization(self) -> None:
        claim = DispersionClaim(
            name="bfi_strict",
            regime="BFI_bilinear",
            constraints=["theta < 5/9"],
        )
        res = self.checker.check(claim)
        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(5.0 / 9.0, rel=1e-6)

        payload = res.to_dict()
        roundtrip = json.loads(json.dumps(payload))
        assert roundtrip["claim_name"] == "bfi_strict"
        assert roundtrip["feasible"] is True
        assert roundtrip["optimal_theta"] == pytest.approx(5.0 / 9.0, rel=1e-6)

    def test_nonlinear_fallback_binary_search(self) -> None:
        claim = DispersionClaim(
            name="bfi_quadratic_cap",
            regime="BFI_bilinear",
            constraints=["theta * theta <= 3/10"],
        )
        res = self.checker.check(claim)
        assert res.feasible is True
        assert res.optimal_theta == pytest.approx(math.sqrt(0.3), rel=1e-5)

    def test_unknown_regime_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown dispersion regime"):
            self.checker.check(DispersionClaim(name="bad", regime="nonexistent_regime"))


# ---------------------------------------------------------------------------
# Bilinear oracle & custom sieve weight tests
# ---------------------------------------------------------------------------


class TestBilinearOracle:
    @classmethod
    def setup_class(cls) -> None:
        cls.evaluator = BilinearOracleEvaluator(max_n=25_000)

    def test_selberg_weight_matches_default_and_is_parity_blind(self) -> None:
        h_tuple = (0, 2)
        x = 20_000
        w_custom = make_selberg_weight(self.evaluator.oracle, h_tuple, x, level_R=7, power=1.0)
        w_default = self.evaluator.oracle.default_selberg_sieve_weight(h_tuple, x, level_R=7)
        assert np.allclose(w_custom, w_default)
        assert w_custom[0] == 0.0
        assert np.all(w_custom >= 0.0)

        spec = WeightSpec(
            kind="selberg",
            params={"level_R": 10, "power": 2.0},
            name="selberg_quadratic",
        )
        res = self.evaluator.evaluate(spec, h_tuple=h_tuple, x=x)
        assert isinstance(res, BilinearOracleResult)
        assert res.uses_prime_oracle is False
        assert res.uses_omega_on_shift is False
        assert res.switched_shift is None
        assert res.parity_blind is True
        assert abs(res.even_to_odd_ratio - 1.0) <= 0.25

    def test_vaughan_type_ii_divisor_structure_and_parity_response(self) -> None:
        h_tuple = (0, 2)
        x = 20_000
        U, V = 5, 5
        w = make_vaughan_type_ii_weight(self.evaluator.oracle, h_tuple, x, U=U, V=V)
        assert w[0] == 0.0
        assert np.all(w >= 0.0)

        # Primes have no factorization a*b with a > 5, b > 5 => weight must vanish on primes.
        for p in (7, 101, 1009, 10007):
            assert w[p] == 0.0

        # Semiprime 7 * 11 = 77 has a=7,b=11 and a=11,b=7 => (-log 11 - log 7)^2 = (log 77)^2.
        assert w[77] == pytest.approx(math.log(77.0) ** 2, rel=1e-12)

        spec = WeightSpec(
            kind="vaughan_type_ii",
            params={"U": U, "V": V},
            name="vaughan_bilinear_5_5",
        )
        res = self.evaluator.evaluate(spec, h_tuple=h_tuple, x=x)
        assert res.uses_prime_oracle is False
        assert res.uses_omega_on_shift is False
        assert res.switched_shift is None
        # Type II weight vanishes on primes n and lights up on semiprimes n=p*q, shifting even/odd > 1.
        assert res.even_to_odd_ratio > 1.25
        assert res.parity_blind is False

    def test_chen_switching_weight_omega_metadata_and_parity_sensitivity(self) -> None:
        h_tuple = (0, 2)
        x = 20_000
        z_small = 7
        w = make_chen_switching_weight(
            self.evaluator.oracle, h_tuple, x, z_small=z_small, p2_weight=0.25
        )
        assert w[0] == 0.0
        assert np.all(w >= 0.0)

        # Must vanish wherever n + 2 has Omega > 2 or spf < z_small.
        spf_shifted = self.evaluator.oracle.spf[3 : x + 3]
        omega_shifted = self.evaluator.oracle.omega[3 : x + 3]
        disallowed = (spf_shifted < z_small) | (omega_shifted > 2)
        assert np.all(w[1 : x + 1][disallowed] == 0.0)

        spec = WeightSpec(
            kind="chen_switching",
            params={"z_small": z_small, "p2_weight": 0.25},
            name="chen_p2_switch",
        )
        res = self.evaluator.evaluate(spec, h_tuple=h_tuple, x=x)
        assert res.uses_prime_oracle is False
        assert res.uses_omega_on_shift is True
        assert res.switched_shift == 2
        assert res.parity_blind is False
        assert res.even_to_odd_ratio < 0.75
        assert any("OMEGA-ON-SHIFT" in d for d in res.diagnostics)

        payload = res.to_dict()
        roundtrip = json.loads(json.dumps(payload))
        assert roundtrip["uses_omega_on_shift"] is True
        assert roundtrip["switched_shift"] == 2
        assert roundtrip["weight_kind"] == "chen_switching"

    def test_invalid_weight_spec_and_params_raise(self) -> None:
        with pytest.raises(ValueError, match="Unknown weight kind"):
            WeightSpec(kind="invalid_kind")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="power must be positive"):
            make_selberg_weight(self.evaluator.oracle, (0, 2), 1000, level_R=5, power=0.0)

        with pytest.raises(ValueError, match="Empty Type II range"):
            make_vaughan_type_ii_weight(self.evaluator.oracle, (0, 2), 100, U=50, V=50)
