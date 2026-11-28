"""Tests for Phase 5 Workstream 2: Symbolic Harman Tree, Mollifier & Bilinear Identity Evolver."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hl1_harness.circle_method import CircleMethodConfig
from hl1_harness.dispersion_axioms import DISPERSION_REGIMES
from hl1_harness.harman_sieve import HarmanSieveEvaluator
from hl1_harness.symbolic_search import (
    BilinearIdentitySearcher,
    HarmanEvolutionResult,
    HarmanTreeEvolver,
    IdentitySearchResult,
    MollifierEvolutionResult,
    MollifierEvolver,
    MollifierGenome,
)


# ---------------------------------------------------------------------------
# 1. HarmanTreeEvolver tests
# ---------------------------------------------------------------------------


def test_harman_tree_evolver_chen_p2_positive_and_legal() -> None:
    evaluator = HarmanSieveEvaluator()
    baseline = evaluator.evaluate(HarmanSieveEvaluator.chen_baseline_spec())

    evolver = HarmanTreeEvolver(evaluator=evaluator, seed=42)
    res = evolver.evolve(
        target="chen_P2",
        theta=0.5,
        type_ii_min=0.1,
        type_ii_max=1.0 / 3.0,
        generations=6,
        population_size=6,
    )

    assert isinstance(res, HarmanEvolutionResult)
    assert res.target == "chen_P2"
    assert res.generations == 6
    assert len(res.history) == 6
    assert res.best_evaluation.legal is True
    assert res.best_evaluation.violations == []
    assert res.best_net_lower_bound > 0.0
    assert res.best_deficit == 0.0
    # Evolved Chen tree should match or improve upon the classic baseline.
    assert res.best_net_lower_bound >= baseline.net_lower_bound - 1e-6

    # Re-evaluate independently to confirm strict legality.
    recheck = evaluator.evaluate(res.best_spec)
    assert recheck.legal is True
    assert math.isclose(recheck.net_lower_bound, res.best_net_lower_bound, rel_tol=1e-9)

    # JSON-serializable via to_dict().
    payload = res.to_dict()
    json.dumps(payload)


def test_harman_tree_evolver_twin_primes_parity_barrier_no_type_ii() -> None:
    evaluator = HarmanSieveEvaluator()
    naive = evaluator.evaluate(HarmanSieveEvaluator.twin_primes_naive_spec())

    evolver = HarmanTreeEvolver(evaluator=evaluator, seed=7)
    res = evolver.evolve(
        target="twin_primes",
        theta=0.5,
        type_ii_min=0.0,
        type_ii_max=0.0,
        generations=6,
        population_size=6,
    )

    assert res.target == "twin_primes"
    assert res.best_evaluation.legal is True
    assert res.best_evaluation.violations == []
    # Parity barrier: without Type II input, twin primes must have strictly positive deficit.
    assert res.best_deficit > 0.0
    assert res.best_net_lower_bound < 0.0
    # Optimizing sieve_alpha should be at least as good as the naive alpha=0.1 preset.
    assert res.best_deficit <= naive.deficit_to_zero + 1e-6


def test_harman_tree_evolver_twin_primes_with_legal_type_ii_shrinks_deficit() -> None:
    evaluator = HarmanSieveEvaluator()
    evolver_no_t2 = HarmanTreeEvolver(evaluator=evaluator, seed=11)
    res_no_t2 = evolver_no_t2.evolve(
        target="twin_primes",
        theta=0.5,
        type_ii_min=0.0,
        type_ii_max=0.0,
        generations=5,
        population_size=6,
    )

    evolver_t2 = HarmanTreeEvolver(evaluator=evaluator, seed=11)
    res_t2 = evolver_t2.evolve(
        target="twin_primes",
        theta=0.5,
        type_ii_min=0.20,
        type_ii_max=0.40,
        generations=6,
        population_size=6,
    )

    assert res_t2.best_evaluation.legal is True
    assert res_t2.best_evaluation.violations == []
    assert res_t2.best_deficit < res_no_t2.best_deficit
    kinds = {r.kind for r in res_t2.best_spec.regions}
    assert "type_ii" in kinds
    assert ("semiprime_loss" in kinds) or ("role_reversal_gain" in kinds)


def test_harman_tree_evolver_invalid_target_raises() -> None:
    evolver = HarmanTreeEvolver()
    with pytest.raises(ValueError, match="Invalid target"):
        evolver.evolve(target="goldbach_invalid")


# ---------------------------------------------------------------------------
# 2. MollifierEvolver tests
# ---------------------------------------------------------------------------


def test_mollifier_formula_and_mass_preservation() -> None:
    cfg = CircleMethodConfig(x=2048, shift_h=2, major_Q=6)
    evolver = MollifierEvolver(cfg, seed=123, poly_degree=2, max_cutoff_D=32)

    genome = MollifierGenome(cutoff_D=10, coeffs=(0.5, 1.0, -0.25))
    m = evolver.compute_mollifier(genome)

    # Verify exact closed-form m(n) = sum_{d | n, d <= D} mu(d) * P(1 - log(d) / log(D))
    # for n = 1, 2, 6, 12, 17.
    log_D = math.log(10)
    mu_exact = {1: 1, 2: -1, 3: -1, 4: 0, 5: -1, 6: 1, 7: -1, 8: 0, 9: 0, 10: 1}

    def poly(u: float) -> float:
        return 0.5 + 1.0 * u - 0.25 * (u * u)

    for n in (1, 2, 6, 12, 17):
        expected = sum(
            mu_exact[d] * poly(1.0 - math.log(d) / log_D)
            for d in range(1, 11)
            if n % d == 0
        )
        assert math.isclose(float(m[n]), expected, rel_tol=1e-12, abs_tol=1e-12)

    # Verify mass preservation: sum w(n) == sum Lambda(n).
    w_norm, scale = evolver.apply_mollifier(evolver.lab.von_mangoldt, genome)
    assert scale != 0.0
    assert math.isclose(
        float(np.sum(w_norm)),
        float(np.sum(evolver.lab.von_mangoldt)),
        rel_tol=1e-9,
    )


def test_mollifier_evolver_runs_and_preserves_major_arc() -> None:
    cfg = CircleMethodConfig(x=4096, shift_h=2, major_Q=8)
    evolver = MollifierEvolver(cfg, seed=42, poly_degree=2, max_cutoff_D=48)
    res = evolver.evolve(generations=6, population_size=6)

    assert isinstance(res, MollifierEvolutionResult)
    assert res.x == 4096
    assert res.shift_h == 2
    assert res.generations == 6
    assert len(res.history) == 6
    assert res.baseline_parseval_ratio > 0.0
    assert res.best_parseval_ratio > 0.0
    # Must not collapse the major-arc main term.
    assert 0.5 <= res.best_arc_result.major_to_hl1_ratio <= 1.6
    # Parity-even model multiplied by the same mollifier retains positive major-arc ratio.
    assert res.parity_even_major_ratio > 0.25
    assert "parity_blind" in res.history[-1]

    # JSON-serializable via to_dict().
    json.dumps(res.to_dict())


# ---------------------------------------------------------------------------
# 3. BilinearIdentitySearcher tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("regime", "expected_theta"),
    [
        ("BFI_bilinear", 4.0 / 7.0),
        ("Zhang_smooth_dispersion", 293.0 / 584.0),
        ("Polymath8a_TypeI_II_III", 157.0 / 300.0),
        ("Maynard_trilinear_AP", 3.0 / 5.0),
    ],
)
def test_bilinear_identity_searcher_all_regimes(
    regime: str, expected_theta: float
) -> None:
    searcher = BilinearIdentitySearcher()
    # Include V = 5/7 so universal BFI coverage on [2/7, 2/7] can attain the exact BFI ceiling 4/7.
    u_vals = (2.0 / 7.0, 0.25, 0.35) if regime == "BFI_bilinear" else (0.15, 0.25, 0.35)
    v_vals = (5.0 / 7.0, 0.60) if regime == "BFI_bilinear" else (0.20, 0.35)
    res = searcher.search(
        regime=regime,
        K_values=(2, 3),
        U_values=u_vals,
        V_values=v_vals,
    )

    assert isinstance(res, IdentitySearchResult)
    assert res.regime == regime
    assert res.candidates_tested == 12
    assert res.feasible_count >= 1
    assert res.best_theta is not None
    assert res.best_theta == pytest.approx(expected_theta, abs=1e-4)
    assert res.best_claim is not None
    assert res.best_result is not None
    assert res.best_result.feasible is True
    assert len(res.all_feasible_frontier) >= 1
    # Frontier should be sorted by optimal_theta descending.
    thetas = [item["optimal_theta"] for item in res.all_feasible_frontier]
    assert thetas == sorted(thetas, reverse=True)

    # JSON-serializable via to_dict().
    json.dumps(res.to_dict())


def test_bilinear_identity_searcher_handles_infeasible_and_extra_constraints() -> None:
    searcher = BilinearIdentitySearcher()

    # Under universal BFI endpoint coverage, (0.25, 0.60) -> [0.25, 0.40] is feasible (theta <= 8/15 = 0.5333),
    # while (0.25, 0.25) -> [0.25, 0.75] forces 3*theta + 0.75 <= 2 (theta <= 5/12 < 1/2 -> UNSAT).
    res_bfi = searcher.search(
        regime="BFI_bilinear",
        K_values=(2,),
        U_values=(0.25, 0.60),
        V_values=(0.25, 0.60),
    )
    assert res_bfi.candidates_tested == 4
    assert res_bfi.feasible_count == 1
    assert res_bfi.best_theta == pytest.approx(8.0 / 15.0, abs=1e-6)

    # Maynard general moduli (well_factorable == 0) caps theta at 585/1168.
    res_maynard_gen = searcher.search(
        regime="Maynard_trilinear_AP",
        K_values=(3,),
        U_values=(0.20, 0.30),
        V_values=(0.20, 0.30),
        extra_constraints=["well_factorable == 0"],
    )
    assert res_maynard_gen.feasible_count >= 1
    assert res_maynard_gen.best_theta == pytest.approx(585.0 / 1168.0, abs=1e-6)


def test_bilinear_identity_searcher_all_regimes_sweep() -> None:
    searcher = BilinearIdentitySearcher()
    all_res = searcher.search_all_regimes(
        K_values=(2,),
        U_values=(0.20, 0.25),
        V_values=(0.20, 0.60),
    )
    assert set(all_res.keys()) == set(DISPERSION_REGIMES.keys())
    for regime, res in all_res.items():
        assert res.regime == regime
        assert res.feasible_count >= 1
        assert res.best_theta is not None
