"""Tests for Phase 13 Suggestion #4: Incremental Z3 Context Pooling & Buchstab Cell-Mass Cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hl1_harness.dispersion_axioms import DispersionChecker, DispersionClaim
from hl1_harness.exponent_checker import ExponentFeasibilityChecker, ProofStepClaim
from hl1_harness.fast_z3_buchstab_cache import (
    BuchstabCellCache,
    CacheBenchmarkReport,
    FastBuchstabOmegaTable,
    PooledZ3RegimeChecker,
    benchmark_z3_and_buchstab_cache,
)
from hl1_harness.harman_3d_trees import integrate_buchstab_3d
from hl1_harness.harman_lp_4d import integrate_buchstab_4d
from hl1_harness.harman_sieve import buchstab_omega, integrate_buchstab_2d


# ---------------------------------------------------------------------------
# 1. PooledZ3RegimeChecker Equivalence & Optimal theta* Tests
# ---------------------------------------------------------------------------


def test_pooled_z3_matches_dispersion_checker_and_optimal_thetas() -> None:
    pool = PooledZ3RegimeChecker()
    fresh_disp = DispersionChecker()

    cases = [
        ("BFI_bilinear", [], 4.0 / 7.0),
        ("BFI_bilinear", ["delta <= 1/16"], 9.0 / 16.0),
        ("Polymath8a_TypeI_II_III", [], 157.0 / 300.0),
        ("Zhang_smooth_dispersion", [], 293.0 / 584.0),
        ("Maynard_trilinear_AP", ["well_factorable == 1"], 3.0 / 5.0),
        ("Maynard_trilinear_AP", ["well_factorable == 0"], 585.0 / 1168.0),
    ]

    for regime, extras, expected_theta in cases:
        disp_res = fresh_disp.check(
            DispersionClaim(name=f"ref_{regime}", regime=regime, constraints=extras)
        )
        inc_res = pool.check_constraints_incremental(regime, extras)
        assert inc_res.feasible == disp_res.feasible is True
        assert inc_res.witness is not None

        bs_res = pool.binary_search_max_var(
            regime, "theta", 0.0, 1.0, extra_constraints=extras, tol=1e-6
        )
        assert bs_res.feasible is True
        assert bs_res.optimal_value is not None
        assert disp_res.optimal_theta is not None
        assert bs_res.optimal_value == pytest.approx(expected_theta, abs=2e-6)
        assert bs_res.optimal_value == pytest.approx(disp_res.optimal_theta, abs=2e-6)


def test_pooled_z3_matches_exponent_feasibility_checker() -> None:
    pool = PooledZ3RegimeChecker()
    fresh_exp = ExponentFeasibilityChecker()

    queries = [
        ("unconditional_BV", ["theta == 1/2"], True),
        ("unconditional_BV", ["theta > 1/2"], False),
        ("Zhang_Polymath8a_smooth", ["theta == 157/300"], True),
        ("Zhang_Polymath8a_smooth", ["theta > 157/300"], False),
        ("Elliott_Halberstam", ["theta == 9/10"], True),
        ("Elliott_Halberstam", ["theta > 1"], False),
    ]

    for regime, constraints, expected_sat in queries:
        exp_res = fresh_exp.check(
            ProofStepClaim(name=f"claim_{regime}", regime=regime, constraints=constraints)
        )
        inc_res = pool.check_constraints_incremental(regime, constraints)
        assert exp_res.feasible is expected_sat
        assert inc_res.feasible is expected_sat

    # Optimal theta* for unconditional_BV is 1/2
    bs_bv = pool.binary_search_max_var("unconditional_BV", "theta", 0.0, 1.0, tol=1e-6)
    assert bs_bv.feasible is True
    assert bs_bv.optimal_value == pytest.approx(0.5, abs=2e-6)


def test_pooled_z3_state_isolation_after_unsat_and_errors() -> None:
    pool = PooledZ3RegimeChecker()

    # 1. Start with a SAT query.
    r1 = pool.check_constraints_incremental("BFI_bilinear", ["theta >= 0.55"])
    assert r1.feasible is True

    # 2. Run a strongly UNSAT query (must be completely retracted by pop()).
    r2 = pool.check_constraints_incremental(
        "BFI_bilinear", ["theta >= 0.99", "alpha == 0.99", "delta < -1"]
    )
    assert r2.feasible is False
    assert r2.status == "unsat"
    assert r2.witness is None

    # 3. Verify the very next SAT query on the same solver slot is unaffected.
    r3 = pool.check_constraints_incremental("BFI_bilinear", ["theta >= 4/7"])
    assert r3.feasible is True
    assert r3.witness is not None
    assert r3.witness["theta"] == pytest.approx(4.0 / 7.0, abs=1e-9)

    # 4. Verify an infeasible binary search does not pollute subsequent queries.
    bs_unsat = pool.binary_search_max_var(
        "BFI_bilinear", "theta", 0.8, 0.95, tol=1e-5
    )
    assert bs_unsat.feasible is False
    assert bs_unsat.optimal_value is None

    bs_sat = pool.binary_search_max_var("BFI_bilinear", "theta", 0.0, 1.0, tol=1e-6)
    assert bs_sat.feasible is True
    assert bs_sat.optimal_value == pytest.approx(4.0 / 7.0, abs=2e-6)

    # 5. Verify a malformed constraint raises ValueError without breaking the solver stack.
    with pytest.raises(ValueError):
        pool.check_constraints_incremental("BFI_bilinear", ["theta + 1"])

    r4 = pool.check_constraints_incremental("BFI_bilinear", ["theta >= 0.56"])
    assert r4.feasible is True

    # 6. Check telemetry counters.
    st = pool.stats()
    assert st.solver_creations == 1
    assert st.solver_reuses >= 5
    assert st.queries_sat > 0
    assert st.queries_unsat > 0
    assert st.binary_search_calls == 2
    assert "BFI_bilinear" in st.active_regimes


def test_pooled_z3_constraint_cache_and_custom_regime() -> None:
    pool = PooledZ3RegimeChecker()
    pool.register_regime(
        "custom_linear",
        constraints=["x >= 0", "y >= 0", "2*x + y <= 3", "x <= 1"],
        variables=["x", "y"],
    )

    # Repeat the exact same extra constraint twice to trigger constraint cache hit.
    r1 = pool.check_constraints_incremental("custom_linear", ["x + y >= 2"])
    r2 = pool.check_constraints_incremental("custom_linear", ["x + y >= 2"])
    assert r1.feasible is True
    assert r2.feasible is True

    bs = pool.binary_search_max_var("custom_linear", "x", 0.0, 5.0, tol=1e-6)
    assert bs.feasible is True
    assert bs.optimal_value == pytest.approx(1.0, abs=2e-6)

    st = pool.stats()
    assert st.constraint_cache_hits >= 1
    assert st.ast_cache_hits >= 1


# ---------------------------------------------------------------------------
# 2. FastBuchstabOmegaTable & BuchstabCellCache Tests
# ---------------------------------------------------------------------------


def test_fast_buchstab_omega_table_accuracy() -> None:
    table = FastBuchstabOmegaTable(u_max=10, points_per_unit=256)

    # Vectorized sweep across [0.5, 12.0] including exact integer kinks 1, 2, 3, ..., 10.
    u_pts = np.concatenate(
        [
            np.array([0.5, 0.999, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 11.5]),
            np.linspace(1.0, 10.0, 2000),
        ]
    )
    vec_vals = table.eval_vec(u_pts)
    ref_vals = np.array([buchstab_omega(float(u)) for u in u_pts], dtype=np.float64)

    max_err = float(np.max(np.abs(vec_vals - ref_vals)))
    assert max_err < 1e-6

    # Scalar lookups also match tightly.
    for u in (0.7, 1.0, 1.75, 2.0, 2.35, 3.0, 3.8, 6.25, 9.99, 10.0, 12.3):
        assert table.eval_scalar(u) == pytest.approx(buchstab_omega(u), abs=1e-6)


def test_buchstab_cell_cache_accuracy_hits_and_json_roundtrip(tmp_path: Path) -> None:
    cache = BuchstabCellCache(quantize_decimals=8)

    # 2D agreement
    b2 = (0.10, 0.20, 0.20, 0.35)
    ref_2d = integrate_buchstab_2d(*b2, sum_max=1.0)
    c_2d_1 = cache.integrate_2d(*b2, sum_max=1.0)
    c_2d_2 = cache.integrate_2d(*b2, sum_max=1.0)
    assert c_2d_1 == pytest.approx(ref_2d, abs=1e-6)
    assert c_2d_2 == c_2d_1

    # 3D agreement
    b3 = (0.08, 0.12, 0.12, 0.18, 0.18, 0.24)
    ref_3d = integrate_buchstab_3d(*b3, n_nodes=12)
    c_3d_1 = cache.integrate_3d(*b3, n_nodes=12)
    # Slight jitter within 1e-10 should quantize to the same key and hit cache.
    c_3d_2 = cache.integrate_3d(
        b3[0] + 1e-11, b3[1], b3[2], b3[3], b3[4], b3[5], n_nodes=12
    )
    assert c_3d_1 == pytest.approx(ref_3d, abs=1e-6)
    assert c_3d_2 == c_3d_1

    # 4D agreement
    b4 = (0.06, 0.09, 0.09, 0.13, 0.13, 0.17, 0.17, 0.21)
    ref_4d = integrate_buchstab_4d(*b4, n_nodes=8)
    c_4d_1 = cache.integrate_4d(*b4, n_nodes=8)
    c_4d_2 = cache.integrate_4d(*b4, n_nodes=8)
    assert c_4d_1 == pytest.approx(ref_4d, abs=1e-6)
    assert c_4d_2 == c_4d_1

    st = cache.stats()
    assert st.misses == 3
    assert st.hits == 3
    assert st.hits_by_dim == {2: 1, 3: 1, 4: 1}
    assert st.entries == 3

    # JSON persistence round-trip
    json_path = tmp_path / "buchstab_cache.json"
    cache.save_json(json_path)
    assert json_path.exists()

    reloaded = BuchstabCellCache.from_json(json_path)
    assert len(reloaded) == 3
    assert reloaded.integrate_2d(*b2, sum_max=1.0) == pytest.approx(ref_2d, abs=1e-6)
    assert reloaded.integrate_3d(*b3, n_nodes=12) == pytest.approx(ref_3d, abs=1e-6)
    assert reloaded.integrate_4d(*b4, n_nodes=8) == pytest.approx(ref_4d, abs=1e-6)

    rst = reloaded.stats()
    assert rst.misses == 0
    assert rst.hits == 3
    assert rst.hit_rate == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Benchmark Speedup & Markdown Report Tests
# ---------------------------------------------------------------------------


def test_benchmark_z3_and_buchstab_cache_speedup_and_markdown() -> None:
    report = benchmark_z3_and_buchstab_cache(n_z3_queries=40, n_buchstab_rounds=4)
    assert isinstance(report, CacheBenchmarkReport)
    assert report.n_z3_queries == 40
    assert report.z3_speedup > 1.5
    assert report.buchstab_speedup > 1.5
    assert report.omega_table_max_error < 1e-6

    data = report.to_dict()
    assert "z3_speedup" in data
    assert "buchstab_speedup" in data
    assert "z3_pool_stats" in data
    assert "buchstab_cache_stats" in data

    md = report.render_markdown()
    assert "Phase 13 Z3 Context Pooling" in md
    assert "Incremental Z3" in md
    assert "Buchstab 3D/4D Cell-Mass Cache" in md
