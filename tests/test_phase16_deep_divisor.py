"""Tests for Phase 16 Track 12 (Wave 1B): Deep Higher-Dimensional Divisor & Zeta Moments Engine."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.deep_divisor_moments import (
    BASE_3D_EXPONENT_TUPLES,
    DeepDivisorMomentsEngine,
    ZetaMomentEnvelope,
    piltz_delta_from_tuple,
    search_nd_pareto_hull,
    symmetrize_3d_tuple,
)
from hl1_harness.divisor_zeta_antedb import (
    DIRICHLET_DIVISOR_MILESTONES,
    EXTENDED_1D_EXPONENT_PAIRS,
    PILTZ_DELTA3_BENCHMARK,
    apply_B_coord,
    verify_tuple_derivation,
)


def test_3d_symmetrization_and_universal_piltz_formula() -> None:
    """Verify exact 3D 3-cycle symmetrization, replayability, and Landau stationary-phase identity."""
    triv3 = BASE_3D_EXPONENT_TUPLES["trivial_3d"]
    assert piltz_delta_from_tuple(triv3) == Fraction(3, 4)

    # 3D stationary phase B3 B2 B1 (0; 1, 1, 1) = (3/2; 3/2, 3/2, 3/2) -> Landau 3/5
    sp3 = apply_B_coord(apply_B_coord(apply_B_coord(triv3, 0), 1), 2)
    assert sp3.coords == (Fraction(3, 2), (Fraction(3, 2), Fraction(3, 2), Fraction(3, 2)))
    assert piltz_delta_from_tuple(sp3) == Fraction(3, 5)
    assert verify_tuple_derivation(sp3, BASE_3D_EXPONENT_TUPLES, EXTENDED_1D_EXPONENT_PAIRS)

    # 3D lifted Bourgain (13/84; 55/84, 97/84, 97/84) -> 3-cycle symmetrization
    lifted = BASE_3D_EXPONENT_TUPLES["lift3d_Bourgain_2017"]
    assert not lifted.is_symmetric
    sym = symmetrize_3d_tuple(lifted)
    assert sym.is_symmetric
    expected_q = (Fraction(55, 84) + Fraction(97, 84) + Fraction(97, 84)) / 3
    assert sym.qs == (expected_q, expected_q, expected_q)
    assert verify_tuple_derivation(sym, BASE_3D_EXPONENT_TUPLES, EXTENDED_1D_EXPONENT_PAIRS)


def test_zeta_moment_envelope_exact_rationals_and_z3_convexity() -> None:
    """Verify exact piecewise-convex M(A) values, Z3 convexity, and Lindelof counterfactual."""
    env = ZetaMomentEnvelope(mu_half=Fraction(13, 84), assume_lindelof=False)
    assert env.z3_verify_convexity_and_continuity() is True

    # Published exact rational anchors
    assert env.evaluate(0)[0] == Fraction(1, 1)
    assert env.evaluate(2)[0] == Fraction(1, 1)
    assert env.evaluate(4)[0] == Fraction(1, 1)
    assert env.evaluate(8)[0] == Fraction(3, 2)
    assert env.evaluate(12)[0] == Fraction(2, 1)
    assert env.evaluate(Fraction(178, 13))[0] == Fraction(29, 13)
    assert env.evaluate(13)[0] == Fraction(47, 22)
    assert env.evaluate(14)[0] == Fraction(622, 273)

    # Perron bridge strictly improves Phase 15 for k >= 13
    d13, _ = env.piltz_perron_delta(13)
    d14, _ = env.piltz_perron_delta(14)
    d16, _ = env.piltz_perron_delta(16)
    assert d13 == Fraction(36, 47) < Fraction(139, 181)
    assert d14 == Fraction(971, 1244) < Fraction(76, 97)
    assert d16 == Fraction(380, 471) < Fraction(89, 110)

    # Lindelof counterfactual: M(A) = 1 everywhere -> Delta_k = 1/2 for all k >= 4
    env_l = ZetaMomentEnvelope(mu_half=Fraction(13, 84), assume_lindelof=True)
    assert env_l.z3_verify_convexity_and_continuity() is True
    assert env_l.evaluate(20)[0] == Fraction(1, 1)
    assert env_l.piltz_perron_delta(20)[0] == Fraction(1, 2)


def test_deep_1d_2d_3d_pareto_hull_discovery_and_z3_verification() -> None:
    """Run full depth-8 1D, depth-6 2D, depth-6 3D discovery and verify all Z3 + replay certificates."""
    engine = DeepDivisorMomentsEngine()
    report = engine.run_deep_discovery(depth_1d=8, depth_2d=6, depth_3d=6, k_max=20)

    # Every hull vertex in 1D, 2D, and 3D passes exact replay verification and Z3 extremality
    assert report.all_1d_verified is True
    assert report.all_2d_verified is True
    assert report.all_3d_verified is True
    assert report.z3_hull_1d_extreme is True
    assert report.z3_hull_2d_extreme is True
    assert report.z3_hull_3d_extreme is True
    assert report.z3_moment_convex_verified is True

    # Deep search discovered substantially more states than Phase 15 depth 5
    assert report.discovered_1d >= 400
    assert report.discovered_2d >= 3000
    assert report.discovered_3d >= 10000

    # Exact Z3-verified optima across all 4 targets
    assert report.best_mu_half_pair.mu_half_bound == Fraction(13, 84)
    assert report.z3_mu_half_verified is True

    assert report.best_delta2_1d_pair.divisor_delta_bound == Fraction(93, 283)
    assert report.z3_delta2_1d_verified is True

    assert piltz_delta_from_tuple(report.best_delta3_2d_tuple) == Fraction(1691, 3453)
    assert piltz_delta_from_tuple(report.best_delta3_2d_tuple) < Fraction(1, 2)
    assert report.z3_delta3_2d_verified is True

    d4_3d = piltz_delta_from_tuple(report.best_delta4_3d_tuple)
    assert d4_3d == Fraction(4481, 7604)
    assert d4_3d < Fraction(3, 5)  # Strictly breaks Landau 3/5 purely via 3D A/B processes!
    assert report.z3_delta4_3d_verified is True

    # Provenance hygiene: Huxley 131/416 remains unconditional benchmark; Bourgain-Watt excluded
    assert report.unconditional_delta2_benchmark.name == "Huxley_2003_div"
    assert report.unconditional_delta2_benchmark.exponent == Fraction(131, 416)
    bw = next(r for r in DIRICHLET_DIVISOR_MILESTONES if r.name == "Bourgain_Watt_2017_withdrawn")
    assert bw.status == "withdrawn_2023"
    assert bw.exponent == Fraction(517, 1648)

    # Unified moment + Piltz table sanity for k = 2..20
    by_k = {row.k: row for row in report.moment_piltz_table}
    assert by_k[2].best_delta == Fraction(131, 416)
    assert by_k[3].best_delta == PILTZ_DELTA3_BENCHMARK.exponent == Fraction(43, 96)
    assert by_k[4].best_delta == Fraction(1, 2)
    assert by_k[13].best_delta == Fraction(36, 47)
    assert by_k[20].best_delta == Fraction(1478, 1751)
    for k, row in by_k.items():
        assert row.conjectural_delta < row.best_delta <= row.landau_delta
        assert row.moment_m_k >= Fraction(1, 1)


def test_validation_guards_and_serialization() -> None:
    """Verify validation guards and JSON/Markdown report rendering."""
    with pytest.raises(ValueError, match="dim in"):
        search_nd_pareto_hull(BASE_3D_EXPONENT_TUPLES, dim=4, max_depth=1)
    with pytest.raises(ValueError, match="max_depth"):
        search_nd_pareto_hull(BASE_3D_EXPONENT_TUPLES, dim=3, max_depth=-1)
    with pytest.raises(ValueError, match="must be >= 0"):
        ZetaMomentEnvelope(Fraction(13, 84)).evaluate(-1)
    with pytest.raises(ValueError, match="k >= 4"):
        ZetaMomentEnvelope(Fraction(13, 84)).piltz_perron_delta(3)

    report = DeepDivisorMomentsEngine().run_deep_discovery(
        depth_1d=7, depth_2d=4, depth_3d=4, k_max=16
    )
    payload = report.to_dict()
    assert payload["z3_verified"]["moment_convex"] is True
    assert payload["z3_verified"]["delta4_3d"] is True
    md = report.render_markdown()
    assert "131/416" in md
    assert "withdrawn_2023" in md
    assert "36/47" in md
    assert "29/13" in md
