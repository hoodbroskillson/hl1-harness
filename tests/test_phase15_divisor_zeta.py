"""Tests for Phase 15 Track D3: Higher-Dimensional Exponent-Tuple & Divisor/Zeta ANTEDB+ Engine."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.divisor_zeta_antedb import (
    BASE_2D_EXPONENT_TUPLES,
    DIRICHLET_DIVISOR_MILESTONES,
    EXTENDED_1D_EXPONENT_PAIRS,
    PILTZ_DELTA3_BENCHMARK,
    DivisorZetaANTEDB,
    ExponentTuple,
    TupleDerivationStep,
    apply_A_coord,
    apply_B_coord,
    compute_piltz_perron_bound,
    convex_combine_tuples,
    lift_pair_to_tuple,
    permute_tuple,
    symmetrize_2d_tuple,
    verify_tuple_derivation,
    z3_verify_pareto_hull_extremality,
)


def test_higher_dimensional_tuple_algebra_and_invariants() -> None:
    """Verify exact d-dimensional A_j, B_j involution/commutativity, lifting, and replay verification."""
    # 2D trivial -> B_1 B_2 = B_2 B_1 = (1; 1, 1) (2D stationary phase)
    triv2 = BASE_2D_EXPONENT_TUPLES["trivial_2d"]
    b1 = apply_B_coord(triv2, 0)
    assert b1.p == Fraction(1, 2) and b1.qs == (Fraction(1, 2), Fraction(3, 2))
    # B_1 is an exact involution: B_1(B_1(t)) == t
    b1b1 = apply_B_coord(b1, 0)
    assert b1b1.coords == triv2.coords
    # Commutativity B_2 B_1 == B_1 B_2 == (1; 1, 1)
    b2b1 = apply_B_coord(b1, 1)
    b1b2 = apply_B_coord(apply_B_coord(triv2, 1), 0)
    assert b2b1.coords == b1b2.coords == (Fraction(1, 1), (Fraction(1, 1), Fraction(1, 1)))

    # 3D stationary phase check: B_3 B_2 B_1 (0; 1, 1, 1) = (3/2; 3/2, 3/2, 3/2)
    triv3 = ExponentTuple(p=Fraction(0), qs=(Fraction(1), Fraction(1), Fraction(1)), name="trivial_3d")
    sp3 = apply_B_coord(apply_B_coord(apply_B_coord(triv3, 0), 1), 2)
    assert sp3.coords == (Fraction(3, 2), (Fraction(3, 2), Fraction(3, 2), Fraction(3, 2)))
    assert verify_tuple_derivation(sp3, {"trivial_3d": triv3})

    # Exact hand-checked 2D sequence: B2 B1 A2 A1 B2 B1 (0; 1, 1) = (7/10; 9/10, 9/10) -> Delta_3 = 25/51
    a1 = apply_A_coord(b2b1, 0)
    assert a1.coords == (Fraction(1, 4), (Fraction(3, 4), Fraction(1, 1)))
    a2a1 = apply_A_coord(a1, 1)
    assert a2a1.coords == (Fraction(1, 10), (Fraction(9, 10), Fraction(9, 10)))
    assert a2a1.is_symmetric
    b2b1_a2a1 = apply_B_coord(apply_B_coord(a2a1, 0), 1)
    assert b2b1_a2a1.coords == (Fraction(7, 10), (Fraction(9, 10), Fraction(9, 10)))
    assert b2b1_a2a1.piltz_delta3_bound == Fraction(25, 51)
    assert verify_tuple_derivation(b2b1_a2a1, BASE_2D_EXPONENT_TUPLES)

    # Lifting 1D Bourgain (13/84, 55/84) into 2D and symmetrizing
    lifted = lift_pair_to_tuple(EXTENDED_1D_EXPONENT_PAIRS["Bourgain_2017"], dim=2, active_coord=0)
    assert lifted.coords == (Fraction(13, 84), (Fraction(55, 84), Fraction(97, 84)))
    sym = symmetrize_2d_tuple(lifted)
    assert sym.is_symmetric
    assert sym.qs == (Fraction(19, 21), Fraction(19, 21))
    assert verify_tuple_derivation(sym, BASE_2D_EXPONENT_TUPLES)

    # Tampered derivation must fail replay verification
    tampered = ExponentTuple(
        p=Fraction(7, 10),
        qs=(Fraction(9, 10), Fraction(9, 10)),
        name="fake",
        derivation=[
            TupleDerivationStep(
                op="axiom",
                label="nonexistent_axiom",
                dim=2,
                inputs=(),
                output=(Fraction(7, 10), (Fraction(9, 10), Fraction(9, 10))),
            )
        ],
    )
    assert not verify_tuple_derivation(tampered, BASE_2D_EXPONENT_TUPLES)


def test_1d_and_2d_pareto_hull_discovery_and_z3_verification() -> None:
    """Verify automated 1D/2D Pareto-hull discovery, Z3 extremality, and Charnes-Cooper optima."""
    engine = DivisorZetaANTEDB()
    report = engine.run_frontier_discovery(max_depth_1d=5, max_depth_2d=5, k_max=16)

    # 100% replay verification and Z3 strict extremality on both 1D and 2D hulls
    assert report.all_1d_derivations_verified is True
    assert report.all_2d_derivations_verified is True
    assert report.z3_hull_1d_extreme is True
    assert report.z3_hull_2d_extreme is True

    # Zeta critical-line growth mu(1/2) == 13/84 (Bourgain 2017), Z3 LP verified
    assert report.best_mu_half_pair.word == "Bourgain_2017"
    assert report.best_mu_half_pair.mu_half_bound == Fraction(13, 84)
    assert report.z3_mu_half_verified is True

    # 1D Dirichlet divisor hull optimum: BAA(Bourgain_2017) -> 93/283 < 1/3, Z3 Charnes-Cooper verified
    assert report.best_delta2_1d_pair.word == "BAA(Bourgain_2017)"
    assert report.best_delta2_1d_pair.divisor_delta_bound == Fraction(93, 283)
    assert report.best_delta2_1d_pair.divisor_delta_bound < Fraction(1, 3)
    assert report.z3_delta2_1d_verified is True

    # 2D non-degenerate Piltz Delta_3 hull optimum: 1691/3453 < 25/51 < 1/2, Z3 Charnes-Cooper verified
    assert report.best_delta3_2d_tuple.piltz_delta3_bound == Fraction(1691, 3453)
    assert report.best_delta3_2d_tuple.piltz_delta3_bound < Fraction(25, 51)
    assert report.best_delta3_2d_tuple.piltz_delta3_bound < Fraction(1, 2)
    assert report.z3_delta3_2d_verified is True

    # Negative check: adding an interior dominated point must fail Z3 extremality
    pts = [(p.k, p.l) for p in report.hull_1d]
    interior_pt = ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
    assert z3_verify_pareto_hull_extremality([*pts, interior_pt]) is False


def test_dirichlet_divisor_provenance_hygiene_and_withdrawn_flag() -> None:
    """Verify Huxley (2003) 131/416 is the unconditional benchmark and Bourgain-Watt 2017 is flagged withdrawn."""
    engine = DivisorZetaANTEDB()
    bench = engine.get_unconditional_divisor_benchmark()
    assert bench.name == "Huxley_2003_div"
    assert bench.exponent == Fraction(131, 416)
    assert bench.status == "unconditional"

    by_name = {r.name: r for r in DIRICHLET_DIVISOR_MILESTONES}
    bw = by_name["Bourgain_Watt_2017_withdrawn"]
    assert bw.exponent == Fraction(517, 1648)
    assert bw.status == "withdrawn_2023"
    assert bw.exponent < bench.exponent  # Stronger numerically, but excluded as withdrawn!


def test_piltz_divisor_cascade_exact_rationals_and_lindelof() -> None:
    """Verify exact rational Piltz Delta_k bounds for k = 2..16 and Lindelof collapse to 1/2."""
    engine = DivisorZetaANTEDB()
    report = engine.run_frontier_discovery(max_depth_1d=4, max_depth_2d=4, k_max=16)
    by_k = {e.k: e for e in report.piltz_cascade}

    assert by_k[2].best_derived_bound == Fraction(131, 416)
    assert by_k[3].best_derived_bound == PILTZ_DELTA3_BENCHMARK.exponent == Fraction(43, 96)
    assert by_k[4].best_derived_bound == Fraction(1, 2)
    assert by_k[5].best_derived_bound == Fraction(5, 9)
    assert by_k[6].best_derived_bound == Fraction(3, 5)
    assert by_k[8].best_derived_bound == Fraction(2, 3)
    assert by_k[12].best_derived_bound == Fraction(3, 4)
    # k = 13: 12th moment + Bourgain mu(1/2) = 13/84 -> (3 + 2*(13/84)) / (4 + 2*(13/84)) = 139/181
    assert by_k[13].best_derived_bound == Fraction(139, 181)

    # Every k >= 2 satisfies conjectural_lower < best_derived <= landau_classical
    for k, entry in by_k.items():
        assert entry.conjectural_lower == Fraction(k - 1, 2 * k)
        assert entry.landau_classical == Fraction(k - 1, k + 1)
        assert entry.conjectural_lower < entry.best_derived_bound <= entry.landau_classical
        if k >= 4:
            # Under Lindelof mu(1/2) = 0, Perron + Ingham 4th moment collapses Delta_k to 1/2
            assert entry.lindelof_bound == Fraction(1, 2)

    # Direct check of compute_piltz_perron_bound under Lindelof
    val_lindelof, _ = compute_piltz_perron_bound(k=16, mu_half=Fraction(0))
    assert val_lindelof == Fraction(1, 2)


def test_z3_cross_problem_consistency_and_counterfactuals() -> None:
    """Verify Z3 cross-problem consistency audit and rejection of impossible or unproved claims."""
    engine = DivisorZetaANTEDB()
    mu_brg = Fraction(13, 84)
    d2_hux = Fraction(131, 416)
    d3_kol = Fraction(43, 96)

    # Baseline unconditional regime is SAT with Guth-Maynard A_max = 30/13, theta_zd = 17/30
    ok = engine.audit_cross_problem_consistency(mu_brg, d2_hux, d3_kol)
    assert ok.feasible is True
    assert ok.status == "sat"
    assert ok.proved_a_max_zd == Fraction(30, 13)
    assert ok.proved_theta_zd == Fraction(17, 30)

    # Impossible claim: Delta_2 < 1/4 violates Hardy's Omega(x^{1/4}) lower bound -> UNSAT
    bad_hardy = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, extra_constraints=["delta2 < 1/4"]
    )
    assert bad_hardy.feasible is False and bad_hardy.status == "unsat"

    # Impossible claim: mu(1/2) < 0 -> UNSAT
    bad_mu = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, extra_constraints=["mu_half < 0"]
    )
    assert bad_mu.feasible is False and bad_mu.status == "unsat"

    # Unproved claim: Lindelof mu_proved == 0 without assume_lindelof -> UNSAT; with assume_lindelof -> SAT
    lindelof_uncond = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, assume_lindelof=False, extra_constraints=["mu_proved == 0"]
    )
    assert lindelof_uncond.feasible is False and lindelof_uncond.status == "unsat"

    lindelof_cond = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, assume_lindelof=True, extra_constraints=["mu_proved == 0"]
    )
    assert lindelof_cond.feasible is True and lindelof_cond.proved_theta_zd == Fraction(1, 2)

    # Withdrawn Bourgain-Watt 517/1648 cannot be claimed unconditionally, only if include_withdrawn=True
    bw_uncond = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, include_withdrawn=False, extra_constraints=["delta2_proved <= 517/1648"]
    )
    assert bw_uncond.feasible is False and bw_uncond.status == "unsat"

    bw_withdrawn = engine.audit_cross_problem_consistency(
        mu_brg, d2_hux, d3_kol, include_withdrawn=True, extra_constraints=["delta2_proved <= 517/1648"]
    )
    assert bw_withdrawn.feasible is True


def test_validation_guards_and_serialization() -> None:
    """Verify input validation guards and JSON/Markdown report generation."""
    with pytest.raises(ValueError, match="dimension >= 1"):
        ExponentTuple(p=Fraction(0), qs=(), name="empty")
    with pytest.raises(ValueError, match="Invalid p"):
        ExponentTuple(p=Fraction(3, 2), qs=(Fraction(3, 2), Fraction(3, 2)), name="too_large_p")
    with pytest.raises(ValueError, match="coordinate exponent"):
        ExponentTuple(p=Fraction(0), qs=(Fraction(3, 2), Fraction(1, 1)), name="bad_q")
    with pytest.raises(ValueError, match="Invalid permutation"):
        permute_tuple(BASE_2D_EXPONENT_TUPLES["trivial_2d"], (0, 0))
    with pytest.raises(ValueError, match="Convex weight"):
        convex_combine_tuples(
            BASE_2D_EXPONENT_TUPLES["trivial_2d"],
            BASE_2D_EXPONENT_TUPLES["trivial_2d"],
            Fraction(3, 2),
        )

    engine = DivisorZetaANTEDB()
    report = engine.run_frontier_discovery(max_depth_1d=4, max_depth_2d=4, k_max=12)
    payload = report.to_dict()
    assert payload["best_mu_half_pair"]["mu_half_bound"] == "13/84"
    assert payload["unconditional_delta2_benchmark"]["exponent"] == "131/416"
    md = report.render_markdown()
    assert "13/84" in md
    assert "131/416" in md
    assert "43/96" in md
    assert "withdrawn_2023" in md
    assert "30/13" in md
