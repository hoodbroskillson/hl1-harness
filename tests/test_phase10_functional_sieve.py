"""Tests for Phase 10 Workstream 1: Functional-Space / Program-Synthesis Sieve Evolution."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from hl1_harness.functional_sieve_evolver import (
    FunctionalCertResult,
    FunctionalEvolutionReport,
    FunctionalSieveEvolver,
    FunctionalSieveProgram,
    SieveAtom,
    certify_functional_program_iv,
    compute_layers_and_thetas_program,
    effective_maynard_threshold,
    mutate_add_atom,
    mutate_perturb_params,
    mutate_prune_atom,
    mutate_swap_family,
)
from hl1_harness.piecewise_h2_pusher import certify_two_pole_separable_iv


def _high_prec_gamma_ref(program: FunctionalSieveProgram, n_quad: int = 256) -> tuple[float, float]:
    """High-accuracy Gauss-Legendre numerical reference for gamma_1 and gamma_2."""
    T_f = float(program.T)
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u01 = 0.5 * (nodes + 1.0)
    w01 = 0.5 * weights
    A_ref = program.max_A_float()
    if A_ref > 0.0:
        alpha = math.log1p(A_ref * T_f)
        s = alpha * u01
        dt_w = (alpha * w01) * np.exp(s) / A_ref
        t = np.expm1(s) / A_ref
    else:
        t = T_f * u01
        dt_w = T_f * w01
    g = program.eval_float(t)
    return float(np.sum(dt_w * g)), float(np.sum(dt_w * g * g))


class TestMathematicalSoundness:
    """Verify outward-rounded mpmath.iv soundness and exact 1-atom agreement."""

    def test_one_atom_matches_two_pole_certifier_and_is_sound(self) -> None:
        k = 600
        A = Fraction("12000")
        B = Fraction("10")
        beta = Fraction("97/100")
        T = Fraction("18/100")

        prog = FunctionalSieveProgram.from_single_pole(A=A, B=B, beta=beta, T=T)
        mk_proxy, u_arr, th_arr = compute_layers_and_thetas_program(prog, k, n_layers=24)

        # Build shared rational layers for an apples-to-apples comparison.
        u_list = sorted(
            set(
                uf
                for u in u_arr[:-1]
                if Fraction(0) < (uf := Fraction(f"{float(u):.6g}")) < T
            )
        )
        u_list.append(T)
        # Re-evaluate proxy thetas aligned to u_list using linear interpolation.
        th_interp = np.interp([float(u) for u in u_list], u_arr, th_arr)
        th_list = [
            Fraction(0) if float(th) <= 1e-12 else Fraction(f"{float(th):.6g}") for th in th_interp
        ]

        res_func = certify_functional_program_iv(
            prog,
            k=k,
            threshold=3.0,
            n_subintervals=64,
            dps=35,
            layer_u=u_list,
            layer_theta=th_list,
        )
        res_ref = certify_two_pole_separable_iv(
            k=k,
            A1=A,
            B1=B,
            beta1=beta,
            T=T,
            layer_u=u_list,
            layer_theta=th_list,
            threshold=3.0,
            c=0,
            n_lin=64,
            n_log=0,
            dps=35,
        )

        assert isinstance(res_func, FunctionalCertResult)
        assert res_func.M_k_lower_bound > 0.0
        # Exact 1-atom specialization must agree tightly with certify_two_pole_separable_iv.
        assert abs(res_func.M_k_lower_bound - res_ref.M_k_lower_bound) < 1e-10
        assert res_func.certified_above_threshold == res_ref.certified_above_threshold

        # Outward-rounded soundness against high-precision numerical references.
        g1_ref, g2_ref = _high_prec_gamma_ref(prog)
        assert float(res_func.gamma1_lo) <= g1_ref + 1e-12
        assert float(res_func.gamma2_lo) <= g2_ref <= float(res_func.gamma2_hi)
        assert res_func.M_k_lower_bound <= mk_proxy + 1e-4

    def test_pure_shifted_exp_atom_certifies_soundly(self) -> None:
        prog = FunctionalSieveProgram(
            atoms=(SieveAtom(family="shifted_exp", c=Fraction(1), B=Fraction(180)),),
            T=Fraction("25/100"),
            program_id="pure_exp",
        )
        k = 200
        mk_proxy, _, _ = compute_layers_and_thetas_program(prog, k, n_layers=24)
        cert = certify_functional_program_iv(
            prog, k=k, threshold=1.0, n_layers=24, n_subintervals=64, dps=35
        )
        # Exact closed-form reference for exp(-B*t) on [0, T].
        B_f = float(prog.atoms[0].B)
        T_f = float(prog.T)
        g1_exact = (1.0 - math.exp(-B_f * T_f)) / B_f
        g2_exact = (1.0 - math.exp(-2.0 * B_f * T_f)) / (2.0 * B_f)
        assert cert.M_k_lower_bound > 0.0
        assert float(cert.gamma1_lo) <= g1_exact + 1e-15
        assert float(cert.gamma2_lo) <= g2_exact + 1e-15
        assert g2_exact <= float(cert.gamma2_hi) + 1e-15
        assert cert.M_k_lower_bound <= mk_proxy + 1e-4


class TestMultiAtomCertification:
    """Verify K=2 and K=3 cross-term outward-rounded interval certification."""

    def test_two_atom_exp_power_matches_two_pole_and_is_outward_rounded(self) -> None:
        k = 800
        T = Fraction("16/100")
        prog = FunctionalSieveProgram.from_two_pole(
            A1=Fraction("18000"),
            B1=Fraction("12"),
            beta1=Fraction("98/100"),
            c2=Fraction("5/100"),
            A2=Fraction("6000"),
            B2=Fraction("8"),
            beta2=Fraction("11/10"),
            T=T,
        )
        mk_proxy, u_arr, th_arr = compute_layers_and_thetas_program(prog, k, n_layers=24)
        u_list = sorted(set(Fraction(f"{float(u):.6g}") for u in u_arr[:-1] if 0 < float(u) < float(T)))
        u_list.append(T)
        th_interp = np.interp([float(u) for u in u_list], u_arr, th_arr)
        th_list = [
            Fraction(0) if float(th) <= 1e-12 else Fraction(f"{float(th):.6g}") for th in th_interp
        ]

        cert = certify_functional_program_iv(
            prog,
            k=k,
            threshold=3.5,
            n_subintervals=64,
            n_log=24,
            dps=35,
            layer_u=u_list,
            layer_theta=th_list,
        )
        ref = certify_two_pole_separable_iv(
            k=k,
            A1=Fraction("18000"),
            B1=Fraction("12"),
            beta1=Fraction("98/100"),
            c=Fraction("5/100"),
            A2=Fraction("6000"),
            B2=Fraction("8"),
            beta2=Fraction("11/10"),
            T=T,
            layer_u=u_list,
            layer_theta=th_list,
            threshold=3.5,
            n_lin=64,
            n_log=24,
            dps=35,
        )

        g1_ref, g2_ref = _high_prec_gamma_ref(prog)
        assert cert.num_atoms == 2
        assert cert.M_k_lower_bound > 0.0
        assert abs(cert.M_k_lower_bound - ref.M_k_lower_bound) < 1e-9
        assert float(cert.gamma1_lo) <= g1_ref + 1e-12
        assert float(cert.gamma2_lo) <= g2_ref <= float(cert.gamma2_hi)
        assert cert.M_k_lower_bound <= mk_proxy + 1e-3

    def test_three_atom_mixed_families_certifies_outward_rounded(self) -> None:
        k = 800
        prog = FunctionalSieveProgram(
            atoms=(
                SieveAtom(
                    family="exp_power",
                    c=Fraction(1),
                    B=Fraction(12),
                    A=Fraction(20000),
                    beta=Fraction("95/100"),
                ),
                SieveAtom(
                    family="exp_power",
                    c=Fraction("8/100"),
                    B=Fraction(6),
                    A=Fraction(5000),
                    beta=Fraction("12/10"),
                ),
                SieveAtom(
                    family="shifted_exp",
                    c=Fraction("2/100"),
                    B=Fraction(600),
                ),
            ),
            T=Fraction("16/100"),
            program_id="three_atom_mixed",
        )
        mk_proxy, _, _ = compute_layers_and_thetas_program(prog, k, n_layers=24)
        cert = certify_functional_program_iv(
            prog,
            k=k,
            threshold=3.5,
            n_layers=24,
            n_subintervals=64,
            n_log=24,
            dps=35,
        )
        g1_ref, g2_ref = _high_prec_gamma_ref(prog)
        assert cert.num_atoms == 3
        assert cert.structure_signature == "K=3[exp_power+exp_power+shifted_exp]"
        assert cert.M_k_lower_bound > 0.0
        assert float(cert.gamma1_lo) <= g1_ref + 1e-12
        assert float(cert.gamma2_lo) <= g2_ref <= float(cert.gamma2_hi)
        assert cert.M_k_lower_bound <= mk_proxy + 1e-3


class TestStructuralMutationOperators:
    """Verify all 4 mutation operators preserve positivity, log-convexity, and 0 < T < 1."""

    def _assert_valid_log_convex(self, prog: FunctionalSieveProgram) -> None:
        prog.validate()
        assert Fraction(0) < prog.T < Fraction(1)
        assert prog.num_atoms >= 1
        for a in prog.atoms:
            assert isinstance(a.c, Fraction) and a.c > 0
            assert isinstance(a.B, Fraction) and a.B >= 0
            if a.family == "exp_power":
                assert isinstance(a.A, Fraction) and a.A > 0
                assert isinstance(a.beta, Fraction) and a.beta > 0

        # Numerically check positivity, non-increasing, and log-convexity on [0, T].
        ts = np.linspace(0.0, float(prog.T), 50)
        vals = prog.eval_float(ts)
        assert np.all(vals > 0.0)
        assert np.all(np.diff(vals) <= 1e-12)
        log_vals = np.log(vals)
        second_diff = np.diff(log_vals, n=2)
        assert np.all(second_diff >= -1e-10)

    def test_all_mutation_operators_preserve_validity(self) -> None:
        rng = random.Random(12345)
        base = FunctionalSieveProgram.from_single_pole(
            A=Fraction(100), B=Fraction(10), beta=Fraction(1), T=Fraction("15/100")
        )
        self._assert_valid_log_convex(base)

        # 1. mutate_add_atom increases K by 1
        p_add = mutate_add_atom(base, rng)
        assert p_add.num_atoms == 2
        assert p_add.mutation_op == "add_atom"
        self._assert_valid_log_convex(p_add)

        p_add3 = mutate_add_atom(p_add, rng)
        assert p_add3.num_atoms == 3
        self._assert_valid_log_convex(p_add3)

        # 2. mutate_prune_atom decreases K by 1 when K > 1, noop at K == 1
        p_pruned = mutate_prune_atom(p_add3, rng)
        assert p_pruned.num_atoms == 2
        assert p_pruned.mutation_op == "prune_atom"
        self._assert_valid_log_convex(p_pruned)

        p_prune_one = mutate_prune_atom(base, rng)
        assert p_prune_one.num_atoms == 1
        self._assert_valid_log_convex(p_prune_one)

        # 3. mutate_swap_family switches exp_power <-> shifted_exp
        p_swapped = mutate_swap_family(base, rng)
        assert p_swapped.atoms[0].family == "shifted_exp"
        assert p_swapped.mutation_op == "swap_family"
        self._assert_valid_log_convex(p_swapped)

        p_swapped_back = mutate_swap_family(p_swapped, rng)
        assert p_swapped_back.atoms[0].family == "exp_power"
        self._assert_valid_log_convex(p_swapped_back)

        # 4. mutate_perturb_params modifies parameters cleanly
        p_pert = mutate_perturb_params(p_add, rng, scale=0.25)
        assert p_pert.num_atoms == p_add.num_atoms
        assert p_pert.mutation_op == "perturb_params"
        assert (p_pert.atoms != p_add.atoms) or (p_pert.T != p_add.T)
        self._assert_valid_log_convex(p_pert)


class TestSmoothModuliCoupling:
    """Verify theta = 0.525 lowers m=3 threshold from 8.0 to 4/0.525 and certifies smaller k."""

    def test_smooth_moduli_threshold_and_smaller_k(self) -> None:
        t_bv = effective_maynard_threshold(m=3, theta=0.5)
        t_smooth = effective_maynard_threshold(m=3, theta=0.525)
        t_eh = effective_maynard_threshold(m=3, theta=1.0)

        assert t_bv == pytest.approx(8.0, rel=1e-12)
        assert t_smooth == pytest.approx(4.0 / 0.525, rel=1e-12)
        assert t_eh == pytest.approx(4.0, rel=1e-12)
        assert t_smooth < t_bv

        # Choose k = 14000 where a strong 1-atom sieve has 7.62 < M_k < 8.0 (~7.87).
        k_mid = 14000
        T = Fraction("117/1000")
        prog = FunctionalSieveProgram.from_single_pole(
            A=Fraction("121000"),
            B=Fraction("23"),
            beta=Fraction("985/1000"),
            T=T,
            program_id="m3_probe",
        )

        cert_bv = certify_functional_program_iv(
            prog, k=k_mid, threshold=None, theta=0.5, m=3, n_layers=32, n_subintervals=64, dps=35
        )
        cert_smooth = certify_functional_program_iv(
            prog, k=k_mid, threshold=None, theta=0.525, m=3, n_layers=32, n_subintervals=64, dps=35
        )

        assert cert_bv.effective_threshold == pytest.approx(8.0)
        assert cert_smooth.effective_threshold == pytest.approx(4.0 / 0.525)
        # Same sieve functional lower bound, but certified at theta=0.525 and not at theta=0.5.
        assert cert_smooth.M_k_lower_bound > 4.0 / 0.525
        assert cert_bv.M_k_lower_bound < 8.0
        assert cert_smooth.certified_above_threshold is True
        assert cert_bv.certified_above_threshold is False


class TestFunctionalSieveEvolverEndToEnd:
    """Verify deterministic evolution, fitness improvement, and mpmath.iv certification."""

    def test_evolve_deterministic_improves_and_certifies(self) -> None:
        evolver = FunctionalSieveEvolver(max_atoms=3, proxy_layers=24, proxy_quad_nodes=8)

        # Start from a deliberately suboptimal (but feasible) 1-atom seed so evolution improves it.
        suboptimal_seed = FunctionalSieveProgram.from_single_pole(
            A=Fraction("5000"),
            B=Fraction("2"),
            beta=Fraction("14/10"),
            T=Fraction("15/100"),
            program_id="suboptimal_init",
        )

        report_a = evolver.evolve(
            k=400,
            threshold=None,
            theta=0.525,
            m=2,
            generations=6,
            population_size=8,
            elite_size=2,
            top_k_certify=2,
            cert_layers=24,
            cert_subintervals=64,
            cert_dps=35,
            seed=2026,
            initial_programs=[suboptimal_seed],
        )
        report_b = evolver.evolve(
            k=400,
            threshold=None,
            theta=0.525,
            m=2,
            generations=6,
            population_size=8,
            elite_size=2,
            top_k_certify=2,
            cert_layers=24,
            cert_subintervals=64,
            cert_dps=35,
            seed=2026,
            initial_programs=[suboptimal_seed],
        )

        assert isinstance(report_a, FunctionalEvolutionReport)
        # 100% deterministic reproducibility.
        assert report_a.winner_program == report_b.winner_program
        assert report_a.winner_cert.M_k_lower_bound_str == report_b.winner_cert.M_k_lower_bound_str
        assert len(report_a.generation_history) == 6

        # Fitness strictly improves over the suboptimal seed.
        seed_proxy, _, _ = compute_layers_and_thetas_program(suboptimal_seed, 400, n_layers=24)
        assert report_a.final_best_proxy_mk > seed_proxy
        assert report_a.final_best_proxy_mk >= report_a.initial_best_proxy_mk

        # Winner is rigorously certified in outward-rounded mpmath.iv.
        assert report_a.winner_cert.M_k_lower_bound > 0.0
        assert report_a.winner_cert.M_k_lower_bound <= report_a.final_best_proxy_mk + 1e-2

        # Serialization and Markdown rendering.
        payload = report_a.to_dict()
        assert payload["k"] == 400
        assert payload["theta"] == 0.525
        assert payload["winner_cert"]["M_k_lower_bound"] == report_a.winner_cert.M_k_lower_bound
        md = report_a.render_markdown()
        assert "Functional-Space Sieve Evolution Report" in md
        assert "Evolution History" in md
