"""Phase 12 Workstream 3 Tests: Interval-Certified & Rational-Dual-Verified 4D Harman LP + Exponent-Pair Coupling."""

from __future__ import annotations

from fractions import Fraction
import json

from mpmath import iv
import numpy as np
import pytest

from hl1_harness.certified_harman_lp import (
    CertifiedHarmanLPResult,
    CertifiedHarmanLPSolver,
    ExponentPairToHarmanBridge,
    RationalLPDualVerifier,
    certify_buchstab_cell_iv,
    iv_to_outward_fractions,
    linear_sieve_f_iv,
    omega_iv,
    run_certified_harman_sweeps,
)
from hl1_harness.harman_3d_trees import integrate_buchstab_3d
from hl1_harness.harman_lp_4d import integrate_buchstab_4d
from hl1_harness.harman_sieve import (
    buchstab_omega,
    integrate_buchstab_1d,
    integrate_buchstab_2d,
    linear_sieve_f,
)


class TestIntervalEnclosures:
    """Verify outward-rounded mpmath.iv enclosures for omega(u), f(s), and 1D-4D Buchstab cells."""

    @pytest.mark.parametrize("u", [0.5, 1.0, 1.25, 1.75, 2.0, 2.4, 2.7632, 3.0, 3.5, 4.7, 7.2, 15.0])
    def test_omega_iv_encloses_buchstab_omega(self, u: float) -> None:
        enc = omega_iv(iv.mpf([u, u]))
        lo, hi = iv_to_outward_fractions(enc)
        ref = buchstab_omega(u)
        assert float(lo) <= ref + 1e-12
        assert ref <= float(hi) + 1e-12
        if u >= 3.5:
            assert 0.55 <= float(lo) <= float(hi) <= 0.57

    def test_omega_iv_interval_straddling_peak_and_discontinuity(self) -> None:
        # Straddles u = 2 derivative discontinuity and u* ~= 2.76322 peak
        enc = omega_iv(iv.mpf([1.5, 2.9]))
        lo, hi = iv_to_outward_fractions(enc)
        for pt in (1.5, 2.0, 2.5, 2.763222834, 2.9):
            val = buchstab_omega(pt)
            assert float(lo) <= val <= float(hi)
        assert float(hi) >= 1.0 / 1.5 - 1e-9

    @pytest.mark.parametrize("s", [1.5, 2.0, 2.5, 3.5, 4.0, 5.2, 8.5, 15.0])
    def test_linear_sieve_f_iv_encloses_linear_sieve_f(self, s: float) -> None:
        enc = linear_sieve_f_iv(s)
        lo, hi = iv_to_outward_fractions(enc)
        ref = linear_sieve_f(s)
        assert float(lo) <= ref + 1e-10
        assert ref <= float(hi) + 1e-10

    def test_certify_buchstab_cell_iv_1d_to_4d_containment(self) -> None:
        # 1D
        b1 = {"a1_min": 0.15, "a1_max": 0.45}
        enc1 = certify_buchstab_cell_iv(1, b1, subdivisions=(128,))
        ref1 = integrate_buchstab_1d(0.15, 0.45)
        assert enc1.lo <= Fraction(ref1).limit_denominator(10**12) <= enc1.hi
        assert enc1.width < Fraction(1, 10)

        # 2D
        b2 = {"a1_min": 0.15, "a1_max": 0.22, "a2_min": 0.22, "a2_max": 0.35}
        enc2 = certify_buchstab_cell_iv(2, b2, subdivisions=(10, 8))
        ref2 = integrate_buchstab_2d(0.15, 0.22, 0.22, 0.35)
        assert float(enc2.lo) <= ref2 <= float(enc2.hi)

        # 3D
        b3 = {
            "a1_min": 0.10, "a1_max": 0.14,
            "a2_min": 0.14, "a2_max": 0.18,
            "a3_min": 0.18, "a3_max": 0.24,
        }
        enc3 = certify_buchstab_cell_iv(3, b3, subdivisions=(4, 4, 4))
        ref3 = integrate_buchstab_3d(0.10, 0.14, 0.14, 0.18, 0.18, 0.24)
        assert float(enc3.lo) <= ref3 <= float(enc3.hi)

        # 4D
        b4 = {
            "a1_min": 0.08, "a1_max": 0.10,
            "a2_min": 0.10, "a2_max": 0.12,
            "a3_min": 0.12, "a3_max": 0.14,
            "a4_min": 0.14, "a4_max": 0.18,
        }
        enc4 = certify_buchstab_cell_iv(4, b4, subdivisions=(3, 3, 3, 3))
        ref4 = integrate_buchstab_4d(0.08, 0.10, 0.10, 0.12, 0.12, 0.14, 0.14, 0.18)
        assert float(enc4.lo) <= ref4 <= float(enc4.hi)
        assert enc4.lo > Fraction(0, 1)


class TestExponentPairBridge:
    """Verify exact rational Exponent-Pair -> Short-Interval / Harman LP bridge."""

    def test_bourgain_kim_sarnak_vs_selberg_exact_fractions(self) -> None:
        bridge = ExponentPairToHarmanBridge()
        hull = bridge.get_pareto_hull(max_depth=3)
        assert len(hull) >= 5
        best_mu = bridge.select_best_pair(objective="mu_half", max_depth=3)
        assert best_mu.mu_half_bound <= Fraction(13, 84)

        ks = bridge.derive_short_interval_regime("Bourgain_2017", "21/40", spectral_assumption="kim_sarnak")
        sb = bridge.derive_short_interval_regime("Bourgain_2017", "21/40", spectral_assumption="selberg")

        assert isinstance(ks.type_i_max, Fraction)
        assert isinstance(ks.type_ii_min, Fraction)
        assert isinstance(ks.type_ii_max, Fraction)
        assert ks.derivation_verified and ks.z3_feasible
        assert sb.derivation_verified and sb.z3_feasible
        assert ks.theta_spec == Fraction(7, 64)
        assert sb.theta_spec == Fraction(0, 1)

        # Selberg (theta_spec = 0) strictly widens both Type I and Type II over Kim-Sarnak (7/64)
        assert sb.type_i_max > ks.type_i_max
        assert sb.type_ii_min < ks.type_ii_min
        assert sb.type_ii_max > ks.type_ii_max

    def test_ap_dispersion_and_coupled_harman_solve(self) -> None:
        bridge = ExponentPairToHarmanBridge()
        ap_ks = bridge.derive_ap_dispersion_regime("Bourgain_2017", "13/25", spectral_assumption="kim_sarnak")
        assert ap_ks.z3_feasible and ap_ks.type_ii_feasible
        assert ap_ks.type_ii_min == Fraction(4 * Fraction(13, 25) - 2)
        assert ap_ks.type_ii_max == Fraction(2 - 3 * Fraction(13, 25) - Fraction(7, 64))

        reg, lp_res = bridge.solve_short_interval_coupled(
            "Bourgain_2017", "21/40", spectral_assumption="selberg"
        )
        assert reg.type_ii_feasible
        assert lp_res.prime_detected
        assert lp_res.lp_net_lower_bound > 0.5


class TestRationalLPDualVerifier:
    """Verify exact Fraction primal feasibility projection and dual Farkas repair."""

    def test_repairs_infeasible_primal_and_perturbed_dual(self) -> None:
        verifier = RationalLPDualVerifier()
        c_lo = [Fraction(4, 10), Fraction(3, 10), Fraction(2, 10)]
        c_hi = [Fraction(45, 100), Fraction(35, 100), Fraction(25, 100)]
        chains = [(0, 1), (0, 2)]

        # Intentionally slightly infeasible primal (0.6 + 0.5 = 1.1 > 1.0) and noisy dual
        x_fp = np.array([0.6, 0.5, 0.5], dtype=np.float64)
        y_fp = np.array([0.3, 0.2], dtype=np.float64)

        cert = verifier.project_and_verify(
            c_lo=c_lo, c_hi=c_hi, chains=chains, x_fp=x_fp, y_pack_fp=y_fp
        )
        assert cert.primal_verified is True
        assert cert.dual_verified is True
        assert cert.weak_duality_verified is True
        assert cert.max_chain_sum <= Fraction(1, 1)
        assert cert.min_dual_slack >= Fraction(0, 1)
        assert cert.primal_obj_lo <= cert.dual_obj_hi
        assert cert.duality_gap == cert.dual_obj_hi - cert.primal_obj_lo


class TestCertifiedHarmanSweeps:
    """End-to-end interval-certified & rational-dual-verified tests across all 3 prime problems."""

    def test_short_interval_bhp_hbi_and_bourgain_coupled(self) -> None:
        solver = CertifiedHarmanLPSolver()

        hbi = solver.certify_short_interval("HeathBrown_Iwaniec_1979", 0.55)
        bhp = solver.certify_short_interval("Baker_Harman_Pintz_2001", 0.525)
        _, b_ks = solver.certify_exponent_pair_short_interval(
            "Bourgain_2017", "21/40", spectral_assumption="kim_sarnak"
        )
        _, b_sb = solver.certify_exponent_pair_short_interval(
            "Bourgain_2017", "21/40", spectral_assumption="selberg"
        )

        for res in (hbi, bhp, b_ks, b_sb):
            assert isinstance(res, CertifiedHarmanLPResult)
            assert res.primal_verified is True
            assert res.dual_verified is True
            assert res.weak_duality_verified is True
            assert res.prime_certified is True
            assert res.certified_net_lo > Fraction(0, 1)
            assert res.certified_net_lo <= res.certified_net_hi
            assert res.duality_gap >= Fraction(0, 1)
            assert res.certified_net_lo_float <= res.float_lp_net <= res.certified_net_hi_float

        # Selberg spectral assumption strictly improves over Kim-Sarnak
        assert b_sb.certified_net_lo > b_ks.certified_net_hi

    def test_chen_p2_strictly_positive_certified(self) -> None:
        solver = CertifiedHarmanLPSolver()
        chen_bv = solver.certify_chen_p2("unconditional_BV", 0.50, sieve_alpha=0.15)
        chen_bfi = solver.certify_chen_p2("BFI_bilinear", 0.52, sieve_alpha=0.125)

        for res in (chen_bv, chen_bfi):
            assert res.primal_verified is True
            assert res.dual_verified is True
            assert res.weak_duality_verified is True
            assert res.prime_certified is True
            assert res.certified_net_lo > Fraction(0, 1)
            assert res.certified_net_lo_float <= res.float_lp_net <= res.certified_net_hi_float

        # BFI dispersion with 4D LP gain strictly improves over unconditional BV
        assert chen_bfi.certified_net_lo > chen_bv.certified_net_hi

    def test_twin_primes_parity_barrier_dual_certified(self) -> None:
        solver = CertifiedHarmanLPSolver()
        twin_bv = solver.certify_twin_primes("unconditional_BV", 0.50, sieve_alpha=0.08)
        twin_bfi = solver.certify_twin_primes("BFI_bilinear", 0.52, sieve_alpha=0.08)

        for res in (twin_bv, twin_bfi):
            assert res.primal_verified is True
            assert res.dual_verified is True
            assert res.weak_duality_verified is True
            assert res.prime_certified is False
            assert res.parity_barrier_certified is True
            assert res.certified_net_hi < Fraction(0, 1)
            assert res.certified_net_lo_float <= res.float_lp_net <= res.certified_net_hi_float

        # JSON serialization check
        payload = json.dumps(twin_bfi.to_dict())
        parsed = json.loads(payload)
        assert parsed["primal_verified"] is True
        assert parsed["dual_verified"] is True
        assert parsed["certified_net_hi_float"] < 0.0
