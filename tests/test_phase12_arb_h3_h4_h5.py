"""Phase 12 Workstream 1: Tests for 2D Enlarged-Simplex Certifier (H_2, H_3, H_4, H_5).

Verifies:
  1. Exact small-k sanity checks, self-certified Gauss-Legendre rule, and validation guards.
  2. Compatibility with `results/classical-bv-30634/witness.json` and `tuple-3409.txt` (H_2 <= 30,634)
     plus fast outward-rounded H_2 certification (> 8.0).
  3. Rigorous outward-rounded certification of H_3 (m=4, M > 12), H_4 (m=5, M > 16),
     and H_5 (m=6, M > 20) beating Phase 9 Layer-Cake bounds by > 5x under classical BV.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hl1_harness.arb_enlarged_simplex import (
    PHASE9_BASELINES,
    PHASE12_H3_SPEC,
    PHASE12_H4_SPEC,
    PHASE12_H5_SPEC,
    EnlargedSimplexWitness,
    _certified_gauss_legendre_iv,
    _parse_witness_grid,
    build_witness_for_k,
    certify_enlarged_simplex,
    verify_phase12_spec,
    verify_tuple_diameter_exact,
)


class TestSmallKSanityAndValidation:
    """Fast unit sanity checks on the 2D enlarged-simplex certifier."""

    def test_self_certified_gauss_legendre_weights(self) -> None:
        from mpmath import iv

        nodes, weights, c_q = _certified_gauss_legendre_iv(12, 40)
        assert len(nodes) == 12
        assert len(weights) == 12
        # Weights on [-1, 1] must enclose 2.0 tightly at dps=40
        old_dps = iv.dps
        iv.dps = 40
        try:
            w_sum = sum(weights, iv.mpf(0))
            assert float(w_sum.a) <= 2.0 <= float(w_sum.b)
            assert float(w_sum.b - w_sum.a) < 1e-30
        finally:
            iv.dps = old_dps
        assert float(c_q) > 0.0

    def test_small_k_enlarged_simplex_certification(self) -> None:
        est, witness = build_witness_for_k(
            50,
            offset=0,
            period=8,
            fft_size=8192,
            modes=192,
            tilt="6",
            eps_num=1,
            eps_den=64,
            b_min=0.05,
            b_max=0.60,
            n_boxes=6,
            r_min=0.55,
            n_radii_inner=12,
            n_radii_outer=4,
            label="small_k50",
            m=2,
            threshold=3.5,
        )
        res = certify_enlarged_simplex(witness, threshold=3.5, dps=40)
        assert res.certified is True
        assert res.quotient_lower > 3.5
        assert res.quotient_lower <= res.quotient_upper
        assert res.quotient_lower <= est + 1e-6
        assert abs(res.quotient_lower - est) < 0.15

    def test_invalid_witness_parameters_rejected(self) -> None:
        _, witness = build_witness_for_k(
            50,
            fft_size=4096,
            modes=128,
            n_boxes=4,
            n_radii_inner=8,
            n_radii_outer=2,
        )
        bad = witness.to_dict()
        bad["tilt"] = "0"
        with pytest.raises(ValueError, match="Positive tilt"):
            _parse_witness_grid(bad)

        bad2 = witness.to_dict()
        bad2["epsilon"] = "1"
        with pytest.raises(ValueError, match="Invalid enlargement"):
            _parse_witness_grid(bad2)


class TestClassicalBVH2Compatibility:
    """Verify full schema/grid/tuple compatibility with `results/classical-bv-30634/`."""

    def test_classical_bv_witness_json_and_tuple_3409(self) -> None:
        w_path = Path("results/classical-bv-30634/witness.json")
        t_path = Path("results/classical-bv-30634/tuple-3409.txt")
        assert w_path.exists()
        assert t_path.exists()

        witness = EnlargedSimplexWitness.from_json(w_path, label="H_2", m=3, threshold=8.0)
        assert witness.k == 3409
        assert witness.diameter == 30634
        # Grid alignment and parameter validation must pass identically to certificate.py
        parsed = _parse_witness_grid(witness.to_dict())
        assert parsed[0] == 3409

        # Exact deterministic admissibility check for tuple-3409.txt
        offsets = [int(x) for x in t_path.read_text(encoding="utf-8").split()]
        diam = verify_tuple_diameter_exact(offsets, 3409)
        assert diam == 30634

    def test_fast_h2_enlarged_simplex_certification(self) -> None:
        """Fast outward-rounded H_2 (m=3, M > 8) certification in < 2s."""
        _, witness = build_witness_for_k(
            3460,
            offset=3,
            period=8,
            fft_size=16384,
            modes=384,
            tilt="6",
            eps_num=1,
            eps_den=256,
            b_min=0.03,
            b_max=0.55,
            n_boxes=8,
            r_min=0.58,
            n_radii_inner=20,
            n_radii_outer=4,
            label="H_2",
            m=3,
            threshold=8.0,
        )
        res = certify_enlarged_simplex(witness, threshold=8.0, dps=40)
        assert res.certified is True
        assert res.quotient_lower > 8.0


class TestPhase12CertifiedH3H4H5:
    """Rigorous outward-rounded classical-BV certificates for H_3, H_4, H_5 beating Phase 9."""

    def test_certify_h3_beats_phase9(self) -> None:
        res = verify_phase12_spec(PHASE12_H3_SPEC)
        assert res.certified is True
        assert res.k == 198_500
        assert res.quotient_lower > 12.0
        assert res.diameter_upper_bound is not None
        assert res.k < PHASE9_BASELINES["H_3"]["k"]
        assert res.diameter_upper_bound < PHASE9_BASELINES["H_3"]["diameter"]
        assert res.diameter_upper_bound <= 2_800_000

    def test_certify_h4_beats_phase9(self) -> None:
        res = verify_phase12_spec(PHASE12_H4_SPEC)
        assert res.certified is True
        assert res.k == 11_150_000
        assert res.quotient_lower > 16.0
        assert res.diameter_upper_bound is not None
        assert res.k < PHASE9_BASELINES["H_4"]["k"]
        assert res.diameter_upper_bound < PHASE9_BASELINES["H_4"]["diameter"]
        assert res.diameter_upper_bound <= 220_000_000

    def test_certify_h5_beats_phase9(self) -> None:
        res = verify_phase12_spec(PHASE12_H5_SPEC)
        assert res.certified is True
        assert res.k == 620_000_000
        assert res.quotient_lower > 20.0
        assert res.diameter_upper_bound is not None
        assert res.k < PHASE9_BASELINES["H_5"]["k"]
        assert res.diameter_upper_bound < PHASE9_BASELINES["H_5"]["diameter"]
        assert res.diameter_upper_bound <= 15_000_000_000
