"""Phase 15 Track A1 verification suite: Classical-BV H_2 <= 30,606 (k = 3,406) & H_2 <= 30,612 (k = 3,407).

Verifies the 3-feature (max t_i, 2nd-max t_i, sum t_i) enlarged-simplex certifier with:
  1. Deterministic admissibility verification of the narrowest contiguous subtuples of
     `results/classical-bv-30634/tuple-3409.txt` for k = 3,407 (diam 30,612) and k = 3,406 (diam 30,606).
  2. Live 2D-to-3D exact embedding equivalence against `arb_enlarged_simplex.certify_enlarged_simplex`.
  3. Live 100% outward-rounded `mpmath.iv` (dps = 40, h = 1/16384, modes = 768) certification of:
     - k = 3,406, H_2 <= 30,606 < 30,628 < 30,634 (M_{3406, 9/2048} >= 8.000227 > 8)
     - k = 3,407, H_2 <= 30,612 < 30,628 < 30,634 (M_{3407, 9/2048} >= 8.000216 > 8)
  4. Adversarial witness validation (grid misalignment, negative/malformed heights, bad tilt/eps).
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest

from hl1_harness.arb_enlarged_simplex import (
    build_witness_for_k,
    certify_enlarged_simplex,
    verify_tuple_diameter_exact,
)
from hl1_harness.h2_3407_pusher import (
    H2_BV_30606_K3406_SPEC,
    H2_BV_30612_K3407_SPEC,
    _HEIGHTS_K3407_B85,
    certify_3feat_enlarged_simplex,
    certify_h2_bv_30606,
    certify_h2_bv_30612,
    embed_2d_witness_to_3feat,
    load_embedded_3feat_witness,
)
from hl1_harness.h2_kaioken_pusher import load_classical_bv_subtuple
from hl1_harness.large_k_tuples import verify_admissible_large_k


def test_subtuples_beat_30628_deterministically() -> None:
    """Contiguous k=3,407 and k=3,406 subtuples of tuple-3409.txt beat 30,628 with 0 blocking primes."""
    for k, expected_diam, expected_start in ((3407, 30612, 2), (3406, 30606, 2)):
        sub, diam, start_idx = load_classical_bv_subtuple(k)
        assert len(sub) == k
        assert sub[0] == 0
        assert diam == expected_diam
        assert start_idx == expected_start
        assert diam < 30628 < 30634

        # Cross-check with both independent deterministic admissibility verifiers.
        assert verify_tuple_diameter_exact(sub, k) == expected_diam
        admissible, blocking = verify_admissible_large_k(sub)
        assert admissible is True
        assert blocking == []


def test_3feat_matches_2d_exact_embedding_live_iv() -> None:
    """Embedding a 2D witness identically into 3-feature form matches 2D mpmath.iv certification."""
    _, w2d = build_witness_for_k(
        56,
        A=224,
        offset=0,
        period=8,
        fft_size=16384,
        modes=384,
        tilt="6",
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=8,
        r_min=0.40,
        n_radii_inner=20,
        n_radii_outer=1,
        height_scale=10_000,
        label="H_2_EH_2D_embed_check",
        m=3,
        threshold=4.0,
    )
    cert_2d = certify_enlarged_simplex(w2d, threshold=4.0, backend="iv", dps=35)
    w3d = embed_2d_witness_to_3feat(w2d)
    cert_3d = certify_3feat_enlarged_simplex(w3d, threshold=4.0, dps=35)

    assert cert_2d.certified is True
    assert cert_3d.certified is True
    assert cert_3d.n_boxes == len(w2d.boxes)
    assert cert_3d.n_pairs == len(w2d.boxes) * (len(w2d.boxes) + 1) // 2
    assert abs(cert_3d.quotient_lower - cert_2d.quotient_lower) < 5e-3


def test_h2_bv_30606_k3406_live_iv_certification() -> None:
    """Live 100% outward-rounded mpmath.iv certification of Classical-BV H_2 <= 30,606 (k = 3,406)."""
    res = certify_h2_bv_30606(dps=40)
    assert res.k == H2_BV_30606_K3406_SPEC["k"] == 3406
    assert res.diameter == 30606
    assert res.diameter < res.baseline_phase13_diameter == 30628
    assert res.diameter < res.baseline_30634_diameter == 30634
    assert res.admissible is True
    assert res.blocking_primes == []
    assert Fraction(res.epsilon) == Fraction(9, 2048)
    assert res.backend == "iv_3feat"
    assert res.dps == 40
    assert res.sieve_certified is True
    assert math.isfinite(res.quotient_lower)
    assert res.quotient_lower > 8.00022
    assert res.quotient_upper >= res.quotient_lower
    assert res.theta_min_certified < 0.5
    assert res.theta_max_allowed > 0.5


def test_h2_bv_30612_k3407_live_iv_certification() -> None:
    """Live 100% outward-rounded mpmath.iv certification of Classical-BV H_2 <= 30,612 (k = 3,407)."""
    res = certify_h2_bv_30612(dps=40)
    assert res.k == H2_BV_30612_K3407_SPEC["k"] == 3407
    assert res.diameter == 30612
    assert res.diameter < res.baseline_phase13_diameter == 30628
    assert res.diameter < res.baseline_30634_diameter == 30634
    assert res.admissible is True
    assert res.blocking_primes == []
    assert Fraction(res.epsilon) == Fraction(9, 2048)
    assert res.backend == "iv_3feat"
    assert res.dps == 40
    assert res.sieve_certified is True
    assert math.isfinite(res.quotient_lower)
    assert res.quotient_lower > 8.00021
    assert res.quotient_upper >= res.quotient_lower
    assert res.theta_min_certified < 0.5
    assert res.theta_max_allowed > 0.5


def test_3feat_validation_rejects_tampered_witness() -> None:
    """Certifier strictly rejects negative heights, wrong shapes, misaligned grids, and bad params."""
    w = load_embedded_3feat_witness(H2_BV_30612_K3407_SPEC, _HEIGHTS_K3407_B85)

    # 1. Negative height
    bad_h = [list(row) for row in w.heights]
    bad_h[0][0] = -1
    with pytest.raises(ValueError, match="Invalid 3-feature heights"):
        certify_3feat_enlarged_simplex(replace(w, heights=bad_h))

    # 2. Wrong number of pair rows
    with pytest.raises(ValueError, match="Invalid 3-feature heights"):
        certify_3feat_enlarged_simplex(replace(w, heights=w.heights[:-1]))

    # 3. Misaligned grid radius
    bad_r = list(w.radii)
    bad_r[0] = "1/3"
    with pytest.raises(ValueError, match="Misaligned grid"):
        certify_3feat_enlarged_simplex(replace(w, radii=bad_r))

    # 4. Non-positive tilt
    with pytest.raises(ValueError, match="Positive tilt"):
        certify_3feat_enlarged_simplex(replace(w, tilt="0"))

    # 5. Invalid epsilon >= 1
    with pytest.raises(ValueError, match="Invalid enlargement epsilon"):
        certify_3feat_enlarged_simplex(replace(w, epsilon="1"))
