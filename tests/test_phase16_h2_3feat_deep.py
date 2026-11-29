"""Phase 16 Track 1 verification suite: Deep 3-Feature Classical-BV H_2 <= 30,582 (k = 3,404).

Verifies the new unconditional classical Bombieri-Vinogradov (theta < 1/2) H_2 record:
  - Deterministic admissibility of `results/classical-bv-30634/tuple-3409.txt[5:3409]`
    (k = 3,404, diameter = 30,582 < 30,606 < 30,628 < 30,634, 0 blocking primes).
  - Live 100% outward-rounded `mpmath.iv` (dps = 40, h = 1/16384, modes = 640, M = 22 boxes,
    P = 253 order-statistic pairs, N_R = 119 radii) certification of M_{3404, 9/2048} > 8.0.
  - Exact rational grid alignment, progression monotonicity, honest k = 3,403 continuum floor
    record, and adversarial tamper rejection.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest

from hl1_harness.arb_enlarged_simplex import verify_tuple_diameter_exact
from hl1_harness.h2_3feat_deep import (
    H2_BV_30574_K3403_FLOOR_PROBE,
    H2_BV_30582_K3404_DEEP_SPEC,
    certify_3feat_enlarged_simplex,
    certify_h2_bv_30582,
    get_phase16_deep_3feat_progression,
    load_h2_bv_30582_witness,
)
from hl1_harness.h2_kaioken_pusher import load_classical_bv_subtuple
from hl1_harness.large_k_tuples import verify_admissible_large_k


def test_k3404_subtuple_beats_30606_deterministically() -> None:
    """Narrowest contiguous 3,404-subtuple of tuple-3409.txt is admissible with diam = 30,582."""
    sub, diam, start_idx = load_classical_bv_subtuple(3404)
    assert len(sub) == 3404
    assert sub[0] == 0
    assert diam == 30582
    assert start_idx == 5
    assert diam < 30606 < 30628 < 30634

    # Double-check with both independent deterministic admissibility verifiers.
    assert verify_tuple_diameter_exact(sub, 3404) == 30582
    admissible, blocking = verify_admissible_large_k(sub)
    assert admissible is True
    assert blocking == []


def test_h2_bv_30582_k3404_live_iv_certification() -> None:
    """Live 100% outward-rounded mpmath.iv certification of Classical-BV H_2 <= 30,582 (k = 3,404)."""
    res = certify_h2_bv_30582(dps=40)
    assert res.k == H2_BV_30582_K3404_DEEP_SPEC["k"] == 3404
    assert res.diameter == 30582
    assert res.diameter < H2_BV_30582_K3404_DEEP_SPEC["baseline_phase15_diameter"] == 30606
    assert res.diameter < res.baseline_phase13_diameter == 30628
    assert res.diameter < res.baseline_30634_diameter == 30634
    assert res.admissible is True
    assert res.blocking_primes == []
    assert Fraction(res.epsilon) == Fraction(9, 2048)
    assert res.n_boxes == 22
    assert res.n_pairs == 253
    assert res.n_radii == 119
    assert res.backend == "iv_3feat"
    assert res.dps == 40
    assert res.sieve_certified is True
    assert math.isfinite(res.quotient_lower)
    assert res.quotient_lower > 8.00009
    assert res.quotient_upper >= res.quotient_lower
    assert res.theta_min_certified < 0.5
    assert res.theta_max_allowed > 0.5


def test_k3404_witness_grid_and_progression_metadata() -> None:
    """Validate exact rational grid alignment, height shape, progression, and honest k=3,403 floor."""
    w = load_h2_bv_30582_witness()
    assert w.k == 3404
    assert w.A == 27709
    assert w.offset == 6
    assert w.period == 10
    assert w.fft_size == 10 * 16384
    assert w.modes == 640
    assert len(w.boxes) == 22
    assert len(w.radii) == 119
    assert len(w.heights) == 253
    assert all(len(row) == 119 and all(v >= 0 for v in row) for row in w.heights)

    prog = get_phase16_deep_3feat_progression()
    certified_diams = [e.diameter for e in prog if e.certified]
    assert certified_diams == [30634, 30628, 30612, 30606, 30582]
    assert certified_diams == sorted(certified_diams, reverse=True)
    assert all(e.quotient_lower > 8.0 for e in prog if e.certified)

    # Honest k=3,403 continuum-floor probe is explicitly marked non-certified (< 8.0).
    assert H2_BV_30574_K3403_FLOOR_PROBE["k"] == 3403
    assert H2_BV_30574_K3403_FLOOR_PROBE["certified"] is False
    assert H2_BV_30574_K3403_FLOOR_PROBE["best_m24_nr129_inv_h_32768_modes_768_iv_lower"] < 8.0


def test_k3404_tampered_witness_rejected() -> None:
    """Certifier strictly rejects negative heights and misaligned rational grid cutoffs."""
    w = load_h2_bv_30582_witness()
    bad_h = [list(row) for row in w.heights]
    bad_h[10][5] = -7
    with pytest.raises(ValueError, match="Invalid 3-feature heights"):
        certify_3feat_enlarged_simplex(replace(w, heights=bad_h))

    bad_b = list(w.boxes)
    bad_b[0] = "1/7"
    with pytest.raises(ValueError, match="Misaligned grid"):
        certify_3feat_enlarged_simplex(replace(w, boxes=bad_b))
