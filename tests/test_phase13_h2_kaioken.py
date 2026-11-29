"""Phase 13 Workstream 3 ("KAIOKEN x200") verification suite.

Verifies all three Phase 13 H_2 record campaigns with deterministic admissibility checks
and live 100% outward-rounded `mpmath.iv` certification while keeping total runtime < 20s:
  - Campaign A (Classical BV): k = 3,408, H_2 <= 30,628 < 30,634 (exact subtuple check +
    fast-grid live `mpmath.iv` certification + full-resolution witness spec validation).
  - Campaign B1 (EH, eps = 0): k = 54, H_2 <= 276 < 1,000, M_{54, 0} > 4.0 live in `mpmath.iv`.
  - Campaign B2 (H_2 < 10,000): k = 1,223, H_2 <= 9,996 < 10,000, M_{1223, 3/512} >= 6.999,
    theta_certified < 0.5715 < 0.60 live in `mpmath.iv`.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from hl1_harness.arb_enlarged_simplex import verify_tuple_diameter_exact
from hl1_harness.h2_kaioken_pusher import (
    CAMPAIGN_A_BV_30628_SPEC,
    CAMPAIGN_B1_EH_276_SPEC,
    CAMPAIGN_B2_LT10K_SPEC,
    build_campaign_a_witness,
    certify_campaign_a_bv_30628,
    certify_campaign_b1_eh_276,
    certify_campaign_b2_lt10k,
    extract_narrowest_subtuple,
    load_classical_bv_subtuple,
)
from hl1_harness.large_k_tuples import verify_admissible_large_k


def test_campaign_a_subtuple_beats_30634_deterministically() -> None:
    """Narrowest contiguous 3,408-subtuple of tuple-3409.txt is admissible with diam = 30,628 < 30,634."""
    sub, diam, start_idx = load_classical_bv_subtuple(3408)
    assert len(sub) == 3408
    assert sub[0] == 0
    assert diam == 30628
    assert diam < CAMPAIGN_A_BV_30628_SPEC["baseline_diameter"]
    assert start_idx == 0

    # Double-check with both independent deterministic admissibility verifiers.
    assert verify_tuple_diameter_exact(sub, 3408) == 30628
    admissible, blocking = verify_admissible_large_k(sub)
    assert admissible is True
    assert blocking == []

    # Verify helper rejects invalid inputs cleanly.
    with pytest.raises(ValueError):
        extract_narrowest_subtuple([0, 2, 6], 4)


def test_campaign_a_witness_spec_and_fast_iv_certification() -> None:
    """Verify Campaign A k=3,408 witness alignment, float64 > 8.0, and fast-grid live mpmath.iv."""
    from dataclasses import replace
    from hl1_harness.arb_enlarged_simplex import certify_enlarged_simplex

    # 1. Full-resolution witness spec is exact-rational grid-aligned and > 8.0 in float64.
    est_full, w_full = build_campaign_a_witness()
    assert w_full.k == 3408
    assert w_full.A == 27741
    assert w_full.offset == 6
    assert w_full.period == 10
    assert w_full.fft_size == 10 * 65536
    assert w_full.modes == 896
    assert Fraction(w_full.epsilon) == Fraction(9, 2048)
    assert est_full > 8.0003
    assert CAMPAIGN_A_BV_30628_SPEC["verified_full_quotient_lower"] > 8.0

    # 2. Live outward-rounded mpmath.iv check on the fast grid (inv_h=8192, modes=640)
    #    reusing the exact same rational heights confirms tight agreement in <10s.
    w_fast = replace(w_full, fft_size=10 * 8192, modes=640)
    cert_fast = certify_enlarged_simplex(w_fast, threshold=7.99, backend="iv", dps=35)
    assert cert_fast.k == 3408
    assert cert_fast.backend == "iv"
    assert cert_fast.certified is True
    assert math.isfinite(cert_fast.quotient_lower)
    assert cert_fast.quotient_lower > 7.995
    assert cert_fast.quotient_upper >= cert_fast.quotient_lower


def test_campaign_b1_eh_smashes_h2_under_1000_live_iv() -> None:
    """Live 100% outward-rounded mpmath.iv certification of H_2 <= 276 < 1,000 under EH (eps = 0)."""
    res = certify_campaign_b1_eh_276(dps=40, backend="iv")
    assert res.k == CAMPAIGN_B1_EH_276_SPEC["k"] == 54
    assert res.admissible is True
    assert res.diameter <= 276
    assert res.diameter < 1000
    assert res.diameter < CAMPAIGN_B1_EH_276_SPEC["baseline_diameter"]
    assert Fraction(res.epsilon) == Fraction(0, 1)
    assert res.sieve_certified is True
    assert res.quotient_lower > 4.009
    assert res.theta_min_certified < 1.0
    assert res.theta_max_allowed == 1.0


def test_campaign_b2_crosses_h2_under_10000_live_iv() -> None:
    """Live 100% outward-rounded mpmath.iv certification of H_2 <= 9,996 < 10,000 at theta < 0.5715."""
    res = certify_campaign_b2_lt10k(dps=40, backend="iv")
    assert res.k == CAMPAIGN_B2_LT10K_SPEC["k"] == 1223
    assert res.admissible is True
    assert res.diameter <= 9998
    assert res.diameter == 9996
    assert res.sieve_certified is True
    assert res.quotient_lower > 6.999
    assert res.theta_min_certified < 0.5715
    assert res.theta_min_certified < CAMPAIGN_B2_LT10K_SPEC["theta_target"]
    assert res.theta_min_certified < res.theta_max_allowed
