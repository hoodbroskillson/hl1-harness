"""Phase 16 Track 2: Tests for 3-Feature (M_1, M_2, S) + Exact Periodized-DFT Pair-Penalty Engine."""

from __future__ import annotations

from fractions import Fraction

import pytest

from hl1_harness.arb_enlarged_simplex import build_witness_for_k, verify_tuple_diameter_exact
from hl1_harness.dft_pair_penalty import certify_dft_pair_penalty_iv, extend_admissible_tuple
from hl1_harness.h2_3407_pusher import (
    certify_3feat_enlarged_simplex,
    embed_2d_witness_to_3feat,
)
from hl1_harness.h2_3feat_dft_pair import (
    certify_3feat_dft_pair_penalty_iv,
    certify_classical_bv_3feat_pair_trim,
    top2_category,
)
from hl1_harness.pair_penalty_sieve import count_long_pairs, load_tuple_3409


def test_top2_category_exact_markov_closure() -> None:
    """Exhaustively verify top2_category against sorting {m1, m2, bu, bv}."""
    M = 6
    for m1 in range(M):
        for m2 in range(m1 + 1):
            for bu in range(M):
                for bv in range(M):
                    got = top2_category(m1, m2, bu, bv)
                    exp = tuple(sorted([m1, m2, bu, bv], reverse=True)[:2])
                    assert got == exp


def test_3feat_dft_pair_matches_2d_and_3feat_ref_k54() -> None:
    """Cross-check embedded 2D -> 3-feature witness on k=54 against both 3-feat ref and 2D DFT."""
    _, w2d = build_witness_for_k(
        54,
        A=216,
        offset=0,
        period=8,
        fft_size=16384,
        modes=256,
        tilt="6",
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=8,
        r_min=0.40,
        n_radii_inner=20,
        n_radii_outer=1,
        m=3,
        threshold=4.0,
    )
    w3d = embed_2d_witness_to_3feat(w2d)
    r2d = certify_dft_pair_penalty_iv(w2d, theta=Fraction(95, 100), dps=40)
    r3d_ref = certify_3feat_enlarged_simplex(w3d, threshold=4.0, dps=40)
    r3d = certify_3feat_dft_pair_penalty_iv(
        w3d, theta=Fraction(95, 100), dps=40, psi_grid_target=512
    )

    assert abs(r3d.M_k_lower - r3d_ref.quotient_lower) < 1e-8
    assert 0.0 < r3d.I_k_norm_lower <= r3d.I_k_norm_upper
    assert (r3d.I_k_norm_upper - r3d.I_k_norm_lower) / r3d.I_k_norm_upper < 1e-3
    # Nonnegative 3-feature K_k/I_k upper bound should stay tight relative to 2D DFT bound
    assert 0.95 * r2d.K_over_I_upper <= r3d.K_over_I_upper <= 1.20 * r2d.K_over_I_upper


def test_classical_bv_3feat_pair_live_cert_k3407_beats_30606_and_30600() -> None:
    """Live 100% outward-rounded mpmath.iv certification on k=3,407 beating 30,606 AND 30,600."""
    base = load_tuple_3409()
    res = certify_classical_bv_3feat_pair_trim(3407, base_3409=base, dps=40, psi_grid_target=512)
    c = res.cert
    s = res.sweep

    # Explicit rational classical-BV sieve level strictly < 1/2
    alpha_q = Fraction(c.alpha_str)
    eps_q = Fraction(c.epsilon)
    assert alpha_q < Fraction(1, 2)
    assert alpha_q * (1 + eps_q) < 1

    # Rigorous M_{3407, 9/2048} > 8 and tight 3-feature K_k/I_k upper bound
    assert c.M_k_lower > 8.0005
    assert 0.0 < c.I_k_norm_lower <= c.I_k_norm_upper
    assert 4.0e-6 < c.K_over_I_upper < 6.6e-6
    assert c.max_long_pairs_certified >= 9

    # Beats 30,606 (and 30,600!) under BOTH W-tricked and conservative singular-series bounds
    assert res.admissible_verified is True
    assert s.certified is True
    assert s.certified_H2_wtrick <= 30598
    assert s.certified_H2_wtrick < 30600 < 30606
    assert s.certified_H2_singular_series <= 30600
    assert s.certified_H2_singular_series < 30606
    assert s.long_pairs_at_H2_wtrick <= c.max_long_pairs_certified
    assert s.net_margin_wtrick > 0.0
    assert s.net_margin_ss > 0.0

    # Independent deterministic tuple admissibility + exact long-pair count check
    tup, diam = extend_admissible_tuple(base, 3407)
    assert diam == 30612
    assert verify_tuple_diameter_exact(tup, 3407) == 30612
    assert count_long_pairs(tup, s.certified_H2_wtrick) == s.long_pairs_at_H2_wtrick


def test_soundness_rejects_invalid_params() -> None:
    """Verify strict domain guards on k >= 6 and alpha <= theta."""
    _, w2d = build_witness_for_k(
        54,
        A=216,
        offset=0,
        period=8,
        fft_size=4096,
        modes=128,
        tilt="6",
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=6,
        r_min=0.40,
        n_radii_inner=12,
        n_radii_outer=1,
    )
    w3d = embed_2d_witness_to_3feat(w2d)

    with pytest.raises(ValueError, match="exceeds theta"):
        certify_3feat_dft_pair_penalty_iv(w3d, theta=Fraction(1, 2), alpha=Fraction(3, 5))

    bad_k = w3d.to_dict()
    bad_k["k"] = 5
    with pytest.raises(ValueError, match="Require k >= 6"):
        certify_3feat_dft_pair_penalty_iv(bad_k, theta=Fraction(1, 2))
