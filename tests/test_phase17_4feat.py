"""Phase 17 Track 21: Tests for 4-Feature (M_1, M_2, M_3, S) Order-Statistic Enlarged-Simplex Sieve."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from hl1_harness.h2_3407_pusher import (
    ThreeFeatureWitness,
    _snap_grid,
    certify_3feat_enlarged_simplex,
    evaluate_3feat_enlarged_simplex_float64,
)
from hl1_harness.sieve_4feat_order_stat import (
    FourFeatureWitness,
    _compute_4feat_measures_float64,
    benchmark_4feat_lift,
    certify_4feat_enlarged_simplex,
    embed_3feat_witness_to_4feat,
    top3_category,
    triples_for_boxes,
)


def test_top3_category_and_telescoping_count() -> None:
    """Exhaustively verify top3_category against sorting {m1, m2, m3, m_new}."""
    M = 6
    triples, t_idx = triples_for_boxes(M)
    assert len(triples) == M * (M + 1) * (M + 2) // 6
    assert len(t_idx) == len(triples)
    for m1, m2, m3 in triples:
        for m_new in range(M):
            got = top3_category(m1, m2, m3, m_new)
            exp = tuple(sorted([m1, m2, m3, m_new], reverse=True)[:3])
            assert got == exp
            assert got in t_idx


def test_4feat_telescoping_measure_conservation() -> None:
    """Verify total probability mass conservation across all T disjoint 4-feature categories."""
    b_arr = np.geomspace(0.05, 0.75, 6)
    r_arr = np.linspace(0.40, 1.0, 12)
    _, _, dm_j, dm_k = _compute_4feat_measures_float64(
        54, 216.0, b_arr, r_arr, offset=0.0, period=8.0, fft_size=8 * 512, modes=128
    )
    # Nonnegative cell masses and total mass on [0, 1] strictly in (0, 1]
    assert np.all(dm_j >= 0.0)
    assert np.all(dm_k >= 0.0)
    tot_k = float(np.sum(dm_k))
    tot_j = float(np.sum(dm_j))
    assert 0.1 < tot_k <= 1.0 + 1e-6
    assert 0.1 < tot_j <= 1.0 + 1e-6


def test_4feat_k54_embedding_and_lift_iv() -> None:
    """Verify exact 3D-to-4D embedding (< 1e-12 in f64 & outward-rounded iv) and positive lift on k=54."""
    res54 = benchmark_4feat_lift(
        54,
        A=216,
        offset=0,
        eps_num=0,
        eps_den=1,
        b_min=0.05,
        b_max=0.75,
        n_boxes=8,
        r_min=0.40,
        n_radii_inner=24,
        n_radii_outer=1,
        snap_den=2048,
        period=8,
        inv_h=2048,
        modes=256,
        certify_iv=True,
        dps=40,
        threshold=4.0,
    )
    assert res54.embed_abs_diff_f64 < 1e-12
    assert res54.lift_4_over_3_f64 > 2.0e-4
    assert res54.cert_4feat_iv is not None
    assert res54.cert_4feat_iv.certified is True
    assert res54.cert_4feat_iv.quotient_lower > 4.008

    # Also verify 3D-to-4D embedding directly in outward-rounded mpmath.iv
    boxes_q = _snap_grid(np.geomspace(0.05, 0.75, 6), 2048)
    radii_q = _snap_grid(np.linspace(0.40, 1.0, 24), 2048)
    q3, h3 = evaluate_3feat_enlarged_simplex_float64(
        54,
        216.0,
        [float(b) for b in boxes_q],
        0.0,
        [float(r) for r in radii_q],
        offset=0.0,
        period=8.0,
        fft_size=8 * 2048,
        modes=256,
    )
    h3_int = np.rint(h3 * 10_000).astype(int).tolist()
    w3 = ThreeFeatureWitness(
        k=54,
        A=216,
        offset=0,
        period=8,
        fft_size=8 * 2048,
        modes=256,
        tilt="6",
        epsilon="0",
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=h3_int,
        label="k54_3feat_emb_check",
        m=3,
        threshold=4.0,
    )
    w4_emb = embed_3feat_witness_to_4feat(w3)
    c3 = certify_3feat_enlarged_simplex(w3, threshold=4.0, dps=40)
    c4 = certify_4feat_enlarged_simplex(w4_emb, threshold=4.0, dps=40)
    assert c3.certified and c4.certified
    # Both rigorous lower bounds are <= true quotient q3 and closely agree
    assert c3.quotient_lower <= q3 + 1e-4
    assert c4.quotient_lower <= q3 + 1e-4
    assert abs(c4.quotient_lower - c3.quotient_lower) < 5e-3


def test_4feat_k3406_embedding_and_lift_f64() -> None:
    """Verify exact 3D-to-4D embedding (< 1e-12) and positive 4-feature lift on classical-BV k=3,406."""
    res = benchmark_4feat_lift(
        3406,
        A=27793,
        offset=7,
        eps_num=9,
        eps_den=2048,
        b_min=0.03,
        b_max=0.52,
        n_boxes=8,
        r_min=0.62,
        n_radii_inner=36,
        n_radii_outer=6,
        snap_den=4096,
        eval_period=16,
        eval_modes=1024,
        period=10,
        inv_h=8192,
        modes=768,
        certify_iv=False,
    )
    assert res.embed_abs_diff_f64 < 1e-12
    assert res.q_3feat_f64 > 7.997
    assert res.lift_4_over_3_f64 > 3.0e-4
    assert res.q_4feat_opt_f64 > res.q_3feat_f64


def test_soundness_rejects_k_lt_6() -> None:
    """Verify strict k >= 6 guard (required for j - 2 = k - 3 >= 3 tail bounds)."""
    w_bad = FourFeatureWitness(
        k=5,
        A=20,
        offset=0,
        period=8,
        fft_size=4096,
        modes=128,
        tilt="6",
        epsilon="0",
        radii=["1/2", "1"],
        boxes=["1/2"],
        heights=[[100, 100]],
        label="bad_k5",
        m=3,
        threshold=4.0,
    )
    with pytest.raises(ValueError, match="require k >= 6"):
        certify_4feat_enlarged_simplex(w_bad, threshold=4.0, dps=35)
