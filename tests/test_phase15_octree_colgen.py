"""Phase 15 Track C2 Tests: 5D Adaptive Buchstab Octree Coupled into Dual-Price Column-Generation LP."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest

from hl1_harness.harman_5d_adaptive import (
    BHP_5PRIME_BENCHMARK_CONFIGS,
    integrate_buchstab_5d,
)
from hl1_harness.lean_buchstab_audit import BuchstabCellSpec, HostileHarmanAuditor
from hl1_harness.octree_colgen_5d import (
    OctreeColGen5DSolver,
    certify_and_audit_octree_colgen_5d,
    certify_buchstab_5d_iv,
    certify_buchstab_cell_nd_iv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "phase15" / "octree_colgen_5d_report.md"


# ---------------------------------------------------------------------------
# 1. Outward-Rounded `mpmath.iv` 5D Buchstab Enclosure Tests
# ---------------------------------------------------------------------------


def test_certify_buchstab_5d_iv_interior_enclosure() -> None:
    """Strictly interior 5D box must have positive lo <= quad <= hi in exact Fractions."""
    bounds = {
        "a1_min": 0.06,
        "a1_max": 0.08,
        "a2_min": 0.08,
        "a2_max": 0.10,
        "a3_min": 0.10,
        "a3_max": 0.12,
        "a4_min": 0.12,
        "a4_max": 0.14,
        "a5_min": 0.14,
        "a5_max": 0.18,
    }
    enc = certify_buchstab_5d_iv(bounds, subdivisions=(2, 2, 2, 2, 2))
    quad = integrate_buchstab_5d(
        bounds["a1_min"],
        bounds["a1_max"],
        bounds["a2_min"],
        bounds["a2_max"],
        bounds["a3_min"],
        bounds["a3_max"],
        bounds["a4_min"],
        bounds["a4_max"],
        bounds["a5_min"],
        bounds["a5_max"],
        n_nodes=8,
    )
    assert isinstance(enc.lo, Fraction)
    assert isinstance(enc.hi, Fraction)
    assert enc.dim == 5
    assert enc.n_interior_boxes > 0
    assert Fraction(0, 1) < enc.lo <= enc.hi
    assert float(enc.lo) - 1e-6 <= quad <= float(enc.hi) + 1e-6


def test_certify_buchstab_5d_iv_boundary_and_empty_boxes() -> None:
    """Boundary-straddling box encloses quad safely; simplex-infeasible box returns [0, 0]."""
    straddling = {
        "a1_min": 0.075,
        "a1_max": 0.10,
        "a2_min": 0.075,
        "a2_max": 0.11,
        "a3_min": 0.08,
        "a3_max": 0.12,
        "a4_min": 0.09,
        "a4_max": 0.14,
        "a5_min": 0.10,
        "a5_max": 0.20,
    }
    enc = certify_buchstab_cell_nd_iv(5, straddling, subdivisions=(2, 2, 2, 2, 2))
    quad = integrate_buchstab_5d(
        straddling["a1_min"],
        straddling["a1_max"],
        straddling["a2_min"],
        straddling["a2_max"],
        straddling["a3_min"],
        straddling["a3_max"],
        straddling["a4_min"],
        straddling["a4_max"],
        straddling["a5_min"],
        straddling["a5_max"],
        n_nodes=8,
    )
    assert Fraction(0, 1) <= enc.lo <= enc.hi
    assert float(enc.lo) - 1e-6 <= quad <= float(enc.hi) + 1e-6

    # Infeasible 5D box: 6 * a1_min = 1.2 > 1
    infeasible = {
        "a1_min": 0.20,
        "a1_max": 0.25,
        "a2_min": 0.20,
        "a2_max": 0.25,
        "a3_min": 0.20,
        "a3_max": 0.25,
        "a4_min": 0.20,
        "a4_max": 0.25,
        "a5_min": 0.20,
        "a5_max": 0.25,
    }
    enc_empty = certify_buchstab_5d_iv(infeasible)
    assert enc_empty.lo == Fraction(0, 1)
    assert enc_empty.hi == Fraction(0, 1)


# ---------------------------------------------------------------------------
# 2. Active 5D-Coupled LP Lift & Exact Certification (BHP 5-Prime Narrow Type II)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfg_idx", [0, 2])
def test_active_5d_coupled_lp_lift_certified_and_audited(cfg_idx: int) -> None:
    """5D octree-coupled ColGen LP must generate legal 5D columns and certify positive 5D lift."""
    cfg = BHP_5PRIME_BENCHMARK_CONFIGS[cfg_idx]
    solver = OctreeColGen5DSolver(max_rounds=6, top_k_split=10)

    fast_subs = {2: (4, 4), 3: (2, 2, 2), 4: (2, 2, 2, 2), 5: (2, 2, 2, 2, 2)}
    r4 = solver.solve_custom_short_interval(
        regime=cfg["label"],
        theta=cfg["theta"],
        sieve_alpha=cfg["sieve_alpha"],
        type_i_max=cfg["type_i_max"],
        t_min=cfg["t_min"],
        t_max=cfg["t_max"],
        max_dim=4,
    )
    c4 = certify_and_audit_octree_colgen_5d(
        r4, active_subdivisions=fast_subs, loss_subdivisions=32
    )

    r5 = solver.solve_custom_short_interval(
        regime=cfg["label"],
        theta=cfg["theta"],
        sieve_alpha=cfg["sieve_alpha"],
        type_i_max=cfg["type_i_max"],
        t_min=cfg["t_min"],
        t_max=cfg["t_max"],
        max_dim=5,
    )
    c5 = certify_and_audit_octree_colgen_5d(
        r5, active_subdivisions=fast_subs, loss_subdivisions=32
    )

    assert r5.monotone_verified
    assert r5.disjointness_verified
    assert c5.n_vars_by_dim[5] > 0
    assert c5.primal_verified
    assert c5.dual_verified
    assert c5.weak_duality_verified
    assert c5.hostile_audit_passed
    assert all(c5.audit_verdict.checks.values())
    assert c5.certified_gain_by_dim_lo[5] > Fraction(0, 1)
    assert c5.certified_net_lo > c4.certified_net_lo
    assert c5.certified_net_lo <= c5.certified_net_hi


# ---------------------------------------------------------------------------
# 3. Short-Interval Regimes Across theta in [0.515, 0.535] (BHP, BHP+GM, DH)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _cached_short_interval(regime: str, theta: float):
    solver = OctreeColGen5DSolver(max_rounds=4, top_k_split=8)
    res = solver.solve_short_interval(regime, theta, max_dim=5)
    cert = certify_and_audit_octree_colgen_5d(
        res,
        active_subdivisions={2: (4, 4), 3: (2, 2, 2), 4: (2, 2, 2, 2), 5: (2, 2, 2, 2, 2)},
        loss_subdivisions=32,
    )
    return res, cert


@pytest.mark.parametrize(
    ("regime", "theta"),
    [
        ("Baker_Harman_Pintz_2001", 0.515),
        ("Baker_Harman_Pintz_2001", 0.525),
        ("Baker_Harman_Pintz_2001", 0.535),
        ("BHP_plus_Guth_Maynard_2024", 0.515),
        ("BHP_plus_Guth_Maynard_2024", 0.525),
        ("BHP_plus_Guth_Maynard_2024", 0.535),
        ("Density_Hypothesis_ceiling", 0.515),
        ("Density_Hypothesis_ceiling", 0.525),
        ("Density_Hypothesis_ceiling", 0.535),
    ],
)
def test_short_interval_regimes_certified_and_audited(regime: str, theta: float) -> None:
    """BHP, BHP+GM, and Density Hypothesis across [0.515, 0.535] certify net_lo > 0 with Farkas + Hostile audit."""
    res, cert = _cached_short_interval(regime, theta)

    assert res.monotone_verified
    assert res.disjointness_verified
    assert cert.primal_verified
    assert cert.dual_verified
    assert cert.weak_duality_verified
    assert cert.hostile_audit_passed
    assert cert.prime_certified
    assert cert.certified_net_lo > Fraction(0, 1)
    assert cert.certified_net_lo <= cert.certified_net_hi
    assert cert.max_primal_chain_sum <= Fraction(1, 1)
    assert cert.min_dual_slack >= Fraction(0, 1)


def test_regime_hierarchy_ordering_at_bhp_0525() -> None:
    """At theta = 0.525, certified net lower bound respects BHP < BHP+GM < Density Hypothesis."""
    _, c_bhp = _cached_short_interval("Baker_Harman_Pintz_2001", 0.525)
    _, c_gm = _cached_short_interval("BHP_plus_Guth_Maynard_2024", 0.525)
    _, c_dh = _cached_short_interval("Density_Hypothesis_ceiling", 0.525)
    assert c_bhp.certified_net_lo < c_gm.certified_net_lo < c_dh.certified_net_lo


# ---------------------------------------------------------------------------
# 4. Twin Primes Parity-Honesty & Hostile Auditor Tamper Resistance
# ---------------------------------------------------------------------------


def test_twin_primes_5d_parity_honesty() -> None:
    """5D octree-coupled ColGen LP must NEVER breach the parity barrier on Twin Primes."""
    solver = OctreeColGen5DSolver(max_rounds=4, top_k_split=8)
    res = solver.solve_twin_primes("BFI_bilinear", 0.52, sieve_alpha=0.08, max_dim=5)
    cert = certify_and_audit_octree_colgen_5d(res, loss_subdivisions=48)

    assert res.monotone_verified
    assert res.disjointness_verified
    assert cert.primal_verified
    assert cert.dual_verified
    assert cert.weak_duality_verified
    assert cert.hostile_audit_passed
    assert cert.parity_barrier_certified
    assert not cert.prime_certified
    assert cert.certified_net_hi < Fraction(0, 1)


def test_hostile_auditor_rejects_tampered_5d_packing() -> None:
    """HostileHarmanAuditor must reject double-counted 5D weights (w_4d + w_5d > 1)."""
    auditor = HostileHarmanAuditor()
    verdict = auditor.audit(
        base_lo=Fraction(1, 1),
        gain_cells=[
            BuchstabCellSpec(lo=Fraction(3, 10), hi=Fraction(31, 100), dim=4),
            BuchstabCellSpec(lo=Fraction(1, 10), hi=Fraction(11, 100), dim=5),
        ],
        loss_cells=[BuchstabCellSpec(lo=Fraction(11, 10), hi=Fraction(12, 10), dim=1, requires_type_ii=False)],
        weights=[Fraction(3, 4), Fraction(1, 2)],  # sum = 5/4 > 1 -> double counting!
        packing_matrix=[[Fraction(1, 1), Fraction(1, 1)]],
        regime_theta=Fraction(21, 40),
        type_ii_window=(Fraction(365, 1000), Fraction(635, 1000)),
    )
    assert not verdict.passed
    assert not verdict.checks["mass_conservation_check"]


# ---------------------------------------------------------------------------
# 5. Generated Report Artifact Verification
# ---------------------------------------------------------------------------


def test_phase15_octree_colgen_report_exists_and_clean() -> None:
    """Verify results/phase15/octree_colgen_5d_report.md exists with all sections and zero FAILs."""
    assert REPORT_PATH.exists(), f"Missing report: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Baker_Harman_Pintz_2001" in text
    assert "BHP_plus_Guth_Maynard_2024" in text
    assert "Density_Hypothesis_ceiling" in text
    assert "BHP_5prime_theta_0.525" in text
    assert "Twin Primes Parity-Honesty Sanity Check" in text
    assert "| FAIL |" not in text
