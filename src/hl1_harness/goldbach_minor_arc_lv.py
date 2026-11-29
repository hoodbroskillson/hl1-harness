"""Phase 16 Track 13: Unified Goldbach Minor-Arc + Exact Large-Value Engine.

Couples three core modules of ``hl1_harness`` into a single end-to-end Goldbach
circle-method, large-value, and adversarial parity auditing engine:

1. ``zero_density_antedb.py``: Exact rational ``Fraction`` zero-density envelopes
   (``Ingham+Huxley``, ``Ingham+Guth_Maynard+Huxley``, ``Density_Hypothesis``) and
   Z3-verified Montgomery-Vaughan / Pintz exceptional-set bridge
   ``E(X) << X^{delta_G}``.
2. ``bhp_exact_large_values.py``: Exact published piecewise large-value exponents
   ``E(sigma, eta) = log_T(R)`` (Huxley ``HUX``, Guth-Maynard ``GM``, and
   Montgomery Large Values Conjecture ``LVC``) quantifying exact rational
   large-value savings on minor-arc Dirichlet polynomials.
3. ``circle_method.py``: Zero-padded FFT major-arc vs minor-arc Parseval energy
   decomposition for binary Goldbach ``R_2(2n) = sum_{a+b=2n} w(a) w(b)``,
   verifying exact orthogonal Parseval energy conservation
   ``E_total = E_major + E_minor`` (both ``L^2`` and ``L^4``) and running
   adversarial ``1 + lambda`` (zero primes), ``1 - lambda``, and pretentious
   ``chi_q`` parity audits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from pathlib import Path
from typing import Any

import numpy as np

from hl1_harness.bhp_exact_large_values import (
    EXACT_LV_REGIMES,
    eval_lv_bound_log_t,
    get_exact_regime,
)
from hl1_harness.circle_method import CircleMethodConfig, CircleMethodLab
from hl1_harness.singular_series import singular_series
from hl1_harness.zero_density_antedb import (
    build_standard_envelope,
    solve_goldbach_exceptional_bridge,
)


def _frac_str(val: Fraction) -> str:
    return f"{val.numerator}" if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


# ---------------------------------------------------------------------------
# 1. Exact Rational Exceptional-Set Regimes & Large-Value Minor-Arc Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldbachRegimeCert:
    """Exact rational Goldbach exceptional-set certificate for one ZD/LV regime."""

    regime_key: str
    label: str
    zd_envelope_name: str
    lv_regime_name: str
    lv_bound_code: str
    a_max: Fraction
    peak_sigma: Fraction
    theta_zd: Fraction
    delta_goldbach: Fraction
    minor_saving: Fraction
    unconditional_for_goldbach: bool
    conditional_on_dirichlet_transfer: bool
    z3_verified: bool
    transfer_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_key": self.regime_key,
            "label": self.label,
            "zd_envelope_name": self.zd_envelope_name,
            "lv_regime_name": self.lv_regime_name,
            "lv_bound_code": self.lv_bound_code,
            "A_max": _frac_str(self.a_max),
            "A_max_float": float(self.a_max),
            "peak_sigma": _frac_str(self.peak_sigma),
            "theta_zd": _frac_str(self.theta_zd),
            "delta_goldbach": _frac_str(self.delta_goldbach),
            "delta_goldbach_float": float(self.delta_goldbach),
            "minor_saving": _frac_str(self.minor_saving),
            "minor_saving_float": float(self.minor_saving),
            "unconditional_for_goldbach": self.unconditional_for_goldbach,
            "conditional_on_dirichlet_transfer": self.conditional_on_dirichlet_transfer,
            "z3_verified": self.z3_verified,
            "transfer_note": self.transfer_note,
        }


@dataclass(frozen=True)
class LargeValuePointComparison:
    """Exact rational comparison of HUX, GM, and LVC large-value exponents at (sigma, eta)."""

    sigma: Fraction
    eta: Fraction
    e_hux: Fraction
    e_gm: Fraction
    e_lvc: Fraction
    gm_saving_over_hux: Fraction
    lvc_saving_over_gm: Fraction

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma": _frac_str(self.sigma),
            "eta": _frac_str(self.eta),
            "E_HUX": _frac_str(self.e_hux),
            "E_GM": _frac_str(self.e_gm),
            "E_LVC": _frac_str(self.e_lvc),
            "gm_saving_over_hux": _frac_str(self.gm_saving_over_hux),
            "lvc_saving_over_gm": _frac_str(self.lvc_saving_over_gm),
        }


GOLDBACH_REGIME_SPECS: tuple[tuple[str, str, str, str, str, bool, bool, str], ...] = (
    (
        "Huxley_1972",
        "Huxley (1972) / Pintz (2018-2023)",
        "Ingham+Huxley",
        "Huxley_1972",
        "HUX",
        True,
        False,
        "Unconditional: Huxley's A_max = 12/5 holds for hybrid Dirichlet L-functions N*(sigma, Q, T).",
    ),
    (
        "Guth_Maynard_2024",
        "Guth-Maynard (2024) [Conditional on L-function Transfer]",
        "Ingham+Guth_Maynard+Huxley",
        "Guth_Maynard_2024",
        "GM",
        False,
        True,
        (
            "CONDITIONAL ON DIRICHLET L-FUNCTION TRANSFER: Guth-Maynard (2024, arXiv:2405.20552) "
            "proves A_max = 30/13 for zeta(s); applying it to Goldbach E(X) << X^{87/130} requires "
            "transferring Theorem 1.1/1.2 to the hybrid Dirichlet L-function zero-density bound "
            "N*(sigma, Q, T) << (Q^2 T)^{(30/13)(1-sigma)+o(1)}."
        ),
    ),
    (
        "Density_Hypothesis",
        "Density Hypothesis (Conditional Ceiling)",
        "Density_Hypothesis",
        "Density_Hypothesis_benchmark",
        "LVC",
        False,
        False,
        "Conditional on the full Density Hypothesis A(sigma) <= 2 for Dirichlet L-functions.",
    ),
)


def compute_goldbach_regime_certificates() -> dict[str, GoldbachRegimeCert]:
    """Compute Z3-verified exact rational Goldbach exceptional-set certificates across regimes."""
    certs: dict[str, GoldbachRegimeCert] = {}
    for (
        key,
        label,
        env_name,
        lv_name,
        lv_code,
        uncond,
        cond_transfer,
        note,
    ) in GOLDBACH_REGIME_SPECS:
        envelope = build_standard_envelope(env_name)
        lv_regime = get_exact_regime(lv_name)
        a_max = envelope.a_max
        peak_sigma = envelope.sigma_star

        # Cross-check zero_density_antedb A_max against bhp_exact_large_values A_max
        if lv_regime.a_max is None or lv_regime.a_max != a_max:
            raise AssertionError(
                f"A_max mismatch for {key}: envelope={a_max} vs lv_regime={lv_regime.a_max}"
            )

        bridge = solve_goldbach_exceptional_bridge(a_max)
        theta_zd = Fraction(1, 1) - Fraction(1, 1) / a_max

        certs[key] = GoldbachRegimeCert(
            regime_key=key,
            label=label,
            zd_envelope_name=env_name,
            lv_regime_name=lv_name,
            lv_bound_code=lv_code,
            a_max=a_max,
            peak_sigma=peak_sigma,
            theta_zd=theta_zd,
            delta_goldbach=bridge.delta_goldbach,
            minor_saving=bridge.minor_saving,
            unconditional_for_goldbach=uncond,
            conditional_on_dirichlet_transfer=cond_transfer,
            z3_verified=bridge.z3_verified,
            transfer_note=note,
        )
    return certs


def _eval_regime_lv_min(lv_bounds: tuple[str, ...], sigma: Fraction, eta: Fraction) -> Fraction:
    """Evaluate the pointwise minimum large-value exponent across all valid bounds in a regime."""
    vals = [
        v
        for b in lv_bounds
        if (v := eval_lv_bound_log_t(b, sigma, eta)) is not None
    ]
    if not vals:
        raise ValueError(f"No valid LV bound in {lv_bounds} at sigma={sigma}, eta={eta}")
    return min(vals)


def evaluate_minor_arc_large_value_grid() -> list[LargeValuePointComparison]:
    """Evaluate exact rational regime-envelope HUX / GM / LVC large-value bounds on (sigma, eta)."""
    hux_bounds = get_exact_regime("Huxley_1972").lv_bounds
    gm_bounds = ("MVT", "HM", "HUX", "GM")
    lvc_bounds = ("MVT", "HM", "HUX", "GM", "LVC")

    canonical_points: tuple[tuple[Fraction, Fraction], ...] = (
        (Fraction(7, 10), Fraction(1, 1)),
        (Fraction(3, 4), Fraction(2, 3)),
        (Fraction(3, 4), Fraction(3, 4)),
        (Fraction(4, 5), Fraction(1, 2)),
        (Fraction(4, 5), Fraction(2, 3)),
        (Fraction(5, 6), Fraction(1, 2)),
    )
    rows: list[LargeValuePointComparison] = []
    for sigma, eta in canonical_points:
        e_hux = _eval_regime_lv_min(hux_bounds, sigma, eta)
        e_gm = _eval_regime_lv_min(gm_bounds, sigma, eta)
        e_lvc = _eval_regime_lv_min(lvc_bounds, sigma, eta)
        rows.append(
            LargeValuePointComparison(
                sigma=sigma,
                eta=eta,
                e_hux=e_hux,
                e_gm=e_gm,
                e_lvc=e_lvc,
                gm_saving_over_hux=e_hux - e_gm,
                lvc_saving_over_gm=e_gm - e_lvc,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Binary Goldbach Major/Minor-Arc Parseval Energy & 1 +/- lambda Parity Lab
# ---------------------------------------------------------------------------


@dataclass
class GoldbachParsevalModelResult:
    """Major-arc vs minor-arc Parseval energy & Goldbach audit for one weight model."""

    model_name: str
    primes_in_support: int
    l1_mass: float
    # L^2 spectral energy of S(alpha): (1/N) sum |S|^2 = sum w(n)^2
    l2_total: float
    l2_major: float
    l2_minor: float
    l2_minor_fraction: float
    l2_parseval_error: float
    # L^4 Goldbach Parseval energy: (1/N) sum |S|^4 = sum_m R_2(m)^2
    l4_total: float
    l4_major: float
    l4_minor: float
    l4_minor_fraction: float
    l4_parseval_error: float
    # Pointwise Goldbach accuracy & exceptional set diagnostics on even 2n in [4, X]
    max_pointwise_parseval_error: float
    exceptional_count_all: int
    exceptional_count_bulk: int
    mean_sq_minor_error: float
    rms_minor_error: float
    mean_hl_main_term: float
    major_to_hl_ratio: float
    total_to_hl_ratio: float
    major_hl_correlation: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParityAuditVerdict:
    """Adversarial 1 +/- lambda and pretentious chi_q parity audit summary."""

    parity_even_has_zero_primes: bool
    parity_even_bulk_exceptions: int
    parity_even_major_to_hl: float
    parity_even_major_hl_corr: float
    parity_even_vs_vm_major_energy_ratio: float
    parity_odd_major_to_hl: float
    parity_odd_vs_vm_major_energy_ratio: float
    parity_illusion_confirmed: bool
    pretentious_major_to_hl: float
    pretentious_bulk_exceptions: int
    pretentious_collapse_confirmed: bool
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoldbachMinorArcLVReport:
    """Unified Phase 16 Track 13 report coupling Circle Method, Large Values, and ZD."""

    horizon_x: int
    fft_size: int
    major_Q: int
    major_delta: float
    major_arc_measure: float
    z_rough: int
    pretentious_q: int
    regimes: dict[str, GoldbachRegimeCert]
    gm_vs_huxley_delta_drop: Fraction
    dh_vs_gm_delta_drop: Fraction
    lv_grid: list[LargeValuePointComparison]
    models: dict[str, GoldbachParsevalModelResult]
    parity_audit: ParityAuditVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_x": self.horizon_x,
            "fft_size": self.fft_size,
            "major_Q": self.major_Q,
            "major_delta": self.major_delta,
            "major_arc_measure": self.major_arc_measure,
            "z_rough": self.z_rough,
            "pretentious_q": self.pretentious_q,
            "regimes": {k: v.to_dict() for k, v in self.regimes.items()},
            "gm_vs_huxley_delta_drop": _frac_str(self.gm_vs_huxley_delta_drop),
            "dh_vs_gm_delta_drop": _frac_str(self.dh_vs_gm_delta_drop),
            "lv_grid": [row.to_dict() for row in self.lv_grid],
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "parity_audit": self.parity_audit.to_dict(),
        }


def _goldbach_singular_series_vector(x: int, spf: np.ndarray) -> np.ndarray:
    """Compute exact Hardy-Littlewood binary Goldbach singular series S_2(2n) for 2n <= x.

    For even 2n >= 4:
        S_2(2n) = 2 * C_2 * prod_{p | n, p > 2} (p - 1) / (p - 2),
    and the Hardy-Littlewood prediction for sum_{a+b=2n} Lambda(a) Lambda(b) is S_2(2n) * 2n.
    """
    two_c2 = float(singular_series([0, 2]))
    evens = np.arange(4, x + 1, 2, dtype=np.int64)
    pred = np.empty(evens.shape[0], dtype=np.float64)
    for idx, two_n in enumerate(evens):
        n = int(two_n) >> 1
        while (n & 1) == 0:
            n >>= 1
        factor = 1.0
        while n > 1:
            p = int(spf[n])
            factor *= (p - 1.0) / (p - 2.0)
            while n % p == 0:
                n //= p
        pred[idx] = two_c2 * factor * float(two_n)
    return pred


class GoldbachMinorArcLVEngine:
    """Unified engine coupling CircleMethodLab, BHP large values, and Zero-Density ANTEDB+."""

    def __init__(
        self,
        *,
        x: int = 8_192,
        major_Q: int = 12,
        major_delta: float = 8.0,
        z_rough: int | None = None,
        pretentious_q: int = 5,
    ) -> None:
        self.lab = CircleMethodLab(
            CircleMethodConfig(
                x=x,
                shift_h=2,
                major_Q=major_Q,
                major_delta=major_delta,
                z_rough=z_rough,
                pretentious_q=pretentious_q,
            )
        )
        self.x = self.lab.x
        self.fft_size = self.lab.fft_size
        self.major_mask = self.lab.major_mask
        self.minor_mask = ~self.major_mask
        self.evens = np.arange(4, self.x + 1, 2, dtype=np.int64)
        self.bulk_mask = self.evens >= (self.x // 2)
        self.hl_predictions = _goldbach_singular_series_vector(self.x, self.lab.spf)

        # Prime indicator on 0..x for counting primes in each model's support
        self.is_prime = np.zeros(self.x + 1, dtype=bool)
        self.is_prime[2:] = self.lab.spf[2:] == np.arange(2, self.x + 1)

    def analyze_model(self, weights: np.ndarray, model_name: str) -> GoldbachParsevalModelResult:
        """Compute exact L^2 & L^4 Parseval energy splits and Goldbach arc decomposition."""
        w = self.lab._normalize_weight_array(weights)
        n_fft = self.fft_size

        # FFT of w: S(alpha_j) = sum_{n <= x} w(n) e(n * j / N)
        spectrum = np.fft.fft(w, n=n_fft)
        mag_sq = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
        mag_4 = mag_sq * mag_sq

        # Exact L^2 Parseval energy of S(alpha): (1/N) sum |S|^2 == sum w(n)^2
        l2_direct = float(np.dot(w, w))
        l2_major = float(np.sum(mag_sq[self.major_mask])) / n_fft
        l2_minor = float(np.sum(mag_sq[self.minor_mask])) / n_fft
        l2_total = l2_major + l2_minor
        l2_parseval_err = abs(l2_total - l2_direct) / max(1.0, l2_direct)

        # Exact L^4 Goldbach Parseval energy: (1/N) sum |S|^4 == sum_m R_2(m)^2
        s_sq = spectrum * spectrum
        r2_total_full = np.fft.ifft(s_sq).real
        r2_major_full = np.fft.ifft(np.where(self.major_mask, s_sq, 0.0)).real
        r2_minor_full = np.fft.ifft(np.where(self.minor_mask, s_sq, 0.0)).real

        l4_direct = float(np.dot(r2_total_full, r2_total_full))
        l4_major = float(np.sum(mag_4[self.major_mask])) / n_fft
        l4_minor = float(np.sum(mag_4[self.minor_mask])) / n_fft
        l4_total = l4_major + l4_minor
        l4_parseval_err = abs(l4_total - l4_direct) / max(1.0, l4_direct)

        # Direct convolution check on a deterministic sample of even 2n (fast O(X) check on endpoints + midpoints)
        sample_evens = [4, 6, 10, self.x // 2, self.x - 2, self.x]
        max_pt_err = 0.0
        for two_n in sample_evens:
            if two_n % 2 != 0 or two_n < 4 or two_n > self.x:
                continue
            direct_val = float(np.dot(w[1:two_n], w[two_n - 1 : 0 : -1]))
            err = abs(float(r2_total_full[two_n]) - direct_val)
            if err > max_pt_err:
                max_pt_err = err
        # Also check exact reconstruction R_2 = R_{2,M} + R_{2,m} across ALL even 2n in [4, X]
        r2_evens = r2_total_full[self.evens]
        r2_major_evens = r2_major_full[self.evens]
        r2_minor_evens = r2_minor_full[self.evens]
        recon_err = float(np.max(np.abs(r2_evens - (r2_major_evens + r2_minor_evens))))
        max_pt_err = max(max_pt_err, recon_err)

        # Exceptional even integers (R_2(2n) <= 1e-9 means zero Goldbach representations)
        exc_all = int(np.sum(r2_evens <= 1e-9))
        exc_bulk = int(np.sum(r2_evens[self.bulk_mask] <= 1e-9))

        mean_sq_minor = float(np.mean(r2_minor_evens * r2_minor_evens))
        rms_minor = math.sqrt(mean_sq_minor)
        mean_hl = float(np.mean(self.hl_predictions))
        sum_hl = float(np.sum(self.hl_predictions))
        major_to_hl = float(np.sum(r2_major_evens)) / sum_hl if sum_hl > 0.0 else 0.0
        total_to_hl = float(np.sum(r2_evens)) / sum_hl if sum_hl > 0.0 else 0.0

        corr = float(np.corrcoef(r2_major_evens, self.hl_predictions)[0, 1])
        primes_in_support = int(np.sum(self.is_prime & (w > 0.0)))

        return GoldbachParsevalModelResult(
            model_name=model_name,
            primes_in_support=primes_in_support,
            l1_mass=float(np.sum(w)),
            l2_total=l2_total,
            l2_major=l2_major,
            l2_minor=l2_minor,
            l2_minor_fraction=(l2_minor / l2_total) if l2_total > 0.0 else 0.0,
            l2_parseval_error=l2_parseval_err,
            l4_total=l4_total,
            l4_major=l4_major,
            l4_minor=l4_minor,
            l4_minor_fraction=(l4_minor / l4_total) if l4_total > 0.0 else 0.0,
            l4_parseval_error=l4_parseval_err,
            max_pointwise_parseval_error=max_pt_err,
            exceptional_count_all=exc_all,
            exceptional_count_bulk=exc_bulk,
            mean_sq_minor_error=mean_sq_minor,
            rms_minor_error=rms_minor,
            mean_hl_main_term=mean_hl,
            major_to_hl_ratio=major_to_hl,
            total_to_hl_ratio=total_to_hl,
            major_hl_correlation=corr,
        )

    def run_full_analysis(self) -> GoldbachMinorArcLVReport:
        """Execute the full unified Goldbach minor-arc + large-value + parity audit."""
        regimes = compute_goldbach_regime_certificates()
        lv_grid = evaluate_minor_arc_large_value_grid()

        models: dict[str, GoldbachParsevalModelResult] = {
            "von_mangoldt": self.analyze_model(self.lab.von_mangoldt, "von_mangoldt"),
            "parity_even": self.analyze_model(self.lab.parity_even, "parity_even"),
            "parity_odd": self.analyze_model(self.lab.parity_odd, "parity_odd"),
            "pretentious_chi": self.analyze_model(self.lab.pretentious_chi, "pretentious_chi"),
        }

        vm = models["von_mangoldt"]
        pe = models["parity_even"]
        po = models["parity_odd"]
        pc = models["pretentious_chi"]

        pe_zero_primes = pe.primes_in_support == 0
        pe_energy_ratio = (pe.l4_major / vm.l4_major) if vm.l4_major > 0.0 else 0.0
        po_energy_ratio = (po.l4_major / vm.l4_major) if vm.l4_major > 0.0 else 0.0

        parity_illusion = (
            pe_zero_primes
            and pe.exceptional_count_bulk == 0
            and pe.major_to_hl_ratio >= 0.75
            and pe.major_hl_correlation >= 0.95
        )
        pret_collapse = (
            pc.major_to_hl_ratio <= 0.40
            and pc.exceptional_count_bulk > 0
        )

        diagnostics = [
            (
                f"EXACT PARSEVAL ENERGY CONSERVATION (X={self.x}, N={self.fft_size}): "
                f"von_mangoldt L2 err={vm.l2_parseval_error:.2e}, L4 err={vm.l4_parseval_error:.2e}, "
                f"max pointwise err={vm.max_pointwise_parseval_error:.2e}."
            ),
            (
                f"MAJOR vs MINOR ARC L4 ENERGY SPLIT (M(Q={self.lab.major_Q}, delta={self.lab.major_delta}), "
                f"measure={float(np.mean(self.major_mask))*100:.3f}%): "
                f"von_mangoldt major={100.0*(1.0 - vm.l4_minor_fraction):.2f}%, "
                f"minor={100.0*vm.l4_minor_fraction:.2f}% (RMS minor={vm.rms_minor_error:.1f} vs HL mean={vm.mean_hl_main_term:.1f})."
            ),
            (
                f"ADVERSARIAL 1+lambda PARITY ILLUSION: parity_even has {pe.primes_in_support} primes, "
                f"{pe.exceptional_count_bulk} bulk exceptions, major/HL={pe.major_to_hl_ratio:.4f}, "
                f"corr(R_2,M, HL)={pe.major_hl_correlation:.4f}, L4 major ratio vs primes={pe_energy_ratio:.4f}."
            ),
            (
                f"ADVERSARIAL 1-lambda & PRETENTIOUS chi_{self.lab.pretentious_q}: "
                f"parity_odd major/HL={po.major_to_hl_ratio:.4f} (L4 major ratio={po_energy_ratio:.4f}); "
                f"pretentious_chi collapses major/HL={pc.major_to_hl_ratio:.4f} with {pc.exceptional_count_bulk} bulk exceptions."
            ),
        ]

        parity_audit = ParityAuditVerdict(
            parity_even_has_zero_primes=pe_zero_primes,
            parity_even_bulk_exceptions=pe.exceptional_count_bulk,
            parity_even_major_to_hl=pe.major_to_hl_ratio,
            parity_even_major_hl_corr=pe.major_hl_correlation,
            parity_even_vs_vm_major_energy_ratio=pe_energy_ratio,
            parity_odd_major_to_hl=po.major_to_hl_ratio,
            parity_odd_vs_vm_major_energy_ratio=po_energy_ratio,
            parity_illusion_confirmed=parity_illusion,
            pretentious_major_to_hl=pc.major_to_hl_ratio,
            pretentious_bulk_exceptions=pc.exceptional_count_bulk,
            pretentious_collapse_confirmed=pret_collapse,
            diagnostics=diagnostics,
        )

        gm_drop = regimes["Huxley_1972"].delta_goldbach - regimes["Guth_Maynard_2024"].delta_goldbach
        dh_drop = regimes["Guth_Maynard_2024"].delta_goldbach - regimes["Density_Hypothesis"].delta_goldbach

        return GoldbachMinorArcLVReport(
            horizon_x=self.x,
            fft_size=self.fft_size,
            major_Q=self.lab.major_Q,
            major_delta=self.lab.major_delta,
            major_arc_measure=float(np.mean(self.major_mask)),
            z_rough=self.lab.z_rough,
            pretentious_q=self.lab.pretentious_q,
            regimes=regimes,
            gm_vs_huxley_delta_drop=gm_drop,
            dh_vs_gm_delta_drop=dh_drop,
            lv_grid=lv_grid,
            models=models,
            parity_audit=parity_audit,
        )


def format_goldbach_minor_arc_report(report: GoldbachMinorArcLVReport) -> str:
    """Render the unified Goldbach minor-arc + large-value report in publication Markdown."""
    lines = [
        "# Phase 16 Track 13: Unified Goldbach Minor-Arc + Exact Large-Value Report",
        "",
        "Couples `zero_density_antedb.py` (exact `Fraction` + Z3 zero-density bridge), "
        "`bhp_exact_large_values.py` (exact piecewise large-value exponents `HUX` / `GM` / `LVC`), "
        "and `circle_method.py` (zero-padded FFT major/minor-arc Parseval energy + `1 +/- lambda` parity audits).",
        "",
        "---",
        "",
        "## 1. Exact Rational Goldbach Exceptional-Set Exponents ($E(X) \\ll X^{\\delta_G}$)",
        "",
        "| Regime | $A_{\\max}$ | Peak $\\sigma^*$ | $\\theta_{\\mathrm{ZD}}$ | Minor Saving | $\\delta_G$ (Exact) | $\\delta_G$ (Float) | Z3 Verified | Unconditional for Goldbach? |",
        "|:---|:---:|:---:|:---:|:---:|:---:|---:|:---:|:---:|",
    ]
    for key in ("Huxley_1972", "Guth_Maynard_2024", "Density_Hypothesis"):
        c = report.regimes[key]
        status = "YES" if c.unconditional_for_goldbach else (
            "**NO (Conditional on $L$-function transfer)**"
            if c.conditional_on_dirichlet_transfer
            else "NO (Conditional on DH)"
        )
        lines.append(
            f"| `{c.label}` | `{_frac_str(c.a_max)}` | `{_frac_str(c.peak_sigma)}` | "
            f"`{_frac_str(c.theta_zd)}` | `{_frac_str(c.minor_saving)}` | "
            f"**`{_frac_str(c.delta_goldbach)}`** | `{float(c.delta_goldbach):.6f}` | "
            f"`{c.z3_verified}` | {status} |"
        )

    lines.extend([
        "",
        f"- **Huxley/Pintz $\\to$ Guth–Maynard exact drop:** "
        f"`{_frac_str(report.regimes['Huxley_1972'].delta_goldbach)}` $\\to$ "
        f"`{_frac_str(report.regimes['Guth_Maynard_2024'].delta_goldbach)}` "
        f"(exact $\\Delta\\delta_G = -{_frac_str(report.gm_vs_huxley_delta_drop)} \\approx -{float(report.gm_vs_huxley_delta_drop):.6f}$, "
        f"**explicitly flagged conditional on transferring Guth–Maynard's $A_{{\\max}} = 30/13$ from $\\zeta(s)$ to hybrid Dirichlet $L$-functions $N^*(\\sigma, Q, T)$**).",
        f"- **Guth–Maynard $\\to$ Density Hypothesis remaining gap:** "
        f"`{_frac_str(report.regimes['Guth_Maynard_2024'].delta_goldbach)}` $\\to$ `1/2` "
        f"(exact $\\Delta\\delta_G = -{_frac_str(report.dh_vs_gm_delta_drop)} \\approx -{float(report.dh_vs_gm_delta_drop):.6f}$).",
        "",
        "---",
        "",
        "## 2. Exact Piecewise Large-Value Minor-Arc Exponent Grid (`bhp_exact_large_values.py`)",
        "",
        "Exact rational $E(\\sigma, \\eta) = \\log_T(R)$ for Dirichlet polynomials of length $N = T^\\eta$ at value $V = N^\\sigma$:",
        "",
        "| $(\\sigma, \\eta)$ | $E_{\\mathrm{HUX}}$ | $E_{\\mathrm{GM}}$ | $E_{\\mathrm{LVC}}$ | GM Saving ($E_{\\mathrm{HUX}} - E_{\\mathrm{GM}}$) | LVC Saving ($E_{\\mathrm{GM}} - E_{\\mathrm{LVC}}$) |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for row in report.lv_grid:
        lines.append(
            f"| `({_frac_str(row.sigma)}, {_frac_str(row.eta)})` | `{_frac_str(row.e_hux)}` | "
            f"`{_frac_str(row.e_gm)}` | `{_frac_str(row.e_lvc)}` | "
            f"`{_frac_str(row.gm_saving_over_hux)}` | `{_frac_str(row.lvc_saving_over_gm)}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Binary Goldbach Major-Arc vs Minor-Arc Parseval Energy Decomposition (`circle_method.py`)",
        "",
        f"- **Horizon:** $X = {report.horizon_x:,}$, zero-padded FFT size $N = {report.fft_size:,}$ (zero wrap-around).",
        f"- **Major Arcs:** $\\mathfrak{{M}}(Q={report.major_Q}, \\Delta={report.major_delta})$, frequency measure = `{report.major_arc_measure*100:.4f}%`.",
        f"- **Adversarial parameters:** rough cutoff $z = {report.z_rough}$, pretentious character modulus $q = {report.pretentious_q}$.",
        "",
        "| Model | Primes | $L^2$ Minor Frac | $L^4$ Major Frac | $L^4$ Minor Frac | $L^4$ Parseval Err | Bulk Exc $[X/2,X]$ | RMS Minor | Major / HL | Corr($R_{2,\\mathfrak{M}}$, HL) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in ("von_mangoldt", "parity_even", "parity_odd", "pretentious_chi"):
        m = report.models[key]
        lines.append(
            f"| `{m.model_name}` | `{m.primes_in_support:,}` | `{m.l2_minor_fraction*100:.2f}%` | "
            f"`{(1.0 - m.l4_minor_fraction)*100:.2f}%` | `{m.l4_minor_fraction*100:.2f}%` | "
            f"`{m.l4_parseval_error:.2e}` | `{m.exceptional_count_bulk}` | "
            f"`{m.rms_minor_error:.1f}` | `{m.major_to_hl_ratio:.4f}` | `{m.major_hl_correlation:.4f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Adversarial `1 +/- lambda` Parity Audit & Diagnostics",
        "",
        f"- **`parity_even` ($1 + \\lambda$) zero-prime major-arc illusion confirmed:** `{report.parity_audit.parity_illusion_confirmed}` "
        f"(primes=`0`, bulk exceptions=`{report.parity_audit.parity_even_bulk_exceptions}`, "
        f"major/HL=`{report.parity_audit.parity_even_major_to_hl:.4f}`, "
        f"corr=`{report.parity_audit.parity_even_major_hl_corr:.4f}`, "
        f"$L^4$ major-arc energy ratio vs primes=`{report.parity_audit.parity_even_vs_vm_major_energy_ratio:.4f}`).",
        f"- **`parity_odd` ($1 - \\lambda$) comparison:** major/HL=`{report.parity_audit.parity_odd_major_to_hl:.4f}`, "
        f"$L^4$ major-arc energy ratio vs primes=`{report.parity_audit.parity_odd_vs_vm_major_energy_ratio:.4f}`.",
        f"- **Pretentious Siegel-zero twist ($\\chi_{{{report.pretentious_q}}}$) collapse confirmed:** "
        f"`{report.parity_audit.pretentious_collapse_confirmed}` "
        f"(major/HL=`{report.parity_audit.pretentious_major_to_hl:.4f}`, bulk exceptions=`{report.parity_audit.pretentious_bulk_exceptions}`).",
        "",
        "### Diagnostic Log",
        "",
    ])
    for d in report.parity_audit.diagnostics:
        lines.append(f"- {d}")
    lines.append("")
    return "\n".join(lines)


def run_and_write_report(
    report_path: Path | None = None,
    *,
    x: int = 8_192,
    major_Q: int = 12,
    major_delta: float = 8.0,
) -> GoldbachMinorArcLVReport:
    """Run the unified Goldbach minor-arc + large-value engine and optionally write Markdown."""
    engine = GoldbachMinorArcLVEngine(x=x, major_Q=major_Q, major_delta=major_delta)
    report = engine.run_full_analysis()
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(format_goldbach_minor_arc_report(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    out_path = Path("results/phase16/goldbach_minor_arc_report.md")
    rep = run_and_write_report(out_path)
    print(f"Wrote {out_path} (X={rep.horizon_x}, N={rep.fft_size})")
    for line in rep.parity_audit.diagnostics:
        print(" ", line)
