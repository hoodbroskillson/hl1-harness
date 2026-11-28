"""Hardy-Littlewood Circle Method Laboratory (FFT Major/Minor Arc Decomposition).

Implements exact finite-x circle method decomposition for additive prime correlations
sum_{n <= x - h} w(n) w(n + h) via zero-padded FFT, demonstrating:
1. Exact discrete Parseval / Wiener-Khinchin identity.
2. Major-arc dominance recovering the First Hardy-Littlewood singular series S({0, h}) * x.
3. The L^2 Parseval wall on minor arcs: int_m |S(alpha)|^2 dalpha ~ x log x >> S({0, h}) x.
4. Essential phase cancellation from e(-h alpha) on minor arcs.
5. Adversarial comparison against Selberg parity-even/odd rough models and Siegel-zero twists.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from hl1_harness.adversarial_oracle import compute_spf_and_liouville, real_character_mod_p
from hl1_harness.singular_series import singular_series


@dataclass
class CircleMethodConfig:
    """Configuration for the FFT Hardy-Littlewood circle method laboratory."""

    x: int = 32_768
    shift_h: int = 2
    major_Q: int = 12
    major_delta: float = 2.0
    z_rough: int | None = None
    pretentious_q: int = 5


@dataclass
class ArcDecompositionResult:
    """Major/minor arc decomposition for a single arithmetic weight sequence."""

    model_name: str
    x: int
    shift_h: int
    fft_size: int
    major_Q: int
    major_fraction: float
    exact_correlation: float
    parseval_total: float
    major_arc_integral: float
    minor_arc_signed: float
    minor_arc_l2_wall: float
    phase_cancellation_ratio: float
    hl1_prediction: float
    major_to_hl1_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CircleMethodComparison:
    """Side-by-side circle method comparison across true primes and adversarial models."""

    config: CircleMethodConfig
    von_mangoldt: ArcDecompositionResult
    parity_even: ArcDecompositionResult
    parity_odd: ArcDecompositionResult
    pretentious_chi: ArcDecompositionResult
    custom: ArcDecompositionResult | None
    parseval_barrier_ratio: float
    diagnostics: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class CircleMethodLab:
    """FFT-based Hardy-Littlewood circle method laboratory for binary additive correlations."""

    def __init__(self, config: CircleMethodConfig | None = None):
        self.config = config if config is not None else CircleMethodConfig()
        if self.config.x < 4:
            raise ValueError(f"x must be >= 4, got {self.config.x}")
        if self.config.shift_h < 1 or self.config.shift_h >= self.config.x:
            raise ValueError(f"shift_h must satisfy 1 <= shift_h < x, got {self.config.shift_h}")
        if self.config.major_Q < 1:
            raise ValueError(f"major_Q must be >= 1, got {self.config.major_Q}")
        if self.config.major_delta <= 0.0:
            raise ValueError(f"major_delta must be > 0, got {self.config.major_delta}")
        if self.config.pretentious_q < 3:
            raise ValueError(f"pretentious_q must be an odd prime >= 3, got {self.config.pretentious_q}")

        self.x = self.config.x
        self.shift_h = self.config.shift_h
        self.major_Q = self.config.major_Q
        self.major_delta = self.config.major_delta
        self.z_rough = (
            self.config.z_rough
            if self.config.z_rough is not None
            else max(5, int(self.x ** 0.25))
        )
        self.pretentious_q = self.config.pretentious_q

        # Zero-padded FFT size N = 2^ceil(log2(2*x + h + 2)) guarantees zero circular wrap-around.
        self.fft_size = 1 << math.ceil(math.log2(2 * self.x + self.shift_h + 2))
        self.alpha = np.arange(self.fft_size, dtype=np.float64) / self.fft_size
        self.phase_cos = np.cos(2.0 * np.pi * self.shift_h * self.alpha)
        self.major_mask = self._build_major_arc_mask()

        self.singular_series_val = singular_series([0, self.shift_h])
        self.hl1_prediction = self.singular_series_val * self.x

        # Precompute arithmetic sequences up to x.
        self.spf, self.omega, self.liouville = compute_spf_and_liouville(self.x)
        self.von_mangoldt = self._build_von_mangoldt()
        self.parity_even, self.parity_odd = self._build_parity_models()
        self.pretentious_chi = self._build_pretentious_model()

    def _build_major_arc_mask(self) -> np.ndarray:
        """Build boolean mask for major arcs M(Q, delta) on the FFT frequency grid alpha_j = j / N."""
        mask = np.zeros(self.fft_size, dtype=bool)
        n_fft = self.fft_size
        for q in range(1, self.major_Q + 1):
            half_width = self.major_delta / (q * self.x)
            half_bins = half_width * n_fft
            for a in range(q):
                if math.gcd(a, q) != 1:
                    continue
                center = (a * n_fft) / q
                lo = int(math.ceil(center - half_bins - 1e-12))
                hi = int(math.floor(center + half_bins + 1e-12))
                if hi >= lo:
                    idx = np.arange(lo, hi + 1, dtype=np.int64) % n_fft
                    dist = np.abs(self.alpha[idx] - (a / q))
                    dist = np.minimum(dist, 1.0 - dist)
                    mask[idx[dist <= half_width + 1e-15]] = True
        return mask

    def _build_von_mangoldt(self) -> np.ndarray:
        """Compute exact von Mangoldt Lambda(n) for 0 <= n <= x (primes and prime powers)."""
        lam = np.zeros(self.x + 1, dtype=np.float64)
        primes = np.flatnonzero(self.spf[2:] == np.arange(2, self.x + 1)) + 2
        for p in primes:
            p_int = int(p)
            log_p = math.log(p_int)
            pk = p_int
            while pk <= self.x:
                lam[pk] = log_p
                pk *= p_int
        return lam

    def _build_parity_models(self) -> tuple[np.ndarray, np.ndarray]:
        """Build Selberg parity-even (1 + lambda, zero primes) and parity-odd (1 - lambda) rough models.

        Normalized to match the total L^1 mass sum_{n <= x} Lambda(n) so major-arc main terms
        are directly comparable to the Hardy-Littlewood prediction S({0, h}) * x.
        """
        rough = np.zeros(self.x + 1, dtype=bool)
        rough[2:] = self.spf[2:] >= self.z_rough

        even_raw = (rough & (self.liouville == 1)).astype(np.float64)
        odd_raw = (rough & (self.liouville == -1)).astype(np.float64)

        target_mass = float(np.sum(self.von_mangoldt))
        even_sum = float(np.sum(even_raw))
        odd_sum = float(np.sum(odd_raw))

        even_weights = even_raw * (target_mass / even_sum) if even_sum > 0.0 else even_raw
        odd_weights = odd_raw * (target_mass / odd_sum) if odd_sum > 0.0 else odd_raw
        return even_weights, odd_weights

    def _build_pretentious_model(self) -> np.ndarray:
        """Build Siegel-zero-like pretentious twist Lambda(n) * (1 - chi_q(n)) / 2."""
        chi = real_character_mod_p(self.x, self.pretentious_q)
        return self.von_mangoldt * (1.0 - chi) * 0.5

    def _normalize_weight_array(self, weights: np.ndarray) -> np.ndarray:
        """Coerce input weights to a 1-indexed float64 array of length x + 1 with w[0] = 0."""
        arr = np.asarray(weights, dtype=np.float64).ravel()
        if arr.shape[0] == self.x:
            out = np.zeros(self.x + 1, dtype=np.float64)
            out[1:] = arr
            return out
        if arr.shape[0] >= self.x + 1:
            out = arr[: self.x + 1].copy()
            out[0] = 0.0
            return out
        raise ValueError(f"weights length {arr.shape[0]} < x = {self.x}")

    def analyze_sequence(
        self,
        weights: np.ndarray,
        model_name: str = "custom",
        hl1_prediction: float | None = None,
    ) -> ArcDecompositionResult:
        """Decompose the shift-h correlation of weights into major and minor arc integrals."""
        w = self._normalize_weight_array(weights)
        h = self.shift_h

        exact_corr = float(np.dot(w[1 : self.x - h + 1], w[1 + h : self.x + 1]))

        spectrum = np.fft.fft(w, n=self.fft_size)
        power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag) / self.fft_size
        integrand = power * self.phase_cos

        parseval_total = float(np.sum(integrand))
        major_integral = float(np.sum(integrand[self.major_mask]))
        minor_signed = float(np.sum(integrand[~self.major_mask]))
        minor_l2_wall = float(np.sum(power[~self.major_mask]))

        phase_cancel = (abs(minor_signed) / minor_l2_wall) if minor_l2_wall > 0.0 else 0.0
        hl1_pred = self.hl1_prediction if hl1_prediction is None else float(hl1_prediction)
        major_to_hl1 = (major_integral / hl1_pred) if hl1_pred > 0.0 else 0.0
        major_fraction = float(np.mean(self.major_mask))

        return ArcDecompositionResult(
            model_name=model_name,
            x=self.x,
            shift_h=h,
            fft_size=self.fft_size,
            major_Q=self.major_Q,
            major_fraction=major_fraction,
            exact_correlation=exact_corr,
            parseval_total=parseval_total,
            major_arc_integral=major_integral,
            minor_arc_signed=minor_signed,
            minor_arc_l2_wall=minor_l2_wall,
            phase_cancellation_ratio=phase_cancel,
            hl1_prediction=hl1_pred,
            major_to_hl1_ratio=major_to_hl1,
        )

    def run_adversarial_comparison(
        self,
        custom_weights: np.ndarray | None = None,
        custom_name: str | None = None,
    ) -> CircleMethodComparison:
        """Run circle method arc decomposition across true primes and adversarial models."""
        vm_res = self.analyze_sequence(self.von_mangoldt, model_name="von_mangoldt")
        even_res = self.analyze_sequence(self.parity_even, model_name="parity_even")
        odd_res = self.analyze_sequence(self.parity_odd, model_name="parity_odd")
        pret_res = self.analyze_sequence(self.pretentious_chi, model_name="pretentious_chi")

        custom_res: ArcDecompositionResult | None = None
        if custom_weights is not None:
            name = custom_name if custom_name else "custom"
            custom_res = self.analyze_sequence(custom_weights, model_name=name)

        parseval_barrier_ratio = (
            vm_res.minor_arc_l2_wall / vm_res.hl1_prediction
            if vm_res.hl1_prediction > 0.0
            else 0.0
        )

        diagnostics: list[str] = [
            (
                f"Major arcs (Q={self.major_Q}, delta={self.major_delta}, "
                f"measure={vm_res.major_fraction:.4%}) capture "
                f"{vm_res.major_to_hl1_ratio:.3f}x of HL1 prediction "
                f"S({{0, {self.shift_h}}})*x = {vm_res.hl1_prediction:.1f}."
            ),
            (
                f"L^2 PARSEVAL WALL: unsigned minor-arc mass int_m |S(alpha)|^2 dalpha = "
                f"{vm_res.minor_arc_l2_wall:.1f} is {parseval_barrier_ratio:.2f}x larger than "
                f"the HL1 main term (scales as O(log x)). Triangle inequality fails."
            ),
            (
                f"PHASE CANCELLATION: signed minor-arc integral = {vm_res.minor_arc_signed:.1f} "
                f"(|signed| / L^2 wall = {vm_res.phase_cancellation_ratio:.4f}), proving "
                f"oscillation from e(-{self.shift_h}*alpha) is essential."
            ),
            (
                f"PARITY BARRIER ON CIRCLE METHOD: zero-prime parity_even (z={self.z_rough}) "
                f"achieves exact correlation {even_res.exact_correlation:.1f} and "
                f"major/HL1 ratio {even_res.major_to_hl1_ratio:.3f} vs parity_odd "
                f"major/HL1 ratio {odd_res.major_to_hl1_ratio:.3f}."
            ),
            (
                f"PRETENTIOUS TWIST (mod {self.pretentious_q}): exact correlation "
                f"{pret_res.exact_correlation:.1f}, major/HL1 ratio {pret_res.major_to_hl1_ratio:.3f}."
            ),
        ]

        return CircleMethodComparison(
            config=self.config,
            von_mangoldt=vm_res,
            parity_even=even_res,
            parity_odd=odd_res,
            pretentious_chi=pret_res,
            custom=custom_res,
            parseval_barrier_ratio=parseval_barrier_ratio,
            diagnostics=diagnostics,
        )
