"""Adversarial arithmetic models for testing parity-barrier and pretentiousness blindness."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np


def compute_spf_and_liouville(limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smallest prime factor (spf), Omega(n), and Liouville lambda(n) for 0..limit."""
    spf = np.arange(limit + 1, dtype=np.int32)
    root = int(math.isqrt(limit))
    for p in range(2, root + 1):
        if spf[p] == p:
            spf[p * p : limit + 1 : p] = np.minimum(spf[p * p : limit + 1 : p], p)

    omega = np.zeros(limit + 1, dtype=np.int16)
    for n in range(2, limit + 1):
        omega[n] = omega[n // spf[n]] + 1

    liouville = np.ones(limit + 1, dtype=np.int8)
    liouville[0] = 0
    liouville[omega % 2 == 1] = -1
    return spf, omega, liouville


def real_character_mod_p(limit: int, p: int) -> np.ndarray:
    """Compute the Legendre symbol (n/p) for 0..limit (odd prime p)."""
    legendre = np.zeros(p, dtype=np.int8)
    for a in range(1, p):
        legendre[a] = 1 if pow(a, (p - 1) // 2, p) == 1 else -1
    idx = np.arange(limit + 1) % p
    return legendre[idx]


@dataclass
class ParityCheckResult:
    h_tuple: list[int]
    x: int
    z_rough: int
    weight_name: str
    weighted_linear_primes: float
    weighted_linear_parity_even: float
    weighted_linear_parity_odd: float
    raw_even_to_odd_ratio: float
    baseline_even_to_odd_ratio: float
    even_to_odd_ratio: float  # Normalized enrichment: raw / baseline (~1.0 means parity-blind)
    parity_blind: bool
    pretentious_chi_ratio: float
    diagnostics: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class AdversarialOracle:
    """Tests sieve weights and prime-detection functionals against adversarial arithmetic models.

    Models included:
    - True primes: 1_P(n)
    - Selberg parity-even rough numbers: 1_{P-(n) >= z}(n) * (1 + lambda(n)) / 2  (ZERO primes!)
    - Selberg parity-odd rough numbers:  1_{P-(n) >= z}(n) * (1 - lambda(n)) / 2  (contains all primes >= z)
    - Pretentious Siegel-zero-like bias: 1_P(n) * (1 - chi_q(n)) / 2
    """

    def __init__(self, max_n: int = 100_000, z_rough: int | None = None, pretentious_q: int = 5):
        self.max_n = max_n
        self.z_rough = z_rough if z_rough is not None else max(5, int(max_n ** 0.25))
        self.pretentious_q = pretentious_q

        self.spf, self.omega, self.liouville = compute_spf_and_liouville(max_n)
        self.is_prime = np.zeros(max_n + 1, dtype=np.float64)
        idx = np.arange(2, max_n + 1)
        self.is_prime[2:] = (self.spf[2:] == idx).astype(np.float64)

        rough = np.zeros(max_n + 1, dtype=bool)
        rough[2:] = self.spf[2:] >= self.z_rough

        # Parity-even rough numbers: Omega(n) is even => ZERO primes, yet matches Type I averages.
        self.parity_even = (rough & (self.liouville == 1)).astype(np.float64)
        # Parity-odd rough numbers: Omega(n) is odd => contains all primes >= z_rough.
        self.parity_odd = (rough & (self.liouville == -1)).astype(np.float64)

        chi = real_character_mod_p(max_n, pretentious_q)
        self.pretentious_primes = self.is_prime * (1.0 - chi) * 0.5

    def default_selberg_sieve_weight(
        self, h_tuple: Sequence[int], x: int, level_R: int | None = None
    ) -> np.ndarray:
        """Compute a standard non-negative Selberg-style sieve weight w(n) for n in [1, x].

        Specifically, w(n) = (sum_{d | prod(n+h_i), d <= R} mu(d) * (1 - log(d)/log(R)))^2.
        """
        R = level_R if level_R is not None else max(3, int(x ** 0.2))
        log_R = math.log(R)
        # Precompute Mobius mu(d) up to R.
        mu = np.ones(R + 1, dtype=np.int8)
        mu[0] = 0
        for d in range(2, R + 1):
            p = int(self.spf[d])
            prev = d // p
            if prev % p == 0:
                mu[d] = 0
            else:
                mu[d] = -mu[prev]

        # Build the linear sieve sum over squarefree d <= R dividing prod_{h in H} (n + h).
        # For speed, accumulate per-shift divisors: sum_{h in H} sum_{d | (n+h), d <= R} lam_d.
        weights = np.zeros(x + 1, dtype=np.float64)
        for d in range(1, R + 1):
            if mu[d] == 0:
                continue
            lam_d = float(mu[d]) * (1.0 - math.log(d) / log_R)
            for h in h_tuple:
                # n + h == 0 mod d  =>  n == (-h) mod d
                start = (-h) % d
                if start == 0:
                    start = d
                weights[start : x + 1 : d] += lam_d
        weights[0] = 0.0
        return weights * weights

    def evaluate_weight(
        self,
        h_tuple: Sequence[int],
        x: int | None = None,
        weight_fn: Callable[[Sequence[int], int], np.ndarray] | None = None,
        weight_name: str = "selberg_linear_sieve",
        parity_threshold: float = 0.25,
    ) -> ParityCheckResult:
        """Test whether a sieve weight w(n) can distinguish parity-odd from parity-even models.

        If |even / odd - 1| <= parity_threshold, the sieve weight is flagged as PARITY-BLIND:
        any pure positivity argument using w(n) cannot rule out the zero-prime parity-even model.
        """
        unique_h = sorted(set(int(h) for h in h_tuple))
        max_h = unique_h[-1]
        if x is None:
            x = self.max_n - max_h
        if x + max_h > self.max_n:
            raise ValueError(f"x + max(H) = {x + max_h} exceeds oracle max_n = {self.max_n}")

        if weight_fn is None:
            w = self.default_selberg_sieve_weight(unique_h, x)
        else:
            w = np.asarray(weight_fn(unique_h, x), dtype=np.float64)
            if w.shape[0] < x + 1:
                raise ValueError(f"weight array length {w.shape[0]} < x + 1 = {x + 1}")

        w_slice = w[1 : x + 1]
        total_w = float(np.sum(w_slice))
        if total_w <= 0.0:
            raise ValueError("Sieve weight has non-positive total mass.")

        def weighted_linear_avg(indicator: np.ndarray) -> float:
            acc = 0.0
            for h in unique_h:
                acc += float(np.dot(w_slice, indicator[1 + h : x + 1 + h]))
            return acc / total_w

        lin_primes = weighted_linear_avg(self.is_prime)
        lin_even = weighted_linear_avg(self.parity_even)
        lin_odd = weighted_linear_avg(self.parity_odd)
        lin_pretentious = weighted_linear_avg(self.pretentious_primes)

        # Normalize by the unweighted baseline even/odd density on [1..x] to remove finite-x Buchstab bias.
        base_even = float(np.mean(self.parity_even[1 : x + 1]))
        base_odd = float(np.mean(self.parity_odd[1 : x + 1]))
        baseline_ratio = (base_even / base_odd) if base_odd > 0 else 1.0

        raw_ratio = (lin_even / lin_odd) if lin_odd > 0 else float("inf")
        ratio = (raw_ratio / baseline_ratio) if baseline_ratio > 0 else raw_ratio
        pret_ratio = (lin_pretentious / lin_primes) if lin_primes > 0 else 0.0
        parity_blind = abs(ratio - 1.0) <= parity_threshold

        diagnostics: list[str] = []
        if parity_blind:
            diagnostics.append(
                f"PARITY-BLIND WEIGHT: normalized even/odd rough enrichment = {ratio:.4f} "
                f"(raw={raw_ratio:.4f}, baseline={baseline_ratio:.4f}, within {parity_threshold:.2f} of 1.0). "
                f"The weight '{weight_name}' cannot distinguish zero-prime even-Omega composites from odd-Omega numbers."
            )
        else:
            diagnostics.append(
                f"PARITY-SENSITIVE WEIGHT: normalized even/odd rough enrichment = {ratio:.4f} "
                f"(raw={raw_ratio:.4f}, baseline={baseline_ratio:.4f}). Verify whether this uses "
                f"legitimate bilinear/Type II input rather than prime-oracle leakage."
            )
        diagnostics.append(
            f"Pretentious real-character (mod {self.pretentious_q}) survival ratio: {pret_ratio:.4f}."
        )

        return ParityCheckResult(
            h_tuple=unique_h,
            x=x,
            z_rough=self.z_rough,
            weight_name=weight_name,
            weighted_linear_primes=lin_primes,
            weighted_linear_parity_even=lin_even,
            weighted_linear_parity_odd=lin_odd,
            raw_even_to_odd_ratio=raw_ratio,
            baseline_even_to_odd_ratio=baseline_ratio,
            even_to_odd_ratio=ratio,
            parity_blind=parity_blind,
            pretentious_chi_ratio=pret_ratio,
            diagnostics=diagnostics,
        )
