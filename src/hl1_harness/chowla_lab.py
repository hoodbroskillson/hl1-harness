"""Chowla correlation, Matomäki-Radziwiłł short-interval variance, pretentious distance, and Tao entropy-decrement diagnostics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from hl1_harness.adversarial_oracle import compute_spf_and_liouville, real_character_mod_p
from hl1_harness.singular_series import primes_up_to


@dataclass
class ChowlaScalePoint:
    """Chowla Cesàro and logarithmic averages at a single truncation scale x."""

    x: int
    cesaro_avg: float
    log_avg: float


@dataclass
class ChowlaCorrelationResult:
    """2-point or k-point Chowla correlation diagnostic across scales."""

    shifts: list[int]
    model_name: str
    max_x: int
    final_cesaro: float
    final_log_avg: float
    scale_trajectory: list[ChowlaScalePoint]
    cesaro_to_log_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ShortIntervalVarianceResult:
    """Matomäki-Radziwiłł short-interval mean-square average diagnostic."""

    model_name: str
    X: int
    H: int
    mean_sq_short_avg: float
    global_avg_sq: float
    variance_ratio: float
    exhibits_mr_cancellation: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PretentiousScanResult:
    """Granville-Soundararajan pretentious distance scan over real characters and Archimedean twists."""

    model_name: str
    x: int
    num_primes: int
    q_candidates: list[int]
    t_grid_size: int
    min_distance: float
    min_distance_sq: float
    best_q: int
    best_t: float
    per_q_min_distance: dict[int, float]
    is_pretentious: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PrimeEntropyPoint:
    """Per-prime mutual information and conditional entropy diagnostics for Tao's entropy-decrement mechanism."""

    p: int
    mutual_info_shift: float
    conditional_entropy_shift: float
    mutual_info_dilation: float
    conditional_entropy_dilation: float


@dataclass
class EntropyDecrementResult:
    """Tao (2016) entropy-decrement diagnostic for binary shifted Liouville patterns."""

    shift_h: int
    x: int
    base_entropy_bits: float
    state_distribution: dict[str, float]
    primes_evaluated: list[int]
    prime_diagnostics: list[PrimeEntropyPoint]
    mean_mutual_info: float
    min_mutual_info: float
    max_mutual_info: float
    total_entropy_decrement_bound_bits: float

    def to_dict(self) -> dict:
        return asdict(self)


def pretentious_distance_sq(
    f_on_primes: np.ndarray | Sequence[float | complex],
    primes: np.ndarray | Sequence[int],
    chi_q: int | np.ndarray | Sequence[float | complex] | None = None,
    t: float = 0.0,
) -> float:
    """Compute the squared Granville-Soundararajan pretentious distance D(f, chi_q n^{it}; x)^2.

    D(f, chi_q n^{it}; x)^2 = sum_{p <= x} (1 - Re(f(p) * conj(chi_q(p)) * p^{-it})) / p.

    Parameters
    ----------
    f_on_primes:
        Values of f(p) aligned with `primes`.
    primes:
        1D sequence/array of primes p <= x.
    chi_q:
        Either None (principal character chi_1 == 1), an integer modulus q (1 for principal,
        or an odd prime q for the Legendre symbol (p/q)), or an explicit array aligned with `primes`.
    t:
        Real Archimedean twist parameter in n^{it}.
    """
    p_int_arr = np.asarray(primes, dtype=np.int64)
    if p_int_arr.size == 0:
        return 0.0

    f_arr = np.asarray(f_on_primes)
    if f_arr.shape[0] != p_int_arr.shape[0]:
        raise ValueError(
            f"f_on_primes length ({f_arr.shape[0]}) must match primes length ({p_int_arr.shape[0]})."
        )

    p_float = p_int_arr.astype(np.float64)

    if chi_q is None or (isinstance(chi_q, (int, np.integer)) and int(chi_q) == 1):
        chi_vals: np.ndarray = np.ones_like(p_float)
    elif isinstance(chi_q, (int, np.integer)):
        q_int = int(chi_q)
        if q_int < 3 or q_int % 2 == 0:
            raise ValueError(f"chi_q modulus must be 1 or an odd prime; got {q_int}.")
        max_p = int(np.max(p_int_arr))
        chi_full = real_character_mod_p(max_p, q_int)
        chi_vals = chi_full[p_int_arr].astype(np.float64)
    else:
        chi_vals = np.asarray(chi_q)
        if chi_vals.shape[0] != p_int_arr.shape[0]:
            raise ValueError(
                f"chi_q array length ({chi_vals.shape[0]}) must match primes length ({p_int_arr.shape[0]})."
            )

    if t != 0.0:
        twist = np.exp(-1j * float(t) * np.log(p_float))
        prod = f_arr * np.conj(chi_vals) * twist
    else:
        prod = f_arr * np.conj(chi_vals)

    d_sq = float(np.sum((1.0 - np.real(prod)) / p_float))
    return max(0.0, d_sq) if abs(d_sq) < 1e-12 else d_sq


def _shannon_entropy_bits(states: np.ndarray, num_states: int) -> float:
    """Compute empirical Shannon entropy H(S) in bits for integer-encoded states in [0, num_states)."""
    if states.size == 0:
        return 0.0
    counts = np.bincount(states, minlength=num_states).astype(np.float64)
    probs = counts / float(states.size)
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


class ChowlaLab:
    """Diagnostic laboratory for Chowla correlations, MR short intervals, pretentiousness, and Tao entropy decrement."""

    def __init__(self, max_n: int = 100_000) -> None:
        if max_n < 20:
            raise ValueError(f"max_n must be at least 20; got {max_n}.")
        self.max_n = int(max_n)
        self.spf, self.omega, self.liouville = compute_spf_and_liouville(self.max_n)
        self.primes = primes_up_to(self.max_n)

    def make_pretentious_model(
        self,
        q: int = 5,
        t: float = 0.0,
        complex_twist: bool = False,
    ) -> np.ndarray:
        """Construct an adversarial pretentious arithmetic function f(n) for 0 <= n <= max_n.

        - For q == 1, base character is principal (1 for all n >= 1).
        - For odd prime q > 1, base character is chi_q(n) = (n/q) for (n, q) == 1 and +1 when q | n.
        - If t != 0, multiplies by n^{it} (if complex_twist=True) or cos(t log n) (if complex_twist=False).
        """
        if q == 1:
            base = np.ones(self.max_n + 1, dtype=np.float64)
            base[0] = 0.0
        else:
            if q < 3 or q % 2 == 0:
                raise ValueError(f"q must be 1 or an odd prime; got {q}.")
            base = real_character_mod_p(self.max_n, q).astype(np.float64)
            base[q : self.max_n + 1 : q] = 1.0
            base[0] = 0.0

        if t == 0.0:
            return base

        n_vals = np.arange(1, self.max_n + 1, dtype=np.float64)
        if complex_twist:
            out = np.zeros(self.max_n + 1, dtype=np.complex128)
            out[1:] = base[1:] * np.exp(1j * float(t) * np.log(n_vals))
            return out

        out_real = np.zeros(self.max_n + 1, dtype=np.float64)
        out_real[1:] = base[1:] * np.cos(float(t) * np.log(n_vals))
        return out_real

    def evaluate_chowla(
        self,
        shifts: Sequence[int] = (0, 2),
        f: np.ndarray | None = None,
        model_name: str = "liouville",
        max_x: int | None = None,
    ) -> ChowlaCorrelationResult:
        """Evaluate 2-point or k-point Chowla Cesàro and logarithmic correlations across scales."""
        shifts_list = [int(h) for h in shifts]
        if not shifts_list:
            raise ValueError("shifts must be a non-empty sequence of integers.")
        min_h = min(shifts_list)
        max_h = max(shifts_list)
        if min_h < 0:
            raise ValueError(f"All shifts must be non-negative; got {shifts_list}.")

        arr = self.liouville if f is None else np.asarray(f)
        available_x = arr.shape[0] - 1 - max_h
        x_end = available_x if max_x is None else int(max_x)
        if x_end < 2 or x_end > available_x:
            raise ValueError(
                f"max_x={x_end} out of valid range [2, {available_x}] for shifts {shifts_list}."
            )

        # Product prod_{h in shifts} f(n + h) for n = 1..x_end.
        prod = np.ones(x_end, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64)
        for h in shifts_list:
            prod *= arr[1 + h : x_end + 1 + h]

        prod_real = np.real(prod).astype(np.float64)
        n_idx = np.arange(1, x_end + 1, dtype=np.float64)
        cesaro_cum = np.cumsum(prod_real)
        log_cum = np.cumsum(prod_real / n_idx)

        # Logarithmically spaced scale trajectory always ending at x_end.
        raw_scales = np.geomspace(min(50, x_end), x_end, num=15)
        scales = sorted({max(2, min(x_end, int(round(s)))) for s in raw_scales} | {x_end})

        trajectory: list[ChowlaScalePoint] = []
        for xv in scales:
            c_avg = float(cesaro_cum[xv - 1] / float(xv))
            l_avg = float(log_cum[xv - 1] / math.log(float(xv)))
            trajectory.append(ChowlaScalePoint(x=xv, cesaro_avg=c_avg, log_avg=l_avg))

        final_cesaro = trajectory[-1].cesaro_avg
        final_log_avg = trajectory[-1].log_avg
        if abs(final_log_avg) > 1e-15:
            ratio = abs(final_cesaro) / abs(final_log_avg)
        else:
            ratio = 0.0 if abs(final_cesaro) <= 1e-15 else float("inf")

        return ChowlaCorrelationResult(
            shifts=shifts_list,
            model_name=model_name,
            max_x=x_end,
            final_cesaro=final_cesaro,
            final_log_avg=final_log_avg,
            scale_trajectory=trajectory,
            cesaro_to_log_ratio=ratio,
        )

    def evaluate_mr_short_intervals(
        self,
        X: int,
        H: int,
        f: np.ndarray | None = None,
        model_name: str = "liouville",
    ) -> ShortIntervalVarianceResult:
        """Compute Matomäki-Radziwiłł short-interval mean-square average on (X, 2X] with length H."""
        if X < 1 or H < 1:
            raise ValueError(f"X and H must be positive integers; got X={X}, H={H}.")

        arr = self.liouville if f is None else np.asarray(f)
        needed = 2 * X + H
        if needed >= arr.shape[0]:
            raise ValueError(
                f"2*X + H = {needed} exceeds array upper index {arr.shape[0] - 1}."
            )

        dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
        prefix = np.zeros(needed + 1, dtype=dtype)
        prefix[1:] = np.cumsum(arr[1 : needed + 1].astype(dtype))

        xs = np.arange(X + 1, 2 * X + 1)
        short_avgs = (prefix[xs + H] - prefix[xs]) / float(H)
        mean_sq_short_avg = float(np.mean(np.abs(short_avgs) ** 2))

        global_avg = (prefix[2 * X] - prefix[X]) / float(X)
        global_avg_sq = float(abs(global_avg) ** 2)

        # Normalized against random +/-1 baseline variance (1/H).
        variance_ratio = mean_sq_short_avg * float(H)

        # Non-pretentious functions exhibit o(1) short-interval mean square and bounded variance_ratio.
        exhibits_mr_cancellation = bool(mean_sq_short_avg < 0.05 and variance_ratio < 4.0)

        return ShortIntervalVarianceResult(
            model_name=model_name,
            X=int(X),
            H=int(H),
            mean_sq_short_avg=mean_sq_short_avg,
            global_avg_sq=global_avg_sq,
            variance_ratio=variance_ratio,
            exhibits_mr_cancellation=exhibits_mr_cancellation,
        )

    def scan_pretentious_distance(
        self,
        f: np.ndarray | None = None,
        model_name: str = "liouville",
        x: int | None = None,
        q_candidates: Sequence[int] = (1, 3, 5, 7, 11, 13),
        t_grid: Sequence[float] | None = None,
        pretentious_threshold: float = 1.0,
    ) -> PretentiousScanResult:
        """Scan Granville-Soundararajan pretentious distance D(f, chi_q n^{it}; x) over (q, t)."""
        arr = self.liouville if f is None else np.asarray(f)
        x_val = (arr.shape[0] - 1) if x is None else int(x)
        if x_val < 2 or x_val >= arr.shape[0]:
            raise ValueError(f"x={x_val} out of valid range [2, {arr.shape[0] - 1}].")

        if x_val <= self.max_n:
            idx_end = int(np.searchsorted(self.primes, x_val, side="right"))
            p_arr = self.primes[:idx_end]
        else:
            p_arr = primes_up_to(x_val)

        if p_arr.size == 0:
            raise ValueError(f"No primes <= x={x_val}.")

        f_p = arr[p_arr]
        p_float = p_arr.astype(np.float64)
        inv_p = 1.0 / p_float
        log_p = np.log(p_float)

        t_arr = np.linspace(-5.0, 5.0, 101) if t_grid is None else np.asarray(t_grid, dtype=np.float64)
        if t_arr.size == 0:
            raise ValueError("t_grid must be non-empty.")

        # Precompute twist matrix exp(-i * t * log p) of shape (len(t_arr), len(p_arr)).
        twist_matrix = np.exp(-1j * np.outer(t_arr, log_p))

        q_list = [int(q) for q in q_candidates]
        if not q_list:
            raise ValueError("q_candidates must be non-empty.")

        best_d_sq = float("inf")
        best_q = q_list[0]
        best_t = float(t_arr[0])
        per_q_min_distance: dict[int, float] = {}

        max_p = int(p_arr[-1])
        for q in q_list:
            if q == 1:
                chi_vals = np.ones_like(p_float)
            else:
                if q < 3 or q % 2 == 0:
                    raise ValueError(f"q_candidates must contain 1 or odd primes; got {q}.")
                chi_vals = real_character_mod_p(max_p, q)[p_arr].astype(np.float64)

            base_vec = f_p * np.conj(chi_vals)
            real_parts = np.real(base_vec[None, :] * twist_matrix)
            d_sq_vec = (1.0 - real_parts) @ inv_p
            d_sq_vec = np.where(np.abs(d_sq_vec) < 1e-12, 0.0, d_sq_vec)

            min_idx = int(np.argmin(d_sq_vec))
            q_min_d_sq = float(d_sq_vec[min_idx])
            q_min_d = math.sqrt(max(0.0, q_min_d_sq))
            per_q_min_distance[q] = q_min_d

            if q_min_d_sq < best_d_sq:
                best_d_sq = q_min_d_sq
                best_q = q
                best_t = float(t_arr[min_idx])

        min_distance = math.sqrt(max(0.0, best_d_sq))
        return PretentiousScanResult(
            model_name=model_name,
            x=x_val,
            num_primes=int(p_arr.size),
            q_candidates=q_list,
            t_grid_size=int(t_arr.size),
            min_distance=min_distance,
            min_distance_sq=best_d_sq,
            best_q=best_q,
            best_t=best_t,
            per_q_min_distance=per_q_min_distance,
            is_pretentious=bool(min_distance < pretentious_threshold),
        )

    def evaluate_entropy_decrement(
        self,
        shift_h: int = 2,
        primes_list: Sequence[int] | None = None,
        x: int | None = None,
        f: np.ndarray | None = None,
    ) -> EntropyDecrementResult:
        """Compute Tao (2016) entropy-decrement diagnostics for binary patterns X(n) = (f(n), f(n+h))."""
        if shift_h < 1:
            raise ValueError(f"shift_h must be >= 1; got {shift_h}.")

        arr = self.liouville if f is None else np.asarray(f)
        arr_real = np.real(arr)
        max_idx = arr_real.shape[0] - 1

        if primes_list is None:
            candidate_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        else:
            candidate_primes = [int(p) for p in primes_list]
        if not candidate_primes:
            raise ValueError("primes_list must be non-empty.")

        max_p = max(candidate_primes)
        max_valid_x = max_idx - shift_h - max_p
        x_val = max_valid_x if x is None else int(x)
        if x_val < 10 or x_val > max_valid_x:
            raise ValueError(
                f"x={x_val} out of valid range [10, {max_valid_x}] for shift_h={shift_h} and max_p={max_p}."
            )

        # Encode binary shifted pattern X(n) = (sign(f(n)), sign(f(n+h))) into {0, 1, 2, 3}.
        # 0: (-1,-1), 1: (-1,+1), 2: (+1,-1), 3: (+1,+1)
        n_total = x_val + max_p
        b0 = (arr_real[1 : n_total + 1] > 0).astype(np.int8)
        b1 = (arr_real[1 + shift_h : n_total + 1 + shift_h] > 0).astype(np.int8)
        states_all = (2 * b0 + b1).astype(np.int64)

        states_base = states_all[:x_val]
        base_entropy = _shannon_entropy_bits(states_base, 4)

        counts = np.bincount(states_base, minlength=4).astype(np.float64) / float(x_val)
        state_labels = ["(-1,-1)", "(-1,+1)", "(+1,-1)", "(+1,+1)"]
        state_distribution = {label: float(counts[i]) for i, label in enumerate(state_labels)}

        prime_diagnostics: list[PrimeEntropyPoint] = []
        for p in candidate_primes:
            # 1) Shifted correlation: X(n) vs X(n + p)
            s_a = states_all[:x_val]
            s_b = states_all[p : x_val + p]
            h_a = base_entropy
            h_b = _shannon_entropy_bits(s_b, 4)
            h_ab = _shannon_entropy_bits(4 * s_a + s_b, 16)
            mi_shift = max(0.0, h_a + h_b - h_ab)
            cond_shift = max(0.0, h_ab - h_b)

            # 2) Prime-dilated pattern: X(n) vs Y_p(n) = (f(p*n + 1), f(p*n + 1 + h))
            n_dil = min(x_val, (max_idx - 1 - shift_h) // p)
            if n_dil >= 10:
                dil_idx = p * np.arange(1, n_dil + 1, dtype=np.int64) + 1
                d0 = (arr_real[dil_idx] > 0).astype(np.int8)
                d1 = (arr_real[dil_idx + shift_h] > 0).astype(np.int8)
                y_states = (2 * d0 + d1).astype(np.int64)
                x_sub = states_all[:n_dil]

                h_x_sub = _shannon_entropy_bits(x_sub, 4)
                h_y = _shannon_entropy_bits(y_states, 4)
                h_xy = _shannon_entropy_bits(4 * x_sub + y_states, 16)
                mi_dil = max(0.0, h_x_sub + h_y - h_xy)
                cond_dil = max(0.0, h_xy - h_y)
            else:
                mi_dil = 0.0
                cond_dil = base_entropy

            prime_diagnostics.append(
                PrimeEntropyPoint(
                    p=p,
                    mutual_info_shift=mi_shift,
                    conditional_entropy_shift=cond_shift,
                    mutual_info_dilation=mi_dil,
                    conditional_entropy_dilation=cond_dil,
                )
            )

        mi_values = [pt.mutual_info_shift for pt in prime_diagnostics]
        return EntropyDecrementResult(
            shift_h=shift_h,
            x=x_val,
            base_entropy_bits=base_entropy,
            state_distribution=state_distribution,
            primes_evaluated=candidate_primes,
            prime_diagnostics=prime_diagnostics,
            mean_mutual_info=float(np.mean(mi_values)),
            min_mutual_info=float(np.min(mi_values)),
            max_mutual_info=float(np.max(mi_values)),
            total_entropy_decrement_bound_bits=2.0,
        )
