"""Phase 12 Workstream 1: 2D (max t_i, sum t_i) Epsilon-Enlarged Simplex Certifier.

Ports and generalizes the periodized-DFT 2D enlarged-simplex sieve certifier from
`results/classical-bv-30634/` (`PROOF.md`, `certificate.py`) to arbitrary multi-prime
gap bounds H_{m-1} under 100% classical Bombieri-Vinogradov (theta < 1/2,
Polymath8b Theorem 26(i), threshold M_{k,eps} > 4(m - 1)):

  - H_2 (m = 3, threshold > 8)
  - H_3 (m = 4, threshold > 12)
  - H_4 (m = 5, threshold > 16)
  - H_5 (m = 6, threshold > 20)

Dual rigorous backend:
  1. `backend="flint"`: Uses FLINT/Arb (`python-flint`) arbitrary-precision ball
     arithmetic (`acb.integral` + `acb.dft`) when `flint` is installed.
  2. `backend="iv"`: 100% rigorous outward-rounded `mpmath.iv` + Rump IEEE-754
     midpoint-radius ball arithmetic (self-certified Gauss-Legendre quadrature in
     s = log(1 + A*t) with analytic Cauchy-stadium remainder bounds, cancellation-free
     characteristic function phi_b(z) - 1, libm-free Taylor sin/cos balls, and
     Higham/Rump matrix-vector DFT enclosures). Requires only `mpmath` and `numpy`.
  3. `backend="auto"` (default): Uses `"flint"` if `python-flint` is importable,
     otherwise `"iv"`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import mpmath
import numpy as np
from mpmath import iv
from scipy.linalg import eigh

from hl1_harness.tuple_records import (
    rosser_schoenfeld_prime_window_bound,
    scan_prime_window_tuple,
)

try:
    from flint import acb as _flint_acb
    from flint import arb as _flint_arb
    from flint import ctx as _flint_ctx
    from flint import fmpq as _flint_fmpq

    HAS_FLINT = True
except ImportError:
    _flint_acb = None
    _flint_arb = None
    _flint_ctx = None
    _flint_fmpq = None
    HAS_FLINT = False


UNIT = 1 << 68
_U64 = 2.0**-53  # IEEE-754 float64 unit roundoff
_ETA64 = 2.0**-1074  # IEEE-754 float64 smallest positive subnormal

# High-precision split of pi/2 for libm-free range reduction in float64 ball arithmetic.
# Exact value: pi/2 = _PI_2_HI + _PI_2_LO + eps, |eps| < 2^-105.
_PI_2_HI = 1.5707963267948966  # float(pi/2)
_PI_2_LO = 6.123233995736766e-17  # float(pi/2 - _PI_2_HI)
_PI_2_REM = 1.0e-31  # generous upper bound on |pi/2 - (_PI_2_HI + _PI_2_LO)|


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class EnlargedSimplexWitness:
    """Exact rational specification of a 2D (max t_i, sum t_i) enlarged-simplex witness."""

    k: int
    A: int | str
    offset: int | str
    period: int | str
    fft_size: int
    modes: int
    tilt: str
    epsilon: str
    radii: list[str]
    boxes: list[str]
    heights: list[list[int]]
    label: str = ""
    m: int = 3
    threshold: float = 8.0
    diameter: int | None = None
    tuple_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "k": self.k,
            "A": self.A,
            "offset": self.offset,
            "period": self.period,
            "fft_size": self.fft_size,
            "modes": self.modes,
            "tilt": self.tilt,
            "epsilon": self.epsilon,
            "radii": list(self.radii),
            "boxes": list(self.boxes),
            "heights": [list(row) for row in self.heights],
        }
        if self.label:
            d["label"] = self.label
        if self.diameter is not None:
            d["diameter"] = self.diameter
        if self.tuple_file is not None:
            d["tuple"] = self.tuple_file
        return d

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        label: str = "",
        m: int = 3,
        threshold: float | None = None,
    ) -> "EnlargedSimplexWitness":
        eff_thr = float(threshold) if threshold is not None else float(4 * (m - 1))
        return cls(
            k=int(data["k"]),
            A=data["A"],
            offset=data["offset"],
            period=data["period"],
            fft_size=int(data["fft_size"]),
            modes=int(data["modes"]),
            tilt=str(data["tilt"]),
            epsilon=str(data["epsilon"]),
            radii=[str(x) for x in data["radii"]],
            boxes=[str(x) for x in data["boxes"]],
            heights=[[int(v) for v in row] for row in data["heights"]],
            label=label or str(data.get("label", f"H_{m - 1}")),
            m=int(data.get("m", m)),
            threshold=float(data.get("threshold", eff_thr)),
            diameter=int(data["diameter"]) if "diameter" in data else None,
            tuple_file=str(data["tuple"]) if "tuple" in data else None,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        label: str = "",
        m: int = 3,
        threshold: float | None = None,
    ) -> "EnlargedSimplexWitness":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, label=label, m=m, threshold=threshold)


@dataclass
class EnlargedSimplexCertResult:
    """Rigorous outward-rounded certification outcome for a 2D enlarged-simplex witness."""

    label: str
    m: int
    threshold: float
    k: int
    quotient_lower: float
    quotient_upper: float
    quotient_lower_str: str
    certified: bool
    backend: str
    dps: int
    elapsed_seconds: float
    diameter_upper_bound: int | None = None
    diameter_method: str = ""
    n_boxes: int = 0
    n_radii: int = 0
    modes: int = 0
    fft_size: int = 0
    epsilon: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Witness validation (shared by both backends)
# ---------------------------------------------------------------------------


def _parse_witness_grid(
    data: dict[str, Any],
) -> tuple[int, Fraction, Fraction, Fraction, int, int, Fraction, Fraction, Fraction, list[int], list[int], int, list[list[int]]]:
    k = int(data["k"])
    Aq = Fraction(data["A"])
    dq = Fraction(data["offset"])
    Lq = Fraction(data["period"])
    size = int(data["fft_size"])
    modes = int(data["modes"])
    tiltq = Fraction(data["tilt"])
    epsq = Fraction(data["epsilon"])

    if not (k > 3 and Aq > 0 and dq >= 0 and Lq >= 3 and size > 2 * modes and modes > 0):
        raise ValueError("Invalid transform parameters")
    if not tiltq > 0:
        raise ValueError("Positive tilt required for the wrap bound")
    if not 0 <= epsq < 1:
        raise ValueError("Invalid enlargement epsilon")

    hq = Lq / size

    def _indices(values: Sequence[Any]) -> list[int]:
        vals = [Fraction(v) / hq for v in values]
        if not all(v.denominator == 1 and v > 0 for v in vals):
            raise ValueError("Misaligned grid")
        return [int(v) for v in vals]

    R = _indices(data["radii"])
    B = _indices(data["boxes"])
    inner = _indices([1 - epsq])[0]

    if (
        sorted(set(R)) != R
        or sorted(set(B)) != B
        or R[-1] * hq > 1 + epsq
        or B[-1] > R[-1]
        or inner > R[-1]
        or R[-1] >= size
    ):
        raise ValueError("Invalid support")

    H = data["heights"]
    if len(H) != len(B) or any(
        len(row) != len(R) or any(type(x) is not int or x < 0 for x in row) for row in H
    ):
        raise ValueError("Invalid heights")

    return k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H


# ---------------------------------------------------------------------------
# Backend 1: FLINT / Arb (exact port of results/classical-bv-30634/certificate.py)
# ---------------------------------------------------------------------------


def _flint_ball(x: Any) -> Any:
    r = Fraction(x)
    return _flint_arb(_flint_fmpq(r.numerator, r.denominator))


def _flint_floor_bound(x: Any) -> int:
    return int((UNIT * x).lower().floor().unique_fmpz())


def _flint_ceil_bound(x: Any) -> int:
    return -_flint_floor_bound(-x)


class _FlintBoxLaw:
    def __init__(self, A: Any, offset: Any, T: Any, period: Any) -> None:
        self.A, self.d, self.T, self.L = A, offset, T, period
        self.end = (1 + A * T).log()
        self.C = T / (1 + A * T) + (2 * offset * self.end + offset**2 * T) / A**2

    def transform(self, z: Any) -> Any:
        a = self.d / self.A

        def integrand(s: Any, analytic: Any) -> Any:
            e = s.exp()
            return ((-s).exp() + 2 * a + a * a * e) * (z / self.A * s.expm1()).exp()

        return _flint_acb.integral(
            integrand, 0, self.end, abs_tol=_flint_arb(2) ** -85, rel_tol=_flint_arb(2) ** -85
        ) / (self.A * self.C)

    def tails(self, j: int, n: int) -> tuple[Any, Any]:
        t0, t1 = _flint_arb(0), _flint_arb(0)
        pi = _flint_arb.pi()
        half = _flint_ball("1/2")
        while True:
            r = self.L * (1 + self.d / self.A) ** 2 / (pi * self.C * n)
            if r < half:
                return t0 + r**j / j, t1 + n * n * r**j / (j - 2)
            a = self.L / (pi * n)
            if not a < self.T:
                raise ValueError("Insufficient modes for this box")
            rho = (
                a / (1 + self.A * a)
                + (2 * self.d * (1 + self.A * a).log() + self.d**2 * a) / self.A**2
            ) / self.C
            t0 += rho**j
            t1 += 2 * n * n * rho**j
            n *= 2

    def bins(
        self, k: int, full_C: Any, modes: int, size: int, length: int, tilt: Any
    ) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]], Any, Any]:
        pi = _flint_arb.pi()
        freq = [_flint_acb(0, 2 * pi * n / self.L) for n in range(1, modes + 1)]
        phi = [self.transform(z) for z in freq]
        kernel = [-(-z * self.L / size).expm1() / (z * self.L) for z in freq]
        ratio = self.C / full_C
        power = [(v * ratio) ** (k - 1) for v in phi]
        lam = ratio ** (k - 1)
        tail_j, slope_tail = self.tails(k - 1, modes)
        tail_k, _ = self.tails(k, modes)
        error_j = 2 * lam * tail_j / pi
        error_k = 2 * lam * ratio * tail_k / pi
        slope = (4 * pi / self.L**2) * (
            sum(n * abs(p) for n, p in enumerate(power, 1)) + lam * slope_tail
        )
        imag = _flint_acb(0, 1)
        spectrum = [_flint_acb(0)] * size
        spectrum[0] = lam * (1 + imag * ratio) / size
        for n, (p, v, f) in enumerate(zip(power, phi, kernel), 1):
            first = p * f
            second = first * v * ratio
            spectrum[n] = first + imag * second
            spectrum[-n] = first.conjugate() + imag * second.conjugate()
        cells = _flint_acb.dft(spectrum)[:length]
        mass_j = (
            [_flint_floor_bound(c.real - error_j) for c in cells],
            [_flint_ceil_bound(c.real + error_j) for c in cells],
        )
        mass_k = (
            [_flint_floor_bound(c.imag - error_k) for c in cells],
            [_flint_ceil_bound(c.imag + error_k) for c in cells],
        )
        wrap = (ratio * self.transform(tilt).real) ** (k - 1) * (-tilt * self.L).exp()
        return mass_j, mass_k, slope.upper(), wrap.upper()


def _sieve_flint(data: dict[str, Any], dps: int = 50) -> tuple[float, float, str]:
    if not HAS_FLINT:
        raise RuntimeError("python-flint is not installed")
    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H = _parse_witness_grid(data)
    old_prec = _flint_ctx.prec
    _flint_ctx.prec = max(128, int(math.ceil(dps * 3.322)) + 32)
    try:
        A = _flint_ball(Aq)
        d = _flint_ball(dq)
        L = _flint_ball(Lq)
        h = _flint_ball(hq)
        tilt = _flint_ball(tiltq)

        laws = [_FlintBoxLaw(A, d, b * h, L) for b in B]
        C = laws[-1].C
        full = [law.bins(k, C, modes, size, R[-1], tilt) for law in laws]
        zero = ([0] * R[-1], [0] * R[-1])

        avg_lo, avg_hi, deltas, ends = [], [], [], [_flint_arb(0)]
        last = _flint_arb(0)
        for j in range(B[-1]):
            x = (j + 1) * h
            lg = (1 + A * x).log()
            U = lg + d * x
            antideriv = (x + 1 / A) * lg - x + d * x * x / 2
            avg = (antideriv - last) / h
            avg_lo.append(_flint_floor_bound(avg))
            avg_hi.append(_flint_ceil_bound(avg))
            deltas.append(_flint_ceil_bound(U - ends[-1]))
            last = antideriv
            ends.append(U)

        den = 0
        num = _flint_arb(0)
        vl, vh, osc = [0] * inner, [0] * inner, [0] * inner
        for m in reversed(range(len(B))):
            mj, mi, slope, wrap = full[m]
            pj, pi, prev_slope, _ = full[m - 1] if m else (zero, zero, _flint_arb(0), 0)
            boundary = 0
            for height, r in zip(H[m], R):
                den += height**2 * (sum(mi[1][boundary:r]) - sum(pi[0][boundary:r]))
                boundary = r
            row = [v - (H[m + 1][a] if m + 1 < len(B) else 0) for a, v in enumerate(H[m])]
            b = B[m]
            flatlo = _flint_floor_bound(ends[b])
            flathi = _flint_ceil_bound(ends[b])
            for a, r in enumerate(R):
                c = row[a] - (row[a + 1] if a + 1 < len(R) else 0)
                if c == 0:
                    continue
                lo, hi = (avg_lo, avg_hi) if c > 0 else (avg_hi, avg_lo)
                fl, fh = (flatlo, flathi) if c > 0 else (flathi, flatlo)
                for i in range(min(inner, max(0, r - b))):
                    vl[i] += c * fl
                    vh[i] += c * fh
                for i in range(max(0, r - b), min(inner, r)):
                    j = r - i - 1
                    vl[i] += c * lo[j]
                    vh[i] += c * hi[j]
                    osc[i] += abs(c) * deltas[j]
            main = sum(max(0, y - z) * max(0, v) ** 2 for y, z, v in zip(mj[0], pj[1], vl))
            cov = sum(max(0, v) * o for v, o in zip(vh, osc))
            cap = max(max(row) for row in H[m:]) * ends[-1]
            num += (
                _flint_arb(main) / UNIT**3
                - (slope + prev_slope) * h * h * cov / (2 * UNIT**2)
                - wrap * cap**2
            )
        if den <= 0:
            raise ArithmeticError("Invalid denominator")
        q = k * num / (A * A * C * (_flint_arb(den) / UNIT))
        lo_str = str(q.lower())
        return float(q.lower()), float(q.upper()), lo_str
    finally:
        _flint_ctx.prec = old_prec


# ---------------------------------------------------------------------------
# Backend 2: 100% Rigorous Outward-Rounded mpmath.iv + Rump Ball Arithmetic
# ---------------------------------------------------------------------------


def _iv_frac(x: Fraction | int | str) -> Any:
    r = Fraction(x)
    return iv.mpf(r.numerator) / iv.mpf(r.denominator)


def _iv_floor_bound(x: Any) -> int:
    """Rigorous integer floor of UNIT * lower(x)."""
    val = (iv.mpf(UNIT) * x).a
    return int(mpmath.floor(val))


def _iv_ceil_bound(x: Any) -> int:
    """Rigorous integer ceil of UNIT * upper(x)."""
    val = (iv.mpf(UNIT) * x).b
    return int(mpmath.ceil(val))


def _iv_to_ball64(x: Any) -> tuple[float, float]:
    """Convert an mpmath.iv.mpf interval [a, b] into a rigorous float64 ball (m, r)."""
    a_f = float(x.a)
    b_f = float(x.b)
    m = 0.5 * (a_f + b_f)
    m_iv = iv.mpf(m)
    err_lo = float((m_iv - x.a).b)
    err_hi = float((x.b - m_iv).b)
    r = max(0.0, err_lo, err_hi)
    # Bump r up by 1 ulp to guarantee exact containment even after float() conversion.
    r = math.nextafter(r * (1.0 + 4.0 * _U64) + _ETA64, math.inf)
    return m, r


def _ball_add(
    am: np.ndarray, ar: np.ndarray, bm: np.ndarray, br: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    m = am + bm
    r = (ar + br + _U64 * np.abs(m) + _ETA64) * (1.0 + 8.0 * _U64)
    return m, r


def _ball_sub(
    am: np.ndarray, ar: np.ndarray, bm: np.ndarray, br: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    m = am - bm
    r = (ar + br + _U64 * np.abs(m) + _ETA64) * (1.0 + 8.0 * _U64)
    return m, r


def _ball_mul(
    am: np.ndarray, ar: np.ndarray, bm: np.ndarray, br: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    m = am * bm
    r = (
        np.abs(am) * br + ar * (np.abs(bm) + br) + _U64 * np.abs(m) + _ETA64
    ) * (1.0 + 12.0 * _U64)
    return m, r


def _ball_scale(am: np.ndarray, ar: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    m = am * c
    r = (ar * abs(c) + _U64 * np.abs(m) + _ETA64) * (1.0 + 8.0 * _U64)
    return m, r


def _ball_sincos_libm_free(
    tm: np.ndarray, tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rigorous float64 ball enclosure for (sin(theta), cos(theta)) without trusting libm.

    Reduces theta = q*(pi/2) + delta with |delta| <= pi/4 + tr (requires |delta| <= 1.0),
    then evaluates degree-15/14 Taylor polynomials in pure IEEE-754 ball arithmetic.
    """
    # Integer quadrant q = round(tm / (pi/2))
    q = np.rint(tm / _PI_2_HI)
    # delta = (tm - q * _PI_2_HI) - q * _PI_2_LO, exact error bounded by |q| * _PI_2_REM
    q_hi_m = q * _PI_2_HI
    q_hi_r = _U64 * np.abs(q_hi_m) + _ETA64
    d1_m, d1_r = _ball_sub(tm, tr, q_hi_m, q_hi_r)
    q_lo_m = q * _PI_2_LO
    q_lo_r = _U64 * np.abs(q_lo_m) + np.abs(q) * _PI_2_REM + _ETA64
    dm, dr = _ball_sub(d1_m, d1_r, q_lo_m, q_lo_r)

    # Upper bound on |delta| for Taylor truncation error
    d_abs = (np.abs(dm) + dr) * (1.0 + 4.0 * _U64)
    # If any entry has huge radius (>= 1.0), clamp sin/cos to [-1, 1] at the end.
    large_mask = d_abs > 1.0
    if np.any(large_mask):
        dm = np.where(large_mask, 0.0, dm)
        dr = np.where(large_mask, 0.0, dr)
        d_abs = np.where(large_mask, 0.0, d_abs)

    # Compute d2 = delta^2 in ball arithmetic
    d2m, d2r = _ball_mul(dm, dr, dm, dr)

    # sin(d) = d * (1 - d^2/6 + d^4/120 - d^6/5040 + d^8/362880 - d^10/39916800 + d^12/6227020800 - d^14/1307674368000)
    # Remainder <= |d|^17 / 17!
    sin_coeffs = (
        -1.0 / 1307674368000.0,
        1.0 / 6227020800.0,
        -1.0 / 39916800.0,
        1.0 / 362880.0,
        -1.0 / 5040.0,
        1.0 / 120.0,
        -1.0 / 6.0,
        1.0,
    )
    pm = np.full_like(dm, sin_coeffs[0])
    pr = np.full_like(dm, _U64 * abs(sin_coeffs[0]) + _ETA64)
    for c in sin_coeffs[1:]:
        pm, pr = _ball_mul(pm, pr, d2m, d2r)
        cm = np.full_like(dm, c)
        cr = np.full_like(dm, _U64 * abs(c) + _ETA64)
        pm, pr = _ball_add(pm, pr, cm, cr)
    sm, sr = _ball_mul(dm, dr, pm, pr)
    # Add rigorous Taylor truncation error |d|^17 / 17!
    sin_rem = (d_abs**17) / 355687428096000.0 * (1.0 + 32.0 * _U64)
    sr = (sr + sin_rem) * (1.0 + 8.0 * _U64)

    # cos(d) = 1 - d^2/2 + d^4/24 - d^6/720 + d^8/40320 - d^10/3628800 + d^12/479001600 - d^14/87178291200
    # Remainder <= |d|^16 / 16!
    cos_coeffs = (
        -1.0 / 87178291200.0,
        1.0 / 479001600.0,
        -1.0 / 3628800.0,
        1.0 / 40320.0,
        -1.0 / 720.0,
        1.0 / 24.0,
        -1.0 / 2.0,
        1.0,
    )
    cm = np.full_like(dm, cos_coeffs[0])
    cr = np.full_like(dm, _U64 * abs(cos_coeffs[0]) + _ETA64)
    for c in cos_coeffs[1:]:
        cm, cr = _ball_mul(cm, cr, d2m, d2r)
        kc = np.full_like(dm, c)
        kr = np.full_like(dm, _U64 * abs(c) + _ETA64)
        cm, cr = _ball_add(cm, cr, kc, kr)
    cos_rem = (d_abs**16) / 20922789888000.0 * (1.0 + 32.0 * _U64)
    cr = (cr + cos_rem) * (1.0 + 8.0 * _U64)

    # Quadrant reconstruction (exact sign-flip / swap)
    quad = (q.astype(np.int64)) & 3
    out_sm = np.where(quad == 0, sm, np.where(quad == 1, cm, np.where(quad == 2, -sm, -cm)))
    out_sr = np.where((quad & 1) == 0, sr, cr)
    out_cm = np.where(quad == 0, cm, np.where(quad == 1, -sm, np.where(quad == 2, -cm, sm)))
    out_cr = np.where((quad & 1) == 0, cr, sr)

    if np.any(large_mask):
        out_sm = np.where(large_mask, 0.0, out_sm)
        out_sr = np.where(large_mask, 1.0, out_sr)
        out_cm = np.where(large_mask, 0.0, out_cm)
        out_cr = np.where(large_mask, 1.0, out_cr)

    return out_sm, out_sr, out_cm, out_cr


def _ball_matvec(
    am: np.ndarray, ar: np.ndarray, xm: np.ndarray, xr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous Rump/Higham IEEE-754 ball enclosure for matrix-vector product A @ x."""
    k_dim = am.shape[1]
    gamma = ((k_dim + 2) * _U64) / (1.0 - (k_dim + 2) * _U64)
    mid = am @ xm
    abs_am = np.abs(am)
    abs_xm = np.abs(xm)
    err_dot = gamma * (abs_am @ abs_xm) + k_dim * _ETA64
    err_prop = abs_am @ xr + ar @ (abs_xm + xr)
    rad = (err_prop * (1.0 + 4.0 * gamma) + err_dot) * (1.0 + 16.0 * _U64) + 1e-300
    return mid, rad


@lru_cache(maxsize=8)
def _certified_gauss_legendre_iv(q: int, dps: int) -> tuple[list[Any], list[Any], Fraction]:
    """Self-certified q-point Gauss-Legendre nodes & weights on [-1, 1] in mpmath.iv.

    Each node is certified via an interval Newton contraction step on P_q(x) = 0,
    and each weight is computed directly in mpmath.iv as 2 / ((1 - x_i^2) * P'_q(x_i)^2).
    Also returns the exact rational Peano/Cauchy remainder constant:
        C_q = 2^(2q+1) * (q!)^4 / ((2q+1) * ((2q)!)^2).
    """
    old_dps = mpmath.mp.dps
    old_iv_dps = iv.dps
    mpmath.mp.dps = dps + 20
    iv.dps = dps
    try:
        # Initial high-precision roots via Golub-Welsch / Newton in mpmath.mp
        def legendre_and_deriv(n: int, x: Any) -> tuple[Any, Any]:
            p0 = x * 0 + 1
            p1 = x
            for m in range(2, n + 1):
                p2 = ((2 * m - 1) * x * p1 - (m - 1) * p0) / m
                p0, p1 = p1, p2
            # P'_n(x) = n * (x * P_n(x) - P_{n-1}(x)) / (x^2 - 1)
            dp = n * (x * p1 - p0) / (x * x - 1)
            return p1, dp

        nodes_iv: list[Any] = []
        weights_iv: list[Any] = []
        eps_box = mpmath.mpf(10) ** -(dps - 4)
        for i in range(1, q + 1):
            # Standard asymptotic guess for i-th root of P_q
            x0 = mpmath.cos(mpmath.pi * (i - 0.25) / (q + 0.5))
            for _ in range(12):
                p_val, dp_val = legendre_and_deriv(q, x0)
                step = p_val / dp_val
                x0 -= step
                if abs(step) < mpmath.mpf(10) ** -(dps + 10):
                    break
            # Interval Newton certification in mpmath.iv
            X = iv.mpf([x0 - eps_box, x0 + eps_box])
            m_pt = iv.mpf(x0)
            p_m, _ = legendre_and_deriv(q, m_pt)
            _, dp_X = legendre_and_deriv(q, X)
            N_X = m_pt - p_m / dp_X
            if not (N_X.a >= X.a and N_X.b <= X.b):
                raise RuntimeError(f"Interval Newton failed to certify GL node {i}/{q}")
            _, dp_root = legendre_and_deriv(q, N_X)
            w_iv = iv.mpf(2) / ((iv.mpf(1) - N_X * N_X) * dp_root * dp_root)
            nodes_iv.append(N_X)
            weights_iv.append(w_iv)

        fq = math.factorial(q)
        f2q = math.factorial(2 * q)
        c_q = Fraction(2 ** (2 * q + 1) * (fq**4), (2 * q + 1) * (f2q**2))
        return nodes_iv, weights_iv, c_q
    finally:
        mpmath.mp.dps = old_dps
        iv.dps = old_iv_dps


def _iv_C_diff(A_iv: Any, d_iv: Any, b1_iv: Any, b2_iv: Any) -> Any:
    """Cancellation-free interval enclosure of C_{b2} - C_{b1} for 0 <= b1 <= b2."""
    db = b2_iv - b1_iv
    denom1 = iv.mpf(1) + A_iv * b1_iv
    denom2 = iv.mpf(1) + A_iv * b2_iv
    term1 = db / (denom1 * denom2)
    log_ratio = iv.log(iv.mpf(1) + (A_iv * db) / denom1)
    term2 = (iv.mpf(2) * d_iv * log_ratio + d_iv * d_iv * db) / (A_iv * A_iv)
    return term1 + term2


def _iv_tails(
    A_iv: Any, d_iv: Any, L_iv: Any, T_iv: Any, C_iv: Any, j: int, n_start: int
) -> tuple[Any, Any]:
    """Rigorous omitted-mode tail bounds for sum_{n > n_start} |phi_n|^j / n and n |phi_n|^j."""
    t0 = iv.mpf(0)
    t1 = iv.mpf(0)
    pi = iv.pi
    half = iv.mpf("0.5")
    g0_sq = (iv.mpf(1) + d_iv / A_iv) ** 2
    n = n_start
    while True:
        r = L_iv * g0_sq / (pi * C_iv * iv.mpf(n))
        if r.b < half.a:
            rj = r**j
            return t0 + rj / iv.mpf(j), t1 + iv.mpf(n * n) * rj / iv.mpf(j - 2)
        a = L_iv / (pi * iv.mpf(n))
        if not (a.b < T_iv.a):
            raise ValueError(f"Insufficient modes ({n_start}) for box cutoff {float(T_iv.a)}")
        # Cancellation-free rho = 1 - (C_T - C_a) / C_T
        c_diff = _iv_C_diff(A_iv, d_iv, a, T_iv)
        rho = iv.mpf(1) - c_diff / C_iv
        if rho.a < 0:
            rho = iv.mpf([0, rho.b])
        rho_j = rho**j
        t0 = t0 + rho_j
        t1 = t1 + iv.mpf(2 * n * n) * rho_j
        n *= 2


def _ball_matmul(
    am: np.ndarray, ar: np.ndarray, bm: np.ndarray, br: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rigorous Rump/Higham IEEE-754 ball enclosure for matrix-matrix product A @ B."""
    k_dim = am.shape[1]
    gamma = ((k_dim + 2) * _U64) / (1.0 - (k_dim + 2) * _U64)
    mid = am @ bm
    abs_am = np.abs(am)
    abs_bm = np.abs(bm)
    err_dot = gamma * (abs_am @ abs_bm) + k_dim * _ETA64
    err_prop = abs_am @ br + ar @ (abs_bm + br)
    rad = (err_prop * (1.0 + 4.0 * gamma) + err_dot) * (1.0 + 16.0 * _U64) + 1e-300
    return mid, rad


def _precompute_dft_trig_table(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute rigorous libm-free float64 balls for sin/cos(2*pi*k/size), k=0..size-1."""
    step_iv = iv.mpf(2) * iv.pi / iv.mpf(size)
    step_m, step_r = _iv_to_ball64(step_iv)
    k_f = np.arange(size, dtype=np.float64)
    tm = k_f * step_m
    tr = (k_f * step_r + _U64 * np.abs(tm) + _ETA64) * (1.0 + 8.0 * _U64)
    return _ball_sincos_libm_free(tm, tr)


def _iv_dft_cells_batched(
    lam_list: list[Any],
    ratio_list: list[Any],
    first_all: list[list[Any]],
    second_all: list[list[Any]],
    size: int,
    length: int,
    error_j_list: list[Any],
    error_k_list: list[Any],
) -> list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]]:
    """Rigorous batched outward-rounded DFT for all boxes simultaneously.

    Precomputes the 1D trig table of size `size` ONCE using libm-free Taylor balls,
    then evaluates all boxes in a single batched Rump/Higham matrix-matrix multiply.
    """
    n_boxes = len(first_all)
    modes = len(first_all[0])
    two = iv.mpf(2)
    n_cols = 2 * n_boxes  # columns [0..n_boxes-1] = mass_j, [n_boxes..2*n_boxes-1] = mass_k

    re_m = np.empty((modes, n_cols), dtype=np.float64)
    re_r = np.empty((modes, n_cols), dtype=np.float64)
    im_m = np.empty((modes, n_cols), dtype=np.float64)
    im_r = np.empty((modes, n_cols), dtype=np.float64)

    dc_m = np.empty(n_cols, dtype=np.float64)
    dc_r = np.empty(n_cols, dtype=np.float64)
    err_up = np.empty(n_cols, dtype=np.float64)

    size_iv = iv.mpf(size)
    for bi in range(n_boxes):
        dc_m[bi], dc_r[bi] = _iv_to_ball64(lam_list[bi] / size_iv)
        dc_m[n_boxes + bi], dc_r[n_boxes + bi] = _iv_to_ball64(
            lam_list[bi] * ratio_list[bi] / size_iv
        )
        err_up[bi] = math.nextafter(
            float(error_j_list[bi].b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
        )
        err_up[n_boxes + bi] = math.nextafter(
            float(error_k_list[bi].b) * (1.0 + 4.0 * _U64) + _ETA64, math.inf
        )
        for idx in range(modes):
            f = two * first_all[bi][idx]
            s = two * second_all[bi][idx]
            re_m[idx, bi], re_r[idx, bi] = _iv_to_ball64(f.real)
            im_m[idx, bi], im_r[idx, bi] = _iv_to_ball64(f.imag)
            re_m[idx, n_boxes + bi], re_r[idx, n_boxes + bi] = _iv_to_ball64(s.real)
            im_m[idx, n_boxes + bi], im_r[idx, n_boxes + bi] = _iv_to_ball64(s.imag)

    sin_tab_m, sin_tab_r, cos_tab_m, cos_tab_r = _precompute_dft_trig_table(size)

    out_lo = [[0] * length for _ in range(n_cols)]
    out_hi = [[0] * length for _ in range(n_cols)]

    n_arr = np.arange(1, modes + 1, dtype=np.int64)
    chunk_rows = max(256, min(length, 2048))
    unit_f = float(UNIT)

    for r0 in range(0, length, chunk_rows):
        r1 = min(length, r0 + chunk_rows)
        r_arr = np.arange(r0, r1, dtype=np.int64)
        k_mod = (r_arr[:, None] * n_arr[None, :]) % size
        cm = cos_tab_m[k_mod]
        cr = cos_tab_r[k_mod]
        sm = sin_tab_m[k_mod]
        sr = sin_tab_r[k_mod]

        # Re((a + i b) * (cos - i sin)) = a * cos + b * sin
        c_m, c_r = _ball_matmul(cm, cr, re_m, re_r)
        s_m, s_r = _ball_matmul(sm, sr, im_m, im_r)
        tot_m, tot_r = _ball_add(c_m, c_r, s_m, s_r)
        tot_m, tot_r = _ball_add(tot_m, tot_r, dc_m[None, :], dc_r[None, :])
        tot_r = (tot_r + err_up[None, :]) * (1.0 + 8.0 * _U64)

        lo_f = (tot_m - tot_r) - _U64 * (np.abs(tot_m) + tot_r) - _ETA64
        hi_f = (tot_m + tot_r) + _U64 * (np.abs(tot_m) + tot_r) + _ETA64
        # Multiply by exact power of two UNIT = 2^68 (exact exponent shift in IEEE-754)
        lo_u = np.floor(lo_f * unit_f)
        hi_u = np.ceil(hi_f * unit_f)

        for col in range(n_cols):
            lo_col = out_lo[col]
            hi_col = out_hi[col]
            lo_slice = lo_u[:, col].tolist()
            hi_slice = hi_u[:, col].tolist()
            for local_i in range(r1 - r0):
                g_i = r0 + local_i
                lo_col[g_i] = int(lo_slice[local_i]) - 1
                hi_col[g_i] = int(hi_slice[local_i]) + 1

    results: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]] = []
    for bi in range(n_boxes):
        results.append(
            ((out_lo[bi], out_hi[bi]), (out_lo[n_boxes + bi], out_hi[n_boxes + bi]))
        )
    return results


def _compute_all_box_transforms_iv(
    A_iv: Any,
    d_iv: Any,
    L_iv: Any,
    tilt_iv: Any,
    B_vals_iv: list[Any],
    modes: int,
    dps: int,
    gl_order: int = 12,
) -> tuple[list[Any], list[list[Any]], list[Any]]:
    """Compute rigorous mpmath.iv enclosures for (C_b, phi_b(2*pi*i*n/L) - 1, phi_b(tilt) - 1)
    for every box cutoff b in B_vals_iv, using self-certified Gauss-Legendre quadrature in
    s = log(1 + A*t) with analytic Cauchy-stadium remainder bounds and cancellation-free
    integration over disjoint subintervals [b_{m-1}, b_m].
    """
    nodes_iv, weights_iv, c_q_frac = _certified_gauss_legendre_iv(gl_order, dps)
    c_q_iv = _iv_frac(c_q_frac)
    a_iv = d_iv / A_iv
    pi_iv = iv.pi

    # Exact closed-form C_b and disjoint increments dC_m = C_{b_m} - C_{b_{m-1}}
    C_vals_iv: list[Any] = []
    s_ends_iv: list[Any] = []
    for b_iv in B_vals_iv:
        sb = iv.log(iv.mpf(1) + A_iv * b_iv)
        s_ends_iv.append(sb)
        cb = b_iv / (iv.mpf(1) + A_iv * b_iv) + (
            iv.mpf(2) * d_iv * sb + d_iv * d_iv * b_iv
        ) / (A_iv * A_iv)
        C_vals_iv.append(cb)

    # Half-frequencies omega_n / 2 = pi*n / L as float64 balls (for single sincos call)
    half_om_m = np.empty(modes, dtype=np.float64)
    half_om_r = np.empty(modes, dtype=np.float64)
    pi_over_L = pi_iv / L_iv
    for n in range(1, modes + 1):
        om_iv = iv.mpf(n) * pi_over_L
        half_om_m[n - 1], half_om_r[n - 1] = _iv_to_ball64(om_iv)
    omega_max_up = float((iv.mpf(2 * modes) * pi_over_L).b)
    A_lo = float(A_iv.a)
    tilt_up = float(tilt_iv.b)
    a_up = float(a_iv.b)
    c_q_up = float(c_q_iv.b)

    # Stadium radius r = 2.5 with gl_order = 12 gives C_12 / 2.5^24 ~ 2.6e-17 per panel
    r_stad = 2.5
    inv_r_2q = r_stad ** (-2 * gl_order)

    cum_re_iv = [iv.mpf(0) for _ in range(modes)]
    cum_im_iv = [iv.mpf(0) for _ in range(modes)]
    cum_tilt_iv = iv.mpf(0)

    phi_m1_all: list[list[Any]] = []
    phi_tilt_m1_all: list[Any] = []

    half_iv = iv.mpf("0.5")
    for bi, b_iv in enumerate(B_vals_iv):
        s0_iv = iv.mpf(0) if bi == 0 else s_ends_iv[bi - 1]
        s1_iv = s_ends_iv[bi]
        b0_f = 0.0 if bi == 0 else float(B_vals_iv[bi - 1].a)
        b1_f = float(b_iv.b)
        ds_tot = float((s1_iv - s0_iv).b)
        dt_tot = max(0.0, b1_f - b0_f)

        # Choose number of uniform s-panels so that on every panel:
        #   r_stad * delta <= 0.45   AND   (omega_max / A) * e^{s1 + r_stad*delta} * (r_stad*delta) <= 4.0
        n_pan_s = int(math.ceil(ds_tot / (2.0 * 0.45 / r_stad)))
        n_pan_osc = int(math.ceil(dt_tot * omega_max_up * r_stad / 4.0))
        n_pan = max(4, n_pan_s, n_pan_osc)

        panel_ds_iv = (s1_iv - s0_iv) / iv.mpf(n_pan)
        delta_iv = panel_ds_iv * half_iv
        delta_up = float(delta_iv.b)
        r_delta_up = r_stad * delta_up

        n_nodes = n_pan * gl_order
        t_m = np.empty(n_nodes, dtype=np.float64)
        t_r = np.empty(n_nodes, dtype=np.float64)
        base_m = np.empty(n_nodes, dtype=np.float64)
        base_r = np.empty(n_nodes, dtype=np.float64)

        quad_err_osc_total = 0.0
        quad_err_tilt_total = 0.0
        tilt_sub_sum = iv.mpf(0)

        idx = 0
        for p_i in range(n_pan):
            u_lo_iv = s0_iv + iv.mpf(p_i) * panel_ds_iv
            u_hi_iv = s0_iv + iv.mpf(p_i + 1) * panel_ds_iv
            c_iv = (u_lo_iv + u_hi_iv) * half_iv

            u_lo_f = float(u_lo_iv.a)
            u_hi_f = float(u_hi_iv.b)
            g_bound = (
                math.exp(-(u_lo_f - r_delta_up))
                + 2.0 * a_up
                + (a_up * a_up) * math.exp(u_hi_f + r_delta_up)
            )
            e_hi = math.exp(u_hi_f + r_delta_up)
            exp_osc_bound = math.exp((omega_max_up / A_lo) * e_hi * min(1.0, r_delta_up)) + 1.0
            panel_err_osc = (delta_up * c_q_up * inv_r_2q * g_bound * exp_osc_bound) / A_lo
            quad_err_osc_total += panel_err_osc

            exp_tilt_bound = math.exp((tilt_up / A_lo) * max(0.0, e_hi - 1.0)) + 1.0
            panel_err_tilt = (delta_up * c_q_up * inv_r_2q * g_bound * exp_tilt_bound) / A_lo
            quad_err_tilt_total += panel_err_tilt

            for gi in range(gl_order):
                s_iv = c_iv + delta_iv * nodes_iv[gi]
                es_iv = iv.exp(s_iv)
                t_iv = (es_iv - iv.mpf(1)) / A_iv
                base_iv = (
                    (iv.exp(-s_iv) + iv.mpf(2) * a_iv + a_iv * a_iv * es_iv)
                    * delta_iv
                    * weights_iv[gi]
                    / A_iv
                )
                t_m[idx], t_r[idx] = _iv_to_ball64(t_iv)
                base_m[idx], base_r[idx] = _iv_to_ball64(base_iv)
                tilt_sub_sum = tilt_sub_sum + base_iv * (iv.exp(tilt_iv * t_iv) - iv.mpf(1))
                idx += 1

        # Single libm-free sincos call at half-angle (omega * t / 2):
        #   Re = -2 * sin^2(wt/2),   Im = sin(wt) = 2 * sin(wt/2) * cos(wt/2)
        hwt_m, hwt_r = _ball_mul(
            half_om_m[:, None], half_om_r[:, None], t_m[None, :], t_r[None, :]
        )
        sh_m, sh_r, ch_m, ch_r = _ball_sincos_libm_free(hwt_m, hwt_r)
        sh2_m, sh2_r = _ball_mul(sh_m, sh_r, sh_m, sh_r)
        re_ker_m, re_ker_r = _ball_scale(sh2_m, sh2_r, -2.0)
        sc_m, sc_r = _ball_mul(sh_m, sh_r, ch_m, ch_r)
        im_ker_m, im_ker_r = _ball_scale(sc_m, sc_r, 2.0)

        sub_re_m, sub_re_r = _ball_matvec(re_ker_m, re_ker_r, base_m, base_r)
        sub_im_m, sub_im_r = _ball_matvec(im_ker_m, im_ker_r, base_m, base_r)

        err_osc_iv = iv.mpf([-quad_err_osc_total * 1.01, quad_err_osc_total * 1.01])
        err_tilt_iv = iv.mpf([-quad_err_tilt_total * 1.01, quad_err_tilt_total * 1.01])

        cum_tilt_iv = cum_tilt_iv + tilt_sub_sum + err_tilt_iv
        cb_iv = C_vals_iv[bi]
        phi_tilt_m1_all.append(cum_tilt_iv / cb_iv)

        phi_m1_box: list[Any] = []
        for n_i in range(modes):
            r_rad = float(sub_re_r[n_i])
            i_rad = float(sub_im_r[n_i])
            cum_re_iv[n_i] = (
                cum_re_iv[n_i] + iv.mpf(float(sub_re_m[n_i])) + iv.mpf([-r_rad, r_rad]) + err_osc_iv
            )
            cum_im_iv[n_i] = (
                cum_im_iv[n_i] + iv.mpf(float(sub_im_m[n_i])) + iv.mpf([-i_rad, i_rad]) + err_osc_iv
            )
            phi_m1_box.append(iv.mpc(cum_re_iv[n_i] / cb_iv, cum_im_iv[n_i] / cb_iv))
        phi_m1_all.append(phi_m1_box)

    return C_vals_iv, phi_m1_all, phi_tilt_m1_all


def _sieve_iv(data: dict[str, Any], dps: int = 50) -> tuple[float, float, str]:
    """100% rigorous outward-rounded mpmath.iv + Rump ball-arithmetic certifier."""
    k, Aq, dq, Lq, size, modes, tiltq, epsq, hq, R, B, inner, H = _parse_witness_grid(data)
    old_iv_dps = iv.dps
    iv.dps = dps
    try:
        A_iv = _iv_frac(Aq)
        d_iv = _iv_frac(dq)
        L_iv = _iv_frac(Lq)
        h_iv = _iv_frac(hq)
        tilt_iv = _iv_frac(tiltq)
        pi_iv = iv.pi

        B_vals_iv = [_iv_frac(b * hq) for b in B]
        C_vals_iv, phi_m1_all, phi_tilt_m1_all = _compute_all_box_transforms_iv(
            A_iv, d_iv, L_iv, tilt_iv, B_vals_iv, modes, dps
        )
        full_C_iv = C_vals_iv[-1]

        # Precompute kernel_n = (1 - exp(-z_n * h)) / (z_n * L) in mpmath.iv
        kernel_iv: list[Any] = []
        for n in range(1, modes + 1):
            z_iv = iv.mpc(0, iv.mpf(2) * pi_iv * iv.mpf(n) / L_iv)
            kernel_iv.append((iv.mpf(1) - iv.exp(-z_iv * h_iv)) / (z_iv * L_iv))

        # Prepare spectrum, slope bounds, and wrap bounds for all boxes
        lam_list: list[Any] = []
        ratio_list: list[Any] = []
        first_all: list[list[Any]] = []
        second_all: list[list[Any]] = []
        error_j_list: list[Any] = []
        error_k_list: list[Any] = []
        slope_list: list[Any] = []
        wrap_list: list[Any] = []

        for bi, b_iv in enumerate(B_vals_iv):
            cb_iv = C_vals_iv[bi]
            if bi == len(B) - 1:
                ratio_iv = iv.mpf(1)
            else:
                tail_c = _iv_C_diff(A_iv, d_iv, b_iv, B_vals_iv[-1])
                ratio_iv = iv.mpf(1) - tail_c / full_C_iv

            lam_iv = ratio_iv ** (k - 1)
            phi_m1_box = phi_m1_all[bi]

            first_iv: list[Any] = []
            second_iv: list[Any] = []
            slope_sum_iv = iv.mpf(0)
            for n_i in range(modes):
                phi_iv = iv.mpc(1, 0) + phi_m1_box[n_i]
                pr_iv = phi_iv * ratio_iv
                pow_iv = pr_iv ** (k - 1)
                f_iv = pow_iv * kernel_iv[n_i]
                s_iv = f_iv * pr_iv
                first_iv.append(f_iv)
                second_iv.append(s_iv)
                slope_sum_iv = slope_sum_iv + iv.mpf(n_i + 1) * abs(pow_iv)

            tail_j_iv, slope_tail_iv = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k - 1, modes)
            tail_k_iv, _ = _iv_tails(A_iv, d_iv, L_iv, b_iv, cb_iv, k, modes)
            error_j_iv = iv.mpf(2) * lam_iv * tail_j_iv / pi_iv
            error_k_iv = iv.mpf(2) * lam_iv * ratio_iv * tail_k_iv / pi_iv
            slope_iv = (iv.mpf(4) * pi_iv / (L_iv * L_iv)) * (
                slope_sum_iv + lam_iv * slope_tail_iv
            )
            phi_tilt_iv = iv.mpf(1) + phi_tilt_m1_all[bi]
            wrap_iv = ((ratio_iv * phi_tilt_iv) ** (k - 1)) * iv.exp(-tilt_iv * L_iv)

            lam_list.append(lam_iv)
            ratio_list.append(ratio_iv)
            first_all.append(first_iv)
            second_all.append(second_iv)
            error_j_list.append(error_j_iv)
            error_k_list.append(error_k_iv)
            slope_list.append(iv.mpf(slope_iv.b))
            wrap_list.append(iv.mpf(wrap_iv.b))

        dft_boxes = _iv_dft_cells_batched(
            lam_list, ratio_list, first_all, second_all, size, R[-1], error_j_list, error_k_list
        )
        full = [
            (dft_boxes[bi][0], dft_boxes[bi][1], slope_list[bi], wrap_list[bi])
            for bi in range(len(B))
        ]

        # Compute primitive cell averages and variations in mpmath.iv
        avg_lo: list[int] = []
        avg_hi: list[int] = []
        deltas: list[int] = []
        ends: list[Any] = [iv.mpf(0)]
        last = iv.mpf(0)
        inv_A = iv.mpf(1) / A_iv
        half = iv.mpf("0.5")
        for j in range(B[-1]):
            x = iv.mpf(j + 1) * h_iv
            lg = iv.log(iv.mpf(1) + A_iv * x)
            U = lg + d_iv * x
            antideriv = (x + inv_A) * lg - x + d_iv * x * x * half
            avg = (antideriv - last) / h_iv
            avg_lo.append(_iv_floor_bound(avg))
            avg_hi.append(_iv_ceil_bound(avg))
            deltas.append(_iv_ceil_bound(U - ends[-1]))
            last = antideriv
            ends.append(U)

        zero = ([0] * R[-1], [0] * R[-1])
        den = 0
        num = iv.mpf(0)
        vl = [0] * inner
        vh = [0] * inner
        osc = [0] * inner
        unit_iv = iv.mpf(UNIT)
        unit2_iv = unit_iv * unit_iv
        unit3_iv = unit2_iv * unit_iv

        for m in reversed(range(len(B))):
            mj, mi, slope, wrap = full[m]
            pj, pi, prev_slope, _ = full[m - 1] if m else (zero, zero, iv.mpf(0), iv.mpf(0))
            boundary = 0
            for height, r in zip(H[m], R):
                den += height * height * (sum(mi[1][boundary:r]) - sum(pi[0][boundary:r]))
                boundary = r
            row = [v - (H[m + 1][a] if m + 1 < len(B) else 0) for a, v in enumerate(H[m])]
            b = B[m]
            flatlo = _iv_floor_bound(ends[b])
            flathi = _iv_ceil_bound(ends[b])
            for a, r in enumerate(R):
                c = row[a] - (row[a + 1] if a + 1 < len(R) else 0)
                if c == 0:
                    continue
                lo, hi = (avg_lo, avg_hi) if c > 0 else (avg_hi, avg_lo)
                fl, fh = (flatlo, flathi) if c > 0 else (flathi, flatlo)
                for i in range(min(inner, max(0, r - b))):
                    vl[i] += c * fl
                    vh[i] += c * fh
                for i in range(max(0, r - b), min(inner, r)):
                    j = r - i - 1
                    vl[i] += c * lo[j]
                    vh[i] += c * hi[j]
                    osc[i] += abs(c) * deltas[j]
            main = sum(max(0, y - z) * (max(0, v) ** 2) for y, z, v in zip(mj[0], pj[1], vl))
            cov = sum(max(0, v) * o for v, o in zip(vh, osc))
            cap_h = max(max(rw) for rw in H[m:])
            cap = iv.mpf(cap_h) * ends[-1]
            num = num + (
                iv.mpf(main) / unit3_iv
                - (slope + prev_slope) * h_iv * h_iv * iv.mpf(cov) / (iv.mpf(2) * unit2_iv)
                - wrap * cap * cap
            )

        if den <= 0:
            raise ArithmeticError("Invalid denominator")
        q = iv.mpf(k) * num / (A_iv * A_iv * full_C_iv * (iv.mpf(den) / unit_iv))
        lo_str = mpmath.nstr(mpmath.mpf(q._mpi_[0]), 18)
        return float(q.a), float(q.b), lo_str
    finally:
        iv.dps = old_iv_dps


# ---------------------------------------------------------------------------
# Public Certification Entrypoints
# ---------------------------------------------------------------------------


def certify_enlarged_simplex(
    witness: EnlargedSimplexWitness | dict[str, Any],
    *,
    threshold: float | None = None,
    backend: str = "auto",
    dps: int = 50,
    compute_diameter: bool = False,
    use_prime_window_scan: bool = False,
    prime_window_max_windows: int = 500,
) -> EnlargedSimplexCertResult:
    """Rigorously certify a 2D enlarged-simplex witness above `threshold`.

    Args:
        witness: `EnlargedSimplexWitness` or witness dict (compatible with
            `results/classical-bv-30634/witness.json`).
        threshold: Required strict lower bound on M_{k,eps} (e.g. 8, 12, 16, 20).
            Defaults to `witness.threshold` if `EnlargedSimplexWitness`, else 8.0.
        backend: `"auto"`, `"flint"`, or `"iv"`.
        dps: Decimal digits of precision for `mpmath.iv` (or equivalent bits for FLINT).
        compute_diameter: If True, compute rigorous admissible tuple diameter upper bound.
        use_prime_window_scan: If True (and `compute_diameter=True`), scan consecutive
            primes > k via `scan_prime_window_tuple`; otherwise use Rosser-Schoenfeld bound.
    """
    t0 = time.perf_counter()
    if isinstance(witness, EnlargedSimplexWitness):
        data = witness.to_dict()
        label = witness.label or f"H_{witness.m - 1}"
        m_val = witness.m
        eff_thr = float(threshold) if threshold is not None else float(witness.threshold)
        preset_diam = witness.diameter
    else:
        data = dict(witness)
        m_val = int(data.get("m", 3))
        label = str(data.get("label", f"H_{m_val - 1}"))
        eff_thr = float(threshold) if threshold is not None else float(data.get("threshold", 8.0))
        preset_diam = int(data["diameter"]) if "diameter" in data else None

    if backend == "auto":
        eff_backend = "flint" if HAS_FLINT else "iv"
    elif backend in ("flint", "iv"):
        eff_backend = backend
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    if eff_backend == "flint":
        lo, hi, lo_str = _sieve_flint(data, dps=dps)
    else:
        lo, hi, lo_str = _sieve_iv(data, dps=dps)

    certified = math.isfinite(lo) and (lo > eff_thr)
    k = int(data["k"])

    diam_bound = preset_diam
    diam_method = "preset_witness" if preset_diam is not None else ""
    if compute_diameter:
        if use_prime_window_scan:
            d_scan, _, p_first, p_last = scan_prime_window_tuple(
                k, max_windows=prime_window_max_windows
            )
            diam_bound = int(d_scan)
            diam_method = (
                f"prime_window[{p_first:,}..{p_last:,}] ({k:,} consecutive primes > {k:,})"
            )
        else:
            diam_bound = int(rosser_schoenfeld_prime_window_bound(k))
            diam_method = (
                f"rosser_schoenfeld_prime_window_bound (all {k:,} consecutive primes > {k:,})"
            )

    return EnlargedSimplexCertResult(
        label=label,
        m=m_val,
        threshold=eff_thr,
        k=k,
        quotient_lower=lo,
        quotient_upper=hi,
        quotient_lower_str=lo_str,
        certified=certified,
        backend=eff_backend,
        dps=dps,
        elapsed_seconds=time.perf_counter() - t0,
        diameter_upper_bound=diam_bound,
        diameter_method=diam_method,
        n_boxes=len(data["boxes"]),
        n_radii=len(data["radii"]),
        modes=int(data["modes"]),
        fft_size=int(data["fft_size"]),
        epsilon=str(data["epsilon"]),
    )


def verify_tuple_diameter_exact(offsets: Sequence[int], k: int) -> int:
    """Exact deterministic admissibility check for a k-tuple (matching certificate.py)."""
    arr = list(offsets)
    if len(arr) != k or sorted(set(arr)) != arr:
        raise ValueError("Offsets must be distinct and sorted")
    primes = bytearray([1]) * (k + 1)
    for p in range(2, math.isqrt(k) + 1):
        if primes[p]:
            primes[p * p :: p] = bytes(len(primes[p * p :: p]))
    for p in range(2, k + 1):
        if primes[p] and len({h % p for h in arr}) == p:
            raise ValueError(f"All residues occupied modulo {p}")
    return arr[-1] - arr[0]


# ---------------------------------------------------------------------------
# Fast Cancellation-Free Float64 Explorer & Witness Builder
# ---------------------------------------------------------------------------


def evaluate_boxes_s_float64(
    k: int,
    A: float,
    boxes: Sequence[float],
    eps: float,
    radii: Sequence[float],
    *,
    offset: float = 3.0,
    period: float = 8.0,
    fft_size: int = 8192,
    modes: int = 256,
    active_tol: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Cancellation-free float64 2D enlarged-simplex evaluator in s = log(1 + A*t).

    Works cleanly from k = 50 up to k = 10^10 without precision loss.
    Returns (quotient, normalized_heights_2d) where heights has shape (len(boxes), len(radii)).
    """
    b_arr = np.asarray(boxes, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    bcount, rcount = len(b_arr), len(r_arr)
    nfft = int(fft_size)
    dx = period / nfft
    a = offset / A

    s_breaks = np.r_[0.0, np.log1p(A * b_arr)]
    x_gl, w_gl = np.polynomial.legendre.leggauss(16)
    omega = 2.0 * np.pi * np.arange(1, modes + 1) / period

    dC = np.zeros(bcount, dtype=np.float64)
    dI_m1 = np.zeros((bcount, modes), dtype=np.complex128)
    for bi in range(bcount):
        s0, s1 = s_breaks[bi], s_breaks[bi + 1]
        dt = b_arr[bi] - (b_arr[bi - 1] if bi > 0 else 0.0)
        n_pan = max(8, int(math.ceil((s1 - s0) * 4.0)), int(math.ceil(dt * modes * 8.0 / period)))
        edges = np.linspace(s0, s1, n_pan + 1)
        s_nodes = (
            0.5 * (edges[:-1, None] + edges[1:, None])
            + 0.5 * (edges[1:, None] - edges[:-1, None]) * x_gl
        ).ravel()
        s_wts = (0.5 * (edges[1:, None] - edges[:-1, None]) * w_gl).ravel()
        es = np.exp(s_nodes)
        t_nodes = np.expm1(s_nodes) / A
        base = (np.exp(-s_nodes) + 2.0 * a + a * a * es) * s_wts / A
        dC[bi] = float(np.sum(base))
        wt = omega[:, None] * t_nodes[None, :]
        dI_m1[bi] = (-2.0 * np.sin(0.5 * wt) ** 2 + 1j * np.sin(wt)) @ base

    C_vals = np.cumsum(dC)
    full_C = C_vals[-1]
    tail_C = np.r_[np.cumsum(dC[::-1])[::-1][1:], 0.0]
    I_m1 = np.cumsum(dI_m1, axis=0)
    phi_m1_all = I_m1 / C_vals[:, None]

    length = int(round(r_arr[-1] / dx))
    s_mid = (np.arange(length) + 0.5) * dx
    inside = s_mid < (1.0 - eps)
    U = np.clip(r_arr[:, None] - s_mid[inside], 0.0, None)
    G = np.asarray(
        [(np.log1p(A * np.minimum(U, b)) + offset * np.minimum(U, b)) / A for b in b_arr]
    )
    G = np.asarray([np.diff(v, axis=0, prepend=0.0) for v in G])

    n_idx = np.arange(1, modes + 1)
    z = 2j * np.pi * n_idx / period
    kernel = -np.expm1(-z * dx) / (z * period)

    prev_i = np.zeros(length, dtype=np.float64)
    prev_j = np.zeros(length, dtype=np.float64)
    imass: list[float] = []
    J = np.zeros((bcount * rcount, bcount * rcount), dtype=np.float64)
    r_idx = np.round(r_arr / dx).astype(int)

    for bi in range(bcount):
        log_ratio = math.log1p(-tail_C[bi] / full_C)
        ratio = math.exp(log_ratio)
        pm1 = phi_m1_all[bi]
        re_p, im_p = pm1.real, pm1.imag
        log_phi = 0.5 * np.log1p(2.0 * re_p + re_p * re_p + im_p * im_p) + 1j * np.arctan2(
            im_p, 1.0 + re_p
        )
        log_pr = log_phi + log_ratio
        pk_1 = np.exp((k - 1) * log_pr)
        pk = pk_1 * (1.0 + pm1) * ratio
        lam = math.exp((k - 1) * log_ratio)

        spec_j = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec_k = np.zeros(nfft // 2 + 1, dtype=np.complex128)
        spec_j[0] = lam / nfft
        spec_k[0] = lam * ratio / nfft
        spec_j[1 : modes + 1] = pk_1 * kernel
        spec_k[1 : modes + 1] = pk * kernel
        mj = nfft * np.fft.irfft(np.conj(spec_j), n=nfft)[:length]
        mk = nfft * np.fft.irfft(np.conj(spec_k), n=nfft)[:length]

        dm_k = np.maximum(0.0, mk - prev_i)
        dm_j = np.maximum(0.0, mj - prev_j)
        cdf_k = np.r_[0.0, np.cumsum(dm_k)]
        imass.extend(np.diff(cdf_k[r_idx], prepend=0.0).tolist())

        deriv = G[bi:].copy()
        deriv[1:] -= G[bi:-1]
        deriv = deriv.reshape((-1, int(np.sum(inside))))
        J[bi * rcount :, bi * rcount :] += (deriv * dm_j[inside]) @ deriv.T * (k / full_C)
        prev_i, prev_j = mk, mj

    imass_arr = np.asarray(imass, dtype=np.float64)
    active = imass_arr > np.max(imass_arr) * active_tol
    if not np.any(active):
        return 0.0, np.zeros((bcount, rcount), dtype=np.float64)
    scale = 1.0 / np.sqrt(imass_arr[active])
    _, vec = eigh(
        J[np.ix_(active, active)] * scale[:, None] * scale,
        subset_by_index=(int(np.sum(active)) - 1,) * 2,
    )
    h = np.zeros(len(imass_arr), dtype=np.float64)
    h[active] = vec[:, 0] * scale
    if h.sum() < 0:
        h = -h
    h = np.maximum(0.0, h)
    max_h = float(np.max(h))
    if max_h <= 0.0:
        return 0.0, np.zeros((bcount, rcount), dtype=np.float64)
    q = float((h @ J @ h) / (imass_arr @ (h * h)))
    return q, (h / max_h).reshape((bcount, rcount))


def build_witness_for_k(
    k: int,
    *,
    A: int | None = None,
    offset: int = 3,
    period: int = 8,
    fft_size: int = 16384,
    modes: int = 256,
    tilt: str = "6",
    eps_num: int = 1,
    eps_den: int = 256,
    b_min: float = 0.02,
    b_max: float = 0.45,
    n_boxes: int = 10,
    r_min: float = 0.62,
    n_radii_inner: int = 24,
    n_radii_outer: int = 6,
    height_scale: int = 1_000_000,
    label: str = "",
    m: int = 3,
    threshold: float = 8.0,
) -> tuple[float, EnlargedSimplexWitness]:
    """Construct a grid-aligned exact-rational 2D enlarged-simplex witness for dimension k."""
    if A is None:
        A = int(round(k * math.log(k)))
    hq = Fraction(period, fft_size)
    grid_den = hq.denominator // math.gcd(hq.denominator, hq.numerator)
    eps_q = Fraction(eps_num, eps_den)
    if (eps_q / hq).denominator != 1:
        raise ValueError(f"epsilon={eps_q} is not aligned to grid step h={hq}")

    def _snap(vals: np.ndarray) -> list[Fraction]:
        snapped = sorted({Fraction(int(round(float(v) / float(hq))), 1) * hq for v in vals})
        return [x for x in snapped if x > 0]

    boxes_q = _snap(np.geomspace(b_min, b_max, n_boxes))
    eps_f = float(eps_q)
    r_raw = np.r_[
        np.linspace(r_min, 1.0 - eps_f, n_radii_inner),
        np.linspace(1.0 - eps_f, 1.0 + eps_f, n_radii_outer),
    ]
    radii_q = [x for x in _snap(r_raw) if x <= 1 + eps_q]
    if radii_q[-1] < 1 - eps_q:
        radii_q.append(1 - eps_q)
    # Ensure B[-1] <= R[-1]
    boxes_q = [b for b in boxes_q if b <= radii_q[-1]]

    est, heights_f = evaluate_boxes_s_float64(
        k,
        float(A),
        [float(b) for b in boxes_q],
        eps_f,
        [float(r) for r in radii_q],
        offset=float(offset),
        period=float(period),
        fft_size=fft_size,
        modes=modes,
    )
    heights_int = np.rint(heights_f * height_scale).astype(int).tolist()
    witness = EnlargedSimplexWitness(
        k=k,
        A=A,
        offset=offset,
        period=period,
        fft_size=fft_size,
        modes=modes,
        tilt=tilt,
        epsilon=str(eps_q),
        radii=[str(r) for r in radii_q],
        boxes=[str(b) for b in boxes_q],
        heights=heights_int,
        label=label or f"H_{m - 1}",
        m=m,
        threshold=threshold,
    )
    return est, witness


# ---------------------------------------------------------------------------
# Phase 12 Winning Classical-BV Multi-Prime Witness Specs (H_3, H_4, H_5)
# ---------------------------------------------------------------------------

PHASE9_BASELINES: dict[str, dict[str, int]] = {
    "H_3": {"k": 921_594, "diameter": 14_471_560},
    "H_4": {"k": 52_609_988, "diameter": 1_114_898_332},
    "H_5": {"k": 2_975_397_587, "diameter": 75_546_722_243},
}

PHASE12_H3_SPEC: dict[str, Any] = {
    "label": "H_3",
    "m": 4,
    "threshold": 12.0,
    "k": 198_500,
    "A": 2_421_411,
    "offset": 0,
    "period": 6,
    "fft_size": 24576,
    "modes": 512,
    "tilt": "7",
    "eps_num": 1,
    "eps_den": 1024,
    "b_min": 0.03,
    "b_max": 0.45,
    "n_boxes": 8,
    "r_min": 0.62,
    "n_radii_inner": 20,
    "n_radii_outer": 4,
    "dps": 40,
    "use_prime_window_scan": True,
    "prime_window_max_windows": 2_000,
}

PHASE12_H4_SPEC: dict[str, Any] = {
    "label": "H_4",
    "m": 5,
    "threshold": 16.0,
    "k": 11_150_000,
    "A": 180_930_493,
    "offset": 0,
    "period": 6,
    "fft_size": 24576,
    "modes": 640,
    "tilt": "7",
    "eps_num": 1,
    "eps_den": 2048,
    "b_min": 0.03,
    "b_max": 0.38,
    "n_boxes": 8,
    "r_min": 0.64,
    "n_radii_inner": 20,
    "n_radii_outer": 4,
    "dps": 40,
    "use_prime_window_scan": False,
    "prime_window_max_windows": 500,
}

PHASE12_H5_SPEC: dict[str, Any] = {
    "label": "H_5",
    "m": 6,
    "threshold": 20.0,
    "k": 620_000_000,
    "A": 12_552_042_622,
    "offset": 0,
    "period": 6,
    "fft_size": 24576,
    "modes": 768,
    "tilt": "7",
    "eps_num": 1,
    "eps_den": 4096,
    "b_min": 0.03,
    "b_max": 0.32,
    "n_boxes": 8,
    "r_min": 0.66,
    "n_radii_inner": 20,
    "n_radii_outer": 4,
    "dps": 40,
    "use_prime_window_scan": False,
    "prime_window_max_windows": 500,
}

ALL_PHASE12_SPECS: tuple[dict[str, Any], ...] = (
    PHASE12_H3_SPEC,
    PHASE12_H4_SPEC,
    PHASE12_H5_SPEC,
)


def build_phase12_witness(spec: dict[str, Any]) -> tuple[float, EnlargedSimplexWitness]:
    """Deterministically materialize the exact rational `EnlargedSimplexWitness` for a Phase 12 spec."""
    return build_witness_for_k(
        int(spec["k"]),
        A=int(spec["A"]),
        offset=int(spec["offset"]),
        period=int(spec["period"]),
        fft_size=int(spec["fft_size"]),
        modes=int(spec["modes"]),
        tilt=str(spec["tilt"]),
        eps_num=int(spec["eps_num"]),
        eps_den=int(spec["eps_den"]),
        b_min=float(spec["b_min"]),
        b_max=float(spec["b_max"]),
        n_boxes=int(spec["n_boxes"]),
        r_min=float(spec["r_min"]),
        n_radii_inner=int(spec["n_radii_inner"]),
        n_radii_outer=int(spec["n_radii_outer"]),
        label=str(spec["label"]),
        m=int(spec["m"]),
        threshold=float(spec["threshold"]),
    )


def verify_phase12_spec(
    spec: dict[str, Any],
    *,
    backend: str = "auto",
    dps: int | None = None,
    compute_diameter: bool = True,
) -> EnlargedSimplexCertResult:
    """Build and rigorously certify one Phase 12 multi-prime witness spec."""
    _, witness = build_phase12_witness(spec)
    eff_dps = int(dps if dps is not None else spec.get("dps", 40))
    return certify_enlarged_simplex(
        witness,
        threshold=float(spec["threshold"]),
        backend=backend,
        dps=eff_dps,
        compute_diameter=compute_diameter,
        use_prime_window_scan=bool(spec.get("use_prime_window_scan", False)),
        prime_window_max_windows=int(spec.get("prime_window_max_windows", 500)),
    )


def verify_all_phase12_h3_h4_h5(
    *,
    backend: str = "auto",
    dps: int | None = None,
    compute_diameter: bool = True,
) -> list[EnlargedSimplexCertResult]:
    """Certify all three Phase 12 classical-BV multi-prime gap bounds (H_3, H_4, H_5)."""
    return [
        verify_phase12_spec(spec, backend=backend, dps=dps, compute_diameter=compute_diameter)
        for spec in ALL_PHASE12_SPECS
    ]


def verify_classical_bv_h2_witness(
    witness_path: str | Path = Path("results/classical-bv-30634/witness.json"),
    *,
    backend: str = "auto",
    dps: int = 50,
    verify_tuple: bool = True,
) -> EnlargedSimplexCertResult:
    """Verify the classical-BV H_2 <= 30,634 witness from `results/classical-bv-30634/`."""
    path = Path(witness_path)
    witness = EnlargedSimplexWitness.from_json(path, label="H_2", m=3, threshold=8.0)
    res = certify_enlarged_simplex(witness, threshold=8.0, backend=backend, dps=dps)
    if verify_tuple and witness.tuple_file is not None:
        tpath = path.parent / witness.tuple_file
        offsets = [int(x) for x in tpath.read_text(encoding="utf-8").split()]
        diam = verify_tuple_diameter_exact(offsets, witness.k)
        if witness.diameter is not None and diam != witness.diameter:
            raise ValueError(f"Tuple diameter mismatch: expected {witness.diameter}, got {diam}")
        res.diameter_upper_bound = diam
        res.diameter_method = f"exact_tuple_check({witness.tuple_file}, k={witness.k})"
    return res

