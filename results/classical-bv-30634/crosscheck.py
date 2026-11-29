"""Floating-point check by nonperiodic convolution of positive lattice laws."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve


def estimate(data, bits, tilt=12):
    k, A, d = data["k"], data["A"], data["offset"]
    B = np.array([float(Fraction(v)) for v in data["boxes"]])
    R = np.array([float(Fraction(v)) for v in data["radii"]])
    H = np.asarray(data["heights"], dtype=float) / 1e6
    limit = 1 - float(Fraction(data["epsilon"]))
    h = 2.0**-bits
    s = np.arange(round(R[-1] / h) + 1) * h

    def mul(x, y):
        return fftconvolve(x, y)[: len(s)]

    # Exponential tilting and a separate law for each new band reduce cancellation.
    start = np.arange(round(B[-1] / h)) * h
    nodes, w = np.polynomial.legendre.leggauss(4)
    f = (1 + nodes) / 2
    t = start[:, None] + h * f
    prob = (1 / (1 + A * t) + d / A) ** 2 * np.exp(-tilt * t) * (h * w / 2)
    full_norm = prob.sum()
    left = prob @ (1 - f) / full_norm
    right = prob @ f / full_norm
    restore = np.exp(tilt * (s - 1))
    I = J = 0.0
    for m, T in enumerate(B):
        stop = round(T / h)
        old = round(B[m - 1] / h) if m else 0
        one = np.r_[left[:stop], 0.0] + np.r_[0.0, right[:stop]]
        small = np.zeros_like(one)
        small[:old] += left[:old]
        small[1 : old + 1] += right[:old]
        band = np.zeros_like(one)
        band[old:stop] += left[old:stop]
        band[old + 1 :] += right[old:stop]
        # Power the pair (all small, at least one coordinate in the new band).
        base, marked = small, band
        law, hit = np.ones(1), np.zeros(1)
        j = k - 1
        while j:
            if j % 2:
                hit = mul(hit, base + marked) + mul(law, marked)
                law = mul(law, base)
            j //= 2
            if j:
                marked = mul(marked, 2 * base + marked)
                base = mul(base, base)
        pj = hit * restore
        pi = (mul(hit, one) + mul(law, band)) * restore
        # Half-mass treatment of CDF endpoints for lattice approximations.
        cumulative = np.cumsum(pi) - pi / 2
        I += np.diff(cumulative[np.rint(R / h).astype(int)], prepend=0) @ (H[m] ** 2)
        v = np.zeros(round(limit / h) + 1)
        for b in range(m, len(B)):
            row = H[b] - (H[b + 1] if b + 1 < len(B) else 0)
            coef = row - np.r_[row[1:], 0]
            for c, r in zip(coef, R):
                u = np.clip(r - s[: len(v)], 0, B[b])
                v += c * (np.log1p(A * u) + d * u) / A
        weighted = pj[: len(v)] * v * v
        J += weighted.sum() - weighted[-1] / 2
    return k * J / (full_norm * I)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "witness",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("witness.json"),
    )
    parser.add_argument("--bits", type=int, default=15)
    args = parser.parse_args()
    print(
        f"Nonperiodic mesh 2^-{args.bits} quotient: {estimate(json.loads(args.witness.read_text()), args.bits):.10f}"
    )
