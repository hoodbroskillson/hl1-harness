"""Check an enlarged-simplex sieve witness using python-flint==0.8.0."""

import argparse
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path

from flint import acb, arb, ctx, fmpq


UNIT = 1 << 68


def ball(x):
    r = Fraction(x)
    return arb(fmpq(r.numerator, r.denominator))


def floor_bound(x):
    return int((UNIT * x).lower().floor().unique_fmpz())


def ceil_bound(x):
    return -floor_bound(-x)


class BoxLaw:
    def __init__(self, A, offset, T, period):
        self.A, self.d, self.T, self.L = A, offset, T, period
        self.end = (1 + A * T).log()
        self.C = T / (1 + A * T) + (2 * offset * self.end + offset**2 * T) / A**2

    def transform(self, z):
        a = self.d / self.A

        def integrand(s, analytic):
            e = s.exp()
            return ((-s).exp() + 2 * a + a * a * e) * (z / self.A * s.expm1()).exp()

        return acb.integral(
            integrand, 0, self.end, abs_tol=arb(2) ** -85, rel_tol=arb(2) ** -85
        ) / (self.A * self.C)

    def tails(self, j, n):
        # Bound sums of |phi_n|^j / n and n |phi_n|^j above n.
        t0, t1 = arb(0), arb(0)
        pi = arb.pi()
        while True:
            r = self.L * (1 + self.d / self.A) ** 2 / (pi * self.C * n)
            if r < ball("1/2"):
                return t0 + r**j / j, t1 + n * n * r**j / (j - 2)
            a = self.L / (pi * n)
            if not a < self.T:
                raise ValueError("Insufficient modes for this box")
            # The decreasing density is a mixture of uniforms; the integrated
            # sinc envelope is exactly its cumulative probability through a.
            rho = (a / (1 + self.A * a) +
                   (2 * self.d * (1 + self.A * a).log() + self.d**2 * a) / self.A**2) / self.C
            t0 += rho**j
            t1 += 2 * n * n * rho**j
            n *= 2

    def bins(self, k, full_C, modes, size, length, tilt):
        """Periodic cell masses for two consecutive convolution powers."""
        pi = arb.pi()
        freq = [acb(0, 2 * pi * n / self.L) for n in range(1, modes + 1)]
        phi = [self.transform(z) for z in freq]
        kernel = [-(-z * self.L / size).expm1() / (z * self.L) for z in freq]
        ratio = self.C / full_C
        power = [(v * ratio) ** (k - 1) for v in phi]
        lam = ratio ** (k-1)
        tail_j, slope_tail = self.tails(k-1, modes)
        tail_k, _ = self.tails(k, modes)
        error_j = 2*lam*tail_j/pi
        error_k = 2*lam*ratio*tail_k/pi
        slope = (4*pi/self.L**2) * (sum(n*abs(p) for n,p in enumerate(power,1)) + lam*slope_tail)
        # Both periodic masses are real. Encode one in each component of one DFT.
        imag = acb(0,1)
        spectrum = [acb(0)]*size
        spectrum[0] = lam*(1+imag*ratio)/size
        for n,(p,v,f) in enumerate(zip(power,phi,kernel),1):
            first = p*f
            second = first*v*ratio
            spectrum[n] = first + imag*second
            spectrum[-n] = first.conjugate() + imag*second.conjugate()
        cells = acb.dft(spectrum)[:length]
        mass_j = ([floor_bound(c.real-error_j) for c in cells],
                  [ceil_bound(c.real+error_j) for c in cells])
        mass_k = ([floor_bound(c.imag-error_k) for c in cells],
                  [ceil_bound(c.imag+error_k) for c in cells])
        wrap = (ratio * self.transform(tilt).real) ** (k - 1) * (-tilt * self.L).exp()
        return mass_j, mass_k, slope.upper(), wrap.upper()


def primitives(A, d, h, box_index):
    # Scaled primitive U=A*G, its integral, and variation in each grid cell.
    avg_lo, avg_hi, variation, ends = [], [], [], [arb(0)]
    last = arb(0)
    for j in range(box_index):
        x = (j + 1) * h
        log = (1 + A * x).log()
        U = log + d * x
        antiderivative = (x + 1 / A) * log - x + d * x * x / 2
        avg = (antiderivative - last) / h
        avg_lo.append(floor_bound(avg))
        avg_hi.append(ceil_bound(avg))
        variation.append(ceil_bound(U - ends[-1]))
        last = antiderivative
        ends.append(U)
    return avg_lo, avg_hi, variation, ends


def sieve(data):
    k, A, d = data["k"], arb(data["A"]), arb(data["offset"])
    L, size, modes = data["period"], data["fft_size"], data["modes"]
    if not (k > 3 and A > 0 and d >= 0 and L >= 3 and size > 2 * modes and modes > 0):
        raise ValueError("Invalid transform parameters")
    hq = Fraction(L, size)
    eps = Fraction(data["epsilon"])
    if not 0 <= eps < 1:
        raise ValueError("Invalid enlargement")

    def indices(values):
        vals = [Fraction(v) / hq for v in values]
        if not all(v.denominator == 1 and v > 0 for v in vals):
            raise ValueError("Misaligned grid")
        return list(map(int, vals))

    R = indices(data["radii"])
    B = indices(data["boxes"])
    inner = indices([1 - eps])[0]
    if (
        sorted(set(R)) != R
        or sorted(set(B)) != B
        or R[-1] * hq > 1 + eps
        or B[-1] > R[-1]
        or inner > R[-1]
        or R[-1] >= size
    ):
        raise ValueError("Invalid support")
    H = data["heights"]
    if len(H) != len(B) or any(
        len(row) != len(R) or any(type(x) != int or x < 0 for x in row) for row in H
    ):
        raise ValueError("Invalid heights")
    h = ball(hq)
    laws = [BoxLaw(A, d, b * h, arb(L)) for b in B]
    C = laws[-1].C
    full = []
    for b, law in zip(B, laws):
        full.append(law.bins(k, C, modes, size, R[-1], ball(data["tilt"])))
    zero = ([0] * R[-1], [0] * R[-1])
    avg_lo, avg_hi, deltas, ends = primitives(A, d, h, B[-1])
    den = 0
    num = arb(0)
    vl, vh, osc = [0] * inner, [0] * inner, [0] * inner
    for m in reversed(range(len(B))):
        mj, mi, slope, wrap = full[m]
        pj, pi, prev_slope, _ = full[m - 1] if m else (zero, zero, arb(0), 0)
        boundary = 0
        for height, r in zip(H[m], R):
            den += height**2 * (sum(mi[1][boundary:r]) - sum(pi[0][boundary:r]))
            boundary = r
        # Mixed differences recover coefficients of nested rectangle indicators.
        row = [v - (H[m + 1][a] if m + 1 < len(B) else 0) for a, v in enumerate(H[m])]
        b = B[m]
        flatlo = floor_bound(ends[b])
        flathi = ceil_bound(ends[b])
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
            arb(main) / UNIT**3
            - (slope + prev_slope) * h * h * cov / (2 * UNIT**2)
            - wrap * cap**2
        )
    if den <= 0:
        raise ArithmeticError("Invalid denominator")
    return k * num / (A * A * C * (arb(den) / UNIT))


def tuple_diameter(path, k):
    offsets = list(map(int, path.read_text().split()))
    if len(offsets) != k or sorted(set(offsets)) != offsets:
        raise ValueError("Offsets must be distinct and sorted")
    primes = bytearray([1]) * (k + 1)
    for p in range(2, isqrt(k) + 1):
        if primes[p]:
            primes[p * p :: p] = bytes(len(primes[p * p :: p]))
    for p in range(2, k + 1):
        if primes[p] and len({h % p for h in offsets}) == p:
            raise ValueError(f"All residues occupied modulo {p}")
    return offsets[-1] - offsets[0]


def verify(path):
    ctx.prec = 128
    data = json.loads(path.read_text())
    if not ball(data["tilt"]) > 0:
        raise ValueError("Positive tilt required for the wrap bound")
    low = sieve(data)
    print(f"k={data['k']}, rigorous quotient lower bound:", low.lower(), flush=True)
    if not low.is_finite() or not low > 8:
        raise ArithmeticError("Threshold 8 not established")
    D = tuple_diameter(path.parent / data["tuple"], data["k"])
    if D != data["diameter"]:
        raise ValueError("Diameter mismatch")
    print("Verified H_2 <=", D)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "witness",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("witness.json"),
    )
    verify(parser.parse_args().witness)
