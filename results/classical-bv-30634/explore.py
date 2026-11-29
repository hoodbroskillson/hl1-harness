"""Floating point search over radial step functions multiplying a product sieve."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.linalg import eigh
from functools import lru_cache


@lru_cache(maxsize=8)
def grid(T, modes, L):
    breaks = np.unique(
        np.r_[
            np.expm1(np.linspace(0, 10, 81)) / np.expm1(10) * T,
            np.linspace(0, T, int(T * modes) + 10),
        ]
    )
    x, w = np.polynomial.legendre.leggauss(8)
    t = (breaks[:-1, None] + np.diff(breaks)[:, None] * (1 + x) / 2).ravel()
    weights = (np.diff(breaks)[:, None] * w / 2).ravel()
    z = 2j * np.pi * np.arange(modes + 1) / L
    return t, weights, np.expm1(z[:, None] * t)


def dist(k, A, T, bits=14, modes=96, L=4):
    t, w, e = grid(T, modes, L)
    v = w / (1 + A * t) ** 2
    logphi = np.log1p(e @ (v / v.sum()))
    size = 2**bits
    dx = L / size
    n = np.arange(modes + 1)
    kernel = np.sinc(n / size) * np.exp(1j * np.pi * n / size) / size

    def masses(j):
        return (
            size * np.fft.irfft(kernel * np.exp(j * logphi).conj(), n=size)[: size // 2]
        )

    return dx, masses(k), masses(k - 1)


def radial(k, A, T, eps, radii, bits=14):
    dx, pk, pj = dist(k, A, T, bits)
    s = dx * (0.5 + np.arange(len(pk)))
    r = np.asarray(radii)
    edge = np.r_[0, np.cumsum(pk)]
    cdf = np.interp(r / dx, np.arange(len(edge)), edge)
    I = cdf[np.minimum.outer(np.arange(len(r)), np.arange(len(r)))]
    inside = s < 1 - eps
    G = np.log1p(A * np.clip(r[None, :] - s[inside, None], 0, T))
    J = (G.T * pj[inside]) @ G * (k * (1 + A * T) / (A * A * T))
    vals, vec = eigh(I)
    active = vals > max(vals) * 1e-11
    inv = vec[:, active] / np.sqrt(vals[active])
    v, c = eigh(inv.T @ J @ inv)
    a = inv @ c[:, -1]
    return v[-1], a / max(abs(a))


def radii(eps, n=20):
    return np.linspace(0.52, 1 + eps, n)


if __name__ == "__main__":
    for k in (2300, 3000, 3350, 3500):
        for eps in (0, 0.005, 0.02, 0.05, 0.10, 0.18):
            val = radial(k, 8 * k, 0.48, eps, radii(eps))[0]
            print(k, eps, round(val, 7))
