"""Radial trial weights with a polynomial modifier in log(1+At)."""

from explore import np, grid, eigh
from scipy.optimize import minimize
from math import comb
from functools import lru_cache


def polynomial(shape):
    # Convert the Bernstein coefficients to the ordinary power basis.
    c = np.zeros(len(shape))
    d = len(c) - 1
    for j, v in enumerate(shape):
        for i in range(d - j + 1):
            c[i + j] += v * comb(d, j) * comb(d - j, i) * (-1) ** i
    return c


@lru_cache(maxsize=64)
def panels(edges):
    # Log-refined quadrature below each jump of the radial multiplier.
    a, b = np.array(edges[:-1])[:, None], np.array(edges[1:])[:, None]
    x, w = np.polynomial.legendre.leggauss(6)
    inner = np.unique(np.r_[0.0, np.geomspace(0.0001, 1, 9)])
    ends = np.unique(np.r_[edges, (b - (b - a) * inner).clip(0, None).ravel()])
    s = (ends[:-1, None] + np.diff(ends)[:, None] * (1 + x) / 2).ravel()
    return s, (np.diff(ends)[:, None] * w / 2).ravel()


def evaluate(k, A, T, shape, eps, radii, bits=14):
    L = 4
    nfft = 2**bits
    tilt = 5.0
    dx = L / nfft
    t, w, e = grid(T, 96, L)
    R = np.log1p(A * T)
    c = polynomial(shape)
    g = np.polynomial.polynomial.polyval(np.log1p(A * t) / R, c) / (1 + A * t)
    weights = w * g * g * np.exp(-tilt * t)
    norm = weights.sum()
    lp = np.log1p(e @ (weights / norm))
    n = np.arange(len(lp))
    kernel = np.sinc(n / nfft) * np.exp(1j * np.pi * n / nfft) / nfft
    s, qw = panels(
        tuple(np.unique(np.clip(np.r_[0.0, radii, 1 - eps, radii - T], 0, max(radii))))
    )

    def masses(j):
        curve = nfft / L * np.fft.irfft(np.exp(j * lp).conj(), n=nfft)
        return np.interp(s / dx, np.arange(nfft), curve) * np.exp(tilt * (s - 1)) * qw

    pk, pj = masses(k), masses(k - 1)
    cdf = np.r_[0, np.cumsum(pk)][np.searchsorted(s, radii)]
    if cdf[-1] < 1e-7:
        return 0, None
    I = cdf[np.minimum.outer(np.arange(len(cdf)), np.arange(len(cdf)))]
    inside = s < 1 - eps
    u = np.log1p(A * np.clip(radii[:, None] - s[inside], 0, T)) / R
    primitive = np.r_[0, c / np.arange(1, len(c) + 1)]
    G = np.polynomial.polynomial.polyval(u, primitive) * R / A
    J = (G * pj[inside]) @ G.T * (k / norm)
    # In the disjoint shell basis I is diagonal.
    J = np.diff(np.diff(J, axis=0, prepend=0), axis=1, prepend=0)
    mass = np.diff(cdf, prepend=0)
    use = mass > cdf[-1] * 1e-10
    scale = 1 / np.sqrt(mass[use])
    gram = J[np.ix_(use, use)] * scale[:, None] * scale[None, :]
    ev, U = eigh(gram, subset_by_index=(sum(use) - 1, sum(use) - 1))
    heights = np.zeros(len(mass))
    heights[use] = U[:, 0] * scale
    if heights[-1] < 0:
        heights = -heights
    heights = np.maximum(0, heights)
    return ev[0], heights / max(heights)


def optimize(k, T=0.5, bits=13, eps=0, base=None):
    r = np.linspace(0.625, 1 + eps, 25)

    def score(x):
        A = 8 * k * np.exp(x[0])
        shape = np.r_[1, np.exp(x[1:])]
        return evaluate(k, A, T, shape, eps, r, bits)[0]

    start = np.zeros(4) if base is None else base
    opt = minimize(
        lambda x: -score(x),
        start,
        method="Nelder-Mead",
        options={
            "maxiter": 250,
            "initial_simplex": np.vstack([start, start + 0.12 * np.eye(4)]),
        },
        bounds=[(-1.1, 1.1)] + [(-2.5, 2.5)] * 3,
    )
    return -opt.fun, opt.x


if __name__ == "__main__":
    for k in (2300, 3400):
        for eps in (0, 1 / 128, 0.0625):
            v, x = optimize(k, eps=eps)
            print(k, eps, v, x, flush=True)
