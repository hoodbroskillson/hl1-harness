"""Search trial functions constant on cells in (sum of coordinates, maximum)."""

from shape import np, grid, eigh, panels


def evaluate_boxes(k, A, boxes, eps, radii, bits=14, offset=0):
    L = 4
    nfft = 2**bits
    dx = L / nfft
    tilt = 5.0
    r = np.asarray(radii)
    boxes = np.asarray(boxes)
    bcount, rcount = len(boxes), len(r)
    T = boxes[-1]
    edges = np.unique(np.clip(np.r_[0, r, 1 - eps], 0, max(r)))
    s, qw = panels(tuple(edges))

    # Normalize consistently across max-coordinate categories.
    def spectrum(T):
        t, w, e = grid(float(T), 96, L)
        weights = w * np.exp(-tilt * t) * (1 / (1 + A * t) + offset / A) ** 2
        return weights.sum(), np.log1p(e @ (weights / weights.sum()))

    norm = spectrum(T)[0]
    s_index = np.searchsorted(s, r)
    inside = s < 1 - eps
    U = np.clip(r[:, None] - s[inside], 0, None)
    # Coordinate primitives for each cumulative box and radial cutoff.
    G = [
        (np.log1p(A * np.minimum(U, t)) + offset * np.minimum(U, t)) / A for t in boxes
    ]
    G = np.asarray([np.diff(v, axis=0, prepend=0) for v in G])
    previous_i = np.zeros(len(s))
    previous_j = previous_i.copy()
    imass = []
    J = np.zeros((bcount * rcount,) * 2)
    for b, box in enumerate(boxes):
        c, lp = spectrum(box)

        def masses(j):
            curve = nfft / L * np.fft.irfft(np.exp(j * lp).conj(), n=nfft)
            return (
                np.interp(s / dx, np.arange(nfft), curve)
                * np.exp(tilt * (s - 1))
                * qw
                * (c / norm) ** j
            )

        fi, fj = masses(k), masses(k - 1)
        imass.extend(np.diff(np.r_[0, np.cumsum(fi - previous_i)][s_index], prepend=0))
        # In disjoint max categories, only t in the box or a larger category contributes.
        deriv = G[b:].copy()
        deriv[1:] -= G[b:-1]
        deriv = deriv.reshape((-1, len(U.T)))
        J[b * rcount :, b * rcount :] += (
            (deriv * (fj - previous_j)[inside]) @ deriv.T * (k / norm)
        )
        previous_i, previous_j = fi, fj
    imass = np.array(imass)
    active = imass > max(imass) * 1e-8
    scale = 1 / np.sqrt(imass[active])
    val, c = eigh(
        J[np.ix_(active, active)] * scale[:, None] * scale,
        subset_by_index=(sum(active) - 1,) * 2,
    )
    height = np.zeros(len(imass))
    height[active] = c[:, 0] * scale
    if height.sum() < 0:
        height = -height
    height = np.maximum(0, height)
    quotient = (height @ J @ height) / (imass @ (height * height))
    return quotient, height.reshape((bcount, rcount)) / max(height)


if __name__ == "__main__":
    for k in (2300, 3200, 3300, 3400):
        for eps in (0, 1 / 256, 1 / 64, 0.0625, 0.125):
            r = np.unique(
                np.round(
                    np.r_[
                        np.linspace(0.61, 1 - eps, 18),
                        (1 - eps) + np.linspace(0, 2 * eps, 8),
                    ]
                    * 8192
                )
                / 8192
            )
            v, h = evaluate_boxes(
                k, 8 * k, [0.04, 0.07, 0.11, 0.16, 0.22, 0.32, 0.5], eps, r
            )
            print(k, eps, v, flush=True)
