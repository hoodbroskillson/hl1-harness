"""Local residue search initialized with the catalogued admissible tuple."""

import numpy as np
from pathlib import Path
from sympy import primerange


def search(source, attempts=80):
    h = np.loadtxt(source, dtype=int)
    rng = np.random.default_rng(30646)
    primes = list(primerange(2, len(h) + 1))
    best = h
    for attempt in range(attempts):
        d = int(best[-1]) - 2
        shift = rng.integers(0, h[-1] - d + 1)
        points = np.arange(shift, shift + d + 1)
        core = h[(h >= points[0]) & (h <= points[-1])]
        hit = np.zeros(len(points), np.int16)
        residues = []
        for p in primes:
            empty = np.flatnonzero(np.bincount(core % p, minlength=p) == 0)
            elig = points[hit == 0]
            cost = np.bincount(elig % p, minlength=p)[empty]
            r = rng.choice(empty[cost == cost.min()])
            hit[(r - shift) % p :: p] += 1
            residues.append(r)
        indices = np.arange(len(primes))
        for sweep in range(6):
            rng.shuffle(indices)
            for idx in indices:
                p = primes[idx]
                old = residues[idx]
                hit[(old - shift) % p :: p] -= 1
                eligible = points[hit == 0]
                costs = np.bincount(eligible % p, minlength=p)
                budget = costs.min()
                if sweep == 1 and 50 < p < 250 and rng.random() < 0.14:
                    budget += 1
                options = np.flatnonzero(costs <= budget)
                r = rng.choice(options)
                hit[(r - shift) % p :: p] += 1
                residues[idx] = r
            allowed = points[hit == 0]
            if len(allowed) >= len(h):
                widths = allowed[len(h) - 1 :] - allowed[: len(allowed) - len(h) + 1]
                pos = np.argmin(widths)
                best = allowed[pos : pos + len(h)] - allowed[pos]
                print("improved diameter", best[-1], flush=True)
                h = best
                break
    return best


if __name__ == "__main__":
    path = Path(__file__).with_name("tuple-3409.txt")
    best = search(path)
    print("Best diameter", best[-1])
    if best[-1] < int(np.loadtxt(path, dtype=int)[-1]):
        np.savetxt(path.with_name("improved-tuple.txt"), best, fmt="%d")
