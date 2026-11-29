"""Discover a trial at a chosen dimension. Verification uses only the resulting JSON."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from boxes import evaluate_boxes, np


def trial(k, path):
    eps = 72 / 16384
    boxes = np.unique(np.round(np.geomspace(0.02, 0.57, 24) * 16384) / 16384)
    r = np.unique(
        np.round(
            np.r_[
                np.linspace(0.58, 0.96, 108),
                np.linspace(0.962, 1 - eps, 22),
                np.linspace(1 - eps, 1 + eps, 17),
            ]
            * 16384
        )
        / 16384
    )
    A = round(8.1 * k)
    val, heights = evaluate_boxes(k, A, boxes, eps, r, bits=16, offset=3)
    print("Exploratory quotient", val, flush=True)
    data = dict(
        k=k,
        A=A,
        offset=3,
        period=8,
        fft_size=524288,
        modes=1024,
        tilt="6",
        epsilon=str(Fraction(eps)),
        radii=[str(Fraction(x)) for x in r],
        boxes=[str(Fraction(x)) for x in boxes],
        heights=np.rint(heights * 1000000).astype(int).tolist(),
    )
    if k == 3409:
        data.update(diameter=30634, tuple="tuple-3409.txt")
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trial(args.k, args.output)
