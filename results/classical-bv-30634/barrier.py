"""Numerical endpoints for the standard-simplex obstruction, using cited H(j) inputs."""

from flint import arb, ctx

ctx.prec = 128


def cap(k):
    return arb(k) * arb(k).log() / (k - 1)


if __name__ == "__main__":
    assert cap(2972) < 8 and cap(2973) > 8
    # Exact small-tuple diameters (Engelsma's optimality table).
    chain = [(341, 2322)] * 6 + [(342, 2328)] * 2 + [(251, 1644)]
    assert sum(k - 1 for k, _ in chain) == 2972
    print("Standard-simplex cap at 2972:", cap(2972))
    print("Minimum standard-simplex full span:", sum(d for _, d in chain))
    print("Minimum necessary enlargement at dimension 2305:", 8 / cap(2305) - 1)
