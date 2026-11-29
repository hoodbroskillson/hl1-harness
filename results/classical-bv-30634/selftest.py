"""An exactly integrable two-box example exercises both signs of the height jumps."""

from flint import arb, ctx
from certificate import sieve, ball

ctx.prec = 128
for first, second in ((3, 1), (1, 3)):
    d = dict(
        k=9,
        A=7,
        offset=2,
        period=4,
        fft_size=4096,
        modes=384,
        tilt="16",
        epsilon="0",
        radii=["1"],
        boxes=["1/32", "1/16"],
        heights=[[first], [second]],
    )

    def constants(b):
        A = arb(7)
        log = (1 + A * b).log()
        return b / (1 + A * b) + (4 * log + 4 * b) / A**2, (log + 2 * b) / A

    c1, g1 = constants(ball("1/32"))
    c2, g2 = constants(ball("1/16"))
    # Every point of either product box lies strictly inside the simplex.
    I = first**2 * c1**9 + second**2 * (c2**9 - c1**9)
    y = first * g1 + second * (g2 - g1)
    J = c1**8 * y * y + (c2**8 - c1**8) * (second * g2) ** 2
    exact = 9 * J / I
    low = sieve(d)
    if not (0 <= exact - low < ball("0.001")):
        raise ArithmeticError(f"Reference {exact}, returned lower endpoint {low}")
    print("Two-box reference passed", first, second)
