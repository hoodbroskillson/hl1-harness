# Phase 17 Track 26: Outward-Rounded `mpmath.iv` Brun's Constant & Twin-Prime Upper-Bound Sieve Report

- **Interval Arithmetic Backend:** `mpmath.iv` at `50` decimal digits (outward-rounded).
- **Certified Twin Prime Constant $C_2$:** `[0.66016181584686957392781211001455578, 0.66016181584686957392781211001455578]` (`39` certified digits, width `5.18962e-39`).
- **Certified $2 C_2$:** `[1.3203236316937391478556242200291116, 1.3203236316937391478556242200291116]`.
- **Empirical Twin-Prime Horizon:** $x = 500,000$ (`pi_2(x) = 4,565`, last pair `(499691, 499693)`).

---

## 1. Twin Prime Constant $C_2 = \prod_{p \ge 3} (1 - 1/(p-1)^2)$ Certification

| Method | Cutoff / Parameters | Lower Bound | Upper Bound | Tail / Width |
|:---|:---|:---|:---|:---|
| Elementary Euler Product + Odd-Telescoping Tail | $P = 50,000$ | `0.660156336482992` | `0.6601629382114` | tail $\le 1.00002e-5$ |
| Wrench (1961) Prime-Zeta Acceleration | $P = 100,\; M = 24,\; D = 14$ | `0.66016181584686957392781211001455578` | `0.66016181584686957392781211001455578` | width `5.18962e-39` (`39` digits) |

- **Cross-check (`Wrench` interval strictly inside `Elementary` interval):** `True`.

---

## 2. Twin-Prime Upper-Bound Sieve Constants ($\pi_2(x) \le (C_{\mathrm{twin}} + o(1)) \cdot 2 C_2 \frac{x}{(\log x)^2}$)

| Milestone | Year | Dim | Effective $\theta$ | $C_{\mathrm{twin}}$ | $C_{\mathrm{twin}} \cdot 2 C_2$ (upper) | Saving vs Selberg (`8`) | Unconditional? |
|:---|---:|---:|:---|---:|---:|---:|:---:|
| `Selberg 2D Lambda^2 Sieve` | 1947 | 2 | `1 (2D on n(n+2))` | **`8.0`** | `10.5625890535` | `0.0` | YES |
| `Bombieri-Davenport (1D + BV)` | 1966 | 1 | `1/2 (BV)` | **`4.0`** | `5.28129452677` | `4.0` | YES |
| `Chen Switching` | 1978 | 1 | `1/2 (BV + switch)` | **`3.917`** | `5.17170766534` | `4.083` | YES |
| `Fouvry-Iwaniec Bilinear Dispersion` | 1983 | 1 | `> 1/2 (well-factorable)` | **`3.418`** | `4.51286617313` | `4.582` | YES |
| `Wu (2004) Sharpened Dispersion + Switching` | 2004 | 1 | `> 1/2 (BFI + refined switch)` | **`3.3996`** | `4.48857221831` | `4.6004` | YES |
| `Elliott-Halberstam 1D Parity Ceiling` | 1968 | 1 | `1 (EH conditional)` | **`2.0`** | `2.64064726339` | `6.0` | NO |
| `Hardy-Littlewood Conjecture (Truth)` | 1923 | 0 | `N/A (conjecture)` | **`1.0`** | `1.32032363169` | `7.0` | NO |

- **Strict monotone hierarchy certified in `mpmath.iv`:** `8` (Selberg 1947) `>` `4` (Bombieri–Davenport 1966) `>` `3.917` (Chen 1978) `>` `3.418` (Fouvry–Iwaniec 1983) `>` `3.3996` (Wu 2004) `>` `2` (EH parity barrier) `>` `1` (Hardy–Littlewood).

---

## 3. Brun's Constant $B_2$ Outward-Rounded Certification ($x = 500,000$)

| Quantity | Exact Outward-Rounded `mpmath.iv` Value | Notes |
|:---|:---|:---|
| Twin-prime count $\pi_2(500,000)$ | **`4,565`** | Last pair `(499691, 499693)` |
| Partial sum $B_2(500,000)$ | `[1.70071692861525, 1.70071692861525]` | Exact `iv` sum of `1/p + 1/(p+2)` |
| Riesel–Vaughan (1983) explicit $K_{\mathrm{RV}}(x)$ | $\le$ `13.9588258516` | $16 C_2 (1 + 3/\log x + 16/(\log x)^2)$ |
| Rigorous Abel-summation tail bound | $\le$ `2.10922655865` | $2(K_{\mathrm{RV}}/\log x - \pi_2(x)/x)$ |
| **Rigorous unconditional $B_2$ enclosure** | **`[1.70071692861525, 3.80994348726371]`** | Contains Nicely's `1.9021605831`: `True` |
| Hardy–Littlewood extrapolated tail ($4 C_2 / \log x$) | `[0.201232597166, 0.201232597166]` | Heuristic asymptotic tail (non-rigorous) |
| **Hardy–Littlewood extrapolated $B_2$** | **`[1.90194952578, 1.90194952578]`** | Matches `1.90216...` to 4+ significant figures |

### Empirical Audit at $x = 500,000$

- **Hardy–Littlewood leading term** $2 C_2 x / (\log x)^2 = 3,833.77$; empirical $\pi_2(x) / \text{HL}(x) = 1.1907$ (slightly above 1 because $\mathrm{li}_2(x) > x/(\log x)^2$ at finite $x$).
- **Wu (2004) asymptotic bound** $3.3996 \cdot 2 C_2 x / (\log x)^2 = 13,033.29$; empirical $\pi_2(x) < \text{Wu}(x)$: `True`.
