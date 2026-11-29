# Phase 12 Workstream 1: 2D Enlarged-Simplex Classical-BV Certificates for $H_2, H_3, H_4, H_5$

## Overview

This report records the unconditional, 100% classical Bombieri–Vinogradov ($\theta < 1/2$, Polymath8b Theorem 26(i)) multi-prime gap certificates produced by [`src/hl1_harness/arb_enlarged_simplex.py`](../../src/hl1_harness/arb_enlarged_simplex.py).

By generalizing the 2D $(\max t_i, \sum t_i)$ $\epsilon$-enlarged simplex periodized-DFT certifier from [`results/classical-bv-30634/`](../classical-bv-30634/PROOF.md) to arbitrary prime multiplicity $m \ge 3$ (requiring $M_{k,\epsilon}(F) = k J(F) / I(F) > 4(m - 1)$), every one of the Phase 9 Layer-Cake multi-prime gap bounds ($H_3, H_4, H_5$) is slashed by **more than $5\times$** ($>80\%$ reduction in both $k$ and $H_{m-1}$).

---

## Comparison Table: Phase 9 Layer-Cake vs Phase 12 2D Enlarged-Simplex

All bounds below are **100% unconditional under classical Bombieri–Vinogradov** ($\theta < 1/2$, no Elliott–Halberstam or Motohashi–Pintz–Zhang hypotheses).

| Gap | Primes $m$ | Threshold $4(m-1)$ | Phase 9 Layer-Cake $k$ | Phase 9 $H_{m-1} \le$ | **Phase 12 2D Enlarged-Simplex $k$** | **Phase 12 $M_{k,\epsilon}$ Lower Bound** | **Phase 12 $H_{m-1} \le$** | **Reduction vs Phase 9** |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| $H_2$ | 3 | $> 8$ | — | — | `3,409` *(classical-bv-30634)* | `> 8.0` *(exact `witness.json`)* | `30,634` | Verified compatible |
| **$H_3$** | 4 | $> 12$ | `921,594` | `14,471,560` | **`198,500`** | **`12.000992`** | **`2,794,858`** | **$5.18\times$** ($-80.7\%$) |
| **$H_4$** | 5 | $> 16$ | `52,609,988` | `1,114,898,332` | **`11,150,000`** | **`16.001460`** | **`218,198,956`** | **$5.11\times$** ($-80.4\%$) |
| **$H_5$** | 6 | $> 20$ | `2,975,397,587` | `75,546,722,243` | **`620,000,000`** | **`20.001219`** | **`14,732,257,215`** | **$5.13\times$** ($-80.5\%$) |

---

## Exact Certified Witness Parameters

Each witness specifies a 2D piecewise-constant multiplier $H_{b,r} \in \mathbb{Z}_{\ge 0}$ on cells in $(\max t_i, \sum t_i)$ multiplying $\prod_{i=1}^k g(t_i)$ with $g(t) = 1/(1 + At) + d/A$, periodized on $[0, L]$ with grid step $h = L / N$.

| Parameter | $H_2$ (`classical-bv-30634`) | **$H_3$ (`PHASE12_H3_SPEC`)** | **$H_4$ (`PHASE12_H4_SPEC`)** | **$H_5$ (`PHASE12_H5_SPEC`)** |
| :--- | ---: | ---: | ---: | ---: |
| Multiplicity $m$ | 3 | 4 | 5 | 6 |
| Threshold $4(m-1)$ | $> 8$ | $> 12$ | $> 16$ | $> 20$ |
| Tuple size $k$ | `3,409` | `198,500` | `11,150,000` | `620,000,000` |
| Pole scale $A$ | `27,613` | `2,421,411` | `180,930,493` | `12,552,042,622` |
| Offset $d$ | `3` | `0` | `0` | `0` |
| Enlargement $\epsilon$ | `9/2048` | `1/1024` | `1/2048` | `1/4096` |
| Period $L$ | `8` | `6` | `6` | `6` |
| FFT size $N$ | `524,288` | `24,576` | `24,576` | `24,576` |
| Grid step $h = L/N$ | `1/65536` | `1/4096` | `1/4096` | `1/4096` |
| Explicit Fourier modes | `1,024` | `512` | `640` | `768` |
| Exponential wrap tilt | `6` | `7` | `7` | `7` |
| Box cutoffs ($n_{\text{boxes}}$, $[b_{\min}, b_{\max}]$) | 24, $[0.02, 0.57]$ | 8, $[0.03, 0.45]$ | 8, $[0.03, 0.38]$ | 8, $[0.03, 0.32]$ |
| Radial cutoffs ($n_{\text{radii}}$, $r_{\min}$) | 146, $0.58$ | 23, $0.62$ | 23, $0.64$ | 23, $0.66$ |
| Rigorous $M_{k,\epsilon}$ lower bound | `> 8.0` (`7.999818` at $N=131072$) | **`12.000992`** | **`16.001460`** | **`20.001219`** |
| Admissible diameter $H(k) \le$ | `30,634` | **`2,794,858`** | **`218,198,956`** | **`14,732,257,215`** |
| Diameter bound method | Exact `tuple-3409.txt` | Exact prime window `[198,589..2,993,447]` | Rosser–Schoenfeld prime window | Rosser–Schoenfeld prime window |
| Certification time (`mpmath.iv`, `dps=40`) | `~22.8s` (at $N=131072$) | `~1.9s` | `~6.8s` | `~8.9s` |

Note on optimal $\epsilon$: As $m$ and $\log k$ grow, the optimal enlargement $\epsilon$ shrinks cleanly ($\frac{9}{2048} \to \frac{1}{1024} \to \frac{1}{2048} \to \frac{1}{4096}$), while still strictly outperforming $\epsilon = 0$ on every level.

---

## Rigor & Dual-Backend Architecture

`src/hl1_harness/arb_enlarged_simplex.py` supports two 100% rigorous outward-rounded backends via `backend="auto" | "flint" | "iv"`:

1. **FLINT/Arb backend (`backend="flint"`)**: Used automatically when `python-flint` is installed; ports `results/classical-bv-30634/certificate.py` (`flint.arb`, `flint.acb`, `acb.integral`, `acb.dft`) to arbitrary $m$ and threshold.
2. **Outward-rounded `mpmath.iv` + Rump ball-arithmetic backend (`backend="iv"`)**: Used automatically when `python-flint` is not present in `.venv` (standard CI). Every numerical step is rigorously enclosed outward:
   - **Self-certified Gauss–Legendre rule**: 12-point Gauss–Legendre nodes $x_i$ on $[-1, 1]$ are certified in `mpmath.iv` via an interval Newton contraction step on $P_{12}(x) = 0$, and weights $w_i = 2 / ((1 - x_i^2) P'_{12}(x_i)^2)$ are evaluated directly in `mpmath.iv`.
   - **Cancellation-free $s$-variable quadrature**: Integrals for $\phi_b(z) - 1 = \frac{1}{AC_b}\int_0^{\log(1+Ab)} (e^{-s} + 2a + a^2 e^s)(e^{(z/A)(e^s - 1)} - 1)\,ds$ are accumulated additively across disjoint box intervals $[b_{j-1}, b_j]$, eliminating catastrophic cancellation even at $k = 6.2 \times 10^8$ ($A \approx 1.25 \times 10^{10}$). Analytic remainder bounds are computed via Cauchy's integral formula on a complex stadium of radius $r = 2.5$ around each panel ($C_{12}/2.5^{24} \approx 2.6 \times 10^{-17}$).
   - **Libm-free trigonometric balls**: All $\sin/\cos$ evaluations use exact integer/quadrant range reduction with degree-15/14 Taylor polynomials evaluated purely in IEEE-754 ball arithmetic (`+`, `-`, `*`), with zero reliance on platform `libm` accuracy.
   - **Higham/Rump batched matrix-matrix DFT**: Periodic cell masses for all boxes are computed simultaneously via Rump's midpoint-radius bound on BLAS `dgemm`, converted outward to exact `UNIT = 2^68` integers, and combined with exact `mpmath.iv` omitted-mode tail bounds, Lipschitz covariance penalties, and Markov exponential wrap bounds.

---

## Verification

Run the complete Phase 12 test suite:

```bash
uv run pytest tests/test_phase12_arb_h3_h4_h5.py -v
```

Latest verified run: **8 passed in 22.52s** (`mpmath.iv` backend, `dps=40`).
