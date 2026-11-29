# Phase 9 Workstream 1: Layer-Cake Outward-Rounded `mpmath.iv` Certificates for $H_3, H_4, H_5$

Outward-rounded interval-arithmetic (`mpmath.iv`, `dps = 45`) certification of $M_k(F) > 4(m-1)$
under the classical Bombieri–Vinogradov theorem ($\vartheta = 1/2$) using the 192-layer
**Layer-Cake Chernoff** separable sieve (`certify_two_pole_separable_iv`):

$$g(t) = e^{-B_1 t} (1 + A_1 t)^{-\beta_1}, \qquad t \in [0, T],$$

with exact summation-by-parts layer-cake decomposition over $0 < u_1 < \cdots < u_{192} = T$
and per-layer Chernoff exponents $\theta_1, \dots, \theta_{192} \ge 0$.

## Tuple Size $k$ Progression: Phase 6 $\to$ Phase 8 $\to$ Phase 9

| Bound | $m$ | Threshold $4(m-1)$ | Phase 6 $k$ (Single-Pole) | Phase 8 $k$ (Exp-Tilted) | Phase 9 $k$ (Layer-Cake) | vs. Phase 8 | vs. Phase 6 | `mpmath.iv` Lower Bound | Certified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| $H_3$ | 4 | 12.0 | 1,772,604 | 1,400,571 | **921,594** | -478,977 (-34.20%) | -851,010 (-48.01%) | `12.00005015868554` | **YES** |
| $H_4$ | 5 | 16.0 | 109,257,179 | 82,382,813 | **52,609,988** | -29,772,825 (-36.14%) | -56,647,191 (-51.85%) | `16.00003058812462` | **YES** |
| $H_5$ | 6 | 20.0 | — | — | **2,975,397,587** | **NEW (first-ever)** | **NEW (first-ever)** | `20.00002397420829` | **YES** |

## Prime Gap Upper Bound $H_{m-1}$ Progression: Phase 6 $\to$ Phase 8 $\to$ Phase 9

| Bound | $m$ | Phase 6 $H_{m-1}$ | Phase 8 $H_{m-1}$ | Phase 9 $H_{m-1}$ | vs. Phase 8 | vs. Phase 6 | Diameter Method |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| $H_3$ | 4 | 29,050,680 | 22,609,392 | **14,471,560** | -8,137,832 (-35.99%) | -14,579,120 (-50.19%) | `prime_window[921,733..15,393,293] (921,594 consecutive primes > 921,594)` |
| $H_4$ | 5 | 2,398,660,268 | 1,784,395,719 | **1,114,898,332** | -669,497,387 (-37.52%) | -1,283,761,936 (-53.52%) | `rosser_schoenfeld_prime_window_bound (all 52,609,988 consecutive primes > 52,609,988)` |
| $H_5$ | 6 | — | — | **75,546,722,243** | **NEW (first-ever)** | **NEW (first-ever)** | `rosser_schoenfeld_prime_window_bound (all 2,975,397,587 consecutive primes > 2,975,397,587)` |

## Exact Certified Rational Parameters (`Fraction` Inputs to `mpmath.iv`)

### $H_3$ ($m = 4$ primes in bounded intervals, $M_k(F) > 12.0$)

- **Certified tuple size:** $k = 921,594$
- **Certified gap upper bound:** $H_3 \le 14,471,560$
- **Diameter method:** `prime_window[921,733..15,393,293] (921,594 consecutive primes > 921,594)`
- **Exact rational parameters:**
  - $A_1 = \texttt{293473536/25}$
  - $B_1 = \texttt{3536916927/100000000}$
  - $\beta_1 = \texttt{497277751/500000000}$
  - $c = \texttt{0}$
  - $T = \texttt{8048260807/100000000000}$
- **Layer-cake `mpmath.iv` settings:** `n_layers = 192`, `n_subintervals = 703`, `dps = 45`
- **Provable lower bound:** $M_{921,594}(F) \ge \texttt{12.00005015868554} > 12.0$ (verified in `2.41s`)
- **Interval enclosures:** $\gamma_1 \ge \texttt{1.067636187765159e-6}$, $\gamma_2 \in [\texttt{8.61180350403286e-8}, \texttt{8.611803519191929e-8}]$

### $H_4$ ($m = 5$ primes in bounded intervals, $M_k(F) > 16.0$)

- **Certified tuple size:** $k = 52,609,988$
- **Certified gap upper bound:** $H_4 \le 1,114,898,332$
- **Diameter method:** `rosser_schoenfeld_prime_window_bound (all 52,609,988 consecutive primes > 52,609,988)`
- **Exact rational parameters:**
  - $A_1 = \texttt{4364192424/5}$
  - $B_1 = \texttt{4858379473/100000000}$
  - $\beta_1 = \texttt{9976381237/10000000000}$
  - $c = \texttt{0}$
  - $T = \texttt{36797509/625000000}$
- **Layer-cake `mpmath.iv` settings:** `n_layers = 192`, `n_subintervals = 700`, `dps = 45`
- **Provable lower bound:** $M_{52,609,988}(F) \ge \texttt{16.00003058812462} > 16.0$ (verified in `3.23s`)
- **Interval enclosures:** $\gamma_1 \ge \texttt{1.881626764016813e-8}$, $\gamma_2 \in [\texttt{1.151122915163509e-9}, \texttt{1.151122915209266e-9}]$

### $H_5$ ($m = 6$ primes in bounded intervals, $M_k(F) > 20.0$)

- **Certified tuple size:** $k = 2,975,397,587$
- **Certified gap upper bound:** $H_5 \le 75,546,722,243$
- **Diameter method:** `rosser_schoenfeld_prime_window_bound (all 2,975,397,587 consecutive primes > 2,975,397,587)`
- **Exact rational parameters:**
  - $A_1 = \texttt{61090642050}$
  - $B_1 = \texttt{802308531/12500000}$
  - $\beta_1 = \texttt{4992844097/5000000000}$
  - $c = \texttt{0}$
  - $T = \texttt{145771049/3125000000}$
- **Layer-cake `mpmath.iv` settings:** `n_layers = 191`, `n_subintervals = 702`, `dps = 45`
- **Provable lower bound:** $M_{2,975,397,587}(F) \ge \texttt{20.00002397420829} > 20.0$ (verified in `2.70s`)
- **Interval enclosures:** $\gamma_1 \ge \texttt{3.33538519354639e-10}$, $\gamma_2 \in [\texttt{1.641610731407712e-11}, \texttt{1.641610731409071e-11}]$

## Reproducibility

Re-verify all three outward-rounded `mpmath.iv` certificates (under 15 seconds total):

```bash
uv run pytest tests/test_phase9_h3_h4_h5.py -v
```

Regenerate this report directly from the certified exact rational parameters:

```bash
uv run python -m hl1_harness.layercake_h3_h4_h5
```
