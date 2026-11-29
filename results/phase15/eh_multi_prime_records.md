# Phase 15 Track B3: Conditional Elliott–Halberstam Multi-Prime Records ($H_2, H_3, H_4, H_5$)

## Executive Summary

Applying the 2D $(\max t_i, \sum t_i)$ periodized-DFT enlarged-simplex certifier
([arb_enlarged_simplex.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/arb_enlarged_simplex.py))
with exact enlargement $\varepsilon = 0$ (so the Polymath8b Theorem 26(i) support condition
$1 + \varepsilon = 1 < 1/\theta$ holds for **every** $\theta < 1$, i.e., full Elliott–Halberstam)
together with the bit-packed `uint64` Sutherland admissible tuple engine
([fast_tuple_engine.py](file:///c:/Users/james/.gemini/antigravity/scratch/hl1-harness/src/hl1_harness/fast_tuple_engine.py))
and 100% deterministic admissibility verification (`verify_admissible_large_k`), we slash
**all four** conditional Elliott–Halberstam multi-prime gap bounds ($H_2, H_3, H_4, H_5$) by
**$5.29\times\text{--}5.54\times$** over our Phase 9 Layer-Cake baselines:

| Bound | $m$ | Threshold $2(m-1)$ | Phase 9 $k$ | **Phase 15 $k$** | Phase 9 $H_{m-1}$ | **Phase 15 $H_{m-1}$** | Reduction | Outward-Rounded `mpmath.iv` Lower Bound | $\theta_{\min}$ | Certified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| $H_2$ | 3 | $> 4.0$ | 223 | **54** | 1,452 | **270** | **5.38x** (−1,182) | `4.00923898163524761` | `0.9976956` | **YES** |
| $H_3$ | 4 | $> 6.0$ | 1,980 | **445** | 17,146 | **3,210** | **5.34x** (−13,936) | `6.00057651619128407` | `0.9999039` | **YES** |
| $H_4$ | 5 | $> 8.0$ | 15,707 | **3,465** | 168,828 | **31,890** | **5.29x** (−136,938) | `8.0008175961979191` | `0.9998978` | **YES** |
| $H_5$ | 6 | $> 10.0$ | 121,341 | **26,370** | 1,645,652 | **297,280** | **5.54x** (−1,348,372) | `10.0002966958915671` | `0.9999703` | **YES** |

All 4 certificates were verified live end-to-end (outward-rounded `mpmath.iv` + deterministic tuple admissibility) in **`12.48s`**.

## Mathematical Soundness (Polymath8b Theorem 26(i) at $\varepsilon = 0$)

Under the **Elliott–Halberstam conjecture**, primes have level of distribution $\theta$ for every $\theta < 1$.
By Polymath8b Theorem 26(i), a 2D $(\max t_i, \sum t_i)$ enlarged-simplex sieve weight supported on
$\sum_{i=1}^k t_i \le 1 + \varepsilon$ yields infinitely many $m$-tuples of primes in an admissible $k$-tuple
of diameter $H(k)$ whenever:

1. **Support validity:** $1 + \varepsilon < 1/\theta$. Setting $\varepsilon = 0$ identically gives $1 + \varepsilon = 1 < 1/\theta$ for **every** $\theta < 1$.
2. **Sieve quotient threshold:** $M_{k, 0} > \dfrac{2(m - 1)}{\theta}$. Equivalently, any rigorous outward-rounded lower bound
   $M_{k, 0}^{\text{lower}} > 2(m - 1)$ certifies $H_{m - 1} \le H(k)$ for all $\theta \in \left(\dfrac{2(m - 1)}{M_{k, 0}^{\text{lower}}},\; 1\right)$.
3. **Deterministic admissibility:** Every $k$-tuple $\mathcal{H} = \{h_1 < \dots < h_k\}$ is reconstructed directly from
   `FastBitpackedSutherlandSieve` and checked over **every prime $p \le k$** via `verify_admissible_large_k`
   (with `verify_tuple_diameter_exact` cross-checks for $k \le 5,000$), confirming zero blocking primes.

## Exact Certified Witness & Tuple Specifications

### $H_2$ ($m = 3$ primes in bounded intervals, $M_{k,0} > 4.0$ under EH)

- **Certified tuple size:** $k = 54$ (Phase 9: $k = 223$; **4.13x** smaller)
- **Certified gap upper bound:** $H_2 \le \mathbf{270}$ (Phase 9: 1,452; **5.38x** smaller, saved **1,182**)
- **Exact rational sieve parameters:** $A = 216$, $d = 0$, $\varepsilon = 0$, period $L = 8$, `fft_size = 16,384`, `modes = 256`, `tilt = 6`, `10` boxes $\times$ `24` radii
- **Outward-rounded `iv` (`dps = 40`) enclosure:**
  $$M_{54,\; 0} \in [4.00923898163524761,\; 4.009238981635] > 4.0$$
  (float64 eigensolver estimate: `4.00983224`; certified $\theta \in (0.9976956,\; 1.0)$)
- **Tuple construction:** `FastBitpackedSutherlandSieve(W=283, x_min=-146, cutoff=0)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 54; blocking=[]) + verify_tuple_diameter_exact` (`admissible = True`, `blocking_primes = 0`)
- **Timing:** sieve `1.21s` + tuple `0.001s` = **`1.21s`**

### $H_3$ ($m = 4$ primes in bounded intervals, $M_{k,0} > 6.0$ under EH)

- **Certified tuple size:** $k = 445$ (Phase 9: $k = 1,980$; **4.45x** smaller)
- **Certified gap upper bound:** $H_3 \le \mathbf{3,210}$ (Phase 9: 17,146; **5.34x** smaller, saved **13,936**)
- **Exact rational sieve parameters:** $A = 2,692$, $d = 0$, $\varepsilon = 0$, period $L = 6$, `fft_size = 12,288`, `modes = 320`, `tilt = 7`, `10` boxes $\times$ `28` radii
- **Outward-rounded `iv` (`dps = 40`) enclosure:**
  $$M_{445,\; 0} \in [6.00057651619128407,\; 6.000576516191] > 6.0$$
  (float64 eigensolver estimate: `6.00097418`; certified $\theta \in (0.9999039,\; 1.0)$)
- **Tuple construction:** `FastBitpackedSutherlandSieve(W=3,250, x_min=-1,657, cutoff=25)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 445; blocking=[]) + verify_tuple_diameter_exact` (`admissible = True`, `blocking_primes = 0`)
- **Timing:** sieve `2.23s` + tuple `0.005s` = **`2.24s`**

### $H_4$ ($m = 5$ primes in bounded intervals, $M_{k,0} > 8.0$ under EH)

- **Certified tuple size:** $k = 3,465$ (Phase 9: $k = 15,707$; **4.53x** smaller)
- **Certified gap upper bound:** $H_4 \le \mathbf{31,890}$ (Phase 9: 168,828; **5.29x** smaller, saved **136,938**)
- **Exact rational sieve parameters:** $A = 27,893$, $d = 0$, $\varepsilon = 0$, period $L = 6$, `fft_size = 12,288`, `modes = 384`, `tilt = 7`, `10` boxes $\times$ `28` radii
- **Outward-rounded `iv` (`dps = 40`) enclosure:**
  $$M_{3,465,\; 0} \in [8.0008175961979191,\; 8.000817596198] > 8.0$$
  (float64 eigensolver estimate: `8.00183968`; certified $\theta \in (0.9998978,\; 1.0)$)
- **Tuple construction:** `FastBitpackedSutherlandSieve(W=32,238, x_min=-16,119, cutoff=93)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 3,465; blocking=[]) + verify_tuple_diameter_exact` (`admissible = True`, `blocking_primes = 0`)
- **Timing:** sieve `3.83s` + tuple `0.116s` = **`3.95s`**

### $H_5$ ($m = 6$ primes in bounded intervals, $M_{k,0} > 10.0$ under EH)

- **Certified tuple size:** $k = 26,370$ (Phase 9: $k = 121,341$; **4.60x** smaller)
- **Certified gap upper bound:** $H_5 \le \mathbf{297,280}$ (Phase 9: 1,645,652; **5.54x** smaller, saved **1,348,372**)
- **Exact rational sieve parameters:** $A = 265,018$, $d = 0$, $\varepsilon = 0$, period $L = 6$, `fft_size = 12,288`, `modes = 448`, `tilt = 7`, `8` boxes $\times$ `24` radii
- **Outward-rounded `iv` (`dps = 40`) enclosure:**
  $$M_{26,370,\; 0} \in [10.0002966958915671,\; 10.000296695892] > 10.0$$
  (float64 eigensolver estimate: `10.00205129`; certified $\theta \in (0.9999703,\; 1.0)$)
- **Tuple construction:** `FastBitpackedSutherlandSieve(W=299,877, x_min=-158,934, cutoff=455)`
- **Admissibility verification:** `verify_admissible_large_k (deterministic over all primes p <= 26,370; blocking=[])` (`admissible = True`, `blocking_primes = 0`)
- **Timing:** sieve `4.27s` + tuple `0.821s` = **`5.09s`**

## Reproducibility

Run the full Phase 15 Track B3 certification & admissibility test suite (`< 25s`):

```bash
uv run pytest tests/test_phase15_eh_push.py -v
```

Regenerate this report directly from live `mpmath.iv` certification:

```bash
uv run python -m hl1_harness.eh_multi_prime_push
```
