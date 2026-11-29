# Phase 8 Workstream 1: Certified $H_3$ and $H_4$ Multi-Prime Gap Records

Outward-rounded interval-arithmetic (`mpmath.iv`) certification of $M_k(F) > 4(m-1)$
under the Bombieri–Vinogradov theorem ($\vartheta = 1/2$) using the generalized
exponential-tilted separable sieve ansatz:

$$g(t) = e^{-B t} (1 + A t)^{-\beta}, \qquad t \in [0, T].$$

## Summary of New Certified Records vs. Phase 6 Single-Pole Baselines

| Bound | $m$ | Threshold $4(m-1)$ | Phase 6 $k$ | Phase 8 $k$ | $k$ Saved | Phase 6 $H_{m-1}$ | Phase 8 $H_{m-1}$ | Diameter Saved | `mpmath.iv` Lower Bound | Certified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| $H_{3}$ | 4 | 12.0 | 1,772,604 | **1,400,571** | 372,033 (20.99%) | 29,050,680 | **22,609,392** | **6,441,288** (22.17%) | `12.00000315585268` | **YES** |
| $H_{4}$ | 5 | 16.0 | 109,257,179 | **82,382,813** | 26,874,366 (24.60%) | 2,398,660,268 | **1,784,395,719** | **614,264,549** (25.61%) | `16.00010628259314` | **YES** |

## Exact Certified Rational Parameters (`Fraction` Inputs to `mpmath.iv`)

### $H_{3}$ ($m = 4$ primes in bounded intervals, $M_k(F) > 12.0$)

- **Certified tuple size:** $k = 1,400,571$ (down from Phase 6 $k = 1,772,604$; saved **372,033**)
- **Certified gap upper bound:** $H_{3} \le 22,609,392$ (down from Phase 6 29,050,680; saved **6,441,288**)
- **Diameter method:** `prime_window[1,400,731..24,010,123] (1,400,571 consecutive primes > 1,400,571)`
- **Exact rational parameters:**
  - $A = \texttt{343872901/20}$
  - $B = \texttt{866016321/20000000}$
  - $\beta = \texttt{499340327/500000000}$
  - $T = \texttt{2579774141/100000000000}$
  - $\theta = \texttt{7725711953/100000000}$
- **Interval certification settings:** `n_subintervals = 8192`, `dps = 30` (outward-rounded `mpmath.iv`)
- **Provable lower bound:** $M_{1,400,571}(F) \ge \texttt{12.00000315585268} > 12.0$
- **Chernoff tail upper enclosure:** `tail_hi = 0.01291681887479484`

### $H_{4}$ ($m = 5$ primes in bounded intervals, $M_k(F) > 16.0$)

- **Certified tuple size:** $k = 82,382,813$ (down from Phase 6 $k = 109,257,179$; saved **26,874,366**)
- **Certified gap upper bound:** $H_{4} \le 1,784,395,719$ (down from Phase 6 2,398,660,268; saved **614,264,549**)
- **Diameter method:** `rosser_schoenfeld_prime_window_bound (all 82,382,813 consecutive primes > 82,382,813)`
- **Exact rational parameters:**
  - $A = \texttt{1342049591}$
  - $B = \texttt{6091196537/100000000}$
  - $\beta = \texttt{9993250747/10000000000}$
  - $T = \texttt{374593067/20000000000}$
  - $\theta = \texttt{218281557/2000000}$
- **Interval certification settings:** `n_subintervals = 16384`, `dps = 30` (outward-rounded `mpmath.iv`)
- **Provable lower bound:** $M_{82,382,813}(F) \ge \texttt{16.00010628259314} > 16.0$
- **Chernoff tail upper enclosure:** `tail_hi = 0.01105600524678667`

## Reproducibility

Re-verify both certificates directly in outward-rounded `mpmath.iv` (under 10 seconds):

```bash
uv run pytest tests/test_phase8_h3_h4.py -v
```

Regenerate this report from the certified winning parameters (or pass `--search` to re-run the full binary search):

```bash
uv run python -m hl1_harness.h3_h4_records
uv run python -m hl1_harness.h3_h4_records --search
```
