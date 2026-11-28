# Narrow Admissible $k$-Tuple $H(k)$ Record Sweep

- **Benchmarked $k$ values matching/beating published $H(k)$:** 15 / 18

| $k$ | Found $H(k)$ | Published Record | Gap | Admissible | Construction | Time (s) |
| ---: | ---: | ---: | ---: | :---: | --- | ---: |
| 2 | 2 | 2 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.001 |
| 3 | 6 | 6 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.002 |
| 4 | 8 | 8 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.002 |
| 5 | 12 | 12 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.002 |
| 6 | 16 | 16 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.002 |
| 7 | 20 | 20 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.004 |
| 8 | 26 | 26 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.004 |
| 9 | 30 | 30 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.004 |
| 10 | 32 | 32 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.004 |
| 11 | 36 | 36 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.010 |
| 12 | 42 | 42 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.010 |
| 15 | 56 | 56 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.014 |
| 20 | 80 | 80 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.032 |
| 25 | 110 | 106 (exact) | +4 | YES | `engelsma_greedy_polish` | 0.043 |
| 30 | 136 | 132 (exact) | +4 | YES | `engelsma_greedy_polish` | 0.058 |
| 50 | 246 | 246 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.184 |
| 54 | 270 | 270 (exact) | +0 | YES | `engelsma_greedy_polish` | 0.220 |
| 100 | 572 | — | — | YES | `engelsma_greedy_polish` | 0.876 |
| 105 | 602 | 600 (exact) | +2 | YES | `engelsma_greedy_polish` | 1.025 |
| 200 | 1278 | — | — | YES | `engelsma_ils_polish+compressed` | 2.416 |
