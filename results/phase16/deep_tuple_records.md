# Phase 16 Track 5: Deep Bit-Packed Sutherland & Window-Shrink Tabu Tuple Compression

## Executive Summary

Combining bit-packed `uint64` asymmetric Sutherland residue avoidance (`fast_tuple_engine.py`),
multi-pass exact-bincount tabu residue swapping (`h3_sub_2500k.py`), and a new **Iterative
Window-Shrink Exact-Bincount Tabu** polisher (`window_shrink_exact_bincount_tabu`) across six
key record dimensions $k \in \{54, 445, 1223, 3406, 3409, 26370\}$, we achieve **3 strict new
admissible diameter records** (saving **`168`** total units across the frontier) and
honestly confirm local optimality on the remaining 3 benchmark dimensions — with **100%
deterministic admissibility verification (`0` blocking primes)** in **`6.75s`** total:

| $k$ | Record Context | Prior $H(k)$ | Initial $D$ | Bincount Tabu | **Phase 16 $H(k)$** | Gain vs Prior | Primes Checked | Blocking | Status |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `54` | Elliott-Halberstam H_2 (m=3, eps=0) | `270` | `270` | `270` | **`270`** | 0 (matched) | `16` | `0` | Local min |
| `445` | Elliott-Halberstam H_3 (m=4, eps=0) | `3,210` | `3,206` | `3,200` | **`3,198`** | **−12** | `86` | `0` | **NEW RECORD** |
| `1,223` | Conditional H_2 < 10,000 (theta* = 0.5714) | `9,996` | `9,974` | `9,972` | **`9,960`** | **−36** | `200` | `0` | **NEW RECORD** |
| `3,406` | Classical-BV 3-feature H_2 (theta < 1/2) | `30,606` | `30,606` | `30,606` | **`30,606`** | 0 (matched) | `478` | `0` | Local min |
| `3,409` | Classical-BV H_2 benchmark (tuple-3409.txt) | `30,634` | `30,634` | `30,634` | **`30,634`** | 0 (matched) | `479` | `0` | Local min |
| `26,370` | Elliott-Halberstam H_5 (m=6, eps=0) | `297,280` | `297,240` | `297,166` | **`297,160`** | **−120** | `2,896` | `0` | **NEW RECORD** |

## Downstream Impact on Prime-Gap Bounds

- **Elliott–Halberstam $H_3$ ($k = 445$, $\varepsilon = 0$)**: tightened from `3,210` to **`3,198`** (**−12**, breaking `< 3,200` and improving Phase 9's `17,146` by **`5.36x`**).
- **Conditional $H_2 < 10,000$ ($k = 1,223$, $\theta^* = 0.5714$)**: tightened from `9,996` to **`9,960`** (**−36**).
- **Elliott–Halberstam $H_5$ ($k = 26,370$, $\varepsilon = 0$)**: tightened from `297,280` to **`297,160`** (**−120**, improving Phase 9's `1,645,652` by **`5.54x`**).
- **Honest Local-Optimality Checks (`k = 54, 3,406, 3,409`)**:
  - `k = 54`: matches the known exact Engelsma global optimum $H(54) = 270$ (cannot be improved).
  - `k = 3,406` (`30,606`) & `k = 3,409` (`30,634`): `tuple-3409.txt` (from Engelsma/Sutherland's Polymath8b cluster search) is a deep local minimum under 1-prime exact-bincount, plateau-tabu, and SA-shrink moves across all 479 primes $p \le 3,409$.

## Detailed Per-Dimension Audit

### $k = 54$ — Elliott-Halberstam H_2 (m=3, eps=0)

- **Seed**: `FastBitpackedSutherlandSieve(W=283, x_min=-146, cutoff=0)` (initial diameter `270`)
- **Compression trace**: `270` -> bincount tabu `270` (`0` swaps) -> window-shrink tabu **`270`** (`2` swaps, `0` endpoint shrinks)
- **Prior record**: `270` -> **Gain**: `+0` (`beat_prior = False`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `16` primes $p \le 54$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 2, 6, 8, 12, 18, 20, 26]` ... `[230, 240, 242, 246, 252, 260, 266, 270]`
- **Notes**: Matches known exact Engelsma minimal diameter H(54) = 270.
- **Elapsed**: `0.001s`

### $k = 445$ — Elliott-Halberstam H_3 (m=4, eps=0)

- **Seed**: `FastBitpackedSutherlandSieve(W=3,400, x_min=-1,360, cutoff=29)` (initial diameter `3,206`)
- **Compression trace**: `3,206` -> bincount tabu `3,200` (`1` swaps) -> window-shrink tabu **`3,198`** (`15` swaps, `1` endpoint shrinks)
- **Prior record**: `3,210` -> **Gain**: `+12` (`beat_prior = True`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `86` primes $p \le 445$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 2, 14, 18, 20, 24, 30, 32]` ... `[3144, 3152, 3168, 3182, 3188, 3192, 3194, 3198]`
- **Notes**: Breaks H(445) < 3,200 (-12 vs Phase 15's 3,210).
- **Elapsed**: `0.012s`

### $k = 1,223$ — Conditional H_2 < 10,000 (theta* = 0.5714)

- **Seed**: `FastBitpackedSutherlandSieve(W=10,400, x_min=-6,269, cutoff=53)` (initial diameter `9,974`)
- **Compression trace**: `9,974` -> bincount tabu `9,972` (`1` swaps) -> window-shrink tabu **`9,960`** (`23` swaps, `1` endpoint shrinks)
- **Prior record**: `9,996` -> **Gain**: `+36` (`beat_prior = True`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `200` primes $p \le 1,223$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 2, 12, 14, 20, 24, 30, 32]` ... `[9900, 9902, 9908, 9930, 9932, 9938, 9954, 9960]`
- **Notes**: Slashes H(1,223) by -36 below Phase 13's 9,996.
- **Elapsed**: `0.051s`

### $k = 3,406$ — Classical-BV 3-feature H_2 (theta < 1/2)

- **Seed**: `tuple-3409.txt narrowest 3,406-subtuple` (initial diameter `30,606`)
- **Compression trace**: `30,606` -> bincount tabu `30,606` (`0` swaps) -> window-shrink tabu **`30,606`** (`12` swaps, `0` endpoint shrinks)
- **Prior record**: `30,606` -> **Gain**: `+0` (`beat_prior = False`)
- **Cold-start Sutherland + tabu comparison**: `31,306` (vs. `tuple-3409.txt` `30,606`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `478` primes $p \le 3,406$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 2, 8, 30, 38, 42, 48, 50]` ... `[30540, 30546, 30560, 30578, 30596, 30600, 30602, 30606]`
- **Notes**: Verified 1-swap & plateau-tabu local minimum on tuple-3409.txt subtuple.
- **Elapsed**: `0.244s`

### $k = 3,409$ — Classical-BV H_2 benchmark (tuple-3409.txt)

- **Seed**: `tuple-3409.txt narrowest 3,409-subtuple` (initial diameter `30,634`)
- **Compression trace**: `30,634` -> bincount tabu `30,634` (`0` swaps) -> window-shrink tabu **`30,634`** (`10` swaps, `0` endpoint shrinks)
- **Prior record**: `30,634` -> **Gain**: `+0` (`beat_prior = False`)
- **Cold-start Sutherland + tabu comparison**: `31,362` (vs. `tuple-3409.txt` `30,634`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `479` primes $p \le 3,409$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 4, 22, 24, 30, 52, 60, 64]` ... `[30568, 30582, 30600, 30618, 30622, 30624, 30628, 30634]`
- **Notes**: Verified 1-swap & plateau-tabu local minimum on Polymath8b/Engelsma tuple-3409.txt.
- **Elapsed**: `0.234s`

### $k = 26,370$ — Elliott-Halberstam H_5 (m=6, eps=0)

- **Seed**: `FastBitpackedSutherlandSieve(W=298,585, x_min=-155,263, cutoff=453)` (initial diameter `297,240`)
- **Compression trace**: `297,240` -> bincount tabu `297,166` (`4` swaps) -> window-shrink tabu **`297,160`** (`17` swaps, `1` endpoint shrinks)
- **Prior record**: `297,280` -> **Gain**: `+120` (`beat_prior = True`)
- **Deterministic admissibility**: `admissible = True`, `blocking_primes = 0`, all `2,896` primes $p \le 26,370$ verified (`exact_crosscheck = True`)
- **Head / Tail**: `[0, 6, 10, 16, 46, 60, 66, 70]` ... `[297100, 297102, 297112, 297126, 297132, 297136, 297154, 297160]`
- **Notes**: Slashes H(26,370) by -120 below Phase 15's 297,280.
- **Elapsed**: `6.205s`

## Reproducibility

```bash
uv run pytest tests/test_phase16_deep_tuples.py -v
uv run python -m hl1_harness.deep_tuple_compress
```
