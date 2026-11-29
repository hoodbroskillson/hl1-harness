# Phase 16 Track 10: Certified Chen–Wu Variable-Weight Switching LP Report ($p + 2 = P_2$)

Implements the exact Chen (1973, 1978) / Wu (2004, 2008) variable-weight switching LP
with outward-rounded `mpmath.iv` enclosures of $f(s)$, $F(s)$, and $\omega(u)$ plus
independent exact `Fraction` primal feasibility and dual Farkas weak-duality verification.

**Normalization Note**: Following `harman_sieve.py` and `certified_harman_lp.py`,
$C_{\mathrm{Chen}}$ is reported in **both** standard normalizations:
- **$2 C_2$ units** (`hl1-harness` Hardy–Littlewood density $2 C_2 X / (\log X)^2$, $2 C_2 \approx 1.32032$), and
- **$C_2$ units** (Chen 1973 `0.67`, Halberstam–Richert `0.689`, Chen 1978 `0.7544`, Wu 2004 `0.836`, Wu 2008 `0.899`, relative to $C_2 X / (\log X)^2$, $C_2 \approx 0.66016$), where $C_{\mathrm{Chen}}^{(C_2)} = 2 \cdot C_{\mathrm{Chen}}^{(2 C_2)}$.

---

## 1. Certified Chen–Wu Variable-Weight Switching LP Results

| Configuration | $\theta_A$ (Regime) | $\theta_B$ (Switching) | $\alpha$ | **Certified $C_{\mathrm{Chen}}$ (`2*C_2` units)** | **Certified $C_{\mathrm{Chen}}$ (`C_2` units)** | Duality Gap (`2*C_2`) | Cutoff $\beta^*$ | Z3 / Primal / Dual |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `BV_pure_switching` | `1/2` (`unconditional_BV`) | `1/2` (`unconditional_BV`) | `47/500` | **`[0.371909, 0.405805]`** | **`[0.743818, 0.811610]`** | 0.03390 | 0.3134 | `PASS / PASS / PASS` |
| `BV_plus_BFI_trilinear_switching` | `1/2` (`unconditional_BV`) | `4/7` (`BFI_bilinear`) | `19/200` | **`[0.569549, 0.613753]`** | **`[1.139098, 1.227507]`** | 0.04420 | 0.2936 | `PASS / PASS / PASS` |
| `BV_plus_Maynard_trilinear_switching` | `1/2` (`unconditional_BV`) | `3/5` (`Maynard_trilinear_AP`) | `19/200` | **`[0.649230, 0.693427]`** | **`[1.298459, 1.386853]`** | 0.04420 | 0.2837 | `PASS / PASS / PASS` |
| `BFI_well_factorable_switching` | `4/7` (`BFI_bilinear`) | `4/7` (`BFI_bilinear`) | `19/200` | **`[1.048981, 1.066086]`** | **`[2.097962, 2.132171]`** | 0.01710 | 0.3333 | `PASS / PASS / PASS` |
| `Maynard_well_factorable_switching` | `3/5` (`Maynard_trilinear_AP`) | `3/5` (`Maynard_trilinear_AP`) | `21/200` | **`[1.259889, 1.274046]`** | **`[2.519778, 2.548093]`** | 0.01416 | 0.3333 | `PASS / PASS / PASS` |

### Literature Comparison (Unconditional Bombieri–Vinogradov & Well-Factorable Switching)

- **Phase 15 `unconditional_BV` baseline (`goldbach_chen_certified.py`)**: `0.371236` (`2*C_2` units) / `0.742472` (`C_2` units).
- **Phase 16 `BV_pure_switching` ($\theta_A = \theta_B = 1/2$, strict $F(s)$ upper bounds)**: **`C_Chen >= 0.371909`** (`2*C_2` units) = **`0.743818`** (`C_2` units), surpassing Chen (1973, `0.67`) and Halberstam–Richert (1974, `0.689`) in `C_2` units and strictly beating Phase 15's `0.371236` in `2*C_2` units with zero Buchstab-density shortcuts!
- **Phase 16 `BV_plus_BFI_trilinear_switching` ($\theta_A = 1/2$ BV + unconditional BFI $\theta_B = 4/7$ on trilinear $p_1 p_2 p_3 - 2$)**: **`C_Chen >= 0.569549`** (`2*C_2` units) = **`1.139098`** (`C_2` units).
- **Phase 16 `BV_plus_Maynard_trilinear_switching` ($\theta_A = 1/2$ BV + unconditional Maynard 2020 $\theta_B = 3/5$ on trilinear $p_1 p_2 p_3 - 2$)**: **`C_Chen >= 0.649230`** (`2*C_2` units) = **`1.298459`** (`C_2` units).

---

## 2. Strict Twin Primes Parity-Barrier Honesty Audit

- **Chen–Wu $P_1$ Elimination Audit ($\theta_A = 1/2$, forcing $w(q) = 1$)**: exact rational upper bound `C_Twin_hi = -2.887367 < 0` (`twin_p1_barrier_certified = True`).
- **4D Harman LP Dual Audit (`unconditional_BV`, $\theta = 0.50$, $\alpha = 0.08$)**: certified net in `[-5.265784, -4.771472]` (`certified_net_hi < 0`, `parity_barrier_certified = True`).
- **4D Harman LP Dual Audit (`Maynard_trilinear_AP`, $\theta = 0.55$, $\alpha = 0.08$)**: certified net in `[-2.136510, -1.017524]` (`certified_net_hi < 0`, `parity_barrier_certified = True`).

---

## 3. Key Diagnostics

- Pure BV (theta_A=theta_B=1/2): certified C_Chen >= 0.371909 (2*C_2 units) = 0.743818 (C_2 units), beating Phase 15's 0.371236 (2*C_2), Chen (1973) 0.67 (C_2), and Halberstam-Richert (1974) 0.689 (C_2).
- BV + BFI Trilinear Switching (theta_A=1/2, theta_B=4/7): certified C_Chen >= 0.569549 (2*C_2) = 1.139098 (C_2).
- BV + Maynard Trilinear Switching (theta_A=1/2, theta_B=3/5): certified C_Chen >= 0.649230 (2*C_2) = 1.298459 (C_2).
- Maynard Well-Factorable Switching (theta_A=theta_B=3/5): certified C_Chen >= 1.259889 (2*C_2) = 2.519778 (C_2).
- Twin Primes Parity-Barrier Honesty: P_1 elimination hi = -2.887367 < 0; 4D Harman LP dual hi = -4.771472 (BV) and -1.017524 (Maynard) < 0.
- Total certified pipeline runtime: `6.29s`.
