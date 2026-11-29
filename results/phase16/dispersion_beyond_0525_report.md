# Phase 16 Track 9: Smooth-Moduli Dispersion Beyond $\theta = 21/40 = 0.525$ (Z3 Symbolic Search)

## 1. Exact Rational Z3 Optima Across Smooth-Moduli Dispersion Regimes

| Regime | Optimal $\theta^*$ | $\delta^* = \theta^* - 1/2$ | Optimal $\sigma^*$ | Reference $\theta^*$ | Exact Match | Binding Constraints |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Zhang_2014` | `293/584` (0.501712) | `1/584` | `223/584` | `293/584` | `True` | zhang_varpi_cap, type_iii_deligne |
| `Polymath8a_2014` | `157/300` (0.523333) | `7/300` | `41/150` | `157/300` | `True` | polymath8a_varpi_cap |
| `Stadlmann_2023` | `21/40` (0.525000) | `1/40` | `13/40` | `21/40` | `True` | varpi_nonneg, type_ii_kloosterman_lower, type_ii_spectral_upper, type_iii_deligne |

### Stadlmann (2023) Exact Smoothness Trade-Off Curve $\theta^*(\varpi) = 21/40 - (3/10)\varpi$

| Smoothness $\varpi$ | Z3 Optimal $\theta^*(\varpi)$ | $\delta^*(\varpi)$ | Optimal $\sigma^*$ | `mpmath.iv` Enclosure |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `21/40` (0.525000) | `1/40` | `13/40` | `[0.52500000, 0.52500000]` |
| `1/1000` | `5247/10000` (0.524700) | `247/10000` | `3251/10000` | `[0.52470000, 0.52470000]` |
| `1/200` | `1047/2000` (0.523500) | `47/2000` | `651/2000` | `[0.52350000, 0.52350000]` |
| `7/600` | `1043/2000` (0.521500) | `43/2000` | `1957/6000` | `[0.52150000, 0.52150000]` |
| `1/50` | `519/1000` (0.519000) | `19/1000` | `327/1000` | `[0.51900000, 0.51900000]` |

## 2. Exact Z3 UNSAT-Core Barrier Proof Blocking $\theta > 21/40$

Testing $\theta \ge 53/100$ (`0.53`) and $\theta \ge 27/50$ (`0.54`) under `Stadlmann_2023`
proves a **dual-lock obstruction**: BOTH the Type II Kloosterman/Spectral pinch
($10\delta + 3\varpi \le 1/4$) AND the Type III Deligne cap ($4\delta + \varpi \le 1/10$)
independently block $\theta > 21/40$. Dropping either family alone remains **UNSAT**!

| Regime | Target $\theta$ | $\varpi$ | Relaxation Mode | Feasible | Minimal Z3 UNSAT Core |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `Polymath8a_2014` | `21/40` (0.5250) | `7/600` | `none` | `False` | [def_delta_varpi] delta == 2*varpi; [def_theta] theta == 1/2 + delta; [polymath8a_varpi_cap] 600*varpi <= 7; [target_claim] theta >= 21/40 |
| `Stadlmann_2023` | `53/100` (0.5300) | `0` | `none` | `False` | [def_theta] theta == 1/2 + delta; [target_claim] theta >= 53/100; [type_ii_kloosterman_lower] sigma >= 1/4 + 3*delta + varpi; [type_ii_spectral_upper] sigma <= 1/2 - 7*delta - 2*varpi; [varpi_nonneg] varpi >= 0 |
| `Stadlmann_2023` | `53/100` (0.5300) | `0` | `drop_type_ii` | `False` | [def_theta] theta == 1/2 + delta; [target_claim] theta >= 53/100; [type_iii_deligne] 4*delta + varpi <= 1/10; [varpi_nonneg] varpi >= 0 |
| `Stadlmann_2023` | `53/100` (0.5300) | `0` | `drop_type_iii` | `False` | [def_theta] theta == 1/2 + delta; [target_claim] theta >= 53/100; [type_ii_kloosterman_lower] sigma >= 1/4 + 3*delta + varpi; [type_ii_spectral_upper] sigma <= 1/2 - 7*delta - 2*varpi; [varpi_nonneg] varpi >= 0 |
| `Stadlmann_2023` | `27/50` (0.5400) | `0` | `none` | `False` | [def_theta] theta == 1/2 + delta; [target_claim] theta >= 27/50; [type_ii_kloosterman_lower] sigma >= 1/4 + 3*delta + varpi; [type_ii_spectral_upper] sigma <= 1/2 - 7*delta - 2*varpi; [varpi_nonneg] varpi >= 0 |
| `Stadlmann_2023` | `21/40` (0.5250) | `1/1000` | `none` | `False` | [def_theta] theta == 1/2 + delta; [fixed_varpi] varpi == 1/1000; [target_claim] theta >= 21/40; [type_ii_kloosterman_lower] sigma >= 1/4 + 3*delta + varpi; [type_ii_spectral_upper] sigma <= 1/2 - 7*delta - 2*varpi |

## 3. Exact Minimal New Kloosterman / Spectral / Deligne Lemma Synthesis

Introducing non-negative lemma gains $(\Delta_{\mathrm{Kloos}}, \Delta_{\mathrm{Spec}}, \Delta_{\mathrm{Deligne}})$:
- Type II lower (Kloosterman/Weil): $\sigma \ge 1/4 + 3\delta + \varpi - \Delta_{\mathrm{Kloos}}$
- Type II upper (Spectral/$q$-factorization): $\sigma \le 1/2 - 7\delta - 2\varpi + \Delta_{\mathrm{Spec}}$
- Type III (Deligne trilinear): $4\delta + \varpi \le 1/10 + \Delta_{\mathrm{Deligne}}$

| Target $\theta$ | $\varpi$ | Excess $\Delta\delta$ | Min Type II Pinch ($\Delta_{\mathrm{K}}+\Delta_{\mathrm{S}}$) | Min Deligne III ($\Delta_{\mathrm{D}}$) | Min Total $L_1$ | Z3 Verified | Selberg ($7/64$) Covers Type II? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `53/100` (0.5300) | `0` | `1/200` | **`1/20`** (0.05000) | **`1/50`** (0.02000) | **`7/100`** (0.07000) | `True` | `True` |
| `53/100` (0.5300) | `1/1000` | `1/200` | **`53/1000`** (0.05300) | **`21/1000`** (0.02100) | **`37/500`** (0.07400) | `True` | `True` |
| `27/50` (0.5400) | `0` | `3/200` | **`3/20`** (0.15000) | **`3/50`** (0.06000) | **`21/100`** (0.21000) | `True` | `False` |
| `27/50` (0.5400) | `1/1000` | `3/200` | **`153/1000`** (0.15300) | **`61/1000`** (0.06100) | **`107/500`** (0.21400) | `True` | `False` |
| `11/20` (0.5500) | `0` | `1/40` | **`1/4`** (0.25000) | **`1/10`** (0.10000) | **`7/20`** (0.35000) | `True` | `False` |

- **Spectral benchmark (`exponent_pair_engine.py`)**: Passing from Kim–Sarnak ($7/64$) to Selberg ($0$) supplies a spectral gap gain of `7/64` (`0.109375`), which exceeds the Type II pinch needed for $\theta = 0.53$ (`1/20 = 0.05`), but **cannot alone break $21/40$** without an additional Type III Deligne saving of at least `1/50 = 0.02`!
- **Exponent-pair benchmark (`Bourgain_2017`)**: $(13/84, 55/84)$.

## 4. Symbolic Search Over Vaughan / Heath-Brown Splits

- **Legacy `BilinearIdentitySearcher` on `Polymath8a_TypeI_II_III`**: tested `18` splits, `18` feasible, best $\theta^* = 0.523333$ (`157/300`).
- **Exact Z3 `Stadlmann_2023` Heath-Brown split search**: tested `48` splits ($K \in \{2,3,4,5\}$), `40` feasible, exact maximum $\theta^* = 21/40$ (`0.525000`) attained whenever $U \le 13/40$ and $1 - V \ge 13/40$ (straddling the pinch point $\sigma^* = 13/40$).

| $K$ | $U$ | $V$ | Feasible | Optimal $\theta^*$ | Witness $\sigma^*$ | Status / UNSAT Core |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 3 | `1/4` | `1/5` | `True` | `21/40` | `13/40` | SAT |
| 3 | `1/4` | `3/10` | `True` | `21/40` | `13/40` | SAT |
| 3 | `1/4` | `7/10` | `True` | `31/60` | `3/10` | SAT |
| 3 | `3/10` | `1/5` | `True` | `21/40` | `13/40` | SAT |
| 3 | `3/10` | `3/10` | `True` | `21/40` | `13/40` | SAT |
| 3 | `3/10` | `7/10` | `True` | `31/60` | `3/10` | SAT |
| 3 | `13/40` | `1/5` | `True` | `21/40` | `13/40` | SAT |
| 3 | `13/40` | `3/10` | `True` | `21/40` | `13/40` | SAT |
| 3 | `13/40` | `7/10` | `False` | — | — | hb_sigma_lower, hb_sigma_upper |
| 3 | `7/20` | `1/5` | `True` | `73/140` | `7/20` | SAT |
| 3 | `7/20` | `3/10` | `True` | `73/140` | `7/20` | SAT |
| 3 | `7/20` | `7/10` | `False` | — | — | hb_sigma_lower, hb_sigma_upper |
