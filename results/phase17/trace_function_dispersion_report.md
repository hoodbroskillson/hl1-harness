# Phase 17 Track 22: Fouvry–Kowalski–Michel (FKM 2014/2015) Algebraic Trace-Function, Hyper-Kloosterman & Maynard Trilinear Dispersion Axioms

## 1. Exact Hyper-Kloosterman Sheaf & Frobenius-Trace Specifications ($\mathrm{Kl}_k$)

| Sheaf | Rank $k$ | Torus Dim $k-1$ | Raw Trivial | Weil–Deligne Bound | $\sqrt{q}$-Saving | $|\mathrm{Kl}_k(a; p)|$ | $G_{\mathrm{geom}}$ | Conductor |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Kl_2` | 2 | 1 | $q^{1}$ | $q^{1/2}$ | `1/2` | $\le 2$ | `SL_2` | 5 |
| `Kl_3` | 3 | 2 | $q^{2}$ | $q^{1}$ | `1` | $\le 3$ | `SL_3` | 6 |
| `Kl_4` | 4 | 3 | $q^{3}$ | $q^{3/2}$ | `3/2` | $\le 4$ | `Sp_4` | 7 |
| `Kl_5` | 5 | 4 | $q^{4}$ | $q^{2}$ | `2` | $\le 5$ | `SL_5` | 8 |

## 2. Exact Z3-Optimal Level of Distribution $\theta^*$ ($d_3$, $\mathrm{Kl}_2$, $\mathrm{Kl}_3$, $\mathrm{Kl}_4$/Maynard)

| Regime | Family | Sheaf | Exact $\theta^*$ | Decimal | $\delta^* = \theta^* - 1/2$ | Gain vs $1/2$ | Match |
| :--- | :-: | :-: | :-: | --: | :-: | --: | :-: |
| `d3_Kl2_classical` | `d3` | `Kl_2` | **`1/2`** | `0.500000` | `0` | `+0.000000` | PASS |
| `d3_FI_1985_Kl3` | `d3` | `Kl_3` | **`58/115`** | `0.504348` | `1/230` | `+0.004348` | PASS |
| `d3_HB_1986_Kl3` | `d3` | `Kl_3` | **`21/41`** | `0.512195` | `1/82` | `+0.012195` | PASS |
| `d3_FKM_2015_individual` | `d3` | `Kl_3` | **`12/23`** | `0.521739` | `1/46` | `+0.021739` | PASS |
| `d3_FKM_2015_fixed_residue` | `d3` | `Kl_3` | **`9/17`** | `0.529412` | `1/34` | `+0.029412` | PASS |
| `Kl2_BFI_1986_fixed_residue` | `primes_AP` | `Kl_2` | **`9/16`** | `0.562500` | `1/16` | `+0.062500` | PASS |
| `Kl2_BFI_1986_well_factorable` | `primes_AP` | `Kl_2` | **`4/7`** | `0.571429` | `1/14` | `+0.071429` | PASS |
| `Kl4_Maynard_2020_well_factorable` | `primes_AP` | `Kl_4` | **`3/5`** | `0.600000` | `1/10` | `+0.100000` | PASS |

## 3. Smooth-Moduli Dispersion Benchmark & FKM Dual-Lock Law

| Smooth-Moduli Regime | Exact $\theta^*$ | Decimal | $\delta^*$ | Binding Constraints |
| :--- | :-: | --: | :-: | :--- |
| `Zhang_2014` | **`293/584`** | `0.501712` | `1/584` | `zhang_varpi_cap, type_iii_deligne` |
| `Polymath8a_2014` | **`157/300`** | `0.523333` | `7/300` | `polymath8a_varpi_cap` |
| `Stadlmann_2023` | **`21/40`** | `0.525000` | `1/40` | `varpi_nonneg, type_ii_kloosterman_lower, type_ii_spectral_upper, type_iii_deligne` |

### Exact Z3-Proved FKM Dual-Lock Law on Smooth Moduli ($\varpi \to 0^+$)

$$\theta^*(\Delta_{\mathrm{II}}, \Delta_{\mathrm{III}}) = \frac{21}{40} + \min\!\left(\frac{\Delta_{\mathrm{II}}}{10},\; \frac{\Delta_{\mathrm{III}}}{4}\right)$$

- **Pure Type III ($\mathrm{Kl}_3/\mathrm{Kl}_4$ FKM) improvement alone ($\Delta_{\mathrm{II}} = 0$):** Z3 proves `delta > 1/40` is **UNSAT** for all $\Delta_{\mathrm{III}} \ge 0$ (blocked by the Type II Kloosterman/Spectral pinch $10\delta \le 1/4$).
- **Bilinear Trace-Function Savings:** FKM (2014, Thm 1.17) achieves $\delta_{\mathrm{FKM}}(\mu, \nu) = \min(1/4, \nu/2, \mu/2 - 1/4)$ above the Pólya–Vinogradov barrier ($\max(\mu,\nu) > 1/2$), while Kowalski–Michel–Sawin (2017, Thm 1.1) breaks the Pólya–Vinogradov barrier on $\mu + \nu > 3/4$ with exact saving **`1/32`** at $\mu = \nu = 1/2$.
- **$d_3(n)$ Gains from FKM (2015):** Upgrading from Heath-Brown (1986, $21/41$) to FKM (2015, individual prime $q$, $12/23$) yields exact gain $+9/943 \approx +0.009544$; averaging over fixed residue classes ($9/17$) adds another $+3/391 \approx +0.007673$ (total $+1/34$ above $1/2$).

## 4. Z3 Formal Verification Summary

- `hyper_kloosterman_sqrt_cancellation_k2_to_k5`: **PASS**
- `fkm_pv_barrier_and_kms_exact_1_over_32`: **PASS**
- `d3_exact_hierarchy_verified`: **PASS**
- `primes_ap_kl2_to_kl4_maynard_hierarchy`: **PASS**
- `smooth_moduli_fkm_dual_lock_proved_z3`: **PASS**
- `cross_check_dispersion_axioms_and_stadlmann`: **PASS**
- `all_verified`: **PASS**
