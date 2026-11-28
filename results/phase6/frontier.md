# HL1 Certified Frontier & Obstruction Report

- **Generated:** `2026-11-28T16:14:25.094423+00:00`
- **Certified Witnesses:** 8 / 8 verified
- **Best $M_k$:** `16.000001`
- **Best Implied BV Gap ($M_k > 4$):** `2820`
- **Best Implied EH Gap ($M_k > 2$):** `12`
- **Recorded Obstructions:** 6

## Certified $M_k$ / $H(k)$ Frontier

| k | Best M_k | Exact M_k | Ansatz | Diameter H(k) | BV Gap (M_k > 4) | EH Gap (M_k > 2) | Witness ID |
| ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 5 | 2.005879 | `3796314771752660027565631355815981621673165395667757488603022089709353377566608377707647659621342363152170937948180092473/1892593755021182152721854784347057623973358843102094943811697440261099864433917605599296386098395382866395777882183040669` | `high_precision` | 12 | — | 12 | `1264a3c049929dc8` |
| 385 | 4.000764 | `4000763727/1000000000` | `separable_product_chernoff` | 2820 | 2820 | 2820 | `162acbcdacd5f793` |
| 3560 | 6.000215 | `3000107353/500000000` | `separable_product_chernoff` | 34930 | 34930 | 34930 | `89880b91d5dd6954` |
| 29158 | 8.000016 | `8000016149/1000000000` | `separable_product_chernoff` | 351166 | 351166 | 351166 | `ec26ca5543c6007b` |
| 1772604 | 12.000001 | `480000033/40000000` | `separable_product_chernoff` | 29050680 | 29050680 | 29050680 | `d48ecc2920aad675` |
| 109257179 | 16.000001 | `3200000111/200000000` | `separable_product_chernoff` | 2398660268 | 2398660268 | 2398660268 | `170a28ccaceab989` |

## Obstruction Taxonomy

| Category | Count | Share |
| --- | ---: | ---: |
| `harman_buchstab_deficit` | 3 | 50.0% |
| `dichotomy_gap` | 2 | 33.3% |
| `parity_blind_weight` | 1 | 16.7% |

## Recent Obstructions

| Timestamp | Claim | Category | Obstruction |
| --- | --- | --- | --- |
| `2026-11-28T15:37:33.520594+00:00` | `heath_brown_1983_vs_siegel_walfisz_gap` | `dichotomy_gap` | DICHOTOMY GAP DETECTED: domain is not covered by Case A union Case B; uncovered witness = {'siegel_exp': 2.0, 'pretentious_dist': 0.0, 'theta_nonpret': 0.5, 'type_ii_width': 0.0}. \| CASE A SOUND: Case A guarantees siegel_exp >= 3.0 (satisfies Heath-Brown 1983 threshold). \| CASE B FEASIBLE: non-pretentious hypotheses and conclusions are satisfiable; witness = {'siegel_exp': 0.0, 'pretentious_dist': 0.0, 'theta_nonpret': 0.75, 'type_ii_width': 0.5}. |
| `2026-11-28T15:37:33.495079+00:00` | `twin_primes_naive_BV` | `harman_buchstab_deficit` | Initial linear sieve S(A, x^0.1000) with theta=0.5000: s=5.0000, f(s)=0.998242, main_term_density=5.604723. \| BUCHSTAB DEFICIT: net_lower_bound=-3.624467, deficit_to_zero=3.624467. |
| `2026-11-28T15:36:41.191660+00:00` | `twin_primes_type_ii_0.200_0.400` | `harman_buchstab_deficit` | Initial linear sieve S(A, x^0.1000) with theta=0.5000: s=5.0000, f(s)=0.998242, main_term_density=5.604723. \| BUCHSTAB DEFICIT: net_lower_bound=-2.222660, deficit_to_zero=2.222660. |
| `2026-11-28T15:36:40.142287+00:00` | `twin_primes_naive_BV` | `harman_buchstab_deficit` | Initial linear sieve S(A, x^0.1000) with theta=0.5000: s=5.0000, f(s)=0.998242, main_term_density=5.604723. \| BUCHSTAB DEFICIT: net_lower_bound=-3.624467, deficit_to_zero=3.624467. |
| `2026-11-28T15:36:24.085328+00:00` | `heath_brown_1983_vs_siegel_walfisz_gap` | `dichotomy_gap` | DICHOTOMY GAP DETECTED: domain is not covered by Case A union Case B; uncovered witness = {'siegel_exp': 2.0, 'pretentious_dist': 0.0, 'theta_nonpret': 0.5, 'type_ii_width': 0.0}. \| CASE A SOUND: Case A guarantees siegel_exp >= 3.0 (satisfies Heath-Brown 1983 threshold). \| CASE B FEASIBLE: non-pretentious hypotheses and conclusions are satisfiable; witness = {'siegel_exp': 0.0, 'pretentious_dist': 0.0, 'theta_nonpret': 0.75, 'type_ii_width': 0.5}. |
| `2026-11-28T14:08:55.394486+00:00` | `parity_selberg_linear_sieve_[0, 2]` | `parity_blind_weight` | PARITY-BLIND WEIGHT: normalized even/odd rough enrichment = 1.0007 (raw=0.7371, baseline=0.7365, within 0.25 of 1.0). The weight 'selberg_linear_sieve' cannot distinguish zero-prime even-Omega composites from odd-Omega numbers. |
