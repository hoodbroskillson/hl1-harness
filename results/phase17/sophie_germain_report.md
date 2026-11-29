# Phase 17 Track 32: Sophie Germain Primes (`p, 2p + 1`) & Chen `2p + 1 = P_2` Certified Harman LP Report

Certifies the Chen/Wu/Harman lower-bound constant `C_SG` for `|{p <= X : 2p + 1 = P_2}| >= C_SG * 2 * C_2 * X / (log X)^2` using outward-rounded `mpmath.iv` + exact `Fraction` primal/dual Farkas 4D Harman LP (`certified_harman_lp.py`) + `HostileHarmanAuditor` (`lean_buchstab_audit.py`), alongside exact rational dual parity-barrier certificates (`net_hi < 0`) for true Sophie Germain primes (`2p + 1` prime) and a deterministic empirical audit up to `X = 200,000`.

- Total suite runtime: `2.538s`
- Outward-rounded Twin/Sophie-Germain constant `C_2` (`P = 20,000`): `[0.660148355, 0.660164862]`
- Singular series `2 * C_2`: `[1.320296710, 1.320329723]`

## 1. Certified 4D Harman LP Bounds for Sophie Germain Chen `2p + 1 = P_2`

| Regime | `theta` | `alpha` | Type II Window | Certified `C_SG` `[lo, hi]` | `C_SG * 2*C_2` `[lo, hi]` | Duality Gap | `C_SG_lo > 0`? | Farkas + Hostile Audit |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `Classical_BV_0.50` | 0.50 | 0.170 | [0.0000, 0.0000] | **[0.318887, 0.573705]** | [0.421026, 0.757480] | 0.000000 | YES | PASS |
| `BFI_Bilinear_0.52` | 0.52 | 0.140 | [0.0800, 0.4400] | **[1.233367, 1.805620]** | [1.628410, 2.384013] | 0.122804 | YES | PASS |
| `Maynard_Trilinear_0.55` | 0.55 | 0.145 | [0.0000, 0.4500] | **[1.317876, 1.831690]** | [1.739987, 2.418435] | 0.110529 | YES | PASS |

## 2. Exact Rational Dual Parity Barrier for True Sophie Germain Primes (`2p + 1` Prime)

| Regime | `theta` | `alpha` | Certified Net `[lo, hi]` | `net_hi < 0`? | Parity Barrier Cert? | Farkas + Hostile Audit |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| `Classical_BV_0.50_PrimeParity` | 0.50 | 0.08 | [-5.265784, -4.771472] | YES | PASS | PASS |
| `BFI_Bilinear_0.52_PrimeParity` | 0.52 | 0.08 | [-2.026654, -1.049591] | YES | PASS | PASS |
| `Maynard_Trilinear_0.55_PrimeParity` | 0.55 | 0.08 | [-2.034458, -1.049031] | YES | PASS | PASS |

## 3. Deterministic Empirical Audit up to `X = 200,000`

- First 12 Sophie Germain primes: `[2, 3, 5, 11, 23, 29, 41, 53, 83, 89, 113, 131]`

| `X` | `pi(X)` | Sophie Germain `2p+1` Prime | Chen `2p+1 = P_2` | Hardy-Littlewood `2*C_2*X/(log X)^2` | `pi_SG / HL` | `P2_SG / HL` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 168 | 37 | 97 | 27.67 | 1.3372 | 3.5057 |
| 10,000 | 1,229 | 190 | 595 | 155.64 | 1.2208 | 3.8229 |
| 50,000 | 5,133 | 670 | 2,241 | 563.91 | 1.1881 | 3.9740 |
| 100,000 | 9,592 | 1,171 | 3,999 | 996.11 | 1.1756 | 4.0146 |
| 200,000 | 17,984 | 2,058 | 7,212 | 1772.37 | 1.1612 | 4.0691 |
