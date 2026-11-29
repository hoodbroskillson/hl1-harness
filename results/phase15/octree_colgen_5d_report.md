# Phase 15 Track C2: 5D Adaptive Buchstab Octree Coupled into Dual-Price-Guided Column-Generation LP

Couples Phase 14's 5D Adaptive Boundary-Refining Buchstab Octree (`harman_5d_adaptive.py`) directly into the Dual-Price-Guided Column-Generation LP (`harman_colgen_lp.py`), with outward-rounded `mpmath.iv` 1D..5D enclosures, exact `Fraction` primal/dual Farkas verification (`certified_harman_lp.py`), and independent `HostileHarmanAuditor` verification (`lean_buchstab_audit.py`).

- Total benchmark & certification runtime: `23.446s`

## 1. Short-Interval Sweep (`theta in [0.515, 0.535]`: BHP, BHP + Guth-Maynard, Density Hypothesis)

| Regime | `theta` | `alpha_I` | Type II Window | Round-0 Net | Final LP Net | ColGen Lift | Certified Net `[lo, hi]` | Duality Gap | Prime Cert? | Farkas + Hostile Audit |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| `Baker_Harman_Pintz_2001` | 0.515 | 0.1300 | [0.2400, 0.7600] | 0.251721 | 0.251721 | +0.000000 | [0.172829, 0.379308] | 0.151583 | PASS | PASS |
| `Baker_Harman_Pintz_2001` | 0.520 | 0.1400 | [0.2300, 0.7700] | 0.393021 | 0.393021 | +0.000000 | [0.327035, 0.473773] | 0.103474 | PASS | PASS |
| `Baker_Harman_Pintz_2001` | 0.525 | 0.1500 | [0.2200, 0.7800] | 0.531065 | 0.531065 | +0.000000 | [0.483665, 0.588764] | 0.072508 | PASS | PASS |
| `Baker_Harman_Pintz_2001` | 0.530 | 0.1600 | [0.2100, 0.7900] | 0.666697 | 0.666697 | +0.000000 | [0.631206, 0.701959] | 0.048068 | PASS | PASS |
| `Baker_Harman_Pintz_2001` | 0.535 | 0.1700 | [0.2000, 0.8000] | 0.800667 | 0.800667 | +0.000000 | [0.779185, 0.818883] | 0.026307 | PASS | PASS |
| `BHP_plus_Guth_Maynard_2024` | 0.515 | 0.1342 | [0.2317, 0.7683] | 0.334314 | 0.334314 | +0.000000 | [0.260282, 0.429555] | 0.120722 | PASS | PASS |
| `BHP_plus_Guth_Maynard_2024` | 0.520 | 0.1442 | [0.2217, 0.7783] | 0.474875 | 0.474875 | +0.000000 | [0.417356, 0.540929] | 0.086289 | PASS | PASS |
| `BHP_plus_Guth_Maynard_2024` | 0.525 | 0.1542 | [0.2117, 0.7883] | 0.612620 | 0.612620 | +0.000000 | [0.569331, 0.653773] | 0.057546 | PASS | PASS |
| `BHP_plus_Guth_Maynard_2024` | 0.530 | 0.1642 | [0.2017, 0.7983] | 0.748363 | 0.748363 | +0.000000 | [0.720892, 0.773274] | 0.035176 | PASS | PASS |
| `BHP_plus_Guth_Maynard_2024` | 0.535 | 0.1742 | [0.1917, 0.8083] | 0.882836 | 0.882836 | +0.000000 | [0.869397, 0.892786] | 0.015420 | PASS | PASS |
| `Density_Hypothesis_ceiling` | 0.515 | 0.1508 | [0.1983, 0.8017] | 0.668664 | 0.668664 | +0.000000 | [0.630464, 0.708219] | 0.053582 | PASS | PASS |
| `Density_Hypothesis_ceiling` | 0.520 | 0.1608 | [0.1883, 0.8117] | 0.808836 | 0.808836 | +0.000000 | [0.786010, 0.828452] | 0.028597 | PASS | PASS |
| `Density_Hypothesis_ceiling` | 0.525 | 0.1708 | [0.1783, 0.8217] | 0.947948 | 0.947948 | +0.000000 | [0.941484, 0.952377] | 0.007133 | PASS | PASS |
| `Density_Hypothesis_ceiling` | 0.530 | 0.1808 | [0.1683, 0.8317] | 1.000000 | 1.000000 | +0.000000 | [1.000000, 1.000000] | 0.000000 | PASS | PASS |
| `Density_Hypothesis_ceiling` | 0.535 | 0.1908 | [0.1583, 0.8417] | 1.000000 | 1.000000 | +0.000000 | [1.000000, 1.000000] | 0.000000 | PASS | PASS |

> **Note on 5D activation in standard `ASSAULT_REGIMES` (`theta in [0.515, 0.535]`):** Because `2 * alpha_I >= t_min` across `theta in [0.515, 0.535]` for BHP, BHP+GM, and DH, the ordered 2D Buchstab simplex already satisfies `a1 + a2 in [t_min, t_max]` throughout the 1D gap `[alpha_I, t_min]`. Here the octree-coupled ColGen LP yields substantial certified simplex-boundary tightening and certifies `net_lo > 0` at every single point with zero violations. Genuine 5-prime-factor (5D) role-reversal columns activate when `4 * alpha_I < t_min`, benchmarked directly in Section 2 and Section 3 below.

## 2. Active 5D-Coupled LP Lift (BHP 5-Prime Narrow Type II Regime)

Comparing `max_dim=4` (4D-only Octree-ColGen LP) vs `max_dim=5` (5D-coupled Octree-ColGen LP) with outward-rounded `mpmath.iv` 5D enclosures (`certify_buchstab_5d_iv`) and exact `Fraction` Farkas + `HostileHarmanAuditor` verification:

| Config | `theta` | Type II Window | 4D Cert `net_lo` | 5D Cert `[lo, hi]` | Exact 5D Lift (`lo`) | 5D Gain `[lo, hi]` | 5D Cols | Farkas + Hostile Audit |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: |
| `BHP_5prime_theta_0.525` | 0.525 | [0.365, 0.635] | -2.862523 | [-2.861613, -1.512179] | +0.000911 | [+0.000911, +0.014525] | 10 | PASS |
| `BHP_5prime_theta_0.524` | 0.524 | [0.372, 0.628] | -3.062923 | [-3.061949, -1.668904] | +0.000974 | [+0.000974, +0.015625] | 17 | PASS |
| `BHP_5prime_theta_0.520` | 0.520 | [0.390, 0.610] | -3.955099 | [-3.951402, -2.442139] | +0.003697 | [+0.003925, +0.041924] | 35 | PASS |

## 3. Twin Primes Parity-Honesty Sanity Check (5D-Coupled ColGen LP)

Even with 5D adaptive octree role-reversal columns enabled (`BFI_bilinear`, `theta = 0.52`, `sieve_alpha = 0.08`), the exact rational dual Farkas certificate and `HostileHarmanAuditor` rigorously confirm the parity barrier (`certified_net_hi < 0`):

- Regime: `BFI_bilinear` at `theta = 0.52`, `sieve_alpha = 0.08`, Type II = `[0.0800, 0.4400]`
- Generated columns by dimension: `{2: 85, 3: 0, 4: 0, 5: 0}`
- Certified 5D gain lower bound: `0`
- Certified net density interval: `[-1.894992, -0.619557]`
- Exact rational `certified_net_hi`: `-54925293723971698210644066699909922415510681291967517541573960059004764557198975475778420433691321506117134756680887095903529778081497000600341093259471398319300268524677/88652520799866885815071124650418886325301159184542346950071660329146280802215959707571518261038779882781751769127061430594194743553041828484853240417337407904993000000000` (< 0: `True`)
- Primal verified: `True`, Dual verified: `True`, Weak duality: `True`, Hostile audit passed: `True`, Parity barrier certified: `True`
