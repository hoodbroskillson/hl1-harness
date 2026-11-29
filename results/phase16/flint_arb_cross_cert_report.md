# Phase 16B Track 16: FLINT/Arb & `mpmath.iv` Cross-Certification Report

## Environment & Backend Summary

- **Mode:** `full`
- **`python-flint` Installed:** `False`
- **Requested Backend:** `auto`
- **Active Backend:** `iv`
- **Targets Passed:** **10 / 10** (`all_passed = True`)
- **Total Runtime:** `136.22 s`

## Cross-Certification Results Matrix

| Target ID | Regime | Gap | $k$ | Diameter Bound | Threshold | Certified $M_{\text{lo}}$ | $M_{\text{hi}}$ | Backend | Time (s) | Status |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `H2_BV_30634` | Classical BV (theta < 1/2) | `H_2` | `3,409` | `30,634` | `>8.0` | `8.000071` | `8.000071` | `iv` | `66.22` | **PASS** |
| `H2_BV_30606_3FEAT` | Classical BV (theta < 1/2) | `H_2` | `3,406` | `30,606` | `>8.0` | `8.000227` | `8.000227` | `iv_3feat (3-feature)` | `16.44` | **PASS** |
| `H3_BV_2623238` | Classical BV (theta < 1/2) | `H_3` | `196,500` | `2,623,238` | `>12.0` | `12.000226` | `12.000226` | `iv` | `18.48` | **PASS** |
| `H4_BV_202117076` | Classical BV (theta < 1/2) | `H_4` | `11,030,000` | `202,117,076` | `>16.0` | `16.000049` | `16.000049` | `iv` | `6.34` | **PASS** |
| `H5_BV_13792200895` | Classical BV (theta < 1/2) | `H_5` | `612,500,000` | `13,792,200,895` | `>20.0` | `20.000568` | `20.000568` | `iv` | `7.01` | **PASS** |
| `H6_BV_912763750397` | Classical BV (theta < 1/2) | `H_6` | `34,200,000,000` | `912,763,750,397` | `>24.0` | `24.001653` | `24.001653` | `iv` | `8.84` | **PASS** |
| `H2_EH_270` | Elliott-Halberstam (theta < 1) | `H_2` | `54` | `270` | `>4.0` | `4.009239` | `4.009239` | `iv` | `2.01` | **PASS** |
| `H3_EH_3210` | Elliott-Halberstam (theta < 1) | `H_3` | `445` | `3,210` | `>6.0` | `6.000577` | `6.000577` | `iv` | `2.77` | **PASS** |
| `H4_EH_31890` | Elliott-Halberstam (theta < 1) | `H_4` | `3,465` | `31,890` | `>8.0` | `8.000818` | `8.000818` | `iv` | `3.50` | **PASS** |
| `H5_EH_297280` | Elliott-Halberstam (theta < 1) | `H_5` | `26,370` | `297,280` | `>10.0` | `10.000297` | `10.000297` | `iv` | `4.60` | **PASS** |

## Reproducibility Commands

```bash
# Fast local / CI cross-certification (auto-selects flint if installed, else mpmath.iv)
uv run python scripts/flint_arb_cross_certify.py --quick

# Full 10-target FLINT/Arb cross-certification (CI flint-arb-verify job)
uv run --extra dev --with python-flint==0.8.0 python scripts/flint_arb_cross_certify.py --full --backend flint --write-report
```
