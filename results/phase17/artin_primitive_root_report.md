# Phase 17 Track 23: Artin's Primitive Root Conjecture — Hooley (GRH) & Heath-Brown (1986) Certified Sieve Lab

## 1. Outward-Rounded `mpmath.iv` Artin Constant Certificate

Using the exact Euler-product acceleration identity
$$A = \prod_p \left(1 - \frac{1}{p(p-1)}\right) = \frac{1}{\zeta(2)\zeta(3)} \prod_p \left(1 - \frac{p^2 + p - 1}{(p-1)^2(p+1)(p^3 - 1)}\right)$$
with head cutoff $P = 10,000$ (1,229 primes) and elementary tail bound $\le 1/(3(P-1)^3) \approx 3.334333533e-13$:

- **Certified Lower Bound (`artin_lo`):** `0.3739558136190905542227271`
- **Certified Upper Bound (`artin_hi`):** `0.3739558136192152435636619`
- **Enclosure Width:** `1.247e-13` (`dps = 50`)

## 2. Exact Hooley (1967, GRH) Densities vs. Empirical Audit ($p \le 50{,}000$)

Total primes audited: $\pi(50,000) = 5,133$.
Heath-Brown `{2, 3, 5}` union coverage: **3,837 / 5,133** (**74.75%** of primes $p \le 50,000$ have at least one of $\{2, 3, 5\}$ as a primitive root).

| Base $a$ | $a_0^h$ | Core $a_1$ | Entangled ($a_1 \equiv 1 \pmod 4$) | Exact $\delta(a)/A$ | Certified Hooley $\delta(a)$ | Empirical $\pi_a(50\text{k})/\pi(50\text{k})$ | $|\text{Err}|$ |
| ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `2` | `$2^{1}$` | `2` | `False` | `1` | `0.373956` | `0.374635` (`1,923`) | `0.00068` |
| `3` | `$3^{1}$` | `3` | `False` | `1` | `0.373956` | `0.378531` (`1,943`) | `0.00458` |
| `5` | `$5^{1}$` | `5` | `True` | `20/19` | `0.393638` | `0.393922` (`2,022`) | `0.00028` |
| `6` | `$6^{1}$` | `6` | `False` | `1` | `0.373956` | `0.377362` (`1,937`) | `0.00341` |
| `7` | `$7^{1}$` | `7` | `False` | `1` | `0.373956` | `0.373076` (`1,915`) | `0.00088` |
| `10` | `$10^{1}$` | `10` | `False` | `1` | `0.373956` | `0.379310` (`1,947`) | `0.00535` |
| `13` | `$13^{1}$` | `13` | `True` | `156/155` | `0.376368` | `0.376973` (`1,935`) | `0.00060` |
| `21` | `$21^{1}$` | `21` | `True` | `204/205` | `0.372132` | `0.381843` (`1,960`) | `0.00971` |
| `-3` | `$-3^{1}$` | `-3` | `True` | `6/5` | `0.448747` | `0.450224` (`2,311`) | `0.00148` |
| `4` | `$2^{2}$` | `2` | `False` | `0` | `0.000000` | `0.000000` (`0`) | `0.00000` |
| `8` | `$2^{3}$` | `2` | `False` | `3/5` | `0.224373` | `0.224430` (`1,152`) | `0.00006` |
| `-27` | `$-3^{3}$` | `-3` | `True` | `6/5` | `0.448747` | `0.450224` (`2,311`) | `0.00148` |

## 3. Formal Z3 + Exact `Fraction` Gupta–Murty / Heath-Brown Sieve Certification

Exact analytic threshold combining Heath-Brown's $k$-prime subgroup bound $(1 - \beta)(1 + 1/k) < 1$ with linear lower-bound sieve positivity $s = \theta / \beta > 2 \implies f(s) > 0$:
$$\theta > \frac{2}{k + 1}.$$

| $k$ Primes | Regime | $\theta_{\text{cap}}$ | Req. $\theta >$ | Z3 Status | Witness $(\beta, \theta)$ | $s = \theta/\beta$ | Subgroup Exp. | Outward-Rounded $f(s)_{\text{lo}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `Elliott_Halberstam` | `1` | `1` | `UNSAT (BLOCKED)` | — | — | — | — |
| `2` | `Classical_BV` | `1/2` | `2/3` | `UNSAT (BLOCKED)` | — | — | — | — |
| `2` | `BFI_Fouvry_Iwaniec` | `4/7` | `2/3` | `UNSAT (BLOCKED)` | — | — | — | — |
| `3` | `Classical_BV_strict` | `1/2` | `1/2` | `UNSAT (BLOCKED)` | — | — | — | — |
| `3` | `BFI_0.52` | `13/25` | `1/2` | **SAT (CERTIFIED)** | `(51/200, 13/25)` | `104/51` | `149/150` | `0.067194` |
| `3` | `BFI_Fouvry_Iwaniec_4_7` | `4/7` | `1/2` | **SAT (CERTIFIED)** | `(15/56, 4/7)` | `32/15` | `41/42` | `0.208992` |
| `4` | `Classical_BV` | `1/2` | `2/5` | **SAT (CERTIFIED)** | `(9/40, 1/2)` | `20/9` | `31/32` | `0.321668` |

### Key Structural Takeaway
- For $k = 1$ (classical Artin for a single prime like `2`), $\theta > 1$ is required — **UNSAT** even under Elliott–Halberstam.
- For $k = 2$ (a pair like `{2, 3}`), $\theta > 2/3$ is required — **UNSAT** under both classical BV ($1/2$) and BFI ($4/7$).
- For $k = 3$ (**Heath-Brown 1986**, `{2, 3, 5}`), $\theta > 1/2$ is required — razor-edge **UNSAT** under strict $\theta \le 1/2$, and **CERTIFIED SAT** under Bombieri–Friedlander–Iwaniec / Fouvry–Iwaniec ($\theta = 13/25 = 0.52$ or $4/7$) with strictly positive outward-rounded linear-sieve constant $f(s)_{\text{lo}} > 0$!
- For $k = 4$ (4 multiplicatively independent primes), $\theta > 2/5$ suffices — **CERTIFIED SAT** even under classical Bombieri–Vinogradov ($\theta = 1/2$).
