//! Phase 13 ("Ultra Instinct Speedup"): Rust PyO3 / rayon Bit-Packed Sutherland Sieve
//! and Incremental `hit_count` Tabu Polisher.
//!
//! Architecture:
//!   1. Precomputed `u64` bit-packed wheel for small primes {2, 3, 5, 7, 11}
//!      (period 2,310; `lcm(2310, 64) = 73,920` bits = 1,155 `u64` words = ~9.2 KB,
//!      fitting comfortably in L1 data cache).
//!   2. L1-cache-tiled `u64` bitset sieving (`L1_TILE_WORDS = 4096` -> 32 KB per tile)
//!      with hardware `u64::count_ones()` popcount pre-checks and `trailing_zeros()`
//!      survivor extraction.
//!   3. `rayon` parallel batch sweeping across `(W, x_min, cutoff)` configurations.
//!   4. Incremental `hit_count: Vec<u16>` tabu + simulated-annealing residue-swap
//!      polisher with O(W/p) strided updates.

use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;

/// Small-prime wheel: primes {2, 3, 5, 7, 11}, product M = 2,310.
const WHEEL_PRIMES: [usize; 5] = [2, 3, 5, 7, 11];
/// Exact bit period `lcm(2310, 64) = 73,920` bits.
const WHEEL_BIT_PERIOD: usize = 73_920;
/// Exact `u64` word period `73,920 / 64 = 1,155` words (~9.24 KB).
const WHEEL_WORD_PERIOD: usize = WHEEL_BIT_PERIOD / 64;
/// L1-cache tile size in `u64` words (4,096 words = 32 KB = 262,144 bits).
const L1_TILE_WORDS: usize = 4_096;
const L1_TILE_BITS: usize = L1_TILE_WORDS * 64;

/// Return value for a single Sutherland sweep:
/// `(diameter, best_tuple_normalized, chosen_residue, win_start, win_end)`.
pub type SingleSweepTuple = (i64, Vec<i64>, Vec<i32>, i64, i64);

/// Return value for a parallel batch sweep:
/// `(diameter, best_tuple_normalized, chosen_residue, win_start, win_end, width, x_min, cutoff)`.
pub type BatchSweepTuple = (i64, Vec<i64>, Vec<i32>, i64, i64, usize, i64, usize);

/// Return value for incremental tabu polishing:
/// `(diameter, best_tuple_normalized, chosen_residue, swaps_evaluated, swaps_accepted)`.
pub type TabuPolishTuple = (i64, Vec<i64>, Vec<i32>, usize, usize);

/// Deterministic Sieve of Eratosthenes returning all primes `<= limit`.
fn primes_up_to(limit: usize) -> Vec<usize> {
    if limit < 2 {
        return Vec::new();
    }
    let mut is_prime = vec![true; limit + 1];
    is_prime[0] = false;
    is_prime[1] = false;
    let mut p = 2usize;
    while p * p <= limit {
        if is_prime[p] {
            let mut m = p * p;
            while m <= limit {
                is_prime[m] = false;
                m += p;
            }
        }
        p += 1;
    }
    let mut out = Vec::with_capacity(limit / 2);
    for (n, &flag) in is_prime.iter().enumerate() {
        if flag {
            out.push(n);
        }
    }
    out
}

/// Build the periodic 1,155-word `u64` alive bitset for `{2, 3, 5, 7, 11}`.
fn build_wheel_u64() -> Vec<u64> {
    let mut words = vec![!0u64; WHEEL_WORD_PERIOD];
    for &p in &WHEEL_PRIMES {
        let mut idx = 0usize;
        while idx < WHEEL_BIT_PERIOD {
            words[idx >> 6] &= !(1u64 << (idx & 63));
            idx += p;
        }
    }
    words
}

/// Tile the `u64` small-prime wheel onto `[x_min, x_min + length - 1]` with bit-level shift.
fn tile_wheel_u64(length: usize, x_min: i64, wheel: &[u64]) -> Vec<u64> {
    let n_words = (length + 63) / 64;
    let mut out = vec![0u64; n_words];
    if n_words == 0 {
        return out;
    }

    let bit_offset = x_min.rem_euclid(WHEEL_BIT_PERIOD as i64) as usize;
    let word_shift = bit_offset >> 6;
    let intra_shift = bit_offset & 63;

    if intra_shift == 0 {
        for i in 0..n_words {
            out[i] = wheel[(word_shift + i) % WHEEL_WORD_PERIOD];
        }
    } else {
        let inv_shift = 64 - intra_shift;
        for i in 0..n_words {
            let lo = wheel[(word_shift + i) % WHEEL_WORD_PERIOD];
            let hi = wheel[(word_shift + i + 1) % WHEEL_WORD_PERIOD];
            out[i] = (lo >> intra_shift) | (hi << inv_shift);
        }
    }

    let rem_bits = length & 63;
    if rem_bits != 0 {
        let tail_mask = (1u64 << rem_bits) - 1;
        out[n_words - 1] &= tail_mask;
    }
    out
}

/// Hardware-accelerated `u64` popcount over a bitset slice.
#[inline]
fn popcount_u64(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// L1-cache-tiled `u64` bitset sieving for primes `primes[start_idx..cutoff_idx]`
/// eliminating residue `0 (mod p)` across `[x_min, x_min + length - 1]`.
fn sieve_bitset_l1_tiled(
    words: &mut [u64],
    length: usize,
    x_min: i64,
    primes: &[usize],
    start_idx: usize,
    cutoff_idx: usize,
) {
    if start_idx >= cutoff_idx || length == 0 {
        return;
    }
    let slice_primes = &primes[start_idx..cutoff_idx];

    let mut tile_bit_start = 0usize;
    while tile_bit_start < length {
        let tile_bit_end = (tile_bit_start + L1_TILE_BITS).min(length);
        let tile_x_min = x_min + tile_bit_start as i64;

        for &p in slice_primes {
            let p_i64 = p as i64;
            let first_offset = (-tile_x_min).rem_euclid(p_i64) as usize;
            let mut bit_idx = tile_bit_start + first_offset;
            while bit_idx < tile_bit_end {
                words[bit_idx >> 6] &= !(1u64 << (bit_idx & 63));
                bit_idx += p;
            }
        }

        tile_bit_start = tile_bit_end;
    }
}

/// Extract surviving integers from a `u64` bitset using `trailing_zeros()` bit-scanning.
fn extract_survivors_u64(words: &[u64], x_min: i64, approx_count: usize) -> Vec<i64> {
    let mut survivors = Vec::with_capacity(approx_count);
    for (word_idx, &word_val) in words.iter().enumerate() {
        let mut w = word_val;
        let base = (word_idx << 6) as i64;
        while w != 0 {
            let tz = w.trailing_zeros() as i64;
            survivors.push(x_min + base + tz);
            w &= w - 1;
        }
    }
    survivors
}

/// Core Sutherland sweep:
///   - Phase 1: L1-tiled `u64` bitset sieving for `p <= cutoff` (with wheel for `{2,3,5,7,11}`).
///   - Phase 2: Greedy minimum-hit residue elimination for `cutoff < p <= k`.
///   - Sliding k-window scan for minimum diameter.
fn run_sutherland_sweep_core(
    k: usize,
    window_w: usize,
    x_min: i64,
    cutoff: usize,
    primes: &[usize],
    wheel: &[u64],
) -> Option<SingleSweepTuple> {
    if k < 2 || window_w == 0 {
        return None;
    }
    let length = window_w + 1;
    let cutoff_idx = primes.partition_point(|&p| p <= cutoff);

    // Phase 1: Initialize bitset (wheel-tiled if cutoff >= 11, else all-ones).
    let (mut words, start_idx) = if cutoff >= 11 {
        let w = tile_wheel_u64(length, x_min, wheel);
        let wheel_idx = primes.partition_point(|&p| p <= 11);
        (w, wheel_idx)
    } else {
        let n_words = (length + 63) / 64;
        let mut w = vec![!0u64; n_words];
        let rem_bits = length & 63;
        if rem_bits != 0 && !w.is_empty() {
            w[n_words - 1] = (1u64 << rem_bits) - 1;
        }
        (w, 0)
    };

    sieve_bitset_l1_tiled(&mut words, length, x_min, primes, start_idx, cutoff_idx);

    let alive_count = popcount_u64(&words);
    if alive_count < k {
        return None;
    }

    let mut arr = extract_survivors_u64(&words, x_min, alive_count);
    let n_primes = primes.len();
    let mut chosen = vec![0i32; n_primes];

    // Reusable residue-count scratch buffer for Phase 2 greedy elimination.
    let max_p = primes.last().copied().unwrap_or(2);
    let mut counts = vec![0usize; max_p];
    let mut next_arr = Vec::with_capacity(arr.len());

    for i in cutoff_idx..n_primes {
        let p = primes[i];
        let p_i64 = p as i64;
        counts[..p].fill(0);

        for &val in &arr {
            let r = val.rem_euclid(p_i64) as usize;
            counts[r] += 1;
        }

        let mut best_r = 0usize;
        let mut min_hits = counts[0];
        for r in 1..p {
            let c = counts[r];
            if c < min_hits {
                min_hits = c;
                best_r = r;
                if min_hits == 0 {
                    break;
                }
            }
        }
        chosen[i] = best_r as i32;

        if min_hits == 0 {
            continue;
        }
        if arr.len() - min_hits < k {
            return None;
        }

        next_arr.clear();
        let best_r_i64 = best_r as i64;
        for &val in &arr {
            if val.rem_euclid(p_i64) != best_r_i64 {
                next_arr.push(val);
            }
        }
        std::mem::swap(&mut arr, &mut next_arr);
    }

    if arr.len() < k {
        return None;
    }

    // Scan all contiguous k-windows for minimum diameter.
    let mut best_pos = 0usize;
    let mut best_diam = arr[k - 1] - arr[0];
    for pos in 1..=(arr.len() - k) {
        let d = arr[pos + k - 1] - arr[pos];
        if d < best_diam {
            best_diam = d;
            best_pos = pos;
        }
    }

    let win_start = arr[best_pos];
    let win_end = arr[best_pos + k - 1];
    let normalized: Vec<i64> = arr[best_pos..best_pos + k]
        .iter()
        .map(|&v| v - win_start)
        .collect();

    Some((best_diam, normalized, chosen, win_start, win_end))
}

/// Deterministic xorshift64* PRNG for simulated annealing acceptance without external crates.
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Incremental `hit_count: Vec<u16>` tabu + simulated-annealing polisher.
#[pyfunction]
#[pyo3(signature = (k, width, x_min, cutoff, chosen_residue, max_steps=24, n_boundary_primes=16, seed=42))]
fn tabu_polish_rs(
    k: usize,
    width: usize,
    x_min: i64,
    cutoff: usize,
    mut chosen_residue: Vec<i32>,
    max_steps: usize,
    n_boundary_primes: usize,
    seed: u64,
) -> PyResult<TabuPolishTuple> {
    let primes = primes_up_to(k);
    let n_primes = primes.len();
    let length = width + 1;

    if chosen_residue.len() != n_primes {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "chosen_residue length must equal pi(k)",
        ));
    }

    let mut hit_count = vec![0u16; length];
    for i in 0..n_primes {
        let p = primes[i];
        let r = chosen_residue[i] as i64;
        let mut idx = (r - x_min).rem_euclid(p as i64) as usize;
        while idx < length {
            hit_count[idx] += 1;
            idx += p;
        }
    }

    let mut survivors: Vec<i64> = Vec::with_capacity(length / 4);
    for (idx, &hc) in hit_count.iter().enumerate() {
        if hc == 0 {
            survivors.push(x_min + idx as i64);
        }
    }
    if survivors.len() < k {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "initial state has fewer than k survivors",
        ));
    }

    let scan_best = |vals: &[i64]| -> (i64, usize) {
        let mut bp = 0usize;
        let mut bd = vals[k - 1] - vals[0];
        for pos in 1..=(vals.len() - k) {
            let d = vals[pos + k - 1] - vals[pos];
            if d < bd {
                bd = d;
                bp = pos;
            }
        }
        (bd, bp)
    };

    let (init_diam, init_pos) = scan_best(&survivors);
    let mut current_diam = init_diam;
    let mut current_win_start = survivors[init_pos];
    let mut current_win_end = survivors[init_pos + k - 1];

    let mut best_diam = init_diam;
    let mut best_tuple: Vec<i64> = survivors[init_pos..init_pos + k]
        .iter()
        .map(|&v| v - current_win_start)
        .collect();
    let mut best_chosen = chosen_residue.clone();

    let cutoff_idx = primes.partition_point(|&p| p <= cutoff);
    let half = (n_boundary_primes / 2).max(1);
    let lo_i = cutoff_idx.saturating_sub(half);
    let hi_i = (lo_i + n_boundary_primes).min(n_primes);
    let mut candidates: Vec<usize> = (lo_i..hi_i).collect();
    for small_i in 0..n_primes.min(6) {
        if !candidates.contains(&small_i) {
            candidates.push(small_i);
        }
    }

    let mut rng = XorShift64::new(seed);
    let mut tabu_until: HashMap<(usize, i32), usize> = HashMap::new();
    let tabu_tenure = 12usize;
    let mut temp = 4.0f64;
    let cooling_rate = 0.96f64;
    let top_alt = 4usize;

    let mut swaps_evaluated = 0usize;
    let mut swaps_accepted = 0usize;
    let max_p = primes.last().copied().unwrap_or(2);
    let mut win_counts = vec![0usize; max_p];
    let mut cand_vals: Vec<i64> = Vec::with_capacity(length / 3);
    let mut surv_try: Vec<i64> = Vec::with_capacity(length / 3);

    if !candidates.is_empty() && max_steps > 0 {
        let n_cand = candidates.len();
        for step in 1..=max_steps {
            let prime_idx = candidates[(step - 1) % n_cand];
            let p = primes[prime_idx];
            let p_i64 = p as i64;
            let old_r = chosen_residue[prime_idx];
            let old_start = (old_r as i64 - x_min).rem_euclid(p_i64) as usize;

            // O(W/p) strided decrement.
            let mut idx = old_start;
            while idx < length {
                hit_count[idx] -= 1;
                idx += p;
            }

            cand_vals.clear();
            win_counts[..p].fill(0);
            for (i, &hc) in hit_count.iter().enumerate() {
                if hc == 0 {
                    let v = x_min + i as i64;
                    cand_vals.push(v);
                    if v >= current_win_start && v <= current_win_end {
                        win_counts[v.rem_euclid(p_i64) as usize] += 1;
                    }
                }
            }

            if cand_vals.len() < k {
                let mut restore = old_start;
                while restore < length {
                    hit_count[restore] += 1;
                    restore += p;
                }
                temp *= cooling_rate;
                continue;
            }

            let mut order: Vec<usize> = (0..p).collect();
            order.sort_by_key(|&r| win_counts[r]);

            let mut best_r_cand: i32 = -1;
            let mut best_d_cand: i64 = i64::MAX;
            let mut best_win_start_cand = 0i64;
            let mut best_win_end_cand = 0i64;
            let mut best_win_slice: Vec<i64> = Vec::new();

            let mut tested = 0usize;
            for r_try in order {
                let r_i32 = r_try as i32;
                if r_i32 == old_r {
                    continue;
                }
                tested += 1;
                if tested > top_alt {
                    break;
                }

                swaps_evaluated += 1;
                let r_i64 = r_try as i64;
                surv_try.clear();
                for &v in &cand_vals {
                    if v.rem_euclid(p_i64) != r_i64 {
                        surv_try.push(v);
                    }
                }
                if surv_try.len() < k {
                    continue;
                }

                let (d_try, pos) = scan_best(&surv_try);
                let is_tabu = tabu_until
                    .get(&(prime_idx, r_i32))
                    .copied()
                    .unwrap_or(0)
                    > step;
                if is_tabu && d_try >= best_diam {
                    continue;
                }

                if d_try < best_d_cand {
                    best_d_cand = d_try;
                    best_r_cand = r_i32;
                    best_win_start_cand = surv_try[pos];
                    best_win_end_cand = surv_try[pos + k - 1];
                    best_win_slice.clear();
                    best_win_slice.extend_from_slice(&surv_try[pos..pos + k]);
                }
            }

            let accept = if best_r_cand >= 0 {
                let delta = best_d_cand - current_diam;
                if delta < 0 {
                    true
                } else if delta == 0 {
                    temp > 1e-6 && rng.next_f64() < 0.15
                } else if temp > 1e-9 {
                    rng.next_f64() < (-(delta as f64) / temp).exp()
                } else {
                    false
                }
            } else {
                false
            };

            if accept {
                chosen_residue[prime_idx] = best_r_cand;
                let new_start = (best_r_cand as i64 - x_min).rem_euclid(p_i64) as usize;
                let mut inc = new_start;
                while inc < length {
                    hit_count[inc] += 1;
                    inc += p;
                }
                tabu_until.insert((prime_idx, old_r), step + tabu_tenure);
                current_diam = best_d_cand;
                current_win_start = best_win_start_cand;
                current_win_end = best_win_end_cand;
                swaps_accepted += 1;

                if best_d_cand < best_diam {
                    best_diam = best_d_cand;
                    best_tuple = best_win_slice
                        .iter()
                        .map(|&v| v - best_win_start_cand)
                        .collect();
                    best_chosen = chosen_residue.clone();
                }
            } else {
                let mut restore = old_start;
                while restore < length {
                    hit_count[restore] += 1;
                    restore += p;
                }
            }

            temp *= cooling_rate;
        }
    }

    Ok((
        best_diam,
        best_tuple,
        best_chosen,
        swaps_evaluated,
        swaps_accepted,
    ))
}

/// Run a single L1-cache-tiled `u64` bit-packed Sutherland sweep on `[x_min, x_min + window_w]`.
#[pyfunction]
fn sutherland_sweep_rs(
    k: usize,
    window_w: usize,
    x_min: i64,
    cutoff: usize,
) -> PyResult<Option<SingleSweepTuple>> {
    let primes = primes_up_to(k);
    let wheel = build_wheel_u64();
    Ok(run_sutherland_sweep_core(
        k, window_w, x_min, cutoff, &primes, &wheel,
    ))
}

/// Run a `rayon`-parallelized batch of `(window_w, x_min, cutoff)` Sutherland sweeps
/// and return the narrowest valid `k`-tuple configuration.
#[pyfunction]
fn batch_sweep_rs(
    k: usize,
    configs: Vec<(usize, i64, usize)>,
) -> PyResult<Option<BatchSweepTuple>> {
    if k < 2 || configs.is_empty() {
        return Ok(None);
    }
    let primes = primes_up_to(k);
    let wheel = build_wheel_u64();

    let best = configs
        .par_iter()
        .filter_map(|&(window_w, x_min, cutoff)| {
            run_sutherland_sweep_core(k, window_w, x_min, cutoff, &primes, &wheel).map(
                |(diam, tup, chosen, ws, we)| (diam, tup, chosen, ws, we, window_w, x_min, cutoff),
            )
        })
        .min_by_key(|entry| (entry.0, entry.5, entry.6, entry.7));

    Ok(best)
}

/// PyO3 extension module `hl1_rust_sieve`.
#[pymodule]
fn hl1_rust_sieve(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sutherland_sweep_rs, m)?)?;
    m.add_function(wrap_pyfunction!(batch_sweep_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tabu_polish_rs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_popcount_matches_euler_totient() {
        let wheel = build_wheel_u64();
        // phi(2310) = 480; over 32 periods (73,920 bits), alive bits = 480 * 32 = 15,360.
        assert_eq!(popcount_u64(&wheel), 480 * 32);
    }

    #[test]
    fn single_sweep_finds_admissible_k50() {
        let primes = primes_up_to(50);
        let wheel = build_wheel_u64();
        let res = run_sutherland_sweep_core(50, 400, -200, 11, &primes, &wheel);
        assert!(res.is_some());
        let (diam, tup, _, _, _) = res.unwrap();
        assert_eq!(tup.len(), 50);
        assert_eq!(tup[0], 0);
        assert_eq!(tup[49], diam);
    }
}
