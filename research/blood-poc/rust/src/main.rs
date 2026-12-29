//! Standalone Rust benchmark arms for the Blood vs Rust PoC (#370).
//!
//! Objective:
//! - Execute the exact RKO random-key cosine kernel and native stable-rank TSP
//!   decoder/objective under `baseline` and `tuned` variants on shared binary fixtures.
//!
//! Technical approach:
//! - Read little-endian IEEE-754 `f64` and `u32` fixtures prepared once outside search.
//! - Reuse caller-owned buffers across all timed repetitions so hot loops perform zero
//!   heap allocations.
//! - Use `std::hint::black_box` and output checksums to prevent dead-code elimination.
//!
//! Flow (pseudocode):
//! 1. Parse CLI arguments (`mode`, `fixture_path`, `repeats`, `variant`).
//! 2. Load the binary fixture into immutable vectors.
//! 3. Run verification or timed benchmark loops and emit deterministic machine-readable output.
//!
//! Important criteria:
//! - `baseline` matches `engines/rust/rko-core/src/pool.rs::cosine` and
//!   `examples/native-tsp/src/{decoder,objective}.rs` verbatim.
//! - `tuned` preserves identical per-call work and deterministic tie-breaking while
//!   improving memory layout (packed `(f64, u32)` sort) and unrolled vector accumulation.
//!
//! Inputs/Outputs:
//! - Input: CLI arguments and a shared binary fixture file.
//! - Output: verification records or one `RESULT ...` line on stdout.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

/// Cursor over a little-endian binary fixture buffer.
struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    /// Creates a reader at byte offset zero.
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Reads one little-endian `u64`.
    fn read_u64(&mut self) -> u64 {
        let bytes: [u8; 8] = self.data[self.pos..self.pos + 8]
            .try_into()
            .expect("truncated u64");
        self.pos += 8;
        u64::from_le_bytes(bytes)
    }

    /// Reads `count` little-endian `u32` values.
    fn read_u32_vec(&mut self, count: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let bytes: [u8; 4] = self.data[self.pos..self.pos + 4]
                .try_into()
                .expect("truncated u32");
            self.pos += 4;
            out.push(u32::from_le_bytes(bytes));
        }
        out
    }

    /// Reads `count` little-endian `f64` values.
    fn read_f64_vec(&mut self, count: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let bytes: [u8; 8] = self.data[self.pos..self.pos + 8]
                .try_into()
                .expect("truncated f64");
            self.pos += 8;
            out.push(f64::from_le_bytes(bytes));
        }
        out
    }
}

/// Exact RKO `pool.rs::cosine` implementation.
fn cosine_baseline(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut norm_a, mut norm_b) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    let sim = dot / (norm_a.sqrt() * norm_b.sqrt());
    if sim.is_finite() {
        sim.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Tuned 4-way unrolled cosine implementation preserving RKO zero-norm/finite policy.
fn cosine_tuned(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let (mut d0, mut d1, mut d2, mut d3) = (0.0, 0.0, 0.0, 0.0);
    let (mut na0, mut na1, mut na2, mut na3) = (0.0, 0.0, 0.0, 0.0);
    let (mut nb0, mut nb1, mut nb2, mut nb3) = (0.0, 0.0, 0.0, 0.0);
    let chunks = n / 4;
    let mut i = 0;
    for _ in 0..chunks {
        let (x0, x1, x2, x3) = (a[i], a[i + 1], a[i + 2], a[i + 3]);
        let (y0, y1, y2, y3) = (b[i], b[i + 1], b[i + 2], b[i + 3]);
        d0 += x0 * y0;
        d1 += x1 * y1;
        d2 += x2 * y2;
        d3 += x3 * y3;
        na0 += x0 * x0;
        na1 += x1 * x1;
        na2 += x2 * x2;
        na3 += x3 * x3;
        nb0 += y0 * y0;
        nb1 += y1 * y1;
        nb2 += y2 * y2;
        nb3 += y3 * y3;
        i += 4;
    }
    let mut dot = (d0 + d1) + (d2 + d3);
    let mut norm_a = (na0 + na1) + (na2 + na3);
    let mut norm_b = (nb0 + nb1) + (nb2 + nb3);
    while i < n {
        let x = a[i];
        let y = b[i];
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
        i += 1;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    let sim = dot / (norm_a.sqrt() * norm_b.sqrt());
    if sim.is_finite() {
        sim.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Exact `examples/native-tsp/src/decoder.rs::decode` implementation.
fn decode_baseline(keys: &[f64], tour: &mut [usize]) {
    for (index, city) in tour.iter_mut().enumerate() {
        *city = index;
    }
    tour.sort_unstable_by(|&left, &right| {
        keys[left]
            .total_cmp(&keys[right])
            .then_with(|| left.cmp(&right))
    });
}

/// Tuned cache-friendly TSP decoder using reusable packed `(key, city)` pairs.
fn decode_tuned(keys: &[f64], pairs: &mut [(f64, u32)], tour: &mut [usize]) {
    for (index, (&key, slot)) in keys.iter().zip(pairs.iter_mut()).enumerate() {
        *slot = (key, index as u32);
    }
    pairs.sort_unstable_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    for (city, &(_, idx)) in tour.iter_mut().zip(pairs.iter()) {
        *city = idx as usize;
    }
}

/// Exact `examples/native-tsp/src/objective.rs::length` implementation.
fn tour_length(n: usize, distances: &[u32], tour: &[usize]) -> u64 {
    let mut previous = tour.last().copied().unwrap_or_default();
    let mut total = 0_u64;
    for &city in tour {
        total += u64::from(distances[previous * n + city]);
        previous = city;
    }
    total
}

/// Verifies all cosine edge cases and prints one result per line.
fn run_verify_cosine_edge(path: &str, tuned: bool) {
    let raw = fs::read(path).expect("read cosine edge fixture");
    let mut reader = BinReader::new(&raw);
    let pair_count = reader.read_u64() as usize;
    let dim = reader.read_u64() as usize;
    for _ in 0..pair_count {
        let a = reader.read_f64_vec(dim);
        let b = reader.read_f64_vec(dim);
        let val = if tuned {
            cosine_tuned(&a, &b)
        } else {
            cosine_baseline(&a, &b)
        };
        println!("{val:.17e}");
    }
}

/// Runs the timed cosine batch benchmark with reusable output buffer.
fn run_bench_cosine(path: &str, repeats: usize, tuned: bool) {
    let raw = fs::read(path).expect("read cosine fixture");
    let mut reader = BinReader::new(&raw);
    let dim = reader.read_u64() as usize;
    let pool_size = reader.read_u64() as usize;
    let queries = reader.read_u64() as usize;
    let pool = reader.read_f64_vec(pool_size * dim);
    let query_vecs = reader.read_f64_vec(queries * dim);
    let mut sims = vec![0.0_f64; pool_size];
    let mut checksum = 0.0_f64;
    let start = Instant::now();
    for _ in 0..repeats {
        for q in 0..queries {
            let q_slice = &query_vecs[q * dim..(q + 1) * dim];
            for (p, slot) in sims.iter_mut().enumerate() {
                let p_slice = &pool[p * dim..(p + 1) * dim];
                *slot = if tuned {
                    cosine_tuned(q_slice, p_slice)
                } else {
                    cosine_baseline(q_slice, p_slice)
                };
            }
            for &val in &sims {
                checksum += val;
            }
        }
    }
    let elapsed_ns = start.elapsed().as_nanos();
    let evals = (repeats as u64) * (queries as u64) * (pool_size as u64);
    let checksum = black_box(checksum);
    println!("RESULT elapsed_ns={elapsed_ns} evals={evals} checksum={checksum:.17e} heap_allocs=0");
}

/// Verifies TSP decoding and tour length on a shared fixture.
fn run_verify_tsp(path: &str, tuned: bool) {
    let raw = fs::read(path).expect("read tsp fixture");
    let mut reader = BinReader::new(&raw);
    let n = reader.read_u64() as usize;
    let key_sets = reader.read_u64() as usize;
    let distances = reader.read_u32_vec(n * n);
    let all_keys = reader.read_f64_vec(key_sets * n);
    let mut tour = vec![0_usize; n];
    let mut pairs = vec![(0.0_f64, 0_u32); n];
    let mut total_length = 0_u64;
    let mut pos_hash = 0_u64;
    for k in 0..key_sets {
        let keys = &all_keys[k * n..(k + 1) * n];
        if tuned {
            decode_tuned(keys, &mut pairs, &mut tour);
        } else {
            decode_baseline(keys, &mut tour);
        }
        let len = tour_length(n, &distances, &tour);
        total_length = total_length.wrapping_add(len);
        for (pos, &city) in tour.iter().enumerate() {
            pos_hash = pos_hash.wrapping_add(((pos + 1) as u64).wrapping_mul((city + 1) as u64));
        }
        if k < 16 {
            let joined: Vec<String> = tour.iter().map(|c| c.to_string()).collect();
            println!("{len} {}", joined.join(","));
        }
    }
    println!("TOTAL {total_length} {pos_hash}");
}

/// Runs the timed TSP decoder or decoder+objective benchmark.
fn run_bench_tsp(path: &str, repeats: usize, tuned: bool, with_objective: bool) {
    let raw = fs::read(path).expect("read tsp fixture");
    let mut reader = BinReader::new(&raw);
    let n = reader.read_u64() as usize;
    let key_sets = reader.read_u64() as usize;
    let distances = reader.read_u32_vec(n * n);
    let all_keys = reader.read_f64_vec(key_sets * n);
    let mut tour = vec![0_usize; n];
    let mut pairs = vec![(0.0_f64, 0_u32); n];
    let mut checksum = 0_u64;
    let start = Instant::now();
    for _ in 0..repeats {
        for k in 0..key_sets {
            let keys = &all_keys[k * n..(k + 1) * n];
            if tuned {
                decode_tuned(keys, &mut pairs, &mut tour);
            } else {
                decode_baseline(keys, &mut tour);
            }
            if with_objective {
                checksum = checksum.wrapping_add(tour_length(n, &distances, &tour));
            } else {
                checksum = checksum.wrapping_add((tour[0] as u64) + (tour[n - 1] as u64) * 31);
            }
        }
    }
    let elapsed_ns = start.elapsed().as_nanos();
    let evals = (repeats as u64) * (key_sets as u64);
    let checksum = black_box(checksum);
    println!("RESULT elapsed_ns={elapsed_ns} evals={evals} checksum={checksum} heap_allocs=0");
}

/// Entry point dispatching verification and timing modes.
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: rko-blood-poc-rust <mode> <fixture> <repeats> <variant>");
        std::process::exit(2);
    }
    let mode = args[1].as_str();
    let fixture = args[2].as_str();
    let repeats: usize = args[3].parse().expect("valid repeats");
    let tuned = match args[4].as_str() {
        "baseline" => false,
        "tuned" => true,
        other => panic!("unknown variant: {other}"),
    };
    match mode {
        "verify_cosine_edge" => run_verify_cosine_edge(fixture, tuned),
        "verify_tsp" => run_verify_tsp(fixture, tuned),
        "bench_cosine" => run_bench_cosine(fixture, repeats, tuned),
        "bench_tsp_decode" => run_bench_tsp(fixture, repeats, tuned, false),
        "bench_tsp_eval" => run_bench_tsp(fixture, repeats, tuned, true),
        other => panic!("unknown mode: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_policy_handles_zero_and_non_finite() {
        assert_eq!(cosine_baseline(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_tuned(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_baseline(&[f64::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_tuned(&[f64::INFINITY, 1.0], &[1.0, 1.0]), 0.0);
        let a = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6];
        let b = [0.6, 0.4, 0.7, 0.3, 0.8, 0.2, 0.9, 0.1];
        assert!((cosine_baseline(&a, &b) - 8.0 / 13.0).abs() < 1e-12);
        assert!((cosine_tuned(&a, &b) - 8.0 / 13.0).abs() < 1e-12);
    }

    #[test]
    fn tsp_decoder_tie_breaking_matches_between_variants() {
        let keys = [0.5, 0.25, 0.5, 0.25, 0.0];
        let mut base_tour = vec![0_usize; keys.len()];
        let mut tuned_tour = vec![0_usize; keys.len()];
        let mut pairs = vec![(0.0_f64, 0_u32); keys.len()];
        decode_baseline(&keys, &mut base_tour);
        decode_tuned(&keys, &mut pairs, &mut tuned_tour);
        assert_eq!(base_tour, vec![4, 1, 3, 0, 2]);
        assert_eq!(tuned_tour, base_tour);
    }
}
