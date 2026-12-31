//! Isolated timing loops over packed key arrays.
//!
//! Objective:
//! - Compare the cost of handling keys in each storage type with identical work.
//!
//! Technical approach:
//! - Generic loops over `Key`; buffers are allocated once per cell and never per candidate.
//! - Crossover draws one core generator word per gene, as the BRKGA loop does.
//! - Arms of one kernel and cell run back to back in a shuffled order.
//!
//! Flow (pseudocode):
//! 1. Build a parent population per arm from the same uniform keys.
//! 2. For each round, shuffle the arms and time each kernel.
//! 3. Print one raw sample per round, arm, kernel and cell.
//!
//! Important criteria:
//! - These are kernels, not a solver: nothing here is wired into a search.
//!
//! Inputs/Outputs:
//! - Input: dimensions, population sizes and round count.
//! - Output: raw samples with the one-minute load average.

use crate::quantize::Key;
use rko_core::rng::Rng;
use std::hint::{black_box, select_unpredictable};
use std::time::Instant;

/// Dimensions of the preregistered cells.
pub const DIMENSIONS: [usize; 3] = [100, 783, 5000];
/// Population sizes of the preregistered cells.
pub const POPULATIONS: [usize; 2] = [100, 1000];
/// Storage arms timed by the harness.
pub const STORAGE: [&str; 4] = ["f64", "f32", "u32", "u16"];
/// Kernel names, in execution order.
pub const KERNELS: [&str; 8] = [
    "quantize",
    "expand",
    "copy",
    "crossover",
    "sort",
    "threshold",
    "pipeline_sort",
    "pipeline_threshold",
];

/// Post-hoc control kernels, identical except for how a parent gene is selected: with an
/// unpredictable-branch hint, with a bit mask or by indexing the two candidates.
pub const CONTROL_KERNELS: [&str; 9] = [
    "crossover_unpredictable",
    "pipeline_sort_unpredictable",
    "pipeline_threshold_unpredictable",
    "crossover_masked",
    "pipeline_sort_masked",
    "pipeline_threshold_masked",
    "crossover_indexed",
    "pipeline_sort_indexed",
    "pipeline_threshold_indexed",
];

const BRANCH: u8 = 0;
const HINTED: u8 = 1;
const MASKED: u8 = 2;
const INDEXED: u8 = 3;

const GENES_PER_SAMPLE: usize = 1_000_000;
const CONSTRAINTS: usize = 5;

/// Buffers of one arm for one cell.
pub struct Cell<K: Key> {
    dimension: usize,
    population: usize,
    source: Vec<f64>,
    parents: Vec<K>,
    children: Vec<K>,
    scratch: Vec<f64>,
    order: Vec<u32>,
    weights: Vec<f64>,
}

impl<K: Key> Cell<K> {
    /// Builds the buffers from seed-determined uniform keys.
    #[must_use]
    pub fn new(dimension: usize, population: usize) -> Self {
        let mut rng = Rng::new(414);
        let source: Vec<f64> = (0..dimension * population).map(|_| rng.f64()).collect();
        let parents: Vec<K> = source.iter().map(|&key| K::pack(key)).collect();
        Self {
            dimension,
            population,
            children: parents.clone(),
            parents,
            source,
            scratch: vec![0.0; dimension],
            order: (0..dimension as u32).collect(),
            weights: (0..dimension * CONSTRAINTS).map(|_| rng.f64()).collect(),
        }
    }

    /// Runs one kernel over the whole population and returns a checksum.
    ///
    /// # Panics
    ///
    /// Panics on a kernel name outside [`KERNELS`] and [`CONTROL_KERNELS`].
    pub fn run(&mut self, kernel: &str, rng: &mut Rng) -> u64 {
        match kernel {
            "quantize" => self.quantize(),
            "expand" => self.expand(),
            "copy" => self.copy(),
            "crossover" => self.crossover::<BRANCH>(rng),
            "sort" => self.sort(),
            "threshold" => self.threshold(),
            "pipeline_sort" => self.pipeline::<BRANCH>(rng, decode_sort),
            "pipeline_threshold" => self.pipeline::<BRANCH>(rng, decode_threshold),
            "crossover_unpredictable" => self.crossover::<HINTED>(rng),
            "pipeline_sort_unpredictable" => self.pipeline::<HINTED>(rng, decode_sort),
            "pipeline_threshold_unpredictable" => self.pipeline::<HINTED>(rng, decode_threshold),
            "crossover_masked" => self.crossover::<MASKED>(rng),
            "pipeline_sort_masked" => self.pipeline::<MASKED>(rng, decode_sort),
            "pipeline_threshold_masked" => self.pipeline::<MASKED>(rng, decode_threshold),
            "crossover_indexed" => self.crossover::<INDEXED>(rng),
            "pipeline_sort_indexed" => self.pipeline::<INDEXED>(rng, decode_sort),
            "pipeline_threshold_indexed" => self.pipeline::<INDEXED>(rng, decode_threshold),
            other => panic!("unknown kernel {other}"),
        }
    }

    fn quantize(&mut self) -> u64 {
        for (slot, &key) in self.children.iter_mut().zip(black_box(&self.source)) {
            *slot = K::pack(key);
        }
        black_box(&self.children).len() as u64
    }

    fn expand(&mut self) -> u64 {
        let mut total = 0;
        for row in black_box(&self.parents).chunks_exact(self.dimension) {
            expand_into(row, &mut self.scratch);
            total += black_box(&self.scratch).len() as u64;
        }
        total
    }

    fn copy(&mut self) -> u64 {
        self.children.copy_from_slice(black_box(&self.parents));
        black_box(&self.children).len() as u64
    }

    fn crossover<const MODE: u8>(&mut self, rng: &mut Rng) -> u64 {
        for child in self.children.chunks_exact_mut(self.dimension) {
            cross::<K, MODE>(&self.parents, self.population, child, rng);
        }
        black_box(&self.children).len() as u64
    }

    fn sort(&mut self) -> u64 {
        let mut total = 0;
        for row in black_box(&self.parents).chunks_exact(self.dimension) {
            rank(row, &mut self.order);
            total += u64::from(black_box(&self.order)[0]);
        }
        total
    }

    fn threshold(&mut self) -> u64 {
        let half = K::pack(0.5);
        let mut total = 0;
        for row in black_box(&self.parents).chunks_exact(self.dimension) {
            total += row.iter().filter(|key| key.order(&half).is_ge()).count() as u64;
        }
        total
    }

    fn pipeline<const MODE: u8>(&mut self, rng: &mut Rng, decode: Decoder) -> u64 {
        let mutants = self.population / 10;
        let mut total = 0;
        for (index, child) in self.children.chunks_exact_mut(self.dimension).enumerate() {
            if index < self.population - mutants {
                cross::<K, MODE>(&self.parents, self.population, child, rng);
            } else {
                for slot in child.iter_mut() {
                    *slot = K::pack(rng.f64());
                }
            }
            let mut decoding = Decoding {
                keys: black_box(K::decodable(child, &mut self.scratch)),
                order: &mut self.order,
                weights: &self.weights,
            };
            total += decode(&mut decoding);
        }
        total
    }
}

struct Decoding<'a> {
    keys: &'a [f64],
    order: &'a mut Vec<u32>,
    weights: &'a [f64],
}

type Decoder = fn(&mut Decoding<'_>) -> u64;

#[inline]
fn expand_into<K: Key>(row: &[K], out: &mut [f64]) {
    for (slot, &key) in out.iter_mut().zip(row) {
        *slot = key.expand();
    }
}

#[inline]
fn cross<K: Key, const MODE: u8>(parents: &[K], population: usize, child: &mut [K], rng: &mut Rng) {
    let width = child.len();
    let first = rng.below(population) * width;
    let second = rng.below(population) * width;
    let elite = &parents[first..first + width];
    let other = &parents[second..second + width];
    for ((slot, &from_elite), &from_other) in child.iter_mut().zip(elite).zip(other) {
        let inherit = rng.f64() < 0.7;
        *slot = match MODE {
            HINTED => select_unpredictable(inherit, from_elite, from_other),
            MASKED => K::masked(inherit, from_elite, from_other),
            INDEXED => [from_other, from_elite][usize::from(inherit)],
            _ if inherit => from_elite,
            _ => from_other,
        };
    }
}

#[inline]
fn rank<K: Key>(row: &[K], order: &mut Vec<u32>) {
    order.clear();
    order.extend(0..row.len() as u32);
    order.sort_unstable_by(|&left, &right| {
        row[left as usize]
            .order(&row[right as usize])
            .then(left.cmp(&right))
    });
}

fn decode_sort(decoding: &mut Decoding<'_>) -> u64 {
    rank(decoding.keys, decoding.order);
    u64::from(decoding.order[0])
}

fn decode_threshold(decoding: &mut Decoding<'_>) -> u64 {
    let mut total = 0.0;
    for row in decoding.weights.chunks_exact(decoding.keys.len()) {
        for (&key, &weight) in decoding.keys.iter().zip(row) {
            if key >= 0.5 {
                total += weight;
            }
        }
    }
    total as u64
}

/// One timed execution.
pub struct Sample {
    /// Paired round.
    pub round: usize,
    /// Storage arm.
    pub arm: &'static str,
    /// Kernel name.
    pub kernel: &'static str,
    /// Keys per chromosome.
    pub dimension: usize,
    /// Chromosomes in the population.
    pub population: usize,
    /// Keys processed during the sample.
    pub genes: usize,
    /// Elapsed nanoseconds.
    pub nanoseconds: u128,
    /// One-minute load average after the sample.
    pub load: f64,
}

/// Reads the one-minute load average, or `NaN` where it is unavailable.
#[must_use]
pub fn load_average() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse().ok())
        .unwrap_or(f64::NAN)
}

/// The four arms of one cell.
struct Arms {
    wide: Cell<f64>,
    single: Cell<f32>,
    fixed: Cell<u32>,
    short: Cell<u16>,
}

impl Arms {
    fn run(&mut self, arm: &str, kernel: &str, rng: &mut Rng) -> u64 {
        match arm {
            "f64" => self.wide.run(kernel, rng),
            "f32" => self.single.run(kernel, rng),
            "u32" => self.fixed.run(kernel, rng),
            _ => self.short.run(kernel, rng),
        }
    }
}

/// Times `selected` kernels of one cell for `rounds` paired rounds, handing each sample to `emit`.
pub fn run_cell(
    (dimension, population): (usize, usize),
    selected: &[&'static str],
    rounds: usize,
    emit: &mut dyn FnMut(Sample),
) {
    let mut arms = Arms {
        wide: Cell::new(dimension, population),
        single: Cell::new(dimension, population),
        fixed: Cell::new(dimension, population),
        short: Cell::new(dimension, population),
    };
    let repeats = (GENES_PER_SAMPLE / (dimension * population)).max(1);
    let mut order_rng = Rng::new((dimension * 31 + population) as u64);
    for round in 0..rounds {
        for &kernel in selected {
            let mut order = STORAGE;
            order_rng.shuffle(&mut order);
            for arm in order {
                let mut rng = Rng::new(round as u64);
                black_box(arms.run(arm, kernel, &mut rng));
                let started = Instant::now();
                for _ in 0..repeats {
                    black_box(arms.run(arm, kernel, &mut rng));
                }
                emit(Sample {
                    round,
                    arm,
                    kernel,
                    dimension,
                    population,
                    genes: repeats * dimension * population,
                    nanoseconds: started.elapsed().as_nanos(),
                    load: load_average(),
                });
            }
        }
    }
}

/// Reads the resident set size of this process in kibibytes.
#[must_use]
pub fn resident_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Allocates and writes the two population buffers of one arm and returns the resident growth.
#[must_use]
pub fn population_footprint<K: Key>(dimension: usize, population: usize) -> Option<u64> {
    let before = resident_kib()?;
    let current = vec![K::pack(0.3); dimension * population];
    let next = vec![K::pack(0.7); dimension * population];
    black_box((&current, &next));
    let after = resident_kib()?;
    Some(after.saturating_sub(before))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_arm_does_the_same_crossover_work() {
        let mut wide = Cell::<f64>::new(16, 8);
        let mut fixed = Cell::<u32>::new(16, 8);
        wide.run("crossover", &mut Rng::new(9));
        fixed.run("crossover", &mut Rng::new(9));
        for (&left, &right) in wide.children.iter().zip(&fixed.children) {
            assert_eq!(u32::pack(left), right);
        }
    }

    #[test]
    fn pipeline_decodes_the_same_selection_for_fixed_point_and_wide_keys() {
        let mut wide = Cell::<f64>::new(64, 20);
        let mut fixed = Cell::<u32>::new(64, 20);
        assert_eq!(
            wide.run("pipeline_threshold", &mut Rng::new(5)),
            fixed.run("pipeline_threshold", &mut Rng::new(5))
        );
    }

    #[test]
    fn wide_keys_are_decoded_in_place_and_packed_keys_through_scratch() {
        let mut scratch = [0.0; 2];
        let wide = [0.25_f64, 0.5];
        assert_eq!(
            <f64 as Key>::decodable(&wide, &mut scratch).as_ptr(),
            wide.as_ptr()
        );
        let packed = [u32::pack(0.25), u32::pack(0.5)];
        assert_eq!(u32::decodable(&packed, &mut scratch), &wide);
    }

    #[test]
    fn control_kernels_build_the_same_children() {
        let mut plain = Cell::<u32>::new(16, 8);
        let mut hinted = Cell::<u32>::new(16, 8);
        plain.run("crossover", &mut Rng::new(9));
        for kernel in [
            "crossover_unpredictable",
            "crossover_masked",
            "crossover_indexed",
        ] {
            hinted.run(kernel, &mut Rng::new(9));
            assert_eq!(plain.children, hinted.children);
        }
    }

    #[test]
    fn a_cell_emits_one_sample_per_round_arm_and_kernel() {
        let mut count = 0;
        run_cell((8, 4), &KERNELS, 2, &mut |sample| {
            assert!(sample.genes >= 32);
            count += 1;
        });
        assert_eq!(count, 2 * STORAGE.len() * KERNELS.len());
    }
}
