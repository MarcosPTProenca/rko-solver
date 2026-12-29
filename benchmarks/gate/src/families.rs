//! Deterministic multi-family problem generators and independent verifiers for the #115 gate.
//!
//! Objective:
//! - Provide seven native Rust benchmark families (`knapsack`, `rastrigin`, `ackley`, `rosenbrock`,
//!   `tsp`, `mdkp`, `qap`) with frozen disjoint cohort seeding (`calibration`, `test`, `confirmation`),
//!   content fingerprints over the generated instance data, and independent witness verification.
//!
//! Technical approach:
//! - Each `(family, cohort, instance_index)` maps to a disjoint deterministic SplitMix64 seed so
//!   cohorts never share an instance.
//! - Every family implements `rko_core::problem::Problem` and an independent `verify_keys` check
//!   that recomputes the objective directly without sharing scratch buffers or evaluator closures.
//!
//! Flow (pseudocode):
//! 1. Derive a unique 64-bit seed from `(family_id, cohort_id, instance_index)`.
//! 2. Construct the immutable problem instance and hash its data into a 64-bit fingerprint
//!    (FNV-1a), so two builds that generate different data report different fingerprints.
//! 3. Solve through `rko-core` and independently verify feasibility and objective parity.
//!
//! Important criteria:
//! - Zero external crates; `unsafe` forbidden.
//! - Default family set (`knapsack,rastrigin`) remains selectable alongside the extended families.
//!
//! Inputs/Outputs:
//! - Input: family name, cohort name, instance index and dimension.
//! - Output: `GateProblem` implementing `Problem`, fingerprint, and independent witness check.

use rko_core::problem::Problem;
use std::cell::RefCell;
use std::f64::consts::PI;

/// Frozen cohort identifiers with disjoint deterministic seed domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cohort {
    /// Calibration cohort (`20261120`).
    Calibration,
    /// Test cohort (`20261111`).
    Test,
    /// Confirmation cohort (`20261121`).
    Confirmation,
}

impl Cohort {
    /// Parses a cohort name (`calibration`, `test`, `confirmation`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "calibration" => Ok(Self::Calibration),
            "test" => Ok(Self::Test),
            "confirmation" => Ok(Self::Confirmation),
            other => Err(format!(
                "unknown cohort '{other}'; expected 'calibration', 'test' or 'confirmation'"
            )),
        }
    }

    /// Returns the frozen base seed of this cohort.
    #[must_use]
    pub const fn base_seed(self) -> u64 {
        match self {
            Self::Calibration => 2026_1120,
            Self::Test => 2026_1111,
            Self::Confirmation => 2026_1121,
        }
    }
}

/// Supported native gate problem families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// 0-1 Knapsack (feasibility-first profit maximization).
    Knapsack,
    /// Shifted Rastrigin continuous landscape (optimum 0).
    Rastrigin,
    /// Shifted Ackley continuous landscape (optimum 0).
    Ackley,
    /// Shifted Rosenbrock non-separable continuous landscape (optimum 0).
    Rosenbrock,
    /// Rounded Euclidean TSP ordering family (stable-rank permutation).
    Tsp,
    /// Multidimensional Knapsack constrained family (`m = 5` constraints).
    Mdkp,
    /// Quadratic Assignment permutation family (pairwise flow * distance).
    Qap,
}

impl Family {
    /// Parses a family identifier.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "knapsack" => Ok(Self::Knapsack),
            "rastrigin" => Ok(Self::Rastrigin),
            "ackley" => Ok(Self::Ackley),
            "rosenbrock" => Ok(Self::Rosenbrock),
            "tsp" => Ok(Self::Tsp),
            "mdkp" => Ok(Self::Mdkp),
            "qap" => Ok(Self::Qap),
            other => Err(format!("unknown gate family '{other}'")),
        }
    }

    /// Canonical lowercase name of the family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Knapsack => "knapsack",
            Self::Rastrigin => "rastrigin",
            Self::Ackley => "ackley",
            Self::Rosenbrock => "rosenbrock",
            Self::Tsp => "tsp",
            Self::Mdkp => "mdkp",
            Self::Qap => "qap",
        }
    }

    /// Default problem dimension for this family.
    #[must_use]
    pub const fn default_dimension(self) -> usize {
        match self {
            Self::Knapsack => 40,
            Self::Rastrigin | Self::Ackley | Self::Rosenbrock => 20,
            Self::Tsp => 24,
            Self::Mdkp => 30,
            Self::Qap => 12,
        }
    }

    /// Unique numeric family tag for disjoint seed derivation.
    #[must_use]
    const fn tag(self) -> u64 {
        match self {
            Self::Knapsack => 1,
            Self::Rastrigin => 2,
            Self::Ackley => 3,
            Self::Rosenbrock => 4,
            Self::Tsp => 5,
            Self::Mdkp => 6,
            Self::Qap => 7,
        }
    }
}

/// Deterministic SplitMix64 generator for reproducible cohort instance generation.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn range_u32(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next_u64() % u64::from(hi - lo + 1)) as u32
    }
}

/// Independent witness verification result.
#[derive(Clone, Copy, Debug)]
pub struct Verification {
    /// Whether the decoded solution satisfies all problem constraints.
    pub feasible: bool,
    /// Whether the independently recomputed cost matches the solver's reported cost.
    pub verified: bool,
}

/// Concrete multi-family gate instance.
pub enum GateProblem {
    /// 0-1 Knapsack with weights, profits, capacity and strict penalty scale.
    Knapsack {
        /// Item profits.
        profits: Vec<f64>,
        /// Item weights.
        weights: Vec<f64>,
        /// Knapsack capacity.
        capacity: f64,
        /// Strict feasibility-first penalty scale.
        penalty: f64,
    },
    /// Shifted Rastrigin continuous landscape (`x in [-5.12, 5.12]`).
    Rastrigin {
        /// Per-coordinate shift vector.
        shift: Vec<f64>,
    },
    /// Shifted Ackley continuous landscape (`x in [-5.0, 5.0]`).
    Ackley {
        /// Per-coordinate shift vector.
        shift: Vec<f64>,
    },
    /// Shifted Rosenbrock continuous landscape (`x in [-2.0, 2.0]`).
    Rosenbrock {
        /// Per-coordinate shift vector.
        shift: Vec<f64>,
    },
    /// Rounded Euclidean TSP instance.
    Tsp {
        /// City coordinates.
        coords: Vec<(f64, f64)>,
        /// Precomputed row-major rounded Euclidean distances.
        distances: Vec<u32>,
    },
    /// Multidimensional Knapsack instance (`m` constraints).
    Mdkp {
        /// Number of constraints.
        constraints: usize,
        /// Item profits.
        profits: Vec<f64>,
        /// Row-major `constraints * items` weights.
        weights: Vec<f64>,
        /// Constraint capacities.
        capacities: Vec<f64>,
        /// Strict feasibility-first penalty scale.
        penalty: f64,
    },
    /// Quadratic Assignment instance.
    Qap {
        /// Number of facilities.
        size: usize,
        /// Row-major flow matrix.
        flow: Vec<f64>,
        /// Row-major distance matrix.
        distance: Vec<f64>,
    },
}

thread_local! {
    static GATE_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn euc_2d(a: (f64, f64), b: (f64, f64)) -> u32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    ((dx * dx + dy * dy).sqrt() + 0.5).floor() as u32
}

fn fnv1a(family: Family, numbers: impl Iterator<Item = f64>) -> u64 {
    std::iter::once(family.tag())
        .chain(numbers.map(f64::to_bits))
        .flat_map(u64::to_le_bytes)
        .fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
        })
}

/// Derives a unique deterministic seed for `(family, cohort, instance_index)`.
#[must_use]
pub fn cohort_seed(family: Family, cohort: Cohort, index: u64) -> u64 {
    let mut mix = SplitMix64::new(
        cohort
            .base_seed()
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            .wrapping_add(family.tag().wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(index.wrapping_add(1)),
    );
    mix.next_u64()
}

/// Builds a deterministic instance for `(family, cohort, index, dimension)` and its fingerprint.
#[must_use]
pub fn build_instance(
    family: Family,
    cohort: Cohort,
    index: u64,
    dimension: usize,
) -> (GateProblem, u64) {
    let seed = cohort_seed(family, cohort, index);
    let mut rng = SplitMix64::new(seed);
    let problem = match family {
        Family::Knapsack => {
            let weights: Vec<f64> = (0..dimension)
                .map(|_| f64::from(rng.range_u32(1, 100)))
                .collect();
            let profits: Vec<f64> = weights
                .iter()
                .map(|&w| w + f64::from(rng.range_u32(5, 40)))
                .collect();
            let capacity = (weights.iter().sum::<f64>() * 0.5).floor().max(1.0);
            let penalty = profits.iter().sum::<f64>() + 1.0;
            GateProblem::Knapsack {
                profits,
                weights,
                capacity,
                penalty,
            }
        }
        Family::Rastrigin => GateProblem::Rastrigin {
            shift: (0..dimension).map(|_| rng.range_f64(-2.0, 2.0)).collect(),
        },
        Family::Ackley => GateProblem::Ackley {
            shift: (0..dimension).map(|_| rng.range_f64(-2.0, 2.0)).collect(),
        },
        Family::Rosenbrock => GateProblem::Rosenbrock {
            shift: (0..dimension).map(|_| rng.range_f64(-1.0, 1.0)).collect(),
        },
        Family::Tsp => {
            let coords: Vec<(f64, f64)> = (0..dimension)
                .map(|_| (rng.range_f64(0.0, 1000.0), rng.range_f64(0.0, 1000.0)))
                .collect();
            let mut distances = vec![0_u32; dimension * dimension];
            for i in 0..dimension {
                for j in 0..dimension {
                    distances[i * dimension + j] = euc_2d(coords[i], coords[j]);
                }
            }
            GateProblem::Tsp { coords, distances }
        }
        Family::Mdkp => {
            let constraints = 5_usize;
            let profits: Vec<f64> = (0..dimension)
                .map(|_| f64::from(rng.range_u32(10, 100)))
                .collect();
            let weights: Vec<f64> = (0..constraints * dimension)
                .map(|_| f64::from(rng.range_u32(1, 50)))
                .collect();
            let capacities: Vec<f64> = (0..constraints)
                .map(|r| {
                    let row_sum: f64 = weights[r * dimension..(r + 1) * dimension].iter().sum();
                    (row_sum * 0.45).floor().max(1.0)
                })
                .collect();
            let penalty = profits.iter().sum::<f64>() + 1.0;
            GateProblem::Mdkp {
                constraints,
                profits,
                weights,
                capacities,
                penalty,
            }
        }
        Family::Qap => {
            let mut flow = vec![0.0; dimension * dimension];
            let mut distance = vec![0.0; dimension * dimension];
            for i in 0..dimension {
                for j in (i + 1)..dimension {
                    let f = f64::from(rng.range_u32(0, 20));
                    let d = f64::from(rng.range_u32(1, 30));
                    flow[i * dimension + j] = f;
                    flow[j * dimension + i] = f;
                    distance[i * dimension + j] = d;
                    distance[j * dimension + i] = d;
                }
            }
            GateProblem::Qap {
                size: dimension,
                flow,
                distance,
            }
        }
    };
    let fingerprint = problem.fingerprint();
    (problem, fingerprint)
}

impl GateProblem {
    /// Hashes the family and every number that defines the instance (FNV-1a, 64 bits).
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let (family, parts): (Family, Vec<&[f64]>) = match self {
            Self::Knapsack {
                profits,
                weights,
                capacity,
                penalty,
            } => (
                Family::Knapsack,
                vec![
                    profits,
                    weights,
                    std::slice::from_ref(capacity),
                    std::slice::from_ref(penalty),
                ],
            ),
            Self::Rastrigin { shift } => (Family::Rastrigin, vec![shift]),
            Self::Ackley { shift } => (Family::Ackley, vec![shift]),
            Self::Rosenbrock { shift } => (Family::Rosenbrock, vec![shift]),
            Self::Tsp { coords, distances } => {
                let numbers = coords
                    .iter()
                    .flat_map(|&(x, y)| [x, y])
                    .chain(distances.iter().map(|&d| f64::from(d)));
                return fnv1a(Family::Tsp, numbers);
            }
            Self::Mdkp {
                profits,
                weights,
                capacities,
                penalty,
                ..
            } => (
                Family::Mdkp,
                vec![profits, weights, capacities, std::slice::from_ref(penalty)],
            ),
            Self::Qap { flow, distance, .. } => (Family::Qap, vec![flow, distance]),
        };
        fnv1a(family, parts.into_iter().flatten().copied())
    }

    /// Independently verifies feasibility and exact objective parity for `keys` and `claimed_cost`.
    #[must_use]
    pub fn verify_keys(&self, keys: &[f64], claimed_cost: f64) -> Verification {
        match self {
            Self::Knapsack {
                profits,
                weights,
                capacity,
                penalty,
            } => {
                let mut profit = 0.0;
                let mut weight = 0.0;
                for i in 0..profits.len() {
                    if keys[i] >= 0.5 {
                        profit += profits[i];
                        weight += weights[i];
                    }
                }
                let excess = (weight - capacity).max(0.0);
                let recomputed = if excess == 0.0 {
                    -profit
                } else {
                    penalty * (1.0 + excess) - profit
                };
                Verification {
                    feasible: excess == 0.0,
                    verified: (recomputed - claimed_cost).abs() <= 1e-9,
                }
            }
            Self::Rastrigin { shift } => {
                let n = shift.len() as f64;
                let sum: f64 = keys
                    .iter()
                    .zip(shift)
                    .map(|(&k, &s)| {
                        let x = (k * 10.24 - 5.12) - s;
                        x * x - 10.0 * (2.0 * PI * x).cos()
                    })
                    .sum();
                let recomputed = 10.0 * n + sum;
                Verification {
                    feasible: true,
                    verified: (recomputed - claimed_cost).abs() <= 1e-9,
                }
            }
            Self::Ackley { shift } => {
                let n = shift.len() as f64;
                let mut sq = 0.0;
                let mut cs = 0.0;
                for (&k, &s) in keys.iter().zip(shift) {
                    let x = (k * 10.0 - 5.0) - s;
                    sq += x * x;
                    cs += (2.0 * PI * x).cos();
                }
                let recomputed =
                    -20.0 * (-0.2 * (sq / n).sqrt()).exp() - (cs / n).exp() + 20.0 + 1.0_f64.exp();
                Verification {
                    feasible: true,
                    verified: (recomputed - claimed_cost).abs() <= 1e-9,
                }
            }
            Self::Rosenbrock { shift } => {
                let xs: Vec<f64> = keys
                    .iter()
                    .zip(shift)
                    .map(|(&k, &s)| (k * 4.0 - 2.0) - s)
                    .collect();
                let mut total = 0.0;
                for w in xs.windows(2) {
                    let a = w[1] - w[0] * w[0];
                    let b = 1.0 - w[0];
                    total += 100.0 * a * a + b * b;
                }
                Verification {
                    feasible: true,
                    verified: (total - claimed_cost).abs() <= 1e-9,
                }
            }
            Self::Tsp { coords, .. } => {
                let n = coords.len();
                let mut order: Vec<usize> = (0..n).collect();
                order
                    .sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
                let mut total = 0_u64;
                for i in 0..n {
                    total += u64::from(euc_2d(coords[order[i]], coords[order[(i + 1) % n]]));
                }
                Verification {
                    feasible: true,
                    verified: (total as f64 - claimed_cost).abs() == 0.0,
                }
            }
            Self::Mdkp {
                constraints,
                profits,
                weights,
                capacities,
                penalty,
            } => {
                let n = profits.len();
                let mut profit = 0.0;
                for i in 0..n {
                    if keys[i] >= 0.5 {
                        profit += profits[i];
                    }
                }
                let mut excess = 0.0;
                for r in 0..*constraints {
                    let mut used = 0.0;
                    for i in 0..n {
                        if keys[i] >= 0.5 {
                            used += weights[r * n + i];
                        }
                    }
                    if used > capacities[r] {
                        excess += used - capacities[r];
                    }
                }
                let recomputed = if excess == 0.0 {
                    -profit
                } else {
                    penalty * (1.0 + excess) - profit
                };
                Verification {
                    feasible: excess == 0.0,
                    verified: (recomputed - claimed_cost).abs() <= 1e-9,
                }
            }
            Self::Qap {
                size,
                flow,
                distance,
            } => {
                let n = *size;
                let mut order: Vec<usize> = (0..n).collect();
                order
                    .sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
                let mut total = 0.0;
                for (k, &fk) in order.iter().enumerate() {
                    for (l, &fl) in order.iter().enumerate() {
                        total += flow[fk * n + fl] * distance[k * n + l];
                    }
                }
                Verification {
                    feasible: true,
                    verified: (total - claimed_cost).abs() <= 1e-9,
                }
            }
        }
    }
}

impl Problem for GateProblem {
    fn dimension(&self) -> usize {
        match self {
            Self::Knapsack { profits, .. } | Self::Mdkp { profits, .. } => profits.len(),
            Self::Rastrigin { shift } | Self::Ackley { shift } | Self::Rosenbrock { shift } => {
                shift.len()
            }
            Self::Tsp { coords, .. } => coords.len(),
            Self::Qap { size, .. } => *size,
        }
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        match self {
            Self::Knapsack {
                profits,
                weights,
                capacity,
                penalty,
            } => {
                let mut profit = 0.0;
                let mut weight = 0.0;
                for (i, &k) in keys.iter().enumerate() {
                    if k >= 0.5 {
                        profit += profits[i];
                        weight += weights[i];
                    }
                }
                let excess = (weight - capacity).max(0.0);
                if excess == 0.0 {
                    -profit
                } else {
                    penalty * (1.0 + excess) - profit
                }
            }
            Self::Rastrigin { shift } => {
                let n = shift.len() as f64;
                let mut sum = 0.0;
                for (&k, &s) in keys.iter().zip(shift) {
                    let x = (k * 10.24 - 5.12) - s;
                    sum += x * x - 10.0 * (2.0 * PI * x).cos();
                }
                10.0 * n + sum
            }
            Self::Ackley { shift } => {
                let n = shift.len() as f64;
                let mut sq = 0.0;
                let mut cs = 0.0;
                for (&k, &s) in keys.iter().zip(shift) {
                    let x = (k * 10.0 - 5.0) - s;
                    sq += x * x;
                    cs += (2.0 * PI * x).cos();
                }
                -20.0 * (-0.2 * (sq / n).sqrt()).exp() - (cs / n).exp() + 20.0 + 1.0_f64.exp()
            }
            Self::Rosenbrock { shift } => {
                let mut total = 0.0;
                for i in 0..(shift.len() - 1) {
                    let x0 = (keys[i] * 4.0 - 2.0) - shift[i];
                    let x1 = (keys[i + 1] * 4.0 - 2.0) - shift[i + 1];
                    let a = x1 - x0 * x0;
                    let b = 1.0 - x0;
                    total += 100.0 * a * a + b * b;
                }
                total
            }
            Self::Tsp { coords, distances } => {
                let n = coords.len();
                GATE_SCRATCH.with(|cell| {
                    let mut order = cell.borrow_mut();
                    order.clear();
                    order.extend(0..n);
                    order.sort_unstable_by(|&a, &b| {
                        keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b))
                    });
                    let mut total = 0_u64;
                    for i in 0..n {
                        total += u64::from(distances[order[i] * n + order[(i + 1) % n]]);
                    }
                    total as f64
                })
            }
            Self::Mdkp {
                constraints,
                profits,
                weights,
                capacities,
                penalty,
            } => {
                let n = profits.len();
                let mut profit = 0.0;
                for (i, &k) in keys.iter().enumerate() {
                    if k >= 0.5 {
                        profit += profits[i];
                    }
                }
                let mut excess = 0.0;
                for r in 0..*constraints {
                    let row = &weights[r * n..(r + 1) * n];
                    let mut used = 0.0;
                    for (i, &k) in keys.iter().enumerate() {
                        if k >= 0.5 {
                            used += row[i];
                        }
                    }
                    if used > capacities[r] {
                        excess += used - capacities[r];
                    }
                }
                if excess == 0.0 {
                    -profit
                } else {
                    penalty * (1.0 + excess) - profit
                }
            }
            Self::Qap {
                size,
                flow,
                distance,
            } => {
                let n = *size;
                GATE_SCRATCH.with(|cell| {
                    let mut order = cell.borrow_mut();
                    order.clear();
                    order.extend(0..n);
                    order.sort_unstable_by(|&a, &b| {
                        keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b))
                    });
                    let mut total = 0.0;
                    for (k, &fk) in order.iter().enumerate() {
                        let f_row = fk * n;
                        let d_row = k * n;
                        for (l, &fl) in order.iter().enumerate() {
                            total += flow[f_row + fl] * distance[d_row + l];
                        }
                    }
                    total
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const ALL_FAMILIES: [Family; 7] = [
        Family::Knapsack,
        Family::Rastrigin,
        Family::Ackley,
        Family::Rosenbrock,
        Family::Tsp,
        Family::Mdkp,
        Family::Qap,
    ];

    #[test]
    fn cohorts_are_strictly_disjoint_across_all_seven_families() {
        for family in ALL_FAMILIES {
            let mut seen = HashSet::new();
            for cohort in [Cohort::Calibration, Cohort::Test, Cohort::Confirmation] {
                for idx in 0..30_u64 {
                    let (_, fp) = build_instance(family, cohort, idx, family.default_dimension());
                    assert!(
                        seen.insert(fp),
                        "duplicate fingerprint for {family:?} {cohort:?} {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn independent_verifier_matches_evaluate_for_all_seven_families() {
        for family in ALL_FAMILIES {
            let dim = family.default_dimension();
            let (problem, _) = build_instance(family, Cohort::Test, 0, dim);
            let keys: Vec<f64> = (0..dim).map(|i| (i as f64 + 0.5) / dim as f64).collect();
            let cost = problem.evaluate(&keys);
            let check = problem.verify_keys(&keys, cost);
            assert!(check.verified, "verification mismatch for {family:?}");
        }
    }
}
