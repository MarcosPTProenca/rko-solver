//! Registered design of the sealed confirmation study.
//!
//! Objective:
//! - Hold every value of the protocol of `docs/confirmation-study.md` in one frozen record.
//!
//! Technical approach:
//! - `Design::registered` is what the command line freezes; the record travels in the study
//!   manifest, and only tests build another one, to stay tiny.
//!
//! Flow (pseudocode):
//! 1. Freeze the design with the artifacts.
//! 2. Every later step reads it from the manifest.
//!
//! Important criteria:
//! - The command line offers no option that changes a value.
//!
//! Inputs/Outputs:
//! - Input: none.
//! - Output: `Design`, `Family` and `Arm`.

use serde::Deserialize;
use serde::Serialize;

/// Problem family of the study.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    /// 0/1 Knapsack of `examples/native-knapsack`.
    Knapsack,
    /// Euclidean TSP of `examples/native-tsp`.
    Tsp,
}

impl Family {
    /// Both families, in report order.
    pub const ALL: [Self; 2] = [Self::Knapsack, Self::Tsp];

    /// Name used by campaigns and files.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Knapsack => "knapsack",
            Self::Tsp => "tsp",
        }
    }
}

/// Frozen decoder of one family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    /// Seed decoder of the campaign.
    Seed,
    /// Incumbent of the evolution campaign.
    Evolved,
    /// Incumbent of the random-edit campaign.
    Random,
    /// First proposal of the evolution campaign, a secondary arm.
    First,
}

impl Arm {
    /// Every arm, in report order.
    pub const ALL: [Self; 4] = [Self::Seed, Self::Evolved, Self::Random, Self::First];

    /// Name used in reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Evolved => "evolved",
            Self::Random => "random",
            Self::First => "first",
        }
    }
}

/// Values of the protocol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    /// Version of the cohort generator.
    pub generator: String,
    /// Item counts of the Knapsack instances.
    pub knapsack_sizes: Vec<usize>,
    /// City counts of the TSP instances.
    pub tsp_sizes: Vec<usize>,
    /// Instances of each size.
    pub instances_per_size: usize,
    /// Weights and profits are uniform from 1 to this value; the capacity is half the weight.
    pub knapsack_max_value: u64,
    /// City coordinates are uniform integers from 0 to this value.
    pub tsp_max_coordinate: u32,
    /// Paired solver seeds of every instance.
    pub solver_seeds: Vec<u64>,
    /// Evaluations of one run for each item or city, split equally between its searches.
    pub evaluations_per_unit: u64,
    /// Safety ceiling of one search run.
    pub cell_seconds: u64,
    /// Ceiling of one compilation.
    pub compile_seconds: u64,
    /// Charged seconds of the whole sealed run.
    pub budget_seconds: u64,
    /// Proposals allowed to each campaign.
    pub proposals: u32,
    /// Model that every evolution proposal must declare.
    pub model: String,
    /// Smallest mean loss reduction of practical interest.
    pub practical_effect: f64,
    /// Resamples of the bootstrap interval.
    pub resamples: u32,
}

impl Design {
    /// The protocol registered on 2026-12-29.
    #[must_use]
    pub fn registered() -> Self {
        Self {
            generator: "rko-cohort-v1".to_owned(),
            knapsack_sizes: vec![200, 500],
            tsp_sizes: vec![100, 200],
            instances_per_size: 20,
            knapsack_max_value: 1000,
            tsp_max_coordinate: 10_000,
            solver_seeds: (1..=10).collect(),
            evaluations_per_unit: 1000,
            cell_seconds: 300,
            compile_seconds: 300,
            budget_seconds: 12 * 3600,
            proposals: 10,
            model: "gpt-6-luna".to_owned(),
            practical_effect: 0.001,
            resamples: 10_000,
        }
    }

    /// Sizes of one family.
    #[must_use]
    pub fn sizes(&self, family: Family) -> &[usize] {
        match family {
            Family::Knapsack => &self.knapsack_sizes,
            Family::Tsp => &self.tsp_sizes,
        }
    }
}
