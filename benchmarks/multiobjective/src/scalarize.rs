//! Fixed scalarizations of the two objectives.
//!
//! Objective:
//! - Turn one preference vector into the finite minimization cost the core expects.
//!
//! Technical approach:
//! - Gaps to a reference point above both objective maxima are normalized by that point,
//!   which comes from the Dantzig bound of each objective and never from a reference front.
//! - Weighted sum adds the weighted gaps; augmented Tchebycheff takes the largest weighted
//!   gap plus a small multiple of the plain sum.
//!
//! Flow (pseudocode):
//! 1. Bound each objective and derive the reference point.
//! 2. Spread strictly positive weights over the runs.
//! 3. Score each decoded vector.
//!
//! Important criteria:
//! - A scalarization never changes during a run.
//! - Weighted sum cannot prefer an unsupported point over every supported one.
//!
//! Inputs/Outputs:
//! - Input: instance, rule, weight index and an objective vector.
//! - Output: a finite cost, lower is better.

use crate::evaluator::Evaluator;
use crate::instance::Instance;
use crate::instance::Objectives;
use rko_core::problem::Problem;

/// Weight of the augmentation term of the Tchebycheff rule.
pub const AUGMENTATION: f64 = 0.001;

/// Scalarizing function of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Normalized weighted sum.
    WeightedSum,
    /// Weighted augmented Tchebycheff.
    Tchebycheff,
}

/// One fixed preference over the two objectives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scalarization {
    /// Scalarizing function.
    pub rule: Rule,
    /// Strictly positive objective weights summing to one.
    pub weights: [f64; 2],
    /// Point strictly above each objective maximum.
    pub reference: [f64; 2],
}

/// Returns one more than the Dantzig bound of one objective.
fn utopia(instance: &Instance, axis: usize) -> f64 {
    let mut items: Vec<_> = instance.items.iter().collect();
    items.sort_by(|a, b| {
        let left = u128::from(a.profit[axis]) * u128::from(b.weight);
        let right = u128::from(b.profit[axis]) * u128::from(a.weight);
        right.cmp(&left).then(a.weight.cmp(&b.weight))
    });
    let mut room = instance.capacity;
    let mut bound = 0.0;
    for item in items {
        if item.weight <= room {
            room -= item.weight;
            bound += item.profit[axis] as f64;
        } else {
            bound += item.profit[axis] as f64 * room as f64 / item.weight as f64;
            break;
        }
    }
    bound.floor() + 1.0
}

impl Scalarization {
    /// Builds run `index` of `count`, with first weight `(index + 0.5) / count`.
    #[must_use]
    pub fn spread(instance: &Instance, rule: Rule, index: usize, count: usize) -> Self {
        let first = (index as f64 + 0.5) / count as f64;
        Self {
            rule,
            weights: [first, 1.0 - first],
            reference: [utopia(instance, 0), utopia(instance, 1)],
        }
    }

    /// Finite minimization cost of an objective vector.
    #[must_use]
    pub fn cost(&self, objectives: Objectives) -> f64 {
        let gap =
            |axis: usize| (self.reference[axis] - objectives[axis] as f64) / self.reference[axis];
        let gaps = [gap(0), gap(1)];
        let weighted = [self.weights[0] * gaps[0], self.weights[1] * gaps[1]];
        match self.rule {
            Rule::WeightedSum => weighted[0] + weighted[1],
            Rule::Tchebycheff => weighted[0].max(weighted[1]) + AUGMENTATION * (gaps[0] + gaps[1]),
        }
    }
}

/// The scalar problem the unchanged core searches.
#[derive(Debug)]
pub struct Scalarized<'a> {
    /// Shared counting decoder.
    pub evaluator: &'a Evaluator<'a>,
    /// Preference of this run.
    pub scalarization: Scalarization,
}

impl Problem for Scalarized<'_> {
    /// One key per item.
    fn dimension(&self) -> usize {
        self.evaluator.instance().items.len()
    }

    /// Decodes the keys and applies the fixed scalarization.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.scalarization.cost(self.evaluator.evaluate(keys))
    }
}
