//! Registered analysis of a complete study.
//!
//! Objective:
//! - Decide each comparison exactly as registered, with no inference for a partial panel.
//!
//! Technical approach:
//! - Solver seeds are averaged inside an instance; the instance is the unit.
//! - A one-sided sign test on the paired differences, ties dropped, and a percentile
//!   bootstrap interval of their mean.
//! - Holm adjustment over the four primary comparisons: evolved against seed and against
//!   random edits, in both families. Evolved against the first proposal is descriptive.
//!
//! Flow (pseudocode):
//! 1. Average the loss of each instance and arm.
//! 2. Form evolved minus control per instance and test it.
//! 3. Adjust the primary p-values and apply the success rule.
//!
//! Important criteria:
//! - Success needs the adjusted p below 0.05, the whole interval below zero and a mean
//!   reduction of at least the practical effect.
//!
//! Inputs/Outputs:
//! - Input: the measurements of every cell and the design.
//! - Output: `Vec<Comparison>`.

use crate::stream::Stream;
use crate::study::design::Arm;
use crate::study::design::Design;
use crate::study::design::Family;
use crate::study::ledger::Measurement;
use serde::Serialize;
use std::collections::BTreeMap;

/// Significance level of the adjusted sign test.
pub const ALPHA: f64 = 0.05;

/// Verdict of one comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Every criterion is met.
    Success,
    /// The interval lies above zero.
    NotSupported,
    /// A criterion is missing and the interval does not show harm.
    Inconclusive,
    /// Secondary comparison, never judged.
    Descriptive,
}

/// Paired comparison of the evolved decoder with one control in one family.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Comparison {
    /// Family.
    pub family: Family,
    /// Control arm.
    pub control: Arm,
    /// Evolved minus control of each instance, in instance name order.
    pub differences: Vec<f64>,
    /// Mean difference; negative favors the evolved decoder.
    pub mean: f64,
    /// Lower end of the 95% bootstrap interval.
    pub low: f64,
    /// Upper end of the 95% bootstrap interval.
    pub high: f64,
    /// Instances where the evolved decoder has the lower loss.
    pub wins: usize,
    /// Instances where it has the higher loss.
    pub losses: usize,
    /// Instances with equal loss.
    pub ties: usize,
    /// One-sided sign-test p-value.
    pub p_value: f64,
    /// Holm-adjusted p-value of a primary comparison.
    pub adjusted: Option<f64>,
    /// Verdict.
    pub verdict: Verdict,
}

/// Mean loss of each instance of a family for one arm, seeds averaged.
#[must_use]
pub fn instance_means(
    measurements: &[Measurement],
    family: Family,
    arm: Arm,
) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, (f64, u32)> = BTreeMap::new();
    for measurement in measurements {
        let cell = &measurement.cell;
        if cell.family == family && cell.arm == arm {
            let total = totals.entry(cell.instance.clone()).or_default();
            total.0 += measurement.loss;
            total.1 += 1;
        }
    }
    totals
        .into_iter()
        .map(|(name, (sum, count))| (name, sum / f64::from(count)))
        .collect()
}

/// Probability of at least `wins` successes in `trials` fair trials.
#[must_use]
pub fn sign_test(wins: usize, losses: usize) -> f64 {
    let trials = wins + losses;
    let mut term = 0.5_f64.powi(trials as i32);
    let mut tail = 0.0;
    for successes in 0..=trials {
        if successes >= wins {
            tail += term;
        }
        term *= (trials - successes) as f64 / (successes + 1) as f64;
    }
    tail.min(1.0)
}

/// Percentile 95% interval of the mean of resampled values.
fn bootstrap(values: &[f64], resamples: u32, stream: &mut Stream) -> (f64, f64) {
    let mut means: Vec<f64> = (0..resamples)
        .map(|_| {
            let total: f64 = (0..values.len())
                .map(|_| values[stream.index(values.len())])
                .sum();
            total / values.len() as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let at = |quantile: f64| means[((means.len() - 1) as f64 * quantile).round() as usize];
    (at(0.025), at(0.975))
}

/// Holm step-down adjustment, in the order of the input.
#[must_use]
pub fn holm(p_values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..p_values.len()).collect();
    order.sort_by(|&left, &right| p_values[left].total_cmp(&p_values[right]));
    let mut adjusted = vec![0.0; p_values.len()];
    let mut largest: f64 = 0.0;
    for (rank, index) in order.into_iter().enumerate() {
        largest = largest.max((p_values.len() - rank) as f64 * p_values[index]);
        adjusted[index] = largest.min(1.0);
    }
    adjusted
}

/// Applies the registered rule to a primary comparison.
fn judge(comparison: &Comparison, adjusted: f64, practical_effect: f64) -> Verdict {
    if adjusted < ALPHA && comparison.high < 0.0 && -comparison.mean >= practical_effect {
        Verdict::Success
    } else if comparison.low > 0.0 {
        Verdict::NotSupported
    } else {
        Verdict::Inconclusive
    }
}

/// Compares the evolved decoder with one control.
fn compare(
    measurements: &[Measurement],
    pair: (Family, Arm),
    design: &Design,
    stream: &mut Stream,
) -> Result<Comparison, String> {
    let (family, control) = pair;
    let evolved = instance_means(measurements, family, Arm::Evolved);
    let others = instance_means(measurements, family, control);
    let differences: Vec<f64> = evolved
        .iter()
        .filter_map(|(name, loss)| others.get(name).map(|other| loss - other))
        .collect();
    if differences.is_empty() || differences.len() != evolved.len() {
        return Err("the panel is not paired".to_owned());
    }
    let wins = differences.iter().filter(|value| **value < 0.0).count();
    let losses = differences.iter().filter(|value| **value > 0.0).count();
    let (low, high) = bootstrap(&differences, design.resamples, stream);
    Ok(Comparison {
        family,
        control,
        mean: differences.iter().sum::<f64>() / differences.len() as f64,
        low,
        high,
        wins,
        losses,
        ties: differences.len() - wins - losses,
        p_value: sign_test(wins, losses),
        adjusted: None,
        verdict: Verdict::Descriptive,
        differences,
    })
}

/// Analyzes a complete panel; `seed` fixes the bootstrap draws.
///
/// # Errors
///
/// Returns a message when an instance lacks an arm.
pub fn analyze(
    measurements: &[Measurement],
    design: &Design,
    seed: u64,
) -> Result<Vec<Comparison>, String> {
    let mut stream = Stream::new("rko-bootstrap-v1", &[seed]);
    let mut comparisons = Vec::new();
    for control in [Arm::Seed, Arm::Random, Arm::First] {
        for family in Family::ALL {
            comparisons.push(compare(
                measurements,
                (family, control),
                design,
                &mut stream,
            )?);
        }
    }
    let primary: Vec<f64> = comparisons
        .iter()
        .filter(|comparison| comparison.control != Arm::First)
        .map(|comparison| comparison.p_value)
        .collect();
    for (comparison, adjusted) in comparisons.iter_mut().zip(holm(&primary)) {
        comparison.verdict = judge(comparison, adjusted, design.practical_effect);
        comparison.adjusted = Some(adjusted);
    }
    Ok(comparisons)
}
