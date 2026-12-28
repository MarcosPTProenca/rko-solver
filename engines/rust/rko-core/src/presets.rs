//! Default parameters of every algorithm.
//!
//! Objective:
//! - Give native callers the offline values, online grids and default portfolio of every
//!   algorithm without reading a configuration file.
//!
//! Technical approach:
//! - One table per algorithm holds the offline vector and the online axes, both in the axis
//!   order the algorithm reads them.
//! - Online states are the cartesian product of the axes, last axis fastest, without the
//!   combinations that violate a joint constraint.
//!
//! Flow (pseudocode):
//! 1. Look up the table of the algorithm.
//! 2. For an adaptive search, enumerate and filter the online states.
//! 3. Return the `Spec`; adaptive is dropped when the algorithm has no online axes.
//!
//! Important criteria:
//! - `tests/golden_runs.rs` freezes complete seeded runs; changing a value changes them.
//!
//! Inputs/Outputs:
//! - Input: an `Algorithm` and whether Q-learning selects its parameters.
//! - Output: a validated `Spec`, or the default portfolio.

use crate::mh::Algorithm;
use crate::mh::Spec;
use crate::qlearning::ActionSpace;

/// Offline values and online axes of one algorithm.
type Table = (&'static [f64], &'static [&'static [f64]]);

/// Algorithms of the default portfolio, in submission order.
pub const DEFAULT_PORTFOLIO: [Algorithm; 10] = [
    Algorithm::Sa,
    Algorithm::Ils,
    Algorithm::Vns,
    Algorithm::Lns,
    Algorithm::Brkga,
    Algorithm::BrkgaCs,
    Algorithm::Pso,
    Algorithm::Ga,
    Algorithm::Grasp,
    Algorithm::Ipr,
];

/// Parameter tables, indexed by the discriminant of [`Algorithm`].
const TABLES: [Table; 18] = [
    (
        &[
            1027.0,
            340.386_393_361_779_2,
            0.860_136_054_837_377_1,
            0.003_520_489_337_755_517_5,
            0.008_242_788_398_191_462,
        ],
        &[
            &[250.0, 500.0, 750.0, 1000.0],
            &[100_000.0, 500_000.0, 1_000_000.0],
            &[0.97, 0.98, 0.99],
            &[0.01, 0.03, 0.05],
            &[0.05, 0.08, 0.10],
        ],
    ),
    (
        &[0.10, 0.20],
        &[&[0.05, 0.10, 0.20, 0.30], &[0.10, 0.20, 0.30, 0.40]],
    ),
    (&[5.0, 0.05], &[&[3.0, 5.0, 7.0], &[0.05, 0.10, 0.20]]),
    (
        &[0.10, 0.30, 10_000.0, 0.95],
        &[
            &[0.05, 0.10, 0.15],
            &[0.15, 0.20, 0.25],
            &[1000.0, 10_000.0],
            &[0.95, 0.96],
        ],
    ),
    (&[50.0, 0.15, 0.10, 0.70], &GENETIC_AXES),
    (&[50.0, 0.15, 0.10, 0.70, 0.60], &GENETIC_AXES),
    (
        &[30.0, 2.0, 2.0, 0.70],
        &[
            &[20.0, 30.0, 50.0],
            &[1.5, 2.0, 2.5],
            &[1.5, 2.0, 2.5],
            &[0.4, 0.7, 0.9],
        ],
    ),
    (
        &[50.0, 0.80, 0.02],
        &[
            &[30.0, 50.0, 100.0],
            &[0.60, 0.80, 0.90],
            &[0.01, 0.02, 0.05],
        ],
    ),
    (
        &[0.125, 0.000_98],
        &[
            &[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
            &[0.125, 0.0625],
            &[0.000_98, 0.000_49],
        ],
    ),
    (&[], &[]),
    (&[], &[]),
    (
        &[20.0, 0.5, 0.6],
        &[&[10.0, 20.0, 40.0], &[0.3, 0.5, 0.7], &[0.4, 0.6, 0.8]],
    ),
    (&[0.10, 0.40, 3.0], &[]),
    (
        &[1000.0, 20.0, 0.50, 0.05, 0.25],
        &[
            &[500.0, 1000.0],
            &[10.0, 20.0],
            &[0.70, 0.80, 0.90],
            &[0.05],
            &[0.25],
        ],
    ),
    (
        &[40.0, 0.35, 0.20, 0.10, 0.0],
        &[
            &[30.0, 50.0],
            &[0.20, 0.35, 0.50],
            &[0.15, 0.30],
            &[0.05, 0.20],
        ],
    ),
    (
        &[50.0, 2.0, 0.01, 0.85],
        &[&[50.0, 75.0], &[2.0, 3.0], &[0.01, 0.1, 0.3], &[0.80, 0.85]],
    ),
    (
        &[0.20, 0.25, 10.0],
        &[&[0.10, 0.20, 0.35], &[0.10, 0.25, 0.50], &[5.0, 10.0, 20.0]],
    ),
    (
        &[0.10, 0.30, 0.50, 0.90],
        &[
            &[0.05, 0.10, 0.15],
            &[0.20, 0.30, 0.40],
            &[0.20, 0.50, 1.0],
            &[0.85, 0.90, 0.95],
        ],
    ),
];

/// Online axes shared by BRKGA and BRKGA-CS: population, elite, mutants and elite bias.
const GENETIC_AXES: [&[f64]; 4] = [
    &[30.0, 50.0, 100.0],
    &[0.10, 0.15, 0.20],
    &[0.05, 0.10, 0.15],
    &[0.60, 0.70, 0.80],
];

/// Every combination of the axes, last axis fastest.
fn product(axes: &[&[f64]]) -> Vec<Vec<f64>> {
    axes.iter().fold(vec![Vec::new()], |states, axis| {
        states
            .iter()
            .flat_map(|state| {
                axis.iter()
                    .map(|&value| state.iter().copied().chain([value]).collect())
            })
            .collect()
    })
}

/// The default search of `algorithm`.
///
/// `adaptive` requests Q-learning control over the online grid and is ignored by algorithms
/// that have none.
#[must_use]
pub fn spec(algorithm: Algorithm, adaptive: bool) -> Spec {
    let (offline, axes) = TABLES[algorithm as usize];
    let adaptive = adaptive && !axes.is_empty();
    let states = if adaptive {
        let mut states = product(axes);
        states.retain(|state| algorithm.validate_values(state, true).is_ok());
        states
    } else {
        Vec::new()
    };
    Spec {
        algorithm,
        offline: offline.to_vec(),
        states,
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

/// The adaptive default portfolio.
#[must_use]
pub fn portfolio() -> Vec<Spec> {
    DEFAULT_PORTFOLIO
        .into_iter()
        .map(|algorithm| spec(algorithm, true))
        .collect()
}
