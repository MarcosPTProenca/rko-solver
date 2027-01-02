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
use std::str::FromStr;

/// Versioned parameter preset profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParameterProfile {
    /// Existing repository offline defaults, online grids and unrestricted Q-learning graph.
    #[default]
    Default,
    /// Opt-in RKO 3.0 offline defaults, online grids and adjacent Q-learning action space.
    V3,
}

impl FromStr for ParameterProfile {
    type Err = String;

    /// Parses `default` or `v3`.
    ///
    /// # Arguments
    ///
    /// * `text` - Profile identifier.
    ///
    /// # Returns
    ///
    /// The matching [`ParameterProfile`].
    ///
    /// # Errors
    ///
    /// Returns an error naming any unknown profile identifier.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "default" => Ok(Self::Default),
            "v3" => Ok(Self::V3),
            other => Err(format!(
                "unknown parameter profile {other:?}; use default or v3"
            )),
        }
    }
}

/// Offline values and online axes of one algorithm.
pub(crate) type Table = (&'static [f64], &'static [&'static [f64]]);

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

/// V3 online axes shared by BRKGA and BRKGA-CS: population, elite, mutants and elite bias.
const V3_GENETIC_AXES: [&[f64]; 4] = [
    &[50.0, 100.0, 200.0],
    &[0.10, 0.20, 0.25],
    &[0.10, 0.15, 0.20],
    &[0.65, 0.70, 0.75],
];

/// V3 parameter tables indexed by [`Algorithm`] discriminant (`None` means unsupported in V3).
const V3_TABLES: [Option<Table>; 18] = [
    Some((
        &[500.0, 1000.0, 0.98, 0.01, 0.05],
        &[
            &[250.0, 500.0, 1000.0],
            &[1000.0, 10_000.0, 100_000.0],
            &[0.95, 0.98, 0.99],
            &[0.01, 0.03, 0.05],
            &[0.05, 0.10, 0.15],
        ],
    )),
    Some((
        &[0.05, 0.20],
        &[&[0.05, 0.10, 0.15, 0.20], &[0.15, 0.25, 0.35, 0.45]],
    )),
    Some((&[6.0, 0.05], &[&[4.0, 6.0, 8.0], &[0.05, 0.10, 0.15]])),
    Some((
        &[0.05, 0.25, 1000.0, 0.95],
        &[
            &[0.05, 0.10, 0.15],
            &[0.20, 0.30, 0.40],
            &[1000.0, 10_000.0],
            &[0.95, 0.97],
        ],
    )),
    Some((&[100.0, 0.20, 0.15, 0.70], &V3_GENETIC_AXES)),
    Some((&[100.0, 0.20, 0.15, 0.70, 0.65], &V3_GENETIC_AXES)),
    Some((
        &[50.0, 2.0, 2.0, 0.729],
        &[
            &[25.0, 50.0, 100.0],
            &[1.5, 2.0, 2.5],
            &[1.5, 2.0, 2.5],
            &[0.5, 0.7, 0.9],
        ],
    )),
    Some((
        &[100.0, 0.85, 0.02],
        &[
            &[50.0, 100.0, 200.0],
            &[0.70, 0.85, 0.95],
            &[0.01, 0.02, 0.05],
        ],
    )),
    Some((
        &[0.125, 0.001_95],
        &[
            &[0.10, 0.30, 0.50, 0.70, 0.90],
            &[0.125, 0.0625],
            &[0.001_95, 0.000_98],
        ],
    )),
    Some(TABLES[Algorithm::Ipr as usize]),
    None,
    Some(TABLES[Algorithm::De as usize]),
    Some(TABLES[Algorithm::Eils as usize]),
    Some(TABLES[Algorithm::Ts as usize]),
    Some(TABLES[Algorithm::Eda as usize]),
    Some(TABLES[Algorithm::Acor as usize]),
    Some(TABLES[Algorithm::Ails2 as usize]),
    Some(TABLES[Algorithm::Alns as usize]),
];

/// Returns the V3 offline vector and online axes for supported algorithms.
fn v3_table(algorithm: Algorithm, adaptive: bool) -> Result<Table, String> {
    if adaptive && algorithm == Algorithm::Eils {
        return Err(
            "EILS: online (Q-learning) control is not supported by the v3 parameter profile"
                .to_owned(),
        );
    }
    V3_TABLES[algorithm as usize].ok_or_else(|| {
        format!(
            "{}: algorithm is not supported by the v3 parameter profile",
            algorithm.name()
        )
    })
}

/// Returns the offline vector and online axes of the default profile.
pub(crate) fn default_table(algorithm: Algorithm) -> Table {
    TABLES[algorithm as usize]
}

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

/// Builds feasible online states and adjacent action space for a V3 adaptive search.
fn v3_online(algorithm: Algorithm, axes: &[&[f64]]) -> (Vec<Vec<f64>>, ActionSpace) {
    let mut states = product(axes);
    states.retain(|state| algorithm.validate_values(state, true).is_ok());
    let action_space = ActionSpace::Adjacent {
        axes: axes.iter().map(|axis| axis.to_vec()).collect(),
    };
    (states, action_space)
}

/// Builds a validated `Spec` for `algorithm` under the selected [`ParameterProfile`].
///
/// `ParameterProfile::Default` reproduces [`spec`] identically. `ParameterProfile::V3` applies
/// mapped RKO 3.0 offline defaults, online grids and `ActionSpace::Adjacent` for adaptive runs,
/// and explicitly rejects unsupported methods (`MultiStart`, adaptive `EILS`).
///
/// # Arguments
///
/// * `algorithm` - Metaheuristic to configure.
/// * `adaptive` - Whether Q-learning selects parameters online.
/// * `profile` - Versioned parameter profile (`Default` or `V3`).
///
/// # Returns
///
/// A validated [`Spec`].
///
/// # Errors
///
/// Returns an error when `algorithm` or its adaptive mode is unsupported by `profile` or fails
/// domain validation.
pub fn spec_for_profile(
    algorithm: Algorithm,
    adaptive: bool,
    profile: ParameterProfile,
) -> Result<Spec, String> {
    if profile == ParameterProfile::Default {
        return Ok(spec(algorithm, adaptive));
    }
    let (offline, axes) = v3_table(algorithm, adaptive)?;
    let use_adaptive = adaptive && !axes.is_empty();
    let (states, action_space) = if use_adaptive {
        v3_online(algorithm, axes)
    } else {
        (Vec::new(), ActionSpace::Unrestricted)
    };
    let built = Spec {
        algorithm,
        offline: offline.to_vec(),
        states,
        adaptive: use_adaptive,
        action_space,
    };
    built.validate()?;
    Ok(built)
}

/// Builds a validated `Spec` applying an optional caller offline override over the profile.
///
/// Explicit `offline_override` takes precedence over profile defaults and is validated against
/// the algorithm's offline domain before returning.
///
/// # Arguments
///
/// * `algorithm` - Metaheuristic to configure.
/// * `adaptive` - Whether Q-learning selects parameters online.
/// * `profile` - Versioned parameter profile (`Default` or `V3`).
/// * `offline_override` - Optional caller-supplied offline parameter vector.
///
/// # Returns
///
/// A validated [`Spec`] with any override applied.
///
/// # Errors
///
/// Returns an error when the profile rejects `algorithm` or the override violates domain rules.
pub fn spec_with_override(
    algorithm: Algorithm,
    adaptive: bool,
    profile: ParameterProfile,
    offline_override: Option<&[f64]>,
) -> Result<Spec, String> {
    let mut built = spec_for_profile(algorithm, adaptive, profile)?;
    if let Some(values) = offline_override {
        algorithm.validate_values(values, false)?;
        built.offline = values.to_vec();
        built.validate()?;
    }
    Ok(built)
}

/// Builds the 10-algorithm default portfolio under the requested [`ParameterProfile`].
///
/// # Arguments
///
/// * `profile` - Versioned parameter profile (`Default` or `V3`).
/// * `adaptive` - Whether Q-learning is enabled for algorithms with online grids.
///
/// # Returns
///
/// Ordered vector of validated [`Spec`] entries for `DEFAULT_PORTFOLIO`.
#[must_use]
pub fn portfolio_for_profile(profile: ParameterProfile, adaptive: bool) -> Vec<Spec> {
    DEFAULT_PORTFOLIO
        .into_iter()
        .map(|algorithm| {
            spec_for_profile(algorithm, adaptive, profile)
                .expect("DEFAULT_PORTFOLIO algorithms are supported by every ParameterProfile")
        })
        .collect()
}
