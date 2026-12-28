//! Parsing of the metaheuristic policy-name flags of the native `run` entry point.
//!
//! Objective:
//! - Read the positional BRKGA parent-selection and population-growth names and the per-method
//!   intensification names (BRKGA, GA and PSO), the IPR strategy name and the GA generation
//!   policy, into typed `rko_core` values.
//!
//! Technical approach:
//! - Each position is read with the parent module's `field` helper, which falls back to the
//!   legacy default when the tuple is shorter; unknown names are rejected by the typed parsers.
//!
//! Flow (pseudocode):
//! 1. Read positions 29 and 30 into `BrkgaOptions` and position 41 into `IprOptions`.
//! 2. Read positions 31 (BRKGA), 32 (GA) and 33 (PSO) into `CandidateIntensification`.
//! 3. Read position 44 into `GaGeneration`.
//!
//! Important criteria:
//! - Omitted positions keep `non_elite`, `random`, `nelder_mead` and `legacy`, so legacy callers are unaffected.
//!
//! Inputs/Outputs:
//! - Input: a validated flags tuple.
//! - Output: `BrkgaOptions` and `CandidateIntensification`, or a PyO3 error for a bad value.

use super::field;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rko_core::local_search::{CandidateIntensification, Intensification};
use rko_core::mh::brkga::{BrkgaOptions, BrkgaParentSelection, BrkgaPopulationGrowth};
use rko_core::mh::ga::GaGeneration;
use rko_core::mh::ipr::{IprOptions, IprStrategy};

/// Reads positions 29 and 30 for BRKGA parent selection and adaptive population growth.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `BrkgaOptions` built from positions 29 and 30, defaulting to `non_elite` and `random`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element has the wrong type, or a PyO3 `ValueError` when
/// a policy name is unknown.
pub(super) fn read_brkga_options(tuple: &Bound<'_, PyTuple>) -> PyResult<BrkgaOptions> {
    let parent_selection = field(tuple, 29, "non_elite".to_owned())?
        .parse::<BrkgaParentSelection>()
        .map_err(PyValueError::new_err)?;
    let population_growth = field(tuple, 30, "random".to_owned())?
        .parse::<BrkgaPopulationGrowth>()
        .map_err(PyValueError::new_err)?;
    Ok(BrkgaOptions {
        parent_selection,
        population_growth,
    })
}

/// Reads positions 31 to 33 for the BRKGA, GA and PSO intensification policies.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `CandidateIntensification` built from positions 31 (BRKGA), 32 (GA) and 33 (PSO),
/// each defaulting to `nelder_mead` when absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element has the wrong type, or a PyO3 `ValueError` when
/// a policy name is unknown.
fn read_candidate_intensification(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<CandidateIntensification> {
    let policy = |index: usize| -> PyResult<Intensification> {
        field(tuple, index, "nelder_mead".to_owned())?
            .parse::<Intensification>()
            .map_err(PyValueError::new_err)
    };
    Ok(CandidateIntensification {
        brkga: policy(31)?,
        ga: policy(32)?,
        pso: policy(33)?,
    })
}

/// Reads position 41 for the IPR path-relinking strategy name.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `IprOptions` with the strategy named at position 41, defaulting to `legacy`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element is not a string, or a PyO3 `ValueError` when the
/// strategy name is unknown.
pub(super) fn read_ipr_options(tuple: &Bound<'_, PyTuple>) -> PyResult<IprOptions> {
    let strategy = field(tuple, 41, "legacy".to_owned())?
        .parse::<IprStrategy>()
        .map_err(PyValueError::new_err)?;
    Ok(IprOptions { strategy })
}

/// Reads position 44 for the GA generation policy name.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `GaGeneration` named at position 44, defaulting to `legacy`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element is not a string, or a PyO3 `ValueError` when the
/// policy name is unknown.
fn read_ga_generation(tuple: &Bound<'_, PyTuple>) -> PyResult<GaGeneration> {
    field(tuple, 44, "legacy".to_owned())?
        .parse::<GaGeneration>()
        .map_err(PyValueError::new_err)
}

/// Reads the per-generation policies: intensification (positions 31 to 33) and GA generation (44).
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `CandidateIntensification` and `GaGeneration`, each at its legacy default when absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element has the wrong type, or a PyO3 `ValueError` when
/// a policy name is unknown.
pub(super) fn read_generation_policies(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<(CandidateIntensification, GaGeneration)> {
    Ok((
        read_candidate_intensification(tuple)?,
        read_ga_generation(tuple)?,
    ))
}
