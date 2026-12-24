//! Parsing of the extended run-flag positions shared by the v3 and RKO 3.0 option groups.
//!
//! Objective:
//! - Read the Q-table, RVND, pool credit, BRKGA, IPR, Nelder-Mead exchange, SA cycle and DE
//!   option groups from their fixed positions of the Python flags tuple.
//!
//! Technical approach:
//! - Each reader extracts its positions with `field` or a typed helper, so a wrong element
//!   type is reported as a `TypeError` and a missing position keeps its legacy default.
//! - `read_extended_tail` gathers the groups into one tuple consumed by `parse_flags`.
//!
//! Flow (pseudocode):
//! 1. Read the Q-table snapshot text and export flag (positions 22 and 23).
//! 2. Read the RVND, pool credit, BRKGA, Nelder-Mead exchange, SA cycle, IPR and DE groups.
//! 3. Return the gathered tuple to `parse_flags`.
//!
//! Important criteria:
//! - Shorter tuples keep every legacy default, so existing callers are unaffected.
//!
//! Inputs/Outputs:
//! - Input: the validated flags tuple.
//! - Output: typed option groups for `RunFlags`.

use super::field;
use super::mh_policies::{read_brkga_options, read_ipr_options};
use super::read_brkga_cs_community;
use crate::de_flags::read_de_options;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rko_core::mh::brkga::BrkgaOptions;
use rko_core::mh::de::DeOptions;
use rko_core::mh::ipr::IprOptions;
use rko_core::mh::sa_cycle::SaCycleOptions;
use rko_core::nm_exchange::{DEFAULT_TAU_MAX_NM, DEFAULT_TAU_MIN_NM, NmExchangeOptions};

/// Reads positions 22 and 23: Q-table snapshot text and export flag.
///
/// # Arguments
/// * `tuple` - Validated flags tuple.
///
/// # Returns
/// The decoded shared snapshot (or `None`) and export flag.
///
/// # Errors
/// Returns a PyO3 `TypeError` or `ValueError` on invalid type or snapshot text.
fn read_qtable(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<(
    Option<std::sync::Arc<rko_core::qlearning::QTableSnapshot>>,
    bool,
)> {
    let text: String = field(tuple, 22, String::new())?;
    let snapshot = if text.is_empty() {
        None
    } else {
        let decoded =
            rko_core::qlearning::QTableSnapshot::decode(&text).map_err(PyValueError::new_err)?;
        Some(std::sync::Arc::new(decoded))
    };
    Ok((snapshot, field(tuple, 23, false)?))
}

pub(super) type ExtendedTail = (
    rko_core::mh::brkga_cs_community::CommunityRule,
    Option<std::sync::Arc<rko_core::qlearning::QTableSnapshot>>,
    bool,
    rko_core::local_search::RvndOptions,
    bool,
    BrkgaOptions,
    NmExchangeOptions,
    SaCycleOptions,
    IprOptions,
    DeOptions,
);

/// Reads positions 25 to 27 for RVND order, sweep cap and inline Nelder-Mead.
fn read_rvnd_options(tuple: &Bound<'_, PyTuple>) -> PyResult<rko_core::local_search::RvndOptions> {
    let order = field(tuple, 25, "fixed".to_owned())?
        .parse::<rko_core::local_search::RvndOrder>()
        .map_err(PyValueError::new_err)?;
    let max_sweeps = field(tuple, 26, 0_usize)?;
    Ok(rko_core::local_search::RvndOptions {
        order,
        max_sweeps: (max_sweeps > 0).then_some(max_sweeps),
        include_nelder_mead: field(tuple, 27, true)?,
    })
}

/// Reads positions 21 to 23 and 25 to 39: community rule, Q-table, RVND, pool credit, BRKGA, NM exchange and SA cycle options.
pub(super) fn read_extended_tail(tuple: &Bound<'_, PyTuple>) -> PyResult<ExtendedTail> {
    let brkga_cs_community = read_brkga_cs_community(tuple)?;
    let (qtable_import, qtable_export) = read_qtable(tuple)?;
    let rvnd_options = read_rvnd_options(tuple)?;
    let pool_credit = field(tuple, 28, false)?;
    let brkga_options = read_brkga_options(tuple)?;
    let nm_exchange = read_nm_exchange_options(tuple)?;
    let sa_cycle = read_sa_cycle_options(tuple)?;
    let ipr_options = read_ipr_options(tuple)?;
    let de_options = read_de_options(tuple)?;
    Ok((
        brkga_cs_community,
        qtable_import,
        qtable_export,
        rvnd_options,
        pool_credit,
        brkga_options,
        nm_exchange,
        sa_cycle,
        ipr_options,
        de_options,
    ))
}

/// Reads positions 34 to 36 for interval-gated Nelder-Mead information exchange.
fn read_nm_exchange_options(tuple: &Bound<'_, PyTuple>) -> PyResult<NmExchangeOptions> {
    let options = NmExchangeOptions {
        enabled: field(tuple, 34, false)?,
        tau_min: field(tuple, 35, DEFAULT_TAU_MIN_NM)?,
        tau_max: field(tuple, 36, DEFAULT_TAU_MAX_NM)?,
    };
    options
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(options)
}

/// Reads positions 37 to 39 for opt-in RKO 3.0 SA cycle controls.
fn read_sa_cycle_options(tuple: &Bound<'_, PyTuple>) -> PyResult<SaCycleOptions> {
    Ok(SaCycleOptions {
        cycle_qlearning: field(tuple, 37, false)?,
        improving_level_rvnd: field(tuple, 38, false)?,
        nonimproving_cycle_restart: field(tuple, 39, false)?,
    })
}
