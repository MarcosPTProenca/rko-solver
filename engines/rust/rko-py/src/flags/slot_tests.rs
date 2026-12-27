//! Regression of the positional slot assignments of the native run flags.
//!
//! Objective:
//! - Fail when two positions of the Python flags tuple are swapped, shared or retyped, or when
//!   a shorter tuple stops keeping the defaults.
//!
//! Technical approach:
//! - `slots.json` lists, per position, the option name, its default and one non-default value;
//!   the Python writer test reads the same file, so writer and reader share one contract.
//! - `SLOTS` states which `Config` field each position must change. The parsed `Config` is
//!   compared with that expectation through its `Debug` form inside an embedded interpreter.
//!
//! Flow (pseudocode):
//! 1. Change one position at a time and expect exactly one field to change; the two interval
//!    bounds are changed together with the gating switch the reader requires.
//! 2. Parse every prefix of the all-non-default tuple and expect defaults for omitted positions.
//!
//! Important criteria:
//! - A position appended to the reader is covered once it is added to `slots.json` and `SLOTS`.
//!
//! Inputs/Outputs:
//! - Input: the shared `slots.json` table.
//! - Output: test assertions.

use super::parse_flags;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rko_core::engine::Config;
use rko_core::local_search::{Intensification, RvndOrder};
use rko_core::mh::brkga::{BrkgaParentSelection, BrkgaPopulationGrowth};
use rko_core::mh::brkga_cs_community::CommunityRule;
use rko_core::mh::grasp_rcl::GraspConstruction;
use rko_core::mh::ils::IlsAcceptance;
use rko_core::mh::ipr::IprStrategy;
use rko_core::mh::pso::PsoVelocityInit;
use rko_core::qlearning::QTableSnapshot;
use std::sync::Arc;

/// Table of positions shared with the Python writer test.
const TABLE: &str = include_str!("slots.json");

/// Option name of one position and the change its non-default value makes to `Config`.
type Slot = (&'static str, fn(&mut Config));

/// Expected effect of every position, in tuple order.
const SLOTS: [Slot; 44] = [
    ("prefill_pool", |c| c.prefill = true),
    ("progress_schedule", |c| c.progress_schedule = true),
    ("pool_replacement", |c| {
        c.pool_replacement = rko_core::pool::ReplacementPolicy::RankCosine
    }),
    ("prefill_collision", |c| {
        c.prefill_collision = rko_core::seeding::PrefillCollision::V3Perturb
    }),
    ("binary_epoch_reward", |c| c.binary_epoch_reward = true),
    ("shake_moves", |c| {
        c.shake_moves = rko_core::operators::ShakeMoves::RankBlockReversal { changed_keys: 3 }
    }),
    ("nelder_mead_budget", |c| c.nelder_mead_budget = Some(37)),
    ("improvement_schedule", |c| c.improvement_schedule = true),
    ("swap_neighborhood", |c| {
        c.swap_neighborhood = rko_core::local_search::SwapNeighborhood::Sampled
    }),
    ("blend_kernel", |c| {
        c.blend.kernel = rko_core::operators::BlendKernel::Sparse
    }),
    ("blend_mutation_rate", |c| c.blend.mutation_rate = 0.25),
    ("boundary", |c| {
        c.boundary = rko_core::boundary::Boundary::Reflect
    }),
    ("pso_ring_topology", |c| c.pso_ring_topology = true),
    ("ils_acceptance", |c| {
        c.ils_acceptance = IlsAcceptance::StagnationRestart
    }),
    ("vns_init_starts", |c| c.vns_options.init_starts = 7),
    ("vns_plateau_acceptance", |c| {
        c.vns_options.plateau_acceptance = true
    }),
    ("grasp_construction", |c| {
        c.grasp_construction = GraspConstruction::V3Rcl
    }),
    ("pso_velocity_init", |c| {
        c.pso_motion.velocity_init = PsoVelocityInit::Symmetric
    }),
    ("pso_reflect_velocity", |c| {
        c.pso_motion.reflect_velocity = true
    }),
    ("chaos_local_search", |c| c.chaos_local_search = true),
    ("relative_temperature", |c| c.relative_temperature = true),
    ("brkga_cs_community", |c| {
        c.brkga_cs_community = CommunityRule::V3
    }),
    ("qtable_import", |c| c.qtable_import = Some(snapshot())),
    ("qtable_export_dir", |c| c.qtable_export = true),
    ("pso_stagnation_restart", |c| {
        c.pso_stagnation_restart = true
    }),
    ("rvnd_order", |c| c.rvnd_options.order = RvndOrder::Random),
    ("rvnd_max_sweeps", |c| c.rvnd_options.max_sweeps = Some(11)),
    ("rvnd_nelder_mead", |c| {
        c.rvnd_options.include_nelder_mead = false
    }),
    ("pool_credit", |c| c.pool_credit = true),
    ("brkga_parent_selection", |c| {
        c.brkga_options.parent_selection = BrkgaParentSelection::Mixed
    }),
    ("brkga_population_growth", |c| {
        c.brkga_options.population_growth = BrkgaPopulationGrowth::Offspring
    }),
    ("brkga_intensification", |c| {
        c.candidate_intensification.brkga = Intensification::Rvnd
    }),
    ("ga_intensification", |c| {
        c.candidate_intensification.ga = Intensification::Rvnd
    }),
    ("pso_intensification", |c| {
        c.candidate_intensification.pso = Intensification::Rvnd
    }),
    ("nm_exchange_gating", |c| c.nm_exchange.enabled = true),
    ("tau_min_nm", |c| c.nm_exchange.tau_min = 0.01),
    ("tau_max_nm", |c| c.nm_exchange.tau_max = 0.35),
    ("sa_cycle_qlearning", |c| c.sa_cycle.cycle_qlearning = true),
    ("sa_improving_level_rvnd", |c| {
        c.sa_cycle.improving_level_rvnd = true
    }),
    ("sa_nonimproving_cycle_restart", |c| {
        c.sa_cycle.nonimproving_cycle_restart = true
    }),
    ("restart_fraction", |c| c.restart_fraction = 0.5),
    ("ipr_strategy", |c| {
        c.ipr_options.strategy = IprStrategy::Grapr
    }),
    ("de_metropolis", |c| c.de_options.metropolis = true),
    ("de_best_refinement", |c| {
        c.de_options.best_refinement = true
    }),
];

/// Position of `nm_exchange_gating`.
const GATING: usize = 34;

/// Options the reader rejects unless `nm_exchange_gating` is on.
const NEEDS_GATING: [&str; 2] = ["tau_min_nm", "tau_max_nm"];

/// Decodes the Q-table document stored as the non-default value of its position.
///
/// # Returns
///
/// The shared snapshot the reader is expected to build.
fn snapshot() -> Arc<QTableSnapshot> {
    Python::attach(|py| {
        let text: String = column(py, "option")
            .into_iter()
            .find_map(|value| {
                value
                    .extract::<String>()
                    .ok()
                    .filter(|text| text.starts_with("RKO-QTABLE"))
            })
            .expect("slots.json holds a Q-table document");
        Arc::new(QTableSnapshot::decode(&text).expect("valid Q-table document"))
    })
}

/// Reads one column of the shared table, checking that rows follow tuple order and `SLOTS`.
///
/// # Arguments
///
/// * `py` - Interpreter token.
/// * `key` - `default` or `option`.
///
/// # Returns
///
/// One Python value per position.
fn column<'py>(py: Python<'py>, key: &str) -> Vec<Bound<'py, PyAny>> {
    let rows = py
        .import("json")
        .and_then(|json| json.call_method1("loads", (TABLE,)))
        .expect("slots.json parses")
        .cast_into::<PyList>()
        .expect("slots.json is a list");
    assert_eq!(rows.len(), SLOTS.len());
    rows.iter()
        .enumerate()
        .map(|(position, row)| {
            let item = |name: &str| row.get_item(name).expect("row key");
            assert_eq!(item("slot").extract::<usize>().expect("slot"), position);
            let name: String = item("name").extract().expect("name");
            assert_eq!(name, SLOTS[position].0, "position {position}");
            item(key)
        })
        .collect()
}

/// Parses a flags tuple and renders the resulting `Config`.
///
/// # Arguments
///
/// * `py` - Interpreter token.
/// * `values` - Tuple elements in position order.
///
/// # Returns
///
/// The `Debug` form of the applied configuration.
fn parsed(py: Python<'_>, values: &[Bound<'_, PyAny>]) -> String {
    let tuple = PyTuple::new(py, values).expect("tuple");
    let mut config = Config::default();
    parse_flags(Some(tuple.as_any()))
        .and_then(|flags| flags.apply_to(&mut config))
        .unwrap_or_else(|error| panic!("{} elements: {error}", values.len()));
    format!("{config:?}")
}

/// Renders the default `Config` changed by the given positions.
///
/// # Arguments
///
/// * `slots` - Positions expected to hold non-default values.
///
/// # Returns
///
/// The `Debug` form of the expected configuration.
fn expected(slots: &[Slot]) -> String {
    let mut config = Config::default();
    for (_, change) in slots {
        change(&mut config);
    }
    format!("{config:?}")
}

#[test]
fn each_position_changes_only_its_own_field() {
    Python::initialize();
    Python::attach(|py| {
        let defaults = column(py, "default");
        let options = column(py, "option");
        assert_eq!(parsed(py, &defaults), expected(&[]));
        for (position, slot) in SLOTS.iter().enumerate() {
            let mut values = defaults.clone();
            values[position] = options[position].clone();
            let mut changed = vec![*slot];
            if NEEDS_GATING.contains(&slot.0) {
                values[GATING] = options[GATING].clone();
                changed.push(SLOTS[GATING]);
            }
            assert_ne!(expected(&[*slot]), expected(&[]), "{}", slot.0);
            assert_eq!(parsed(py, &values), expected(&changed), "{}", slot.0);
        }
    });
}

#[test]
fn every_tuple_length_keeps_defaults_for_omitted_positions() {
    Python::initialize();
    Python::attach(|py| {
        let defaults = column(py, "default");
        let options = column(py, "option");
        for length in 2..=SLOTS.len() {
            assert_eq!(parsed(py, &defaults[..length]), expected(&[]), "{length}");
            assert_eq!(
                parsed(py, &options[..length]),
                expected(&SLOTS[..length]),
                "{length}"
            );
        }
    });
}
