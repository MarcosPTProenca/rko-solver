//! Parsing of the positional run flags accepted by the native `run` entry point.
//!
//! Objective:
//! - Turn the optional Python flags tuple into typed option values, keeping every
//!   documented shorter shape working.
//!
//! Technical approach:
//! - Require a tuple of two to thirteen elements and read each position with `field`, which
//!   falls back to the default when the tuple is shorter than that position.
//! - Element types are checked by extraction, so a wrong type is reported as a `TypeError`.
//! - The fifth element is the binary epoch reward flag; the sixth is the shake move-set name;
//!   the seventh is the cooperative Nelder-Mead evaluation budget, where `0` disables it; the
//!   eighth is the improvement schedule flag; the ninth is the swap neighborhood name,
//!   `exhaustive` or `sampled`; the tenth and eleventh are the blending kernel name and the
//!   per-gene mutation rate; the twelfth is the PSO boundary policy, `reject` or `reflect`; the
//!   thirteenth is the PSO ring-topology flag, where `false` keeps the global best.
//!
//! Flow (pseudocode):
//! 1. A missing flags argument yields the defaults.
//! 2. Reject any value that is not a tuple, and any tuple outside two to thirteen elements.
//! 3. Read positions 0 to 12 with their defaults and return the flags tuple.
//!
//! Important criteria:
//! - Shorter tuples keep the defaults, so existing callers are unaffected.
//! - Name validation happens later, in the typed parsers of `lib.rs`.
//!
//! Inputs/Outputs:
//! - Input: an optional Python object holding the flags tuple.
//! - Output: `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake, nelder_mead_budget, improvement_schedule, swap_neighborhood, blend_kernel, blend_mutation_rate, boundary, pso_ring_topology)`.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rko_core::operators::BlendSettings;

/// Parsed run flags as `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake, nelder_mead_budget, improvement_schedule, swap_neighborhood, blend_settings, boundary, pso_ring_topology, ils_acceptance, vns_options, grasp_construction, pso_motion, chaos_local_search, relative_temperature, brkga_cs_community, qtable_import, qtable_export, pso_stagnation_restart, rvnd_options, pool_credit)`.
pub(crate) struct RunFlags {
    pub(crate) prefill: bool,
    pub(crate) progress_schedule: bool,
    pub(crate) pool_replacement: String,
    pub(crate) prefill_collision: String,
    pub(crate) binary_epoch_reward: bool,
    pub(crate) shake_moves: String,
    pub(crate) nelder_mead_budget: u64,
    pub(crate) improvement_schedule: bool,
    pub(crate) swap_neighborhood: String,
    pub(crate) blend: BlendSettings,
    pub(crate) boundary: rko_core::boundary::Boundary,
    pub(crate) pso_ring_topology: bool,
    pub(crate) ils_acceptance: rko_core::mh::ils::IlsAcceptance,
    pub(crate) vns_options: rko_core::mh::vns::VnsOptions,
    pub(crate) grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction,
    pub(crate) pso_motion: rko_core::mh::pso::PsoMotionOptions,
    pub(crate) chaos_local_search: bool,
    pub(crate) relative_temperature: bool,
    pub(crate) brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule,
    pub(crate) qtable_import: Option<std::sync::Arc<rko_core::qlearning::QTableSnapshot>>,
    pub(crate) qtable_export: bool,
    pub(crate) pso_stagnation_restart: bool,
    pub(crate) rvnd_options: rko_core::local_search::RvndOptions,
    pub(crate) pool_credit: bool,
}

impl RunFlags {
    /// Applies these parsed flags onto a portfolio `Config`.
    ///
    /// # Arguments
    ///
    /// * `config` - Target configuration whose flag fields are updated.
    ///
    /// # Errors
    ///
    /// Returns a PyO3 `ValueError` when any string policy name fails parsing.
    pub(crate) fn apply_to(self, config: &mut rko_core::engine::Config) -> PyResult<()> {
        config.prefill = self.prefill;
        config.progress_schedule = self.progress_schedule;
        config.pool_replacement = self
            .pool_replacement
            .parse()
            .map_err(PyValueError::new_err)?;
        config.prefill_collision = self
            .prefill_collision
            .parse()
            .map_err(PyValueError::new_err)?;
        config.binary_epoch_reward = self.binary_epoch_reward;
        config.shake_moves = self.shake_moves.parse().map_err(PyValueError::new_err)?;
        config.nelder_mead_budget =
            (self.nelder_mead_budget > 0).then_some(self.nelder_mead_budget);
        config.improvement_schedule = self.improvement_schedule;
        config.swap_neighborhood = self
            .swap_neighborhood
            .parse()
            .map_err(PyValueError::new_err)?;
        config.blend = self.blend;
        config.boundary = self.boundary;
        config.pso_ring_topology = self.pso_ring_topology;
        config.ils_acceptance = self.ils_acceptance;
        config.vns_options = self.vns_options;
        config.grasp_construction = self.grasp_construction;
        config.pso_motion = self.pso_motion;
        config.chaos_local_search = self.chaos_local_search;
        config.relative_temperature = self.relative_temperature;
        config.brkga_cs_community = self.brkga_cs_community;
        config.qtable_import = self.qtable_import;
        config.qtable_export = self.qtable_export;
        config.pso_stagnation_restart = self.pso_stagnation_restart;
        config.rvnd_options = self.rvnd_options;
        config.pool_credit = self.pool_credit;
        Ok(())
    }
}

/// Parses run flags: `(prefill, progress_schedule)`, optionally followed by a replacement
/// policy name, a prefill collision policy name, the binary epoch reward flag, a shake
/// move-set name, the Nelder-Mead evaluation budget and the swap neighborhood name.
///
/// # Arguments
///
/// * `flags` - Tuple of two to thirteen elements, or `None` for the defaults.
///
/// # Returns
///
/// The parsed `RunFlags`; the policy defaults to `current`, the collision policy to `keep`,
/// the binary epoch reward to `false`, the shake set to `classic`, the budget to `0` and the
/// swap neighborhood to `exhaustive`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the value is not a tuple, its length is outside two to thirteen,
/// or an element has the wrong type.
pub(crate) fn parse_flags(flags: Option<&Bound<'_, PyAny>>) -> PyResult<RunFlags> {
    let Some(flags) = flags else {
        return Ok(defaults(false, false));
    };
    let tuple = checked_tuple(flags)?;
    let (prefill, progress, policy, collision) = read_head(&tuple)?;
    let (binary, shake, budget, swap) = read_tail(&tuple)?;
    let improvement = field(&tuple, 7, false)?;
    let (blend, boundary, ring, ils_acceptance) = read_experimental(&tuple)?;
    let (
        vns_options,
        grasp_construction,
        pso_motion,
        chaos_local_search,
        relative_temperature,
        pso_stagnation_restart,
    ) = read_v3_tail(&tuple)?;
    let (brkga_cs_community, qtable_import, qtable_export, rvnd_options, pool_credit) =
        read_extended_tail(&tuple)?;
    Ok(RunFlags {
        prefill,
        progress_schedule: progress,
        pool_replacement: policy,
        prefill_collision: collision,
        binary_epoch_reward: binary,
        shake_moves: shake,
        nelder_mead_budget: budget,
        improvement_schedule: improvement,
        swap_neighborhood: swap,
        blend,
        boundary,
        pso_ring_topology: ring,
        ils_acceptance,
        vns_options,
        grasp_construction,
        pso_motion,
        chaos_local_search,
        relative_temperature,
        brkga_cs_community,
        qtable_import,
        qtable_export,
        pso_stagnation_restart,
        rvnd_options,
        pool_credit,
    })
}

/// Builds the validated blending settings from the kernel name and mutation rate.
///
/// # Arguments
///
/// * `kernel` - Blending kernel name, parsed into `BlendKernel`.
/// * `rate` - Per-gene mutation rate, validated by `BlendSettings::new`.
///
/// # Returns
///
/// The validated `BlendSettings`.
///
/// # Errors
///
/// Returns a PyO3 `ValueError` when the kernel name or the rate is invalid.
pub(crate) fn blend_settings(
    kernel: String,
    rate: f64,
) -> PyResult<rko_core::operators::BlendSettings> {
    let kernel = kernel
        .parse::<rko_core::operators::BlendKernel>()
        .map_err(PyValueError::new_err)?;
    rko_core::operators::BlendSettings::new(kernel, rate).map_err(PyValueError::new_err)
}

/// Reads the experimental blend and PSO boundary positions: the blend settings at the tenth and
/// eleventh flags positions and the boundary policy name at the twelfth.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The validated blend settings and the PSO boundary policy name.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type, or a PyO3
/// `ValueError` when the kernel name or rate is invalid.
fn read_experimental(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<(
    BlendSettings,
    rko_core::boundary::Boundary,
    bool,
    rko_core::mh::ils::IlsAcceptance,
)> {
    let blend = read_blend(tuple)?;
    let boundary = field(tuple, 11, "reject".to_owned())?
        .parse::<rko_core::boundary::Boundary>()
        .map_err(PyValueError::new_err)?;
    let ring = field(tuple, 12, false)?;
    let ils_acceptance = field(tuple, 13, "strict".to_owned())?
        .parse::<rko_core::mh::ils::IlsAcceptance>()
        .map_err(PyValueError::new_err)?;
    Ok((blend, boundary, ring, ils_acceptance))
}

/// Reads the v3 tail flags (positions 14 to 20 and 24): VNS, GRASP, PSO motion, chaos LS, relative
/// temperature and PSO stagnation restart.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// `(vns_options, grasp_construction, pso_motion, chaos_local_search, relative_temperature, pso_stagnation_restart)`
/// with defaults for omitted positions.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` or `ValueError` when a present element has the wrong type or name.
fn read_v3_tail(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<(
    rko_core::mh::vns::VnsOptions,
    rko_core::mh::grasp_rcl::GraspConstruction,
    rko_core::mh::pso::PsoMotionOptions,
    bool,
    bool,
    bool,
)> {
    Ok((
        read_vns_options(tuple)?,
        read_grasp_construction(tuple)?,
        read_pso_motion(tuple)?,
        field(tuple, 19, false)?,
        field(tuple, 20, false)?,
        field(tuple, 24, false)?,
    ))
}

/// Reads the twenty-third and twenty-fourth flags positions (indices 22 and 23): the Q-table snapshot text to
/// warm-start from (empty for a cold start) and the export flag.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The decoded shared snapshot, or `None` when no import text is given, and the export flag,
/// `false` when absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element has the wrong type, or a PyO3 `ValueError` when
/// the snapshot text fails schema, grid or value validation.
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

/// Decoded tail of the run flags: BRKGA-CS community rule, Q-table snapshot and export flag,
/// RVND options and the pool-credit flag.
type ExtendedTail = (
    rko_core::mh::brkga_cs_community::CommunityRule,
    Option<std::sync::Arc<rko_core::qlearning::QTableSnapshot>>,
    bool,
    rko_core::local_search::RvndOptions,
    bool,
);

/// Reads positions 21 to 23 and 25 to 27: BRKGA-CS community rule, Q-table exchange and RVND options.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// `(brkga_cs_community, qtable_import, qtable_export, rvnd_options)` with defaults for omitted positions.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` or `ValueError` when a present element has the wrong type or value.
fn read_extended_tail(tuple: &Bound<'_, PyTuple>) -> PyResult<ExtendedTail> {
    let brkga_cs_community = read_brkga_cs_community(tuple)?;
    let (qtable_import, qtable_export) = read_qtable(tuple)?;
    let order = field(tuple, 25, "fixed".to_owned())?
        .parse::<rko_core::local_search::RvndOrder>()
        .map_err(PyValueError::new_err)?;
    let max_sweeps = field(tuple, 26, 0_usize)?;
    let pool_credit = field(tuple, 28, false)?;
    let rvnd_options = rko_core::local_search::RvndOptions {
        order,
        max_sweeps: (max_sweeps > 0).then_some(max_sweeps),
        include_nelder_mead: field(tuple, 27, true)?,
    };
    Ok((
        brkga_cs_community,
        qtable_import,
        qtable_export,
        rvnd_options,
        pool_credit,
    ))
}

/// Reads the fifteenth and sixteenth flags positions for VNS initialization and plateau mode.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `VnsOptions` built from positions 14 and 15, defaulting to single start and strict mode.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_vns_options(tuple: &Bound<'_, PyTuple>) -> PyResult<rko_core::mh::vns::VnsOptions> {
    let init_starts = field(tuple, 14, 1_usize)?;
    let plateau_acceptance = field(tuple, 15, false)?;
    Ok(rko_core::mh::vns::VnsOptions {
        init_starts,
        plateau_acceptance,
    })
}

/// Reads the seventeenth flags position for the GRASP construction policy.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The parsed `GraspConstruction`, defaulting to `Legacy` when absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element has the wrong type, or a PyO3 `ValueError`
/// when the policy name is unknown.
fn read_grasp_construction(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<rko_core::mh::grasp_rcl::GraspConstruction> {
    field(tuple, 16, "legacy".to_owned())?
        .parse::<rko_core::mh::grasp_rcl::GraspConstruction>()
        .map_err(PyValueError::new_err)
}

/// Reads the eighteenth and nineteenth flags positions for PSO velocity init and reflected sign.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The `PsoMotionOptions` built from positions 17 and 18, defaulting to unit init and unchanged
/// reflected velocity.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element has the wrong type, or a PyO3 `ValueError` when
/// the velocity initialization policy name is unknown.
fn read_pso_motion(tuple: &Bound<'_, PyTuple>) -> PyResult<rko_core::mh::pso::PsoMotionOptions> {
    let velocity_init = field(tuple, 17, "unit".to_owned())?
        .parse::<rko_core::mh::pso::PsoVelocityInit>()
        .map_err(PyValueError::new_err)?;
    let reflect_velocity = field(tuple, 18, false)?;
    Ok(rko_core::mh::pso::PsoMotionOptions {
        velocity_init,
        reflect_velocity,
    })
}

/// Reads the twenty-second flags position (index 21) for the BRKGA-CS community rule.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The parsed `CommunityRule`, defaulting to `Legacy` when absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element has the wrong type, or a PyO3 `ValueError`
/// when the rule name is unknown.
fn read_brkga_cs_community(
    tuple: &Bound<'_, PyTuple>,
) -> PyResult<rko_core::mh::brkga_cs_community::CommunityRule> {
    field(tuple, 21, "legacy".to_owned())?
        .parse::<rko_core::mh::brkga_cs_community::CommunityRule>()
        .map_err(PyValueError::new_err)
}

/// Reads the tenth and eleventh flags positions, using the dense kernel and the default rate
/// when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The validated blending settings built from the kernel name and the per-gene mutation rate.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type, or a PyO3 `ValueError`
/// when the kernel name or rate is invalid.
fn read_blend(tuple: &Bound<'_, PyTuple>) -> PyResult<BlendSettings> {
    let kernel = field(tuple, 9, "dense".to_owned())?;
    let rate = field(tuple, 10, rko_core::operators::DEFAULT_BLEND_MUTATION_RATE)?;
    blend_settings(kernel, rate)
}

/// Reads the first four flags positions, using their defaults when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The prefill flag, the progress flag, the replacement policy and the collision policy.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_head(tuple: &Bound<'_, PyTuple>) -> PyResult<(bool, bool, String, String)> {
    Ok((
        field(tuple, 0, false)?,
        field(tuple, 1, false)?,
        field(tuple, 2, "current".to_owned())?,
        field(tuple, 3, "keep".to_owned())?,
    ))
}

/// Reads the fifth to eighth flags positions, using their defaults when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The binary epoch reward flag, the shake move-set name, the Nelder-Mead budget and the swap
/// neighborhood name.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_tail(tuple: &Bound<'_, PyTuple>) -> PyResult<(bool, String, u64, String)> {
    Ok((
        field(tuple, 4, false)?,
        field(tuple, 5, "classic".to_owned())?,
        field(tuple, 6, 0_u64)?,
        field(tuple, 8, "exhaustive".to_owned())?,
    ))
}

/// Casts the flags value to a tuple and checks that it has two to thirteen elements.
///
/// # Arguments
///
/// * `flags` - Python object supplied as the flags argument.
///
/// # Returns
///
/// The same object as a tuple.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the value is not a tuple or its length is outside two to twenty-four.
fn checked_tuple<'py>(flags: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let tuple = flags.cast::<PyTuple>()?.clone();
    if (2..=29).contains(&tuple.len()) {
        Ok(tuple)
    } else {
        Err(PyTypeError::new_err(format!(
            "run flags must be a tuple of 2 to 29 elements, got {}",
            tuple.len()
        )))
    }
}

/// Extracts one position of the flags tuple, or returns the default when it is absent.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
/// * `index` - Zero-based position to read.
/// * `default` - Value returned when the tuple is shorter than `index + 1`.
///
/// # Returns
///
/// The extracted element, or `default` when the position is absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element exists but cannot be extracted as `T`.
fn field<'py, T>(tuple: &Bound<'py, PyTuple>, index: usize, default: T) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    if index < tuple.len() {
        tuple.get_item(index)?.extract::<T>()
    } else {
        Ok(default)
    }
}

/// Builds the flags tuple that keeps every option at its default.
///
/// # Arguments
///
/// * `prefill` - Whether the pool is prefilled.
/// * `progress` - Whether the progress schedule is enabled.
///
/// # Returns
///
/// The `RunFlags` with the default policy, collision, reward, shake names and budget.
fn defaults(prefill: bool, progress: bool) -> RunFlags {
    RunFlags {
        prefill,
        progress_schedule: progress,
        pool_replacement: "current".to_owned(),
        prefill_collision: "keep".to_owned(),
        binary_epoch_reward: false,
        shake_moves: "classic".to_owned(),
        nelder_mead_budget: 0,
        improvement_schedule: false,
        swap_neighborhood: "exhaustive".to_owned(),
        blend: rko_core::operators::BlendSettings::default(),
        boundary: rko_core::boundary::Boundary::Reject,
        pso_ring_topology: false,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        chaos_local_search: false,
        relative_temperature: false,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        qtable_import: None,
        qtable_export: false,
        pso_stagnation_restart: false,
        rvnd_options: rko_core::local_search::RvndOptions::default(),
        pool_credit: false,
    }
}
