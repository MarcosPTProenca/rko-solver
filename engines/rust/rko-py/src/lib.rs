//! Python bindings for the native RKO engine.
//!
//! Objective:
//! - Expose `rko_core` to Python as `rko_solver._native` with two problem kinds: a built-in
//!   Knapsack evaluated entirely in Rust and a callback problem wrapping a Python
//!   decoder/objective pair.
//!
//! Technical approach:
//! - `run` releases the GIL for the whole portfolio; callback problems re-attach on
//!   each evaluation, so scalar callbacks serialize on the GIL while native problems
//!   run fully parallel.
//! - Python exceptions raised inside callbacks are stored, converted into a
//!   non-finite cost to unwind the search, and re-raised unchanged afterwards.
//! - Results cross the boundary once, as plain dictionaries and lists.
//!
//! Flow (pseudocode):
//! 1. Python builds a problem object and algorithm specs.
//! 2. `run` converts the specs, detaches from the GIL and calls the selected engine.
//! 3. Reports and the incumbent are returned as Python containers.
//!
//! Important criteria:
//! - A callback receives a fresh array each call, never a view of engine memory.
//! - Panics inside the engine become Python `RuntimeError`s, never abort the process.
//! - A non-finite cost raises the same `ValueError` text as the Python engine.
//!
//! Inputs/Outputs:
//! - Input: a problem object, specs, a time limit, a seed and execution settings.
//! - Output: a dictionary with best keys/cost and per-search reports.

mod compiled;
mod decoder;
mod decoder_parse;
mod decoder_parse_data;
mod decoder_parse_predicates;
mod math_model;
mod program_ir;

use compiled::{CompiledAdapter, CompiledProblem};
use decoder::CompiledDecoderProblem;
use math_model::CompiledMathModelProblem;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use program_ir::CompiledDecoderProgramProblem;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::engine::{Config, EngineError, PortfolioResult};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::program_ir::{CompiledDecoderProgram, ProgramError};
use rko_core::qlearning::ActionSpace;
use std::sync::Mutex;

/// Built-in 0/1 Knapsack evaluated without touching Python.
#[pyclass(frozen, module = "rko_solver._native")]
struct KnapsackProblem {
    inner: Knapsack,
}

#[pymethods]
impl KnapsackProblem {
    #[new]
    fn new(profits: Vec<i64>, weights: Vec<i64>, capacity: i64) -> PyResult<Self> {
        if profits.len() != weights.len() || profits.is_empty() {
            return Err(PyValueError::new_err(
                "profits and weights must be nonempty and of equal length",
            ));
        }
        Ok(Self {
            inner: Knapsack::new(&profits, &weights, capacity),
        })
    }

    fn evaluate(&self, keys: Vec<f64>) -> PyResult<f64> {
        if keys.len() != self.inner.dimension() {
            return Err(PyValueError::new_err(
                "keys length must match the item count",
            ));
        }
        Ok(self.inner.evaluate(&keys))
    }

    fn solution(&self, keys: Vec<f64>) -> PyResult<(i64, i64, bool)> {
        if keys.len() != self.inner.dimension() {
            return Err(PyValueError::new_err(
                "keys length must match the item count",
            ));
        }
        Ok(self.inner.solution(&keys))
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
}

/// Python decoder/objective pair evaluated through the interpreter.
#[pyclass(frozen, module = "rko_solver._native")]
struct CallbackProblem {
    decoder: Py<PyAny>,
    cost: Py<PyAny>,
    dimension: usize,
    failure: Mutex<Option<PyErr>>,
}

#[pymethods]
impl CallbackProblem {
    #[new]
    fn new(decoder: Py<PyAny>, cost: Py<PyAny>, dimension: usize) -> PyResult<Self> {
        if dimension == 0 {
            return Err(PyValueError::new_err("dimension must be positive"));
        }
        Ok(Self {
            decoder,
            cost,
            dimension,
            failure: Mutex::new(None),
        })
    }
}

impl CallbackProblem {
    fn call(&self, keys: &[f64]) -> Result<f64, PyErr> {
        Python::attach(|py| {
            let array = PyArray1::from_slice(py, keys);
            let decoded = self.decoder.bind(py).call1((array,))?;
            self.cost.bind(py).call1((decoded,))?.extract::<f64>()
        })
    }
}

/// Python objective scoring a `(rows, dimension)` array into `rows` costs per call.
#[pyclass(frozen, module = "rko_solver._native")]
struct BatchProblem {
    objective: Py<PyAny>,
    dimension: usize,
    block: usize,
    failure: Mutex<Option<PyErr>>,
}

#[pymethods]
impl BatchProblem {
    #[new]
    fn new(objective: Py<PyAny>, dimension: usize, block: usize) -> PyResult<Self> {
        if dimension == 0 || block == 0 {
            return Err(PyValueError::new_err(
                "dimension and batch size must be positive",
            ));
        }
        Ok(Self {
            objective,
            dimension,
            block,
            failure: Mutex::new(None),
        })
    }
}

impl BatchProblem {
    fn call(&self, keys: &[f64], out: &mut [f64]) -> Result<(), PyErr> {
        Python::attach(|py| {
            let rows = out.len();
            let matrix = PyArray1::from_slice(py, keys).reshape([rows, self.dimension])?;
            let reply = self.objective.bind(py).call1((matrix,))?;
            if let Ok(array) = reply.extract::<PyReadonlyArray1<f64>>() {
                let costs = array.as_array();
                if costs.len() != rows {
                    return Err(PyValueError::new_err(format!(
                        "batch objective returned {} costs for {rows} rows",
                        costs.len()
                    )));
                }
                for (slot, &value) in out.iter_mut().zip(costs.iter()) {
                    *slot = value;
                }
                return Ok(());
            }
            let costs = reply.extract::<Vec<f64>>()?;
            if costs.len() != rows {
                return Err(PyValueError::new_err(format!(
                    "batch objective returned {} costs for {rows} rows",
                    costs.len()
                )));
            }
            out.copy_from_slice(&costs);
            Ok(())
        })
    }
}

struct BatchAdapter<'a>(&'a BatchProblem);

impl Problem for BatchAdapter<'_> {
    fn dimension(&self) -> usize {
        self.0.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let mut cost = [f64::NAN];
        self.evaluate_batch(keys, &mut cost);
        cost[0]
    }

    fn evaluate_batch(&self, keys: &[f64], out: &mut [f64]) {
        if let Err(error) = self.0.call(keys, out) {
            self.0
                .failure
                .lock()
                .expect("failure lock poisoned")
                .get_or_insert(error);
            out.fill(f64::NAN);
        }
    }

    fn batch_size(&self) -> usize {
        self.0.block
    }

    fn check_stride(&self) -> u32 {
        1
    }

    fn with_thread_context(&self, body: &mut dyn FnMut()) {
        Python::attach(|_| body());
    }
}

struct CallbackAdapter<'a>(&'a CallbackProblem);

impl Problem for CallbackAdapter<'_> {
    fn dimension(&self) -> usize {
        self.0.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        match self.0.call(keys) {
            Ok(value) => value,
            Err(error) => {
                self.0
                    .failure
                    .lock()
                    .expect("failure lock poisoned")
                    .get_or_insert(error);
                f64::NAN
            }
        }
    }

    fn check_stride(&self) -> u32 {
        1
    }

    fn with_thread_context(&self, body: &mut dyn FnMut()) {
        Python::attach(|_| body());
    }
}

/// `(name, offline, states, adaptive, adjacent_axes)`; `adjacent_axes` is `None` for the
/// unrestricted action space and the full grid axes for the adjacent one.
type SpecTuple = (String, Vec<f64>, Vec<Vec<f64>>, bool, Option<Vec<Vec<f64>>>);

/// One Python specification, accepting the legacy four-element tuple as unrestricted.
struct SpecInput(SpecTuple);

impl<'a, 'py> FromPyObject<'a, 'py> for SpecInput {
    type Error = PyErr;

    fn extract(borrowed: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let object = borrowed.to_owned();
        if let Ok(full) = object.extract::<SpecTuple>() {
            return Ok(Self(full));
        }
        let (name, offline, states, adaptive) =
            object.extract::<(String, Vec<f64>, Vec<Vec<f64>>, bool)>()?;
        Ok(Self((name, offline, states, adaptive, None)))
    }
}

/// Parses run flags: `(prefill, progress_schedule)`, optionally with a third policy name.
///
/// # Arguments
///
/// * `flags` - Tuple of two or three elements, or `None` for the defaults.
///
/// Returns `(prefill, progress_schedule, policy_name)`; the policy defaults to `current`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the tuple matches neither shape.
fn parse_flags(flags: Option<&Bound<'_, PyAny>>) -> PyResult<(bool, bool, String)> {
    let Some(flags) = flags else {
        return Ok((false, false, "current".to_owned()));
    };
    match flags.extract::<(bool, bool)>() {
        Ok((prefill, progress)) => Ok((prefill, progress, "current".to_owned())),
        Err(_) => flags.extract::<(bool, bool, String)>(),
    }
}

fn parse_specs(specs: Vec<SpecInput>) -> PyResult<Vec<Spec>> {
    specs
        .into_iter()
        .map(
            |SpecInput((name, offline, states, adaptive, adjacent_axes))| {
                let algorithm = Algorithm::parse(&name)
                    .ok_or_else(|| PyValueError::new_err(format!("Unknown algorithm: {name}")))?;
                let action_space = match adjacent_axes {
                    Some(axes) => ActionSpace::Adjacent { axes },
                    None => ActionSpace::Unrestricted,
                };
                Ok(Spec {
                    algorithm,
                    offline,
                    states,
                    adaptive,
                    action_space,
                })
            },
        )
        .collect()
}

fn initialization_to_dict<'py>(
    py: Python<'py>,
    init: &rko_core::engine::Initialization,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    entry.set_item("seed", init.seed)?;
    entry.set_item("evaluations", init.evaluations)?;
    entry.set_item("elapsed", init.elapsed)?;
    entry.set_item("pool_len", init.pool_len)?;
    Ok(entry)
}

fn result_to_dict<'py>(py: Python<'py>, result: &PortfolioResult) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("keys", result.best_keys.clone())?;
    output.set_item("cost", result.best_cost)?;
    output.set_item("elapsed", result.elapsed)?;
    output.set_item("workers", result.workers)?;
    if let Some(init) = &result.initialization {
        output.set_item("initialization", initialization_to_dict(py, init)?)?;
    }
    let reports = PyList::empty(py);
    for report in &result.reports {
        let entry = PyDict::new(py);
        entry.set_item("algorithm", report.algorithm)?;
        entry.set_item("seed", report.seed)?;
        entry.set_item("evaluations", report.evaluations)?;
        entry.set_item("delta_evaluations", report.delta_evaluations)?;
        entry.set_item("elapsed", report.elapsed)?;
        entry.set_item("budget", report.budget)?;
        entry.set_item("stop", report.stop.label())?;
        entry.set_item("best_cost", report.best_cost)?;
        entry.set_item("best_keys", report.best_keys.clone())?;
        let history: Vec<(f64, u64, f64)> = report
            .history
            .iter()
            .map(|point| (point.elapsed, point.evaluations, point.cost))
            .collect();
        entry.set_item("history", history)?;
        entry.set_item("history_observations", report.history_observations)?;
        reports.append(entry)?;
    }
    output.set_item("reports", reports)?;
    Ok(output)
}

fn engine_error(error: &EngineError) -> PyErr {
    match error {
        EngineError::Invalid(message) => PyValueError::new_err(message.clone()),
        EngineError::InvalidCost { .. } => PyValueError::new_err(error.to_string()),
        EngineError::Panic => PyRuntimeError::new_err(error.to_string()),
    }
}

/// Runs a portfolio on the selected engine: the Rust engine or the C++ reference engine.
fn execute(
    engine: &str,
    problem: &dyn Problem,
    specs: &[Spec],
    config: &Config,
) -> Result<PortfolioResult, EngineError> {
    match engine {
        "cpp" => rko_cpp::run_portfolio(problem, specs, config),
        _ => rko_core::engine::run_portfolio(problem, specs, config),
    }
}

/// Whether this build includes the C++ reference engine.
#[pyfunction]
fn cpp_available() -> bool {
    rko_cpp::available()
}

fn run_stateless<'py>(
    py: Python<'py>,
    engine: &str,
    problem: &dyn Problem,
    specs: &[Spec],
    config: &Config,
) -> PyResult<Bound<'py, PyDict>> {
    let outcome = py.detach(|| execute(engine, problem, specs, config));
    match outcome {
        Ok(result) => result_to_dict(py, &result),
        Err(error) => Err(engine_error(&error)),
    }
}

struct ProgramAdapter<'a> {
    inner: &'a CompiledDecoderProgram,
    failure: Mutex<Option<ProgramError>>,
}

impl Problem for ProgramAdapter<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        match self.inner.evaluate_checked(keys) {
            Ok(score) => score,
            Err(error) => {
                self.failure
                    .lock()
                    .expect("failure lock poisoned")
                    .get_or_insert(error);
                f64::NAN
            }
        }
    }
}

fn finish_adapted_run<'py>(
    py: Python<'py>,
    outcome: Result<PortfolioResult, EngineError>,
    failure: Option<PyErr>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(error) = failure {
        return Err(error);
    }
    match outcome {
        Ok(result) => result_to_dict(py, &result),
        Err(error) => Err(engine_error(&error)),
    }
}

fn run_callback<'py>(
    py: Python<'py>,
    callback: &CallbackProblem,
    engine: &str,
    specs: &[Spec],
    config: &Config,
) -> PyResult<Bound<'py, PyDict>> {
    let adapter = CallbackAdapter(callback);
    let outcome = py.detach(|| execute(engine, &adapter, specs, config));
    let stored = callback
        .failure
        .lock()
        .expect("failure lock poisoned")
        .take();
    finish_adapted_run(py, outcome, stored)
}

fn run_batch<'py>(
    py: Python<'py>,
    batch: &BatchProblem,
    engine: &str,
    specs: &[Spec],
    config: &Config,
) -> PyResult<Bound<'py, PyDict>> {
    let adapter = BatchAdapter(batch);
    let outcome = py.detach(|| execute(engine, &adapter, specs, config));
    let stored = batch.failure.lock().expect("failure lock poisoned").take();
    finish_adapted_run(py, outcome, stored)
}

fn run_program<'py>(
    py: Python<'py>,
    program: &CompiledDecoderProgram,
    engine: &str,
    specs: &[Spec],
    config: &Config,
) -> PyResult<Bound<'py, PyDict>> {
    let adapter = ProgramAdapter {
        inner: program,
        failure: Mutex::new(None),
    };
    let outcome = py.detach(|| execute(engine, &adapter, specs, config));
    let stored = adapter
        .failure
        .into_inner()
        .expect("failure lock poisoned")
        .map(program_ir::program_error);
    finish_adapted_run(py, outcome, stored)
}

fn dispatch_stateless_problem<'py>(
    py: Python<'py>,
    problem: &Bound<'py, PyAny>,
    engine: &str,
    specs: &[Spec],
    config: &Config,
) -> Option<PyResult<Bound<'py, PyDict>>> {
    if let Ok(knapsack) = problem.cast::<KnapsackProblem>() {
        return Some(run_stateless(
            py,
            engine,
            &knapsack.get().inner,
            specs,
            config,
        ));
    }
    if let Ok(compiled) = problem.cast::<CompiledProblem>() {
        let adapter = CompiledAdapter(compiled.get());
        return Some(run_stateless(py, engine, &adapter, specs, config));
    }
    if let Ok(compiled_decoder) = problem.cast::<CompiledDecoderProblem>() {
        return Some(run_stateless(
            py,
            engine,
            compiled_decoder.get().inner(),
            specs,
            config,
        ));
    }
    if let Ok(compiled_math) = problem.cast::<CompiledMathModelProblem>() {
        return Some(run_stateless(
            py,
            engine,
            compiled_math.get().inner(),
            specs,
            config,
        ));
    }
    None
}

fn dispatch_problem<'py>(
    py: Python<'py>,
    problem: &Bound<'py, PyAny>,
    engine: &str,
    specs: &[Spec],
    config: &Config,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(result) = dispatch_stateless_problem(py, problem, engine, specs, config) {
        return result;
    }
    if let Ok(compiled_program) = problem.cast::<CompiledDecoderProgramProblem>() {
        return run_program(py, compiled_program.get().inner(), engine, specs, config);
    }
    if let Ok(callback) = problem.cast::<CallbackProblem>() {
        return run_callback(py, callback.get(), engine, specs, config);
    }
    if let Ok(batch) = problem.cast::<BatchProblem>() {
        return run_batch(py, batch.get(), engine, specs, config);
    }
    Err(PyValueError::new_err(
        "problem must be a KnapsackProblem, CallbackProblem, BatchProblem, CompiledProblem, CompiledDecoderProblem, CompiledMathModelProblem or CompiledDecoderProgramProblem",
    ))
}

/// Runs a native portfolio and returns a result dictionary.
#[pyfunction]
#[pyo3(signature = (problem, specs, time_limit, seed, pool_size, threads=None, history_limit=0, ls_strategy=1, flags=None, engine="rust", max_evaluations=None, initial_keys=None))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    problem: &Bound<'py, PyAny>,
    specs: Vec<SpecInput>,
    time_limit: f64,
    seed: u64,
    pool_size: usize,
    threads: Option<usize>,
    history_limit: usize,
    ls_strategy: u8,
    flags: Option<&Bound<'py, PyAny>>,
    engine: &str,
    max_evaluations: Option<u64>,
    initial_keys: Option<Vec<Vec<f64>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = problem.py();
    let specs = parse_specs(specs)?;
    let (prefill, progress_schedule, pool_replacement) = parse_flags(flags)?;
    let config = Config {
        time_limit,
        seed,
        pool_size,
        threads,
        history_limit,
        ls_strategy,
        prefill,
        max_evaluations,
        progress_schedule,
        sa_t0_auto: false,
        initial_keys: initial_keys.unwrap_or_default(),
        pool_replacement: pool_replacement
            .parse::<rko_core::pool::ReplacementPolicy>()
            .map_err(PyValueError::new_err)?,
    };
    dispatch_problem(py, problem, engine, &specs, &config)
}

fn register_base_problems(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KnapsackProblem>()?;
    module.add_class::<CallbackProblem>()?;
    module.add_class::<BatchProblem>()?;
    Ok(())
}

fn register_compiled_problems(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CompiledProblem>()?;
    module.add_class::<CompiledDecoderProblem>()?;
    module.add_class::<CompiledMathModelProblem>()?;
    module.add_class::<CompiledDecoderProgramProblem>()?;
    Ok(())
}

/// Native engine module.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_base_problems(module)?;
    register_compiled_problems(module)?;
    module.add_function(wrap_pyfunction!(run, module)?)?;
    module.add_function(wrap_pyfunction!(cpp_available, module)?)?;
    Ok(())
}
