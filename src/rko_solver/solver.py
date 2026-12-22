"""Class-based cooperative random-key optimization.

Objective:
- Own problem callbacks, portfolio configuration, execution and result state.

Technical approach:
- Validate settings at solve time and build a fresh cooperating portfolio.
- Dispatch to the Python, Rust or C++ engine; the Python engine runs its algorithms as
  processes, threads or one after another.

Flow (pseudocode):
1. Construct RKO without starting work or reading configuration files.
2. Validate inputs and combine Python settings with packaged TOML defaults.
3. Execute searches and publish an immutable, measured result.

Important criteria:
- Repeated solves do not reuse algorithm state or a previous successful result.
- Process callbacks must be importable and pickleable under spawn.
- Timed cooperation is scheduling-dependent even with a fixed seed.

Inputs/Outputs:
- Input: callbacks/Numba/block/built-in problem, execution settings and time budget.
- Output: RKOResult with best keys, objective and execution metadata.
"""

from __future__ import annotations

import copy
import numpy as np
import platform
import time
from .components.random_streams import RandomStreams
from .components.solution_pool import SolutionPool
from .declarative.program import CompiledProgram
from .engines.rust.batch import BatchObjective
from .engines.rust.batch import identity_decoder
from .engines.rust.runner import NativeRunner
from .metaheuristics.base import MetaheuristicBase
from .modeling.adapters import ExtractedLinearModel
from .modeling.construction import ModelConstruction
from .modeling.factory import ModelFactory
from .modeling.factory import ModelOptions
from .modeling.linear import CompiledLinearModel
from .modeling.runtime import ModelRunState
from .orchestration.adaptation import Adaptation
from .orchestration.auto import AutoCandidate
from .orchestration.auto_run import AutoRun
from .orchestration.configuration import parse_run_config
from .orchestration.engine import EngineSelection
from .orchestration.execution import run_metaheuristics_parallel
from .orchestration.execution import select_best_result
from .orchestration.factory import build_metaheuristic
from .orchestration.factory import normalize_hyperparameters
from .orchestration.initialization import PoolStartup
from .orchestration.limits import RunLimits
from .orchestration.limits import SearchLimits
from .orchestration.preparation import SolverPreparation
from .orchestration.processes import ProcessAssignments
from .orchestration.processes import run_processes
from .orchestration.search import SearchReporting
from .orchestration.search import SearchSession
from .orchestration.types import CostFn
from .orchestration.types import DecoderFn
from .orchestration.types import ExecutionMetadata
from .orchestration.types import Hyperparameters
from .orchestration.types import InitialKeys
from .orchestration.types import NativeProblem
from .orchestration.types import PoolInitializationMetadata
from .orchestration.types import RunConfig
from .orchestration.types import RunResult
from .orchestration.types import SearchMetadata
from .orchestration.types import StartupJob
from .parameters.loader import load_config
from .problem import Blocks
from .problem import Callbacks
from .problem import Numba
from .result import RKOResult as RKOResult
from .tracing import DecisionTrace
from .tracing import TraceConfig
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path
from typing import Literal
from typing import Unpack
from typing import cast

Engine = Literal["python", "rust", "cpp", "auto"]
Execution = Literal["process", "thread", "sequential"]
Problem = Callbacks | Numba | Blocks | NativeProblem


class RKO:
    """Configure and execute a cooperating portfolio of random-key searches.

    Responsibilities:
    - Own problem definition and explicit engine/execution/portfolio settings.
    - Validate each solve, create fresh search state and expose its result.

    Attributes:
        problem (Problem): Problem definition: `Callbacks`, `Numba`, `Blocks` or a built-in.
        decoder (DecoderFn): Random-key decoder (identity for compiled problems).
        cost (CostFn): Objective applied to decoded candidates.
        n_variables (int): Positive key dimension.
        algorithms (Sequence[str] | None): Selection overriding TOML defaults; `NAME:K` runs K
            independent instances of NAME on engine='rust' (experimental).
        control (int | None): Legacy mode override; None leaves configuration in charge.
        adaptation (Adaptation | None): Readable fixed/adaptive mode override.
        pool_size (int | None): Shared elite capacity; None uses TOML defaults.
        prefill_pool (bool | None): Opt-in reference-style random startup; None uses TOML.
        initial_keys (Sequence[Sequence[float]] | None): Caller-owned key vectors evaluated once
            and offered to the shared pool before searches. Inputs are copied at construction.
        params_dir (Path | None): Optional parameter directory.
        engine (str): `python`, `rust`, `cpp` or `auto`; auto chooses among the others by a
            short simulation on this problem.
        execution (str | None): For the python engine, `process` (default), `thread` or
            `sequential`; None for the other engines.
        auto_time (float | None): Selection simulation seconds for auto, separate from the limit.
        auto_candidates (Sequence[str] | None): Candidates auto may choose from.
        n_jobs (int | None): Positive process or Rust worker limit, excluding the manager.
        random_state (int | None): Nonnegative per-search seed in every engine.
        verbose (bool): Print lifecycle and attributed shared-pool updates; default False.
        hyperparameters (Hyperparameters | None): Partial named offline scalar overrides.
        history_limit (int): Per-search scalar history cap; zero disables recording.
        max_evaluations (int | None): Completed evaluations after which each algorithm stops;
            None leaves only the time limit.
        result_ (RKOResult | None): Last successful solve; cleared before each attempt.
    """

    def __init__(
        self,
        problem: Problem | DecoderFn | None = None,
        cost: CostFn | None = None,
        n_variables: int | None = None,
        *,
        decoder: DecoderFn | None = None,
        algorithms: Sequence[str] | None = None,
        adaptation: Adaptation | None = None,
        control: int | None = None,
        pool_size: int | None = None,
        prefill_pool: bool | None = None,
        initial_keys: Sequence[Sequence[float]] | None = None,
        params_dir: Path | None = None,
        engine: Engine | None = None,
        execution: Execution | None = None,
        auto_time: float | None = None,
        auto_candidates: Sequence[str] | None = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
        verbose: bool = False,
        hyperparameters: Hyperparameters | None = None,
        history_limit: int = 0,
        trace: TraceConfig | None = None,
        max_evaluations: int | None = None,
    ) -> None:
        """Store problem and solver settings without I/O or search execution.

        Args:
            problem (Problem | DecoderFn | None): A problem object (`rko_solver.Callbacks`,
                `rko_solver.Numba`, `rko_solver.Blocks` or a built-in from
                `rko_solver.problems`), or, in the short form `RKO(decoder, cost, n_variables)`,
                the random-key decoder.
            cost (CostFn | None): Objective to minimize after decoding; short form only.
            n_variables (int | None): Positive key dimension; short form only.
            decoder (DecoderFn | None): Keyword spelling of the short form's decoder, so
                `RKO(decoder=..., cost=..., n_variables=...)` keeps working.
            algorithms (Sequence[str] | None): Portfolio overriding configuration; `NAME:K`
                runs K independent instances of NAME on engine='rust' (experimental).
            adaptation (Adaptation | None): "fixed" parameters chosen before the search
                or "adaptive" Q-learning choices during it; None uses the configured
                default. Prefer this readable name over the legacy integer code.
            control (int | None): Legacy 0 (fixed) or 1 (adaptive); accepted on its own
                for compatibility and rejected when it contradicts `adaptation`.
            pool_size (int | None): Elite capacity, or configured default.
            prefill_pool (bool | None): Reference random-startup override; adds a separately
                accounted cooperative allowance equal to time_limit before fresh searches.
            initial_keys (Sequence[Sequence[float]] | None): Optional matrix of supplied random-key
                vectors. Every row is evaluated once before searches and counted separately.
            params_dir (Path | None): Optional parameter TOML directory.
            engine (Engine | None): "python" (default), "rust" (compiled engine), "cpp" (C++
                reference, available only in builds made with `RKO_BUILD_CPP=1`) or "auto".
                Python callbacks in compiled engines require the global interpreter lock
                when it is enabled; `Numba` and built-ins need rust, cpp or auto.
                For plain Python callbacks, `engine="python"` with `execution="process"` was
                measured faster than rust or cpp (see docs/native.md). `cpp` with IPR needs at
                least `MIN_KEYS_CPP_IPR` keys and raises `ValueError` here otherwise.
            execution (Execution | None): Python engine only: "process" (default),
                "thread" (Python threads, sharing the global interpreter lock when enabled)
                or "sequential" (algorithms one after another in the calling thread,
                each with the full time limit).
            auto_time (float | None): For `engine="auto"`, total seconds of the selection
                simulation, separate from the search `time_limit`; None uses 10 percent of it.
                Each candidate runs twice; a probe gets `auto_time / (2 * candidates)`
                seconds, at least 0.05.
            auto_candidates (Sequence[str] | None): For `engine="auto"`, a subset of
                "process", "rust", "rust-threads" and "cpp" to choose from.
            n_jobs (int | None): Positive worker limit; None uses available logical CPUs
                (process) or one Rust thread per algorithm.
                Missing CPU discovery falls back to one worker. Smaller limits share
                workers and split the common search budget; explicit limits override CPUs.
            random_state (int | None): Nonnegative seed for owned library RNG streams.
            verbose (bool): Flush lifecycle and shared-pool progress to stdout.
            hyperparameters (Hyperparameters | None): Per-algorithm offline overrides;
                require control=0 and merge with TOML defaults without writing files.
            history_limit (int): Zero disables history; 2 through 10000 bounds retained
                scalar observations per search. Compacted curves are approximate.
            trace (TraceConfig | None): Opt-in bounded decoder decisions; None disables capture.
            max_evaluations (int | None): Positive number of completed objective evaluations
                after which EACH algorithm stops, in every engine. The time limit still applies
                and the first of the two to be reached ends the search; opt-in pool prefill is
                not counted. It makes runs independent of machine speed, and with one worker
                and a fixed seed reproducible.

        Raises:
            TypeError: If a problem object is combined with `cost` or `n_variables`, the
                short form lacks them, or `problem` and `decoder` are both given.
        """
        self._native_problem: Problem | None = None
        self._batch: BatchObjective | None = None
        if decoder is not None:
            if problem is not None:
                raise TypeError("Pass either 'problem' or 'decoder', not both.")
            problem = decoder
        if isinstance(problem, (Callbacks, Numba, Blocks)) or (
            cost is None and n_variables is None and hasattr(problem, "dimension")
        ):
            if cost is not None or n_variables is not None:
                raise TypeError("'cost' and 'n_variables' belong to the problem object.")
            self.problem = cast(Problem, problem)
        else:
            self.problem = Callbacks.from_short_form(problem, cost, n_variables)
        if isinstance(self.problem, Callbacks):
            self.decoder, self.cost = self.problem.decoder, self.problem.cost
            self.n_variables = self.problem.n_variables
        elif isinstance(self.problem, Blocks):
            self.decoder, self.cost = identity_decoder, self.problem.objective
            self.n_variables = self.problem.n_variables
            self._batch = self.problem.objective
        else:
            self.decoder, self.cost = identity_decoder, lambda value: 0.0
            self.n_variables = self.problem.dimension
            self._native_problem = self.problem
        self.algorithms = algorithms
        self.adaptation = adaptation
        self.control = control
        self.pool_size = pool_size
        self.prefill_pool = prefill_pool
        self._initial_keys_input = copy.deepcopy(initial_keys)
        self.initial_keys = InitialKeys.from_values(None, self.n_variables)
        self.params_dir = params_dir
        self.engine, self.execution = EngineSelection.request(engine, execution)
        EngineSelection.check_cpp_keys(self.engine, self.n_variables, algorithms, params_dir)
        self.auto_time = auto_time
        self.auto_candidates = auto_candidates
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.hyperparameters = hyperparameters
        self.history_limit = history_limit
        self.trace = trace
        self.max_evaluations = max_evaluations
        self.result_: RKOResult | None = None
        self._native_workers: int | None = None
        self._model_source: ExtractedLinearModel | None = None
        self._model_snapshot: CompiledLinearModel | ModelConstruction | None = None
        self._model_compilation_seconds = 0.0

    @classmethod
    def from_model(cls, model: object, **options: Unpack[ModelOptions]) -> RKO:
        """Own a supported linear model for the Python callback backends.

        Args:
            model (object): Trusted qualified Pyomo/PuLP/MathOpt model.
            options (ModelOptions): Explicit compilation and existing portfolio settings.

        Returns:
            RKO: Solver holding only owned source/numerical data, never the native model.

        Raises:
            ValueError: If model features, bounds, numerical settings or backend are unsupported.
            TypeError: If an unknown construction keyword is supplied.
            ImportError: If the selected optional frontend cannot load.
        """
        return ModelFactory.create(cls, model, options)

    def solve(
        self,
        time_limit: float,
        *,
        target_cost: float | None = None,
        patience: int | None = None,
    ) -> RKOResult:
        """Execute a fresh portfolio and retain its measured result.

        Args:
            time_limit (float): Positive finite search seconds, excluding startup;
                sequential execution gives each algorithm this duration. Opt-in
                shared initialization has a separate equal cooperative allowance.
            target_cost (float | None): Stop each Python search when its incumbent reaches this
                cost.
            patience (int | None): Stop after this many completed evaluations without improvement.

        Returns:
            RKOResult: Best candidate and execution metadata.

        Raises:
            ValueError: If callbacks, dimensions, settings or serialization are invalid.
            RuntimeError: If an algorithm fails or a process exits unexpectedly.
            TimeoutError: If a process phase exceeds its watchdog before any solution exists.
            OSError: If parameter files cannot be read.
        """
        self.result_ = None
        search_limits = SearchLimits(self.max_evaluations, target_cost, patience)
        search_limits.require_python_engine(self.engine)
        self.initial_keys = InitialKeys.from_values(self._initial_keys_input, self.n_variables)
        started = time.perf_counter()
        model_state = ModelRunState(self)
        model_state.validate()
        preparation = SolverPreparation(self)
        execution = preparation.validate(time_limit)
        config = parse_run_config(preparation.overrides(load_config(self.params_dir)))
        EngineSelection.check_multiplicity(self.engine, config.instance_multiplicities())
        if self.engine == "auto":
            return AutoRun.solve(self, time_limit, started)
        RunLimits.allocation("pool_size", config.pool_size, self.n_variables)
        hyperparameters = normalize_hyperparameters(
            self.hyperparameters, config.active_metaheuristics, config.control
        )
        if self.verbose:
            print(
                f"RKO START engine={self.engine}"
                + (f" execution={execution}" if execution else "")
                + " "
                f"algorithms=[{', '.join(config.active_metaheuristics)}] "
                f"search_budget={time_limit:g}s",
                flush=True,
            )
        metadata: list[SearchMetadata] = []
        initialization: list[PoolInitializationMetadata] = []
        engine, n_jobs, random_state, n_variables = (
            self.engine,
            self.n_jobs,
            self.random_state,
            self.n_variables,
        )
        available_cpus = ProcessAssignments.available_cpus() if execution == "process" else None
        no_search = model_state.no_search
        self.initial_keys.require_search(no_search)
        if no_search:
            keys, value = model_state.direct()
        else:
            keys, value = self._execute(
                config,
                time_limit,
                started_at=started,
                hyperparameters=hyperparameters,
                search_metadata=metadata,
                initialization_metadata=initialization,
                process_worker_limit=n_jobs if n_jobs is not None else available_cpus,
                search_limits=search_limits,
                **model_state.arguments(),
            )
        model_result = model_state.finish(keys, value, started)
        positions = {name: index for index, name in enumerate(config.active_metaheuristics)}
        try:
            package_version = version("rko-solver")
        except PackageNotFoundError:
            package_version = "unknown"
        result = RKOResult(
            keys=tuple(float(key) for key in keys),
            cost=float(value),
            elapsed_seconds=time.perf_counter() - started,
            engine=engine,
            execution=None if no_search else execution,
            algorithms=() if no_search else config.active_metaheuristics,
            random_state=random_state,
            searches=tuple(sorted(metadata, key=lambda report: positions[report.algorithm])),
            n_variables=n_variables,
            time_limit=float(time_limit),
            control=None if no_search else config.control,
            pool_size=None if no_search else config.pool_size,
            n_jobs=(
                None if no_search else self._native_workers if engine in ("rust", "cpp") else n_jobs
            ),
            available_cpus=None if no_search else available_cpus,
            initialization=initialization[0] if initialization else None,
            initial_keys=self.initial_keys.metadata,
            trace=DecisionTrace.selected(value, keys) if self.trace is not None else None,
            model=model_result,
            max_evaluations=self.max_evaluations,
            versions=(
                ("rko-solver", package_version),
                ("python", platform.python_version()),
                ("numpy", np.__version__),
            ),
        )
        if self.verbose:
            print(
                f"RKO DONE best={result.cost:.8g} elapsed={result.elapsed_seconds:.3f}s",
                flush=True,
            )
        self.result_ = result
        return result

    def _native_object(self) -> NativeProblem:
        """Return the native problem object required by a compiled engine.

        Returns:
            NativeProblem: The built-in or compiled problem passed to the native engine.

        Raises:
            ImportError: If a `Numba` problem needs the missing compiled extension.
            RuntimeError: If the solver has no compiled problem object.
        """
        problem = self._native_problem
        if problem is None:
            raise RuntimeError("The solver has no compiled problem object.")
        if isinstance(problem, (Numba, CompiledProgram)):
            return cast(NativeProblem, problem.native())
        native_factory = getattr(problem, "native", None)
        return cast(NativeProblem, native_factory() if callable(native_factory) else problem)

    def _kind(self) -> str:
        """Classify how the problem is defined, which decides the candidate engines.

        Returns:
            str: `native` for built-in or compiled problems, `batch` or `callbacks`.
        """
        if self._native_problem is not None:
            return "native"
        return "batch" if self._batch is not None else "callbacks"

    def _variant(self, candidate: AutoCandidate, seed: int | None, probe: bool = True) -> RKO:
        """Copy this solver with another engine, sharing the problem definition.

        Args:
            candidate (AutoCandidate): Engine, execution and worker limit to run.
            seed (int | None): Seed for the copy.
            probe (bool): Disable history, tracing and progress output for short probes.

        Returns:
            RKO: Independent solver object that can be solved separately.
        """
        variant = copy.copy(self)
        variant.engine = candidate.engine
        variant.execution = candidate.execution
        variant.n_jobs = candidate.n_jobs
        variant.random_state = seed
        variant.result_ = None
        variant._native_workers = None
        if probe:
            variant._initial_keys_input = None
            variant.initial_keys = InitialKeys.from_values(None, self.n_variables)
            variant.verbose = False
            variant.history_limit = 0
            variant.trace = None
        return variant

    def _execute(
        self,
        config: RunConfig,
        time_limit: float,
        *,
        hyperparameters: Hyperparameters | None = None,
        search_metadata: list[SearchMetadata] | None = None,
        process_worker_limit: int | None = None,
        initialization_metadata: list[PoolInitializationMetadata] | None = None,
        **context: Unpack[ExecutionMetadata],
    ) -> tuple[list[float], float]:
        """Dispatch a validated portfolio without retaining worker state.

        Args:
            config (RunConfig): Validated selection and elite settings.
            time_limit (float): Positive search duration.
            hyperparameters (Hyperparameters | None): Owned normalized offline overrides.
            search_metadata (list[SearchMetadata] | None): Optional immutable report collector.
            process_worker_limit (int | None): Resolved per-solve process cap.
            initialization_metadata (list | None): Optional shared random-startup report collector.
            context (ExecutionMetadata): Required solve origin and optional bounded model archive.

        Returns:
            tuple[list[float], float]: Best keys and objective.

        Raises:
            ValueError: If process callbacks or worker budget are invalid.
            RuntimeError: If a worker fails.
            TimeoutError: If process execution exceeds its watchdog.
        """
        started_at = context["started_at"]
        model_evidence = context.get("model_evidence")
        search_limits = context.get("search_limits", SearchLimits(self.max_evaluations))
        execution = EngineSelection.validate(self.engine, self.execution)
        callback_options = SearchReporting.callback_options(self.trace, model_evidence)
        if self.engine in ("rust", "cpp"):
            runner = NativeRunner(
                config,
                self.n_variables,
                self.params_dir,
                hyperparameters,
                engine=self.engine,
            )
            runner.initial_keys = self.initial_keys
            outcome = runner.run(
                self._native_object()
                if self._native_problem is not None
                else self._batch
                if self._batch is not None
                else (self.decoder, self.cost),
                time_limit,
                self.random_state,
                self.n_jobs,
                self.history_limit,
                search_metadata,
                initialization_metadata,
                self.max_evaluations,
            )
            self._native_workers = runner.workers
            return outcome
        pool = SolutionPool(capacity=config.pool_size, verbose=self.verbose, started_at=started_at)
        seeds = np.random.SeedSequence(self.random_state).spawn(len(config.active_metaheuristics))
        streams = [RandomStreams(int(sequence.generate_state(1)[0])) for sequence in seeds]
        metaheuristics = []
        for name, stream in zip(config.active_metaheuristics, streams, strict=True):
            with stream.activate():
                mh = build_metaheuristic(
                    name,
                    pool,
                    self.decoder,
                    self.cost,
                    self.n_variables,
                    config.control,
                    self.params_dir,
                    (hyperparameters or {}).get(name),
                )
                mh.progress_schedule = config.progress_schedule
                metaheuristics.append(mh)
        if execution == "process":
            return run_processes(
                config,
                self.decoder,
                self.cost,
                self.n_variables,
                time_limit,
                self.params_dir,
                process_worker_limit if process_worker_limit is not None else self.n_jobs,
                self.random_state,
                verbose=self.verbose,
                started_at=started_at,
                hyperparameters=hyperparameters,
                search_metadata=search_metadata,
                initialization_metadata=initialization_metadata,
                initial_keys=self.initial_keys,
                history_limit=self.history_limit,
                limits=search_limits,
                **callback_options,
            )
        pool.start_progress()
        try:
            report = PoolStartup(self.decoder, self.cost, self.n_variables, **callback_options).run(
                pool, config, StartupJob(time_limit, self.random_state, self.initial_keys)
            )
            if initialization_metadata is not None:
                initialization_metadata.extend(report.initialization)
            if execution == "thread":
                return select_best_result(
                    run_metaheuristics_parallel(
                        metaheuristics,
                        time_limit,
                        streams,
                        search_metadata=search_metadata,
                        history_limit=self.history_limit,
                        limits=search_limits,
                        **callback_options,
                    ),
                    pool,
                )
            results = self._run_sequential(
                metaheuristics, streams, time_limit, search_metadata, context
            )
            return select_best_result(results, pool)
        finally:
            pool.stop_progress()

    def _run_sequential(
        self,
        metaheuristics: list[MetaheuristicBase],
        streams: list[RandomStreams],
        time_limit: float,
        search_metadata: list[SearchMetadata] | None,
        execution_metadata: ExecutionMetadata,
    ) -> list[RunResult]:
        """Run fresh sequential searches with independent streams and bounded evidence.

        Args:
            metaheuristics (list[MetaheuristicBase]): Fresh configured algorithms.
            streams (list[RandomStreams]): Independent streams in portfolio order.
            time_limit (float): Positive duration available to each algorithm.
            search_metadata (list[SearchMetadata] | None): Completed report collector.
            execution_metadata (ExecutionMetadata): Search limits and optional model collector.

        Returns:
            list[RunResult]: Completed scalar search outcomes in portfolio order.

        Raises:
            Exception: Original callback, algorithm or validation failures propagate.
        """
        results = []
        search_limits = execution_metadata.get("search_limits", SearchLimits(self.max_evaluations))
        model_evidence = execution_metadata.get("model_evidence")
        for mh, stream in zip(metaheuristics, streams, strict=True):
            with stream.activate():
                session = (
                    SearchSession(self.decoder, self.cost)
                    if self.trace is None
                    else SearchSession(self.decoder, self.cost, trace=self.trace)
                )
                results.append(
                    session.solve(
                        mh,
                        time_limit,
                        random_state=stream.seed,
                        history_limit=self.history_limit,
                        limits=search_limits,
                    )
                )
                SearchReporting.collect(session, model_evidence)
                if search_metadata is not None:
                    assert session.metadata is not None
                    search_metadata.append(session.metadata)
        return results
