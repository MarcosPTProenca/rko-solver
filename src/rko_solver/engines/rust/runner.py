"""Native Rust portfolio execution behind the existing RKO API.

Objective:
- Run the configured portfolio in the compiled engine and report it with the same
  immutable metadata as the Python engine.

Technical approach:
- Reuse the Python factory only to load, validate and snapshot parameters, so TOML
  files, hyperparameter overrides and joint-state feasibility filters keep one
  source of truth; the compiled engine receives plain numeric vectors.
- Wrap decoder/objective callbacks in a native callback problem, or accept a
  built-in native problem evaluated without the interpreter.
- Convert the engine's per-search reports into `SearchMetadata`.

Flow (pseudocode):
1. Build a validated parameter snapshot per selected algorithm.
2. Call the extension with the problem, specs, seed, workers and history cap.
3. Rebuild search metadata and return the incumbent keys and objective.

Important criteria:
- The extension is optional at import time; absence raises a clear error on use.
- Python callbacks serialize on the interpreter lock; native problems do not.
- Pool prefill is a native random fill of `pool_size` evaluated vectors; live progress
  output is not supported by these engines.
- Each `NAME:K` entry expands to K native searches. Every search keeps its own derived seed,
  controller, scratch and incumbent; reports carry the stable identity `NAME#K`.

Inputs/Outputs:
- Input: validated run configuration, problem, time limit, seed and worker cap.
- Output: best keys/objective and appended `SearchMetadata` records.
"""

from __future__ import annotations

import dataclasses
import secrets
import sys
from ...components.solution_pool import SolutionPool
from ...orchestration.configuration import MH_SPECS
from ...orchestration.engine import EngineSelection
from ...orchestration.factory import build_metaheuristic
from ...orchestration.types import CostFn
from ...orchestration.types import DecoderFn
from ...orchestration.types import HistoryPoint
from ...orchestration.types import Hyperparameters
from ...orchestration.types import InitialKeys
from ...orchestration.types import NativeProblem
from ...orchestration.types import PoolInitializationMetadata
from ...orchestration.types import RunConfig
from ...orchestration.types import SearchMetadata
from .batch import BatchObjective
from .qtable_files import QTableFiles
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any


def default_callback_workers(gil_enabled: bool) -> int | None:
    """Choose the default native worker limit for Python callbacks on the Rust engine.

    While the interpreter lock is enabled, callbacks serialize on it, so one worker is the honest
    default. On a free-threaded interpreter they can run in parallel, so no limit is forced.

    Args:
        gil_enabled (bool): Whether the interpreter lock is enabled.

    Returns:
        int | None: 1 with the lock enabled; None when the engine chooses the worker count.
    """
    return 1 if gil_enabled else None


class NativeRunner:
    """Execute one portfolio through the compiled engine.

    Responsibilities:
    - Translate validated Python configuration into native algorithm specifications.
    - Translate native reports back into public metadata.

    Attributes:
        config (RunConfig): Validated algorithm selection and shared settings.
        n_variables (int): Positive random-key dimension.
        params_dir (Path | None): Optional parameter TOML directory.
        hyperparameters (Hyperparameters | None): Normalized offline overrides.
        workers (int | None): Native worker threads actually used by the last run.
        engine (str): Engine that executes the portfolio, `rust` or `cpp`.
    """

    def __init__(
        self,
        config: RunConfig,
        n_variables: int,
        params_dir: Path | None,
        hyperparameters: Hyperparameters | None,
        engine: str = "rust",
    ) -> None:
        """Store validated settings without importing the extension.

        Args:
            config (RunConfig): Validated algorithm selection and shared settings.
            n_variables (int): Positive random-key dimension.
            params_dir (Path | None): Optional parameter TOML directory.
            hyperparameters (Hyperparameters | None): Normalized offline overrides.
            engine (str): `rust` for the Rust engine or `cpp` for the C++ reference engine.
        """
        EngineSelection.check_action_space(engine, config.action_space)
        self.engine = engine
        self.config = config
        self.workers: int | None = None
        self.pool_credit: dict[str, object] | None = None
        self.n_variables = n_variables
        self.params_dir = params_dir
        self.hyperparameters = hyperparameters or {}
        self.initial_keys = InitialKeys.from_values(None, n_variables)

    @staticmethod
    def module() -> ModuleType:
        """Import the compiled extension lazily.

        Returns:
            ModuleType: The `rko_solver._native` module.

        Raises:
            RuntimeError: If the extension was not built for this installation.
        """
        try:
            from ... import _native
        except ImportError as error:
            raise RuntimeError(
                "The Rust and C++ engines require the compiled rko_solver._native extension; "
                "install a native wheel or build with maturin."
            ) from error
        return _native

    def specs(
        self,
    ) -> tuple[
        list[tuple[str, list[float], list[list[float]], bool, list[list[float]] | None]],
        list[Any],
    ]:
        """Snapshot validated parameters for every selected algorithm.

        Returns:
            tuple: Native specifications and the Python algorithms that carry metadata.

        Raises:
            ValueError: If any parameter or online grid is invalid.
            OSError: If parameter files cannot be read.
        """
        scratch = SolutionPool(capacity=1)
        specs: list[tuple[str, list[float], list[list[float]], bool, list[list[float]] | None]] = []
        templates: list[Any] = []
        for name, copies in zip(
            self.config.active_metaheuristics,
            self.config.instance_multiplicities(),
            strict=True,
        ):
            spec = MH_SPECS[name]
            algorithm = build_metaheuristic(
                name,
                scratch,
                lambda keys: keys,
                lambda value: 0.0,
                self.n_variables,
                self.config.control,
                self.params_dir,
                self.hyperparameters.get(name),
            )
            offline = [
                float(getattr(algorithm, key)) for key in spec.int_params + spec.float_params
            ]
            if name == "BRKGA_CS":
                offline.append(float(algorithm.sigma))
            adaptive = bool(spec.supports_control and self.config.control == 1)
            states: list[list[float]] = []
            adjacent_axes: list[list[float]] | None = None
            if adaptive:
                feasible = algorithm._state_filter
                grid: list[Any] = list(algorithm.parameters)
                if self.config.action_space == "adjacent":
                    adjacent_axes = [sorted({float(value) for value in values}) for values in grid]
                    grid = adjacent_axes
                states = [
                    [float(value) for value in state]
                    for state in product(*grid)
                    if feasible is None or feasible(list(state))
                ]
            for _ in range(copies):
                specs.append((name, offline, states, adaptive, adjacent_axes))
                templates.append(algorithm)
        return specs, templates

    def _native_problem(
        self,
        native: ModuleType,
        problem: NativeProblem | BatchObjective | tuple[DecoderFn, CostFn],
    ) -> NativeProblem:
        """Wrap a callback pair or block objective in its native problem class.

        Args:
            native (ModuleType): Loaded native extension module.
            problem (NativeProblem | BatchObjective | tuple): Problem as supplied by the caller.

        Returns:
            NativeProblem: Native callback or batch problem, or the native problem unchanged.
        """
        if isinstance(problem, tuple):
            return native.CallbackProblem(problem[0], problem[1], self.n_variables)
        if isinstance(problem, BatchObjective):
            return native.BatchProblem(problem.scores, self.n_variables, problem.batch_size)
        return problem

    def _qtable_import_text(self) -> str:
        """Return the Q-table snapshot text to warm-start from, or an empty string.

        Returns:
            str: The snapshot document, or an empty string when no import is configured.

        Raises:
            ValueError: If the configured snapshot file cannot be read.
        """
        if not self.config.qtable_import:
            return ""
        return QTableFiles.read(self.config.qtable_import)

    def _prepare_exports(self) -> None:
        """Check the Q-table export directory before a search starts, when export is enabled.

        Raises:
            ValueError: If the configured directory cannot be created or written.
        """
        if self.config.qtable_export_dir:
            QTableFiles.prepare(self.config.qtable_export_dir)

    def _write_exports(self, reports: list[dict[str, Any]]) -> None:
        """Write the exported snapshots of a finished run, when export is enabled.

        Export failures are reported as warnings and never discard the run's result.

        Args:
            reports (list[dict[str, Any]]): Native per-search reports of the finished run.
        """
        if self.config.qtable_export_dir:
            QTableFiles.write_exports(self.config.qtable_export_dir, reports)

    def _run_flags(self) -> tuple[object, ...]:
        """Build the positional flags tuple expected by `rko_solver._native.run`.

        Returns:
            tuple[object, ...]: Positional run flags matching the native ABI order.
        """
        return (
            self.config.prefill_pool,
            self.config.progress_schedule,
            self.config.pool_replacement,
            "keep",
            self.config.binary_epoch_reward,
            self.config.shake_moves,
            self.config.nelder_mead_budget,
            self.config.improvement_schedule,
            self.config.swap_neighborhood,
            self.config.blend_kernel,
            self.config.blend_mutation_rate,
            self.config.boundary,
            self.config.pso_ring_topology,
            self.config.ils_acceptance,
            self.config.vns_init_starts,
            self.config.vns_plateau_acceptance,
            self.config.grasp_construction,
            self.config.pso_velocity_init,
            self.config.pso_reflect_velocity,
            self.config.chaos_local_search,
            self.config.relative_temperature,
            self.config.brkga_cs_community,
            self._qtable_import_text(),
            bool(self.config.qtable_export_dir),
            self.config.pso_stagnation_restart,
            self.config.rvnd_order,
            self.config.rvnd_max_sweeps,
            self.config.rvnd_nelder_mead,
            self.config.pool_credit,
            self.config.brkga_parent_selection,
            self.config.brkga_population_growth,
            self.config.brkga_intensification,
            self.config.ga_intensification,
            self.config.pso_intensification,
            self.config.nm_exchange_gating,
            self.config.tau_min_nm,
            self.config.tau_max_nm,
            self.config.sa_cycle_qlearning,
            self.config.sa_improving_level_rvnd,
            self.config.sa_nonimproving_cycle_restart,
            self.config.restart_fraction,
            self.config.ipr_strategy,
            self.config.de_metropolis,
            self.config.de_best_refinement,
            self.config.ga_generation,
        )

    def run(
        self,
        problem: NativeProblem | BatchObjective | tuple[DecoderFn, CostFn],
        time_limit: float,
        random_state: int | None,
        workers: int | None,
        history_limit: int,
        search_metadata: list[SearchMetadata] | None,
        initialization_metadata: list[PoolInitializationMetadata] | None = None,
        max_evaluations: int | None = None,
    ) -> tuple[list[float], float]:
        """Run the portfolio and publish metadata.

        Args:
            problem (NativeProblem | BatchObjective | tuple): Native problem, block
                objective, or `(decoder, cost)` callback pair.
            time_limit (float): Positive search seconds.
            random_state (int | None): Base seed; a random seed is drawn when None.
            workers (int | None): Native worker threads; None gives one per algorithm for
                problems evaluated without the interpreter lock and one for Python callbacks
                and block objectives, which contend for it.
            history_limit (int): Per-search history cap; zero disables recording.
            search_metadata (list[SearchMetadata] | None): Optional report collector.
            initialization_metadata (list | None): Optional random-prefill report collector.
            max_evaluations (int | None): Completed evaluations after which each search stops.

        Returns:
            tuple[list[float], float]: Best keys and objective.

        Raises:
            RuntimeError: If the extension is missing or a native worker fails.
            ValueError: If the native engine rejects the configuration.
            Exception: Original callback exceptions propagate unchanged.
        """
        native = self.module()
        specs, templates = self.specs()
        problem = self._native_problem(native, problem)
        gil_bound = isinstance(problem, (native.CallbackProblem, native.BatchProblem))
        if workers is None and gil_bound and self.engine == "rust":
            gil_state = getattr(sys, "_is_gil_enabled", lambda: True)
            workers = default_callback_workers(gil_enabled=gil_state())
        seed = secrets.randbits(63) if random_state is None else random_state
        self._prepare_exports()
        result = native.run(
            problem,
            specs,
            float(time_limit),
            seed,
            self.config.pool_size,
            workers,
            history_limit,
            1,
            self._run_flags(),
            self.engine,
            max_evaluations=max_evaluations,
            initial_keys=self.initial_keys.keys.tolist(),
        )
        self.workers, self.pool_credit = int(result["workers"]), result.get("pool_credit")
        self._write_exports(result["reports"])
        if search_metadata is not None:
            identities = [worker for _, worker in self.config.worker_identities()]
            for report, template, worker in zip(
                result["reports"], templates, identities, strict=True
            ):
                base = getattr(template, "_search_metadata", None) or SearchMetadata(
                    algorithm=report["algorithm"]
                )
                search_metadata.append(
                    dataclasses.replace(
                        base,
                        worker=worker,
                        random_state=report["seed"],
                        n_evaluations=report["evaluations"],
                        delta_evaluations=report["delta_evaluations"],
                        stop_reason=report["stop"],
                        time_limit=report["budget"],
                        elapsed_seconds=report["elapsed"],
                        history=tuple(HistoryPoint(*point) for point in report["history"]),
                        history_limit=history_limit,
                        history_observations=report["history_observations"],
                    )
                )
        initial = result.get("initialization")
        if initial is not None and initialization_metadata is not None:
            initialization_metadata.append(
                PoolInitializationMetadata(
                    random_state=initial["seed"],
                    n_evaluations=initial["evaluations"],
                    elapsed_seconds=initial["elapsed"],
                    pool_size=initial["pool_len"],
                    stop_reason="completed",
                    time_limit=float(time_limit),
                )
            )
        self.initial_keys.record()
        return list(result["keys"]), float(result["cost"])
