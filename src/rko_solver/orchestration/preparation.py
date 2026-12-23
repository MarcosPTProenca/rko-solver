"""General solver preflight and per-solve configuration preparation.

Objective:
- Validate ordinary solver controls before allocating or launching search workers.

Technical approach:
- Separate dimension, duration, callback, engine and portfolio validation.

Flow (pseudocode):
1. Validate scalar controls and existing callback/backend contracts.
2. Apply explicit overrides to an invocation-owned configuration.
3. Validate portfolio settings and bounded allocation dimensions.

Important criteria:
- Preserve error ordering, duration/allocation limits and existing callback behavior.

Inputs/Outputs:
- Input: configured ordinary solver, positive duration and loaded configuration.
- Output: validated execution mode and portfolio configuration.
"""

from __future__ import annotations

from ..tracing import TraceConfig
from .adaptation import normalize_adaptation
from .engine import EngineSelection
from .limits import RunLimits
from .qtable_options import QTableOptions
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from ..solver import RKO


class SolverPreparation:
    """Validate one ordinary solver invocation before search startup.

    Responsibilities:
    - Preserve existing public validation and override semantics.
    - Apply central run limits before allocations and worker creation.

    Attributes:
        solver (RKO): Configured solver whose public settings are being validated.
    """

    def __init__(self, solver: RKO) -> None:
        """Retain the current solver configuration without copying callbacks.

        Args:
            solver (RKO): Public solver under validation.
        """
        self.solver = solver

    def validate(self, time_limit: float) -> str | None:
        """Validate ordinary controls in their established public error order.

        Args:
            time_limit (float): Requested positive finite search duration.

        Returns:
            str | None: Validated Python execution mode or native-engine None.

        Raises:
            ValueError: If dimensions, settings, callbacks or backend controls are invalid.
        """
        solver = self.solver
        if type(solver.n_variables) is not int or solver.n_variables < (
            0 if solver._model_snapshot is not None else 1
        ):
            raise ValueError("'n_variables' must be a positive integer.")
        self._budgets(time_limit)
        execution = EngineSelection.validate(solver.engine, solver.execution)
        if solver._native_problem is not None and solver.engine == "python":
            raise ValueError(
                f"{type(solver._native_problem).__name__} runs only on the compiled engines; "
                "use engine='rust', 'cpp' or 'auto'."
            )
        if solver.auto_time is not None:
            RunLimits.seconds("auto_time", solver.auto_time)
        self._callbacks()
        self._jobs(execution)
        return execution

    def _budgets(self, time_limit: float) -> None:
        """Apply shared duration/evaluation limits and bounded capture controls.

        Args:
            time_limit (float): Requested positive finite search duration.

        Raises:
            ValueError: If a duration, evaluation, history, trace or verbosity setting is invalid.
        """
        solver = self.solver
        RunLimits.seconds("time_limit", time_limit)
        if type(solver.history_limit) is not int or (
            solver.history_limit != 0 and not 2 <= solver.history_limit <= 10000
        ):
            raise ValueError("'history_limit' must be 0 (disabled) or an integer from 2 to 10000.")
        if solver.trace is not None and not isinstance(solver.trace, TraceConfig):
            raise ValueError("'trace' must be TraceConfig or None.")
        RunLimits.evaluations(solver.max_evaluations)
        if type(solver.verbose) is not bool:
            raise ValueError("'verbose' must be a boolean.")

    def _callbacks(self) -> None:
        """Validate opaque callback callability and the existing seed source contract.

        Raises:
            ValueError: If callbacks or random-state settings are invalid.
        """
        solver = self.solver
        if not callable(solver.decoder) or not callable(solver.cost):
            raise ValueError("'decoder' and 'cost' must be callable.")
        if solver.random_state is not None and (
            type(solver.random_state) is not int or solver.random_state < 0
        ):
            raise ValueError("'random_state' must be a nonnegative integer or None.")

    def _jobs(self, execution: str | None) -> None:
        """Reject worker controls that do not apply to the selected backend.

        Args:
            execution (str | None): Validated backend execution mode.

        Raises:
            ValueError: If n_jobs is supplied to an unsupported backend.
        """
        solver = self.solver
        if solver.n_jobs is not None and not (
            solver.engine == "rust" or (solver.engine == "python" and execution == "process")
        ):
            raise ValueError(
                "'n_jobs' is only supported by engine='rust' and by engine='python' "
                "with execution='process'."
            )

    @staticmethod
    def _reject_rust_only_options(engine: str, run_section: dict[str, Any]) -> None:
        """Refuse experimental Rust-only run options when another engine is requested.

        Each option is checked against a table of rejection predicates and messages, so
        adding a Rust-only option extends the table instead of the branch count.

        Args:
            engine (str): Requested execution engine name.
            run_section (dict[str, Any]): Parsed `[run]` settings.

        Raises:
            ValueError: If `pool_replacement`, a non-default `shake_moves`, a positive
                `nelder_mead_budget`, `improvement_schedule` or a sampled `swap_neighborhood`
                is enabled for a non-Rust engine, or `binary_epoch_reward` is enabled for
                `cpp` or `auto`, a non-default `boundary` or `pso_ring_topology` is enabled for a
                non-Rust engine.
        """
        if engine == "rust":
            return
        rejections = (
            (
                run_section.get("pool_replacement", "current") != "current",
                "Experimental pool_replacement is supported only by engine='rust'.",
            ),
            (
                engine in ("cpp", "auto") and run_section.get("binary_epoch_reward", False),
                "Experimental binary_epoch_reward is supported only by engine='rust' and "
                "engine='python'.",
            ),
            (
                run_section.get("improvement_schedule", False),
                "Experimental improvement_schedule is supported only by engine='rust'.",
            ),
            (
                run_section.get("nelder_mead_budget", 0) != 0,
                "Experimental nelder_mead_budget is supported only by engine='rust'.",
            ),
            (
                run_section.get("shake_moves", "classic") != "classic",
                "Experimental shake_moves is supported only by engine='rust'.",
            ),
            (
                run_section.get("swap_neighborhood", "exhaustive") != "exhaustive",
                "Experimental swap_neighborhood is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get("chaos_local_search", False)),
                "Experimental chaos_local_search is supported only by engine='rust'.",
            ),
            (
                run_section.get("blend_kernel", "dense") != "dense",
                "Experimental blend_kernel is supported only by engine='rust'.",
            ),
            (
                run_section.get("blend_mutation_rate", 0.02) != 0.02,
                "Experimental blend_mutation_rate is supported only by engine='rust'.",
            ),
            (
                run_section.get("boundary", "reject") != "reject",
                "Experimental boundary is supported only by engine='rust'.",
            ),
            (
                run_section.get("pso_ring_topology", False),
                "Experimental pso_ring_topology is supported only by engine='rust'.",
            ),
            (
                run_section.get("pso_velocity_init", "unit") != "unit",
                "Experimental pso_velocity_init is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get("pso_reflect_velocity", False)),
                "Experimental pso_reflect_velocity is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get("pso_stagnation_restart", False)),
                "Experimental pso_stagnation_restart is supported only by engine='rust'.",
            ),
            (
                run_section.get("ils_acceptance", "strict") != "strict",
                "Experimental ils_acceptance is supported only by engine='rust'.",
            ),
            (
                run_section.get("vns_init_starts", 1) != 1,
                "Experimental vns_init_starts is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get("vns_plateau_acceptance", False)),
                "Experimental vns_plateau_acceptance is supported only by engine='rust'.",
            ),
            (
                run_section.get("grasp_construction", "legacy") != "legacy",
                "Experimental grasp_construction is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get("relative_temperature", False)),
                "Experimental relative_temperature is supported only by engine='rust'.",
            ),
            (
                run_section.get("brkga_cs_community", "legacy") != "legacy",
                "Experimental brkga_cs_community is supported only by engine='rust'.",
            ),
            (
                bool(run_section.get(QTableOptions.IMPORT_KEY, ""))
                or bool(run_section.get(QTableOptions.EXPORT_KEY, "")),
                "Experimental qtable_import and qtable_export_dir are supported only by "
                "engine='rust'.",
            ),
        )
        for rejected, message in rejections:
            if rejected:
                raise ValueError(message)

    def overrides(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Apply invocation-owned portfolio overrides before driver-side parsing.

        Args:
            raw (dict[str, Any]): Fresh configuration loaded through the public driver boundary.

        Returns:
            dict[str, Any]: Invocation-owned configuration with explicit public overrides.

        Raises:
            ValueError: If configuration, overrides or bounded allocations are invalid, or
                an experimental Rust-only option is requested outside the Rust engine.
        """
        solver = self.solver
        run_section = raw.get("run")
        if not isinstance(run_section, dict):
            raise ValueError("Configuration section 'run' must be a table.")
        EngineSelection.check_action_space(solver.engine, str(run_section.get("action_space")))
        self._reject_rust_only_options(solver.engine, run_section)
        if solver.algorithms is not None:
            if isinstance(solver.algorithms, (str, bytes)) or not isinstance(
                solver.algorithms, Sequence
            ):
                raise ValueError("'algorithms' must be a nonempty sequence of names.")
            raw["active_metaheuristics"] = {"list": list(solver.algorithms)}
        control = normalize_adaptation(solver.adaptation, solver.control)
        if control is not None:
            run_section.pop("adaptation", None)
        for key, setting in (
            ("control", control),
            ("pool_size", solver.pool_size),
            ("prefill_pool", solver.prefill_pool),
        ):
            if setting is not None:
                run_section[key] = setting
        return raw
