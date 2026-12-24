"""Shared execution and parameter mapping contracts.

Objective:
- Name callback, result and configuration types used across engines.

Technical approach:
- Use immutable configuration records and structural callback/mapping aliases.

Flow (pseudocode):
1. Describe problem callbacks and selected algorithm schemas.
2. Normalize configuration and partial overrides before engine dispatch.
3. Exchange compatible result tuples across serial, thread and process modes.

Important criteria:
- Hyperparameter mappings are read-only inputs, normalized to plain dictionaries.
- Existing tuple result and callback contracts remain unchanged.

Inputs/Outputs:
- Input: callback functions, named parameter mappings and run settings.
- Output: shared type aliases and immutable configuration/specification records.
"""

from __future__ import annotations

import numpy as np
from ..metaheuristics.base import MetaheuristicBase
from ..modeling.linear import ModelEvidence
from ..tracing import TraceConfig
from .limits import SearchLimits
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.synchronize import Event
from typing import Any
from typing import Literal
from typing import Protocol
from typing import Required
from typing import TypedDict

RunResult = tuple[list[object], list[float], float]


class ModelEvidenceOptions(TypedDict, total=False):
    """Describe optional generated-model evidence forwarding.

    Responsibilities:
    - Keep bounded collector forwarding separate from trace configuration.

    Attributes:
        model_evidence (list[ModelEvidence] | None): Completed witness collector.
    """

    model_evidence: list[ModelEvidence] | None


class ExecutionOptions(ModelEvidenceOptions, total=False):
    """Describe optional per-run inputs forwarded through Python execution.

    Responsibilities:
    - Carry trace, model-evidence and validated initial-key state to execution workers.

    Attributes:
        trace (TraceConfig | None): Optional bounded decision trace configuration.
        initial_keys (InitialKeys): Validated key matrix and metadata holder.
    """

    trace: TraceConfig | None
    initial_keys: InitialKeys


class WorkerCaptureOptions(ModelEvidenceOptions, total=False):
    """Describe optional process-worker capture and successful-completion controls.

    Responsibilities:
    - Keep bounded generated-model transport independent of positional worker arguments.

    Attributes:
        search_limits (SearchLimits): Per-search evaluation and early-stop criteria.
        collect_model_evidence (bool): Whether to transport bounded generated-model witnesses.
    """

    search_limits: SearchLimits
    collect_model_evidence: bool


class ExecutionMetadata(ModelEvidenceOptions, total=False):
    """Describe lifecycle context forwarded to the private execution boundary.

    Responsibilities:
    - Preserve the required monotonic origin and optional generated-model archive.

    Attributes:
        started_at (float): Parent monotonic solve origin.
        model_evidence (list[ModelEvidence] | None): Bounded completed-model collector.
        search_limits (SearchLimits): Per-search evaluation and early-stop criteria.
    """

    started_at: Required[float]
    search_limits: Required[SearchLimits]


class ModelCallbackOptions(ModelEvidenceOptions, total=False):
    """Type the optional trace and bounded model-evidence forwarding keys.

    Responsibilities:
    - Preserve optional keyword forwarding without erasing callback collector types.

    Attributes:
        trace (TraceConfig): Explicit bounded trace configuration when enabled.
        model_evidence (list[ModelEvidence]): Owned collector for completed model witnesses.
    """

    trace: TraceConfig | None


DecoderFn = Callable[[np.ndarray], Any]
CostFn = Callable[[Any], float]
Hyperparameters = Mapping[str, Mapping[str, int | float]]


@dataclass(frozen=True, slots=True)
class HistoryPoint:
    """Retain one scalar incumbent observation without candidate payloads.

    Responsibilities:
    - Keep a local search timestamp, evaluation index and minimization incumbent.

    Attributes:
        elapsed_seconds (float): Seconds since this search session started.
        n_evaluations (int): Completed finite objectives when observed.
        cost (float): Best finite objective observed by this search session.
    """

    elapsed_seconds: float
    n_evaluations: int
    cost: float


@dataclass(frozen=True)
class SearchMetadata:
    """Preserve one algorithm's initial configuration and completed work.

    Responsibilities:
    - Snapshot validated initial scalar parameters and ordered adaptive axes.
    - Report finite objective completions without retaining candidate populations.

    Attributes:
        algorithm (str): Canonical portfolio name.
        control (int): Effective control; unsupported adaptive algorithms use zero.
        parameters (tuple): Named initial scalars, including Python overrides.
        parameter_grid (tuple): Adaptive axes in algorithm schema order, not a trajectory.
        random_state (int | None): Actual assigned generator seed when known.
        n_evaluations (int): Successfully completed finite objective evaluations.
        delta_evaluations (int): Evaluations scored as exact swap deltas; a subset of n_evaluations.
        stop_reason (str): Completed, time_limit, max_evaluations, target_cost, stagnation,
            cancelled, or not_started.
        time_limit (float): Assigned search seconds excluding startup; zero if not started.
        elapsed_seconds (float): Search/session duration, excluding startup and queueing.
        history (tuple[HistoryPoint, ...]): Bounded incumbent samples in local search time.
        history_limit (int): Requested per-search cap; zero disables recording.
        history_observations (int): Samples observed before deterministic compaction.
        worker (str | None): Stable instance identity `NAME#K` when the search ran on the Rust
            engine; None for engines without independent-instance dispatch.
    """

    algorithm: str
    control: int = 0
    parameters: tuple[tuple[str, int | float], ...] = ()
    parameter_grid: tuple[tuple[int | float, ...], ...] = ()
    random_state: int | None = None
    n_evaluations: int = 0
    delta_evaluations: int = 0
    stop_reason: Literal[
        "completed",
        "time_limit",
        "max_evaluations",
        "target_cost",
        "stagnation",
        "cancelled",
        "not_started",
    ] = "not_started"
    time_limit: float = 0.0
    elapsed_seconds: float = 0.0
    history: tuple[HistoryPoint, ...] = ()
    history_limit: int = 0
    history_observations: int = 0
    worker: str | None = None


@dataclass(frozen=True)
class InitialKeysMetadata:
    """Report objective work spent evaluating caller-supplied initial keys.

    Responsibilities:
    - Account for every supplied row evaluated before portfolio searches.

    Attributes:
        n_keys (int): Number of supplied key vectors evaluated once each.
        n_evaluations (int): Completed finite objective evaluations for those vectors.
    """

    n_keys: int
    n_evaluations: int


@dataclass(slots=True, eq=False)
class InitialKeys:
    """Own validated caller keys and their separate startup evaluation report.

    Responsibilities:
    - Validate and copy the caller matrix before any objective callback runs.
    - Retain evaluation metadata across engine-specific startup paths.

    Attributes:
        keys (np.ndarray): Owned two-dimensional matrix of finite random keys.
        metadata (InitialKeysMetadata | None): Completed startup evaluation report.
    """

    keys: np.ndarray
    metadata: InitialKeysMetadata | None = None

    @classmethod
    def from_values(
        cls,
        values: Sequence[Sequence[float]] | None,
        dimension: int,
    ) -> InitialKeys:
        """Copy and validate a caller matrix against its random-key dimension.

        Args:
            values (Sequence[Sequence[float]] | None): Optional caller-owned key rows.
            dimension (int): Required number of keys in every row.

        Returns:
            InitialKeys: Owned validated matrix, including an empty matrix for no input.

        Raises:
            ValueError: If rows are ragged, have the wrong dimension, or contain values outside
                the finite interval [0, 1).
        """
        if values is None:
            return cls(np.empty((0, 0), dtype=np.float64))
        try:
            if len(values) == 0:
                return cls(np.empty((0, 0), dtype=np.float64))
            keys = np.asarray(values, dtype=np.float64)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("'initial_keys' must be a rectangular numeric matrix.") from exc
        cls.check(keys, dimension)
        return cls(np.array(keys, dtype=np.float64, copy=True))

    @staticmethod
    def check(keys: np.ndarray, dimension: int) -> None:
        """Validate the shape and the value domain of a candidate key matrix.

        Args:
            keys (np.ndarray): Candidate matrix of caller rows.
            dimension (int): Required number of keys in every row.

        Raises:
            ValueError: If the matrix is not two-dimensional with `dimension` columns or holds a
                value outside the finite interval [0, 1).
        """
        if keys.ndim != 2 or keys.shape[1] != dimension:
            raise ValueError("'initial_keys' rows must match 'n_variables'.")
        if not np.isfinite(keys).all() or np.any(keys < 0.0) or np.any(keys >= 1.0):
            raise ValueError("'initial_keys' values must be finite and in [0, 1).")

    def __eq__(self, other: object) -> bool:
        """Compare the key matrices elementwise together with the startup reports.

        Args:
            other (object): Candidate for comparison.

        Returns:
            bool: True when `other` holds the same rows and report.
        """
        return (
            isinstance(other, InitialKeys)
            and np.array_equal(self.keys, other.keys)
            and self.metadata == other.metadata
        )

    @property
    def has_keys(self) -> bool:
        """Return whether any caller rows were supplied.

        Returns:
            bool: True when the matrix contains one or more key rows.
        """
        return bool(self.keys.shape[0])

    def reset(self) -> None:
        """Clear a prior report before a fresh solve attempt.

        Returns:
            None: Resets only the startup report.
        """
        self.metadata = None

    def record(self) -> InitialKeysMetadata | None:
        """Record one completed evaluation for each supplied row.

        Returns:
            InitialKeysMetadata | None: Report for nonempty inputs, otherwise None.
        """
        if not self.has_keys:
            return None
        self.metadata = InitialKeysMetadata(
            n_keys=len(self.keys),
            n_evaluations=len(self.keys),
        )
        return self.metadata

    def set_metadata(self, metadata: InitialKeysMetadata | None) -> None:
        """Store a completed report received from another execution process.

        Args:
            metadata (InitialKeysMetadata | None): Report from the designated startup worker.

        Returns:
            None: Stores the report for the final solver result.
        """
        self.metadata = metadata

    def require_search(self, no_search: bool) -> None:
        """Reject seeds when a generated model is solved without search.

        Args:
            no_search (bool): Whether the model bypasses the portfolio.

        Returns:
            None: Does not raise when search is active or no rows were supplied.

        Raises:
            ValueError: If keys were supplied to a direct model solve.
        """
        if no_search and self.has_keys:
            raise ValueError("'initial_keys' cannot be used when a model is solved directly.")


@dataclass(frozen=True)
class PoolInitializationMetadata:
    """Report shared startup work independently of algorithm search reports.

    Responsibilities:
    - Account for completed startup evaluations and their owned seed exactly once.

    Attributes:
        random_state (int): Actual initialization stream seed.
        n_evaluations (int): Completed finite objective observations.
        elapsed_seconds (float): Initialization duration, including pool publication.
        pool_size (int): Admitted distinct chromosomes before searches start.
        stop_reason (str): Completed or cooperative time limit.
        time_limit (float): Independent startup allowance, not deducted from searches.
    """

    random_state: int
    n_evaluations: int
    elapsed_seconds: float
    pool_size: int
    stop_reason: Literal["completed", "time_limit"]
    time_limit: float


@dataclass(frozen=True)
class StartupReport:
    """Combine optional random-prefill and caller-key startup reports.

    Responsibilities:
    - Deliver the designated worker's complete startup accounting in one message.

    Attributes:
        initialization (tuple[PoolInitializationMetadata, ...]): Random prefill report, if any.
        initial_keys (InitialKeysMetadata | None): Caller-key report.
    """

    initialization: tuple[PoolInitializationMetadata, ...]
    initial_keys: InitialKeysMetadata | None


@dataclass(frozen=True)
class StartupJob:
    """Describe the pool startup assigned to one execution context.

    Responsibilities:
    - Carry the prefill allowance, its seed source and the caller keys as one unit.

    Attributes:
        duration (float): Cooperative random-prefill allowance in seconds.
        random_state (int | None): Seed source for the reserved prefill stream.
        keys (InitialKeys): Validated caller rows evaluated after the prefill.
        release (Event | None): Parent-controlled gate; None when the startup runs inline.
    """

    duration: float
    random_state: int | None
    keys: InitialKeys
    release: Event | None = None


@dataclass(frozen=True)
class MhSpec:
    """Declarative specification for constructing a metaheuristic."""

    constructor: Callable[..., MetaheuristicBase]
    int_params: tuple[str, ...] = ()
    float_params: tuple[str, ...] = ()
    supports_control: bool = False


@dataclass(frozen=True)
class RunConfig:
    """Validated execution settings extracted from ``config.toml``.

    Responsibilities:
    - Carry shared capacity/control and optional startup policy into every engine.

    Attributes:
        control (int): Offline or adaptive search control.
        pool_size (int): Shared elite capacity, also startup slot count when opted in.
        active_metaheuristics (tuple[str, ...]): Canonical selected algorithm names, each once.
        instance_counts (tuple[int, ...]): Independent instances per selected name, aligned with
            `active_metaheuristics`; empty means one instance each.
        prefill_pool (bool): Enable a separately accounted reference-style prefix.
        progress_schedule (bool): Use the progress-driven Q-learning schedule and scale-free
            reward; false keeps the earlier whole-second schedule and fixed-scale reward.
        action_space (str): `unrestricted` (default) links every pair of states differing in one
            parameter; `adjacent` links only stay and one sorted grid step per parameter and
            requires the Rust engine with adaptive control.
        pool_replacement (str): `current` (default), `rank` or `rank_cosine` elite eviction.
        shake_moves (str): `classic` (default) or `rank_block:<keys>`, which adds a sorted-rank
            block reversal of `<keys>` consecutive keys to the shaking moves.
        binary_epoch_reward (bool): Reward each adaptive epoch 1 for a strict improvement of the
            algorithm-local best at its start and 0 otherwise; requires adaptive control and the
            Rust engine. False (default) keeps the magnitude reward.
        improvement_schedule (bool): Drive adaptive epsilon from each epoch's best-cost improvement
            instead of the clock; requires adaptive control, excludes `progress_schedule` and
            requires the Rust engine. False (default) keeps the earlier schedule.
        nelder_mead_budget (int): Evaluations allowed per cooperative (elite-pool) Nelder-Mead
            call, nested under the global `max_evaluations`; `0` (default) keeps the legacy
            unbounded call. Requires the Rust engine.
        swap_neighborhood (str): `exhaustive` (default) enumerates every coordinate pair in the
            swap sweep; `sampled` evaluates at most `min(n(n-1)/2, 20n)` distinct pairs drawn
            without replacement. Requires the Rust engine.
        chaos_local_search (bool): Include the opt-in RKO 3.0 Lorenz/logistic chaotic
            neighborhood (`ChaosLS`, `18n` cap) in RVND. False (default) keeps the legacy four
            neighborhoods. Requires the Rust engine.
        rvnd_order (str): `fixed` (default) visits untried RVND neighborhoods in cheap-first
            order; `random` draws the next untried neighborhood uniformly at random and refreshes
            the active list on every strict improvement (RKO 3.0 `RVND`). Requires the Rust engine.
        rvnd_max_sweeps (int): Maximum neighborhood sweeps per RVND call (`0` default keeps
            unbounded sweeps; `1` to `10000`, `20` in RKO 3.0). Requires the Rust engine.
        rvnd_nelder_mead (bool): `True` (default) includes Nelder-Mead inline in RVND; `False`
            omits inline Nelder-Mead (RKO 3.0 `RVND`). Requires the Rust engine.
        blend_kernel (str): `dense` (default) or `sparse`, the blending crossover kernel of
            Nelder-Mead. Requires the Rust engine.
        blend_mutation_rate (float): Per-gene mutation probability of the blending crossover
            within `[0, 1]`; `0.02` (default) keeps the legacy rate. Requires the Rust engine.
        boundary (str): `reject` (default) refuses PSO position proposals outside `[0, 1)`;
            `reflect` folds them back into `[0, 1)`. `reflect` requires the Rust engine and a PSO
            search in the portfolio.
        pso_ring_topology (bool): Use the best personal best of each particle's ring
            neighbourhood as PSO social guidance instead of the global best; requires a PSO
            search and the Rust engine. False (default) keeps the global best.
        pso_velocity_init (str): `unit` (default) initializes PSO velocities uniformly in `[0, 1)`;
            `symmetric` initializes them uniformly in `[-0.1, 0.1)` (RKO 3.0 `PSO_V_INIT`).
            Requires a PSO search and the Rust engine.
        pso_reflect_velocity (bool): Reverse PSO velocity sign whenever `boundary = "reflect"`
            folds a coordinate crossing outside `[0, 1)` (RKO 3.0 `PSOMoveKey`); requires
            `boundary = "reflect"`, a PSO search, and the Rust engine. False (default) keeps the
            velocity unchanged.
        pso_stagnation_restart (bool): Enable RKO 3.0 stagnation-triggered partial PSO swarm
            restart after 20 generations without global-best improvement (20% of particles, 50%
            pool elite / 50% random fallback, reset velocity, preserved `pbest`/`gbest`); requires
            a PSO search and the Rust engine. False (default) disables it.
        ils_acceptance (str): `strict` (default) accepts only strict improvements for the ILS
            trajectory; `stagnation_restart` also accepts a non-improving local optimum after
            10 consecutive non-improving iterations while keeping strict global-best updates.
            Requires the Rust engine.
        vns_init_starts (int): Number of random initial vectors evaluated by VNS before the
            neighborhood loop (`1` default, `10` in RKO 3.0, from 1 to 100). Requires the Rust
            engine.
        vns_plateau_acceptance (bool): `False` (default) keeps legacy strict VNS acceptance;
            `True` enables RKO 3.0 equal-cost plateau traversal, strict-improvement `k = 1`
            reset, and `[0, 1]` clamped shaking intensities. Requires the Rust engine.
        grasp_construction (str): `legacy` (default) keeps greedy 10%-sample GRASP construction;
        brkga_cs_community (str): `legacy` (default) keeps the existing BRKGA-CS community
            schedule; `v3` enables the RKO 3.0 trigger (after an improvement or more than ten
            stagnant generations) and refines only the first five representatives. Requires the
            Rust engine and a BRKGA_CS search.
            `v3_rcl` enables RKO 3.0 partial randomization, log-sized unfixed sampling,
            alpha-RCL selection, relative grid endpoint tolerance, and 10% construction
            subbudget. Requires the Rust engine.
        relative_temperature (bool): `False` (default) keeps legacy absolute Metropolis acceptance
            in SA and GRASP; `True` enables RKO 3.0 EMA-normalized relative-temperature acceptance
            (SA `0.99/0.01`, cutoff `0.01`, reheat `0.5 * T0`; GRASP `0.9/0.1`, linear cooling
            `1 - t/budget`). Requires an SA or GRASP search and the Rust engine.
        qtable_import (str): Path of a Q-table snapshot to warm-start every adaptive search of its
            algorithm; empty (default) is a cold start. Requires the Rust engine.
        qtable_export_dir (str): Directory that receives one snapshot file per adaptive search;
            empty (default) writes nothing. Requires the Rust engine.
        pool_credit (bool): `False` (default) records nothing; `True` records per-worker
            elite-pool publication counts and strict incumbent improvements. Requires the Rust
            engine. Attribution is bookkeeping only and makes no causal claim.
        brkga_parent_selection (str): `non_elite` (default) keeps legacy elite plus strictly
            non-elite BRKGA parent selection; `mixed` enables RKO 3.0 mixed second-parent
            selection (non-elite half the time, otherwise any distinct parent, with the
            lower-cost parent receiving `rhoe`). Requires a BRKGA search and the Rust engine.
        brkga_population_growth (str): `random` (default) fills new chromosomes with uniform
            random keys when adaptive BRKGA grows `p`; `offspring` generates them by crossover
            from the existing population. Requires adaptive control, a BRKGA search and the
            Rust engine.
        brkga_intensification, ga_intensification, pso_intensification (str): `nelder_mead`
            (default) or `rvnd` per method; each `rvnd` requires its own search and the Rust engine.
    """

    control: int
    pool_size: int
    active_metaheuristics: tuple[str, ...]
    prefill_pool: bool = False
    progress_schedule: bool = False
    action_space: str = "unrestricted"
    pool_replacement: str = "current"
    shake_moves: str = "classic"
    binary_epoch_reward: bool = False
    nelder_mead_budget: int = 0
    improvement_schedule: bool = False
    instance_counts: tuple[int, ...] = ()
    swap_neighborhood: str = "exhaustive"
    chaos_local_search: bool = False
    rvnd_order: str = "fixed"
    rvnd_max_sweeps: int = 0
    rvnd_nelder_mead: bool = True
    blend_kernel: str = "dense"
    blend_mutation_rate: float = 0.02
    brkga_cs_community: str = "legacy"
    boundary: str = "reject"
    pso_ring_topology: bool = False
    pso_velocity_init: str = "unit"
    pso_reflect_velocity: bool = False
    pso_stagnation_restart: bool = False
    ils_acceptance: str = "strict"
    vns_init_starts: int = 1
    vns_plateau_acceptance: bool = False
    grasp_construction: str = "legacy"
    relative_temperature: bool = False
    qtable_import: str = ""
    qtable_export_dir: str = ""
    pool_credit: bool = False
    brkga_parent_selection: str = "non_elite"
    brkga_population_growth: str = "random"
    brkga_intensification: str = "nelder_mead"
    ga_intensification: str = "nelder_mead"
    pso_intensification: str = "nelder_mead"

    def instance_multiplicities(self) -> tuple[int, ...]:
        """Return the number of independent instances of each selected algorithm.

        Returns:
            tuple[int, ...]: One positive count per entry of `active_metaheuristics`; one each
                when no counts were recorded.
        """
        return self.instance_counts or (1,) * len(self.active_metaheuristics)

    def worker_identities(self) -> tuple[tuple[str, str], ...]:
        """List every search in dispatch order with its stable instance identity.

        Returns:
            tuple[tuple[str, str], ...]: Pairs of canonical algorithm name and `NAME#K` identity,
                with K counting from 1 within each name.
        """
        return tuple(
            (name, f"{name}#{ordinal}")
            for name, count in zip(
                self.active_metaheuristics, self.instance_multiplicities(), strict=True
            )
            for ordinal in range(1, count + 1)
        )


class NativeProblem(Protocol):
    """Describe a built-in problem evaluated by the compiled engine.

    Responsibilities:
    - Expose the random-key dimension required to size a portfolio.

    Attributes:
        dimension (int): Positive number of random keys.
    """

    @property
    def dimension(self) -> int:
        """Return the positive random-key dimension.

        Returns:
            int: Number of keys expected by the problem.
        """
        ...
