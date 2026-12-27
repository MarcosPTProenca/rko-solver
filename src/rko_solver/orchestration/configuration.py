"""Configuration parsing and the metaheuristic registry.

Objective:
- Turn packaged or user-supplied TOML into validated, typed run settings.
- Keep one registry that maps canonical algorithm names to their constructors.

Technical approach:
- Resolve aliases, reject unknown keys, validate domains; accept `adaptation` or legacy `control`.

Flow (pseudocode):
1. Read the required `run` and `active_metaheuristics` tables.
2. Reject unsupported keys and normalize the adaptation mode.
3. Validate pool capacity, algorithm names, instance multiplicities and duplicates.
4. Return an immutable RunConfig for the orchestration layer.

Important criteria:
- Missing or contradictory settings raise ValueError; algorithm names are canonicalized first.

Inputs/Outputs:
- Input: the parsed TOML mapping.
- Output: RunConfig with mode, pool capacity and active algorithm names.
"""

from __future__ import annotations

import math
from ..metaheuristics.brkga import BRKGA
from ..metaheuristics.brkga_cs import BRKGA_CS
from ..metaheuristics.de import DE
from ..metaheuristics.eils import EILS
from ..metaheuristics.ga import GeneticAlgorithm
from ..metaheuristics.grasp import GRASP
from ..metaheuristics.ils import ILS
from ..metaheuristics.ipr import IPR
from ..metaheuristics.lns import LNS
from ..metaheuristics.multi_start import MultiStart
from ..metaheuristics.pso import PSO
from ..metaheuristics.sa import SA
from ..metaheuristics.vns import VNS
from .adaptation import normalize_adaptation
from .brkga_options import BrkgaGrowthOptions
from .intensification_options import CandidateIntensificationOptions
from .ipr_strategies import IprStrategyOptions
from .nm_exchange import NmExchangeConfig
from .qtable_options import QTableOptions
from .restart_options import RestartOptions
from .sa_cycle import SaCycleConfig
from .types import MhSpec
from .types import RunConfig

MH_ALIASES: dict[str, str] = {
    "GeneticAlgorithm": "GA",
}

MAX_INSTANCES_PER_ALGORITHM = 8
MAX_TOTAL_INSTANCES = 32

MH_SPECS: dict[str, MhSpec] = {
    "SA": MhSpec(
        constructor=SA,
        int_params=("sa_max",),
        float_params=("t0", "alpha", "beta_min", "beta_max"),
        supports_control=True,
    ),
    "MultiStart": MhSpec(constructor=MultiStart),
    "ILS": MhSpec(
        constructor=ILS,
        float_params=("beta_min", "beta_max"),
        supports_control=True,
    ),
    "VNS": MhSpec(
        constructor=VNS,
        int_params=("k_max",),
        float_params=("beta_min",),
        supports_control=True,
    ),
    "LNS": MhSpec(
        constructor=LNS,
        float_params=("beta_min", "beta_max", "t0", "alpha_lns"),
        supports_control=True,
    ),
    "GRASP": MhSpec(
        constructor=GRASP,
        float_params=("hs", "he"),
        supports_control=True,
    ),
    "BRKGA": MhSpec(
        constructor=BRKGA,
        int_params=("p",),
        float_params=("pe", "pm", "rhoe"),
        supports_control=True,
    ),
    "GA": MhSpec(
        constructor=GeneticAlgorithm,
        int_params=("size_pop",),
        float_params=("prob_cros", "prob_mut"),
        supports_control=True,
    ),
    "PSO": MhSpec(
        constructor=PSO,
        int_params=("p_size",),
        float_params=("c1", "c2", "w"),
        supports_control=True,
    ),
    "BRKGA_CS": MhSpec(
        constructor=BRKGA_CS,
        int_params=("p",),
        float_params=("pe", "pm", "rhoe"),
        supports_control=True,
    ),
    "IPR": MhSpec(constructor=IPR),
    "DE": MhSpec(
        constructor=DE,
        int_params=("p",),
        float_params=("cr", "f"),
        supports_control=True,
    ),
    "EILS": MhSpec(
        constructor=EILS,
        float_params=("beta_min", "beta_max", "nmax"),
    ),
}


def canonical_mh_name(name: str) -> str:
    """Return the canonical metaheuristic name (resolving aliases)."""
    normalized = name.strip()
    return MH_ALIASES.get(normalized, normalized)


def parse_mh_entry(entry: str) -> tuple[str, int]:
    """Split one active-list entry into its canonical name and instance multiplicity.

    Args:
        entry (str): `NAME`, or `NAME:K` for K independent instances with K from 1 to
            `MAX_INSTANCES_PER_ALGORITHM`.

    Returns:
        tuple[str, int]: Canonical algorithm name and its number of instances.

    Raises:
        ValueError: If the multiplicity is not a plain integer or is outside the per-algorithm cap.
    """
    name, separator, count_text = entry.partition(":")
    if not separator:
        return canonical_mh_name(name), 1
    if not (count_text.isascii() and count_text.isdigit()):
        raise ValueError(_multiplicity_message(entry))
    count = int(count_text)
    if not 1 <= count <= MAX_INSTANCES_PER_ALGORITHM:
        raise ValueError(_multiplicity_message(entry))
    return canonical_mh_name(name), count


def _multiplicity_message(entry: str) -> str:
    """Describe a rejected `NAME:K` entry with the accepted range.

    Args:
        entry (str): The entry that failed validation.

    Returns:
        str: Message naming the entry and the valid multiplicity range.
    """
    return (
        f"Invalid metaheuristic entry {entry!r}: instance multiplicity must be an integer "
        f"from 1 to {MAX_INSTANCES_PER_ALGORITHM}."
    )


def _require_bool(run_section: dict[str, object], key: str, default: bool = False) -> bool:
    """Return a boolean run setting, defaulting to ``default`` when absent.

    Args:
        run_section (dict[str, object]): Parsed ``[run]`` table.
        key (str): Boolean setting name.
        default (bool): Value returned when the setting is absent.

    Returns:
        bool: The validated value.

    Raises:
        ValueError: When the value is present but not a boolean.
    """
    value = run_section.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"Invalid config.toml: 'run.{key}' must be a boolean.")
    return value


def _require_action_space(run_section: dict[str, object], control: int) -> str:
    """Return the Q-learning action space, defaulting to ``unrestricted`` when absent.

    Args:
        run_section (dict[str, object]): Parsed ``[run]`` table.
        control (int): Normalized control mode; ``1`` is adaptive.

    Returns:
        str: ``unrestricted`` or ``adjacent``.

    Raises:
        ValueError: When the value is unknown, or ``adjacent`` is used without adaptive control.
    """
    action_space = run_section.get("action_space", "unrestricted")
    if action_space not in ("unrestricted", "adjacent"):
        raise ValueError(
            "Invalid config.toml: 'run.action_space' must be 'unrestricted' or 'adjacent'."
        )
    if action_space == "adjacent" and control != 1:
        raise ValueError(
            "Invalid config.toml: 'run.action_space = \"adjacent\"' requires adaptive control."
        )
    return str(action_space)


def _require_choice(
    run_section: dict[str, object],
    key: str,
    default: str,
    choices: tuple[str, ...],
) -> str:
    """Validate a string option against a closed set of allowed choices.

    Args:
        run_section (dict[str, object]): Parsed run settings.
        key (str): Setting name inside `[run]`.
        default (str): Value returned when the setting is absent.
        choices (tuple[str, ...]): Valid string literals for the setting.

    Returns:
        str: Validated choice.

    Raises:
        ValueError: If the value is not a string in `choices`.
    """
    value = run_section.get(key, default)
    if isinstance(value, str) and value in choices:
        return value
    quoted = [f"'{item}'" for item in choices]
    expected = ", ".join(quoted[:-1]) + f" or {quoted[-1]}"
    raise ValueError(f"'run.{key}' must be {expected}.")


def _require_nelder_mead_budget(run_section: dict[str, object]) -> int:
    """Validate the cooperative Nelder-Mead evaluation budget and preserve the legacy default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        int: Evaluations allowed per cooperative Nelder-Mead call; zero disables the option.

    Raises:
        ValueError: If the setting is not a non-negative integer.
    """
    budget = run_section.get("nelder_mead_budget", 0)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("'run.nelder_mead_budget' must be a non-negative integer; 0 disables it.")
    return budget


def _require_blend_mutation_rate(run_section: dict[str, object]) -> float:
    """Validate the blending mutation rate and preserve the 2% legacy default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        float: Per-gene mutation probability within `[0, 1]`.

    Raises:
        ValueError: If the value is not a finite real number within `[0, 1]`.
    """
    rate = run_section.get("blend_mutation_rate", 0.02)
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError("'run.blend_mutation_rate' must be a number within [0, 1].")
    if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError("'run.blend_mutation_rate' must be a number within [0, 1].")
    return float(rate)


def _require_shake_moves(run_section: dict[str, object]) -> str:
    """Validate the shaking move set and preserve the classic default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated move-set name, `classic` or `rank_block:<keys>`.

    Raises:
        ValueError: If the setting is neither `classic` nor a `rank_block:<digits>` name.
    """
    message = "'run.shake_moves' must be 'classic' or 'rank_block:<keys>'."
    moves = run_section.get("shake_moves", "classic")
    if not isinstance(moves, str):
        raise ValueError(message)
    prefix, separator, size = moves.partition(":")
    if moves == "classic" or (prefix == "rank_block" and separator and size.isdigit()):
        return moves
    raise ValueError(message)


def _require_binary_epoch_reward(run_section: dict[str, object], control: int) -> bool:
    """Validate the binary epoch reward flag and require adaptive control when it is enabled.

    Args:
        run_section (dict[str, object]): Parsed run settings.
        control (int): Validated control mode, 0 offline or 1 adaptive.

    Returns:
        bool: Validated flag; ``False`` when the setting is absent.

    Raises:
        ValueError: If the value is not a boolean or is enabled without adaptive control.
    """
    enabled = run_section.get("binary_epoch_reward", False)
    if type(enabled) is not bool:
        raise ValueError("'run.binary_epoch_reward' must be a boolean.")
    if enabled and control != 1:
        raise ValueError("'run.binary_epoch_reward = true' requires adaptive control.")
    return enabled


def _require_pso_reflect_velocity(run_section: dict[str, object], boundary: str) -> bool:
    """Validate the PSO reflected-velocity sign flip flag and require `boundary = 'reflect'`.

    Args:
        run_section (dict[str, object]): Parsed run settings.
        boundary (str): Validated PSO boundary policy.

    Returns:
        bool: Validated flag; ``False`` when the setting is absent.

    Raises:
        ValueError: If the value is not a boolean or is enabled without `boundary = 'reflect'`.
    """
    enabled = run_section.get("pso_reflect_velocity", False)
    if type(enabled) is not bool:
        raise ValueError("'run.pso_reflect_velocity' must be a boolean.")
    if enabled and boundary != "reflect":
        raise ValueError("'run.pso_reflect_velocity = true' requires 'run.boundary = \"reflect\"'.")
    return enabled


def _require_improvement_schedule(
    run_section: dict[str, object], control: int, progress_schedule: bool
) -> bool:
    """Validate the improvement schedule flag and its adaptive and progress-schedule constraints.

    Args:
        run_section (dict[str, object]): Parsed run settings.
        control (int): Validated control mode, 0 offline or 1 adaptive.
        progress_schedule (bool): Validated progress schedule flag.

    Returns:
        bool: Validated flag; ``False`` when the setting is absent.

    Raises:
        ValueError: If the value is not a boolean, is enabled without adaptive control, or is
            enabled together with ``progress_schedule``.
    """
    enabled = run_section.get("improvement_schedule", False)
    if type(enabled) is not bool:
        raise ValueError("'run.improvement_schedule' must be a boolean.")
    if enabled and control != 1:
        raise ValueError("'run.improvement_schedule = true' requires adaptive control.")
    if enabled and progress_schedule:
        raise ValueError(
            "'run.improvement_schedule = true' cannot be combined with "
            "'run.progress_schedule = true'."
        )
    return enabled


def _parse_active_entries(active_raw: list[str]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Validate the active metaheuristic entries and split them into names and instance counts.

    Args:
        active_raw (list[str]): Validated string entries of ``active_metaheuristics.list``.

    Returns:
        tuple[tuple[str, ...], tuple[int, ...]]: Canonical names and their instance counts.

    Raises:
        ValueError: If a name repeats, the total instance count exceeds the cap, or a name is
            unknown.
    """
    entries = [parse_mh_entry(name) for name in active_raw]
    active = tuple(name for name, _ in entries)
    if len(set(active)) != len(active):
        raise ValueError(
            "Duplicate metaheuristic names are not supported; use 'NAME:K' for K instances."
        )
    multiplicities = tuple(count for _, count in entries)
    if sum(multiplicities) > MAX_TOTAL_INSTANCES:
        raise ValueError(
            f"Too many metaheuristic instances: the total cap is {MAX_TOTAL_INSTANCES}."
        )
    unknown = sorted(name for name in active if name not in MH_SPECS)
    if unknown:
        raise ValueError(f"Unknown metaheuristic names in config.toml: {', '.join(unknown)}")
    return active, multiplicities


def _require_vns_init_starts(run_section: dict[str, object]) -> int:
    """Validate the VNS initial start count and preserve the single-start default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        int: Validated initial start count in `[1, 100]`.

    Raises:
        ValueError: If the setting is not a non-boolean integer in `[1, 100]`.
    """
    starts = run_section.get("vns_init_starts", 1)
    if type(starts) is int and 1 <= starts <= 100:
        return starts
    raise ValueError("'run.vns_init_starts' must be an integer between 1 and 100.")


def _require_rvnd_max_sweeps(run_section: dict[str, object]) -> int:
    """Validate the RVND sweep cap and preserve the legacy unbounded default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        int: Maximum neighborhood sweeps per RVND call; zero disables the cap.

    Raises:
        ValueError: If the setting is not a non-boolean integer in `[0, 10000]`.
    """
    cap = run_section.get("rvnd_max_sweeps", 0)
    if type(cap) is int and 0 <= cap <= 10_000:
        return cap
    raise ValueError("'run.rvnd_max_sweeps' must be an integer between 0 and 10000; 0 disables it.")


SUPPORTED_RUN_KEYS: frozenset[str] = frozenset(
    {
        "control",
        "adaptation",
        "pool_size",
        "prefill_pool",
        "progress_schedule",
        "action_space",
        "pool_replacement",
        "nelder_mead_budget",
        "shake_moves",
        "swap_neighborhood",
        "chaos_local_search",
        "rvnd_order",
        "rvnd_max_sweeps",
        "rvnd_nelder_mead",
        "blend_kernel",
        "blend_mutation_rate",
        "binary_epoch_reward",
        "improvement_schedule",
        "boundary",
        "pso_ring_topology",
        "pso_velocity_init",
        "pso_reflect_velocity",
        "pso_stagnation_restart",
        "ils_acceptance",
        "vns_init_starts",
        "vns_plateau_acceptance",
        "brkga_cs_community",
        "grasp_construction",
        "relative_temperature",
        "pool_credit",
        "brkga_parent_selection",
        "brkga_population_growth",
        "de_metropolis",
        "de_best_refinement",
        "ga_generation",
    }
)


def _require_supported_keys(run_section: dict[str, object]) -> None:
    """Reject every `[run]` key that the parser does not know.

    Args:
        run_section (dict[str, object]): Parsed `[run]` table.

    Raises:
        ValueError: If the table holds a key outside the supported set.
    """
    unsupported = (
        set(run_section)
        - SUPPORTED_RUN_KEYS
        - QTableOptions.KEYS
        - CandidateIntensificationOptions.KEYS
        - NmExchangeConfig.KEYS
        - SaCycleConfig.KEYS
        - RestartOptions.KEYS
        - IprStrategyOptions.KEYS
    )
    if unsupported:
        raise ValueError(f"Unsupported run settings: {', '.join(sorted(unsupported))}")


def parse_run_config(cfg: dict[str, object]) -> RunConfig:
    """Validate and normalize run configuration loaded from ``config.toml``."""
    try:
        run_section = cfg["run"]
        active_section = cfg["active_metaheuristics"]
    except KeyError as exc:
        raise ValueError("Invalid config.toml: missing required sections.") from exc

    if not isinstance(run_section, dict) or not isinstance(active_section, dict):
        raise ValueError("Invalid config.toml: 'run' and 'active_metaheuristics' must be tables.")

    _require_supported_keys(run_section)

    try:
        control = normalize_adaptation(run_section.get("adaptation"), run_section.get("control"))
        pool_size = run_section["pool_size"]
        active_raw = active_section["list"]
    except KeyError as exc:
        raise ValueError("Invalid config.toml: required keys are missing.") from exc

    if control is None:
        raise ValueError(
            "Invalid config.toml: 'run.adaptation' must be 'fixed' or 'adaptive' "
            "(or the legacy 'run.control' 0/1)."
        )
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("Invalid config.toml: 'run.pool_size' must be > 0.")
    if not isinstance(active_raw, list) or not active_raw:
        raise ValueError("Invalid config.toml: 'active_metaheuristics.list' must be non-empty.")

    if any(not isinstance(name, str) for name in active_raw):
        raise ValueError("Metaheuristic names must be strings.")
    prefill_pool = _require_bool(run_section, "prefill_pool")
    progress_schedule = _require_bool(run_section, "progress_schedule")
    action_space = _require_action_space(run_section, control)
    active, multiplicities = _parse_active_entries(active_raw)

    boundary = _require_choice(run_section, "boundary", "reject", ("reject", "reflect"))
    return RunConfig(
        control=control,
        pool_size=pool_size,
        active_metaheuristics=active,
        instance_counts=multiplicities,
        prefill_pool=prefill_pool,
        progress_schedule=progress_schedule,
        action_space=action_space,
        pool_replacement=_require_choice(
            run_section, "pool_replacement", "current", ("current", "rank", "rank_cosine")
        ),
        nelder_mead_budget=_require_nelder_mead_budget(run_section),
        shake_moves=_require_shake_moves(run_section),
        swap_neighborhood=_require_choice(
            run_section, "swap_neighborhood", "exhaustive", ("exhaustive", "sampled")
        ),
        chaos_local_search=_require_bool(run_section, "chaos_local_search"),
        rvnd_order=_require_choice(run_section, "rvnd_order", "fixed", ("fixed", "random")),
        rvnd_max_sweeps=_require_rvnd_max_sweeps(run_section),
        rvnd_nelder_mead=_require_bool(run_section, "rvnd_nelder_mead", default=True),
        blend_kernel=_require_choice(run_section, "blend_kernel", "dense", ("dense", "sparse")),
        blend_mutation_rate=_require_blend_mutation_rate(run_section),
        binary_epoch_reward=_require_binary_epoch_reward(run_section, control),
        improvement_schedule=_require_improvement_schedule(run_section, control, progress_schedule),
        boundary=boundary,
        pso_ring_topology=_require_bool(run_section, "pso_ring_topology"),
        pso_velocity_init=_require_choice(
            run_section, "pso_velocity_init", "unit", ("unit", "symmetric")
        ),
        pso_reflect_velocity=_require_pso_reflect_velocity(run_section, boundary),
        pso_stagnation_restart=_require_bool(run_section, "pso_stagnation_restart"),
        ils_acceptance=_require_choice(
            run_section, "ils_acceptance", "strict", ("strict", "stagnation_restart")
        ),
        vns_init_starts=_require_vns_init_starts(run_section),
        vns_plateau_acceptance=_require_bool(run_section, "vns_plateau_acceptance"),
        brkga_cs_community=_require_choice(
            run_section, "brkga_cs_community", "legacy", ("legacy", "v3")
        ),
        grasp_construction=_require_choice(
            run_section, "grasp_construction", "legacy", ("legacy", "v3_rcl")
        ),
        relative_temperature=_require_bool(run_section, "relative_temperature"),
        **QTableOptions.settings(run_section),
        pool_credit=_require_bool(run_section, "pool_credit"),
        brkga_parent_selection=_require_choice(
            run_section, "brkga_parent_selection", "non_elite", ("non_elite", "mixed")
        ),
        brkga_population_growth=BrkgaGrowthOptions.policy(run_section, control),
        **CandidateIntensificationOptions.settings(run_section),
        **NmExchangeConfig.settings(run_section),
        **SaCycleConfig.settings(run_section, control),
        restart_fraction=RestartOptions.fraction(run_section),
        ipr_strategy=IprStrategyOptions.strategy(run_section),
        de_metropolis=_require_bool(run_section, "de_metropolis"),
        de_best_refinement=_require_bool(run_section, "de_best_refinement"),
        ga_generation=_require_choice(run_section, "ga_generation", "legacy", ("legacy", "v3")),
    )
