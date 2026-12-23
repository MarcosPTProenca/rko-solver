"""Configuration parsing and the metaheuristic registry.

Objective:
- Turn packaged or user-supplied TOML into validated, typed run settings.
- Keep one registry that maps canonical algorithm names to their constructors.

Technical approach:
- Resolve display aliases, reject unsupported keys and validate scalar domains.
- Accept either the readable `adaptation` name or the legacy integer `control`.

Flow (pseudocode):
1. Read the required `run` and `active_metaheuristics` tables.
2. Reject unsupported keys and normalize the adaptation mode.
3. Validate pool capacity, algorithm names, instance multiplicities and duplicates.
4. Return an immutable RunConfig for the orchestration layer.

Important criteria:
- Missing or contradictory settings raise ValueError instead of defaulting silently.
- Algorithm names are canonicalized before duplicate and membership checks.

Inputs/Outputs:
- Input: the parsed TOML mapping.
- Output: RunConfig with mode, pool capacity and active algorithm names.
"""

from __future__ import annotations

import math
from ..metaheuristics.brkga import BRKGA
from ..metaheuristics.brkga_cs import BRKGA_CS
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


def _require_bool(run_section: dict[str, object], key: str) -> bool:
    """Return a boolean run setting, defaulting to ``False`` when absent.

    Args:
        run_section (dict[str, object]): Parsed ``[run]`` table.
        key (str): Boolean setting name.

    Returns:
        bool: The validated value.

    Raises:
        ValueError: When the value is present but not a boolean.
    """
    value = run_section.get(key, False)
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


def _require_pool_replacement(run_section: dict[str, object]) -> str:
    """Validate the elite replacement policy and preserve the legacy default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name.

    Raises:
        ValueError: If the setting is not a supported policy name.
    """
    policy = run_section.get("pool_replacement", "current")
    if not isinstance(policy, str) or policy not in ("current", "rank", "rank_cosine"):
        raise ValueError("'run.pool_replacement' must be 'current', 'rank' or 'rank_cosine'.")
    return policy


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


def _require_blend_kernel(run_section: dict[str, object]) -> str:
    """Validate the blending kernel name and preserve the dense legacy default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated kernel name, `dense` or `sparse`.

    Raises:
        ValueError: If the setting is neither `dense` nor `sparse`.
    """
    kernel = run_section.get("blend_kernel", "dense")
    if not isinstance(kernel, str) or kernel not in ("dense", "sparse"):
        raise ValueError("'run.blend_kernel' must be 'dense' or 'sparse'.")
    return kernel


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


def _require_swap_neighborhood(run_section: dict[str, object]) -> str:
    """Validate the swap neighborhood policy and preserve the exhaustive default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name, `exhaustive` or `sampled`.

    Raises:
        ValueError: If the setting is neither `exhaustive` nor `sampled`.
    """
    policy = run_section.get("swap_neighborhood", "exhaustive")
    if isinstance(policy, str) and policy in ("exhaustive", "sampled"):
        return policy
    raise ValueError("'run.swap_neighborhood' must be 'exhaustive' or 'sampled'.")


def _require_boundary(run_section: dict[str, object]) -> str:
    """Validate the PSO boundary policy and preserve the `reject` default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name, `reject` or `reflect`.

    Raises:
        ValueError: If the setting is neither `reject` nor `reflect`.
    """
    policy = run_section.get("boundary", "reject")
    if isinstance(policy, str) and policy in ("reject", "reflect"):
        return policy
    raise ValueError("'run.boundary' must be 'reject' or 'reflect'.")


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


def _require_pso_ring_topology(run_section: dict[str, object]) -> bool:
    """Validate the PSO ring-topology flag; the search portfolio is checked by the native engine.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        bool: Validated flag; ``False`` when the setting is absent.

    Raises:
        ValueError: If the value is not a boolean.
    """
    enabled = run_section.get("pso_ring_topology", False)
    if type(enabled) is not bool:
        raise ValueError("'run.pso_ring_topology' must be a boolean.")
    return enabled


def _require_pso_velocity_init(run_section: dict[str, object]) -> str:
    """Validate the PSO velocity initialization policy and preserve the legacy `unit` default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name, `unit` or `symmetric`.

    Raises:
        ValueError: If the setting is neither `unit` nor `symmetric`.
    """
    policy = run_section.get("pso_velocity_init", "unit")
    if isinstance(policy, str) and policy in ("unit", "symmetric"):
        return policy
    raise ValueError("'run.pso_velocity_init' must be 'unit' or 'symmetric'.")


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


def _require_ils_acceptance(run_section: dict[str, object]) -> str:
    """Validate the ILS trajectory acceptance policy and preserve the strict default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name, `strict` or `stagnation_restart`.

    Raises:
        ValueError: If the setting is neither `strict` nor `stagnation_restart`.
    """
    policy = run_section.get("ils_acceptance", "strict")
    if isinstance(policy, str) and policy in ("strict", "stagnation_restart"):
        return policy
    raise ValueError("'run.ils_acceptance' must be 'strict' or 'stagnation_restart'.")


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


def _require_vns_plateau_acceptance(run_section: dict[str, object]) -> bool:
    """Validate the VNS equal-cost plateau traversal flag and preserve the strict default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        bool: Validated plateau traversal flag.

    Raises:
        ValueError: If the setting is not a boolean.
    """
    value = run_section.get("vns_plateau_acceptance", False)
    if type(value) is bool:
        return value
    raise ValueError("'run.vns_plateau_acceptance' must be a boolean.")


def _require_grasp_construction(run_section: dict[str, object]) -> str:
    """Validate the GRASP construction policy and preserve the legacy default.

    Args:
        run_section (dict[str, object]): Parsed run settings.

    Returns:
        str: Validated policy name, `legacy` or `v3_rcl`.

    Raises:
        ValueError: If the setting is neither `legacy` nor `v3_rcl`.
    """
    policy = run_section.get("grasp_construction", "legacy")
    if isinstance(policy, str) and policy in ("legacy", "v3_rcl"):
        return policy
    raise ValueError("'run.grasp_construction' must be 'legacy' or 'v3_rcl'.")


def parse_run_config(cfg: dict[str, object]) -> RunConfig:
    """Validate and normalize run configuration loaded from ``config.toml``."""
    try:
        run_section = cfg["run"]
        active_section = cfg["active_metaheuristics"]
    except KeyError as exc:
        raise ValueError("Invalid config.toml: missing required sections.") from exc

    if not isinstance(run_section, dict) or not isinstance(active_section, dict):
        raise ValueError(
            "Invalid config.toml: sections 'run' and 'active_metaheuristics' must be tables."
        )

    unsupported = set(run_section) - {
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
        "blend_kernel",
        "blend_mutation_rate",
        "binary_epoch_reward",
        "improvement_schedule",
        "boundary",
        "pso_ring_topology",
        "pso_velocity_init",
        "pso_reflect_velocity",
        "ils_acceptance",
        "vns_init_starts",
        "vns_plateau_acceptance",
        "grasp_construction",
    }
    if unsupported:
        raise ValueError(f"Unsupported run settings: {', '.join(sorted(unsupported))}")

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
        raise ValueError(
            "Invalid config.toml: 'active_metaheuristics.list' must be a non-empty list."
        )

    if any(not isinstance(name, str) for name in active_raw):
        raise ValueError("Metaheuristic names must be strings.")
    prefill_pool = _require_bool(run_section, "prefill_pool")
    progress_schedule = _require_bool(run_section, "progress_schedule")
    action_space = _require_action_space(run_section, control)
    active, multiplicities = _parse_active_entries(active_raw)

    boundary = _require_boundary(run_section)
    return RunConfig(
        control=control,
        pool_size=pool_size,
        active_metaheuristics=active,
        instance_counts=multiplicities,
        prefill_pool=prefill_pool,
        progress_schedule=progress_schedule,
        action_space=action_space,
        pool_replacement=_require_pool_replacement(run_section),
        nelder_mead_budget=_require_nelder_mead_budget(run_section),
        shake_moves=_require_shake_moves(run_section),
        swap_neighborhood=_require_swap_neighborhood(run_section),
        blend_kernel=_require_blend_kernel(run_section),
        blend_mutation_rate=_require_blend_mutation_rate(run_section),
        binary_epoch_reward=_require_binary_epoch_reward(run_section, control),
        improvement_schedule=_require_improvement_schedule(run_section, control, progress_schedule),
        boundary=boundary,
        pso_ring_topology=_require_pso_ring_topology(run_section),
        pso_velocity_init=_require_pso_velocity_init(run_section),
        pso_reflect_velocity=_require_pso_reflect_velocity(run_section, boundary),
        ils_acceptance=_require_ils_acceptance(run_section),
        vns_init_starts=_require_vns_init_starts(run_section),
        vns_plateau_acceptance=_require_vns_plateau_acceptance(run_section),
        grasp_construction=_require_grasp_construction(run_section),
    )
