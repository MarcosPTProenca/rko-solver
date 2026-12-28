"""Contract tests for the experimental options that only the Rust engine accepts.

Objective:
- Verify that each Rust-only run option is refused by the Python engine for a non-default value
  and accepted by the Rust engine, and that the accepted value reaches the Rust run settings
  unchanged.

Technical approach:
- Copy the packaged parameter directory and overwrite one value of `config.toml` with a valid
  non-default literal, using the same substitution as the fuzz test.
- Python: the public solver must raise `ValueError` whose message names the option.
- Rust: the public solver must complete the run, and the orchestration parser must keep the
  value in the corresponding `RunConfig` field.

Flow (pseudocode):
1. Copy the packaged parameter directory into a temporary directory.
2. Replace the option's value in `config.toml`.
3. Solve with the Python engine and expect a `ValueError` naming the option.
4. Solve with the Rust engine and expect the run to complete.
5. Parse the mutated configuration and compare the `RunConfig` field with the expected value.

Important criteria:
- Tests check the acceptance contract only; they make no quality or speed claim.
- The cases mirror the rejections in `preparation.py` and `engine.py`, and the options documented
  in `docs/native.md`. `binary_epoch_reward` is excluded because the Python engine accepts it.

Inputs/Outputs:
- Input: the packaged `config.toml` and one (option, literal, expected value, adaptation) case.
- Output: pytest pass or failure for each case.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir

SETTINGS = {"python": {"execution": "sequential"}, "rust": {"n_jobs": 1}}
CASES = [
    pytest.param(
        "pool_replacement", '"rank_cosine"', "rank_cosine", "fixed", id="pool_replacement"
    ),
    pytest.param("shake_moves", '"rank_block:4"', "rank_block:4", "fixed", id="shake_moves"),
    pytest.param("nelder_mead_budget", "0x10", 16, "fixed", id="nelder_mead_budget"),
    pytest.param("improvement_schedule", "true", True, "adaptive", id="improvement_schedule"),
    pytest.param("swap_neighborhood", '"sampled"', "sampled", "fixed", id="swap_neighborhood"),
    pytest.param("chaos_local_search", "true", True, "fixed", id="chaos_local_search"),
    pytest.param("rvnd_order", '"random"', "random", "fixed", id="rvnd_order"),
    pytest.param("rvnd_max_sweeps", "20", 20, "fixed", id="rvnd_max_sweeps"),
    pytest.param("rvnd_nelder_mead", "false", False, "fixed", id="rvnd_nelder_mead"),
    pytest.param(
        "ils_acceptance",
        '"stagnation_restart"',
        "stagnation_restart",
        "fixed",
        id="ils_acceptance",
    ),
    pytest.param("vns_init_starts", "10", 10, "fixed", id="vns_init_starts"),
    pytest.param(
        "vns_plateau_acceptance",
        "true",
        True,
        "fixed",
        id="vns_plateau_acceptance",
    ),
    pytest.param("grasp_construction", '"v3_rcl"', "v3_rcl", "fixed", id="grasp_construction"),
    pytest.param("brkga_cs_community", '"v3"', "v3", "fixed", id="brkga_cs_community"),
    pytest.param("ga_generation", '"v3"', "v3", "fixed", id="ga_generation"),
    pytest.param("pso_velocity_init", '"symmetric"', "symmetric", "fixed", id="pso_velocity_init"),
    pytest.param(
        "pso_stagnation_restart",
        "true",
        True,
        "fixed",
        id="pso_stagnation_restart",
    ),
    pytest.param("relative_temperature", "true", True, "fixed", id="relative_temperature"),
    pytest.param("pool_credit", "true", True, "fixed", id="pool_credit"),
    pytest.param(
        "brkga_parent_selection", '"mixed"', "mixed", "fixed", id="brkga_parent_selection"
    ),
    pytest.param(
        "brkga_population_growth",
        '"offspring"',
        "offspring",
        "adaptive",
        id="brkga_population_growth",
    ),
    pytest.param("brkga_intensification", '"rvnd"', "rvnd", "fixed", id="brkga_intensification"),
    pytest.param("ga_intensification", '"rvnd"', "rvnd", "fixed", id="ga_intensification"),
    pytest.param("pso_intensification", '"rvnd"', "rvnd", "fixed", id="pso_intensification"),
    pytest.param(
        "nm_exchange_gating",
        "true",
        True,
        "fixed",
        id="nm_exchange_gating",
    ),
    pytest.param("sa_cycle_qlearning", "true", True, "adaptive", id="sa_cycle_qlearning"),
    pytest.param("sa_improving_level_rvnd", "true", True, "fixed", id="sa_improving_level_rvnd"),
    pytest.param(
        "sa_nonimproving_cycle_restart",
        "true",
        True,
        "fixed",
        id="sa_nonimproving_cycle_restart",
    ),
    pytest.param("restart_fraction", "0.5", 0.5, "fixed", id="restart_fraction"),
    pytest.param("ipr_strategy", '"online"', "online", "fixed", id="ipr_strategy"),
    pytest.param("action_space", '"adjacent"', "adjacent", "adaptive", id="action_space"),
]


def decode(keys: np.ndarray) -> np.ndarray:
    """Return the keys unchanged.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The same keys.
    """
    return np.asarray(keys)


def cost(point: np.ndarray) -> float:
    """Return the squared distance to 0.3, a smooth objective with an interior optimum.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective to minimize.
    """
    return float(np.sum((np.asarray(point) - 0.3) ** 2))


def mutate_config(directory: Path, key: str, literal: str) -> Path:
    """Copy the packaged parameters and overwrite one value of `config.toml`.

    Args:
        directory (Path): Temporary directory that receives the copy.
        key (str): Key of `config.toml` to overwrite.
        literal (str): TOML literal written in place of the current value.

    Returns:
        Path: Parameter directory holding the mutated configuration.

    Raises:
        AssertionError: If `key` is not present in `config.toml`.
    """
    params = directory / "params"
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
    text, count = re.subn(
        pattern,
        lambda match: match.group(1) + literal + match.group(3),
        path.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE,
    )
    assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def use_only_de(params: Path) -> None:
    """Replace the active portfolio of a copied configuration with the DE algorithm alone.

    Args:
        params (Path): Parameter directory whose `config.toml` is rewritten in place.

    Raises:
        AssertionError: If the active-algorithm list is not found.
    """
    path = params / "config.toml"
    text, count = re.subn(
        r"^list = \[.*?^\]",
        'list = ["DE"]',
        path.read_text(encoding="utf-8"),
        count=1,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert count == 1
    path.write_text(text, encoding="utf-8")


def solve(engine: str, params: Path, adaptation: str) -> object:
    """Run the public solver on a parameter directory with one engine.

    Args:
        engine (str): `python` or `rust`.
        params (Path): Parameter directory to use.
        adaptation (str): `fixed` or `adaptive`.

    Returns:
        object: The result returned by `RKO.solve`.

    Raises:
        ValueError: If the engine refuses the configuration.
    """
    return RKO(
        Callbacks(decode, cost, 12),
        params_dir=params,
        adaptation=adaptation,
        max_evaluations=15,
        random_state=1,
        engine=engine,
        **SETTINGS[engine],
    ).solve(1.0)


@pytest.mark.parametrize(("key", "literal", "expected", "adaptation"), CASES)
def test_python_refuses_and_rust_accepts_the_rust_only_option(
    tmp_path: Path, key: str, literal: str, expected: object, adaptation: str
) -> None:
    """A non-default Rust-only option is refused by Python and accepted and kept by Rust.

    Args:
        tmp_path (Path): Pytest temporary directory for the mutated parameters.
        key (str): Rust-only option to set.
        literal (str): Valid non-default TOML literal for the option.
        expected (object): Value that the parsed `RunConfig` field must hold.
        adaptation (str): `fixed` or `adaptive`, as the option requires.

    Raises:
        AssertionError: If Python accepts the option, Rust refuses it, or the value changes.
    """
    params = mutate_config(tmp_path, key, literal)
    with pytest.raises(ValueError, match=key):
        solve("python", params, adaptation)
    solve("rust", params, adaptation)
    parsed = parse_run_config(tomllib.loads((params / "config.toml").read_text(encoding="utf-8")))
    assert getattr(parsed, key) == expected


def test_python_refuses_qtable_paths_and_rust_exports_them(tmp_path: Path) -> None:
    """The Q-table path options are refused by Python and, on Rust, write one snapshot file.

    Args:
        tmp_path (Path): Pytest temporary directory for the mutated parameters and exports.

    Raises:
        AssertionError: If Python accepts the option, Rust refuses it, or no snapshot is written.
    """
    export_dir = tmp_path / "exports"
    params = mutate_config(tmp_path, "qtable_export_dir", f'"{export_dir.as_posix()}"')
    with pytest.raises(ValueError, match="qtable_export_dir"):
        solve("python", params, "adaptive")
    solve("rust", params, "adaptive")
    parsed = parse_run_config(tomllib.loads((params / "config.toml").read_text(encoding="utf-8")))
    assert parsed.qtable_export_dir == export_dir.as_posix()
    files = list(export_dir.iterdir())
    assert files and all(path.suffix == ".qtable" for path in files)


@pytest.mark.parametrize("key", ["de_metropolis", "de_best_refinement"])
def test_de_options_are_refused_by_python_and_need_a_de_portfolio_on_rust(
    tmp_path: Path, key: str
) -> None:
    """DE options are refused by Python and, on Rust, bound to a DE search.

    Args:
        tmp_path (Path): Pytest temporary directory for the mutated parameters.
        key (str): Opt-in DE option to enable.

    Raises:
        AssertionError: If Python accepts the option, or Rust accepts it without a DE search
            or refuses it with a DE portfolio.
    """
    params = mutate_config(tmp_path, key, "true")
    with pytest.raises(ValueError, match=key):
        solve("python", params, "fixed")
    with pytest.raises(ValueError, match="DE"):
        solve("rust", params, "fixed")
    use_only_de(params)
    with pytest.raises(ValueError, match=key):
        solve("python", params, "fixed")
    solve("rust", params, "fixed")
    parsed = parse_run_config(tomllib.loads((params / "config.toml").read_text(encoding="utf-8")))
    assert getattr(parsed, key) is True
