"""Contract tests for opt-in BRKGA mixed parent selection and offspring population growth.

Objective:
- Verify that `brkga_parent_selection` defaults to `non_elite` and `brkga_population_growth`
  defaults to `random`, preserving legacy BRKGA trajectories bit-identically under a fixed seed.
- Verify that both options can be enabled independently or together on the Rust engine, run
  deterministically with exact evaluation budgets, and are rejected when misconfigured.

Technical approach:
- Copy the packaged parameter directory, mutate `config.toml`, and invoke the public `RKO`
  entry point and the low-level `rko_solver._native.run` boundary.
- Test offline and adaptive BRKGA portfolios, non-BRKGA portfolios, invalid TOML values, and
  non-Rust engines (`python`, `cpp`, `auto`).

Flow (pseudocode):
1. Compare unmodified defaults with explicit `non_elite` / `random` on a fixed seed.
2. Run `mixed` alone, `offspring` alone, and both together; check determinism and budgets.
3. Verify shorter native `flags` tuples match explicit 23-element defaults.
4. Reject invalid values, offline `offspring`, non-BRKGA portfolios, and non-Rust engines.

Important criteria:
- Tests verify contracts, reproducibility and budgets only; no quality or speed claim is made.

Inputs/Outputs:
- Input: fixed Knapsack / quadratic problems, mutated parameter directories and flags tuples.
- Output: assertions over results, parsed `RunConfig` fields and raised exceptions.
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

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(30)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(30)]
CAPACITY = 320
BRKGA_STATES = [
    [float(p), pe, pm, rhoe]
    for p in (10, 24, 40)
    for pe in (0.15, 0.25)
    for pm in (0.10, 0.15)
    for rhoe in (0.65, 0.75)
]
BRKGA_OFFLINE = [20.0, 0.20, 0.10, 0.70]


def decode(keys: np.ndarray) -> np.ndarray:
    """Return random keys unchanged.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The same keys.
    """
    return np.asarray(keys)


def cost(point: np.ndarray) -> float:
    """Return squared distance to 0.3 for deterministic public-solver tests.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Non-negative objective value.
    """
    return float(np.sum((np.asarray(point) - 0.3) ** 2))


def write_params(tmp_path: Path, name: str, overrides: dict[str, str]) -> Path:
    """Copy packaged parameter files and overwrite selected keys in `config.toml`.

    Args:
        tmp_path (Path): Pytest temporary directory.
        name (str): Subdirectory name for this parameter copy.
        overrides (dict[str, str]): Mapping of `config.toml` key to TOML literal.

    Returns:
        Path: Path to the mutated parameter directory.
    """
    params = tmp_path / name
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    for key, literal in overrides.items():
        pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
        text, count = re.subn(
            pattern,
            lambda match, lit=literal: match.group(1) + lit + match.group(3),
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def run_native_brkga(flags: tuple | None, adaptive: bool = True, seed: int = 7) -> dict:
    """Run one BRKGA search directly through `rko_solver._native.run`.

    Args:
        flags (tuple | None): Positional flags tuple or None.
        adaptive (bool): Whether BRKGA runs in adaptive mode.
        seed (int): Base random seed.

    Returns:
        dict: Native result dictionary.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    spec = ("BRKGA", BRKGA_OFFLINE, BRKGA_STATES if adaptive else [], adaptive)
    return native.run(
        problem,
        [spec],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=300,
        initial_keys=None,
    )


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_explicit_defaults_match_unmodified_packaged_config(
    tmp_path: Path, adaptation: str
) -> None:
    """Explicit legacy values produce the exact same seeded run as unmodified defaults.

    Args:
        tmp_path (Path): Pytest temporary directory.
        adaptation (str): `fixed` or `adaptive`.
    """
    explicit = write_params(
        tmp_path,
        f"explicit_{adaptation}",
        {
            "brkga_parent_selection": '"non_elite"',
            "brkga_population_growth": '"random"',
        },
    )
    baseline = RKO(
        Callbacks(decode, cost, 12),
        algorithms=["BRKGA"],
        adaptation=adaptation,
        max_evaluations=200,
        random_state=13,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)
    configured = RKO(
        Callbacks(decode, cost, 12),
        algorithms=["BRKGA"],
        adaptation=adaptation,
        params_dir=explicit,
        max_evaluations=200,
        random_state=13,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)
    assert baseline.cost == configured.cost
    assert baseline.keys == configured.keys
    assert baseline.searches[0].n_evaluations == configured.searches[0].n_evaluations


@pytest.mark.parametrize(
    ("parent_selection", "population_growth", "adaptation"),
    [
        ('"mixed"', '"random"', "fixed"),
        ('"mixed"', '"random"', "adaptive"),
        ('"non_elite"', '"offspring"', "adaptive"),
        ('"mixed"', '"offspring"', "adaptive"),
    ],
)
def test_independent_and_combined_options_are_deterministic_and_budgeted(
    tmp_path: Path, parent_selection: str, population_growth: str, adaptation: str
) -> None:
    """Each opt-in combination runs deterministically and spends the exact evaluation cap.

    Args:
        tmp_path (Path): Pytest temporary directory.
        parent_selection (str): TOML literal for `brkga_parent_selection`.
        population_growth (str): TOML literal for `brkga_population_growth`.
        adaptation (str): `fixed` or `adaptive`.
    """
    params = write_params(
        tmp_path,
        "case",
        {
            "brkga_parent_selection": parent_selection,
            "brkga_population_growth": population_growth,
        },
    )

    def run_once() -> object:
        return RKO(
            Callbacks(decode, cost, 12),
            algorithms=["BRKGA"],
            adaptation=adaptation,
            params_dir=params,
            max_evaluations=250,
            random_state=17,
            engine="rust",
            n_jobs=1,
        ).solve(10.0)

    first = run_once()
    second = run_once()
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 250
    assert all(0.0 <= key < 1.0 for key in first.keys)


def test_native_flags_tuple_defaults_and_validation() -> None:
    """Shorter flags tuples match explicit defaults, and invalid names raise ValueError."""
    legacy_short = run_native_brkga((False, False), adaptive=True, seed=9)
    explicit_23 = run_native_brkga(
        (
            False,
            False,
            "current",
            "keep",
            False,
            "classic",
            0,
            False,
            "exhaustive",
            "dense",
            0.02,
            "reject",
            False,
            "strict",
            1,
            False,
            "legacy",
            "unit",
            False,
            False,
            False,
            "legacy",
            "",
            False,
            False,
            "fixed",
            0,
            True,
            False,
            "non_elite",
            "random",
        ),
        adaptive=True,
        seed=9,
    )
    assert legacy_short["cost"] == explicit_23["cost"]
    assert legacy_short["keys"] == explicit_23["keys"]

    with pytest.raises(ValueError, match="brkga_parent_selection"):
        run_native_brkga(
            (
                False,
                False,
                "current",
                "keep",
                False,
                "classic",
                0,
                False,
                "exhaustive",
                "dense",
                0.02,
                "reject",
                False,
                "strict",
                1,
                False,
                "legacy",
                "unit",
                False,
                False,
                False,
                "legacy",
                "",
                False,
                False,
                "fixed",
                0,
                True,
                False,
                "invalid",
                "random",
            )
        )

    with pytest.raises(ValueError, match="brkga_population_growth"):
        run_native_brkga(
            (
                False,
                False,
                "current",
                "keep",
                False,
                "classic",
                0,
                False,
                "exhaustive",
                "dense",
                0.02,
                "reject",
                False,
                "strict",
                1,
                False,
                "legacy",
                "unit",
                False,
                False,
                False,
                "legacy",
                "",
                False,
                False,
                "fixed",
                0,
                True,
                False,
                "non_elite",
                "invalid",
            )
        )


def test_config_and_portfolio_validation_rejects_unsupported_combinations(
    tmp_path: Path,
) -> None:
    """Invalid names, offline offspring growth, and non-BRKGA portfolios raise ValueError.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    base = tomllib.loads((default_params_dir() / "config.toml").read_text(encoding="utf-8"))
    assert base["run"]["brkga_parent_selection"] == "non_elite"
    assert base["run"]["brkga_population_growth"] == "random"

    for key, bad_value in [
        ("brkga_parent_selection", "random"),
        ("brkga_parent_selection", True),
        ("brkga_population_growth", "mixed"),
        ("brkga_population_growth", 1),
    ]:
        bad = {**base, "run": {**base["run"], key: bad_value}}
        with pytest.raises(ValueError, match=key):
            parse_run_config(bad)

    offline_offspring = {
        **base,
        "run": {**base["run"], "control": 0, "brkga_population_growth": "offspring"},
    }
    with pytest.raises(ValueError, match="brkga_population_growth.*adaptive"):
        parse_run_config(offline_offspring)

    mixed_params = write_params(tmp_path, "mixed_no_brkga", {"brkga_parent_selection": '"mixed"'})
    with pytest.raises(ValueError, match="BRKGA"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["ILS"],
            adaptation="fixed",
            params_dir=mixed_params,
            max_evaluations=20,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)

    offspring_params = write_params(
        tmp_path, "offspring_no_brkga", {"brkga_population_growth": '"offspring"'}
    )
    with pytest.raises(ValueError, match="adaptive BRKGA"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["ILS"],
            adaptation="adaptive",
            params_dir=offspring_params,
            max_evaluations=20,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
@pytest.mark.parametrize(
    ("key", "literal", "adaptation"),
    [
        ("brkga_parent_selection", '"mixed"', "fixed"),
        ("brkga_population_growth", '"offspring"', "adaptive"),
    ],
)
def test_non_rust_engines_reject_experimental_brkga_options(
    tmp_path: Path, engine: str, key: str, literal: str, adaptation: str
) -> None:
    """Python, C++ and auto engines refuse non-default BRKGA options before solving.

    Args:
        tmp_path (Path): Pytest temporary directory.
        engine (str): Non-Rust engine name.
        key (str): Experimental option name.
        literal (str): Non-default TOML literal.
        adaptation (str): `fixed` or `adaptive`.
    """
    params = write_params(tmp_path, f"{engine}_{key}", {key: literal})
    with pytest.raises(ValueError, match=f"{key}.*only.*rust"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["BRKGA"],
            adaptation=adaptation,
            params_dir=params,
            max_evaluations=20,
            random_state=1,
            engine=engine,
        ).solve(5.0)
