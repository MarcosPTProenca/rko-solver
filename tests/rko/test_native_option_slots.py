"""Contract tests for the positional slots of the native run flags.

Objective:
- Verify that the Python writer places every option at the position the Rust reader reads, and
  that all compatible options set together are accepted by one Rust portfolio.

Technical approach:
- Read `slots.json`, the table the Rust reader tests also read, and compare it with
  `NativeRunner._run_flags` for one changed option at a time and for all options at once.
- Run a portfolio holding every algorithm an option requires with all options enabled.

Flow (pseudocode):
1. Check the default tuple against the table defaults.
2. Change one `RunConfig` field and expect exactly its position to change.
3. Run the combined portfolio once per exclusive schedule and check observable effects.

Important criteria:
- Restart cycles exclude Q-table export and pool credit, and the two schedules exclude each
  other, so two runs are needed.
- Position 3 has no `RunConfig` field; the writer always sends `keep`.
- Positions appended after the table are ignored here until they are added to it.
- Tests verify transport only; no quality or speed claim is made.

Inputs/Outputs:
- Input: the shared table, run configurations and a fixed-budget toy problem.
- Output: assertions over flag tuples, run results and exported files.
"""

from __future__ import annotations

import dataclasses
import json
import pytest
from pathlib import Path
from rko_solver.engines.rust.runner import NativeRunner
from rko_solver.orchestration.types import PoolInitializationMetadata
from rko_solver.orchestration.types import RunConfig
from rko_solver.orchestration.types import SearchMetadata

TABLE = Path(__file__).parents[2] / "engines/rust/rko-py/src/flags/slots.json"
SLOTS: list[dict[str, object]] = json.loads(TABLE.read_text(encoding="utf-8"))
WRITER_CONSTANT = "prefill_collision"
QTABLE_SLOT = 22
PORTFOLIO = (
    "GA",
    "BRKGA",
    "BRKGA_CS",
    "PSO",
    "SA",
    "GRASP",
    "ILS",
    "VNS",
    "IPR",
    "DE",
)


def build_config(tmp_path: Path, names: list[str], **settings: object) -> RunConfig:
    """Build a run configuration holding the non-default table value of each named option.

    Args:
        tmp_path (Path): Directory for the snapshot file and the export directory.
        names (list[str]): Options to set to their non-default values.
        settings (object): Other `RunConfig` fields.

    Returns:
        RunConfig: Configuration with the requested options.
    """
    values = {str(row["name"]): row["option"] for row in SLOTS}
    changed = {name: values[name] for name in names}
    if "qtable_import" in changed:
        snapshot = tmp_path / "import.qtable"
        snapshot.write_text(str(changed["qtable_import"]), encoding="utf-8")
        changed["qtable_import"] = str(snapshot)
    if "qtable_export_dir" in changed:
        changed["qtable_export_dir"] = str(tmp_path / "exports")
    defaults = {"control": 1, "pool_size": 8, "active_metaheuristics": ("ILS",)}
    return RunConfig(**{**defaults, **settings, **changed})


def written(config: RunConfig) -> tuple[object, ...]:
    """Return the flags tuple the writer builds for a configuration.

    Args:
        config (RunConfig): Run configuration.

    Returns:
        tuple[object, ...]: The positions covered by the table.
    """
    return NativeRunner(config, 8, None, None)._run_flags()[: len(SLOTS)]


def exported_snapshot(directory: Path) -> str:
    """Run adaptive ILS once and return the path of the Q-table it exports.

    The table document is enough for parsing, while a run also needs the packaged state grid.

    Args:
        directory (Path): Directory receiving the export.

    Returns:
        str: Path of the exported snapshot.
    """
    config = RunConfig(
        control=1,
        pool_size=8,
        active_metaheuristics=("ILS",),
        qtable_export_dir=str(directory),
    )
    NativeRunner(config, 8, None, None).run(
        (lambda keys: keys, lambda keys: float(sum(keys))),
        20.0,
        7,
        1,
        0,
        None,
        max_evaluations=50,
    )
    return str(next(directory.glob("*.qtable")))


def test_writer_defaults_match_the_table(tmp_path: Path) -> None:
    """A default configuration writes the table default at every position.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    assert written(build_config(tmp_path, [])) == tuple(row["default"] for row in SLOTS)


@pytest.mark.parametrize(
    "row",
    [row for row in SLOTS if row["name"] != WRITER_CONSTANT],
    ids=lambda row: str(row["name"]),
)
def test_each_option_is_written_only_at_its_position(
    tmp_path: Path, row: dict[str, object]
) -> None:
    """Changing one option changes exactly its own position to the expected value.

    Args:
        tmp_path (Path): Pytest temporary directory.
        row (dict[str, object]): Table row of the option.
    """
    expected = [item["default"] for item in SLOTS]
    expected[int(str(row["slot"]))] = row["option"]
    actual = written(build_config(tmp_path, [str(row["name"])]))
    assert actual == tuple(expected)
    assert [type(value) for value in actual] == [type(value) for value in expected]


@pytest.mark.parametrize(
    "excluded",
    [
        {"improvement_schedule", "restart_fraction"},
        {"progress_schedule", "qtable_export_dir", "pool_credit"},
    ],
    ids=["export_and_credit", "restart_cycles"],
)
def test_all_compatible_options_run_together_on_rust(tmp_path: Path, excluded: set[str]) -> None:
    """All mutually compatible options run in one portfolio; both runs cover every option.

    Args:
        tmp_path (Path): Pytest temporary directory.
        excluded (set[str]): Options left at their defaults because the engine refuses the mix.
    """
    skipped = excluded | {WRITER_CONSTANT}
    names = [str(row["name"]) for row in SLOTS if row["name"] not in skipped]
    config = dataclasses.replace(
        build_config(tmp_path, names, active_metaheuristics=PORTFOLIO),
        qtable_import=exported_snapshot(tmp_path / "seed"),
    )
    searches: list[SearchMetadata] = []
    initialization: list[PoolInitializationMetadata] = []
    runner = NativeRunner(config, 8, None, None)
    runner.run(
        (lambda keys: keys, lambda keys: float(sum(keys))),
        20.0,
        7,
        1,
        0,
        searches,
        initialization,
        max_evaluations=200,
    )
    expected = [row["default"] if row["name"] in skipped else row["option"] for row in SLOTS]
    expected[QTABLE_SLOT] = Path(config.qtable_import).read_text(encoding="utf-8")
    assert written(config) == tuple(expected)
    assert len(searches) == len(PORTFOLIO)
    assert initialization[0].n_evaluations == 8
    assert (runner.pool_credit is None) == ("pool_credit" in excluded)
    assert bool(list((tmp_path / "exports").glob("*.qtable"))) != ("qtable_export_dir" in excluded)
