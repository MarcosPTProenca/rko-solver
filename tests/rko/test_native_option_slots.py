"""Contract tests for the positional slots of the native run flags.

Objective:
- Verify that the Python writer places every option at the position the Rust reader reads, and
  that all compatible options set together are accepted by one Rust portfolio.

Technical approach:
- Read `slots.json`, the one table of positions, values and Rust fields, and compare it with
  `NativeRunner._run_flags` for one changed option at a time and for all options at once.
- Decode tuples with the private `_native._parsed_flags_debug` hook, which runs the reader of
  `_native.run`, and compare the leaves of the resulting `Config`.
- Run a portfolio holding every algorithm an option requires with all options enabled.

Flow (pseudocode):
1. Check the default tuple against the table defaults.
2. Change one `RunConfig` field and expect exactly its position to change.
3. Change one position at a time and expect only its Rust field to change.
4. Decode every tuple length and expect omitted positions to keep their defaults.
5. Run the combined portfolio once per exclusive schedule and check observable effects.

Important criteria:
- Restart cycles exclude Q-table export and pool credit, and the two schedules exclude each
  other, so two runs are needed.
- Positions are changed one at a time because two swapped booleans look alike when both are
  true; the interval bounds also need the gating switch the reader requires.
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
from rko_solver import _native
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


def decoded(flags: list[object] | None) -> dict[str, str]:
    """Decode a flags tuple in Rust and flatten the resulting `Config` into its leaves.

    Args:
        flags (list[object] | None): Tuple elements in position order, or None for defaults.

    Returns:
        dict[str, str]: Dotted field path to leaf `Debug` text.

    Raises:
        ValueError: If the reader rejects a value or a combination.
    """
    text = _native._parsed_flags_debug(None if flags is None else tuple(flags))
    leaves: dict[str, str] = {}
    path: list[str] = []
    counts: list[int] = [0]
    for line in text.splitlines()[1:-1]:
        entry = line.strip().rstrip(",")
        if entry in {"}", ")", "]"}:
            path.pop()
            counts.pop()
            continue
        head, separator, value = entry.partition(": ")
        if not separator:
            head, value = str(counts[-1]), entry
        counts[-1] += 1
        if value.endswith(("{", "(", "[")):
            path.append(head.rstrip(" {([") if separator else head)
            counts.append(0)
        else:
            leaves[".".join([*path, head])] = value
    return leaves


def changes(before: dict[str, str], after: dict[str, str]) -> dict[str, str | None]:
    """List the leaves that differ between two decoded configurations.

    Args:
        before (dict[str, str]): Reference leaves.
        after (dict[str, str]): Changed leaves.

    Returns:
        dict[str, str | None]: New value per differing path; None for a removed path.
    """
    return {
        path: after.get(path)
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }


def position_changes(position: int) -> dict[str, str | None]:
    """Decode the defaults with one position, and the switches it needs, set to non-default.

    Args:
        position (int): Zero-based slot.

    Returns:
        dict[str, str | None]: Leaves changed by that position alone.
    """
    values = [row["default"] for row in SLOTS]
    row = SLOTS[position]
    for needed in SLOTS:
        if needed["name"] in row["needs"]:
            values[int(str(needed["slot"]))] = needed["option"]
    before = decoded(values)
    values[position] = row["option"]
    return changes(before, decoded(values))


def test_table_rows_follow_tuple_order() -> None:
    """Rows are numbered by position and name distinct options and Rust fields."""
    assert [row["slot"] for row in SLOTS] == list(range(len(SLOTS)))
    assert len({row["name"] for row in SLOTS}) == len(SLOTS)
    assert len({row["field"] for row in SLOTS}) == len(SLOTS)


@pytest.mark.parametrize("row", SLOTS, ids=lambda row: str(row["name"]))
def test_each_position_reaches_only_its_rust_field(row: dict[str, object]) -> None:
    """One non-default position changes its own `Config` field and no other.

    Args:
        row (dict[str, object]): Table row of the position.
    """
    changed = position_changes(int(str(row["slot"])))
    field = str(row["field"])
    assert changed
    assert all(path == field or path.startswith(f"{field}.") for path in changed), changed
    assert {path: changed.get(path) for path in row["reaches"]} == row["reaches"]


def test_every_tuple_length_keeps_defaults_for_omitted_positions() -> None:
    """Every prefix decodes its own positions and keeps the defaults for the others."""
    defaults = [row["default"] for row in SLOTS]
    options = [row["option"] for row in SLOTS]
    base = decoded(None)
    expected = dict(base)
    for length in range(1, len(SLOTS) + 1):
        for path, value in position_changes(length - 1).items():
            if value is None:
                expected.pop(path, None)
            else:
                expected[path] = value
        if length >= 2:
            assert decoded(defaults[:length]) == base, length
            assert decoded(options[:length]) == expected, length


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
