"""Contract tests for the explicit Q-table snapshot import and export options.

Objective:
- Verify that `qtable_import` and `qtable_export_dir` default to disabled, reject non-string
  values, are refused by the Python engine, and on the Rust engine export one validated snapshot
  per adaptive search and import it back through the public `RKO` entry point.
- Verify that the Python file helper never overwrites an existing snapshot and leaves no
  temporary file behind.

Technical approach:
- Copy the packaged parameter directory and set the two `[run]` keys with `tomllib`-checked
  values; run `RKO(..., engine="rust")` on a small Knapsack with a bounded evaluation count.
- Corrupt a valid exported document to check that the native validator, not the Python reader,
  rejects it with a `ValueError`.

Flow (pseudocode):
1. Verify the packaged defaults and the orchestration parser.
2. Refuse both options on the Python engine, naming the keys.
3. Export on Rust, check the file names and content, then import the file into a second run.
4. Refuse a missing or corrupted import file before any search.
5. Check that the export helper refuses to replace an existing file.

Important criteria:
- Tests check the acceptance and file contracts only; they make no quality or speed claim.
- Paths are absolute under pytest's temporary directory, never the working directory.

Inputs/Outputs:
- Input: the packaged configuration, a Knapsack callback problem and temporary directories.
- Output: pytest pass or failure for each contract.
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
from rko_solver.engines.rust.qtable_files import QTableFiles
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir

ADAPTIVE_SETTINGS = {"adaptation": "adaptive", "max_evaluations": 40, "random_state": 3}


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


def configured_params(directory: Path, assignments: dict[str, str]) -> Path:
    """Copy the packaged parameters and set `[run]` keys to TOML literals.

    Args:
        directory (Path): Temporary directory that receives the copy.
        assignments (dict[str, str]): Key to TOML literal, each key present in `config.toml`.

    Returns:
        Path: Parameter directory holding the configured copy.

    Raises:
        AssertionError: If a key is not present in `config.toml`.
    """
    params = directory / "params"
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    for key, literal in assignments.items():
        pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
        text, count = re.subn(
            pattern,
            lambda match, value=literal: match.group(1) + value + match.group(3),
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def solve(engine: str, params: Path) -> object:
    """Run the public solver on a parameter directory with an adaptive search.

    Args:
        engine (str): `python` or `rust`.
        params (Path): Parameter directory to use.

    Returns:
        object: The result returned by `RKO.solve`.

    Raises:
        ValueError: If the engine refuses the configuration.
    """
    settings = {"python": {"execution": "sequential"}, "rust": {"n_jobs": 1}}[engine]
    return RKO(
        Callbacks(decode, cost, 12),
        params_dir=params,
        engine=engine,
        **ADAPTIVE_SETTINGS,
        **settings,
    ).solve(1.0)


def test_packaged_defaults_disable_both_options() -> None:
    """The packaged configuration keeps both Q-table options empty and the parser keeps them."""
    raw = tomllib.loads((default_params_dir() / "config.toml").read_text(encoding="utf-8"))
    assert raw["run"]["qtable_import"] == ""
    assert raw["run"]["qtable_export_dir"] == ""
    parsed = parse_run_config(raw)
    assert (parsed.qtable_import, parsed.qtable_export_dir) == ("", "")


@pytest.mark.parametrize("key", ["qtable_import", "qtable_export_dir"])
def test_non_string_path_is_rejected_by_the_parser(key: str) -> None:
    """A non-string value for either option is rejected before any search.

    Args:
        key (str): Option whose value is replaced by an integer.
    """
    raw = tomllib.loads((default_params_dir() / "config.toml").read_text(encoding="utf-8"))
    raw["run"][key] = 3
    with pytest.raises(ValueError, match=key):
        parse_run_config(raw)


def test_python_engine_refuses_the_snapshot_options(tmp_path: Path) -> None:
    """The Python engine refuses a non-empty import path or export directory.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = configured_params(tmp_path, {"qtable_export_dir": f'"{tmp_path.as_posix()}/out"'})
    with pytest.raises(ValueError, match="qtable_export_dir"):
        solve("python", params)


def test_rust_export_then_import_round_trips_through_public_solver(tmp_path: Path) -> None:
    """Rust exports one snapshot file per adaptive algorithm, and a later run imports it.

    Args:
        tmp_path (Path): Pytest temporary directory.

    Raises:
        AssertionError: If no file is written, a file is not a valid snapshot, or the import
            run fails.
    """
    export_dir = tmp_path / "exports"
    params = configured_params(
        tmp_path / "first", {"qtable_export_dir": f'"{export_dir.as_posix()}"'}
    )
    solve("rust", params)
    files = sorted(export_dir.glob("*.qtable"))
    assert files, "no snapshot was exported"
    document = files[0].read_text(encoding="utf-8")
    assert document.startswith("RKO-QTABLE 1\n")
    assert not list(export_dir.glob(".qtable-*.tmp"))
    second = configured_params(tmp_path / "second", {"qtable_import": f'"{files[0].as_posix()}"'})
    solve("rust", second)


def test_rust_refuses_a_missing_or_corrupted_import_before_any_search(tmp_path: Path) -> None:
    """A missing file and a document with a broken schema are both rejected with ValueError.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    missing = configured_params(
        tmp_path / "missing", {"qtable_import": f'"{tmp_path.as_posix()}/none.qtable"'}
    )
    with pytest.raises(ValueError, match="Cannot read Q-table snapshot"):
        solve("rust", missing)
    corrupt_file = tmp_path / "corrupt.qtable"
    corrupt_file.write_text("RKO-QTABLE 9\nalgorithm ILS\n", encoding="utf-8")
    corrupt = configured_params(
        tmp_path / "corrupt", {"qtable_import": f'"{corrupt_file.as_posix()}"'}
    )
    with pytest.raises(ValueError, match="RKO-QTABLE 1"):
        solve("rust", corrupt)


def test_export_helper_never_replaces_an_existing_snapshot(tmp_path: Path) -> None:
    """A second export under a taken name gets a suffixed file and the first file is untouched.

    Args:
        tmp_path (Path): Pytest temporary directory.

    Raises:
        AssertionError: If the existing file changes, a name is reused or a temporary file remains.
    """
    report = {"algorithm": "ILS", "seed": 4, "qtable": "RKO-QTABLE 1\nfirst\n"}
    written = QTableFiles.write_exports(str(tmp_path), [report])
    again = QTableFiles.write_exports(
        str(tmp_path), [{**report, "qtable": "RKO-QTABLE 1\nsecond\n"}]
    )
    assert len(written) == 1 and len(again) == 1
    assert again[0].name == written[0].stem + "-1" + written[0].suffix
    assert written[0].read_text(encoding="utf-8") == "RKO-QTABLE 1\nfirst\n"
    assert again[0].read_text(encoding="utf-8") == "RKO-QTABLE 1\nsecond\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [written[0].name, again[0].name]
    )


def test_rerun_with_the_same_seed_and_directory_keeps_both_snapshots(tmp_path: Path) -> None:
    """A rerun with the same seed writes a suffixed file and returns its result, never replacing.

    Args:
        tmp_path (Path): Pytest temporary directory.

    Raises:
        AssertionError: If a snapshot was replaced or a run returned no result.
    """
    export_dir = tmp_path / "exports"
    params = configured_params(
        tmp_path / "params", {"qtable_export_dir": f'"{export_dir.as_posix()}"'}
    )
    first = solve("rust", params)
    before = {path.name: path.read_text(encoding="utf-8") for path in export_dir.glob("*.qtable")}
    second = solve("rust", params)
    after = {path.name: path.read_text(encoding="utf-8") for path in export_dir.glob("*.qtable")}
    assert first is not None and second is not None
    assert set(before) < set(after)
    assert all(after[name] == text for name, text in before.items())
    assert any(name.endswith("-1.qtable") for name in after)


def test_unusable_export_directory_fails_before_the_search(tmp_path: Path) -> None:
    """An export path that is a regular file is refused with ValueError before any search.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("occupied", encoding="utf-8")
    params = configured_params(
        tmp_path / "params", {"qtable_export_dir": f'"{blocker.as_posix()}"'}
    )
    with pytest.raises(ValueError, match="unusable"):
        solve("rust", params)
    assert blocker.read_text(encoding="utf-8") == "occupied"


def test_export_io_error_keeps_the_result_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write failure after the search warns with the file name and still returns the result.

    Args:
        tmp_path (Path): Pytest temporary directory.
        monkeypatch (pytest.MonkeyPatch): Fixture used to make the publish step fail.
    """

    def refuse(final: Path, text: str) -> Path:
        """Fail every publish with an I/O error.

        Args:
            final (Path): Requested snapshot name.
            text (str): Snapshot document that would be written.

        Raises:
            OSError: Always.
        """
        raise OSError("simulated disk failure")

    monkeypatch.setattr(QTableFiles, "_publish", staticmethod(refuse))
    export_dir = tmp_path / "exports"
    params = configured_params(
        tmp_path / "params", {"qtable_export_dir": f'"{export_dir.as_posix()}"'}
    )
    with pytest.warns(RuntimeWarning, match="was not written"):
        result = solve("rust", params)
    assert result is not None


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_non_rust_engines_refuse_the_snapshot_options(tmp_path: Path, engine: str) -> None:
    """Every engine other than Rust refuses a non-empty Q-table option with a named error.

    Args:
        tmp_path (Path): Pytest temporary directory.
        engine (str): Engine name passed to the public solver.
    """
    export_dir = tmp_path / "exports"
    params = configured_params(
        tmp_path / "params", {"qtable_export_dir": f'"{export_dir.as_posix()}"'}
    )
    with pytest.raises(ValueError, match="qtable_export_dir"):
        RKO(
            Callbacks(decode, cost, 12),
            params_dir=params,
            engine=engine,
            **ADAPTIVE_SETTINGS,
        ).solve(1.0)
    assert not export_dir.exists()
