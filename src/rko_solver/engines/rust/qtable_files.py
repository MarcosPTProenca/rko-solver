"""Explicit Q-table snapshot files for the Rust engine's warm-start option.

Objective:
- Read a snapshot file for import, check the export directory before a search starts, and write
  each adaptive search's exported snapshot to its own file without overwriting an existing file
  and without discarding a finished result.

Technical approach:
- The snapshot is the text document produced and validated by the Rust engine (schema
  `RKO-QTABLE 1`); this module never interprets it and never uses pickle or another executable
  format.
- Before the run, `prepare` creates the directory and proves it is writable with a probe file, so
  an unusable directory fails before any search starts.
- Each export is written to a temporary file in the target directory, flushed and synced, and
  then published with a hard link to a name that does not yet exist. File names combine the
  algorithm, the seed and the search position; when that name is taken (for example a rerun with
  the same seed and directory) the next free suffix `-1`, `-2`, ... is used. No file is replaced.
- Export runs after the search has finished. An I/O failure at that point is reported with a
  `RuntimeWarning` naming the file and the error; the solve result is still returned.

Flow (pseudocode):
1. Import: read the snapshot file as UTF-8 text, failing clearly when it is missing.
2. Prepare: create the export directory and probe that a file can be created in it.
3. Export: for each report carrying a snapshot, claim the first free name and publish the text.
4. On an I/O error, warn with the file name and continue; remove temporary files in every case.

Important criteria:
- Nothing is overwritten; a taken name is skipped, never replaced.
- An unusable directory raises `ValueError` before the search; an export error never raises.
- Temporary files never remain after success or failure.

Inputs/Outputs:
- Input: a snapshot path, or a directory and the per-search report mappings of the native run.
- Output: the snapshot text, or the list of written paths.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

SNAPSHOT_SUFFIX = ".qtable"
SNAPSHOT_MODE = 0o644
MAX_NAME_SUFFIX = 999


class QTableFiles:
    """Read Q-table snapshot files and write exported snapshots without overwriting.

    Responsibilities:
    - Load the import text and report a missing or unreadable file as a configuration error.
    - Verify the export directory before a search and publish each exported snapshot under a
      free name, reporting export failures without discarding the solve result.
    """

    @staticmethod
    def read(path: str) -> str:
        """Read a snapshot file for import.

        Args:
            path (str): Path of the snapshot document.

        Returns:
            str: The document text, to be validated by the native engine.

        Raises:
            ValueError: If the file does not exist or cannot be read as UTF-8 text.
        """
        target = Path(path)
        try:
            return target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"Cannot read Q-table snapshot '{path}': {exc}") from exc

    @staticmethod
    def prepare(directory: str) -> None:
        """Create the export directory and prove a file can be written in it.

        Args:
            directory (str): Directory that will receive the snapshot files.

        Raises:
            ValueError: If the path is not a directory, cannot be created, or is not writable.
        """
        target = Path(directory)
        try:
            target.mkdir(parents=True, exist_ok=True)
            descriptor, probe = tempfile.mkstemp(dir=target, prefix=".qtable-probe-")
        except OSError as exc:
            raise ValueError(f"Q-table export directory '{directory}' is unusable: {exc}") from exc
        os.close(descriptor)
        os.unlink(probe)

    @staticmethod
    def write_exports(directory: str, reports: list[dict[str, Any]]) -> list[Path]:
        """Write every exported snapshot found in the native reports.

        Args:
            directory (str): Directory that receives the snapshot files; prepared beforehand.
            reports (list[dict[str, Any]]): Per-search native reports in submission order; a
                report carries a `qtable` text only for adaptive searches with export enabled.

        Returns:
            list[Path]: Final paths of the files written, in report order. A file that could not
                be written is reported with a `RuntimeWarning` and omitted from the list.
        """
        target_directory = Path(directory)
        written: list[Path] = []
        for position, report in enumerate(reports):
            text = report.get("qtable")
            if not isinstance(text, str):
                continue
            base = f"{report['algorithm']}-seed{report['seed']}-search{position}"
            try:
                written.append(QTableFiles._publish_free_name(target_directory, base, text))
            except OSError as exc:
                warnings.warn(
                    f"Q-table snapshot for search {position} was not written: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return written

    @staticmethod
    def _publish_free_name(directory: Path, base: str, text: str) -> Path:
        """Publish text under the first free name derived from `base`.

        Args:
            directory (Path): Existing directory that receives the file.
            base (str): File name without suffix or collision counter.
            text (str): Snapshot document to store.

        Returns:
            Path: The published file name.

        Raises:
            OSError: If no free name is found within the suffix limit, or a write fails.
        """
        for counter in range(MAX_NAME_SUFFIX + 1):
            suffix = "" if counter == 0 else f"-{counter}"
            final = directory / f"{base}{suffix}{SNAPSHOT_SUFFIX}"
            try:
                return QTableFiles._publish(final, text)
            except FileExistsError:
                continue
        raise OSError(f"no free snapshot name for {base} within {MAX_NAME_SUFFIX} suffixes")

    @staticmethod
    def _publish(final: Path, text: str) -> Path:
        """Write text to a new file name in one step, failing instead of overwriting.

        Args:
            final (Path): Name the snapshot must not already have.
            text (str): Snapshot document to store.

        Returns:
            Path: The published file name.

        Raises:
            FileExistsError: If `final` already exists.
            OSError: If the temporary file cannot be written or published.
        """
        descriptor, temporary = tempfile.mkstemp(dir=final.parent, prefix=".qtable-", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, SNAPSHOT_MODE)
            os.link(temporary, final)
        finally:
            os.unlink(temporary)
        return final
