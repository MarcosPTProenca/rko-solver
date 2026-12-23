"""Validation of the explicit Q-table warm-start settings of ``[run]``.

Objective:
- Validate the two opt-in path settings that import a Q-table snapshot and export the final
  Q-tables of a run, keeping the defaults (no import, no export) when they are absent.

Technical approach:
- `qtable_import` names one snapshot file read before the run; `qtable_export_dir` names a
  directory that receives one snapshot file per adaptive search.
- Both values are plain strings; an empty string disables the option. Paths are resolved against
  the working directory when used, never against the packaged parameters.
- File contents are not parsed here: the Rust engine validates schema, grid and values, so a
  single validator owns the format.

Flow (pseudocode):
1. Read `run.qtable_import` and `run.qtable_export_dir`, defaulting to empty strings.
2. Reject any non-string value with a configuration error.
3. Return the validated strings.

Important criteria:
- Absent keys keep the legacy behaviour exactly: no file is read or written.
- Support is restricted to the Rust engine; that check belongs to the engine preparation.

Inputs/Outputs:
- Input: the parsed `[run]` table as a mapping.
- Output: validated path strings, empty when the option is disabled.
"""

from __future__ import annotations

from typing import Final


class QTableOptions:
    """Validate the Q-table import and export path settings.

    Responsibilities:
    - Default both settings to disabled and reject values that are not strings.

    Attributes:
        IMPORT_KEY (str): TOML key naming the snapshot file to import.
        EXPORT_KEY (str): TOML key naming the directory that receives exported snapshots.
    """

    IMPORT_KEY: Final[str] = "qtable_import"
    EXPORT_KEY: Final[str] = "qtable_export_dir"
    KEYS: Final[frozenset[str]] = frozenset({IMPORT_KEY, EXPORT_KEY})

    @staticmethod
    def settings(run_section: dict[str, object]) -> dict[str, str]:
        """Return both validated Q-table settings as `RunConfig` keyword arguments.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.

        Returns:
            dict[str, str]: Mapping of `qtable_import` and `qtable_export_dir` to their paths,
                each empty when disabled.

        Raises:
            ValueError: If either setting is present but is not a string.
        """
        return {
            QTableOptions.IMPORT_KEY: QTableOptions.path(run_section, QTableOptions.IMPORT_KEY),
            QTableOptions.EXPORT_KEY: QTableOptions.path(run_section, QTableOptions.EXPORT_KEY),
        }

    @staticmethod
    def path(run_section: dict[str, object], key: str) -> str:
        """Return a validated optional path setting.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.
            key (str): Setting name to read.

        Returns:
            str: The configured path, or an empty string when the setting is absent or disabled.

        Raises:
            ValueError: If the setting is present but is not a string.
        """
        value = run_section.get(key, "")
        if isinstance(value, str):
            return value
        raise ValueError(f"'run.{key}' must be a string path.")
