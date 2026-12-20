"""CI scope classifier for pull requests, pushes and scheduled runs.

Objective:
- Decide which continuous integration jobs must run for a change, from the paths it touches.

Technical approach:
- Changed paths come from `git diff --name-only <base> <head>`.
- Each path is matched against four regular expressions: documentation only, interpreter and
  dependency sensitive, minimum-version sensitive, and platform sensitive.
- The quality matrix is written as one JSON line so GitHub Actions can expand it with fromJSON.
- Unknown inputs and scheduled runs select the full scope, so a classification error never
  skips a check silently.

Flow (pseudocode):
1. Read the event name, base commit and head commit from the command line.
2. If the event is scheduled or the base commit is unknown, return the full scope.
3. Read the changed paths from git; on failure, return the full scope.
4. If every path is documentation, disable the Python jobs and return.
5. Otherwise enable Python jobs and set the interpreter, minimum and platform flags.
6. Build the quality matrix from the flags and write the outputs.

Important criteria:
- A path that matches no rule still enables the Python jobs, so unknown code is always tested.
- Platform-sensitive paths are process, worker, pool, native, thread, deadline, timing, clock,
  orchestration, packaging and CI definition files.
- Scheduled runs and the full scope include every Python version and every operating system.

Inputs/Outputs:
- Input: --event (str), --base (str), --head (str), and the git repository in the working
  directory.
- Output: lines `key=value` appended to GITHUB_OUTPUT, or printed to stdout when it is unset.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Final

DOCUMENTATION: Final[re.Pattern[str]] = re.compile(r"^docs/.*\.md$|^[^/]+\.md$")
INTERPRETER: Final[re.Pattern[str]] = re.compile(
    r"^(src/|engines/|pyproject\.toml$|uv\.lock$|Cargo\.(toml|lock)$|\.github/workflows/ci\.yml$)"
)
MINIMUM: Final[re.Pattern[str]] = re.compile(
    r"^(pyproject\.toml$|uv\.lock$|Cargo\.(toml|lock)$|engines/)"
)
PLATFORM: Final[re.Pattern[str]] = re.compile(
    r"process|worker|pool|native|thread|deadline|timing|clock|orchestration|^engines/|"
    r"^Cargo\.|pyproject\.toml$|uv\.lock$|tools/smoke_|tools/release|^\.github/"
)
FULL_EVENTS: Final[frozenset[str]] = frozenset({"schedule", "workflow_dispatch"})
NULL_SHA: Final[str] = "0" * 40
BASE_PYTHON: Final[str] = "3.12"
FULL_EXTRA_CELLS: Final[tuple[dict[str, object], ...]] = (
    {"os": "ubuntu-latest", "python-version": "3.13", "full": False},
    *(
        {"os": os_name, "python-version": version, "full": True}
        for os_name in ("windows-latest", "macos-latest")
        for version in ("3.13", "3.14")
    ),
)


@dataclass(frozen=True)
class Scope:
    """Which continuous integration jobs run for one event.

    Responsibilities:
    - Hold the five boolean decisions derived from the changed paths.
    - Expand those decisions into the quality matrix entries and string outputs.

    Attributes:
        python (bool): True when Python tests and lint jobs must run.
        interpreter (bool): True when the Ubuntu Python 3.14 cell must run.
        minimum (bool): True when the minimum NumPy and minimum Rust jobs must run.
        platform (bool): True when Windows and macOS must run the full test suite.
        full (bool): True for scheduled runs, which run every cell and the full suite everywhere.
    """

    python: bool
    interpreter: bool
    minimum: bool
    platform: bool
    full: bool

    def quality_matrix(self) -> list[dict[str, object]]:
        """Expand the flags into the entries of the quality job matrix.

        Returns:
            list[dict[str, object]]: One entry per cell with keys `os`, `python-version` and
            `full`. Empty when Python jobs are disabled.
        """
        if not self.python:
            return []
        windows_macos_full = self.platform or self.full
        cells: list[dict[str, object]] = [
            {"os": "ubuntu-latest", "python-version": BASE_PYTHON, "full": False},
            {"os": "windows-latest", "python-version": BASE_PYTHON, "full": windows_macos_full},
            {"os": "macos-latest", "python-version": BASE_PYTHON, "full": windows_macos_full},
        ]
        if self.interpreter or self.full:
            cells.append({"os": "ubuntu-latest", "python-version": "3.14", "full": False})
        if self.full:
            cells.extend(dict(cell) for cell in FULL_EXTRA_CELLS)
        return cells

    def outputs(self) -> dict[str, str]:
        """Convert the decisions into string outputs for GitHub Actions.

        Returns:
            dict[str, str]: Keys `python`, `interpreter`, `minimum`, `platform` and `full` with
            values `true` or `false`, plus `quality_matrix` holding the JSON matrix.
        """
        flags = {
            "python": self.python,
            "interpreter": self.interpreter,
            "minimum": self.minimum,
            "platform": self.platform,
            "full": self.full,
        }
        result = {key: str(value).lower() for key, value in flags.items()}
        result["quality_matrix"] = json.dumps(self.quality_matrix(), separators=(",", ":"))
        return result


def full_scope() -> Scope:
    """Build the scope that runs every Python job, cell and platform check.

    Returns:
        Scope: Scope with every flag enabled.
    """
    return Scope(python=True, interpreter=True, minimum=True, platform=True, full=True)


def classify(paths: list[str]) -> Scope:
    """Derive the scope from the list of paths changed by the event.

    Args:
        paths (list[str]): Repository-relative paths changed between base and head.

    Returns:
        Scope: Scope where `python` is False only when every path is documentation.
    """
    if not paths or all(DOCUMENTATION.search(path) for path in paths):
        return Scope(python=False, interpreter=False, minimum=False, platform=False, full=False)
    return Scope(
        python=True,
        interpreter=any(INTERPRETER.search(path) for path in paths),
        minimum=any(MINIMUM.search(path) for path in paths),
        platform=any(PLATFORM.search(path) for path in paths),
        full=False,
    )


def changed_paths(base: str, head: str) -> list[str]:
    """List the paths that differ between two commits using git.

    Args:
        base (str): Base commit identifier.
        head (str): Head commit identifier.

    Returns:
        list[str]: Changed paths, one per entry, without blank lines.

    Raises:
        subprocess.CalledProcessError: When git cannot compare the two commits.
    """
    completed = subprocess.run(
        ["git", "diff", "--name-only", base, head],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in completed.stdout.splitlines() if line.strip()]


def decide(event: str, base: str, head: str) -> Scope:
    """Choose the scope for one event, falling back to the full scope when unsure.

    Args:
        event (str): GitHub event name, for example `pull_request`, `push` or `schedule`.
        base (str): Base commit identifier, or the null identifier for a new branch.
        head (str): Head commit identifier.

    Returns:
        Scope: Full scope for scheduled runs, unknown base or a git failure; otherwise the scope
        derived from the changed paths.
    """
    if event in FULL_EVENTS or not base or base == NULL_SHA:
        return full_scope()
    try:
        paths = changed_paths(base, head)
    except subprocess.CalledProcessError as error:
        print(f"git diff failed, running the full scope: {error.stderr.strip()}", file=sys.stderr)
        return full_scope()
    return classify(paths)


def write_outputs(outputs: dict[str, str]) -> None:
    """Append the outputs to GITHUB_OUTPUT, or print them when that variable is not set.

    Args:
        outputs (dict[str, str]): Output names mapped to string values.

    Raises:
        OSError: When GITHUB_OUTPUT is set but the file cannot be written.
    """
    lines = [f"{key}={value}" for key, value in outputs.items()]
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    else:
        print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Parse the event arguments, decide the scope and write the outputs.

    Args:
        argv (list[str] | None): Command-line arguments, or None to read sys.argv.

    Returns:
        int: Zero on success.

    Raises:
        OSError: When the outputs cannot be written.
    """
    parser = argparse.ArgumentParser(description="Classify the CI scope for one event.")
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--head", required=True)
    arguments = parser.parse_args(argv)
    scope = decide(arguments.event, arguments.base, arguments.head)
    write_outputs(scope.outputs())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
