"""Tests for the CI scope classifier in tools/ci_scope.py.

Objective:
- Prove that each changed-path category selects the intended continuous integration jobs and
  that unknown situations fall back to the full scope.

Technical approach:
- Pure-function tests call classify, decide and Scope.quality_matrix directly.
- A temporary git repository exercises changed_paths and decide end to end.

Flow (pseudocode):
1. Check documentation-only and empty change lists disable Python jobs.
2. Check each sensitivity category enables its flag and no other.
3. Check scheduled, unknown-base and git-failure inputs select the full scope.
4. Check the quality matrix contents for each scope.

Important criteria:
- Documentation-only changes must not enable any Python job.
- Any path that matches no rule must still enable the Python jobs.

Inputs/Outputs:
- Input: lists of paths, event names and a temporary git repository.
- Output: pytest assertions.
"""

import pytest
import subprocess
from collections.abc import Callable
from pathlib import Path
from tools.ci_scope import Scope
from tools.ci_scope import classify
from tools.ci_scope import decide
from tools.ci_scope import full_scope

PLATFORM_PATHS = [
    "src/rko_solver/orchestration/processes.py",
    "tests/rko/test_process_execution.py",
    "src/rko_solver/pool/worker.py",
    "engines/rust/rko-core/src/native.rs",
    "tools/smoke_installed.py",
    ".github/workflows/ci.yml",
]
MINIMUM_PATHS = [
    "pyproject.toml",
    "uv.lock",
    "Cargo.lock",
    "engines/rust/rko-core/src/lib.rs",
]


def _git(cwd: Path) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return a helper that runs git inside the given directory.

    Args:
        cwd (Path): Directory where every git command runs.

    Returns:
        Callable[..., subprocess.CompletedProcess[str]]: Function that runs git with the given
        arguments and raises on failure.
    """

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        """Run one git command in the captured directory.

        Args:
            *args (str): Arguments passed after the `git` executable.

        Returns:
            subprocess.CompletedProcess[str]: Completed process with captured text output.
        """
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)

    return run


def test_documentation_only_disables_python_jobs() -> None:
    """Documentation-only changes produce no Python jobs."""
    scope = classify(["docs/usage.md", "README.md"])
    assert scope.python is False
    assert scope.quality_matrix() == []


@pytest.mark.parametrize(
    "path",
    [
        "src/rko_solver/service/templates/README.md",
        "benchmarks/README.md",
        ".github/pull_request_template.md",
    ],
)
def test_nested_markdown_outside_docs_still_enables_python_jobs(path: str) -> None:
    """Markdown shipped in the package or read by tests is not documentation-only."""
    assert classify([path]).python is True


@pytest.mark.parametrize("path", ["docs/references/papers/paper.pdf", "docs/data/table.csv"])
def test_non_markdown_files_under_docs_still_enable_python_jobs(path: str) -> None:
    """Non-Markdown files under docs/ are read by tests, so they are not documentation-only."""
    assert classify([path]).python is True


def test_empty_change_list_disables_python_jobs() -> None:
    """An empty change list produces no Python jobs."""
    assert classify([]).python is False


def test_plain_source_change_adds_interpreter_cell_without_platform_suite() -> None:
    """A source change adds the Ubuntu 3.14 cell but not the Windows suite."""
    scope = classify(["src/rko_solver/metaheuristics/ils.py"])
    assert scope.python is True
    assert scope.interpreter is True
    assert scope.platform is False
    assert scope.minimum is False
    assert [(cell["os"], cell["python-version"]) for cell in scope.quality_matrix()] == [
        ("ubuntu-latest", "3.12"),
        ("windows-latest", "3.12"),
        ("ubuntu-latest", "3.14"),
    ]
    assert all(cell["full"] is False for cell in scope.quality_matrix())


def test_test_only_change_skips_interpreter_cell() -> None:
    """A test-only change keeps the matrix to the base Python version."""
    scope = classify(["tests/metaheuristics/test_ils.py"])
    assert scope.python is True
    assert scope.interpreter is False
    assert scope.minimum is False


@pytest.mark.parametrize("path", PLATFORM_PATHS)
def test_platform_sensitive_paths_enable_full_windows(path: str) -> None:
    """Each platform-sensitive path runs the full suite on Windows."""
    scope = classify([path])
    assert scope.platform is True
    non_linux = [cell for cell in scope.quality_matrix() if cell["os"] != "ubuntu-latest"]
    assert non_linux
    assert all(cell["full"] is True for cell in non_linux)


@pytest.mark.parametrize("path", MINIMUM_PATHS)
def test_dependency_and_engine_paths_enable_minimum_jobs(path: str) -> None:
    """Dependency and engine paths enable the minimum-version jobs."""
    scope = classify([path])
    assert scope.minimum is True
    assert scope.interpreter is True


def test_unknown_path_still_enables_python_jobs() -> None:
    """A path that matches no rule still enables the Python jobs."""
    scope = classify(["notes/unknown.txt"])
    assert scope.python is True
    assert scope.platform is False


def test_scheduled_run_selects_every_python_version_and_platform() -> None:
    """A scheduled run selects every Python version on every operating system."""
    matrix = decide("schedule", "abc", "def").quality_matrix()
    assert {(cell["os"], cell["python-version"]) for cell in matrix} == {
        ("ubuntu-latest", "3.12"),
        ("ubuntu-latest", "3.13"),
        ("ubuntu-latest", "3.14"),
        ("windows-latest", "3.12"),
        ("windows-latest", "3.13"),
        ("windows-latest", "3.14"),
    }
    assert all(cell["full"] is True for cell in matrix if cell["os"] != "ubuntu-latest")


@pytest.mark.parametrize("event", ["pull_request", "push", "schedule", "workflow_dispatch"])
def test_no_event_schedules_a_hosted_macos_cell(event: str) -> None:
    """No event, path set or scope schedules a hosted macOS runner in the quality matrix.

    Args:
        event (str): GitHub event name whose scope is classified.
    """
    scopes = [full_scope(), decide(event, "abc", "def"), classify(["pyproject.toml"])]
    for scope in scopes:
        assert all("macos" not in str(cell["os"]) for cell in scope.quality_matrix())


def test_unknown_base_selects_full_scope() -> None:
    """An empty or null base commit selects the full scope."""
    assert decide("pull_request", "", "def") == full_scope()
    assert decide("push", "0" * 40, "def") == full_scope()


def test_full_scope_outputs_are_lowercase_strings() -> None:
    """The full scope writes `true` values as lowercase strings."""
    outputs = full_scope().outputs()
    assert outputs["python"] == "true"
    assert outputs["full"] == "true"


def test_scope_without_python_has_empty_matrix_json() -> None:
    """A scope without Python jobs writes an empty JSON matrix."""
    scope = Scope(python=False, interpreter=False, minimum=False, platform=False, full=False)
    assert scope.outputs()["quality_matrix"] == "[]"


def test_git_failure_falls_back_to_full_scope() -> None:
    """A git comparison that fails selects the full scope."""
    assert decide("pull_request", "a" * 40, "b" * 40) == full_scope()


def test_changed_paths_are_read_from_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changed paths between two real commits drive the scope decision."""
    monkeypatch.chdir(tmp_path)
    run = _git(tmp_path)
    run("init", "-q")
    run("config", "user.email", "ci@example.invalid")
    run("config", "user.name", "ci")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("a\n", encoding="utf-8")
    run("add", ".")
    run("commit", "-q", "-m", "base")
    base = run("rev-parse", "HEAD").stdout.strip()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "b.py").write_text("b = 1\n", encoding="utf-8")
    run("add", ".")
    run("commit", "-q", "-m", "head")
    head = run("rev-parse", "HEAD").stdout.strip()
    scope = decide("pull_request", base, head)
    assert scope.python is True
    assert scope.interpreter is True
    assert scope.full is False
