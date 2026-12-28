"""Retained interfaces and release script refusals of the native distribution.

Objective:
- Keep the Python surface that the migration guide promises, and keep the release script from
  packaging anything but a commit.

Technical approach:
- Compare the public names, the packaged command and the defaults with frozen values.
- Run the shell scripts with wrong arguments and against a repository with pending changes.

Flow (pseudocode):
1. Read the package exports, project metadata and engine vocabulary.
2. Run the release scripts in situations that must fail before any container starts.

Important criteria:
- Removing a name or changing a default is a versioned owner decision, so these tests fail.
- No test needs Docker, the network or a Rust build.

Inputs/Outputs:
- Input: the installed package, `pyproject.toml` and the scripts in `tools`.
- Output: test verdicts.
"""

import pytest
import rko_solver
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from rko_solver.orchestration.engine import EngineSelection

ROOT = Path(__file__).resolve().parents[1]
RETAINED = {
    "RKO",
    "RKOResult",
    "run",
    "Callbacks",
    "Blocks",
    "Numba",
    "NativeObjective",
    "problems",
    "MathModel",
    "DecoderProgramBuilder",
    "DecoderProgramIR",
    "compile_problem",
    "solve_compiled",
    "assess_result",
    "worker_thread_limit",
}
posix_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux release scripts")


def test_documented_python_interfaces_and_defaults_are_retained() -> None:
    """Keep the exports, the packaged command and the engine defaults of the Python package."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert RETAINED <= set(rko_solver.__all__)
    assert set(project["scripts"]) == {"rko-solver-service"}
    assert EngineSelection.ENGINES == ("python", "rust", "cpp", "auto")
    assert EngineSelection.request(None, None) == ("python", None)
    assert EngineSelection.DEFAULT_EXECUTION == "process"


@posix_only
@pytest.mark.parametrize("script", ["native_release.sh", "native_smoke.sh"])
def test_release_scripts_reject_missing_arguments(script: str) -> None:
    """Exit with the usage code before touching Git or Docker.

    Args:
        script (str): Script name inside `tools`.
    """
    completed = subprocess.run(["sh", str(ROOT / "tools" / script)], capture_output=True, text=True)
    assert completed.returncode == 2
    assert completed.stderr.startswith("usage:")


@posix_only
def test_release_refuses_pending_changes(tmp_path: Path) -> None:
    """Refuse to package files that no commit identifies.

    Args:
        tmp_path (Path): Temporary repository holding the script and an untracked file.
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "tools").mkdir()
    script = shutil.copy(ROOT / "tools" / "native_release.sh", tmp_path / "tools")
    completed = subprocess.run(
        ["sh", script, str(tmp_path / "out")], capture_output=True, text=True
    )
    assert completed.returncode == 1
    assert "built from a commit" in completed.stderr
    assert not (tmp_path / "out").exists()
