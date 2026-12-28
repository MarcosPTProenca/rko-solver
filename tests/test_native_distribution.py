"""Release script refusals of the native distribution.

Objective:
- Keep the release scripts from packaging anything but a commit.

Technical approach:
- Run the shell scripts with wrong arguments and against a repository with pending changes.

Flow (pseudocode):
1. Run the release scripts in situations that must fail before any container starts.

Important criteria:
- No test needs Docker, the network or a Rust build.

Inputs/Outputs:
- Input: the scripts in `tools`.
- Output: test verdicts.
"""

from __future__ import annotations

import pytest
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
posix_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux release scripts")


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
