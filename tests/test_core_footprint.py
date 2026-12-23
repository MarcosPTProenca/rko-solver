"""Runtime regression check for the lightweight core import footprint.

Objective:
- Keep `import rko_solver` from loading optional deployment, research or third-party packages.

Technical approach:
- Launch a fresh interpreter whose path starts at the checkout's `src` directory.
- Import the package and report which forbidden top-level names appear in `sys.modules`.

Flow (pseudocode):
1. Start a child interpreter with `PYTHONPATH` set to `<checkout>/src`.
2. Import `rko_solver` inside the child.
3. Print every forbidden name present in `sys.modules`.
4. Require the printed list to be empty.

Important criteria:
- Optional extras must be installed for the check to be meaningful; CI installs them all.
- `rko_solver.modeling` is imported eagerly by design and is therefore not forbidden here.
- The child process never inherits the parent's `sys.modules`, so the result is isolated.

Inputs/Outputs:
- Input: the forbidden module names listed in `FORBIDDEN`.
- Output: assertions on the child process exit code and printed list.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = (
    "fastapi",
    "uvicorn",
    "threadpoolctl",
    "plotly",
    "pyomo",
    "pulp",
    "ortools",
    "numba",
    "optuna",
    "scipy",
    "rko_solver.service",
    "rko_solver.experimental",
)
PROBE = (
    "import sys\n"
    "import rko_solver\n"
    "print([name for name in sys.argv[1:] "
    "if any(key == name or key.startswith(name + '.') for key in sys.modules)])\n"
)


def test_core_import_loads_no_optional_package() -> None:
    """Verify that a fresh `import rko_solver` loads no forbidden optional module.

    Raises:
        AssertionError: If the child process fails or reports any forbidden module.
    """
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", PROBE, *FORBIDDEN],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", result.stdout
