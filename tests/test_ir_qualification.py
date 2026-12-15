"""End-to-end smoke test for native mathematical models and decoder programs.

Objective:
- Verify that the qualification runner completes every workload.

Technical approach:
- Check independent verification, feasibility, and valid timing fields.

Flow (pseudocode):
1. Run the qualification runner with a fixed seed and evaluation budget.
2. Check the results and measurements for each workload.

Important criteria:
- Do not compare wall-clock rates in this test; performance qualification requires a quiet host.

Inputs/Outputs:
- Input: Qualification benchmark workloads.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import math
from benchmarks.engines.ir_qualification import run_qualification


def test_ir_qualification_reports_oracle_parity_and_timings() -> None:
    """Verify the qualification runner reports valid measurements and checked outcomes."""
    rows = run_qualification(max_evaluations=1000, seed=208)
    assert len(rows) == 3
    for row in rows:
        assert row.oracle_verified is True
        assert row.rust_feasible is True
        assert math.isfinite(row.compile_ms) and row.compile_ms >= 0.0
        for rate in (
            row.python_evals_per_sec,
            row.rust_1w_evals_per_sec,
            row.rust_2w_evals_per_sec,
        ):
            assert math.isfinite(rate) and rate > 0.0
