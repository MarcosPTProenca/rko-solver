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
    work = 128
    rows = run_qualification(max_evaluations=work, time_limit=30.0, seed=208)
    assert len(rows) == 3
    for row in rows:
        assert row.oracle_verified is True
        assert row.rust_feasible is True
        assert row.python_evaluations == row.rust_1w_evaluations == work
        assert math.isfinite(row.compile_ms) and row.compile_ms >= 0.0
        for rate in (
            row.python_evals_per_sec,
            row.rust_1w_evals_per_sec,
            row.rust_2w_evals_per_sec,
        ):
            assert math.isfinite(rate) and rate > 0.0


def test_ir_qualification_accepts_an_equal_time_budget() -> None:
    """Run both engines with no work cap and the same search time budget."""
    rows = run_qualification(max_evaluations=None, time_limit=0.5, seed=208)
    assert len(rows) == 3
    for row in rows:
        assert row.time_limit == 0.5
        assert row.python_evaluations > 0 and row.rust_1w_evaluations > 0
        assert row.oracle_verified
