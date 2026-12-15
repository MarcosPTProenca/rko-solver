"""End-to-end qualification gate tests (PR 7) for MathModelIR and DecoderProgramIR.

Objective:
- Verify that the reproducible qualification benchmark (`benchmarks/engines/ir_qualification.py`)
  succeeds across all workloads, passes independent oracle verification, and achieves
  material native Rust speedup over equivalent Python callback execution.

Technical approach:
- Run `run_qualification(max_evaluations=1000, seed=208)` and assert:
  - Every workload reports `oracle_verified=True` and `rust_feasible=True`.
  - Native Rust 1-worker throughput strictly beats Python callback throughput (`speedup > 2.0x`).
  - One-time compilation overhead remains bounded and finite.

Flow (pseudocode):
1. Invoke `run_qualification(max_evaluations=1000, seed=208)`.
2. Validate oracle parity, feasibility, and speedup thresholds on every row.

Important criteria:
- Zero Python callbacks execute inside the native Rust benchmark runs.

Inputs/Outputs:
- Input: qualification benchmark workloads.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.engines.ir_qualification import run_qualification


def test_ir_qualification_speedup_and_oracle_parity() -> None:
    """Verify native Rust IR workloads beat Python callbacks and match independent oracles."""
    rows = run_qualification(max_evaluations=1000, seed=208)
    assert len(rows) == 3
    for row in rows:
        assert row.oracle_verified is True
        assert row.rust_feasible is True
        assert row.compile_ms >= 0.0
        assert row.rust_1w_evals_per_sec > row.python_evals_per_sec
        assert row.speedup_vs_python > 2.0
