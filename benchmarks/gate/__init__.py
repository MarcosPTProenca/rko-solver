"""Native Rust multi-family non-inferiority promotion gate (#115).

Objective:
- Hold the canonical gate that compares two `rko-gate` builds.

Technical approach:
- `run` is the command line; `solvers`, `build` and `non_inferiority` do the runs, the builds and
  the statistics. No dependency on the retired Python `rko_solver` package.

Flow (pseudocode):
1. Run `python3 -m benchmarks.gate.run`.

Important criteria:
- Default families remain `("knapsack", "rastrigin")`; extended families are opt-in.

Inputs/Outputs:
- Input: none.
- Output: package namespace.
"""
