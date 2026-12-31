"""RKO #279 / #246 qualification harness for interval-gated Nelder-Mead exchange.

Objective:
- Package the preregistered campaign runner and report generator comparing
  `Config::nm_exchange` (`true` vs `false`) and the independent no-cooperation
  baseline on the `#178` paper benchmark set.

Technical approach:
- Reuses `benchmarks.measurement` for paired interleaving, CPU busy telemetry,
  and shared LaTeX report sections, invoking the native `rko-paper-set` binary.

Flow (pseudocode):
1. `run_campaign` executes balanced AB/BA paired runs and writes `raw_pairs.csv`.
2. `report` aggregates per-cell statistics, decisions, SVG plots, and `report.tex`.

Important criteria:
- Zero changes to `rko-core` or solver defaults.

Inputs/Outputs:
- Input: CLI arguments and native `rko-paper-set` binary.
- Output: CSV tables, SVG plot, and standalone LaTeX report.
"""
