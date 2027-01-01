"""RKO #279 / #248 qualification harness for differential evolution over random keys.

Objective:
- Package the preregistered campaign runner and report generator that compare DE selection and
  refinement variants with greedy DE, and greedy DE with BRKGA and PSO, on the #178 paper set.

Technical approach:
- Reuses `benchmarks.measurement` for paired ordering, CPU telemetry and shared report
  sections, and the native `rko-paper-set` driver for every run.

Flow (pseudocode):
1. `run_campaign` runs balanced AB/BA pairs and writes `raw_pairs.csv`.
2. `report` computes cell statistics, decisions, the forest plot and `report.tex`.

Important criteria:
- No change to `rko-core` or solver defaults.

Inputs/Outputs:
- Input: command-line flags and the `rko-paper-set` binary.
- Output: CSV tables, SVG plot and a standalone LaTeX report.
"""
