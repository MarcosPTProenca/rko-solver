"""RKO #279 / #249 qualification harness for continuous ant colony optimization (ACOR).

Objective:
- Package the preregistered campaign design that compares online and fixed ACOR, and online
  ACOR with single MultiStart, BRKGA and PSO, on the #178 paper set.

Technical approach:
- Reuses the `benchmarks.de_variants` runner and report unchanged through `CampaignDesign`
  and `ReportText`; this package only declares the contrasts, order seed and wording.

Flow (pseudocode):
1. `run_campaign.main` passes `ACOR_DESIGN` to the shared runner.
2. The shared runner writes `raw_pairs.csv` and the report artifacts.

Important criteria:
- No change to `rko-core`, the driver or solver defaults.

Inputs/Outputs:
- Input: command-line flags and the `rko-paper-set` binary.
- Output: CSV tables, SVG plot and a standalone LaTeX report.
"""
