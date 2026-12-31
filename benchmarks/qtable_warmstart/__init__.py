"""Preregistered #279 / #243 versioned Q-table warm-start qualification package.

Objective:
- Group the paired campaign runner and SVG/LaTeX report generator for qualifying
  `Config::qtable_import` and `Config::qtable_export` (`RKO-QTABLE 1`) on disjoint training
  and confirmation cohorts across TSP, MDKP, and QAP.

Technical approach:
- Exposes no runtime code for `rko-core`; invokes the native `rko-paper-set` binary and
  analyzes measured outputs with deterministic paired statistics.

Flow (pseudocode):
1. `run_campaign.py` trains disjoint snapshots, runs 540 confirmation pairs, and writes CSVs.
2. `report.py` renders `paired_differences.svg` and `report.tex`.

Important criteria:
- Training and confirmation instances are strictly disjoint.
- Negative and inconclusive findings are reported identically to positive ones.

Inputs/Outputs:
- Input: CLI options to `run_campaign.py`.
- Output: CSV datasets, SVG figure, and standalone LaTeX report.
"""
