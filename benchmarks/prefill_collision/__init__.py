"""Scientific qualification campaign for #279 / #232 elite-pool prefill and collision handling.

Objective:
- Expose the preregistered #232 qualification runner and report generator under
  `benchmarks.prefill_collision`.

Technical approach:
- Paired interleaved execution of `rko-paper-set` across `none`, `keep`, and `v3` prefill modes
  in separate fixed-evaluation and equal-wall-time regimes.

Flow (pseudocode):
1. `run_campaign.py` executes paired interleaved runs and computes bootstrap CIs and sign tests.
2. `report.py` renders the paired-differences SVG plot and standalone LaTeX report.

Important criteria:
- Reports negative and inconclusive outcomes identically to positive ones.

Inputs/Outputs:
- Input: CLI arguments to `run_campaign.py`.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""
