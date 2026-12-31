"""Qualification study for #279 / #245 per-worker elite-pool credit.

Objective:
- Package the preregistered #245 overhead, trajectory-parity, global-best reconstruction,
  and #191 leave-one-out comparison campaign under `benchmarks/pool_credit/`.

Technical approach:
- Expose `run_campaign` and `report` modules built on `benchmarks.paper_set.catalog` and
  `benchmarks.measurement`.

Flow (pseudocode):
1. `run_campaign.py` executes paired interleaved `pool_credit = on` vs `off` runs.
2. `report.py` renders `paired_differences.svg` and `report.tex`.

Important criteria:
- Zero product-core dependencies; frozen measurement tooling only.

Inputs/Outputs:
- Input: CLI invocation of `benchmarks.pool_credit.run_campaign`.
- Output: CSV tables, SVG figure, and standalone LaTeX report.
"""
