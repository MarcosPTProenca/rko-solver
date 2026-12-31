"""Scientific qualification campaign for #279 / #240 adjacent Q-learning action space.

Objective:
- Expose the preregistered runner and report generator for qualifying `ActionSpace::Adjacent`
  against legacy `ActionSpace::Unrestricted` across graph construction and optimization regimes.

Technical approach:
- Package the runner (`run_campaign.py`) and SVG/LaTeX report generator (`report.py`) under
  `benchmarks/adjacent_qlearning/`.

Flow (pseudocode):
1. Import `run_campaign` or `report` from this package.

Important criteria:
- Research and measurement tooling only; never imported by `rko-core` or native binaries.

Inputs/Outputs:
- Input: None at package import time.
- Output: Package namespace.
"""
