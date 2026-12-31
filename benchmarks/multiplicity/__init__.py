"""Scientific qualification campaign for #279 / #244 same-method multiplicity.

Objective:
- Expose the preregistered runner and report generator for comparing one vs multiple
  same-method workers vs diverse portfolios at matched total cores and work.

Technical approach:
- Package marker exporting `run_campaign` and `report` submodules without runtime side effects.

Flow (pseudocode):
1. Imported by CLI (`python3 -m benchmarks.multiplicity.run_campaign`) or offline unit tests.

Important criteria:
- Zero product runtime dependency; measurement tooling only.

Inputs/Outputs:
- Input: None.
- Output: Package namespace.
"""
