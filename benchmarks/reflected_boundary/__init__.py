"""Scientific qualification campaign for #279 / #239 reflected-boundary operator.

Objective:
- Expose the preregistered paired runner and report generator for comparing `Boundary::Reflect`
  against legacy `Boundary::Reject` in PSO and the default portfolio.

Technical approach:
- Package marker keeping campaign modules importable as `benchmarks.reflected_boundary.*`.

Flow (pseudocode):
1. Callers import `run_campaign` or `report` submodules directly.

Important criteria:
- No runtime side effects on import.

Inputs/Outputs:
- Input: None.
- Output: Package namespace.
"""
