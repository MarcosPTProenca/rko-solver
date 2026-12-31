"""Preregistered #279 / #242 improvement-dependent Q-learning exploration schedule study.

Objective:
- Expose the campaign runner and report generator for qualifying
  `Config::improvement_schedule` under `#279`.

Technical approach:
- Package marker with no runtime side effects.

Flow (pseudocode):
1. Imported by `benchmarks.improvement_schedule.run_campaign` and tests.

Important criteria:
- Zero product runtime dependencies.

Inputs/Outputs:
- Input: None.
- Output: Module namespace.
"""
