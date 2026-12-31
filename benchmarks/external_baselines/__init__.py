"""External baselines and cooperative portfolio ablation study (#191).

Objective:
- Expose the reproducible external solvers, paired ablation runner, and SVG/LaTeX report
  builder for issue #191.

Technical approach:
- Keep all study logic outside `engines/rust/rko-core` with zero production runtime changes.

Flow (pseudocode):
1. Import solver, runner, and report helpers from package submodules.

Important criteria:
- Zero comments; complete type hints and docstrings.

Inputs/Outputs:
- Input: none.
- Output: package namespace.
"""
