"""Scientific qualification campaign for #279 / #233 bounded Nelder-Mead evaluation budget.

Objective:
- Package the preregistered runner and SVG/LaTeX report generator comparing `legacy`, `dim`,
  and `cap20` cooperative Nelder-Mead budgets on TSP, MDKP, and QAP.

Technical approach:
- Expose `benchmarks.nm_budget.run_campaign` and `benchmarks.nm_budget.report`.

Flow (pseudocode):
1. Import runner or report modules from `benchmarks.nm_budget`.

Important criteria:
- Zero runtime dependencies beyond the Python standard library and workspace benchmark modules.

Inputs/Outputs:
- Input: Module imports.
- Output: Campaign runner and report utilities.
"""
