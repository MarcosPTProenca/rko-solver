"""Qualification campaign package for #279 / #236 chaotic local search.

Objective:
- Expose the preregistered #236 ChaosLS qualification runner and report generator as a package.

Technical approach:
- Package marker with no side effects on import.

Flow (pseudocode):
1. Imported by CLI execution (`python3 -m benchmarks.chaos_local_search.run_campaign`) and tests.

Important criteria:
- Zero runtime dependencies outside the Python standard library and existing benchmark helpers.

Inputs/Outputs:
- Input: none.
- Output: package namespace.
"""
