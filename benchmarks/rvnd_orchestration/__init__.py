"""Preregistered qualification campaign for #279 / #237 RVND orchestration options.

Objective:
- Expose the `#279` / `#237` RVND orchestration qualification runner and report generator as a
  reproducible package under `benchmarks/rvnd_orchestration`.

Technical approach:
- Keep campaign execution in `run_campaign.py` and SVG/LaTeX rendering in `report.py`.

Flow (pseudocode):
1. Import runner or reporting helpers from the submodules.

Important criteria:
- No solver logic lives here; every candidate is executed via the native Rust `rko-paper-set`.

Inputs/Outputs:
- Input: package imports.
- Output: module namespace.
"""
