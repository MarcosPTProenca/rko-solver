"""Integrated RKO v3-capable portfolio qualification package (#268).

Objective:
- Expose the preregistered paired campaign runner and report renderer for issue #268.

Technical approach:
- Keep measurement execution in `run_campaign.py` and SVG/LaTeX rendering in `report.py`.

Flow (pseudocode):
1. Import runner and report entry points from submodules as needed.

Important criteria:
- Zero runtime changes to `rko-core`; all comparisons run the compiled `rko-paper-set` binary.

Inputs/Outputs:
- Input: None (package marker).
- Output: Package namespace `benchmarks.v3_portfolio`.
"""

from __future__ import annotations

__all__ = ["report", "run_campaign"]
