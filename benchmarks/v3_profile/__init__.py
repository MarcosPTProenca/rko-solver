"""RKO v3 explicit parameter profile benchmark campaign (#267).

Objective:
- Compare `ParameterProfile::Default` against `ParameterProfile::V3` on the unchanged
  10-algorithm portfolio in both adaptive and fixed-offline modes under equal-evaluation
  and equal-wall-time regimes.

Technical approach:
- Drive `rko-paper-set` in balanced randomized AB/BA pairs with host load monitoring and
  independent verification on TSP, MDKP, and QAP.

Flow (pseudocode):
1. Verify digest-pinned paper-set instances in a local cache.
2. Execute paired runs for adaptive and offline modes under fixed-eval and equal-wall regimes.
3. Emit CSV summaries, an SVG interval plot, and a standalone LaTeX report.

Important criteria:
- Report all losses, ties, and load flags; keep `Default` unchanged unless promotion passes.

Inputs/Outputs:
- Input: preregistered protocol and native `rko-paper-set` binary.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""
