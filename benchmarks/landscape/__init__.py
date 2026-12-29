"""Random-key decoder landscape and phenotype redundancy diagnostics (#190).

Objective:
- Measure metric-to-phenotype alignment, cosine concentration, neutral moves, and
  initialization coverage across TSP, MDKP, QAP, and continuous controls without altering
  the `rko-core` runtime.

Technical approach:
- Implement exact read-only random-key metrics and domain phenotype oracles strictly in
  benchmark diagnostic code.

Flow (pseudocode):
1. Compute candidate metrics and phenotype distances across 10 paired seeds per instance.
2. Measure Spearman agreement, top-k overlap, nearest-better hit rate, neutrality, and cost.
3. Emit CSV tables, decision matrix, SVG chart, and standalone LaTeX report.

Important criteria:
- Zero runtime changes in `rko-core`; report negative and no-go regimes explicitly.

Inputs/Outputs:
- Input: digest-verified #178 instances and continuous controls.
- Output: `summary.csv`, `decision_matrix.csv`, `metric_comparison.svg`, and `report.tex`.
"""
