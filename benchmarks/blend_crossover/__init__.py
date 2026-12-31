"""RKO 3.0 sparse blending crossover and mutation-rate qualification campaign (#279 / #238).

Objective:
- Package the preregistered paired benchmark runner and report generator for
  qualifying `BlendKernel::Sparse` and `mutation_rate = 0.01` against legacy
  `BlendKernel::Dense` at `mutation_rate = 0.02`.

Technical approach:
- Separates execution (`run_campaign.py`) from deterministic SVG/LaTeX rendering
  (`report.py`) so analysis can be tested offline without invoking the solver.

Flow (pseudocode):
1. `run_campaign.py` executes paired AB/BA runs across TSP, MDKP, and QAP.
2. `report.py` renders `paired_differences.svg` and `report.tex` from summary rows.

Important criteria:
- Zero runtime modifications to `rko-core` defaults.
- All outputs are reproducible from the committed protocol and raw CSV rows.

Inputs/Outputs:
- Input: CLI invocation of `benchmarks.blend_crossover.run_campaign`.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""
