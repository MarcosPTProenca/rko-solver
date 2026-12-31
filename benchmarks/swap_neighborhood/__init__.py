"""Preregistered #279 / #235 sampled swap-neighborhood qualification package.

Objective:
- Group the paired campaign runner and report generator for qualifying `SwapNeighborhood::Sampled`.

Technical approach:
- Export package marker for `python3 -m benchmarks.swap_neighborhood.run_campaign`.

Flow (pseudocode):
1. Imported as a namespace package by the campaign runner and unit tests.

Important criteria:
- Zero runtime dependencies on the retired Python solver package.

Inputs/Outputs:
- Input: None.
- Output: Package namespace.
"""
