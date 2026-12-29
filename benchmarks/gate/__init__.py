"""Native Rust multi-family non-inferiority promotion gate (#115).

Objective:
- Expose the multi-family Holm-corrected non-inferiority gate over native Rust `rko-gate`.

Technical approach:
- Zero dependency on the retired Python `rko_solver` package.

Flow (pseudocode):
1. Import `non_inferiority` to evaluate paired candidate vs baseline outcomes across families.

Important criteria:
- Default families remain `("knapsack", "rastrigin")`; extended families are opt-in.

Inputs/Outputs:
- Input: none.
- Output: package namespace.
"""
