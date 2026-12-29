"""Native Rust #178 paper benchmark set package (TSP, MDKP, QAP).

Objective:
- Expose the digest-verified public benchmark catalog and native Rust runner for `#178`.

Technical approach:
- Keeps public dataset URLs, SHA-256 digests and reference metadata separate from the native
  Rust `rko-paper-set` binary that links `rko-core`.

Flow (pseudocode):
1. Import `catalog` to verify/fetch pinned datasets or invoke `rko-paper-set`.

Important criteria:
- Zero dependency on the retired Python `rko_solver` package.

Inputs/Outputs:
- Input: none.
- Output: package namespace.
"""
