"""RKO 3.0 elite pool replacement-policy qualification campaign (#274).

Objective:
- Isolate the effect of `ReplacementPolicy::Current`, `RankOnly`, and `RankCosine` across
  TSP, MDKP, and QAP at pool capacities 10 and 20 under fixed-evaluation and equal-wall regimes.

Technical approach:
- Drive the native Rust `rko-paper-set` binary in interleaved AB/BA pairs with host load
  monitoring and independent incumbent verification.

Flow (pseudocode):
1. Fetch SHA-256 verified paper-set instances into a local cache.
2. Execute paired runs and summarize relative objective deltas, intervals, and sign tests.
3. Emit CSV tables, SVG plot, and a standalone LaTeX qualification report.

Important criteria:
- Report losses, ties, load flags, and the key-direction cosine caveat explicitly.

Inputs/Outputs:
- Input: preregistered protocol and native `rko-paper-set` binary.
- Output: summary tables, plot, and LaTeX report.
"""
