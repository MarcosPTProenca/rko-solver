"""Scientific qualification package for #279 / #241 binary epoch-improvement rewards.

Objective:
- Group the preregistered protocol, paired campaign runner, and SVG/LaTeX report generator
  for qualifying `Config::binary_epoch_reward` on the native Rust `rko-core` engine.

Technical approach:
- Exposes `run_campaign` and `report` as importable benchmark modules backed by
  `rko-paper-set`, `benchmarks.paper_set.catalog`, and `benchmarks.measurement`.

Flow (pseudocode):
1. Import `benchmarks.binary_epoch_reward.run_campaign` to execute the 540-pair campaign.
2. Import `benchmarks.binary_epoch_reward.report` to render SVG and LaTeX artifacts.

Important criteria:
- Research-only qualification tooling outside the Rust product workspace.

Inputs/Outputs:
- Input: None at package import time.
- Output: Module namespace for the `#279` / `#241` qualification campaign.
"""
