# Preregistered Protocol: RKO 3.0 Elite Replacement-Policy Campaign (#274)

## Scope and motivation

PR #273 added the opt-in RKO 3.0 elite pool replacement policies (`rank` and `rank_cosine`) alongside the legacy worst-entry eviction (`current`) in `rko-core::pool::ReplacementPolicy`. This protocol preregisters the scientific qualification campaign for issue #274 before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT).

## Hypotheses

- **H1 (`rank` vs `current`):** Restricting victim selection to the worse half of the elite pool by normalized cost rank (`rank`) improves solution quality (reduces minimization objective) relative to `current` without regressing wall-clock throughput.
- **H2 (`rank_cosine` vs `current`):** Combining normalized cost rank with min-max rescaled key-vector cosine similarity (`rank_cosine`) improves solution quality relative to `current` at equal evaluation budgets and equal wall time.

## Caveat on cosine similarity

Cosine similarity in `Pool::victim` compares random-key vector direction, not decoded-solution (phenotype) similarity. Any observed effect is attributed solely to key-space eviction behavior, never to decoded-solution diversity.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally, reported as minimization objective `-profit` so negative delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`) with `threads = 1` (single-worker deterministic execution). Only `pool_size` and `pool_replacement` vary:

- Pool capacities: `10` and `20`.
- Contrasts per capacity:
  1. `current` (baseline A) vs `rank` (candidate B)
  2. `current` (baseline A) vs `rank_cosine` (candidate B)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):** `total_evaluations = 10_000` (1,000 evaluations per portfolio algorithm), `time_limit = 3600.0`. Every pair must record identical `evaluations.total` for both arms.
2. **Equal wall time:** `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, capacity, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `27400 + block_index`. The execution order of every pair is recorded in raw results.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per family and capacity by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 274), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed evaluations `evals_B / evals_A` (equal-wall-time regime), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (keep / eligible for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (reject for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or regression criteria.

Policies that do not meet **Supported** remain opt-in (`current` remains the default) or are documented as negative/inconclusive evidence; existing opt-in code is retained only if documented as experimental with no default promotion.
