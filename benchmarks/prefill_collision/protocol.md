# Preregistered Protocol: RKO 3.0 Random Elite-Pool Prefill and Equal-Cost Collision Handling (#279 / #232)

## Scope and motivation

Issue #232 implemented opt-in RKO 3.0 random elite-pool prefill (`Config::prefill`) and equal-cost collision perturbation (`Config::prefill_collision = PrefillCollision::V3Perturb`, `Config::prefill_collision_retries`, `Config::prefill_cost_tolerance`) in `rko-core::seeding`. Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#232` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `CreatePoolSolutions`).

## Hypotheses

- **H1 (`keep` vs `none`):** Pre-populating the shared elite pool with `pool_size = 10` random evaluated vectors (`prefill = true, prefill_collision = Keep`) improves solution quality (reduces minimization objective) relative to the legacy default (`prefill = false`, `none`) at equal total evaluations and separately at equal wall time.
- **H2 (`v3` vs `none`):** Pre-populating the shared elite pool with RKO 3.0 equal-cost collision perturbation (`prefill = true, prefill_collision = V3Perturb, prefill_collision_retries = 5, prefill_cost_tolerance = 0.0`) improves solution quality relative to the legacy default (`none`) at equal total work and separately at equal wall time.
- **H3 (`v3` vs `keep`):** Adding equal-cost collision perturbation (`v3`) improves solution quality over plain random prefill (`keep`) without material wall-clock overhead or evaluation inflation.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally, reported as minimization objective `-profit` so negative cost delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, and `threads = 1` (single-worker deterministic execution). Only prefill settings vary:

1. **`none` (baseline):** `prefill = false`, `prefill_collision = Keep`.
2. **`keep`:** `prefill = true`, `prefill_collision = Keep`.
3. **`v3`:** `prefill = true`, `prefill_collision = V3Perturb`, `prefill_collision_retries = 5`, `prefill_cost_tolerance = 0.0`.

Three paired contrasts are evaluated:
- `keep` (candidate B) vs `none` (baseline A)
- `v3` (candidate B) vs `none` (baseline A)
- `v3` (candidate B) vs `keep` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `none`: `total_evaluations = 10_000` (1,000 per search, 0 initialization evaluations; total = 10,000).
   - `keep`: `total_evaluations = 9_990` (999 per search + 10 prefill evaluations; exact total = 10,000).
   - `v3`: `total_evaluations = 9_990` (999 per search + 10 prefill + collision re-evaluations). Because collision retries are instance- and seed-dependent, `init_evaluations`, `collision_count`, `collision_evaluations`, `search_evaluations`, and `total_evaluations` are all recorded per run and reported in the summary table so any work asymmetry is transparent.
   - `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `initialization.evaluations`, `initialization.collisions`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23200 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 232), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), initialization collision counts and re-evaluations, feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`prefill = false`, `PrefillCollision::Keep` remain the defaults) and are recorded as negative or inconclusive evidence in `#279`.
