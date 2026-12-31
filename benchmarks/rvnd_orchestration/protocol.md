# Preregistered Protocol: RKO 3.0 RVND Orchestration Options (#279 / #237)

## Scope and motivation

Issue #237 implemented opt-in RKO 3.0 RVND orchestration settings in `rko-core::local_search::RvndOptions` (`Config::rvnd_options`): randomized neighborhood order (`RvndOrder::Random`), per-call sweep cap (`max_sweeps = Some(20)`), and optional omission of inline Nelder-Mead (`include_nelder_mead = false`). Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#237` under `#279` before any campaign run is executed. Inclusion of chaotic local search (`ChaosLS`) is qualified separately in `#236`; here `chaos_local_search` is held at its default `false` so every RVND orchestration factor is isolated cleanly.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `RVND`).

## Hypotheses

- **H1 (`random` vs `legacy`):** Replacing the legacy cheap-first fixed neighborhood order (`mirror -> Farey -> Nelder-Mead -> swap`) with uniform random selection without replacement (`RvndOrder::Random`, refreshed on strict improvement) improves solution quality (reduces minimization objective) relative to `legacy` at equal total evaluations and separately at equal wall time.
- **H2 (`cap20` vs `legacy`):** Bounding each RVND call to at most 20 neighborhood sweeps (`max_sweeps = Some(20)`) improves solution quality or throughput relative to unbounded RVND (`max_sweeps = None`) without regressing solution quality.
- **H3 (`no_nm` vs `legacy`):** Removing inline Nelder-Mead from RVND (`include_nelder_mead = false`) improves solution quality or evaluation throughput relative to `legacy` (`include_nelder_mead = true`).
- **H4 (`v3_rvnd` vs `legacy`):** Combining all three RKO 3.0 RVND orchestration settings (`order = Random`, `max_sweeps = Some(20)`, `include_nelder_mead = false`) improves solution quality relative to `legacy` at equal evaluations and separately at equal wall time.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally, reported as minimization objective `-profit` so negative cost delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`, adaptive) with `pool_size = 10`, `pool_replacement = current`, `chaos_local_search = false`, and `threads = 1` (single-worker deterministic execution). Only `Config::rvnd_options` varies:

1. **`legacy` (baseline):** `order = Fixed`, `max_sweeps = None`, `include_nelder_mead = true`.
2. **`random`:** `order = Random`, `max_sweeps = None`, `include_nelder_mead = true`.
3. **`cap20`:** `order = Fixed`, `max_sweeps = Some(20)`, `include_nelder_mead = true`.
4. **`no_nm`:** `order = Fixed`, `max_sweeps = None`, `include_nelder_mead = false`.
5. **`v3_rvnd`:** `order = Random`, `max_sweeps = Some(20)`, `include_nelder_mead = false`.

Four paired contrasts are evaluated:
- `random_vs_legacy`: `random` (candidate B) vs `legacy` (baseline A)
- `cap20_vs_legacy`: `cap20` (candidate B) vs `legacy` (baseline A)
- `no_nm_vs_legacy`: `no_nm` (candidate B) vs `legacy` (baseline A)
- `v3_rvnd_vs_legacy`: `v3_rvnd` (candidate B) vs `legacy` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (1,000 evaluations per search across the 10-algorithm portfolio), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23700 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 237), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`RvndOptions::default()` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
