# Preregistered Protocol: RKO 3.0 Lorenz/Logistic Chaotic Local Search (#279 / #236)

## Scope and motivation

Issue `#236` implemented opt-in RKO 3.0 `ChaosLS` (`Config::chaos_local_search`, `rko_core::chaos_ls`) as an additional RVND neighborhood using a coupled Lorenz (1963) attractor and `r = 4` logistic map (500 warmup steps, 20 Lorenz steps per trial, `18 * n` candidate cap, adaptive radius in `[0.01, 0.50]` starting at `0.20`, reflected keys in `[0, 1)`). Per the implementation-first qualification policy (`#279`), the technical slice landed opt-in while scientific qualification was deferred.

Note on prior negative evidence: issue `#87` previously investigated a different plateau-triggered chaos perturbation and recorded negative evidence. This protocol qualifies the distinct RKO 3.0 RVND `ChaosLS` operator on its own merits and determines whether it warrants promotion or remains opt-in.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `ChaosLS`, documentation §4.3).

This protocol is committed before any benchmark run is executed.

## Hypotheses

- **H1 (`chaos_vs_off_adaptive`):** Enabling `Config::chaos_local_search = true` in the default adaptive 10-algorithm portfolio improves solution quality (reduces minimization objective) relative to the legacy default (`chaos_local_search = false`, current RVND) at equal total evaluations and separately at equal wall time, without material wall-clock overhead from Lorenz integration.
- **H2 (`chaos_vs_off_fixed`):** Enabling `Config::chaos_local_search = true` in the fixed-parameter 10-algorithm portfolio (`--adaptation fixed`) improves solution quality relative to `chaos_local_search = false` at equal total evaluations and separately at equal wall time.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51` (`n = 51`), `berlin52` (`n = 52`), `st70` (`n = 70`).
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally so negative cost delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12` (`n = 12`), `had12` (`n = 12`), `chr12a` (`n = 12`).

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio_for_profile(Default, adaptive)`) with `pool_size = 10`, `pool_replacement = current`, and `threads = 1` (single-worker deterministic execution). Only `chaos_local_search` varies within each paired contrast:

1. **`chaos_vs_off_adaptive`:** `chaos_local_search = true` (candidate B) vs `chaos_local_search = false` (baseline A), both with `--adaptation adaptive`.
2. **`chaos_vs_off_fixed`:** `chaos_local_search = true` (candidate B) vs `chaos_local_search = false` (baseline A), both with `--adaptation fixed`.

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (1,000 per search across 10 searches, exact equal work for both arms), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run so Lorenz integration overhead is visible in throughput (`evals_B / evals_A`).

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23600 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B `chaos_local_search = true`, negative favors baseline A `chaos_local_search = false`), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 236), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`chaos_local_search = false` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
