# Preregistered Protocol: RKO 3.0 Same-Method Multiplicity (#279 / #244)

## Scope and motivation

Issue #244 implemented support for multiple independent workers of the same metaheuristic in `rko-core::engine::run_portfolio`, where duplicate `Spec` entries each receive an independent worker index, derived RNG seed, `Search`, `Context`, and `SearchReport` while sharing only the lock-light `Pool` and cancellation flag. Per the implementation-first qualification policy (#279), the technical slice landed while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#244` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/main/main.cpp`, documentation §§3.1, 7).

## Hypotheses

- **H1 (`repeat4_vs_single_1t`):** Running 4 cooperative copies of adaptive `BRKGA` (`repeat:brkga:4`, `threads = 1`) versus 1 adaptive `BRKGA` (`single:brkga`, `threads = 1`) at matched total work (`10,000` total evaluations = `2,500` per worker vs `10,000`) and separately at equal wall time (`0.08 s`, single-core) tests whether same-method multiplicity with shared-pool cooperation improves solution quality without extra hardware threads.
- **H2 (`repeat4_vs_single_4t`):** Running 4 cooperative copies of adaptive `BRKGA` on 4 non-oversubscribed threads (`repeat:brkga:4`, `threads = 4`, host has 6 CPUs) versus 1 adaptive `BRKGA` (`single:brkga`, `threads = 1`) measures multi-core wall-time speedup at fixed total evaluations (`10,000`) and quality/throughput scaling at equal wall time (`0.08 s`).
- **H3 (`repeat4_vs_diverse4_4t`):** Running 4 cooperative copies of adaptive `BRKGA` (`repeat:brkga:4`, `threads = 4`) versus a 4-algorithm diverse cooperative portfolio (`subset:brkga,sa,ils,vns`, `threads = 4`) at matched worker count (4), matched total cores (`4 <= 6` CPUs, non-oversubscribed), and matched total evaluations (`10,000` = `2,500` per worker) tests whether same-method multiplicity matches or outperforms a diverse 4-method portfolio.
- **H4 (`repeat10_vs_default_4t`):** Running 10 cooperative copies of adaptive `BRKGA` (`repeat:brkga:10`, `threads = 4`) versus the canonical 10-algorithm diverse cooperative portfolio (`default`, `threads = 4`) at matched spec count (10), matched total evaluations (`10,000` = `1,000` per worker), and matched non-oversubscribed core count (`threads = 4`) tests whether same-method multiplicity matches or outperforms the canonical `main` portfolio.

## Benchmark set and instances (#178)

Nine digest-verified combinatorial instances from `benchmarks/paper_set/catalog.py` (selected to avoid degenerate all-tie small instances):

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknapcb1`, 100 items, 5 constraints; maximize profit, minimized internally as `-profit` so negative cost delta = improvement):** `mknapcb1:0`, `mknapcb1:1`, `mknapcb1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run on the native Rust core with `ParameterProfile::Default`, `adaptive = true`, `pool_size = 10`, `pool_replacement = current`, and legacy defaults for all other v3 options. Only the submitted `Spec` list and `threads` (capped at `4 <= 6` physical/logical host CPUs so no run is oversubscribed) vary as defined in H1–H4:

1. **`repeat4_vs_single_1t`:** Arm A `single:brkga` (`threads = 1`) vs Arm B `repeat:brkga:4` (`threads = 1`).
2. **`repeat4_vs_single_4t`:** Arm A `single:brkga` (`threads = 1`) vs Arm B `repeat:brkga:4` (`threads = 4`).
3. **`repeat4_vs_diverse4_4t`:** Arm A `subset:brkga,sa,ils,vns` (`threads = 4`) vs Arm B `repeat:brkga:4` (`threads = 4`).
4. **`repeat10_vs_default_4t`:** Arm A `default` (10 diverse algorithms, `threads = 4`) vs Arm B `repeat:brkga:10` (`threads = 4`).

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (`10,000 / k` per search for `k` submitted specs), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Total paired runs:** 4 contrasts × 2 regimes × 9 instances × 10 seeds = 720 pairs (1,440 solver runs).
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `24400 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently; the report also notes whether the host satisfies the `#230` calm-host (`<= 0.25`) threshold for equal-wall qualification.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors Arm B / same-method multiplicity, negative favors Arm A / baseline), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 244), and exact two-sided sign-test p-value (uncorrected per cell).
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime, where `< 1.0` is faster), completed total evaluations ratio `evals_B / evals_A` (equal-wall throughput scaling), feasible/verified rates, and per-family / per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for independent `#115` confirmation):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

The canonical 10-algorithm diverse portfolio remains the default regardless of same-method multiplicity outcomes; default promotion requires independent `#115` confirmation.
