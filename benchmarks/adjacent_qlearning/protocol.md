# Preregistered Protocol: RKO 3.0 Adjacent Q-Learning Action Graph (#279 / #240)

## Scope and motivation

Issue `#240` implemented the opt-in RKO 3.0 adjacent parameter-grid Q-learning action policy (`ActionSpace::Adjacent`) in `rko_core::qlearning::adjacent`, alongside `QLearning::stats` (`GraphStats`). While the legacy `ActionSpace::Unrestricted` links every pair of feasible states differing in at most one parameter (requiring all-pairs discovery), `ActionSpace::Adjacent` restricts transitions from each state to staying in place or moving one sorted distinct grid step up or down along one axis (maximum degree `2m + 1`), without jumping across infeasible holes.

Existing PR `#277` landed the technical slice with partial negative evidence and preserved `ActionSpace::Unrestricted` as the default. This protocol preregisters the controlled scientific qualification campaign for `#240` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/ql/QLearning.h`, documentation §5.1).

## Hypotheses

- **H1 (graph construction memory and time):** On the default online parameter grids of the 9 adaptive algorithms in `DEFAULT_PORTFOLIO`, `ActionSpace::Adjacent` reduces action count, payload memory (`GraphStats::bytes`), and graph construction wall time relative to `ActionSpace::Unrestricted` without creating disconnected components or isolated states.
- **H2 (`adjacent_vs_unrestricted_legacy_sched`):** Restricting Q-learning actions to `ActionSpace::Adjacent` on the default 10-algorithm adaptive portfolio (`progress_schedule = false`, identical parameter grids, reward, and exploration schedule) improves solution quality relative to `ActionSpace::Unrestricted` at equal total evaluations and separately at equal wall time.
- **H3 (`adjacent_vs_unrestricted_progress_sched`):** Restricting Q-learning actions to `ActionSpace::Adjacent` on the default 10-algorithm adaptive portfolio with the evaluation-progress Q-learning schedule (`progress_schedule = true`, identical parameter grids, scale-free reward, and exploration schedule) improves solution quality relative to `ActionSpace::Unrestricted` at equal total evaluations and separately at equal wall time.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally so negative cost delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

### Part A: Graph construction microbenchmark

For each of the 9 adaptive algorithms in `DEFAULT_PORTFOLIO` (`SA`, `ILS`, `VNS`, `LNS`, `BRKGA`, `BRKGA-CS`, `PSO`, `GA`, `GRASP`), `rko-paper-set graph-stats` builds `QLearning::new_with_space` on the exact same default online states for `ActionSpace::Unrestricted` and `ActionSpace::Adjacent` (using the sorted distinct axis values of the algorithm's online grid), recording `states`, `actions`, `max_actions`, `isolated`, `components`, `bytes`, and median construction time over 50 paired interleaved iterations.

### Part B: Paired optimization campaign

All arms run the native Rust default 10-algorithm adaptive portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, `prefill = false`, and `threads = 1` (single-worker deterministic execution). Only `Spec::action_space` varies within each contrast:

1. **`adjacent_vs_unrestricted_legacy_sched`:** `ActionSpace::Adjacent` (candidate B) vs `ActionSpace::Unrestricted` (baseline A) with `progress_schedule = false`.
2. **`adjacent_vs_unrestricted_progress_sched`:** `ActionSpace::Adjacent` (candidate B) vs `ActionSpace::Unrestricted` (baseline A) with `progress_schedule = true`.

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (`1,000` per search), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Total pairs:** `2 regimes x 2 contrasts x 9 instances x 10 seeds = 360` paired runs (`720` independently verified solver runs).
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `24000 + block_index`. Execution order is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors `ActionSpace::Adjacent`, negative favors `ActionSpace::Unrestricted`), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 240), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Graph construction stats (`states`, `actions`, `max_actions`, `isolated`, `components`, `bytes`, construction time ratio), fixed-work wall-clock time ratio `elapsed_B / elapsed_A`, equal-wall completed evaluation ratio `evals_B / evals_A`, feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family in either budget regime.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`ActionSpace::Unrestricted` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
