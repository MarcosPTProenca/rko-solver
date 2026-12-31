# Preregistered Protocol: RKO 3.0 Per-Worker Elite-Pool Credit (#279 / #245)

## Scope and motivation

Issue `#245` implemented opt-in bounded per-worker elite-pool improvement credit in `rko_core::pool_credit` (`Config::pool_credit`, defaulting to `false`; `PortfolioResult::pool_credit: Option<CreditReport>`). When enabled, `Pool` records every admitted publication under its write lock into a fixed-row `PoolCreditLedger` with a bounded chronological trajectory (`MAX_TRAJECTORY = 4096` events). Per the implementation-first qualification policy (`#279`), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#245` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/PoolCredit.h`, `Program/src/lib/Output.h`; documentation §3.3).

## Hypotheses

- **H1 (`credit_on_vs_off_1t` — deterministic parity & single-thread overhead):** Enabling `Config::pool_credit = true` on the canonical 10-algorithm adaptive portfolio (`threads = 1`) preserves bit-for-bit identical search trajectories at equal evaluations (`|cost_B - cost_A| <= 1e-12` on 100% of pairs) and incurs bounded wall-clock overhead (`<= +5%` fixed-work time ratio; `>= 0.95x` equal-wall evaluation throughput) with no material quality regression (`[-0.5%, +0.5%]`).
- **H2 (`credit_on_vs_off_4t` — concurrent lock-contention overhead):** Enabling `Config::pool_credit = true` on the canonical 10-algorithm adaptive portfolio with `threads = 4` (non-oversubscribed on 6 CPUs) incurs bounded concurrent bookkeeping overhead (`<= +5%` fixed-work time ratio; `>= 0.95x` equal-wall evaluation throughput) and no material quality regression.
- **H3 (`credit_on_vs_off_fixed_1t` — fixed-parameter baseline):** Enabling `Config::pool_credit = true` on the canonical 10-algorithm fixed-parameter portfolio (`--adaptation fixed`, `threads = 1`) preserves exact fixed-work trajectory parity and bounded overhead without Q-learning adaptation.
- **H4 (Global-best reconstruction & non-causal tie to `#191` leave-one-out):** Across all `pool_credit = true` runs, the bounded chronological trajectory reconstructs strictly decreasing incumbent transitions, conserves total gain (`|sum(worker.gain) - (initial_best - final_best)| <= 1e-9`), and stays within `MAX_TRAJECTORY = 4096`. Juxtaposing per-algorithm credit shares against committed `#191` leave-one-out ablations (`benchmarks/external_baselines/summary.csv`) tests whether publication share is descriptive bookkeeping rather than causal necessity.

## Benchmark set and instances (#178)

Nine digest-verified non-degenerate combinatorial instances from `benchmarks/paper_set/catalog.py`:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknapcb1`, maximize profit; minimized internally as `-profit`):** `mknapcb1:0`, `mknapcb1:1`, `mknapcb1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run on the native Rust core with `--mode default`, `pool_size = 10`, `pool_replacement = current`, and all other v3 options at their legacy defaults. Only `Config::pool_credit` varies within each contrast:

1. **`credit_on_vs_off_1t`:** Canonical 10-algorithm adaptive portfolio (`threads = 1`), `pool_credit = true` (B) vs `pool_credit = false` (A).
2. **`credit_on_vs_off_4t`:** Canonical 10-algorithm adaptive portfolio (`threads = 4`), `pool_credit = true` (B) vs `pool_credit = false` (A).
3. **`credit_on_vs_off_fixed_1t`:** Canonical 10-algorithm fixed-parameter portfolio (`--adaptation fixed`, `threads = 1`), `pool_credit = true` (B) vs `pool_credit = false` (A).

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (1,000 per search for the 10-algorithm portfolio), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` (540 paired runs total across 3 contrasts × 9 instances × 2 regimes).
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `24500 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Both the `0.85` high-load flag and the `#230`/`#279` `0.25` calm-host admissibility threshold are reported explicitly; runs are never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcomes (overhead & parity):**
  - Paired relative objective difference `(cost_A - cost_B) / max(|cost_A|, 1e-12)` summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap CI (5,000 resamples, RNG seed 245), and exact two-sided sign-test p-value.
  - Median wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime) and median completed evaluation ratio `evals_B / evals_A` (equal-wall regime).
  - Exact trajectory parity fraction on `fixed_eval` `threads = 1` pairs (`|cost_B - cost_A| <= 1e-12`).
- **Secondary outcomes (reconstruction & `#191` tie-in):**
  - Per-run reconstruction audit: strictly decreasing trajectory, gain-sum conservation (`|sum(gain) - (initial - final)| <= 1e-9`), `final_best` vs `best_cost` agreement, and `trajectory_dropped` count.
  - Per-algorithm mean admission counts, best-update counts, and credit shares aggregated by family and juxtaposed against committed `#191` leave-one-out (`loao_no_*_vs_coop`) effects from `benchmarks/external_baselines/summary.csv`.

## Decision criteria (preregistered)

Practical quality margin: `±0.005` (`±0.5%`). Overhead non-inferiority bounds: fixed-work median time ratio `<= 1.05` and equal-wall median evaluation ratio `>= 0.95`.

- **Supported (low-overhead bookkeeping):** Zero parity violations on `1t` fixed-eval, 100% trajectory/gain reconstruction consistency, no material quality regression (`ci_high < -0.005`) in any family/regime, AND median overhead stays within bounds (`time_ratio <= 1.05` in fixed-eval and `eval_ratio >= 0.95` in equal-wall) across all families.
- **Not supported:** Any parity or reconstruction integrity violation, OR a material quality regression (`ci_high < -0.005`), OR overhead exceeds the 5% bound in any family.
- **Inconclusive:** Integrity passes with no material regression, but overhead or quality results fall outside the clear Supported criteria without violating integrity.

`Config::pool_credit = false` remains the default (opt-in observability); credit shares are never labeled as causal attribution.
