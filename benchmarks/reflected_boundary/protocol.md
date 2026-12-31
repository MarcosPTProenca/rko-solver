# Preregistered Protocol: RKO 3.0 Reflected-Boundary Operator (#279 / #239)

## Scope and motivation

Issue #239 implemented the opt-in reflected-boundary operator `rko_core::boundary::{Boundary, reflect_unit}` and `Config::boundary` (`Boundary::Reject` legacy default vs `Boundary::Reflect` opt-in, wired into PSO position proposals in `rko-core::mh::pso`). Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#239` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/mh/PSO.h`, `Program/src/mh/DE.h`, `Program/src/lib/Method.h`).

## Hypotheses

- **H1 (`reflect_vs_reject_pso_adaptive`):** Replacing legacy out-of-bounds rejection (`Boundary::Reject`, which retains the previous coordinate and zeroes velocity) with period-2 reflection into `[0, 1)` (`Boundary::Reflect`) in isolated adaptive `PSO` (`--mode pso --adaptation adaptive`, `pso_reflect_velocity = false`) improves solution quality relative to `Boundary::Reject` at equal evaluations and separately at equal wall time.
- **H2 (`reflect_vs_reject_pso_fixed`):** The same comparison in fixed-parameter `PSO` (`--mode pso --adaptation fixed`) isolates boundary behavior without Q-learning parameter adaptation.
- **H3 (`reflect_vs_reject_portfolio`):** Enabling `Boundary::Reflect` in the default 10-algorithm adaptive portfolio (`--mode default --adaptation adaptive`, where `PSO` cooperates via the shared elite pool) improves end-to-end portfolio quality without material overhead or regression.

Note on scope: `pso_reflect_velocity` and `pso_velocity_init` belong to `#240`/`#241` and are held fixed at their legacy defaults (`Unit` velocity initialization, `reflect_velocity = false`) so this study isolates `#239` (`Boundary::Reflect` vs `Boundary::Reject`).

## Benchmark set and instances (#178)

Nine digest-verified combinatorial instances from `benchmarks/paper_set/catalog.py`:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; minimized internally as `-profit` so negative cost delta = improvement):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run on the native Rust core with `pool_size = 10`, `pool_replacement = current`, `pso_velocity_init = unit`, `pso_reflect_velocity = false`, and `threads = 1` (single-worker deterministic execution). Only `Config::boundary` varies within each contrast:

1. **`reflect_vs_reject_pso_adaptive`:** Single-algorithm adaptive `PSO` (`--mode pso --adaptation adaptive`), `Boundary::Reflect` (B) vs `Boundary::Reject` (A).
2. **`reflect_vs_reject_pso_fixed`:** Single-algorithm fixed `PSO` (`--mode pso --adaptation fixed`), `Boundary::Reflect` (B) vs `Boundary::Reject` (A).
3. **`reflect_vs_reject_portfolio`:** Default 10-algorithm adaptive portfolio (`--mode default --adaptation adaptive`), `Boundary::Reflect` (B) vs `Boundary::Reject` (A).

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (10,000 evaluations for single-algorithm `PSO`; 1,000 per search for the 10-algorithm portfolio), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23900 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors `Boundary::Reflect`, negative favors `Boundary::Reject`), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 239), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), winning-key boundary mass `fraction(key < 0.05 or key >= 0.95)` for both arms, feasible/verified rates, and per-family wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for independent `#115` confirmation):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`Boundary::Reject` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
