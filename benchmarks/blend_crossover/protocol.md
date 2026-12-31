# Preregistered Protocol: RKO 3.0 Sparse Blending Crossover Kernel and 1% Mutation Rate (#279 / #238)

## Scope and motivation

Issue #238 implemented opt-in `BlendSettings` (`BlendKernel::Dense` vs `BlendKernel::Sparse` with geometric-gap mutation skipping and packed parent-choice bits, plus configurable `mutation_rate` in `[0, 1]`) in `rko-core::operators::blend`, exposed through `Config::blend`. The legacy default remains `BlendKernel::Dense` with `mutation_rate = 0.02` (2%). Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#238` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `Blending`; documentation §4.2).

## Hypotheses

- **H1 (`sparse_vs_dense_p02`):** At the matched 2% mutation rate (`mutation_rate = 0.02`), `BlendKernel::Sparse` preserves fixed-evaluation solution quality relative to `BlendKernel::Dense` (same independent Bernoulli mutation law) while reducing wall-clock overhead and improving or matching equal-wall-time quality, especially on larger key vectors.
- **H2 (`sparse_vs_dense_p01`):** At the matched 1% mutation rate (`mutation_rate = 0.01`), `BlendKernel::Sparse` preserves fixed-evaluation solution quality relative to `BlendKernel::Dense` while reducing wall-clock overhead and improving or matching equal-wall-time quality.
- **H3 (`p01_vs_p02_dense`):** Reducing the blending mutation rate from `0.02` (legacy 2%) to `0.01` (RKO 3.0 1%) on `BlendKernel::Dense` improves solution quality relative to the legacy default at equal evaluations and separately at equal wall time.
- **H4 (`v3_blend_vs_legacy`):** Combining `BlendKernel::Sparse` with `mutation_rate = 0.01` improves solution quality relative to the legacy default (`BlendKernel::Dense`, `mutation_rate = 0.02`) at equal evaluations and separately at equal wall time without material regression in any family.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use, spanning both small and larger key dimensions:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51` (n=51), `berlin52` (n=52), `st70` (n=70), `a280` (n=280).
- **MDKP (OR-Library `mknap1` and `mknapcb1`, maximize profit; minimized as `-profit` internally so negative cost delta = improvement):** `mknap1:0` (n=6), `mknap1:1` (n=10), `mknap1:2` (n=15), `mknapcb1:0` (n=100).
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12` (n=12), `had12` (n=12), `chr12a` (n=12), `nug20` (n=20).

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm adaptive portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, and `threads = 1` (single-worker deterministic execution). Only `Config::blend` varies:

1. **`legacy` (baseline):** `kernel = Dense`, `mutation_rate = 0.02`.
2. **`sparse_p02`:** `kernel = Sparse`, `mutation_rate = 0.02`.
3. **`dense_p01`:** `kernel = Dense`, `mutation_rate = 0.01`.
4. **`sparse_p01`:** `kernel = Sparse`, `mutation_rate = 0.01`.

Four paired contrasts are evaluated:
- `sparse_vs_dense_p02`: `sparse_p02` (candidate B) vs `legacy` (baseline A)
- `sparse_vs_dense_p01`: `sparse_p01` (candidate B) vs `dense_p01` (baseline A)
- `p01_vs_p02_dense`: `dense_p01` (candidate B) vs `legacy` (baseline A)
- `v3_blend_vs_legacy`: `sparse_p01` (candidate B) vs `legacy` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - `total_evaluations = 10_000` (1,000 per search across the 10-algorithm portfolio), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23800 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 238), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), feasible/verified rates, and per-instance wins/ties/losses (including small vs larger dimension breakdown).

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`BlendKernel::Dense`, `mutation_rate = 0.02` remain the defaults) and are recorded as negative or inconclusive evidence in `#279`.
