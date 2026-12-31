# Preregistered Protocol: RKO 3.0 Bounded Nelder–Mead Cooperative Evaluation Budget (#279 / #233)

## Scope and motivation

Issue #233 implemented an opt-in per-call evaluation budget for cooperative Nelder–Mead (`Config::nelder_mead_budget: Option<u64>`, default `None`) in `rko-core::operators`. Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#233` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `NelderMead`; documentation §4.3).

## Hypotheses

- **H1 (`dim` vs `legacy`):** Bounding each cooperative Nelder–Mead call to the problem dimension `n` (`nelder_mead_budget = Some(n)`, the RKO 3.0 candidate) improves solution quality (reduces minimization objective) relative to the legacy improvement-sensitive bound (`nelder_mead_budget = None`) at equal total evaluations and separately at equal wall time.
- **H2 (`cap20` vs `legacy`):** Bounding each cooperative Nelder–Mead call to a fixed compact budget (`nelder_mead_budget = Some(20)`) improves solution quality relative to `legacy` at equal total evaluations and separately at equal wall time.
- **H3 (`dim` vs `cap20`):** Scaling the per-call budget with problem dimension `n` improves solution quality over the fixed cap `20` across heterogeneous instance dimensions without material wall-clock overhead.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51` (`n = 51`), `berlin52` (`n = 52`), `st70` (`n = 70`).
- **MDKP (OR-Library `mknap1`, maximize profit; minimized as `-profit` internally, reported as minimization objective `-profit` so negative cost delta = improvement):** `mknap1:0` (`n = 6`), `mknap1:1` (`n = 10`), `mknap1:2` (`n = 15`).
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12` (`n = 12`), `had12` (`n = 12`), `chr12a` (`n = 12`).

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, `prefill = false`, and `threads = 1` (single-worker deterministic execution). Only `Config::nelder_mead_budget` varies:

1. **`legacy` (baseline):** `nelder_mead_budget = None`.
2. **`dim` (RKO 3.0 candidate):** `nelder_mead_budget = Some(dimension)`.
3. **`cap20` (fixed compact cap):** `nelder_mead_budget = Some(20)`.

Three paired contrasts are evaluated:
- `dim` (candidate B) vs `legacy` (baseline A)
- `cap20` (candidate B) vs `legacy` (baseline A)
- `dim` (candidate B) vs `cap20` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - All arms execute `total_evaluations = 10_000` (1,000 per search, 0 initialization evaluations; exact total = 10,000), `time_limit = 3600.0` seconds.
2. **Equal wall time:**
   - All arms execute `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23300 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 233), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`nelder_mead_budget = None` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
