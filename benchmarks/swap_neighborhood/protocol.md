# Preregistered Protocol: RKO 3.0 Sampled Swap Neighborhood (#279 / #235)

## Scope and motivation

Issue #235 implemented the opt-in RKO 3.0 sampled swap neighborhood (`Config::swap_neighborhood = SwapNeighborhood::Sampled`) in `rko-core::swap_pairs`, capping each swap local-search sweep at `min(n(n-1)/2, 20n)` distinct coordinate pairs drawn uniformly without replacement via Floyd's algorithm (leaving the RNG untouched and enumerating all pairs when `n <= 41`). Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#235` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `SwapLS`; documentation section 4.3).

## Hypotheses

- **H1 (`sampled_vs_exhaustive_s1`, default sequential acceptance `ls_strategy = 1`):** Capping swap sweeps at `min(n(n-1)/2, 20n)` (`SwapNeighborhood::Sampled`) improves solution quality or wall-clock efficiency on active-sampling dimensions (`n >= 42`) relative to full quadratic enumeration (`SwapNeighborhood::Exhaustive`) at equal total evaluations and separately at equal wall time, without material quality regression.
- **H2 (`sampled_vs_exhaustive_s2`, best-improvement `ls_strategy = 2`):** Under fixed-base best-improvement sweeps (`ls_strategy = 2`), where exhaustive sweeps always inspect all `n(n-1)/2` pairs, `SwapNeighborhood::Sampled` improves solution quality at equal total evaluations and/or equal wall time on `n >= 42` instances by reallocating evaluations across more local-search steps and portfolio iterations.
- **H3 (small-dimension parity control, `n <= 41`):** On instances with `n <= 41` (`n(n-1)/2 <= 20n`), `SwapNeighborhood::Sampled` enumerates the exact same pairs without drawing from the RNG, yielding bit-for-bit identical objectives and evaluation counts in `fixed_eval` and no material regression in `equal_wall`.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use:

- **TSP (TSPLIB `EUC_2D`, minimize tour length; sampling active `n >= 42`):**
  - `eil51` (`n = 51`, 1,275 exhaustive pairs vs 1,020 sampled cap; 1.25x reduction)
  - `kroA100` (`n = 100`, 4,950 exhaustive pairs vs 2,000 sampled cap; 2.48x reduction)
  - `ch150` (`n = 150`, 11,175 exhaustive pairs vs 3,000 sampled cap; 3.73x reduction)
- **MDKP (OR-Library `mknapcb1`, maximize profit; minimized as `-profit` internally; sampling active `n = 100`):**
  - `mknapcb1:0`, `mknapcb1:1`, `mknapcb1:2` (`n = 100`, 5 constraints, 4,950 exhaustive pairs vs 2,000 sampled cap; 2.48x reduction)
- **QAP (QAPLIB, minimize quadratic assignment cost; small-dimension parity control `n <= 41`):**
  - `nug12` (`n = 12`), `nug14` (`n = 14`), `nug20` (`n = 20`).
  - Documented limitation: all pinned QAP instances in `#178` have `n <= 20 <= 41`, so QAP in this campaign verifies the exact-enumeration small-dimension parity contract rather than active sampling; large-dimension QAP (`n >= 42`) remains outside the measured scope of this slice.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, and `threads = 1` (single-worker deterministic execution). Only `swap_neighborhood` and `ls_strategy` vary:

1. **`exhaustive_s1` (legacy default):** `swap_neighborhood = Exhaustive`, `ls_strategy = 1`.
2. **`sampled_s1`:** `swap_neighborhood = Sampled`, `ls_strategy = 1`.
3. **`exhaustive_s2`:** `swap_neighborhood = Exhaustive`, `ls_strategy = 2`.
4. **`sampled_s2`:** `swap_neighborhood = Sampled`, `ls_strategy = 2`.

Two paired contrasts are evaluated:
- `sampled_vs_exhaustive_s1`: `sampled_s1` (candidate B) vs `exhaustive_s1` (baseline A)
- `sampled_vs_exhaustive_s2`: `sampled_s2` (candidate B) vs `exhaustive_s2` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (`fixed_eval`):**
   - `total_evaluations = 10_000` (1,000 per search across the 10-algorithm portfolio; exact total = 10,000 for all arms).
   - `time_limit = 3600.0` seconds.
2. **Equal wall time (`equal_wall`):**
   - `time_limit = 0.10` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Total paired runs:** `2 regimes x 2 contrasts x 9 instances x 10 seeds = 360` paired comparisons (720 solver runs).
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23500 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 235), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime), completed total evaluations ratio `evals_B / evals_A` (both regimes), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one active-sampling family (`tsp` or `mdkp`) with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family in either budget regime.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`SwapNeighborhood::Exhaustive` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
