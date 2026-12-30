# Preregistered Protocol: RKO 3.0 Sorted-Rank Block Reversal in Shaking (#279 / #234)

## Scope and motivation

Issue #234 implemented opt-in RKO 3.0 sorted-rank block reversal (`Config::shake_moves = ShakeMoves::RankBlockReversal { changed_keys }`) alongside the legacy four-move shaking set (`ShakeMoves::Classic`) in `rko-core::shaking`. Per the implementation-first qualification policy (#279), the technical slice landed opt-in while scientific qualification was deferred.

This protocol preregisters the controlled scientific qualification campaign for `#234` under `#279` before any campaign run is executed.

Reference upstream provenance: `benchmarks/references/upstream-v3-230/manifest.json` (`RKO_cpp_v3.0.zip`, SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`, MIT; `Program/src/lib/Method.h`, `Shaking`; documentation §4.1).

## Hypotheses

- **H1 (`block4` vs `classic`):** Adding the fifth shaking move with a small local block (`changed_keys = 4`) improves solution quality (reduces minimization objective) relative to the legacy four-move set (`classic`) on sort-based permutation decoders (TSP, QAP) without regressing non-sort decoders (MDKP), at equal evaluations and separately at equal wall time.
- **H2 (`half` vs `classic`):** Adding the fifth shaking move with a dimension-scaled block (`changed_keys = max(2, dimension / 2)`) improves solution quality relative to `classic` at equal work and separately at equal wall time.
- **H3 (`half` vs `block4`):** Dimension-scaled block reversal (`half`) outperforms a fixed small block (`block4`) across problem scales without material wall-clock overhead from rank sorting.

## Benchmark set and instances (#178)

Three combinatorial families from `benchmarks/paper_set/catalog.py`, digest-verified before use, covering both sort-based permutation decoders and non-sort decoders:

- **TSP (TSPLIB `EUC_2D`, sort-based permutation decoder, minimize tour length):** `eil51` (`n=51`), `berlin52` (`n=52`), `st70` (`n=70`).
- **MDKP (OR-Library `mknap1`, non-sort greedy decoder, maximize profit; minimized as `-profit` internally, reported as minimization objective `-profit` so negative cost delta = improvement):** `mknap1:0` (`n=6`), `mknap1:1` (`n=10`), `mknap1:2` (`n=15`).
- **QAP (QAPLIB, sort-based permutation decoder, minimize quadratic assignment cost):** `nug12` (`n=12`), `had12` (`n=12`), `chr12a` (`n=12`).

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`). Any verification failure or non-feasible outcome is recorded explicitly and never dropped.

## Arms and isolation

All arms run the native Rust default 10-algorithm portfolio (`presets::portfolio()`) with `pool_size = 10`, `pool_replacement = current`, and `threads = 1` (single-worker deterministic execution). Only `Config::shake_moves` varies:

1. **`classic` (baseline):** `ShakeMoves::Classic` (legacy 4-move shaking).
2. **`block4`:** `ShakeMoves::RankBlockReversal { changed_keys: 4 }` (5-move shaking with fixed 4-key rank block; valid for all 9 instances since minimum dimension is 6).
3. **`half`:** `ShakeMoves::RankBlockReversal { changed_keys: max(2, dimension / 2) }` (5-move shaking with dimension-scaled rank block).

Three paired contrasts are evaluated:
- `block4` (candidate B) vs `classic` (baseline A)
- `half` (candidate B) vs `classic` (baseline A)
- `half` (candidate B) vs `block4` (baseline A)

## Two budget regimes (assessed separately)

1. **Equal evaluation budget (fixed work):**
   - Exact `total_evaluations = 10_000` (1,000 per search across the 10-algorithm portfolio), `time_limit = 3600.0` seconds.
   - Any pair whose arms do not execute identical total evaluations is flagged and excluded from equal-work claims.
2. **Equal wall time:**
   - `time_limit = 0.08` seconds per run, `max_evaluations = None`. Executed one timed run at a time, recording actual `evaluations.total`, `elapsed_s`, and host load per run so rank-sorting overhead is captured in completed evaluations.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Interleaving:** Within each `(regime, contrast, instance)` block, pairs run back to back in balanced randomized AB/BA order seeded from deterministic RNG seed `23400 + block_index`. The execution order of every pair is recorded in `raw_pairs.csv`.
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction are recorded per run. Runs with host busy fraction `> 0.85` are flagged in the report and never dropped silently.

## Metrics and statistical analysis (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate B, negative favors baseline A), summarized per `(regime, contrast, family)` by median, mean, 95% bootstrap confidence interval (5,000 resamples, RNG seed 234), and exact two-sided sign-test p-value.
- **Secondary outcomes:** Wall-clock time ratio `elapsed_B / elapsed_A` (fixed-work regime, measuring sorting overhead), completed total evaluations ratio `evals_B / evals_A` (equal-wall regime), feasible/verified rates, and per-instance wins/ties/losses.

## Decision criteria (preregistered)

Practical superiority margin: `+0.005` (+0.5% relative objective improvement). Material regression margin: `-0.005` (-0.5% relative objective degradation).

- **Supported (qualified for promotion study):** Lower 95% bootstrap CI bound `> +0.005` in at least one family with sign-test `p < 0.05`, AND no family shows upper 95% CI bound `< -0.005` in either budget regime.
- **Not supported (rejected for default promotion):** Upper 95% CI bound `< -0.005` (material regression) in any family, OR no family meets the superiority margin with significant sign test while showing net degradation.
- **Inconclusive:** Confidence intervals span `[-0.005, +0.005]` without meeting superiority or material regression criteria.

Options that do not meet **Supported** remain opt-in (`ShakeMoves::Classic` remains the default) and are recorded as negative or inconclusive evidence in `#279`.
