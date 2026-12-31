# Preregistered Protocol: #279 / #243 Versioned Q-Table Warm-Start Qualification

- **Tracker:** #279 (deferred scientific qualification queue)
- **Component:** #243 (`Config::qtable_import` and `Config::qtable_export` using the versioned `RKO-QTABLE 1` schema)
- **Status:** Experimental / opt-in (`qtable_import = None`, `qtable_export = false` by default). Zero changes to `rko-core` or defaults.

## Hypothesis

Importing a `RKO-QTABLE 1` snapshot trained on a disjoint in-family instance into an adaptive `BRKGA` search (`--mode single:brkga`, `progress_schedule = true`) improves confirmation solution quality or convergence at fixed work (`10,000` evaluations) or equal wall time (`0.08 s`) relative to a cold-started adaptive search and a fixed offline `BRKGA` baseline, without introducing material I/O overhead or cross-family transfer regressions.

## Experimental Design

- **Solver configuration:** Native Rust `rko-paper-set` (`--mode single:brkga`, `--pool-size 10`, `--pool-replacement current`, `--threads 1`). All adaptive arms enable `--progress-schedule on` so epsilon traverses `[0.1, 1.0]` over the run horizon rather than remaining pinned at `1.0` under the legacy whole-second clock on sub-second runs.
- **Disjoint training cohort (snapshot generation only; never evaluated):**
  - TSP: `eil51`
  - MDKP: `mknapcb1:0`
  - QAP: `nug12`
  - Each training snapshot is produced once deterministically (`--mode single:brkga`, `--adaptation adaptive`, `--progress-schedule on`, `--total-evaluations 20000`, `--seed 243`, `--threads 1`, `--qtable-export-path <path>`).
- **Disjoint confirmation cohort (9 digest-verified #178 instances):**
  - TSP: `berlin52`, `st70`, `kroA100`
  - MDKP: `mknapcb1:1`, `mknapcb1:2`, `mknapcb1:3`
  - QAP: `had12`, `chr12a`, `tai12a`
- **Paired contrasts (candidate B vs baseline A):**
  1. `warm_in_family_vs_cold`: in-family warm-started adaptive `BRKGA` (B) vs cold-started adaptive `BRKGA` (A).
  2. `warm_cross_family_vs_cold`: cross-family warm-started adaptive `BRKGA` (TSP trained on QAP `nug12`; MDKP trained on TSP `eil51`; QAP trained on MDKP `mknapcb1:0`) (B) vs cold-started adaptive `BRKGA` (A), explicitly probing transfer regressions.
  3. `warm_in_family_vs_fixed`: in-family warm-started adaptive `BRKGA` (B) vs fixed offline `BRKGA` (`--adaptation fixed`) (A).
- **Budget regimes (reported strictly separately):**
  - `fixed_eval`: `10,000` total evaluations per solve.
  - `equal_wall`: `0.08 s` wall-clock limit per solve.
- **Pairing and replication:** 10 paired seeds (`0..9`) per `(regime, contrast, instance)` in balanced randomized AB/BA order (`benchmarks.measurement.paired.randomized_order`, seeded deterministically from `243`), yielding `2 x 3 x 9 x 10 = 540` paired confirmation runs (`1,080` solves) plus `3` training exports.

## Measurements and Exclusions

- Relative minimization gain of candidate B over baseline A: `(cost_a - cost_b) / max(|cost_a|, 1e-12)` (positive favors B; MDKP costs are negated objectives in `rko-paper-set`, so lower cost is always better).
- Independent objective verification (`verified`) and feasibility (`feasible`) are recorded for every run; failed verifications are recorded and never silently dropped.
- Explicit Q-table I/O overhead (`qtable_import_io_s`, `qtable_export_io_s`, `qtable_bytes`) is recorded per run alongside solver wall time (`elapsed_s`) and evaluation count (`total_evals`).
- Host provenance (`benchmarks.measurement.arms.host_provenance`) and per-run `/proc/stat` CPU busy fraction are recorded; pairs with max busy fraction `> 0.85` are flagged and reported transparently without dropping any pair.

## Decision Rules

- Practical margin: `+/- 0.5%` (`0.005`).
- Per `(regime, contrast, family)` cell (30 pairs): percentile 95% bootstrap confidence interval of the mean relative gain (`2,000` resamples, deterministic seed `243`) and exact two-sided sign test (`p`-value uncorrected).
  - `superior`: `ci_low > +0.005` and `sign_p < 0.05`.
  - `regression`: `ci_high < -0.005`.
  - `inconclusive`: otherwise.
- Contrast-level verdict across both regimes and all three families:
  - **Not supported**: any cell is `regression`.
  - **Supported**: no cell is `regression` and at least one cell is `superior`.
  - **Inconclusive**: otherwise.
- Default promotion is out of scope for this qualification; `qtable_import = None` and `qtable_export = false` remain defaults unless independent #115 confirmation succeeds.
