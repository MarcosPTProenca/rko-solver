# RKO #279 / #247 Preregistered Qualification Protocol: Whole-Portfolio Restart Cycles

## Scope and Provenance

- **Trackers:** `#279` (RKO 3.0 scientific qualification queue) and `#247` (bounded whole-portfolio restart cycles, `Config::restart_fraction`).
- **Core invariant:** no change to `rko-core`; `Config::restart_fraction = 1.0` (one legacy cycle) stays the default.
- **Benchmark driver:** `benchmarks/paper_set` (`rko-paper-set`) with `--restart-fraction <f64>`. The solve JSON gains a `cycles` field (restart cycles executed) so activation is measured, not assumed.
- **Mechanism note:** cycle ends are derived from `time_limit`. Under an evaluation-only budget the default time limit (`3600 s`) is never reached, so restarts cannot trigger; that regime is a disabled-mode parity check, not a quality test.

## Hypotheses

1. **H1 (`half_vs_single`):** splitting the run into two restart cycles (`restart_fraction = 0.5`) on the canonical 10-algorithm adaptive portfolio (`threads = 1`, `pool_size = 10`) improves solution quality over one cycle (`1.0`) by more than `+0.5%` on at least one family without regressing any family by more than `-0.5%`.
2. **H2 (`quarter_vs_single`):** the same with four cycles (`restart_fraction = 0.25`).
3. **P (parity):** under an evaluation-only budget, `0.5` and `0.25` produce exactly the same objective as `1.0` in every pair and execute exactly one cycle.

## Experimental Design

- **Instance cohort (`#178` paper set, 9 digest-verified instances):** TSP `eil51`, `berlin52`, `st70`; MDKP `mknapcb1:0..2`; QAP `nug12`, `had12`, `chr12a`.
- **Regimes (reported separately):**
  - `fixed_eval`: `--total-evaluations 10000`, no time limit. Parity regime for P.
  - `capped`: `--total-evaluations 10000` and `--time-limit 0.32`. Work is bounded by evaluations; cycles end on the time limit, so the number of executed cycles depends on speed and is recorded per run.
  - `equal_wall`: `--time-limit 0.32`, no evaluation cap.
- **Pairing and randomization:** `10` paired seeds (`0..9`) per `(regime, contrast, instance)`, run back-to-back in balanced AB/BA order generated from seed `247279` with `benchmarks.measurement.paired.randomized_order`. Total `3 × 2 × 9 × 10 = 540` pairs (`1,080` solver runs).
- **Verification and failures:** every run is independently verified by `rko-paper-set` (`verified`, `feasible`). Failed or unverified runs are recorded in `raw_pairs.csv` with `NaN` objectives and are never dropped.
- **Host load:** CPU busy fraction sampled from `/proc/stat` during every run. Time-dependent pairs (`capped`, `equal_wall`) whose maximum busy fraction exceeds `0.25` are inadmissible for wall-time claims; they are retained and counted.

## Statistics and Decision Criteria

- **Relative gain (positive favors Arm B, the restart arm):** minimization (TSP, QAP) `(obj_A - obj_B) / max(|obj_A|, 1e-12)`; maximization (MDKP) `(obj_B - obj_A) / max(|obj_A|, 1e-12)`.
- **Per cell (`30` pairs per regime, contrast and family):** W/T/L (tie tolerance `1e-12`), mean and median gain, 95% percentile bootstrap CI of the mean (`2,000` resamples, seed `247001`), exact two-sided sign test (uncorrected), median time and evaluation ratios B/A, median cycles of Arm B, and admissible-pair count.
- **Cell verdict (margin `±0.5%`):** `superior` if `ci_low > 0.005` and `sign_p < 0.05`; `regression` if `ci_high < -0.005` and `sign_p < 0.05`; else `inconclusive`.
- **Contrast decision (H1, H2) per time-dependent regime, using all pairs:** `Supported` if at least one cell is `superior` and none is `regression`; `Not supported` if any cell is `regression`; `Inconclusive` otherwise. A `Supported` decision in a regime where fewer than half the pairs are admissible is reported as not admissible for promotion.
- **Parity decision (P):** `Holds` if every `fixed_eval` pair is an exact tie with both arms verified and Arm B executed one cycle; `Violated` otherwise.

## Limitations Fixed Before the Run

- One thread only; multi-thread restart behavior is not measured.
- The equal-time comparison against the pinned upstream RKO C++ 3.0 reference (`#275`) is not part of this study.
- Regardless of outcome, `restart_fraction = 1.0` remains the default; promotion requires independent `#115` confirmation.
