# RKO #279 / #248 Preregistered Qualification Protocol: Differential Evolution Variants

## Scope and Provenance

- **Trackers:** `#279` (RKO 3.0 scientific qualification queue) and `#248` (differential evolution over random keys, `Algorithm::De` with `Config::de_options`).
- **Core invariant:** no change to `rko-core`; DE stays opt-in and outside `DEFAULT_PORTFOLIO`; `DeOptions::default()` (greedy selection, no refinement) stays the default.
- **Benchmark driver:** `benchmarks/paper_set` (`rko-paper-set`) with `--mode single:<algo>` and the new flags `--de-metropolis on|off` and `--de-refinement on|off`.
- **Fixed settings:** `threads = 1`, `pool_size = 10`, default parameter profile, online Q-learning adaptation (the driver default) for every arm.

## Hypotheses

Each contrast compares Arm B against Arm A; positive gains favor Arm B.

1. **H1 (`metropolis_vs_greedy`):** DE with spread-scaled Metropolis selection (B) improves on greedy DE (A) by more than `+0.5%` on at least one family without regressing any family beyond `-0.5%`.
2. **H2 (`refinement_vs_greedy`):** DE with bounded best-trial RVND refinement (B) against greedy DE (A), same rule.
3. **H3 (`de_vs_brkga`):** greedy DE (B) against single BRKGA (A), same rule.
4. **H4 (`de_vs_pso`):** greedy DE (B) against single PSO (A), same rule.

## Experimental Design

- **Instance cohort (`#178` paper set, 9 digest-verified instances):** TSP `eil51`, `berlin52`, `st70`; MDKP `mknapcb1:0..2`; QAP `nug12`, `had12`, `chr12a`.
- **Regimes (reported separately):**
  - `fixed_eval`: `--total-evaluations 10000`, no time limit.
  - `equal_wall`: `--time-limit 0.1`, no evaluation cap.
- **Pairing and randomization:** `10` paired seeds (`0..9`) per `(regime, contrast, instance)`, both arms back-to-back in balanced AB/BA order generated from seed `248279` with `benchmarks.measurement.paired.randomized_order`. Total `2 × 4 × 9 × 10 = 720` pairs (`1,440` solver runs).
- **Verification and failures:** every run is independently verified by `rko-paper-set` (`verified`, `feasible`). Failed or unverified runs are recorded in `raw_pairs.csv` with `NaN` objectives and are never dropped.
- **Host load:** CPU busy fraction sampled from `/proc/stat` during every run. `equal_wall` pairs whose maximum busy fraction exceeds `0.25` are inadmissible for wall-time claims; they are retained and counted.

## Statistics and Decision Criteria

- **Relative gain (positive favors Arm B):** minimization (TSP, QAP) `(obj_A - obj_B) / max(|obj_A|, 1e-12)`; maximization (MDKP) `(obj_B - obj_A) / max(|obj_A|, 1e-12)`.
- **Per cell (`30` pairs per regime, contrast and family):** W/T/L (tie tolerance `1e-12`), mean and median gain, 95% percentile bootstrap CI of the mean (`2,000` resamples, seed `248001`), exact two-sided sign test (uncorrected), median time and evaluation ratios B/A, and admissible-pair count.
- **Cell verdict (margin `±0.5%`):** `superior` if `ci_low > 0.005` and `sign_p < 0.05`; `regression` if `ci_high < -0.005` and `sign_p < 0.05`; else `inconclusive`.
- **Contrast decision per regime:** `Not supported` if any cell is `regression`; `Supported` if at least one cell is `superior` and none is `regression`; `Inconclusive` otherwise. In `equal_wall`, a `Supported` decision with fewer than half the pairs admissible is reported as not admissible for promotion.

## Limitations Fixed Before the Run

- The mixed-strategy probability is fixed at `0.5` in `rko-core`, so pure rand/1 and pure current-to-best/1 cannot be isolated without a core change; "greedy DE" means the v3 mixed strategy with greedy selection.
- Refinement changes evaluations per generation; under `fixed_eval` the comparison is at equal evaluations, not equal time.
- One thread, one parameter profile, no continuous family, and no comparison against the pinned upstream RKO C++ 3.0 reference (`#275`).
- Regardless of outcome, DE stays opt-in and outside the default portfolio; promotion requires independent `#115` confirmation.
