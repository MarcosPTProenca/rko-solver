# Preregistered Protocol: #279 / #242 Improvement-Dependent Q-Learning Exploration Schedule

## Scope and Hypothesis

Evaluate the opt-in RKO 3.0 improvement-dependent Q-learning exploration schedule (`Config::improvement_schedule = true`, implemented in `#242`) under the `#279` deferred qualification queue, with reward policy (`binary_epoch_reward = false`) and action graph (`ActionSpace::Unrestricted`) held fixed.

Under `improvement_schedule = true`, exploration starts at `epsilon = 0.95` and decays only on improving epochs (`epsilon := max(0.1, epsilon * (1 - delta))`, `delta = min((prev - cand) / |prev|, 0.1)`), while elapsed search progress governs the learning rate (`1 - 0.9 * progress`) and discount remains `0.8`.

- **H1 (`improvement_vs_legacy`)**: Enabling `improvement_schedule = true` improves solution quality over the current `main` default clock/whole-second restart schedule (`improvement_schedule = false, progress_schedule = false`) by more than `+0.5%` relative gain on at least one problem family without material regression (`< -0.5%`) on any family.
- **H2 (`improvement_vs_progress`)**: Enabling `improvement_schedule = true` improves solution quality over the progress-driven cosine-restart schedule (`improvement_schedule = false, progress_schedule = true`) under the same superiority and non-regression criteria.
- **H3 (`improvement_vs_fixed_default`)**: Enabling `improvement_schedule = true` on the adaptive default portfolio improves solution quality over the fixed offline default portfolio (`--adaptation fixed`) without material regression.

## Fixed Configuration and Benchmark Set

- Native Rust CLI driver `rko-paper-set` (`benchmarks/paper_set`) linking `rko-core`, canonical 10-algorithm portfolio (`--mode default`), `ParameterProfile::Default`, `pool_size = 10`, `pool_replacement = Current`, `prefill = false`, `binary_epoch_reward = false`, `ActionSpace::Unrestricted`, `threads = 1`.
- Nine SHA-256 verified `#178` paper-set instances:
  - TSP: `eil51`, `berlin52`, `st70`
  - MDKP: `mknap1:0`, `mknap1:1`, `mknap1:2` (`mknap1.txt`)
  - QAP: `nug12`, `had12`, `chr12a`
- Seeds: `0..9` (10 paired seeds per instance), interleaved `AB`/`BA` order generated deterministically via `benchmarks.measurement.paired.randomized_order`.
- Two strictly separate budget regimes (540 paired runs total = 1,080 solver invocations):
  - `fixed_eval`: exact `10,000` total evaluations (`1,000` per algorithm), `time_limit` unset (`3600.0 s` ceiling).
  - `equal_wall`: `0.08 s` shared wall-clock budget, `total_evaluations` unset.

## Metrics, Decision Criteria, and Run-Exclusion Rules

- Relative gain favoring candidate B (`improvement_schedule = true`):
  - Minimization (TSP, QAP): `(obj_A - obj_B) / max(|obj_A|, 1e-12)`
  - Maximization (MDKP): `(obj_B - obj_A) / max(|obj_A|, 1e-12)`
- Practical margin: `±0.005` (`±0.5%`).
- Per-(regime, contrast, family) aggregation (30 paired observations): median, mean, 95% percentile bootstrap CI (2,000 resamples, fixed seed `20260422`), exact two-sided sign-test `p`-value (uncorrected), wins/ties/losses (plus per-instance W/T/L), median wall-time ratio `time_B / time_A`, and median evaluation ratio `eval_B / eval_A`.
- Per-cell verdict:
  - **Supported**: bootstrap 95% CI lower bound `> +0.005`, sign-test `p < 0.05`, and zero verification failures.
  - **Not supported**: bootstrap 95% CI upper bound `< -0.005` and sign-test `p < 0.05`.
  - **Inconclusive**: otherwise.
- Overall contrast verdict: **Supported** if at least one family is Supported and no family is Not supported across both regimes; **Not supported** if any family is Not supported; otherwise **Inconclusive**.
- **Failure and host-load policy**: Every run records independent verification (`verified`), feasibility (`feasible`), and `/proc/stat` CPU busy fraction (`busy_fraction`). Failed or unverified runs are recorded and never silently dropped. Pairs with `max(load_a, load_b) > 0.85` are flagged and reported transparently without dropping them; equal-wall runs on a loaded host (`> 0.25` busy fraction) are explicitly documented as a limitation.
- **Default promotion**: `Config::improvement_schedule = false` remains the default regardless of pilot outcome; promotion requires independent confirmation and `#115` qualification.
