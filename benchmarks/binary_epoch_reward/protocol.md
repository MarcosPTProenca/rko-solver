# Preregistered Scientific Protocol: RKO 3.0 Binary Epoch-Improvement Rewards (#279 / #241)

- **Tracker / Component:** `#279` (deferred v3 scientific qualification queue) / `#241` (RKO 3.0 binary epoch-improvement Q-learning reward, `Config::binary_epoch_reward`).
- **Status:** Experimental / unqualified opt-in mechanism. Default remains `binary_epoch_reward = false` (legacy magnitude reward).
- **Upstream Provenance:** Owner-supplied MIT-licensed RKO C++ 3.0 archive (`Program/src/lib/ql/QLearning.h`, documentation §5.2).

## 1. Hypotheses

1. **H1 (`binary_vs_magnitude_legacy`)**: Under the default 10-algorithm adaptive portfolio with legacy schedule (`progress_schedule = false`), replacing magnitude-based Q-learning rewards (`binary_epoch_reward = false`, arm A) with binary epoch-improvement rewards (`binary_epoch_reward = true`, arm B; `1` for strict improvement of algorithm-local epoch start best, `0` otherwise) improves solution quality on at least one problem family by more than the practical margin (`+0.5%`) without materially regressing any family (`< -0.5%`) in fixed-evaluation or equal-wall-time regimes.
2. **H2 (`binary_vs_magnitude_progress`)**: Under the evaluation-progress schedule (`progress_schedule = true`, where epsilon decays cleanly over fixed-evaluation budgets), `binary_epoch_reward = true` (arm B) improves solution quality over `binary_epoch_reward = false` (arm A) on at least one family without material regression on any family.
3. **H3 (`binary_vs_fixed_default`)**: The adaptive portfolio with binary epoch rewards (`adaptive = true`, `binary_epoch_reward = true`, `progress_schedule = false`, arm B) improves solution quality over the fixed offline default portfolio (`adaptive = false`, arm A) on at least one family without material regression on any family.

## 2. Experimental Matrix and Resource Limits

- **Engine:** Native Rust `rko-core` invoked via `rko-paper-set` (`--mode default`, `--profile default`, `--pool-size 10`, `--pool-replacement current`, `--prefill-mode none`, `--threads 1`). Zero changes to `rko-core` or defaults.
- **Instances (9 digest-verified `#178` instances):**
  - TSP (`EUC_2D`): `eil51`, `berlin52`, `st70`.
  - MDKP (OR-Library `mknap1`): `mknap1:0`, `mknap1:1`, `mknap1:2`.
  - QAP (QAPLIB): `nug12`, `had12`, `chr12a`.
- **Budget regimes (reported separately):**
  - `fixed_eval`: `10,000` total evaluations (`1,000` per search), `time_limit = 3600.0 s`.
  - `equal_wall`: `0.08 s` wall-clock limit, unbounded evaluations.
- **Pairing and randomization:** `10` paired seeds (`0..9`) per `(regime, contrast, instance)` in interleaved `AB`/`BA` order generated deterministically from seed `241` (`benchmarks/measurement/paired.py`). Total: `2 × 3 × 9 × 10 = 540` paired runs (`1,080` independently verified solver invocations).
- **Host load accounting:** Background host CPU busy fraction is sampled across every solver run (`benchmarks/measurement/load.py`). Pairs with maximum busy fraction `> 0.85` are flagged (`load_flagged = true`) and reported explicitly; no pair is dropped.

## 3. Primary Metrics and Decision Rules

- **Primary outcome:** Paired relative cost gain `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors candidate arm B).
- **Statistical analysis:** Per `(regime, contrast, family)` (`30` pairs per cell): median and mean relative gain, 95% bootstrap confidence interval of the mean (`2,000` resamples, seed `241`), two-sided exact sign-test `p`-value (excluding ties within `1e-12`), median wall-time ratio (`B/A`), and median evaluation ratio (`B/A`).
- **Practical margin:** `±0.5%` (`±0.005`).
- **Per-cell verdicts:**
  - `superior`: `ci_low > 0.005` and `sign_p < 0.05`.
  - `regression`: `ci_high < -0.005` and `sign_p < 0.05`.
  - `inconclusive`: otherwise.
- **Per-contrast decisions:**
  - **Supported**: at least one family cell is `superior` and zero family cells are `regression` (eligible for independent `#115` confirmation; does not auto-promote default).
  - **Not supported**: at least one family cell is `regression`.
  - **Inconclusive**: neither `Supported` nor `Not supported`.

## 4. Secondary Diagnostics: Action Diversity and Learned-State Stability

For every adaptive run (`qtable_export = true`), `rko-paper-set` summarizes the exported final `QTableSnapshot`s across all 9 adaptive algorithms in `DEFAULT_PORTFOLIO` (deterministic, zero runtime overhead in `rko-core` search loops):

- **Action diversity (`q_greedy_entropy_norm`, `q_greedy_unique_frac`, `q_greedy_self_frac`):**
  - `q_greedy_entropy_norm`: mean normalized Shannon entropy of the greedy target-state distribution `argmax_a Q(s, a)` over all states `s` in each adaptive algorithm (`0` = all states point to one target; `1` = uniform over all states).
  - `q_greedy_unique_frac`: mean fraction of distinct greedy target states out of total states.
  - `q_greedy_self_frac`: mean fraction of states whose greedy action is staying in place (`target == s`).
- **Learned-state stability (`q_policy_stability`):**
  - For each `(regime, contrast, family, arm)` and each instance, mean pairwise fraction of states across the 10 seeds (`45` seed pairs) that converge to the exact same greedy target state `argmax_a Q(s, a)`, averaged over all 9 adaptive algorithms and the 3 instances in the family (`1.0` = identical learned greedy policy across all seeds).

## 5. Failure, Exclusion, and Reporting Rules

- Every solver invocation must pass independent objective and feasibility verification (`verified = true`). Failed or unverified runs are recorded explicitly and never silently dropped.
- Per-instance wins/ties/losses tables, host provenance, load-flagged counts, and negative or inconclusive outcomes are reported without omission.
- Multiple-testing note: per-cell `p`-values are uncorrected across the 18 cells; any `Supported` cell requires independent confirmation on disjoint `#115` cohorts before default promotion.
