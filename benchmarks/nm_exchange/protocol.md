# RKO #279 / #246 Preregistered Qualification Protocol: Interval-Gated Nelder-Mead Exchange

## Scope and Provenance

- **Trackers:** `#279` (RKO 3.0 scientific qualification queue) and `#246` (interval-gated Nelder-Mead information exchange, `Config::nm_exchange`).
- **Core invariant:** Zero changes to `rko-core` algorithms, contracts, or defaults (`Config::nm_exchange.enabled = false`, `tau_min = 0.005`, `tau_max = 0.20`).
- **Benchmark driver:** `benchmarks/paper_set` (`rko-paper-set`), exposing `--nm-exchange on|off`, `--nm-tau-min <f64>`, and `--nm-tau-max <f64>`.

## Hypotheses

1. **H1 (`gated_vs_current_1t`):** Enabling RKO 3.0 interval-gated Nelder-Mead exchange (`tau_min = 0.005`, `tau_max = 0.20`) on the canonical 10-algorithm adaptive cooperative portfolio (`threads = 1`, `pool_size = 10`) improves solution quality by more than `+0.5%` on at least one family without regressing any family by more than `-0.5%` and without exceeding `1.05x` fixed-work runtime or falling below `0.95x` equal-wall evaluation throughput.
2. **H2 (`gated_vs_current_fixed_1t`):** The same interval-gated policy improves or preserves quality and overhead under fixed (non-adaptive) parameters, isolating exchange gating from Q-learning adaptation.
3. **H3 (`gated_vs_independent_1t`):** The gated cooperative 10-algorithm portfolio outperforms the no-cooperation independent 10-algorithm baseline (`--mode independent --nm-exchange off`) at equal total evaluation budget and equal total wall-clock budget.

## Experimental Design

- **Instance cohort (`#178` paper set, 9 digest-verified instances):**
  - TSP (minimization): `eil51`, `berlin52`, `st70`.
  - MDKP (maximization): `mknapcb1:0`, `mknapcb1:1`, `mknapcb1:2`.
  - QAP (minimization): `nug12`, `had12`, `chr12a`.
- **Budget regimes (reported strictly separately):**
  - `fixed_eval`: `10,000` total evaluations (`1,000` per algorithm).
  - `equal_wall`: `0.08 s` total wall-clock limit (`0.008 s` per algorithm in `independent` mode).
- **Pairing and randomization:** `10` paired seeds (`0..9`) per `(regime, contrast, instance)` executed back-to-back in balanced interleaved `AB`/`BA` order generated from fixed seed `246279`. Total: `3 × 2 × 9 × 10 = 540` pairs (`1,080` solver runs).
- **Verification and failure handling:** Every run is verified independently by `rko-paper-set` (`verified` and `feasible`). Failed or unverified runs are recorded in `raw_pairs.csv` and never silently dropped.
- **Host load telemetry:** CPU busy fraction is sampled via `/proc/stat` during every arm execution. Both the `#230`/`#279` calm-host admissibility threshold (`0.25` for `equal_wall`) and the high-load flag (`0.85`) are recorded and reported without dropping pairs.

## Statistics and Decision Criteria

- **Relative gain (`rel_gain`, positive favors Arm B):**
  - Minimization (TSP, QAP): `(obj_A - obj_B) / max(|obj_A|, 1e-12)`.
  - Maximization (MDKP): `(obj_B - obj_A) / max(|obj_A|, 1e-12)`.
- **Per-cell statistics (`30` pairs per `(regime, contrast, family)`):** W/T/L counts (tie tolerance `1e-12`), mean and median `rel_gain`, 95% percentile bootstrap CI (`2,000` resamples, deterministic seed `246001`), exact two-sided sign-test `p`-value (uncorrected), median `Time B/A`, and median `Eval B/A`.
- **Per-cell verdict (practical margin `±0.5%`):**
  - `superior`: `ci_low > 0.005` and `sign_p < 0.05`.
  - `regression`: `ci_high < -0.005` and `sign_p < 0.05`.
  - `inconclusive`: otherwise.
- **Contrast-level verdict:**
  - `Supported`: at least one cell is `superior`, zero cells are `regression`, and (for `gated_vs_current_*`) every fixed-work cell has `median_time_ratio <= 1.05` and every equal-wall cell has `median_eval_ratio >= 0.95`.
  - `Not supported`: at least one cell is `regression`, or (for `gated_vs_current_*`) any overhead bound is breached without a compensating `superior` cell.
  - `Inconclusive`: otherwise.

## Known Scope Boundaries and Limitations

- `SearchReport` in `rko-core` does not currently export per-worker `ExchangeStats`; keeping zero `rko-core` changes means exchange-trigger counts are not recorded in this slice and remain a follow-up if promotion is ever warranted.
- Equal-wall runs executed on a loaded host (`busy > 0.25`) are labeled inadmissible for wall-time promotion claims and retained transparently.
- Regardless of outcome, `Config::nm_exchange.enabled = false` remains the default until independent `#115` confirmation.
