# Changelog

Candidate entries describe source changes, not proof of an index upload. Published
versions must be verified against their tag, manifest and package-index metadata.

## Unreleased

### Added

- Scientific qualification campaign for `#245` (RKO 3.0 bounded per-worker elite-pool improvement credit `Config::pool_credit`) under the `#279` deferred qualification queue: adds `benchmarks/pool_credit/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `worker_shares.csv`, `credit_vs_loao.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_pool_credit_campaign.py`), and `--pool-credit on|off` plus compact `pool_credit` audit JSON (`benchmarks/paper_set/src/pool_credit_json.rs`) on `rko-paper-set`, with zero `rko-core` runtime changes. Across 540 independently verified paired runs (TSP `eil51`/`berlin52`/`st70`, MDKP `mknapcb1:0..2`, QAP `nug12`/`had12`/`chr12a`; 10 paired seeds; fixed-evaluation `10,000` and equal-wall `0.08 s` regimes separately; 1-thread adaptive, 4-thread adaptive, and 1-thread fixed portfolios): single-thread fixed-work trajectory parity is `180/180` (`100%`) and quality shows zero material regressions (`18/18` cells inconclusive), but all three contrasts are **Not supported** because (1) `pool_credit.final_best` matches `PortfolioResult::best_cost` in only `252/540` (`46.7%`) runs (when a search stops with a better local incumbent not yet published to the shared pool, the ledger cannot reconstruct the portfolio global best even though internal pool-ledger chaining and gain conservation hold with `0` dropped events), and (2) on the loaded host (`median busy = 1.000`, `493/540` pairs `> 0.85`), overhead ratios exceeded the `±5%` bound in several cells (`0.947x`–`1.115x` fixed-work time, `0.913x`–`1.072x` equal-wall evaluations). Juxtaposition with committed `#191` leave-one-out ablations confirms pool-credit share is descriptive publication bookkeeping rather than causal attribution (e.g., `SA` holds `77.3%`–`100.0%` share on QAP/MDKP while `loao_no_sa_vs_coop` is inconclusive, whereas `ILS` holds `22.2%` on equal-wall QAP yet dropping `ILS` causes a `-2.62%` regression). `Config::pool_credit = false` remains the default (issues 279, 245).
- Sealed decoder confirmation (#179) under `benchmarks/confirmation_study/`: the evolved TSP decoder, a 2-opt heuristic, beat the seed decoder and random edits at equal evaluations; Knapsack was inconclusive. No default changes.
- Research spike for decoder-based multiobjective search under `benchmarks/multiobjective/` (`rko-multiobjective` crate outside the root Cargo workspace): biobjective knapsack decoder and independent verifier, fixed weighted-sum and augmented Tchebycheff runs of the unchanged `rko-core` under one evaluation budget, an external bounded nondominated archive, an unvalidated NSGA-II reference arm, a tiny exact oracle and a preregistered `protocol.md`. No change to the core, CLI, IR schema or defaults and no performance claim; qualification is deferred (issue 413).
- Stage 1 research on lower-precision random keys under `benchmarks/key_precision/` (`protocol.md`, `run_study.py`, a standalone `rko-key-precision` package, raw CSVs, figure and `report.tex`, `tests/test_key_precision.py`): read-only `f32`/`u24`/`u32`/`u16` views over paper-set instances and isolated kernels over packed arrays. `rko-core`, its API, defaults and the `f64` path are unchanged; no solver performance or quality claim. `u32` views changed no decoded solution and `f32` views did (`rat783`); the preregistered `u32` kernel speed pass traces to a conditional move the compiler emitted only for `u32`, so the recommendation is to retain `f64` and not start stage 2 (issue 414).
- Scientific qualification campaign for `#240` (RKO 3.0 adjacent feasible parameter-grid Q-learning action graph) under the `#279` deferred qualification queue: adds `benchmarks/adjacent_qlearning/` (`protocol.md`, `run_campaign.py`, `report.py`, `graph_stats.csv`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_adjacent_qlearning_campaign.py`), and `--action-space unrestricted|adjacent` plus the `graph-stats` microbenchmark subcommand on `rko-paper-set`. Deterministic graph construction across all 9 adaptive algorithms in `DEFAULT_PORTFOLIO` reduces payload bytes to `0.65x`–`0.91x` and median build time to `0.15x`–`0.64x` (e.g., `Sa` 324 states: `103,680 -> 82,080` bytes, `1,310.0 -> 197.8 us` on a loaded host) with `0` isolated states and `1` connected component per algorithm. Across 360 independently verified paired optimization runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation `10,000` and equal-wall `0.08 s` regimes separately), both contrasts (`legacy_sched` and `progress_sched`) are **Inconclusive**. Limits: `legacy_sched` runs at `epsilon = 1`, so it never exploits learned values; equal-wall `progress_sched` TSP has a 95% interval below zero (`-2.32%` mean, sign `p = 0.58`) and fixed-evaluation `legacy_sched` QAP has 8 wins and 20 losses (uncorrected `p = 0.036`). `ActionSpace::Unrestricted` remains the default and `ActionSpace::Adjacent` remains opt-in (issues 279, 240).
- Scientific qualification campaign for `#241` (RKO 3.0 binary epoch-improvement Q-learning rewards, `Config::binary_epoch_reward`) under the `#279` deferred qualification queue: adds `benchmarks/binary_epoch_reward/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_binary_epoch_reward_campaign.py`), and `--binary-epoch-reward on|off`, `--progress-schedule on|off`, and `--qtable-summary on|off` (plus `qtable_metrics.rs`) on `rko-paper-set`, with zero `rko-core` runtime changes. Across 540 independently verified paired runs (TSP `eil51`/`berlin52`/`st70`, MDKP `mknap1:0..2`, QAP `nug12`/`had12`/`chr12a`; 10 paired seeds; fixed-evaluation `10,000` and equal-wall `0.08 s` regimes separately; `binary_vs_magnitude_legacy`, `binary_vs_magnitude_progress`, and `binary_vs_fixed_default`), all three contrasts are **Inconclusive** under the preregistered rules, and the reward remains unqualified: under the legacy schedule every action in these sub-second runs is chosen uniformly at random, so `binary_vs_magnitude_legacy` is an A/A comparison and `binary_vs_fixed_default` does not involve the reward; under the progress schedule fixed-evaluation costs match in `89/90` pairs and equal-wall differences are not separable from timing noise; the diversity and stability metrics do not discriminate the two rewards; `162/540` pairs were host-load flagged and recorded explicitly. `binary_epoch_reward = false` remains the default and binary rewards remain opt-in (issues 279, 241).
- Scientific qualification campaign for `#242` (RKO 3.0 improvement-dependent Q-learning exploration schedule via `Config::improvement_schedule`) under the `#279` deferred qualification queue: adds `benchmarks/improvement_schedule/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_improvement_schedule_campaign.py`), and `--improvement-schedule on|off` / `--progress-schedule on|off` on `rko-paper-set`, with zero `rko-core` runtime changes. Across 540 independently verified paired runs (TSP `eil51`/`berlin52`/`st70`, MDKP `mknap1:0..2`, QAP `nug12`/`had12`/`chr12a`; 10 paired seeds; fixed-evaluation at 10,000 evaluations and equal-wall-time at 0.08s separately; binary epoch reward off and action graph held fixed), all three contrasts (`improvement_vs_legacy`, `improvement_vs_progress`, and `improvement_vs_fixed_default`) are **Inconclusive** across all 18 regime/contrast/family cells. Limits: the legacy baseline runs at `epsilon = 1` (uniform random actions) for runs this short; `improvement_vs_progress` also changes the reward function; and `improvement_vs_fixed_default` changes adaptation as well as the schedule. On fixed-eval TSP vs `fixed_default`, the adaptive portfolio with `improvement_schedule` leans negative (`-2.744%` mean, 95% CI `[-4.856%, -0.720%]`, `11W/0T/19L`, sign `p = 0.2005`, wall time `1.234x`), which cannot be attributed to the schedule alone; `148/540` pairs exceeded the `0.85` host-load flag and are reported transparently. `Config::improvement_schedule = false` remains the default (issues 279, 242).
- Scientific qualification campaign for `#243` (RKO 3.0 versioned `RKO-QTABLE 1` import/export warm-start via `Config::qtable_import` and `Config::qtable_export`) under the `#279` deferred qualification queue: adds `benchmarks/qtable_warmstart/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_qtable_warmstart_campaign.py`), and `--qtable-import`, `--qtable-export-path`, `--progress-schedule`, and `qtable_io` timing on `rko-paper-set` (`benchmarks/paper_set/src/qtable_io.rs`) with zero `rko-core` runtime changes. Across 540 independently verified paired runs on strictly disjoint training (`eil51`, `mknapcb1:0`, `nug12`; 20,000 evaluations, 19.6–19.7 KB snapshots, 0.346–0.492 ms export I/O) and confirmation cohorts (TSP `berlin52`/`st70`/`kroA100`, MDKP `mknapcb1:1..3`, QAP `had12`/`chr12a`/`tai12a`; 10 paired seeds; fixed-evaluation at 10,000 evaluations and equal-wall at 0.08 s separately; isolated `single:brkga`), all three contrasts (`warm_in_family_vs_cold`, `warm_cross_family_vs_cold`, `warm_in_family_vs_fixed`) are **Inconclusive** across all 18 cells, with median snapshot import I/O overhead of `0.145`–`0.401 ms` (not charged to the equal-wall budget). No cross-family regression was detected, but the intervals span several percent and cannot rule one out; training changed only 21–63 of 729 Q-values per snapshot, so the warm-start treatment is weak. `Config::qtable_import = None` and `Config::qtable_export = false` remain the defaults (issues 279, 243).
- External baselines and cooperative portfolio ablation study under `benchmarks/external_baselines/` (`protocol.md`, `solvers.py`, `run_study.py`, `report.py`, `calibration.csv`, `raw_pairs.csv`, `summary.csv`, `external_baselines.csv`, `anytime.csv`, `manifest.json`, `paired_differences.svg`, `anytime_curves.svg`, `report.tex`) with offline unit tests (`tests/test_external_baselines_study.py`), `--mode single:<algo>` / `drop:<algo>` / `independent` and `--history-limit` on `rko-paper-set`, and zero `rko-core` runtime changes. Across 1,260 independently verified confirmation pairs (disjoint calibration/confirmation cohorts on TSP, MDKP, QAP; `fixed_eval = 9,990` and `equal_wall = 0.10s`) plus external TSP 2-opt, QAP Taillard RoTS, MDKP HiGHS MILP (`scipy 1.18.1`), and pinned `#230` C++ v2/v3 references: cooperation beats `independent` on fixed-eval TSP (`-3.62%`, `p = 0.043`) and `multistart` everywhere, but calibrated `best_single` beats the 10-algorithm portfolio on TSP (`+47.5%` fixed-eval, `+23.8%` equal-wall) and fixed-eval QAP (`+4.92%`), and `drop:ipr` improves equal-wall TSP (`+2.41%`) while `drop:ils` regresses equal-wall QAP (`-2.62%`). Go/no-go verdict: **GO for `#121` (bounded coordination/reallocation) before `#122`–`#124`** (issue 191).
- Scientific qualification campaign for the integrated RKO v3-capable portfolio under `benchmarks/v3_portfolio/` (`protocol.md`, `run_campaign.py`, `report.py`, `summary.csv`, `raw_pairs.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_v3_portfolio_campaign.py`), and `--mode single:<algo>` on `rko-paper-set` with zero `rko-core` runtime changes. Across 1,350 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; `fixed_eval`, `equal_wall_1t`, and `equal_wall_4t` regimes; 4 leave-one-component-out ablations plus `fixed_default` and `single_brkga` baselines) synthesized with the pinned `#230` RKO C++ 3.0 reference, `integrated_vs_default` is **Inconclusive** (leaning negative on fixed-eval TSP; the leave-one-out estimate for removing `ParameterProfile::V3` is positive there but its interval includes zero, so the cause is not established), while `v3_integrated` is superior to `single_brkga` at equal wall time on TSP (`+10.11%`) and QAP (`+4.20%`) and regresses vs `single_brkga` and `fixed_default` on fixed-eval TSP. All v3 components remain opt-in and existing `Default` settings remain unchanged (issue 268).
- Scientific qualification campaign for `#233` (RKO 3.0 bounded Nelder–Mead cooperative evaluation budget) under the `#279` deferred qualification queue: adds `benchmarks/nm_budget/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_nm_budget_campaign.py`), and `--nelder-mead-budget legacy|dim|N` on `rko-paper-set`. Across 540 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation at 10,000 evaluations and equal-wall at 0.08s separately), all three contrasts (`dim` vs `legacy`, `cap20` vs `legacy`, and `dim` vs `cap20`) are **Inconclusive**. The study gives no MDKP information (all pairs tie on the small `mknap1` instances) and its runs came from a mostly loaded host; `report.tex` lists these limitations. `nelder_mead_budget = None` remains the default and bounded caps remain opt-in (issues 279, 233).
- Scientific qualification campaign for `#234` (RKO 3.0 sorted-rank block reversal in shaking) under the `#279` deferred qualification queue: adds `benchmarks/shake_moves/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_shake_moves_campaign.py`), and `--shake-moves classic|rank_block:<N>|rank_block:half` on `rko-paper-set`. Across 540 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation at exact 10,000 evaluations and equal-wall at 0.08s separately), all three contrasts (`block4` vs `classic`, `half` vs `classic`, and `half` vs `block4`) are **Inconclusive** (against `classic`, median fixed-work time ratios are `1.012`–`1.238` and median equal-wall evaluation ratios `0.964`–`0.996`, without intervals; MDKP pairs on the small `mknap1` instances almost all tie). `ShakeMoves::Classic` remains the default and `RankBlockReversal` remains opt-in (issues 279, 234).
- Scientific qualification campaign for `#235` (RKO 3.0 sampled swap neighborhood `SwapNeighborhood::Sampled`, capped at `min(n(n-1)/2, 20n)`) under the `#279` deferred qualification queue: adds `benchmarks/swap_neighborhood/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_swap_neighborhood_campaign.py`), and `--swap-neighborhood exhaustive|sampled` / `--ls-strategy 1|2` flags on `rko-paper-set`. Across 360 independently verified paired runs (active-sampling TSP `eil51`/`kroA100`/`ch150` and MDKP `mknapcb1:0..2` with `n >= 51`, plus QAP `nug12`/`nug14`/`nug20` small-dimension `n <= 41` parity control; 10 paired seeds; fixed-evaluation and equal-wall-time regimes separately), both contrasts (`sampled_vs_exhaustive_s1` and `sampled_vs_exhaustive_s2`) are **Inconclusive** (all 180 fixed-eval pairs tie, so that regime gives no evidence on the sampled neighborhood; all 60/60 fixed-eval QAP parity pairs are identical; per-cell p-values are uncorrected; equal-wall `ls_strategy = 1` leans negative on MDKP `-0.862%`, `p = 0.016`, while `ls_strategy = 2` leans positive on TSP median `+2.435%` and MDKP median `+0.506%` with CIs spanning zero). `SwapNeighborhood::Exhaustive` remains the default and `SwapNeighborhood::Sampled` remains opt-in (issues 279, 235).
- Scientific qualification campaign for `#236` (RKO 3.0 Lorenz/logistic chaotic local search `ChaosLS` via `Config::chaos_local_search`) under the `#279` deferred qualification queue: adds `benchmarks/chaos_local_search/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_chaos_local_search_campaign.py`), and `--chaos-local-search on|off` on `rko-paper-set`. Across 360 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation at 10,000 evaluations and equal-wall-time at 0.08s separately; both adaptive and fixed portfolios), both contrasts (`chaos_vs_off_adaptive` and `chaos_vs_off_fixed`) are **Inconclusive**, with lower equal-wall evaluation throughput on the instances where the operator runs (`0.821x`–`0.846x` on MDKP, `0.917x`–`0.950x` on QAP). A review diagnostic showed that `ChaosLS` never executed on the three TSP instances, so those rows neither support nor refute the hypotheses. `chaos_local_search = false` remains the default and `ChaosLS` remains opt-in (issues 279, 236).
- Scientific qualification campaign for `#237` (RKO 3.0 RVND orchestration options: `RvndOrder::Random`, `max_sweeps = Some(20)`, and `include_nelder_mead = false`) under the `#279` deferred qualification queue: adds `benchmarks/rvnd_orchestration/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_rvnd_orchestration_campaign.py`), and `--rvnd-order fixed|random` / `--rvnd-max-sweeps none|<N>` / `--rvnd-inline-nm on|off` flags on `rko-paper-set`. Across 720 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation `10,000` and equal-wall `0.08 s` regimes separately), `random` alone (**Supported**: fixed-work QAP `+2.914%`, 95% CI `[+0.756%, +5.238%]`, `p = 0.0192`, no material regression) and `no_nm` alone (**Supported**: equal-wall QAP `+1.638%`, 95% CI `[+0.779%, +2.586%]`, `p = 0.0004`, no material regression) qualify for independent `#115` confirmation; `cap20` alone is **Inconclusive**; and combined `v3_rvnd` is **Not supported** because it materially regresses equal-wall TSP (`-4.211%`, 95% CI `[-6.433%, -1.715%]`, `p = 0.0014`) despite improving equal-wall QAP (`+2.161%`, `p = 5.7e-6`). The `random` result does not survive a post-hoc Holm adjustment over the 24 cells, the 20-sweep cap almost never bound (so `cap20` is essentially untested) and inline Nelder-Mead was never reached on the TSP instances. All options remain opt-in and `RvndOptions::default()` remains unchanged (issues 279, 237).
- Scientific qualification campaign for `#238` (RKO 3.0 sparse geometric-skipping blending crossover kernel and 1% mutation rate) under the `#279` deferred qualification queue: adds `benchmarks/blend_crossover/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_blend_crossover_campaign.py`), and `--blend-kernel dense|sparse` / `--blend-mutation-rate RATE` flags on `rko-paper-set`. Across 960 independently verified paired runs spanning small and larger dimensions (TSP `eil51`/`berlin52`/`st70`/`a280`, MDKP `mknap1:0..2`/`mknapcb1:0`, QAP `nug12`/`had12`/`chr12a`/`nug20`; 10 paired seeds; fixed-evaluation `10,000` evaluations and equal-wall `0.08 s` regimes separately), all four contrasts (`sparse_vs_dense_p02`, `sparse_vs_dense_p01`, `p01_vs_p02_dense`, and `v3_blend_vs_legacy`) are **Inconclusive** under the preregistered `±0.5%` practical margin and two-sided sign test (`p < 0.05`), and sparse geometric skipping does not improve equal-wall evaluation throughput (`0.926x`–`0.994x`). All options remain opt-in and `BlendKernel::Dense` with `mutation_rate = 0.02` remain the defaults (issues 279, 238).
- Scientific qualification campaign for `#239` (RKO 3.0 reflected-boundary operator `Boundary::Reflect` vs legacy `Boundary::Reject`) under the `#279` deferred qualification queue: adds `benchmarks/reflected_boundary/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_reflected_boundary_campaign.py`), and `--boundary reject|reflect` / `--mode pso` flags on `rko-paper-set`. Across 540 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation `10,000` and equal-wall `0.08 s` regimes separately; isolated adaptive PSO, isolated fixed PSO, and the default 10-algorithm adaptive portfolio), all three contrasts are **Inconclusive** (isolated PSO fixed-work time `1.002x`–`1.201x` and equal-wall evaluation throughput `0.778x`–`1.019x`; background host load exceeded `0.85` on most pairs and is recorded explicitly). `Boundary::Reject` remains the default and `Boundary::Reflect` remains opt-in (issues 279, 239).
- Scientific qualification campaign for `#232` (RKO 3.0 random elite-pool prefill and equal-cost collision handling) under the `#279` deferred qualification queue: adds `benchmarks/prefill_collision/` (`protocol.md`, `run_campaign.py`, `report.py`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, `report.tex`), offline unit tests (`tests/test_prefill_collision_campaign.py`), and `--prefill-mode none|keep|v3` / `--prefill-retries` flags with initialization evaluation accounting on `rko-paper-set`. Across 540 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; fixed-evaluation and equal-wall-time regimes separately), all three contrasts (`keep` vs `none`, `v3` vs `none`, and `v3` vs `keep`) are **Inconclusive** (`v3` averages `0.1`–`0.6` collision re-evaluations per run and leans slightly negative on equal-wall TSP). All options remain opt-in and `prefill = false` / `PrefillCollision::Keep` remain the defaults (issues 279, 232).
- `rko-evolve` gets the tooling of the registered native sealed confirmation: `random-edit` (the control arm), `study-freeze`, `study-cohort` (seeded generator with fixed references), `study-run` (one-time resumable collector), `study-status` and `study-report` (sign test, bootstrap interval, Holm, CSV, SVG and LaTeX). `docs/confirmation-study.md` lists the choices made where the protocol is silent. No study was run, no seed was drawn and no quality claim is made (issue 179).
- Opt-in bounded diversity-guided restart archive in `rko-core` (`rko_core::engine::{RestartArchive, RestartArchiveOptions, ArchiveRetention, ArchiveRetrieval, ArchiveStats}`, `Config::restart_archive`, `PortfolioResult::restart_archive`) and `--restart-fraction` / `--restart-archive-retention` / `--restart-archive-retrieval` / `--restart-archive-capacity` flags on `rko-paper-set`: retains per-run entry- and byte-bounded evaluated vectors across `#247` restart cycles with `TopK` and `QualityDiversity` retention, `QualitySparsity` (`w * quality_rank + (1 - w) * sparsity_rank`), `TopQuality`, and `Uniform` retrieval reusing `#269` `KeyMetric`, bounded recent-ID filtering, seeded `exploration_prob` fallback, and fresh `Seeding` evaluation without hidden evaluations or cross-run leakage. Disabled by default with zero allocation and bit-for-bit legacy parity; rejects enabling without `restart_fraction < 1.0`. No performance or quality claim; full multi-family qualification remains in issues 271, 279, and 115 (issue 271).
- `rko-evolve submit` accepts `--provider` and `--temperature` and records them in the journal, as `unknown` when not declared; older journals read the same way. `docs/confirmation-study.md` lists what a native sealed confirmation still needs. No study was run and no quality claim is made (issue 179).
- Public gate cohorts in `benchmarks/gate/public_set.py`: 15 pinned instances in each of `test` and `confirmation` for `paper-tsp`, `paper-qap` and `paper-mdkp`, without changing the 53-instance #178 set. `rko-paper-set` reports the winning keys and a data fingerprint and gains a `verify` command, which the gate runs with the baseline binary. No performance or quality claim (issue 389).
- `architecture.toml` and `tools/architecture_gate.py`, a versioned architecture contract checked locally and in the `quality-gate` CI job: allowed dependencies and layer direction from `cargo metadata --locked`, files compiled from another package from `rustc` dep-info with reviewed exceptions, isolation of `research/` and `benchmarks/`, and reader, decoder, objective and verifier boundaries of problem packages proven by compiling each one alone. Unused entries fail. No runtime, API or search behavior change (issue 391).
- Opt-in vector-guided Nelder-Mead elite pair selection in `rko-core` (`rko_core::operators::{NmPairSelector, NmSelectionTrace, NmCallStats}`, `Config::nm_pair_selector`, `Search::with_nm_pair_selector`, `NelderMead::last_call_stats`) and `--nm-pair-selector` on `rko-paper-set`: supports `Default` (delegating directly to `PoolPolicy` with bit-for-bit baseline parity), `Complementary(metric)` (nearest strictly better elite `a` plus better-half elite `b` maximizing `min(d(x, b), d(a, b))`), and `NearestBetterPair(metric)` (two nearest distinct strictly better elites) reusing read-only `KeyMetric` views over lock-free `Pool::top` snapshots with deterministic tie-breaking (cost then index) and explicit fallbacks for degenerate/small/all-worse/zero-norm pools. Rejects a non-default selector when no search of the portfolio runs Nelder-Mead. Preserves existing blending, `#233` subbudget, `#246` exchange gating, defaults, and golden runs. No performance or quality claim; full multi-family scientific qualification remains in issues 270, 279, and 115 (issue 270).
- `benchmarks/paper_set/reference_gap.py` runs the whole #178 paper set at a size-scaled budget (`1000 * n` evaluations, seeds 0-9) and reports the reference gap per instance, marking unknown references, infeasible results and failures. Adds the 30 `mknapcb1` best-known values from the digest-pinned OR-Library `mkcbres.txt`. `rko-paper-set` now compares costs before reporting an infeasible MDKP result as `verified`. A descriptive report, not a qualification (issue 178).
- Random-key decoder landscape and phenotype redundancy diagnostic study under `benchmarks/landscape/` (`protocol.md`, `metrics.py`, `run_diagnostics.py`, `report.py`, `summary.csv`, `init_neutrality.csv`, `decision_matrix.csv`, `metric_comparison.svg`, `report.tex`) with offline counterexample unit tests (`tests/test_landscape_diagnostics.py`) and zero `rko-core` runtime changes. Establishes the VG-RKO Phase 0 decision matrix for #269–#272 (`NO-GO` for cyclic TSP tours; `threshold_hamming` for MDKP; `kendall_rank` for QAP; `norm_l2` for continuous controls), confirms uniform cosine concentration near 0.75, documents 80.0% small-step neutrality on MDKP, and proves opposition starts halve symmetric TSP tour coverage (`0.50` vs `1.00`) (issue 190).
- Scientific qualification campaign for RKO 3.0 elite pool replacement policies (`current` vs `rank` and `rank_cosine`) under `benchmarks/replacement_policy/` (`protocol.md`, `run_campaign.py`, `report.py`, `summary.csv`, `raw_pairs.csv`, `paired_differences.svg`, `report.tex`) and `--pool-size`, `--pool-replacement`, `--time-limit` flags on `rko-paper-set`. Across 720 independently verified paired runs (TSP, MDKP, QAP; 10 paired seeds; capacities 10 and 20; fixed-evaluation and equal-wall regimes separately), both `rank` and `rank_cosine` are **Inconclusive** (`rank` is identical to `current` at fixed evaluations; `rank_cosine` leans negative on TSP at capacity 20). Both remain opt-in and `current` remains the default (issue 274).
- Native Rust `#178` paper benchmark set under `benchmarks/paper_set/` (`rko-paper-set` crate outside the root Cargo workspace, statically linking `rko-core`, zero external dependencies) covering TSPLIB `EUC_2D` (TSP), OR-Library `mknap1`/`mknapcb` (MDKP), and QAPLIB `.dat`/`.qap` (QAP) with independent verifiers, pinned SHA-256 digest catalog (`benchmarks/paper_set/catalog.py`) with explicit provenance and zero committed instance files, and offline pytest integration tests (`tests/test_paper_set.py`). No performance or quality claim (issue 178).
- Native Rust multi-family non-inferiority promotion gate under `benchmarks/gate/` (`rko-gate` crate outside the root Cargo workspace, statically linking `rko-core`, zero external dependencies) covering `knapsack`, `rastrigin`, `ackley`, `rosenbrock`, `tsp`, `mdkp`, and `qap` across frozen disjoint `calibration`/`test`/`confirmation` cohorts, preserving `knapsack,rastrigin` as the default family selection. `python3 -m benchmarks.gate.run` compares baseline and candidate binaries or revisions with paired seeds and equal evaluations, re-scores witnesses with the baseline binary, fails closed on mismatched work or instances, freezes margins before the trials, requires 15 instances per family unless marked as a non-qualifying smoke run, can run the public #178 instances, and writes raw rows with provenance. The Python `benchmarks/engines/gate.py` is now documented as frozen research. No default change and no performance claim (issue 115).

## 0.1.0 - 2026-12-29 — native Rust CLI release candidate

This is the first candidate of the Rust-only product: the `rko` command, the `rko-knapsack` and `rko-tsp` example problems and the `rko-core` library at the revision that builds the archive. It was published on 2026-12-29 as the unsigned GitHub [pre-release `rko-v0.1.0`](https://github.com/MarcosPTProenca/rko-solver/releases/tag/rko-v0.1.0) for Linux x86_64, built from `f9bceda`; nothing is in a package registry (issue 108). It breaks the 0.3 Python prerelease line and is not a continuation of it. Read the [migration guide](docs/migration.md) before moving any Python or C++ code.

### Removed (breaking)

- The Python package `rko-solver` and everything that existed only for it: the Python search engine, callbacks, NumPy block objectives, Numba support, PyO3 bindings, wheels, engine selection, the C++ engine as a selectable backend, model frontends, the private service and the Python Self-Evolve. The last revision with them is `284653b`; published prereleases stay on PyPI. `benchmarks/` is frozen research that runs against that revision (issue 356). Each removed interface has its replacement in the [interface map](docs/migration.md#interface-map): `RKO(...)` becomes a problem package or `rko_core::engine::run_portfolio`; `engine=` and `execution=` are gone; `initial_keys`, `max_evaluations`, `n_jobs` and `random_state` become `Config` fields.

### Changed

- README and documentation describe the Rust-only product; [the migration guide](docs/migration.md) maps the 0.3 Python and C++ interfaces to their replacements. Measurement and design pages are kept as historical records (issue 356).
- The pinned C++ v2.0 reference and its adapter moved from `engines/cpp` to `research/cpp-reference`, outside the Cargo workspace and CI. Building RKO needs no C++ compiler (issue 356).
- Default parameters, online grids and the default portfolio of every algorithm are now in `rko_core::presets`. Seeded runs of all 32 frozen cases reproduced the Python package's Rust-engine results bit for bit when ported.

### Added

- Opt-in vector-guided IPR endpoint selection in `rko-core` (`rko_core::mh::ipr::{KeyMetric, IprEndpointSelector}`, `IprOptions::endpoint_selector`) and `--ipr-strategy` / `--ipr-selector` flags on `rko-paper-set`: supports `Random` (default, delegating directly to `Pool::sample_pair` with bit-for-bit baseline parity), `NearestBetter(metric)` (intensification over strictly better distinct elites), and `FarthestBetterHalf(metric)` (diversification over the better half of cost ranks) using read-only `NormL2`, `RawCosine`, `KendallRank`, and `ThresholdHamming` views over lock-free `Pool::top` snapshots with explicit fallbacks for `n < 2`, zero-norm cosine, and non-discriminative all-zero distances. Rejects non-random selectors when no IPR search is present; preserves existing defaults and golden runs. No performance or quality claim; full multi-family scientific qualification remains in issues 269, 279, and 115 (issue 269).
- Opt-in versioned RKO 3.0 parameter profile (`rko_core::presets::ParameterProfile::{Default, V3}`, `spec_for_profile`, `spec_with_override`, `portfolio_for_profile`) with `ActionSpace::Adjacent` online grids and explicit rejection of unsupported methods (`MultiStart`, adaptive `EILS`), preserving existing defaults and golden runs bit-for-bit; accompanied by `--profile`, `--adaptation`, and `--time-limit` on `rko-paper-set` and the preregistered #267 paired qualification campaign under `benchmarks/v3_profile/` (360 independently verified pairs across TSP, MDKP, and QAP in equal-evaluation and equal-wall regimes). Both adaptive and fixed-offline `V3` profiles are **Inconclusive** (leaning negative on fixed-eval TSP); `V3` remains opt-in and `Default` remains the default (issue 267).
- [Scientific qualification protocol](docs/scientific-qualification.md) with a PR section template and a LaTeX skeleton: hypothesis first, the #178 benchmark set, the current `main` as baseline, equal evaluation budget and equal wall time assessed separately, at least ten paired seeds in randomized AB/BA order, instance-level intervals, sign tests and practical margins. `tools/scientific_claim_gate.py` requires every pull request, except Dependabot's, to declare `Scientific claim: none` or `yes`, and a `yes` claim must name existing protocol, experiment, table, plot and report files. It is a presence check only and makes no performance claim (issue 177).
- Native scaffolded CLI (`examples/native-knapsack`, `examples/native-tsp`, and `rko new` templates) now accepts opt-in `--algorithms LIST`, `--adaptation fixed|adaptive`, and `--pool-size N` flags on `solve`, backed directly by `rko_core::mh::Algorithm`, `rko_core::presets::spec`, and `Config::pool_size`, recording effective portfolio, adaptation mode, and pool size in the JSON report while preserving existing defaults when omitted and rejecting invalid values with exit code 2 (issue 362).
- Generalized experimental `rko-evolve` (`engines/rust/rko-evolve`) to support arbitrary external native Rust problem packages following the `rko new` contract (such as `examples/native-tsp`) in addition to `examples/native-knapsack`: parameterized `Containerfile` (`PACKAGE_DIR`, `PACKAGE_BIN`) builds an immutable `/opt/rko/bin/verifier` binary from untouched package sources at image build time; `Runner::verify` runs isolated verification against that binary; campaign configuration accepts `family`, `objective_direction` (`"minimize"` / `"maximize"`), optional positive per-instance `references`, and optional `decoder_contract` without leaking references into proposer requests. Existing Knapsack campaigns and exact DP references remain unchanged. No performance or scientific-superiority claim (issue 361).
- Repository-only measurement harness `benchmarks/measurement` now randomizes and balances the AB/BA order, excludes unequal work from the ratio, samples `/proc/stat` per CPU, records provenance, runs native commands as arms (`python3 -m benchmarks.measurement.run`) and has null and known-effect tests in CI. No product change and no performance claim (issue 176).
- Experimental opt-in `"AILS2"` algorithm (`Algorithm::Ails2` in `rko-core`; not in `Algorithm::all()` or default portfolios) adds RKO 3.0 Adaptive Iterated Local Search II over random keys (`Program/src/mh/AILS2.h`, inspired by Maximo, Cordeau and Nascimento, EJOR 2024): three perturbation operators (sorted-order block, scatter, pairwise swaps) with per-operator intensity adaptation toward target broken-adjacency distance `d_beta` clamped to `[0.01, 0.50]`, adaptive local-optimum threshold acceptance (`eta`, EMA `f_bar`), reference vs. best separation, five-window stagnation restart with explicit elite pool read and fallback to `best`, optional Q-learning over `(d_beta, eta, gamma)`, and gated Nelder-Mead exchange when enabled. No performance or solution-quality claim; qualification remains in issue 279 (issue 253).
- Experimental opt-in `"ALNS"` algorithm (`Algorithm::Alns` in `rko-core`; not in `Algorithm::all()` or default portfolios) adds RKO 3.0 Adaptive Large Neighborhood Search over random keys (`Program/src/mh/ALNS.h`, Ropke and Pisinger 2006) alongside existing `LNS`: four destroy operators (random, related, circular segment, elite-pool diff with random fallback), three repair operators (greedy order-7 Farey sample, random, elite-pool copy with random fallback), adaptive roulette-wheel weights (33/9/13/0 scores, 50-iteration segments, 0.1 reaction, 0.05 floor), selective RVND intensification, relative-temperature EMA Metropolis acceptance, non-improving cycle diversification, optional Q-learning over `(beta_min, beta_max, t0, alpha_lns)`, and gated Nelder-Mead exchange when enabled. Preserves existing `LNS` unchanged. No performance or solution-quality claim; qualification remains in issue 279 (issue 254).
- Developer script `benchmarks/measurement/native_cost.py` records cold build, start-up, `validate`, `solve`, `verify`, evaluation counts and peak memory of the native example packages, and [the items of issue 105 that are measured or out of scope](benchmarks/README.md#native-end-to-end-cost-105). No performance or comparative claim (issue 105).
- Standalone Linux archive of `rko`, `rko-knapsack` and `rko-tsp` built from a commit by `tools/native_release.sh` (pinned Rust image and lock files, no Python) with licenses, version, source revision and SHA-256, installed and tested by `tools/native_smoke.sh` in images without Python and uploaded only as a continuous integration artifact; new [native command line](docs/native-cli.md) and [migration](docs/migration.md) guides label each path keep, maintenance or retire after replacement. Nothing is published, removed or changed in default behaviour, and no speed claim is made (issue 347).
- Experimental `rko-evolve` command (`engines/rust/rko-evolve`, built from a checkout, not published) improves the decoder of `examples/native-knapsack` by bounded hill climbing over proposals of any coding harness: a frozen panel, one reserved attempt at a time, owner approval of the exact source hash, strict improvement over the incumbent, a durable journal, export and replay. Candidates are compiled and run only in rootless Podman containers without network or host mounts, and the command refuses to work without them; each witness is verified outside the container. `skills/rko-evolve/SKILL.md` guides coding agents. No Python, provider SDK or API key, no change to the existing Python Self-Evolve, and no quality claim (issue 335).
- `rko new` (`engines/rust/rko-cli`, built from a checkout, not published) scaffolds a standalone native problem package from the tested Knapsack or TSP example, linking `rko-core` from a checkout or pinning it to a commit; the new `examples/native-tsp/` package reads a TSPLIB `EUC_2D` subset, and `skills/rko-problem/SKILL.md` guides coding agents from formulation to verified result. The example `verify` document now lists the whole claim (`selected` instead of `selected_count`), `solve` documents add `items`, and `verify` requires it, so their `schema_version` is now 2. The command line now accepts `--help` with exit 0 and paths that are not UTF-8, and rejects JSON arrays where an object is documented. No Python at runtime and no performance claim (issue 346).
- Standalone native Knapsack package in `examples/native-knapsack/`: the `rko-knapsack` executable validates, solves and independently verifies a JSON instance on the unchanged `rko-core`, with no Python at runtime. It is an example built from a repository checkout, not a published package, and makes no performance claim (issue 345).
- Experimental opt-in `"ACOR"` algorithm (Rust engine only, `algorithms=["ACOR"]`; not in the default portfolio) adds RKO 3.0 Continuous Ant Colony Optimization over random keys (`Program/src/mh/ACO.h`): ranked solution archive of size `k >= 2`, Gaussian rank weights parameterized by `q > 0`, per-coordinate archive dispersion scaled by `xi > 0` with `1e-3` floor, bounded-retry (`64` attempts with uniform fallback) truncated Gaussian sampling into `[0, 1)`, `m >= 1` ants per generation, shared RVND on the best ant, optional Q-learning over `(k, m, q, xi)`, and gated Nelder-Mead leader exchange when `nm_exchange_gating = true`. Other engines reject `"ACOR"`, and the C++ reference backend does not implement it. No performance or solution-quality claim; qualification remains in issue 279 (issue 249).
- Experimental `[run] ipr_strategy` (`"legacy"` default; `"one_way"`, `"back_and_forth"`, `"mixed"`, `"grapr"`, `"truncated"`, `"external"`, `"online"`; Rust engine only; forty-second element of the native `flags` tuple) exposes RKO 3.0 IPR path shapes with `ceil(alpha n)` blocks and strict publication below both endpoints; `online` chooses block size and path shape per relinking. The legacy strategy keeps the greedy one-way path and publishes every result. Non-legacy values require an `IPR` search, and other engines reject them (issue 255).
- Opt-in bounded local-search intensification in `rko-core`: `Intensification::Both` (Nelder-Mead followed by RVND), `CandidateIntensification::sa` (extending `nelder_mead`/`rvnd`/`both` to SA alongside GA, BRKGA and PSO), and `CandidateIntensification::ls_fraction` (`Option<f64>` in `(0, 1]`, requiring `max_evaluations`) capping cumulative local-search evaluations per worker via `Search::local_search_budget()` / `Search::local_search_evaluations()`. Existing defaults (`NelderMead`, `ls_fraction = None`) preserve seeded trajectories unchanged. No performance or quality claim; qualification remains in issues 279 and 115 (issue 109).

### Fixed

- `rko-evolve` could not measure any external package in a real container: it passed `--format json` to the in-image `verify` command, which rejects that flag (issue 371).
- Continuous integration now builds the `examples/native-tsp` runtime image and runs the external TSP decoder-evolution test in rootless Podman, which only ran against mocks before; the documentation states the tested boundary (issue 371).
- A GA run with zero crossover probability and `ga_intensification = "rvnd"` no longer hangs: a generation that evaluates nothing now checks the deadline and cancellation before the next one (issue 332).

## 0.3.0a5 - 2026-12-23

### Changed

- Minimum supported Python version is **3.12** (`requires-python = ">=3.12"`, `cp312-abi3` wheels) across CPython 3.12, 3.13 and 3.14; the service template wheel example now matches the `cp312-abi3` tag (issue 108).
- The core distribution keeps its single runtime requirement (`numpy`); the optional Self-Evolve and service packages stay in the wheel as opt-in code with unchanged import paths and the `rko-solver-service` command. A regression test guards that `import rko_solver` loads no forbidden optional package (issue 145).
- CI, the Wheels workflow and Distribution checks no longer use hosted macOS runners. The quality matrix, wheel build and installed checks cover Linux and Windows only; the release inventory admits four platform wheels plus the sdist, and a macOS-tagged wheel is rejected. macOS installs from the sdist or a local build; see `docs/installation.md` (issue 296).

### Added

- Experimental opt-in `"EDA"` algorithm (Rust engine only, `algorithms=["EDA"]` in fixed or adaptive mode; not in the default portfolio) adds the RKO 3.0 sparse edge-histogram Estimation of Distribution Algorithm (`Program/src/mh/EDA.h`, sparse EHBSA/WT): bounded top-32 circular edge histograms per node (directed `1.0`, reverse `0.5`), top-40% elite learning, EMA smoothing (`alpha`) and `< 0.02` pruning, template segment retention (`cut`) reusing sorted template key values with exploration smoothing (`epsilon`), RVND on the best offspring per generation, optional Q-learning over `(p, cut, alpha, epsilon)`, and an explicit separate `pool_injection` policy in `eda.toml` / `Spec` (default `0` disabled; `4` for RKO 3.0 injection every third generation). Default portfolios are unchanged, other engines reject `EDA`, and applicability is limited to order-based phenotypes with no automatic selection without issue 190. No performance or solution-quality claim; qualification remains in issue 279 (issue 250).
- Experimental opt-in `"TS"` algorithm (Rust engine only, `algorithms=["TS"]` with fixed or adaptive Q-learning control; not in the default portfolio) adds RKO 3.0 Adaptive Tabu Search in random-key space (`Program/src/mh/TS.h`): sampled neighborhoods of size `max(1, ceil(neighborhood_size * n))` across five random-key move families (swap, sorted-midpoint insert, sorted-order block reversal, reassign, mirror), changed-key tabu tenure capped at `0.25 * n`, aspiration for new global best, best-tabu fallback, 20-iteration adaptive move weight updates, copy-based RVND refinement on global-best improvements, stagnation shaking with tabu memory reset, and all five parameters in `ts.toml`. Default portfolios and legacy behavior are unchanged; other engines (`python`, `cpp`, `auto`) and invalid parameters are rejected explicitly. No performance or solution-quality claim; qualification remains in issue 279 (issue 251).
- Experimental `[run] ga_generation = "v3"` (Rust engine only; forty-fifth element of the native `flags` tuple; requires a `GA` search) adds the RKO 3.0 genetic-algorithm mutation and elitism (`Program/src/mh/GA.h`): every offspring is mutated independently of crossover, including the unpaired one of an odd population, only modified offspring are scored, the previous elite replaces the worst offspring when strictly cheaper, and an adaptive shrink keeps the cheapest individuals. The default `"legacy"` keeps the seeded trajectory; other engines reject `"v3"`. No performance or solution-quality claim; qualification remains in issue 279 (issue 333).
- Experimental opt-in `"EILS"` algorithm (Rust engine only, `algorithms=["EILS"]` with `adaptation="fixed"`; not in the default portfolio) adds the RKO 3.0 Enhanced Iterated Local Search offline branch (`Program/src/mh/EILS.h`): five perturbation levels between `beta_min` and `beta_max`, escalation after `nmax` consecutive non-improving iterations, reset after an improvement or the last level, and the shared RVND. ILS and the default portfolio are unchanged; other engines and Q-learning control are rejected explicitly, and the C++ reference backend does not implement it. No performance or solution-quality claim; qualification remains in issue 279 (issue 252).
- Experimental opt-in `DE` algorithm (Rust engine only; selectable by name, never part of a default portfolio) adds RKO 3.0 differential evolution over random keys with DE/rand/1 and the named DE/current-to-best/1 mutation, distinct donors, forced binomial crossover, reflected bounds and optional Q-learning over `(p, cr, f)`. `p` must be at least 4. Experimental `[run] de_metropolis = true` (spread-scaled Metropolis selection) and `[run] de_best_refinement = true` (RVND on the best trial per generation) are independent, default `false` (forty-third and forty-fourth native `flags` elements), and require a `DE` search. Other engines reject `DE` and non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 248).
- Experimental `[run] nm_exchange_gating = true`, `[run] tau_min_nm` (default `0.005`) and `[run] tau_max_nm` (default `0.20`) (Rust engine only; thirty-fifth to thirty-seventh elements of the native `flags` tuple) expose RKO 3.0 interval-gated Nelder-Mead information exchange (`TimeForNM`): per-worker progress gating with injectable clock support, explicit `PoolReadReason` classification, nested `nelder_mead_budget` enforcement across pool policies, and explicit retention of `IPR` and `PSO` restart pool reads. Defaults (`false`, `0.005`, `0.20`) keep legacy ungated behavior unchanged, and non-Rust engines or `IPR`/`MultiStart`-only portfolios reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 246).
- Experimental `[run] sa_cycle_qlearning = true`, `[run] sa_improving_level_rvnd = true` and `[run] sa_nonimproving_cycle_restart = true` (Rust engine only; thirty-eighth to fortieth elements of the native `flags` tuple) independently expose RKO 3.0 Simulated Annealing cycle-level Q-learning (one state per complete annealing cycle, single binary reward on completion, no partial-cycle credit; requires adaptive `SA`), improving-level bounded RVND on the saved best incumbent, and non-improving completed-cycle restart from a pool elite or `0.3`-shaken saved best with witness retention. Defaults (`false`) keep legacy `SA` unchanged, and non-Rust engines or portfolios without `SA` reject `true`. No performance or solution-quality claim; qualification remains in issue 279 (issue 263).
- Experimental `[run] brkga_intensification`, `[run] ga_intensification` and `[run] pso_intensification` set to `"rvnd"` (Rust engine only; thirty-second to thirty-fourth elements of the native `flags` tuple, each requiring its matching BRKGA, GA or PSO search) replace the in-generation Nelder-Mead refinement by one RVND call on the best newly evaluated candidate of the generation; defaults `"nelder_mead"` keep the legacy behavior. Unqualified, issue 257.
- Experimental `[run] restart_fraction` (Rust engine only; forty-first element of the native `flags` tuple, default `1.0`) splits the search time limit into whole-portfolio restart cycles of that fraction (`Program/src/main/main.cpp`, documentation section 3.2): each cycle fills a fresh elite pool, creates fresh search state and independent seed streams, and runs every search to the cycle end, while the invocation deadline, the per-search `max_evaluations` budget across cycles and the verified global incumbent carry over. Cycle zero keeps the configured seed, so `1.0` is the unchanged legacy single cycle; combinations with Q-table export or pool credit are rejected when more than one cycle results, and other engines reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 247).
- Experimental `[run] brkga_parent_selection = "mixed"` and `[run] brkga_population_growth = "offspring"` (Rust engine only; thirtieth and thirty-first elements of the native `flags` tuple) independently expose RKO 3.0 BRKGA mixed second-parent selection (`PUX`: non-elite half the time, otherwise any distinct parent, with the lower-cost parent receiving `rhoe`; requires a `BRKGA` search) and offspring-based population growth during adaptive resize (`UpdatePopSize`; requires an adaptive `BRKGA` search). Defaults `"non_elite"` and `"random"` keep legacy behavior unchanged, and other engines reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 256).
- Experimental `[run] rvnd_order = "random"`, `[run] rvnd_max_sweeps` (0 default = unbounded; 1 to 10000, 20 in RKO 3.0) and `[run] rvnd_nelder_mead = false` (Rust engine only; twenty-sixth to twenty-eighth elements of the native `flags` tuple) expose randomized untried neighborhood selection with improvement reset, an explicit per-call sweep cap, and inline Nelder-Mead removal for independent RVND ablation alongside `chaos_local_search`. Defaults (`"fixed"`, `0`, `true`) keep legacy RVND unchanged, and other engines reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 237).
- Experimental `[run] pso_stagnation_restart = true` (Rust engine only; twenty-fifth element of the native `flags` tuple, requiring a PSO search) adds the RKO 3.0 stagnation-triggered partial PSO swarm restart (`Program/src/mh/PSO.h`): after 20 consecutive generations without global-best improvement, `max(1, ceil(0.2 * p_size))` particles restart from a random elite pool entry with probability 0.5 (falling back to a fresh evaluated random vector when the pool is unavailable) with velocity reset while retaining historical `pbest` and global best unless strictly improved. The default `false` keeps the legacy PSO trajectory unchanged, and non-Rust engines or non-PSO portfolios reject `true`. No performance or solution-quality claim; qualification remains in issue 279 (issue 261).
- Experimental `[run] relative_temperature = true` (Rust engine only; twenty-first element of the native `flags` tuple, requiring an SA or GRASP search) adds RKO 3.0 EMA-normalized relative-temperature Metropolis acceptance (`Program/src/mh/SA.h` and `GRASP.h`): SA tracks `0.99/0.01` EMA of `|delta|` with cutoff `0.01` and reheat `0.5 * T0`; GRASP tracks `0.9/0.1` EMA of uphill deltas with linear dimensionless cooling `1 - t/budget`. The default `false` keeps legacy absolute acceptance unchanged, and other engines reject `true`. No performance or solution-quality claim; qualification remains in issue 279 (issue 262).
- Experimental `[run] chaos_local_search = true` (Rust engine only; twentieth element of the native `flags` tuple) appends the RKO 3.0 Lorenz/logistic chaotic local search (`ChaosLS`, `Program/src/lib/Method.h`) to RVND with 500-step Lorenz warmup, 20-step integration skip, adaptive radius `[0.01, 0.50]`, reflected keys and `18n` trial cap. The default `false` keeps legacy four-neighborhood RVND unchanged, and other engines reject `true`. No performance or solution-quality claim; qualification remains in issue 279 (issue 236).
- Experimental `[run] pso_velocity_init = "symmetric"` and `[run] pso_reflect_velocity = true` (Rust engine only; eighteenth and nineteenth elements of the native `flags` tuple, requiring a PSO search) expose RKO 3.0 PSO symmetric initial velocities (`[-0.1, 0.1)` via `PSO_V_INIT = 0.1`) and velocity sign reversal when `boundary = "reflect"` folds a crossing (`PSOMoveKey`, requiring `boundary = "reflect"`). Defaults `"unit"` and `false` keep legacy behavior unchanged, and other engines reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 260).
- Experimental `[run] brkga_cs_community = "v3"` (Rust engine only, requires a `BRKGA_CS` search; twenty-second element of the native `flags` tuple) adds the RKO 3.0 BRKGA-CS community schedule: clustering after each improvement or more than ten stagnant generations, RVND limited to the first five representatives, and preserved representatives beyond the cap. Label propagation is capped at 100 passes. The default `"legacy"` is unchanged; documented deviations are encounter-order label ties, the leader-only pool publication after the step, and the existing elite count and breeding. No performance or solution-quality claim; qualification remains in issue 279 (issue 258).
- Experimental `[run] ils_acceptance = "stagnation_restart"` (Rust engine only; fourteenth element of the native `flags` tuple) adds the RKO 3.0 ILS trajectory acceptance rule (`ILS_ACCEPT_RESTART`, threshold 10): ILS perturbs a separate current trajectory and accepts a non-improving local optimum after 10 consecutive non-improving iterations while keeping strict global-best and elite-pool updates. The default `"strict"` is unchanged; other engines reject `"stagnation_restart"`. No performance or solution-quality claim; qualification remains in issue 279 (issue 265).
- Experimental `[run] vns_init_starts` (1 to 100, default `1`; `10` matches RKO 3.0 best-of-10) and `[run] vns_plateau_acceptance` (`false` default; `true` enables equal-cost plateau traversal while advancing `k`, strict-improvement `k = 1` reset, and `[0, 1]` clamped shaking intensity) expose RKO 3.0 VNS options on the Rust engine only (tenth and eleventh elements of the native `flags` tuple). Defaults are unchanged and other engines reject non-default values. No performance or solution-quality claim; qualification remains in issue 279 (issue 266).
- Experimental `[run] grasp_construction = "v3_rcl"` (Rust engine only; fourteenth element of the native `flags` tuple) adds RKO 3.0 sampled RCL GRASP construction (`Program/src/mh/GRASP.h`): partial randomization of 30–70% of keys, `max(2, ceil(log2(max(2, n))))` unfixed-key sampling, `min + alpha * (max - min)` RCL selection (online `alpha` or offline `U(0.1, 0.9)`), relative grid endpoint tolerance `1 - 1e-6`, and a 10% construction subbudget. The default `"legacy"` is unchanged and other engines reject `"v3_rcl"`. No performance or solution-quality claim; qualification remains in issue 279 (issue 264).
- Experimental `[run] qtable_export_dir` and `[run] qtable_import` (Rust engine only; the native `run` takes the snapshot text and an export flag as the twenty-third and twenty-fourth elements of `flags`) export and import data-only Q-table snapshots (`RKO-QTABLE 1`) keyed by algorithm, parameter grid and provenance. Every adaptive algorithm exports its table on every stop path. The export directory is checked before the search; exports never overwrite a file (a taken name gets a numeric suffix) and an export I/O error warns without discarding the solve result. Imports are refused on a mismatched algorithm, grid or action graph, and both options default to disabled. Adapted from the RKO 3.0 Q-table save and load (`Program/src/lib/ql/QLearning.h`, MIT). No warm-start performance or solution-quality claim; qualification remains in issue 279 (issue 243).
- Experimental `[run] pool_credit = true` (Rust engine only; twenty-ninth element of the native `flags` tuple) records per-worker elite-pool attribution: admitted pool publications, strict run-incumbent improvements, their summed gain and share, and a bounded trajectory of at most 4096 improvements with worker, evaluation and run-relative elapsed time. The public result exposes it as `RKOResult.pool_credit` (`None` when off), keyed by `NAME#K` identities; `final_best` is the best published cost and may exceed the result cost. The initial pool sets the baseline without credit, duplicate labels keep separate rows, and the default `false` returns no report. Adapted from the MIT-licensed RKO 3.0 `Program/src/lib/PoolCredit.h`, with shares as fractions instead of percentages. Attribution is bookkeeping only, with no causal claim and no performance or solution-quality claim; qualification is tracked in issue 279 (issue 245).
- Experimental independent instances: `NAME:K` in `active_metaheuristics` (Rust engine only; K from 1 to 8, at most 32 instances per run) runs K searches of one metaheuristic with stable identities `NAME#K`, separate seeds, controllers and incumbents. Bare names and defaults are unchanged; the Python, C++ and automatic engines reject K > 1. No performance or quality claim; qualification is tracked in issue 279 (issue 244).
- Experimental `[run] blend_kernel = "sparse"` and `[run] blend_mutation_rate` select the blending crossover of Nelder-Mead for the Rust engine. `"sparse"` samples geometric gaps between mutations with packed parent-choice bits and realises the same independent per-gene mutation law as the default `"dense"` kernel; the rate is independent of the kernel and must lie in `[0, 1]`. The defaults `"dense"` and `0.02` keep the original crossover and random stream. No speed or solution-quality claim; qualification of the 1% versus 2% comparison remains in issue 279 (issue 238).
- Verification of the experimental blending option (issue 238): cancellation before the first evaluation, exact global and nested Nelder-Mead budgets with an independent objective witness, subnormal and near-one rate guards, the zero-draw geometric gap, public-boundary runs at rates 0 and 1, seeded reproducibility. The 1% versus 2% comparison is run with the existing gate (`--candidate-option blend_mutation_rate=0.01`, documented in `benchmarks/README.md`). No default changed; experimental and unqualified.
- Experimental `[run] shake_moves = "rank_block:<keys>"` adds a sorted-rank block reversal as a fifth shaking move for the Rust engine's ILS, VNS, SA and SA temperature probe. The default `"classic"` keeps the original four moves; block sizes outside `2..=dimension` are rejected. No performance or solution-quality claim; qualification remains in issue 279 (issue 234).
- Experimental `[run] improvement_schedule = true` (Rust engine, adaptive control only, incompatible with `progress_schedule`) drives the adaptive epsilon from each epoch's best-cost improvement: it starts at 0.95 and decays by at most 10% per improving epoch down to 0.1. The default remains `false`; it carries no performance claim and its qualification is tracked in issue 279 (issue 242).
- Experimental `[run] binary_epoch_reward = true` (Rust engine, adaptive control only) rewards each adaptive epoch 1 for a strict improvement of the algorithm-local best at its start and 0 otherwise, instead of a penalty. The default remains `false`; it carries no performance claim and its qualification is tracked in issue 279 (issue 241).

- Experimental `[run] pso_ring_topology = true` (Rust engine, requires a PSO search) replaces PSO's global-best social guidance by the best personal best of each particle's ring neighbourhood, wrapping at both ends. The default `false` keeps the global best; the option is unqualified and carries no performance or quality claim. Qualification remains in issue 279 (issue 259).

- Experimental `[run] action_space = "adjacent"` limits adaptive Rust search to staying or moving one feasible parameter-grid step. The default remains `"unrestricted"`; scientific qualification remains in issue 279 (issue 240).

- `benchmarks/upstream_v3` qualifies the owner-supplied RKO C++ 3.0 archive (SHA-256 verified, never committed) as a reproducible reference: an isolated instrumentation patch counts decoder calls and enforces a global evaluation budget, independent Python decoders verify every returned solution, and a preregistered paired study compares fixed-work and equal-time runs on TSP and knapsack instances; its equal-time regime has no admissible run on the measured host (issue 230).
- Experimental `[run] swap_neighborhood = "sampled"` bounds the Rust engine's swap sweep at `min(n(n-1)/2, 20n)` distinct pairs drawn uniformly without replacement; the default `"exhaustive"` keeps the full enumeration. No performance or solution-quality claim; qualification remains in issue 279 (issue 235).
- Experimental `[run].nelder_mead_budget` caps each cooperative (elite-pool) Nelder-Mead call of the Rust engine at N completed evaluations, nested under `max_evaluations`; the default `0` keeps the legacy unbounded call. No performance or quality claim; qualification remains in issue 279 (issue 233).
- Experimental `[run] boundary = "reflect"` folds PSO position proposals outside `[0, 1)` back into the interval by reflection (Rust engine, requires a PSO search). The default `"reject"` keeps the legacy rule; the reusable operator is `rko_core::boundary::reflect_unit`. The option is experimental and unqualified; no speed or quality benefit is claimed.
- Experimental `[run].pool_replacement` now exposes the native elite replacement options through the public Rust-backed solver. The default remains `"current"`; other engines reject `"rank"` and `"rank_cosine"`. No performance or solution-quality claim; qualification remains in issues 274 and 279 (issue 231).
- Opt-in `prefill_collision = v3` (native `run` flags as a fourth element, `keep` by default) reproduces the RKO 3.0 prefill rule: adjacent equal costs within `prefill_cost_tolerance` perturb and re-evaluate the later vector, at most `prefill_collision_retries` times, and the report counts collisions and their evaluations. It requires `prefill`, defaults are unchanged, and it has no performance claim; qualification is tracked in issue 279 (issue 232).
- `PeriodHorizon` in `rko_solver.declarative` expands per-period capacities and entity windows into a single-level `DecoderData` through virtual resources, reusing the existing compilation and native path (issue 208).

### Changed

- Lower the supported Python floor to 3.12. Rust bindings use the stable
  application binary interface for CPython 3.12; continuous integration tests
  Python 3.12, 3.13, and 3.14; optional frontend and service jobs target
  Python 3.12.
- Benchmark reference data (75 files, 16.3 MB) moved out of Git into the `references-v1` release. Each file is listed with its SHA-256 in `benchmarks/references/MANIFEST.json` and read through `benchmarks.references.store`, which checks the digest. The package and the source distribution never contained `benchmarks/`; this change reduces the repository only. `python -m benchmarks.engines.native_report render` now reads `results/native-evidence.csv.gz` by default; fetch the verified copy first (issue 183).
- The `RKO.from_model` error for CP-SAT/MPSolver models now names MathOpt as the supported
  alternative and points to `docs/modeling.md`.
- Docs state that plain Python callbacks ran faster on `engine="python", execution="process"`
  than on rust or cpp in one measured case.

### Changed

- Process execution keeps the elite pool in shared memory unless progress output or decision
  tracing is requested; those keep the manager-hosted pool. Same admission, ordering and
  deduplication as before; a single-worker solve gives the same result on both paths
  (tested). Removes one manager round trip per pool operation.

### Added

- `rko_solver.NativeObjective(library, symbol, n_variables)` runs a user's C objective from a shared library on the `rust` and `cpp` engines, without editing the Rust crate (issue 169).
- `rko_solver.Numba(decode, n_variables, cost=cost)` accepts a separate `@njit` decoder and objective and compiles them into one native entry point, equal to the combined function.
- `RKO.solve(..., target_cost=..., patience=...)` adds per-search Python early stopping by target cost or consecutive non-improvements. Rust, C++ and automatic engine modes reject these options until their native support lands.
- `rko_solver.worker_thread_limit(threads)`: a context manager that gives process workers started
  inside it a fixed BLAS/OpenMP thread count, restoring the parent's environment on exit. Opt-in;
  the default is unchanged. See [native threads](docs/native-threads.md).

- `rko_solver.MIN_KEYS_CPP_IPR` (10), and `RKO(...)` now raises `ValueError` at construction for
  `engine="cpp"` with fewer keys when IPR is selected, instead of failing at `solve`.

- Repository-only utility-study tooling (`python -m benchmarks.algorithms.utility_cli`):
  a frozen, digest-checked manifest of fresh KPLIB (500 and 1000 items), rounded-route and
  shifted-Rastrigin inputs; a seeded sequential runner with first-error abort and a time
  ceiling; independent scoring; a baseline-only pilot; and a registered win rule (5% for
  knapsack and continuous, 1% for routes) with Hoeffding p-values and Holm correction. It
  also adds an opt-in `--sa-t0-auto` temperature estimator and `--sa-parameters` export to the
  native benchmark binary only; the installed library, its Python API and all defaults are
  unchanged. This is measurement tooling, not evidence of solver improvement.

- The repository-only benchmark gate accepts `--split confirmation`: a fixed cohort
  disjoint from calibration and historical test selections of up to 100 instances per
  family. Existing splits and defaults are unchanged. This adds measurement tooling,
  not evidence of solver quality improvement.

- Repository-only benchmark tooling: a non-inferiority gate
  (`python -m benchmarks.engines.gate`) that compares a candidate engine configuration with a
  baseline per family and budget, tying every verdict to one recorded native binary, and a
  native-overhead profile (`python -m benchmarks.runtime.overhead`). The gate overrides scalar
  `config.toml` keys per side with `--candidate-option KEY=VALUE` and `--baseline-option
  KEY=VALUE` so two configurations run with the same binary, interleaved; an unknown key is
  refused before any trial. See [the benchmark layout](benchmarks/README.md). The installed
  library's behavior is unchanged.

- Wheels and source distributions now ship the PEP 561 `py.typed` marker, so type checkers use the
  package's type hints in downstream projects. The release check and the installed-artifact smoke
  fail when the marker is missing. No runtime behavior changes.

- A [scientific reference index](docs/references.md) links every algorithm, shared component and
  benchmark to its source paper and to the files that implement or test it, with provenance labels
  (journal article, preprint, unpublished machine-generated proposal, no published reference). Records
  were checked against the Crossref registry and arXiv on 2026-10-30. Four RKO-family papers whose
  arXiv license is CC BY 4.0 are kept in `docs/references/papers/` with their SHA-256; other papers are
  linked only. Algorithm and local-search module headers now point at their section. The installed
  library's behavior is unchanged.

- Development-only quality automation. Local hooks now mirror the hosted quality job: commit hooks
  add the document-noise gate and dead-code detection, push hooks add the type-error ratchet and the
  debt counters, and a test fails when a hosted check that can run locally has no hook. Dependabot
  refreshes GitHub Actions, `Cargo.lock` and `uv.lock` weekly in grouped pull requests, with a
  seven-day cooldown and `lockfile-only` for Cargo and uv, so exact pins and tested minimums are
  never rewritten. A pull request template and a [security policy](SECURITY.md) are added, and the
  Python coverage floor rises from 88 to 89 percent. The installed library is unchanged.
  A local hook also regenerates the service image's hash-pinned `requirements.lock` from
  `uv.lock`, matching the hosted service job's comparison, so a dependency refresh no longer
  fails there first.
- [Installation and version guidance](docs/installation.md) separates current source from
  published prereleases, optional extras, regular artifacts and free-threading limits.
- Development-only Import Linter contracts, enforced in continuous integration and pre-commit,
  keep installed library code independent of repository tools, deployment and research separate
  from the runtime, and direct modeling imports out of numerical implementation packages.
  Regression tests check the policy against isolated source trees. Existing model conversion and
  the public API are unchanged; see [import boundaries](docs/architecture.md#import-boundaries).

- [Convergence guarantees](docs/guarantees.md): the protected-exploration property, its
  `(1 - mu)^(p + m*G)` miss bound for BRKGA, and what it does not say. Two tests back it: the best
  cost never loses an improvement on any engine, and BRKGA's miss rate on a five-bit target stays
  under the bound.
- `RKO(..., initial_keys=...)` evaluates copied, validated random-key vectors once before search
  and offers them to the shared pool across Python, Rust and C++; `result.initial_keys` reports
  seeded evaluations separately, while total evaluation counts include them.
- An opt-in Q-learning schedule, `[run] progress_schedule = true` (default `false`). The default is
  unchanged: adaptive control keeps the legacy whole-second epsilon windows and the fixed-scale
  reward, byte for byte. When enabled, the schedule follows search progress, the larger of the
  elapsed time share and the `max_evaluations` share: epsilon restarts every tenth of progress, so a
  2 s run sees the same schedule as a 100 s run, and the penalty for a worse candidate is
  `-min(1, (candidate - previous) / max(|previous|, |candidate|))`, independent of the objective
  scale. The Python and Rust engines agree on the trace; the C++ reference keeps its own schedule
  and ignores the key. This is not a measured quality improvement; it exists because the legacy
  schedule never anneals for runs under about 20 s, where its first whole-second window spans the
  whole run. Default adaptive results and the `adaptive` golden entries are unchanged.

### Removed

- **Deprecated engine and execution aliases are removed without another deprecation period.**
  `backend=` is rejected by `RKO`, single-algorithm solvers and `run`; solver/result `backend`
  properties, `RKO.native`, `RKO.compiled`, `RKO.batched` and the four deprecated import shims
  are gone. Use canonical problem objects with `engine` and `execution`; see
  [the replacements](docs/architecture.md#canonical-public-api). The checkout Knapsack example
  also rejects `--backend`. Default engine, execution and search behavior are unchanged.
- **The example programs and the `rko-solver` command are no longer part of the distribution.**
  `rko_solver.examples` (the scheduling and Knapsack examples, `decision_trace`, `decoder_diagram`,
  `analysis_report`, `model_conversion`), its reference instances and the `rko-solver` console
  script are gone from the wheel and sdist. They now live in `examples/` at the repository root and
  run from a checkout, for example `uv run python -m examples.run_kp_cpp_instances
  examples/instances/kp50.txt`. `rko-solver-service` is unchanged. The release checks now reject an
  artifact that contains `examples/`.
- The service scaffold's `adapter.py` carries its own scheduling problem instead of importing
  `rko_solver.examples`, so a scaffolded service depends only on the installed `rko-solver`.

### Changed

- Public documentation is consolidated around installation, first solve, usage and explicit
  limits. The shorter README retains its complete data-loading/validation program and both
  tested single-algorithm forms, while linking optional workflows instead of duplicating them.
  Outdated alias, command, compiler, publication and qualification descriptions are corrected;
  the shared site banner links the installation guide and includes macOS functional checks.
  Historical measurements and numerical behavior are unchanged.
- Free-threaded CPython 3.14 source-install verification now runs the complete installed-package
  smoke, including Python sequential/thread/process execution and Rust callback/block solves.
  The smoke rejects fallback to an enabled global interpreter lock. Published wheel targets
  remain the six regular `cp314-abi3` platforms; no free-threaded wheel support or performance
  gain is implied.
- Repository-only benchmark scripts are grouped under `runtime`, `algorithms`, `engines`,
  `modeling` and `problems`; use `python -m benchmarks.<group>.<study>` from the repository root.
  The existing `tuning` and `self_evolve` groups stay in the project. Identified measurements move
  to `benchmarks/references/` without changing their bytes or historical provenance. The Knapsack
  comparison writes its default new output under `results/`; explicit output paths still work.
  Old flat benchmark module paths are not retained as aliases. Installed library behavior is
  unchanged; see [the benchmark layout](benchmarks/README.md#layout).

- BRKGA rejects settings where `int(p * pm)` is zero, in every engine, and adaptive grids skip
  those states. Such a configuration used to run without any fresh uniform sample, which removes
  the exploration the algorithm relies on. The packaged defaults and grids are unaffected; an
  override such as `p=15, pm=0.05` now raises `ValueError`.

### Fixed

- `examples/priority_decoders.py`: `QuantileCodec.order` no longer repeats an already selected item
  when the temperature is near zero. It previously returned a non-permutation such as `[2, 2, 2]`.
  The fix recomputes weights over the remaining items and validates inputs; a regression test
  covers it. Benchmark-only: the installed library is unchanged.
- With `execution="process"` (the default), a callback that overruns the five-second search
  grace no longer discards every solution found so far: `solve` stops the workers and returns
  the best solution with a `RuntimeWarning`, as the sequential and thread executions already
  returned theirs. The stopped searches report `stop_reason="time_limit"` and zero evaluations.
  `TimeoutError` is still raised when no solution exists yet or startup and initialization
  exceed their watchdogs.

## 0.3.0a4 — prerelease changes

Everything merged since 0.3.0a3: one change to the packaged fixed simulated-annealing
parameters, opt-in experimental additions to the model and self-evolve previews, and repository
only tuning evidence. The default engine, execution and adaptive mode are unchanged.

### Changed

- **Packaged fixed simulated-annealing parameters changed** (`[offline]` in `sa.toml`) from
  `sa_max=1000, t0=1000000.0, alpha=0.99, beta_min=0.01, beta_max=0.05` to
  `sa_max=1027, t0=340.3863933617792, alpha=0.8601360548373771,
  beta_min=0.0035204893377555175, beta_max=0.008242788398191462`. This affects runs with
  `adaptation="fixed"` or `control=0` on every engine, and results for a given seed change.
  The default adaptive mode does not read these values and is unchanged. To keep the previous
  behavior pass the old values through `hyperparameters={"SA": {...}}`. The new values were
  chosen on training data only and confirmed on held-out instances of three synthetic problem
  families; see `benchmarks/README.md` for the evidence and its limits.
- Experimental self-evolve model campaigns now use a one-second end-to-end model profile that
  reserves finalization time inside it. Records written with an older timing profile are
  rejected rather than silently migrated.

### Added

- `RKO.from_model(..., construction=callable, construction_deadline=...)` (development preview):
  an explicit, trusted construction callable `decode(keys, instance)` that returns complete
  numerical values, while the original model validation and scoring stay authoritative. Results
  of constructed models carry optional `statistics` (completed evaluation and infeasibility counts
  and capped distinct-output identities). Custom construction supports portable assignments but
  not native write-back, which raises `NotImplementedError`. Ordinary model and callback runs and
  the default result JSON are unchanged. See the modeling guide.
- `rko_solver.experimental.self_evolve` (opt-in, experimental): a review-gated Pi proposal
  transport that targets built-in OpenAI Codex OAuth on Linux/WSL, requires exact-source human
  approval before evaluation, and fails closed on unknown usage or cleanup. It has no API-key
  fallback and reports monetary cost as unknown; tests use a fake process, so live account
  access and provider terms are not qualified. An experimental bridge also lets isolated workers
  run generated assignment-construction programs against owned models. Its small fixtures check
  correctness only and are not evidence of optimizer value.

### Fixed

- A model job's end-to-end deadline could be renewed because the solver starts its search clock
  after setup. Construction-backed search and initialization sessions are now clamped to the
  absolute deadline while keeping the first-completion grace.

### Repository evidence (not in the wheel)

- `benchmarks/tuning` compares four parameter tuners with held-out scoring, and
  `benchmarks/README.md` reports a bake-off, a wider-range fresh-cohort study, and a
  cross-family fixed simulated-annealing preset selected on training data and confirmed on
  held-out instances on the Rust, Python and C++ engines. Every study states its limits; the
  evidence covers three synthetic families and says nothing about adaptive-mode quality. The
  optional `tuning` dependency group installs its extra libraries.
- The Rust-over-Python throughput gate measures simulated annealing with the previous parameters
  so its per-CPU reference stays valid.

## 0.3.0a3 — prerelease changes

Everything merged since 0.3.0a2: new opt-in features, a stricter test and quality regime, and
fixes found by it. The default engine and execution are unchanged.

### Added

- `max_evaluations` (RKO and every single-algorithm solver): stops each algorithm after exactly
  that many completed evaluations on the Python, Rust and C++ engines, with the new search stop
  reason `max_evaluations` and `RKOResult.max_evaluations`. Reproducible only where no
  concurrent pool exchange exists; see the usage guide.
- `RKO.from_model` (development preview): derives decoders and objectives from bounded linear
  models written with Pyomo, PuLP or OR-Tools MathOpt, installed through the `pyomo`, `pulp` and
  `mathopt` extras. See the modeling guide for what is supported and rejected.
- `rko_solver.experimental.self_evolve` (opt-in, experimental): bounded research that improves an
  existing seed decoder through an explicit file exchange. It adds no core dependency and is not
  an autonomous provider integration.

### Changed

- A non-finite objective now raises `ValueError("Objective callbacks must return finite costs.")`
  on the Python, Rust and C++ engines. The compiled engines used to raise a `RuntimeError` with a
  differently worded message; code that caught that `RuntimeError` must catch `ValueError`.
- The C++ engine honors `history_limit`: it used to accept the setting and return an empty
  history, and now records the same capped incumbent history as the Python and Rust engines.
- The NumPy lower bound is now `>=2.3.2`, the oldest release that ships a Python 3.14 wheel; the
  declared `>=2.0.0` could not be installed on the required Python and was never tested.
- `time_limit`, `auto_time` (one year), `max_evaluations`, `pool_size` and the population sizes
  have upper bounds, plus a bound on population times dimension, rejected with a `ValueError`
  before any engine starts.

### Fixed

- `time_limit=1e300` made the Rust engine panic, and a population of 10^12 tried to allocate
  terabytes; both are now rejected up front (see the bounds above).
- The Rust LNS and SA algorithms could run past their time limit when their temperature reached
  zero, because the budget was only checked in the inner loop; both now check it in the outer loop.

### Quality and test infrastructure

- Ratcheted structure, comment and type gates, a dead-code check, dependency audits and a
  Rust license and advisory check. Python and Rust coverage floors, a Rust-over-Python throughput
  ratio gate per CPU model, differential and golden-run suites across engines, a parity
  contract, property and fuzz tests, a weekly mutation-testing report, declared-minimum and
  macOS jobs, installed-wheel smoke tests of every optional extra on each platform wheel, and
  executed documentation examples. None of this ships in the wheel.

## 0.3.0a2 — prerelease changes

First prerelease intended for PyPI, distributed as `rko-solver` and imported as `rko_solver`.
It contains everything listed below under 0.3.0a1, which was uploaded to TestPyPI only: its
after-upload check could not find the `rko-solver` command because the installed-index smoke
script searched the caller's `PATH` instead of the tested environment. The script now looks
next to the tested interpreter. See the [release procedure](RELEASING.md).

## 0.3.0a1 — TestPyPI only, superseded

- Distribution `rko-solver`, import package `rko_solver`, commands `rko-solver` and
  `rko-solver-service`.
- Explicit application-owned reader → bound decoder/objective → configured solver
  → `solve(time_limit=...)`, with immutable `RKOResult` and optional post-run diagnostics.
- RKO portfolios and eleven individual managed solver objects share the same
  constructor settings, execution implementation and nested hyperparameter mapping.
- Sequential/thread/process execution, owned random streams, parameter validation,
  bounded optional histories and documented cancellation/resource limitations.
- NumPy-only core; optional Plotly reports, post-run validation and static decoder
  diagrams with explicit provenance/privacy boundaries.
- Maintained development website and controlled platform-wheel distribution checks.
- Optional compiled Rust engine (`engine="rust"`) and optional C++ reference engine
  (`engine="cpp"`, bundled in the Linux wheels), with a generated statistical benchmark
  report; the default is unchanged (`engine="python"`, `execution="process"`).
- `engine="auto"` chooses among them by short probes on the user's own problem and records
  its decision in `result.auto`; it costs selection time and is not reproducible bit for bit.
- One constructor, `RKO(problem, engine=..., execution=...)`, where the problem is an
  `rko_solver.Callbacks`, `rko_solver.Numba`, `rko_solver.Blocks` or built-in `rko_solver.problems` object; the short form
  `RKO(decoder, cost, n_variables)` is unchanged. `execution` (`process`, `thread`,
  `sequential`) applies to the Python engine only. Results report `engine` and `execution`.
- Deprecated until 0.4, with a `DeprecationWarning`: `backend=` (and `RKOResult.backend`,
  `RKO.backend`), `RKO.native`, `RKO.compiled`, `RKO.batched` and the `rko_solver.native` module.
- Python >=3.14; release artifacts are CPython 3.14 abi3 wheels for Linux x86_64/aarch64, Windows
  x86_64/ARM64 and macOS arm64/x86_64, each installed and tested on its own platform, plus
  an sdist.
- Owner-confirmed current distribution rights/attribution, retained Apache-2.0 code
  license and MIT fixture license, with both texts included in artifacts.

No stable-release, general C++ performance-equivalence, universal interpretability or
complete feasibility certification is implied. The initial pipeline publishes only the
tested platform wheels and sdist; other platforms (musl, 32-bit) build from the sdist with a
Rust toolchain.
Historical release artifacts retain their original metadata/licenses.
