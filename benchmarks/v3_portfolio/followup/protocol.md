# Preregistered protocol: #268 follow-up on the integrated v3 portfolio

Committed before any measured run. It closes the gaps PR #388 declared open and does not replace the
original study: `../raw_pairs.csv`, `../summary.csv`, `../report.tex` and `../protocol.md` stay as
published. No `rko-core` change and no default change can follow from this study alone (#115 decides).

## Gaps addressed

1. No convergence-against-evaluations plot.
2. No independent (non-sharing) portfolio arm.
3. `baseline_default` was never compared with `single_brkga`, nor with `fixed_default`, although
   the original H3 names both portfolios.
4. No confirmation cohort, no peak memory or startup record, and no fixed-work multi-core regime.
5. The original RKO C++ 3.0 was only cited from #230. The owner's archive
   (SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`) is now available on
   the measuring host, so it runs live through the existing `benchmarks/upstream_v3` build.

## Hypotheses

Positive gain favors arm B. Each hypothesis is judged on its contrast alone.

| ID | Contrast | Arm A | Arm B | Claim tested |
| --- | --- | --- | --- | --- |
| F1 | `default_vs_single_brkga` | `single_brkga` | `baseline_default` | the default portfolio beats one BRKGA with the whole budget |
| F2 | `default_vs_fixed_default` | `fixed_default` | `baseline_default` | adaptive parameters beat fixed ones |
| F3 | `default_sharing` | `independent_default` | `baseline_default` | the shared elite pool helps the default portfolio |
| F4 | `v3_sharing` | `independent_v3` | `v3_integrated` | the shared elite pool helps the v3 portfolio |
| F5 | `integrated_vs_default` | `baseline_default` | `v3_integrated` | the v3 configuration beats the default on new instances |
| F6 | `v3_vs_single_brkga` | `single_brkga` | `v3_integrated` | as the original study, on new instances |
| F7 | `v3_vs_fixed_default` | `fixed_default` | `v3_integrated` | as the original study, on new instances |
| F8 | `v3_vs_upstream_matched` | `upstream_matched` | `v3_integrated` | the v3 configuration beats the original C++ 3.0 search under the same decoder |
| F9 | `default_vs_upstream_matched` | `upstream_matched` | `baseline_default` | the same for the default portfolio |
| F10 | `v3_vs_upstream_native` | `upstream_native` | `v3_integrated` | the same against C++ 3.0 with its own cheapest-insertion decoder |

## Arms

`baseline_default`, `v3_integrated`, `fixed_default` and `single_brkga` are configured exactly as in the
original protocol. `independent_default` and `independent_v3` use the same ten searches, parameters,
per-search budgets and worker assignment as their cooperative twins, but every search has a private
elite pool (`--mode independent`). Search `i` of an independent run uses base seed `seed + i`; the
cooperative engine derives its streams differently, so the two arms share the instance and the seed
label but not the random trajectory of each search.

`upstream_matched` and `upstream_native` are the instrumented C++ 3.0 builds with the repository's
sorted-key decoder and with its own decoder. They run ten workers: SA, ILS, VNS, ALNS, BRKGA,
BRKGA-CS, PSO, GA, GRASP and IPR. C++ 3.0 has no LNS, so its ALNS takes that place. Pool 20 and online
control are its shipped values.

## Cohorts

- **Frozen** (the original nine): `eil51`, `berlin52`, `st70`; `mknap1:0..2`; `nug12`, `had12`, `chr12a`.
- **Confirmation** (disjoint from the frozen cohort, chosen before any run, one MDKP instance per
  tightness class): `kroA100`, `kroB100`, `ch150`; `mknapcb1:3`, `mknapcb1:13`, `mknapcb1:23`; `nug14`,
  `nug20`, `tai12a`.

F1 to F4 run on both cohorts. F5 to F7 run on the confirmation cohort only, because the original study
covers the frozen one. F8 to F10 run on the six TSP instances only: C++ 3.0 ships no MDKP or QAP decoder.

## Regimes (reported separately, never pooled)

| Regime | Budget per run | Threads | Contrasts |
| --- | --- | --- | --- |
| `fixed_eval` | 10,000 evaluations in total | 1 | F1 to F7 |
| `equal_wall_1t` | 0.08 s frozen (as the original), 0.4 s confirmation | 1 | F1 to F7 |
| `fixed_eval_4t` | 10,000 evaluations in total | 4 | F3, F4, F5 |
| `equal_wall_4t` | 0.08 s frozen, 0.4 s confirmation | 4 | F3, F4, F5 |
| `upstream_fixed_eval` | 10,000 evaluations in total | 10 | F8 to F10 |
| `upstream_equal_wall` | 1 s (C++ 3.0 accepts whole seconds only) | 10 | F8 to F10 |

Single BRKGA has no four-thread arm: it is one search and would use one core of four (#244 covers
repeated copies). Ten workers on six CPUs oversubscribe the host in both arms alike.

## Pairing, resources and load

Ten paired seeds `0..9` per instance (`1..10` in the upstream regimes, where C++ 3.0 reads seed 0 as the
clock), AB and BA orders balanced and shuffled per block, both runs of a pair back to back. Every run
records wall time, CPU seconds, peak resident memory from GNU time, time outside the search (process
wall minus search time), evaluations, host busy share, other processes' share of the host and the
one-minute load average.

The host is shared. Before each wall-time contrast the runner waits at most 120 s for other processes to
use at most 25% of the host and records the share it started with. A pair is **contended** when other
processes used more than 25% of the host in either run (the #230 rule). Contended pairs stay in every
estimate and are counted; equal-wall cells also report the mean gain over uncontended pairs.

## Verification

The solver re-scores every incumbent with its independent verifier. TSP incumbents of every arm are also
decoded and scored by the Python verifier of `benchmarks/upstream_v3`, which shares no code with either
engine. An unverified or infeasible incumbent, or a native fixed-evaluation run that does not spend
exactly 10,000 evaluations, stops the campaign and is reported. Repeated one-thread fixed-evaluation
runs of one arm, instance and seed must return the same cost; the report counts any that do not.

## Analysis

- Outcome: paired relative gain `(cost_A - cost_B) / max(|cost_A|, 1e-12)`, MDKP cost is `-profit`.
- Per `(cohort, regime, contrast, family)`: mean, median, 95% percentile bootstrap interval over pairs
  (5,000 resamples, seed 268), exact two-sided sign test, Holm adjustment over every cell of this
  study, and the number of the three instances whose mean favors B.
- Practical margin 0.5% in every family, as in the original study.
- **superior**: interval lower bound above `+0.5%` and Holm-adjusted `p < 0.05`.
- **non_inferior**: not superior and lower bound above `-0.5%`.
- **regression**: interval upper bound below `-0.5%`.
- **inconclusive**: anything else.
- A hypothesis is **Supported** when at least one cell is superior and none is a regression, **Not
  supported** when any cell is a regression, and **Inconclusive** otherwise.
- Convergence: best cost so far at fixed evaluation checkpoints of every one-thread fixed-evaluation
  run, as the excess over the best cost any arm of this study reached on that instance, averaged per
  cohort, family and arm. It is descriptive and decides nothing.

## Known limits, stated in advance

- Three instances per family support no claim about a family in general; the interval is over pairs.
- At one thread a portfolio runs its ten searches one after another, 1,000 evaluations each, so its
  convergence curve follows that order, not a concurrent mix.
- A 12-facility QAP or `mknap1` instance may be solved by every arm; ties there are ceiling effects and a
  `non_inferior` verdict on them says little.
- C++ 3.0 schedules Nelder-Mead and its temperatures by wall time. Its fixed-evaluation runs use the
  60 s guard limit of #230, which stretches that schedule; its fixed-work results are read with that caveat.
- No continuous family: the paper set (#178) has none.

## Order of work

This file and the runner are committed first. A smoke run with seeds outside the study (900 and above)
checks the harness and is discarded. The campaign then runs once. Any deviation is listed in the report.
