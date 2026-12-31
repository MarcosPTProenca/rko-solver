# Preregistered Protocol: External Baselines and Cooperative Portfolio Ablation (#191)

## Scope and motivation

Issue #191 evaluates whether RKO's cooperative portfolio (shared elite pool across 10 diverse
metaheuristics) provides measurable value over non-cooperative compute, calibrated single
algorithms, and leave-one-algorithm-out (LOAO) ablations, while situating RKO against
reproducible external specialized/exact baselines and pinned C++ v2/v3 RKO references.

This is a scientific research study with **zero production changes** to `engines/rust/rko-core`.
Its go/no-go conclusions directly inform #121 (restart/reallocation coordination) and future
algorithm proposals (#122, #123, #124).

## Hypotheses

- **H1 (Cooperation vs Independent):** Sharing one elite pool (`default`, 10 algorithms) improves
  confirmation solution quality over running the exact same 10 algorithms independently without
  pool sharing (`independent`) at equal logical evaluations and at equal wall time.
- **H2 (Portfolio vs Best Single):** The cooperative portfolio outperforms or matches the best
  single algorithm selected strictly on the disjoint calibration cohort (`best_single`) on the
  disjoint confirmation cohort, without material regression.
- **H3 (Portfolio vs MultiStart):** The cooperative portfolio outperforms `multistart` at equal
  logical evaluations and at equal wall time across all tested families.
- **H4 (LOAO Attribution):** Removing key individual metaheuristics (`ils`, `brkga`, `sa`, `ipr`)
  from the cooperative portfolio at equal total budget identifies which algorithms drive portfolio
  quality and whether any single component causes drag.
- **H5 (External Scientific Context):** Reproducible external specialized/exact baselines (TSP
  multi-start Nearest-Neighbor + 2-opt, QAP Taillard Robust Tabu Search, MDKP HiGHS MILP, and
  pinned C++ v2/v3 RKO references from `#230`) quantify the gap between domain-neutral random-key
  search and domain-specialized or exact solvers without claiming universal superiority.

## Frozen calibration / confirmation split (#178)

All instances come from `benchmarks/paper_set/catalog.py` with SHA-256 verification and
independent objective/feasibility verification (`verified == true`). Calibration and confirmation
cohorts are strictly disjoint:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):**
  - Calibration (2): `eil51`, `berlin52`
  - Confirmation (3): `st70`, `kroA100`, `kroB100`
- **MDKP (OR-Library `mknap1`, maximize profit; converted to `-profit`):**
  - Calibration (2): `mknap1:0`, `mknap1:1`
  - Confirmation (3): `mknap1:2`, `mknap1:3`, `mknap1:4`
- **QAP (QAPLIB, minimize quadratic assignment cost):**
  - Calibration (2): `nug12`, `had12`
  - Confirmation (3): `chr12a`, `nug14`, `tai12a`

Continuous BBOB CMA-ES/DE is outside the `#178` paper set and is **not run**; no claim is made for
continuous problems.

## Registered single-algorithm selection rule

Before touching any confirmation instance, run the 9 standalone algorithms in `DEFAULT_PORTFOLIO`
(`sa`, `ils`, `vns`, `lns`, `brkga`, `brkga_cs`, `pso`, `ga`, `grasp`) on the calibration cohort
(5 seeds `[0..4]`) separately in each regime (`fixed_eval` and `equal_wall`). For each
`(regime, family)`, select the single algorithm with the lowest mean relative gap to the
pinned reference value `(cost - ref_cost) / max(|ref_cost|, 1e-12)` (alphabetical tie-break).
Freeze that selection and evaluate it on the disjoint confirmation cohort.

## Regimes, budgets, pairing and load recording (#176)

Two regimes are assessed separately (never pooled), both at `threads = 1` (equal cores):

1. **Equal logical work (`fixed_eval`):** `total_evaluations = 9_990` (divisible by 10, 9, and 1:
   `999` per algorithm for 10-algo portfolios, `1_110` for 9-algo LOAO portfolios, and `9_990` for
   single-algorithm / multistart runs), `time_limit = 3600.0`.
2. **Equal wall time (`equal_wall`):** `time_limit = 0.10` seconds per run, `max_evaluations = None`.

Process startup overhead (wall time minus internal solver `elapsed_s`), CPU-seconds
(`RUSAGE_CHILDREN`), `/proc/stat` busy fraction, and 1-minute load average are recorded per run.
Pairs with busy fraction `> 0.85` are flagged and never dropped silently.

Confirmation uses **10 paired seeds `[0..9]`** per instance, interleaved in balanced randomized
AB/BA order (`benchmarks.measurement.paired.randomized_order`) from deterministic block seeds
(`19100 + block_index * 100 + inst_index`). Anytime incumbent histories (`history_limit = 32`)
are recorded for every confirmation run to compute anytime gap curves, time-to-target (within 5%
of reference), feasible rate, and censored failure rate.

## Paired contrasts on confirmation cohort

Arm A is always the 10-algorithm `cooperative` (`default`) portfolio. Positive relative gain
`(cost_A - cost_B) / max(|cost_A|, 1e-12)` favors Arm B over `cooperative`; negative favors
`cooperative` over Arm B:

1. `independent_vs_coop` (Arm B = `independent`, 10 algorithms without pool sharing)
2. `best_single_vs_coop` (Arm B = calibrated `best_single`)
3. `multistart_vs_coop` (Arm B = `multistart`)
4. `loao_no_ils_vs_coop` (Arm B = `drop:ils`, 9 algorithms)
5. `loao_no_brkga_vs_coop` (Arm B = `drop:brkga`, 9 algorithms)
6. `loao_no_sa_vs_coop` (Arm B = `drop:sa`, 9 algorithms)
7. `loao_no_ipr_vs_coop` (Arm B = `drop:ipr`, 9 algorithms)

## External references

Run on the exact same confirmation cohort with independent verification and pinned provenance:

- **TSP:** deterministic seeded multi-start Nearest-Neighbor + 2-opt (`0.10s` wall limit, 10 seeds).
- **QAP:** deterministic seeded Taillard Robust Tabu Search (`0.10s` wall limit, 10 seeds).
- **MDKP:** HiGHS MILP via `scipy.optimize.milp` (`0.10s` wall limit, exact dual bound and status).
- **Pinned C++ v2/v3 RKO:** synthesized from `benchmarks/references/upstream-v3-230/summary.json`.

## Statistical criteria and go/no-go rules (#177, #115)

- **Summary:** per `(regime, contrast, family)`: wins/ties/losses, median and mean relative gain,
  95% bootstrap CI (5,000 resamples, RNG seed 191), exact two-sided sign-test p-value, and
  instance-level mean summary.
- **Practical margins:** `+0.005` (+0.5%) superiority, `-0.005` (-0.5%) material regression.
- **Go/no-go for #121 (coordination/reallocation) and #122–#124:**
  - If `cooperative` fails to beat `best_single` or `independent` in a family (or LOAO shows
    removing an algorithm improves quality), **GO** for bounded budget/stagnation reallocation
    (#121) and targeted per-family algorithm selection before adding new metaheuristics (#122–#124).
  - If `cooperative` beats both `independent` and `best_single` across all families with no
    regression, **NO-GO** for urgent reallocation changes; keep current cooperative portfolio.
