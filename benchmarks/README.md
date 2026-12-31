# Performance benchmarks

Each section identifies its workload and limits. Synthetic fixed-work and
allocation probes complement the historical Knapsack reference; no single case
establishes general optimization quality or native-code performance parity. The
[native engine study](#native-engine-versus-c-and-python) compares the compiled
backend with C++ on three problem families.
See [the C++ acceptance target and native-backend gates](../docs/performance.md)
for end-to-end quality/time/resource criteria; historical Python results must not
be merged with corrected-revision observations as if they were one experiment.

## Paired, interleaved measurement on a shared host (#176)

`measurement/` compares the time two commands need for the same work without waiting for an idle
host. Unlike the frozen studies on this page, which reproduce at
[`284653b`](https://github.com/MarcosPTProenca/rko-solver/tree/284653b/benchmarks), it is
maintained for native Rust arms; the statistics functions the older studies import are unchanged.
It is repository tooling, needs only Linux and the Python standard library, and no product build
depends on it.

```bash
cargo build --release --locked --manifest-path examples/native-knapsack/Cargo.toml
ARM="examples/native-knapsack/target/release/rko-knapsack solve \
  --instance examples/native-knapsack/instances/medium.json --seed {seed} \
  --max-evaluations 20000 --time-limit 600 --algorithms BRKGA,ILS,SA,GA"
python3 -m benchmarks.measurement.run --a "$ARM --threads 1" --b "$ARM --threads 4" \
  --pairs 20 --order-seed 176 --output threads.json
```

- Both arms of a pair share a seed and run back to back. Half of the pairs run A first and half B
  first, in a shuffled order fixed by `--order-seed`.
- An arm is any command that prints `evaluations.total` as JSON, as the `solve` command of a native
  package does. Pairs with different counts are left out of the ratio.
- The ratio is the geometric mean of B time over A time with a 95% bootstrap interval over pairs.
  `verdict` is `inconclusive` whenever the interval covers 1. The exact sign test is reported too.
- Each run records the one-minute load before and after, the busy share of every CPU sampled from
  `/proc/stat` every 0.25 s, the CPUs used by other processes, the stop reasons, and provenance
  (commit, executable SHA-256, arguments, kernel, CPU count, affinity and memory).
- The design is fixed work only. It says nothing about solution quality at equal wall time.
- Null and known-effect checks on synthetic timings run in CI (`tests/test_paired_measurement.py`).

### Validation under contention (2026-12-29)

One WSL2 host with 6 CPUs, while other processes were compiling and testing: median CPUs used by
others 5.2 to 5.5 of 6, one-minute load 11 to 14, 20 pairs each, `max_evaluations` reached by every
native search. Raw runs: [`references/paired-176/`](references/paired-176/).

| Check | Arm A | Arm B | Ratio B/A | 95% interval | Sign-test p | Verdict |
| --- | --- | --- | ---: | --- | ---: | --- |
| Null | Knapsack, 1 thread | identical | 1.062 | 0.926 to 1.211 | 0.50 | inconclusive (no false difference) |
| Known effect | `calibration`, 2000 units per evaluation | 2500 units | 1.196 | 1.057 to 1.357 | 0.12 | B slower |
| Matched comparison | Knapsack, 1 thread | 4 threads | 0.437 | 0.406 to 0.471 | 2e-6 | B faster |

- The injected 25% of extra work, diluted by interpreter startup, was detected by the interval but
  not by the sign test at 0.05. The null interval spans about ±14% around its centre at 20 pairs, far wider
  than the ±5% of the November validation at a load near 4. Effects of this size or smaller need more
  pairs or a quieter host.
- The thread comparison validates the harness on a large difference and replaces the retired #143
  Python comparison. Both arms reach the same evaluation count, but thread timing changes the search
  trajectory, so the work is equal in count, not identical. It is one instance under contention and
  is not a product performance claim.
- Not measured: a second host, a pinned control, and equal wall time. The idle-host control of
  [issue 99](#idle-host-control-issue-99) remains a separate, earlier observation.

## Paper set reference gap (#178)

`paper_set/reference_gap.py` runs every instance of the pinned set at a total budget of `1000 * n`
evaluations (`n` = cities, items or facilities) over seeds 0-9 and reports the gap to the pinned reference. It is a descriptive report, **not a
qualification**: there is no paired design, no statistical test and no performance claim.

```bash
cargo build --release --manifest-path benchmarks/paper_set/Cargo.toml
python3 -m benchmarks.paper_set.reference_gap \
  --binary benchmarks/paper_set/target/release/rko-paper-set \
  --cache-dir /tmp/rko-paper-set-cache \
  --output /tmp/rko-paper-set-gaps.json
```

The set has 53 instances: 10 TSPLIB, 7 `mknap1`, 30 `mknapcb1` and 6 QAPLIB. `1000 * n` is a project choice:
neither the project nor the RKO framework paper defines a budget. Change it with
`--evaluations-per-element`; the total must be divisible by 10 in `default` mode. Each row has one status: `gap`, `unknown_reference`,
`infeasible` (no gap) or `failed`; the command exits non-zero for the last two. Gaps are signed,
so a negative value means the run beat the reference.

| References | Kind | Source |
| --- | --- | --- |
| TSP | optimum | TSPLIB mirror `solutions` file (SHA-256 pinned) |
| `mknap1` | optimum | instance headers of OR-Library `mknap1.txt` |
| `mknapcb1` | best known | [OR-Library `mkcbres.txt`](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/mkcbres.txt), SHA-256 `b7965362550910ce93220f0522a0f5dbd7e6e3ea30640576ba1359a4ddfe9607` |
| QAP | best known | QAPLIB GitHub mirror `didoudiaz/QAP-instances` headers |

The `mkcbres.txt` values are the best feasible solutions found by the Chu and Beasley genetic
algorithm, not proven optima; later literature may report better ones. Only `mknapcb1`
(100 items, 5 constraints) is in the set; `mknapcb2` to `mknapcb9` are not pinned.

### Measured gaps at `1000 * n` evaluations

Commit `23b10e4`, `default` mode, one thread, seeds 0-9: 530 rows, all feasible and verified. Raw rows:
[`references/paper-set-gaps-23b10e4.json`](references/paper-set-gaps-23b10e4.json). Gaps are in percent. **Not a
qualification.** The budget is small for TSP, where a plain random-key decoder ends far from the optimum.

| Family | Instance | n | Evaluations | Median gap | Best gap | Worst gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tsp | eil51 | 51 | 51000 | 23.474 | 15.493 | 27.934 |
| tsp | berlin52 | 52 | 52000 | 29.680 | 17.237 | 38.093 |
| tsp | st70 | 70 | 70000 | 46.370 | 37.333 | 52.444 |
| tsp | kroA100 | 100 | 100000 | 85.687 | 79.452 | 97.387 |
| tsp | kroB100 | 100 | 100000 | 74.017 | 64.821 | 89.309 |
| tsp | ch150 | 150 | 150000 | 100.360 | 84.911 | 109.743 |
| tsp | tsp225 | 225 | 225000 | 103.511 | 85.546 | 123.544 |
| tsp | a280 | 280 | 280000 | 85.673 | 66.033 | 107.988 |
| tsp | pcb442 | 442 | 442000 | 183.638 | 166.934 | 202.151 |
| tsp | rat783 | 783 | 783000 | 183.523 | 167.443 | 201.965 |
| mdkp | mknap1:0 | 6 | 6000 | 0.000 | 0.000 | 0.000 |
| mdkp | mknap1:1 | 10 | 10000 | 0.000 | 0.000 | 0.000 |
| mdkp | mknap1:2 | 15 | 15000 | 0.000 | 0.000 | 0.000 |
| mdkp | mknap1:3 | 20 | 20000 | 0.082 | 0.000 | 0.980 |
| mdkp | mknap1:4 | 28 | 28000 | 0.081 | 0.000 | 0.323 |
| mdkp | mknap1:5 | 39 | 39000 | 0.565 | 0.132 | 1.309 |
| mdkp | mknap1:6 | 50 | 50000 | 0.877 | 0.079 | 1.651 |
| mdkp | mknapcb1:0 | 100 | 100000 | 4.645 | 1.915 | 5.611 |
| mdkp | mknapcb1:1 | 100 | 100000 | 4.546 | 2.785 | 4.935 |
| mdkp | mknapcb1:2 | 100 | 100000 | 3.624 | 1.987 | 5.494 |
| mdkp | mknapcb1:3 | 100 | 100000 | 4.162 | 2.320 | 6.799 |
| mdkp | mknapcb1:4 | 100 | 100000 | 4.404 | 2.826 | 6.127 |
| mdkp | mknapcb1:5 | 100 | 100000 | 4.563 | 2.836 | 6.411 |
| mdkp | mknapcb1:6 | 100 | 100000 | 4.253 | 3.114 | 6.666 |
| mdkp | mknapcb1:7 | 100 | 100000 | 4.218 | 2.939 | 6.002 |
| mdkp | mknapcb1:8 | 100 | 100000 | 4.592 | 2.800 | 6.756 |
| mdkp | mknapcb1:9 | 100 | 100000 | 3.685 | 1.540 | 4.338 |
| mdkp | mknapcb1:10 | 100 | 100000 | 2.814 | 2.159 | 3.546 |
| mdkp | mknapcb1:11 | 100 | 100000 | 2.028 | 1.721 | 3.439 |
| mdkp | mknapcb1:12 | 100 | 100000 | 1.699 | 0.584 | 3.105 |
| mdkp | mknapcb1:13 | 100 | 100000 | 2.083 | 1.069 | 3.014 |
| mdkp | mknapcb1:14 | 100 | 100000 | 2.439 | 1.803 | 3.252 |
| mdkp | mknapcb1:15 | 100 | 100000 | 1.883 | 1.437 | 3.513 |
| mdkp | mknapcb1:16 | 100 | 100000 | 2.165 | 1.419 | 3.713 |
| mdkp | mknapcb1:17 | 100 | 100000 | 2.173 | 1.060 | 3.210 |
| mdkp | mknapcb1:18 | 100 | 100000 | 2.285 | 1.296 | 3.731 |
| mdkp | mknapcb1:19 | 100 | 100000 | 2.045 | 1.279 | 3.156 |
| mdkp | mknapcb1:20 | 100 | 100000 | 1.514 | 0.694 | 1.919 |
| mdkp | mknapcb1:21 | 100 | 100000 | 1.280 | 0.962 | 2.062 |
| mdkp | mknapcb1:22 | 100 | 100000 | 1.349 | 1.087 | 1.716 |
| mdkp | mknapcb1:23 | 100 | 100000 | 1.276 | 0.648 | 1.799 |
| mdkp | mknapcb1:24 | 100 | 100000 | 1.033 | 0.805 | 1.824 |
| mdkp | mknapcb1:25 | 100 | 100000 | 1.510 | 0.953 | 1.771 |
| mdkp | mknapcb1:26 | 100 | 100000 | 1.263 | 0.850 | 2.025 |
| mdkp | mknapcb1:27 | 100 | 100000 | 1.118 | 0.811 | 1.578 |
| mdkp | mknapcb1:28 | 100 | 100000 | 1.584 | 1.181 | 2.182 |
| mdkp | mknapcb1:29 | 100 | 100000 | 1.438 | 0.886 | 2.053 |
| qap | nug12 | 12 | 12000 | 3.460 | 0.000 | 5.190 |
| qap | nug14 | 14 | 14000 | 2.071 | 0.789 | 4.931 |
| qap | nug20 | 20 | 20000 | 3.696 | 1.401 | 5.759 |
| qap | had12 | 12 | 12000 | 0.484 | 0.000 | 1.695 |
| qap | chr12a | 12 | 12000 | 22.016 | 12.961 | 44.996 |
| qap | tai12a | 12 | 12000 | 7.729 | 0.000 | 9.602 |

## Public-instance measurement protocol (#156)

`public/study.py` measures the unchanged solver on hash-verified public inputs.
It does not add problem-specific code to `src/`.

| Dataset | Selection | Reference |
| --- | --- | --- |
| TSPLIB | 10 fixed EUC_2D instances: eil51, berlin52, st70, kroA100, kroB100, ch150, tsp225, a280, pcb442, rat783 | Hash-verified mirror `solutions` table |
| KPLIB | Existing 15 pinned 500-item instances across five families | Exact capacity-indexed dynamic programming |
| OR-Library mknap1 | All **7** instances in the file | Declared optima, including fractional 8706.1 |
| OR-Library mknapcb1 | First 10 instances | None: header zeros mean unknown, not an optimum of zero |
| QAPLIB (#178) | Six pinned instances: nug12, nug14, nug20, had12, chr12a, tai12a | Header optimum or best-known value from the GitHub mirror `didoudiaz/QAP-instances`; the official QAPLIB table could not be reached from the host, so these values are not checked against it |

The full protocol has **48 instances, five arms, seeds 0–4, and budgets of 10
and 60 seconds**: 2,400 rows and at least **23 hours 20 minutes** of requested
solver time, before startup and preparation. This corrects #156's conflicting
four-arm acceptance text, six-instance mknap1 count, and six-hour estimate. The
QAP family was added by #178; the 2,100 rows of #156 remain valid and resume skips
them. The five arms are Rust's default portfolio, simulated annealing (`SA`), biased
random-key genetic algorithm (`BRKGA`), iterated local search (`ILS`), and Python's
default portfolio in process mode. Both engines use identical decoders; Rust
receives a Numba objective and Python receives picklable callbacks. QAP decodes
random keys by stable ascending sort into a facility order and scores the pairwise
flow times distance sum, checked against the direct pairwise oracle.

```bash
uv run python -m benchmarks.public.study --pilot --output /tmp/public-pilot.jsonl
uv run python -m benchmarks.public.study --pilot --resume --output /tmp/public-pilot.jsonl
uv run python -m benchmarks.public.report /tmp/public-pilot.jsonl
uv run python -m benchmarks.public.study --output /tmp/public-full.jsonl
uv run python -m benchmarks.public.study --resume --output /tmp/public-full.jsonl
```

`--pilot` uses the first instance of each of the five dataset groups, all five
arms, seed 0 and two seconds: 25 rows, not a quality qualification. A broader
smoke run uses `--seconds 2 --seeds 1` without `--pilot` and produces 240 rows.
Only the default full grid satisfies the requested five-seed, two-budget study.
No full-grid results are claimed by the smoke measurements below.

URLs and all SHA-256 digests are recorded in [`public/sources.py`](public/sources.py),
which reuses the existing pinned KPLIB digest table. Instance names include their
KPLIB directory, so repeated basenames cannot reuse another instance's compiled
objective or collide during resume. Inputs stay in `~/.cache/rko-public` (or
`--cache-dir`) and are never committed. Warm-cache loading requires no network.

TSPLIB distances use `floor(distance + 0.5)`. Sorting is stable in both engines,
including tied keys. Knapsacks select keys at least 0.5 and minimize negative
profit plus `1000 * sum(row_excess)`. Returned keys are independently checked;
the recomputed penalized cost must agree with the solver cost before a row is
written. Positive gaps mean worse than the reference: excess for minimization,
shortfall for maximization. Infeasible solutions and missing references have
null gaps; infeasible results never contribute to gap statistics.

`seconds` is the solver's requested search budget, which excludes solver startup.
`wall_seconds` includes solver construction, startup and the solve, but excludes
downloads, parsing, exact-reference calculation and shared Numba compilation.
Each instance's native objective is created and warmed once before any timed
solve. Evaluation rates use observed `wall_seconds`, not the requested budget.
These rates do not establish engine speedups or trajectory equivalence.

Rows record host, source commit, benchmark-source digest and schema version.
Resume rejects different provenance instead of blending campaigns; reports also
reject mixed provenance. Use a new output after changing benchmark code or
switching hosts/revisions. Corrupted resume input fails rather than silently
skipping unfinished work. Results from this Windows Subsystem for Linux host
are single-host evidence, not a portability claim.

### Reference run at `329b52e` (#156)

Raw rows: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/public-329b52e.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/public-329b52e.jsonl) (2,100 rows:
42 instances x 5 arms x seeds 0–4 x budgets 10 s and 60 s). Host: one Windows Subsystem for Linux
machine (`DESKTOP-HL0RTKA`), single run; background load was not controlled or measured. Benchmark code digest
`b912c7d208ce`. All 2,100 rows are feasible, every solver cost equals its independent checker cost,
and each row has a unique identity. Gaps are relative to the reference; `-` means the instance has no
reference (mknapcb1). Evaluation rates are observed per wall second, not speedups.

Reading limits: mknap1 is saturated (every arm reaches the declared optimum), so it does not rank the
arms. mknapcb1 has no reference, so it supports no gap claim. Results come from one host; the
TSPLIB and KPLIB gaps show the arms' ranking on these instances, not on other instances or hosts.

TSPLIB (50 rows per arm and budget):

| Arm | Seconds | Median gap | Best gap | Median evals/s |
| --- | ---: | ---: | ---: | ---: |
| python-process-default | 10 | 0.5492 | 0.0775 | 69742 |
| python-process-default | 60 | 0.3292 | 0.0371 | 79591 |
| rust-BRKGA | 10 | 0.5401 | 0.0728 | 259385 |
| rust-BRKGA | 60 | 0.3996 | 0.0743 | 267291 |
| rust-ILS | 10 | 0.1461 | 0.0000 | 509639 |
| rust-ILS | 60 | 0.0930 | 0.0000 | 537521 |
| rust-SA | 10 | 0.9240 | 0.0352 | 307852 |
| rust-SA | 60 | 0.5956 | 0.0141 | 323596 |
| rust-default | 10 | 0.1580 | 0.0000 | 1123123 |
| rust-default | 60 | 0.1170 | 0.0000 | 1147590 |

KPLIB (75 rows per arm and budget):

| Arm | Seconds | Median gap | Best gap | Median evals/s |
| --- | ---: | ---: | ---: | ---: |
| python-process-default | 10 | 0.0200 | 0.0000 | 133701 |
| python-process-default | 60 | 0.0058 | 0.0000 | 149843 |
| rust-BRKGA | 10 | 0.0070 | 0.0000 | 198055 |
| rust-BRKGA | 60 | 0.0017 | 0.0000 | 212644 |
| rust-ILS | 10 | 0.0013 | 0.0000 | 1996799 |
| rust-ILS | 60 | 0.0002 | 0.0000 | 2019122 |
| rust-SA | 10 | 0.0102 | 0.0000 | 314783 |
| rust-SA | 60 | 0.0043 | 0.0000 | 303725 |
| rust-default | 10 | 0.0004 | 0.0000 | 3061621 |
| rust-default | 60 | 0.0001 | 0.0000 | 3139264 |

OR-Library mknap1 (35 rows per arm and budget): the best seed of every arm, budget and instance
reaches the declared optimum (gap 0.0000). Individual seeds do not always reach it: 24 of the 350
rows have a positive gap.

OR-Library mknapcb1 (50 rows per arm and budget, no reference): evaluation rates only; the gap
columns are empty by design. Rust default median rate 6.4 M evals/s at 10 s versus 0.2 M for the
Python process arm.

### Exact swap delta on TSPLIB (#157)

Raw rows: [`references/delta-tsplib-fec633a.jsonl`](references/delta-tsplib-fec633a.jsonl) (600 rows:
10 TSPLIB instances x 6 arms x seeds 0\u20134 x budgets 10 s and 60 s), commit `fec633a`, one host.
That hash predates a rebase onto `main` at `5038a1d`; the measured engine, Python and benchmark sources are unchanged by it.
Arms `+delta` pass an exact Numba `swap_delta` to the Rust engine; their plain counterparts run the
same objective without it. Every row is feasible; solver cost equals checker cost on all 600 rows.

Result: the stateless delta **does not improve** quality here, and it **lowers the evaluation rate**.
The sign tests show no detectable difference (p from 0.18 to 1.00, no multiplicity correction).
The likely cause is structural: the stateless hook receives only the keys, so it sorts them again
(O(n log n)), the same order of work as a full evaluation, and it does not keep the tour between
calls. The O(1) path of the built-in `Tsp` (Rust incremental state) is not measured by this study,
because the study uses the Numba objective; no speedup is claimed for it.

Controls and limits:

- `rust-SA+delta` is a control, not a test of the delta: simulated annealing does not perform swap
  sweeps, so it reports zero delta evaluations, and its gap difference from `rust-SA` (0.94 vs 0.88
  at 10 s) measures run-to-run variance on this host.
- Zero delta evaluations occur in all 100 `rust-SA+delta` runs (expected, since SA does no swap
  sweep), in 10 of 100 `rust-ILS+delta` runs and in 15 of 100 `rust-default+delta` runs. In the
  two arms that do use swaps, every zero run is on `pcb442` or `rat783`: for `rat783` at 60 s, all
  five default-portfolio seeds recorded zero exact swap probes.
- Budgets are wall-clock; a trajectory-equality check runs with a fixed evaluation budget in
  `tests/rko/test_numba_swap_delta.py`, not in this study.
- The `+delta` rows carry the same `benchmark_sha256` as the code at `fec633a`. The digest changes
  once `benchmarks/public/delta_report.py` is added, so these rows can no longer be resumed.

Tables reproduce with `uv run python -m benchmarks.public.delta_report benchmarks/references/delta-tsplib-fec633a.jsonl`:

| Arm | Seconds | Median gap | Best gap | Median evals/s | Delta evals (share) |
| --- | ---: | ---: | ---: | ---: | ---: |
| rust-ILS | 10 | 0.1591 | 0.0000 | 579478 | 0.000 |
| rust-ILS | 60 | 0.1000 | 0.0000 | 650512 | 0.000 |
| rust-ILS+delta | 10 | 0.1681 | 0.0000 | 526439 | 0.215 |
| rust-ILS+delta | 60 | 0.1086 | 0.0000 | 543828 | 0.214 |
| rust-SA | 10 | 0.8776 | 0.0352 | 280063 | 0.000 |
| rust-SA | 60 | 0.5875 | 0.0070 | 294484 | 0.000 |
| rust-SA+delta | 10 | 0.9383 | 0.0141 | 264796 | 0.000 |
| rust-SA+delta | 60 | 0.6181 | 0.0057 | 306958 | 0.000 |
| rust-default | 10 | 0.1671 | 0.0117 | 1126083 | 0.000 |
| rust-default | 60 | 0.1297 | 0.0000 | 1171498 | 0.000 |
| rust-default+delta | 10 | 0.1698 | 0.0000 | 947198 | 0.108 |
| rust-default+delta | 60 | 0.1146 | 0.0000 | 1172046 | 0.115 |

| Algorithm | Seconds | Wins | Losses | Ties | Sign-test p | Median rel. diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 10 | 6 | 3 | 1 | 0.508 | -0.00917 |
| default | 60 | 6 | 4 | 0 | 0.754 | -0.00390 |
| SA | 10 | 4 | 5 | 1 | 1.000 | +0.00695 |
| SA | 60 | 3 | 7 | 0 | 0.344 | +0.00623 |
| ILS | 10 | 3 | 6 | 1 | 0.508 | +0.00315 |
| ILS | 60 | 2 | 7 | 1 | 0.180 | +0.00642 |

## Native end-to-end cost (#105)

Unlike the historical studies on this page, `measurement/native_cost.py` runs on `main`. It builds the
two example packages with a cold target directory and launches the executables as separate
processes. It needs Linux, Cargo, Git and GNU `time`:

```bash
python3 -m benchmarks.measurement.native_cost --output results/native-cost.jsonl
```

Defaults: seeds 0-9, three cold builds per package with two Cargo jobs, 20,000 evaluations per
search for fixed work and one second for real-clock runs. Instances are the shipped
`medium.json` and `grid36.tsp` plus a generated 1000-city TSP (generator seed 105). Every row
keeps its wall time, peak resident set and the CPU busy share of the host probed just before
it; a row is `contaminated` above 5%. Rerun on a quiet host before reading any time as a
baseline. No row supports a speed or quality comparison.

The recorded run [`references/native-cost-f6fd8cd.jsonl`](references/native-cost-f6fd8cd.jsonl)
(revision `f6fd8cd`, default settings) is **partly contaminated**: 42 of its 219 measured rows carry
the label, spread over every phase, including 3 of 6 cold builds and 2 of 3 process-tree samples
(median host busy share before a row 1.7%, up to 48%). Filter on `contaminated` before reading a time,
and treat cold builds and process trees as not yet established. It is one host and one run.

The earlier run [`references/native-cost-c5d47d0.jsonl`](references/native-cost-c5d47d0.jsonl) (revision
`c5d47d0`) is kept as recorded; 217 of its 219 measured rows are contaminated.

| Item of #105 | Native workflow |
| --- | --- |
| Whole public-API invocations | Measured: launch to exit of `--help`, `validate`, `solve` and `verify`; `solve_seconds` times the library call `run_portfolio` |
| Process portfolios | Out of scope: the process backend left with the Python package; a portfolio is threads of one process. `solve` is measured with one and two threads |
| Realistic expensive callbacks | Out of scope: decoders are statically linked Rust and no package here has a simulation-class objective. The 1000-city TSP only shows cost at a larger size |
| Stage counters | Measured as the CLI reports them: read, solve and verify seconds, evaluations per search and of initialization, stop reason. Out of scope: timers inside an evaluation, which would instrument the hot path |
| Peak process-tree memory | Measured: GNU `time` peak of each executable, sampled tree sum for cold builds and one sampled `solve` per instance |
| Real-clock adaptive quality | Recorded: `fixed` and `adaptive` in alternating order under one time limit. Judging them belongs to #279 |
| C++ equal-resource comparisons | Out of scope: C++ is a retired research asset without these packages' decoders and input contract, so semantics do not match (#356) |

The build row's `peak_rss_kib` is the largest single process and `peak_tree_rss_kib` the sum
sampled every 20 ms, which counts shared pages more than once. Wall times include the GNU
`time` wrapper. Downloading dependencies is excluded from the cold build.

## Layout

Run studies from the repository root with `uv run --locked python -m benchmarks.<group>.<study>`.
The benchmark package is repository-only; it is not installed with the solver.

| Directory | Purpose |
| --- | --- |
| `runtime/` | Fixed-work profiling, callback overhead, startup, scheduling and resource diagnostics. |
| `algorithms/` | Operator, population, adaptation, elite-pool and prefill studies. |
| `measurement/` | Paired, interleaved fixed-work timing on a shared host. |
| `engines/` | Engine comparisons, native-study reports and the throughput-ratio gate. |
| `modeling/` | Model validation, independent references, provenance and overhead measurements. |
| `problems/` | Shared numerical problem definitions and exact Knapsack reference helpers. |
| `tuning/` | Existing tuner comparisons, preset selection and held-out confirmation. |
| `self_evolve/` | Existing bounded decoder-evolution studies and worker-image configuration. |
| `confirmation_study/` | Results, raw cells and frozen decoders of the sealed decoder confirmation (#179). |
| `references/` | Identified historical measurements, retained without rewriting their contents. |
| `figures/` | Maintained visual summaries derived from the identified evidence. |
| `modeling-data/` | Provenance and licenses for the model fixtures. |

For example:

```bash
uv run --locked python -m benchmarks.runtime.performance_profile --dimension 4 --evaluations 8
uv run --locked python -m benchmarks.algorithms.ipr_diagnosis --evaluations 64 --seeds 1 --dimension 20
uv run --locked python -m benchmarks.engines.native_report --help
```

Use the grouped module paths in new commands; the old flat module paths are not retained as aliases.
The Knapsack comparison's default output is now `results/cpp-python-knapsack-reference.csv`, not
an additional file beside the benchmark source. Explicit `--output` paths remain supported.

Reference files keep their original source hashes, paths, versions, cohorts and outcomes. Those
fields describe the historical run, not the current layout. Moving study source changes the
identity of new runs: use a fresh study directory when a source-pinned campaign rejects resume,
rather than rewriting historical metadata to force compatibility. This reorganization is not a
new measurement or a performance claim.

## Promotion gate (#115)

`benchmarks/gate` is the canonical gate. It runs a baseline and a candidate `rko-gate` over paired
instances at equal evaluations and exits 0 (pass), 1 (non-inferiority not shown) or 2 (untrusted
run or bad arguments). It needs Python 3.12 and Cargo only.

```bash
python3 -m benchmarks.gate.run --baseline origin/main --candidate HEAD --cohort confirmation --evaluations 20000 --families all --output /tmp/gate.jsonl
python3 -m benchmarks.gate.run --baseline /path/rko-gate --candidate /path/rko-gate --instances 3 --smoke --evaluations 200 --output /tmp/smoke.jsonl
```

Each arm is an executable path or a git revision, which is exported outside the repository and
built with `cargo build --release --locked`. A revision must already contain the
`rko-gate verify` command; older ones cannot be a baseline. `--baseline-mode` and
`--candidate-mode` (`brkga_ils`, the default, `default` or `multistart`) compare configurations.

- **Families.** The default is `knapsack,rastrigin`; `ackley`, `rosenbrock`, `tsp`, `mdkp` and
  `qap` are opt-in (`all` selects the seven). Generated instances come from disjoint
  `calibration`, `test` and `confirmation` cohorts.
- **Sample.** At least 15 instances per family. `--smoke` allows fewer and marks the verdict
  non-qualifying, as does `--cohort calibration`. `--replicates` adds seeds per instance, which
  are averaged: the statistical unit is the instance.
- **Margins.** `max(--margin * |median baseline cost|, floor)` with `--margin 0.02` and
  `--floor 0.05` (`--floors family=value`), in cost units. The median comes from baseline runs on
  the calibration cohort, and every margin is written to the output before the first trial.
- **Checks.** Every run must report exactly the requested evaluations and the requested instance;
  the baseline binary rebuilds the instance and re-scores the candidate's keys; both arms must
  report the same fingerprint of the instance data. Any mismatch aborts with status 2. A family
  with an infeasible incumbent on either side fails.
- **Decision.** One-sided percentile bootstrap (10,000 resamples) of the mean paired difference
  against the margin, with a Holm step-down across families; every family must pass. Requiring
  every family already bounds the false-pass rate, so Holm only makes the gate stricter. With 15
  instances the percentile bootstrap is somewhat optimistic about its coverage.
- **Output.** A new JSONL file (never overwritten) with the plan, binary hashes, host, margins,
  every raw run with its load and time, and the verdict.

`--families paper-tsp,paper-mdkp,paper-qap` runs public instances through `rko-paper-set` (built
from the revisions, or given by `--baseline-paper-set` and `--candidate-paper-set`), downloading
digest-verified files into `--paper-cache`. Differences are relative,
`(candidate - baseline) / |baseline|`, and the margin is `--margin` itself. `--cohort` selects one
of the fixed cohorts in `gate/public_set.py`:

| Family | `calibration` (non-qualifying) | `test` | `confirmation` |
| --- | --- | --- | --- |
| `paper-tsp` | the 10 #178 instances | 15 other TSPLIB `EUC_2D` | 15 other TSPLIB `EUC_2D` |
| `paper-qap` | the 6 #178 instances | 15 other QAPLIB | 15 other QAPLIB |
| `paper-mdkp` | 7 `mknap1` | 15 even `mknapcb1` | 15 odd `mknapcb1` |

The baseline's `rko-paper-set verify` re-scores every reported key vector, and both binaries must
report the same fingerprint of the parsed instance data. A baseline revision must therefore already
contain that command. Limits: the `mknapcb1` instances were already reported above, so they are not
unseen data, and only they keep the MDKP cohorts at 15; `brkga_ils` maps to the `rko-paper-set`
default portfolio.

A pass shows non-inferiority on the families run, not superiority, and a smoke run shows only that
the command works.

## Frozen Python gate and overhead profile

`engines/gate.py` is the earlier gate of the retired Python package. It is kept unchanged as
research code, because utility studies import it, and runs only at revision `284653b`. Do not use
it to promote a change; use the gate above. It compares a candidate engine configuration with a baseline on 500-item KPLIB
Knapsack (exact optimum) and shifted Rastrigin (100 and 300 dimensions, optimum 0; 30 was dropped because every budget
saturates it), at 2 s, 10 s and an equal `max_evaluations` budget, with three replicates and calibration and test instances
drawn from different seeds. Every JSONL row records the SHA-256 of the native extension, the git
commit, the host, the budget and the absolute gap to the reference value; the run is refused when
the extension cannot be hashed. A cell passes only if the upper bound of the 95% bootstrap
interval (10,000 resamples) of the paired median difference is at most the margin and the Holm-adjusted one-sided signed-rank p is below 0.05. The margin is
`max(0.02 * median baseline gap, floor)`; the floor is 0.05 for each family (percentage points of
the optimum for Knapsack, raw objective value for the continuous families), set with
`--floor knapsack=0.05,rastrigin=0.05`, and the report prints the effective margin and which term set
it. Cells with fewer than 15 paired instances are `inconclusive`. The `evals` budget runs the Rust engine with `n_jobs=1` (algorithms in sequence, each capped by
`max_evaluations`) and a 600 s time cap (`--evals-time-cap`) so the evaluation cap is the active
limit and thread timing cannot change the result; rows record `n_jobs` and `time_cap`. Time-budget cells are noisy on a 6-CPU machine
running 10 engine threads. The full run takes hours; `--quick` uses 3 instances and 1 s.

To compare two configurations with the same native binary, interleaved in the same instant (no
machine-load bias between a recorded baseline and a candidate), give a live `--baseline` spec and
override solver `config.toml` keys per side with the repeatable `--candidate-option KEY=VALUE` and
`--baseline-option KEY=VALUE`. A bare key resolves to the unique `config.toml` key of that name
(`progress_schedule`) and `table.key` (`run.pool_size`) is explicit. The
gate copies the default parameter directory to a temporary directory, rewrites the keys there and
passes it as `params_dir`. Values are parsed with the type of the default (bool, int, float, str);
unknown, ambiguous, repeated or mistyped options are refused before any trial, and
`--baseline-option` is refused with a JSONL baseline. Every row records `spec` and the applied
`options`.

The blending crossover of Nelder-Mead is compared the same way. `blend_kernel` (`dense` or `sparse`) and
`blend_mutation_rate` (`0.02` default, the legacy rate; `0.01` is the v3 rate) are independent
settings, so the 1% versus 2% and dense versus sparse comparisons use the same command:

```bash
uv run python -m benchmarks.engines.gate --candidate rust --baseline rust --candidate-option blend_kernel=sparse --candidate-option blend_mutation_rate=0.01 --baseline-option blend_kernel=dense --baseline-option blend_mutation_rate=0.02 --families knapsack,rastrigin --budgets evals --evaluations 100000 --split confirmation --instances 20 --replicates 5 --output /tmp/gate-blend.jsonl
```

Each row records the applied options as `run.blend_kernel` and `run.blend_mutation_rate`. The
mutation-rate experiment is an equal-evaluation comparison; it is not a quality claim until
the qualification in #279 is complete.

The opt-in families `ackley` and `rosenbrock` (100 and 300 dimensions, optimum 0) and the
combinatorial `tsp`, `qap` and `mdkp` (default sizes 100, 20 and 250; sized names such as `tsp-50`
are accepted) are not in the default `--families knapsack,rastrigin`, so default runs are unchanged.
Ackley (`[-5, 5)`, multimodal funnel) and Rosenbrock (`[-2.048, 2.048)`, narrow curved valley) use
seeded shifts drawn from their own seed label, so they do not share shifts with Rastrigin. The
gate scores them with an independent NumPy evaluation of the same formula; the compiled Numba
objective is the one the solver runs, and `tests/benchmarks/test_continuous_families.py` checks
that the two agree and that the optimum scores zero.

```bash
uv run python -m benchmarks.engines.gate --candidate rust/SA --baseline rust/ILS --quick --output /tmp/gate.jsonl
uv run python -m benchmarks.engines.gate --candidate rust --baseline rust --families ackley,rosenbrock --budgets evals --evaluations 20000 --instances 3 --replicates 2 --split test --output gate-continuous-pilot.jsonl
uv run python -m benchmarks.engines.gate --candidate rust --baseline gate-main.jsonl --families knapsack,rastrigin --budgets 2,10,evals --replicates 3 --output gate-branch.jsonl
uv run python -m benchmarks.engines.gate --candidate rust --baseline rust --candidate-option progress_schedule=true --baseline-option progress_schedule=false --quick --output /tmp/gate-ab.jsonl
uv run python -m benchmarks.engines.gate --candidate rust --baseline rust --candidate-option improvement_schedule=true --baseline-option improvement_schedule=false --quick --output /tmp/gate-improvement-ab.jsonl
uv run python -m benchmarks.runtime.overhead --quick
```

For a fresh cohort after exploratory runs, use `--split confirmation` (1–100 instances per
family). It reserves 20 calibration IDs and the historical test selections for counts 1–100
per KPLIB type, then draws a fixed, disjoint 20-ID confirmation pool per type. Smaller counts
are prefixes of the same round-robin selection. Rastrigin uses a new seed and separate input
filenames. The old `test` default, its selections and the calibration inputs remain unchanged.
The reservation does not cover historical test runs requesting more than 100 instances, or
other benchmark tools that may already have used the same public KPLIB data.

Freeze hypotheses, budgets and tolerances before inspecting confirmation outcomes. Deterministic
A/A equality does not justify a positive noise floor; between-seed spread is not acceptable
regression. To use only the existing relative tolerance, pass `--floor knapsack=0,rastrigin=0`;
this is still a 2% relative margin when baseline gap is positive, not a zero-margin test.
A passing non-inferiority result does not demonstrate superiority.

```bash
uv run python -m benchmarks.engines.gate --candidate rust --baseline rust --candidate-option progress_schedule=true --baseline-option progress_schedule=false --split confirmation --instances 20 --replicates 5 --budgets evals --evaluations 100000 --margin 0.02 --floor knapsack=0,rastrigin=0 --output /tmp/gate-confirmation.jsonl
```

`runtime/overhead.py` reports evaluations per second per algorithm (ILS, BRKGA, SA, GA, PSO) for
an O(1) objective at n = 10, 100 and 1000 on one native thread. With `perf` installed it also
prints the five heaviest symbols, and with `cargo flamegraph` it writes an SVG; otherwise it
prints the commands and still exits zero.

## Bounded model decoder development port

`modeling/cases.py`, `modeling/validation.py` and `modeling/overhead.py` now use
`rko_solver`. Model execution is explicitly Python with sequential/thread/process
scheduling; repair defaults to continuous with a common 1,024-sweep cap.

```bash
uv run --locked --group model-validation --extra pyomo --extra pulp --extra mathopt python -m benchmarks.modeling.validation --repair continuous --repair-max-sweeps 1024 --seeds 10 --time-limit 0.5 --output docs/audits/my-renamed-model-validation.jsonl
uv run --locked python -m benchmarks.modeling.overhead --baseline 8917000 --repeats 51 --target-seconds 0.8 --output docs/audits/my-renamed-model-overhead.json
```

Preserved **historical**, unmodified evidence from the qualified pre-rename source:

- [Restored campaign](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/modeling-validation-reference-13b6934.jsonl): 480 runs,
  420 feasible, zero semantic/execution errors; exact-demand transport60/60.
- [Same-source box control](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/modeling-validation-box-reference-13b6934.jsonl):
  480 runs,314 feasible, exact-demand0/60 at identical tolerances/models/budgets.
- [Archive/IPC and feature costs](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/modeling-overhead-reference-13b6934.json) and
  [platform qualification](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/modeling-platform-reference-13b6934.json) identify
  their original13b6934 source, not the renamed port.

No historical JSON source hashes or package paths were rewritten. Current feature
and API tests run in the canonical checkout, but the stricter structure/type gate
still fails on transferred code. Refactor without weakening its ratchet, then
refresh full platform/package/performance evidence before calling the port ready.
[Model contracts](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/modeling.md) and [historical results](../docs/model-validation.md)
explain bounds, integer limits, independent checks and publication restrictions.

## Original-decoder decision recording overhead

`decision_traces.py` compares disabled/enabled bounded recording at identical completed
evaluation counts for cheap/heavier generic vector callbacks. Timing and Python
allocation sampling use separate equal-work passes. No search-quality, zero-overhead,
whole-process RSS or generic engine speedup claim follows from these observations.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python -m benchmarks.runtime.decision_traces --evaluations 1000 --dimension 64 --repeats 3
```

See [recording limits and interpretation](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/decision-traces.md). Keep raw JSON
and its source/runtime context when comparing runs; measure process transport
separately for your workload.

## Source-identified fixed-work baseline

```bash
uv run --locked python -m benchmarks.runtime.performance_profile --dimension 20 --evaluations 64
uv run --locked python -m benchmarks.runtime.performance_profile --dimension 20 --evaluations 64 --profile
```

This entry point reuses `fixed_work` and emits one JSON object with source/config/
helper hashes, Git/environment observations and replay fingerprints. Optional
cProfile output reports the top 20 functions by exclusive time. Search timing
excludes setup/startup; profiling includes runner construction and pool seeding.
Profiled times are diagnostic, not acceptance evidence. CPU observations do not
certify native teams or isolation. No memory, whole-solver or C++ claim follows.
See the [contract checklist and measurement boundaries](../docs/performance-baseline.md).
Do not run competing experiments on the protected historical benchmark's host.

## Hosted fixed-work baseline screening

The [baseline workflow](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/.github/workflows/performance-study.yml) collects 216
plain/profiled observations on hosted runners, never on the protected historical
benchmark's host. It retains raw JSONL and host observations, validates 108 exact
replay pairs across 36 groups, and uploads a compact report. Profile totals include
runner setup; unprofiled search times do not. These are descriptive three-seed
synthetic screens, not speedup, quality, stage-completion or C++ evidence.

To validate downloaded raw shards:

```bash
uv run --locked python -m benchmarks.runtime.performance_report --input-dir raw --output report/summary.json
```

The report rejects duplicates, missing pairs, changed replay, invalid times and
mixed source/runtime identities. It does not invent zero cost for functions missing
from truncated top lists. See [scope and limits](../docs/performance-baseline.md#hosted-fixed-work-screening).

## Invocation and resource study

The [hosted invocation workflow](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/.github/workflows/invocation-study.yml) reuses
`startup_stages.py`, `process_budget.py` and `native_threads.py`. It validates six
startup solves, twelve portfolio/resource solves and 36 native-callback prefix
observations plus two parent-only controls, preserving raw stdout/stderr, helper/
source identity, host observations and copied native-thread settings.

`process_budget.py` records constructor-plus-solve `invocation_seconds`, internal
`elapsed_seconds` and per-search metadata. Sampled coordinator/direct-child RSS
is not unique physical memory or an exact peak. A fresh entire probe process is
not one cold solver invocation; the different probes/VMs must not be pooled.
See [timing, memory and resource boundaries](../docs/invocation-profile.md).

## Spawn startup and installation layout

```bash
uv run --locked python -m benchmarks.runtime.startup_stages
```

This guarded benchmark instruments real parent validation, manager startup,
worker entry/preparation and first decoder calls. It checks every observed
worker's first keys against its reported execution seed, validates final keys/
objective and reports environment/source paths. `--repeats 1` supports alternating
separate interpreter environments; the default runs three one/four-worker pairs.

Explicit reference: [https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/startup-layout-reference.jsonl](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/startup-layout-reference.jsonl),
2026-10-19 WSL2, four available CPUs, CPython 3.14.8 / NumPy 2.4.3, baseline
`efc40e3`. Eighteen solves alternated three installation layouts, using the same
32 installed distribution name/version pairs and byte-identical 55 installed
Python/TOML files. All used the full ten-algorithm online portfolio, 128 keys,
seed 42 and a 0.2-second common search budget. The checkout, benchmark script,
working directory and temporary observation filesystem stayed fixed.

| Installation layout | Workers | End-to-end median (s) | Manager-start median (s) | Latest first-callback median (s) |
| --- | ---: | ---: | ---: | ---: |
| Windows-mounted environment + editable Windows-mounted source | 1 | 5.507 | 2.336 | 5.116 |
| Linux-local environment + same editable source | 1 | 3.550 | 1.468 | 3.192 |
| Linux-local environment + non-editable Linux-local installation | 1 | 1.559 | 0.494 | 1.115 |
| Windows-mounted environment + editable Windows-mounted source | 4 | 6.174 | 2.298 | 5.746 |
| Linux-local environment + same editable source | 4 | 4.262 | 1.585 | 3.840 |
| Linux-local environment + non-editable Linux-local installation | 4 | 1.786 | 0.493 | 1.363 |

The last layout reduced these environment-specific end-to-end medians by about
71–72%. This is **installation/filesystem evidence, not a library optimization**.
Latest first callback means the maximum across workers in each trial, then the
median across three trials. Parent construction medians were 0.111–0.129 s for
the mounted installation and 0.009–0.014 s for the local non-editable installation;
removing fail-fast validation would miss most of the observed delay.

Fresh processes do not imply cold OS caches. Instrumentation, WSL storage and host
load affect timings; preliminary runs varied substantially. Budgets differ by
worker cap and timed trajectories may differ: these are not equal-work throughput,
RSS, quality or native-Windows results. Imports and spawn remain nonzero even in
the fastest layout. No import protocol, worker architecture or validation was
changed. See [WSL setup guidance](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/running.md#wsl-startup-and-virtual-environment-placement).

## Native engine versus C++ and Python

The compiled engine (`engine="rust"`, [guide](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/native.md)) was compared with the
pinned C++ reference and with the Python engine on three problem families and four ways of
defining a problem. **Every claim is limited to the named problems, budgets, machine and
parameter grids.** The library is general and Knapsack is only an example problem, so no
optimization or default was chosen from Knapsack evidence alone.

### Protocol

- **Identification.** Native engine at Git `7d1134e` (recorded in every raw row with the
  host, compiler, interpreter and, for the native binary, its hash). C++ reference `126e358`
  with the same 64-bit Knapsack patch as the section below; TSP and Rastrigin replace only
  `Problem.h`; all three widen written keys to 17 digits. WSL2 on an Intel Core i7-1255U with
  6 logical CPUs, CPython 3.14.4, NumPy 2.4.3, g++ 15.2, rustc 1.98.0, Numba 0.68.
- **Three disjoint instance sets.** The native Nelder-Mead pool policy was screened on a
  subset of the pinned sample above. The descent order, the IPR seeding and the worker default
  were chosen on a **calibration** set (seed `20261020`). The numbers below come from a
  different **held-out** set (seed `20261031`) that no decision used. KPLIB selection seeds
  were checked to share no instance with the pinned sample, the calibration set or the first
  held-out round.
- **Problems.** (1) 15 KPLIB 500-item Knapsack instances scored against exact optima. (2)
  Euclidean TSP with rounded distances decoded by sorting keys: 6 instances of 100 cities
  and 6 of 300. (3) Shifted Rastrigin over `[-5.12, 5.12)`: 6 instances of 30 and 6 of 100
  dimensions. None has constant-time move evaluation; Knapsack runs through the same
  generic evaluation path (the telemetry wrapper does not expose an incremental evaluator).
- **Settings.** One algorithm at a time (one thread) and the ten-algorithm default portfolio
  (ten threads on both sides, on six logical CPUs), adaptive control, pool size 10,
  sequential-acceptance local search (strategy 1, the C++ benchmark setting), three
  replicates, nominal budget 2 s unless stated. Implementations run sequentially, alternating
  order. Native and C++ both use the C++ online parameter grids, so the comparison is engine
  against engine; Python-defined problems use the same grids through generated TOML files.
- **Scoring.** Every returned key vector is decoded and scored again in Python and must
  equal the reported objective (Knapsack/TSP exactly, C++ Rastrigin to its six printed
  decimals). Scores are lower-is-better; the statistics are described under "Results at a
  glance". **All 5,775 first-round trials and the 3,429 C++ backend trials completed; none
  failed.**

<!-- native-report:start -->
<!-- Generated by `python -m benchmarks.engines.native_report render`; do not edit. -->

### Results at a glance

🟢 contender significantly better · ⚪ no significant difference (a tie) · 🔴 significantly worse · ⚠️ too few instances to decide.

![Outcome of every round](figures/scoreboard.svg)

- 🏆 **Rust engine against the C++ reference:** won 8 of 11 rounds, tied 3, lost 0.
- 🐍 **Objective written in Python, against the C++ reference:** Numba is better in Knapsack, TSP, Rastrigin; NumPy block objectives are better in Knapsack; worse in TSP, Rastrigin.
- ✅ **C++ backend parity:** 0 solver comparisons worse than the pinned driver, 17 of 33 proven equivalent within the margins below (the rest are inconclusive, not different).

| Round | Family | Contenders | Outcome | 🟢 / ⚪ / 🔴 | Ranking (mean rank) |
| --- | --- | --- | --- | :---: | --- |
| Engines at 2 s, one algorithm at a time | Knapsack (15) | C++ reference vs Rust engine | 🏆 **Rust engine** | 9 / 3 / 0 | 🥇 Rust engine (1.18) · 🥈 C++ reference (1.82) |
| Engines at 2 s, one algorithm at a time | TSP (12) | C++ reference vs Rust engine | 🏆 **Rust engine** | 5 / 7 / 0 | 🥇 Rust engine (1.19) · 🥈 C++ reference (1.81) |
| Engines at 2 s, one algorithm at a time | Rastrigin (12) | C++ reference vs Rust engine | 🏆 **Rust engine** | 2 / 10 / 0 | 🥇 Rust engine (1.33) · 🥈 C++ reference (1.67) |
| Equal wall time | Knapsack (15) | C++ reference vs Rust engine | 🏆 **Rust engine** | 2 / 2 / 0 | 🥇 Rust engine (1.30) · 🥈 C++ reference (1.70) |
| Equal wall time | TSP (12) | C++ reference vs Rust engine | 🏆 **Rust engine** | 4 / 0 / 0 | 🥇 Rust engine (1.10) · 🥈 C++ reference (1.90) |
| Default portfolio at 2 s | Knapsack (15) | C++ reference vs Rust engine | 🏆 **Rust engine** | 1 / 0 / 0 | 🥇 Rust engine (1.10) · 🥈 C++ reference (1.90) |
| Default portfolio at 2 s | TSP (12) | C++ reference vs Rust engine | 🏆 **Rust engine** | 1 / 0 / 0 | 🥇 Rust engine (1.00) · 🥈 C++ reference (2.00) |
| Default portfolio at 2 s | Rastrigin (12) | C++ reference vs Rust engine | 🤝 **tie** | 0 / 1 / 0 | 🥇 Rust engine (1.46) · 🥈 C++ reference (1.54) |
| Default portfolio at 10 s | Knapsack (15) | C++ reference vs Rust engine | 🤝 **tie** | 0 / 1 / 0 | 🥇 Rust engine (1.27) · 🥈 C++ reference (1.73) |
| Default portfolio at 10 s | TSP (12) | C++ reference vs Rust engine | 🏆 **Rust engine** | 1 / 0 / 0 | 🥇 Rust engine (1.17) · 🥈 C++ reference (1.83) |
| Default portfolio at 10 s | Rastrigin (12) | C++ reference vs Rust engine | 🤝 **tie** | 0 / 1 / 0 | 🥇 C++ reference (1.50) · 🥇 Rust engine (1.50) |
| Objective written in Python | Knapsack (15) | C++ reference vs Rust + Numba objective vs Rust + NumPy block objective | 🏆 **Rust + Numba objective** | 4 / 2 / 0 | 🥇 Rust + Numba objective (1.21) · 🥈 Rust + NumPy block objective (2.17) · 🥉 C++ reference (2.62) |
| Objective written in Python | TSP (12) | C++ reference vs Rust + Numba objective vs Rust + NumPy block objective | 🏆 **Rust + Numba objective** | 3 / 2 / 1 | 🥇 Rust + Numba objective (1.00) · 🥈 C++ reference (2.42) · 🥉 Rust + NumPy block objective (2.58) |
| Objective written in Python | Rastrigin (12) | C++ reference vs Rust + Numba objective vs Rust + NumPy block objective | 🏆 **Rust + Numba objective** | 1 / 4 / 1 | 🥇 C++ reference (1.68) · 🥇 Rust + Numba objective (1.68) · 🥉 Rust + NumPy block objective (2.64) |
| Python callbacks against the Python engine | Knapsack (5) | Python engine vs Rust + Python callbacks vs Rust + NumPy block objective vs Rust + Numba objective | ⚠️ indicative only: Rust + Numba objective | 0 / 36 / 0 | 🥇 Rust + Numba objective (1.34) · 🥈 Rust + NumPy block objective (1.74) · 🥉 Rust + Python callbacks (3.12) · 4. Python engine (3.80) |
| C++ backend against the pinned C++ driver | Knapsack (15) | C++ reference vs C++ backend in rko | ✅ **parity**: no solver worse, 3 better | 3 / 8 / 0 | 🥇 C++ backend in rko (1.36) · 🥈 C++ reference (1.64) |
| C++ backend against the pinned C++ driver | TSP (12) | C++ reference vs C++ backend in rko | ✅ **parity**: no solver worse, 1 better | 1 / 10 / 0 | 🥇 C++ backend in rko (1.43) · 🥈 C++ reference (1.57) |
| C++ backend against the pinned C++ driver | Rastrigin (12) | C++ reference vs C++ backend in rko | ✅ **parity**: no solver worse | 0 / 11 / 0 | 🥇 C++ backend in rko (1.48) · 🥈 C++ reference (1.52) |

Rounds decided (parity and underpowered rounds excluded), by contender:

| Contender | 🏆 Rounds won | 🤝 Tied | Lost to another contender |
| --- | ---: | ---: | ---: |
| Rust engine | 8 | 3 | 0 |
| Rust + Numba objective | 3 | 0 | 0 |
| Rust + NumPy block objective | 0 | 0 | 3 |
| C++ reference | 0 | 3 | 11 |

C++ backend parity: ✅ 3 of 3 families, ❌ 0 regressions.

**How to read this.** Lower scores are better everywhere.

- **Unit of analysis.** Replicates collapse to one median per instance; the instance, not the trial, is the sample. Each solver is compared with the reference on the same instances (paired).
- **Test.** Exact two-sided signed-rank permutation test (ties and zero differences handled exactly), Holm-adjusted over the solvers of the round. 🟢/🔴 mean the adjusted p is below 0.05; anything else is ⚪ a tie, never a win.
- **Size of the difference.** Δ is the median paired difference with a 95 % bootstrap interval (10,000 resamples, seed 20261110); r is the rank-biserial correlation (−1: the contender is better on every instance, 0: no tendency).
- **Round winner.** The contender no other contender beats on net (significantly better solvers minus worse ones). Several unbeaten contenders tie for first. Rounds whose instance count cannot reach significance are marked ⚠️ and not counted.
- **Parity** (C++ backend round) is tested by interval inclusion: the 90 % interval of Δ must lie inside the stated margin. That is a claim of practical equivalence, stronger than "not significantly different". Margins (0.25 gap points for Knapsack, 2 for TSP, 0.1 decades for Rastrigin) were fixed when this analysis was written, after the data existed.
- **Scores.** Knapsack: gap to the exact optimum in percent; an infeasible result (five Python-engine trials in the callback round) scores 100, the worst possible gap. TSP: gap to the best tour of the round, percent. Rastrigin: log10(max(objective, 0.01)), so an objective below 0.01 counts as solved.

![Engines at 2 s](figures/engines-2s.svg)

![C++ backend parity](figures/cpp-backend-parity.svg)

### Per-solver evidence

Expand a round for every solver's paired result, effect size and winner.

<details><summary><b>Engines at 2 s, one algorithm at a time — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Is the Rust engine better than the C++ reference with the same parameters?_ 12 solvers, 3 replicates, nominal 2 s.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA | Rust engine | 0.621 vs 0.983 | -0.441 [-0.864, -0.312] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| BRKGA-CS | Rust engine | 0.265 vs 0.889 | -0.624 [-0.863, -0.131] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| GA | Rust engine | 1.955 vs 4.210 | -1.686 [-3.111, -1.188] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| GRASP | Rust engine | 0.616 vs 0.909 | -0.014 [-0.505, +0.000] | 8 / 4 / 3 | 0.235 | -0.54 (large) | ⚪ tie |
| ILS | Rust engine | 0.185 vs 0.524 | -0.204 [-0.886, -0.075] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| IPR | Rust engine | 7.217 vs 7.401 | -0.094 [-0.275, +0.001] | 9 / 5 / 1 | 0.235 | -0.54 (large) | ⚪ tie |
| LNS | Rust engine | 1.305 vs 2.806 | -1.172 [-1.754, -0.850] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| MultiStart | Rust engine | 7.319 vs 7.413 | -0.095 [-0.199, +0.000] | 11 / 1 / 3 | 0.020 | -0.87 (large) | 🟢 **Rust engine** |
| PSO | Rust engine | 1.243 vs 2.743 | -2.044 [-2.433, -1.088] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| RKO-default | Rust engine | 0.046 vs 0.222 | -0.123 [-0.235, -0.018] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| SA | Rust engine | 1.516 vs 4.078 | -2.171 [-4.462, -1.218] | 12 / 0 / 3 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| VNS | Rust engine | 0.554 vs 0.373 | +0.000 [-0.694, +0.181] | 6 / 6 / 3 | 0.910 | -0.05 (negligible) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 2.71) · Rust engine 2.00 s (max 2.01).

</details>

<details><summary><b>Engines at 2 s, one algorithm at a time — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Is the Rust engine better than the C++ reference with the same parameters?_ 12 solvers, 3 replicates, nominal 2 s.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA | Rust engine | 110.651 vs 150.600 | -41.721 [-71.541, -15.764] | 11 / 1 / 0 | 0.008 | -0.97 (large) | 🟢 **Rust engine** |
| BRKGA-CS | Rust engine | 8.965 vs 19.906 | -4.748 [-15.176, +0.054] | 9 / 3 / 0 | 0.205 | -0.69 (large) | ⚪ tie |
| GA | Rust engine | 185.620 vs 221.778 | -32.568 [-48.825, -18.195] | 12 / 0 / 0 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| GRASP | Rust engine | 6.175 vs 6.842 | -2.397 [-6.810, +0.348] | 8 / 4 / 0 | 0.231 | -0.59 (large) | ⚪ tie |
| ILS | Rust engine | 7.851 vs 9.868 | -3.223 [-5.376, -1.238] | 10 / 2 / 0 | 0.205 | -0.67 (large) | ⚪ tie |
| IPR | Rust engine | 470.762 vs 470.548 | -0.028 [-8.827, +8.912] | 6 / 6 / 0 | 1.000 | -0.03 (negligible) | ⚪ tie |
| LNS | Rust engine | 58.369 vs 73.034 | -12.170 [-28.235, -0.178] | 9 / 3 / 0 | 0.205 | -0.69 (large) | ⚪ tie |
| MultiStart | Rust engine | 469.522 vs 472.730 | +0.710 [-3.208, +2.686] | 5 / 7 / 0 | 1.000 | -0.03 (negligible) | ⚪ tie |
| PSO | Rust engine | 164.418 vs 222.211 | -45.855 [-64.638, -23.454] | 12 / 0 / 0 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| RKO-default | Rust engine | 12.318 vs 22.846 | -8.335 [-20.962, -2.862] | 12 / 0 / 0 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| SA | Rust engine | 183.369 vs 231.667 | -48.313 [-55.116, -35.496] | 12 / 0 / 0 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| VNS | Rust engine | 8.466 vs 12.136 | -4.456 [-7.445, -1.153] | 10 / 2 / 0 | 0.085 | -0.79 (large) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 13.87) · Rust engine 2.00 s (max 2.01).

</details>

<details><summary><b>Engines at 2 s, one algorithm at a time — Rastrigin</b> (12 instances, score: log10(max(objective, 0.01)))</summary>

_Is the Rust engine better than the C++ reference with the same parameters?_ 12 solvers, 3 replicates, nominal 2 s.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA | Rust engine | -0.820 vs -0.301 | -0.495 [-0.673, -0.066] | 11 / 0 / 1 | 0.011 | -1.00 (large) | 🟢 **Rust engine** |
| BRKGA-CS | Rust engine | -1.598 vs -0.366 | -1.045 [-1.197, -0.899] | 12 / 0 / 0 | 0.006 | -1.00 (large) | 🟢 **Rust engine** |
| GA | Rust engine | -0.219 vs -0.015 | -0.178 [-0.362, +0.000] | 7 / 0 / 5 | 0.141 | -1.00 (large) | ⚪ tie |
| GRASP | Rust engine | -1.563 vs -1.561 | +0.000 [-0.040, +0.000] | 4 / 2 / 6 | 1.000 | -0.05 (negligible) | ⚪ tie |
| ILS | Rust engine | -1.560 vs -1.553 | +0.000 [+0.000, +0.072] | 1 / 5 / 6 | 1.000 | +0.43 (medium) | ⚪ tie |
| IPR | Rust engine | 2.836 vs 2.843 | +0.005 [-0.020, +0.030] | 5 / 7 / 0 | 1.000 | +0.15 (small) | ⚪ tie |
| LNS | Rust engine | -0.570 vs -0.345 | -0.158 [-0.421, +0.000] | 6 / 0 / 6 | 0.250 | -1.00 (large) | ⚪ tie |
| MultiStart | Rust engine | 2.816 vs 2.812 | +0.002 [-0.003, +0.008] | 4 / 8 / 0 | 1.000 | +0.31 (medium) | ⚪ tie |
| PSO | Rust engine | -0.851 vs -0.291 | -0.449 [-1.012, +0.000] | 6 / 0 / 6 | 0.250 | -1.00 (large) | ⚪ tie |
| RKO-default | Rust engine | -2.000 vs -2.000 | +0.000 [+0.000, +0.000] | 2 / 0 / 10 | 1.000 | -1.00 (large) | ⚪ tie |
| SA | Rust engine | 0.155 vs 0.362 | -0.304 [-0.447, -0.022] | 10 / 2 / 0 | 0.093 | -0.82 (large) | ⚪ tie |
| VNS | Rust engine | -1.854 vs -1.613 | -0.091 [-0.382, +0.000] | 6 / 0 / 6 | 0.250 | -1.00 (large) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 2.00 s (max 2.06) · Rust engine 2.00 s (max 2.03).

</details>

<details><summary><b>Equal wall time — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Does the advantage survive when Rust gets the time the C++ trial really used?_ C++ runs first; local-search sweeps in C++ ignore the deadline.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA-CS | Rust engine | 0.199 vs 0.973 | -0.659 [-0.984, -0.092] | 12 / 0 / 3 | 0.002 | -1.00 (large) | 🟢 **Rust engine** |
| GRASP | Rust engine | 0.616 vs 1.293 | -0.036 [-0.442, +0.000] | 9 / 3 / 3 | 0.085 | -0.67 (large) | ⚪ tie |
| ILS | Rust engine | 0.177 vs 0.362 | -0.264 [-1.200, +0.000] | 11 / 1 / 3 | 0.015 | -0.87 (large) | 🟢 **Rust engine** |
| VNS | Rust engine | 0.554 vs 0.326 | +0.074 [-0.400, +0.165] | 4 / 8 / 3 | 0.850 | +0.08 (negligible) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 2.13 s (max 2.93) · Rust engine 2.14 s (max 2.94).

</details>

<details><summary><b>Equal wall time — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Does the advantage survive when Rust gets the time the C++ trial really used?_ C++ runs first; local-search sweeps in C++ ignore the deadline.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA-CS | Rust engine | 8.057 vs 21.166 | -12.772 [-15.978, -8.493] | 12 / 0 / 0 | 0.002 | -1.00 (large) | 🟢 **Rust engine** |
| GRASP | Rust engine | 6.768 vs 15.291 | -9.018 [-12.346, -1.373] | 11 / 1 / 0 | 0.010 | -0.90 (large) | 🟢 **Rust engine** |
| ILS | Rust engine | 7.262 vs 16.470 | -9.718 [-15.305, -1.244] | 10 / 2 / 0 | 0.010 | -0.87 (large) | 🟢 **Rust engine** |
| VNS | Rust engine | 6.798 vs 13.919 | -8.388 [-11.358, -2.364] | 10 / 2 / 0 | 0.010 | -0.82 (large) | 🟢 **Rust engine** |

Elapsed seconds, median (maximum): C++ reference 2.88 s (max 17.65) · Rust engine 2.88 s (max 17.65).

</details>

<details><summary><b>Default portfolio at 2 s — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Does the ten-algorithm default portfolio win with more replicates?_ One solver (RKO-default), 5 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | 0.078 vs 0.205 | -0.145 [-0.449, -0.089] | 12 / 0 / 3 | 0.000 | -1.00 (large) | 🟢 **Rust engine** |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 2.07) · Rust engine 2.00 s (max 2.03).

</details>

<details><summary><b>Default portfolio at 2 s — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Does the ten-algorithm default portfolio win with more replicates?_ One solver (RKO-default), 5 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | 3.780 vs 12.568 | -10.383 [-14.932, -3.290] | 12 / 0 / 0 | 0.000 | -1.00 (large) | 🟢 **Rust engine** |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 2.01) · Rust engine 2.01 s (max 2.01).

</details>

<details><summary><b>Default portfolio at 2 s — Rastrigin</b> (12 instances, score: log10(max(objective, 0.01)))</summary>

_Does the ten-algorithm default portfolio win with more replicates?_ One solver (RKO-default), 5 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | -2.000 vs -2.000 | +0.000 [+0.000, +0.000] | 1 / 0 / 11 | 1.000 | -1.00 (large) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 2.00 s (max 2.01) · Rust engine 2.00 s (max 2.01).

</details>

<details><summary><b>Default portfolio at 10 s — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Does the portfolio advantage hold with a five times longer budget?_ One solver (RKO-default), 2 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | 0.024 vs 0.049 | -0.001 [-0.028, +0.000] | 8 / 1 / 6 | 0.055 | -0.73 (large) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 10.01 s (max 10.07) · Rust engine 10.00 s (max 10.02).

</details>

<details><summary><b>Default portfolio at 10 s — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Does the portfolio advantage hold with a five times longer budget?_ One solver (RKO-default), 2 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | 2.214 vs 14.833 | -13.251 [-15.596, -2.777] | 10 / 2 / 0 | 0.005 | -0.87 (large) | 🟢 **Rust engine** |

Elapsed seconds, median (maximum): C++ reference 10.01 s (max 10.01) · Rust engine 10.00 s (max 10.02).

</details>

<details><summary><b>Default portfolio at 10 s — Rastrigin</b> (12 instances, score: log10(max(objective, 0.01)))</summary>

_Does the portfolio advantage hold with a five times longer budget?_ One solver (RKO-default), 2 replicates.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| RKO-default | Rust engine | -2.000 vs -2.000 | +0.000 [+0.000, +0.000] | 0 / 0 / 12 | 1.000 | +0.00 (negligible) | ⚪ tie |

Elapsed seconds, median (maximum): C++ reference 10.00 s (max 10.01) · Rust engine 10.00 s (max 10.01).

</details>

<details><summary><b>Objective written in Python — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Can a problem defined in Python (Numba or NumPy blocks) match the C++ reference?_ Three solvers; compile time is excluded from the budget.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| ILS | Rust + NumPy block objective | 0.441 vs 0.489 | -0.091 [-0.316, +0.000] | 10 / 2 / 3 | 0.104 | -0.64 (large) | ⚪ tie |
| RKO-default | Rust + NumPy block objective | 0.181 vs 0.235 | +0.000 [-0.036, +0.201] | 6 / 6 / 3 | 0.569 | +0.21 (small) | ⚪ tie |
| SA | Rust + NumPy block objective | 2.850 vs 3.593 | -1.022 [-1.828, -0.468] | 12 / 0 / 3 | 0.001 | -1.00 (large) | 🟢 **Rust + NumPy block objective** |
| ILS | Rust + Numba objective | 0.176 vs 0.489 | -0.489 [-0.845, -0.134] | 12 / 0 / 3 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |
| RKO-default | Rust + Numba objective | 0.045 vs 0.235 | -0.181 [-0.501, -0.107] | 12 / 0 / 3 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |
| SA | Rust + Numba objective | 1.552 vs 3.593 | -1.828 [-3.493, -1.603] | 12 / 0 / 3 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 2.64) · Rust + Numba objective 2.66 s (max 3.29) · Rust + NumPy block objective 2.35 s (max 2.67).

</details>

<details><summary><b>Objective written in Python — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Can a problem defined in Python (Numba or NumPy blocks) match the C++ reference?_ Three solvers; compile time is excluded from the budget.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| ILS | Rust + NumPy block objective | 6.770 vs 7.503 | -2.403 [-4.889, +0.557] | 8 / 4 / 0 | 0.085 | -0.67 (large) | ⚪ tie |
| RKO-default | Rust + NumPy block objective | 40.237 vs 18.438 | +15.881 [+5.021, +33.817] | 1 / 11 / 0 | 0.003 | +0.97 (large) | 🔴 **C++ reference** |
| SA | Rust + NumPy block objective | 233.428 vs 222.829 | +4.716 [-20.300, +24.460] | 6 / 6 / 0 | 0.519 | +0.23 (small) | ⚪ tie |
| ILS | Rust + Numba objective | 3.849 vs 7.503 | -3.732 [-7.533, -1.985] | 12 / 0 / 0 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |
| RKO-default | Rust + Numba objective | 6.398 vs 18.438 | -13.272 [-19.997, -6.850] | 12 / 0 / 0 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |
| SA | Rust + Numba objective | 176.047 vs 222.829 | -51.001 [-61.416, -41.615] | 12 / 0 / 0 | 0.001 | -1.00 (large) | 🟢 **Rust + Numba objective** |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 13.71) · Rust + Numba objective 3.46 s (max 3.94) · Rust + NumPy block objective 2.35 s (max 2.48).

</details>

<details><summary><b>Objective written in Python — Rastrigin</b> (12 instances, score: log10(max(objective, 0.01)))</summary>

_Can a problem defined in Python (Numba or NumPy blocks) match the C++ reference?_ Three solvers; compile time is excluded from the budget.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| ILS | Rust + NumPy block objective | -1.483 vs -1.641 | +0.057 [+0.000, +0.213] | 0 / 6 / 6 | 0.062 | +1.00 (large) | ⚪ tie |
| RKO-default | Rust + NumPy block objective | -1.434 vs -2.000 | +0.566 [+0.000, +1.315] | 0 / 6 / 6 | 0.062 | +1.00 (large) | ⚪ tie |
| SA | Rust + NumPy block objective | 1.885 vs 0.347 | +1.503 [+0.342, +2.801] | 0 / 12 / 0 | 0.001 | +1.00 (large) | 🔴 **C++ reference** |
| ILS | Rust + Numba objective | -1.556 vs -1.641 | +0.004 [+0.000, +0.042] | 0 / 6 / 6 | 0.062 | +1.00 (large) | ⚪ tie |
| RKO-default | Rust + Numba objective | -2.000 vs -2.000 | +0.000 [+0.000, +0.000] | 1 / 0 / 11 | 1.000 | -1.00 (large) | ⚪ tie |
| SA | Rust + Numba objective | 0.068 vs 0.347 | -0.297 [-0.445, -0.017] | 9 / 3 / 0 | 0.028 | -0.82 (large) | 🟢 **Rust + Numba objective** |

Elapsed seconds, median (maximum): C++ reference 2.00 s (max 2.03) · Rust + Numba objective 2.65 s (max 3.31) · Rust + NumPy block objective 2.35 s (max 2.51).

</details>

<details><summary><b>Python callbacks against the Python engine — Knapsack</b> (5 instances, score: gap to exact optimum, %)</summary>

_What does each way of defining a problem buy over the pure-Python engine?_ Only 5 instances: significance is unreachable, read it as indicative.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- |
| BRKGA | Rust + NumPy block objective | 0.851 vs 8.347 | -7.458 [-8.240, -3.616] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| BRKGA-CS | Rust + NumPy block objective | 0.736 vs 19.143 | -18.085 [-32.670, -7.249] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| GA | Rust + NumPy block objective | 4.242 vs 9.833 | -4.972 [-6.803, -1.720] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| GRASP | Rust + NumPy block objective | 0.814 vs 30.568 | -29.754 [-35.484, -7.791] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| ILS | Rust + NumPy block objective | 0.553 vs 22.162 | -21.467 [-34.579, -7.828] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| IPR | Rust + NumPy block objective | 28.849 vs 34.360 | -4.097 [-7.964, -1.320] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| LNS | Rust + NumPy block objective | 4.487 vs 13.908 | -9.303 [-9.749, -3.074] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| MultiStart | Rust + NumPy block objective | 28.668 vs 30.093 | -1.425 [-2.277, -0.308] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| PSO | Rust + NumPy block objective | 3.240 vs 10.038 | -6.797 [-6.982, -2.250] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| RKO-default | Rust + NumPy block objective | 0.223 vs 9.496 | -9.273 [-10.232, -4.175] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| SA | Rust + NumPy block objective | 5.014 vs 12.882 | -7.868 [-8.503, -1.853] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| VNS | Rust + NumPy block objective | 0.635 vs 36.508 | -35.644 [-38.734, -6.523] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| BRKGA | Rust + Python callbacks | 6.481 vs 8.347 | -0.995 [-2.911, -0.312] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| BRKGA-CS | Rust + Python callbacks | 6.905 vs 19.143 | -3.279 [-26.728, +0.559] | 4 / 1 / 0 | 0.750 | -0.87 (large) | ⚪ tie |
| GA | Rust + Python callbacks | 7.497 vs 9.833 | -2.173 [-2.573, -0.513] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| GRASP | Rust + Python callbacks | 28.595 vs 30.568 | -0.297 [-1.972, +0.977] | 3 / 2 / 0 | 1.000 | -0.33 (medium) | ⚪ tie |
| ILS | Rust + Python callbacks | 6.070 vs 22.162 | -16.092 [-22.588, -1.631] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| IPR | Rust + Python callbacks | 28.849 vs 34.360 | -4.097 [-7.964, -1.320] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| LNS | Rust + Python callbacks | 13.320 vs 13.908 | -0.624 [-0.957, +0.407] | 4 / 1 / 0 | 0.750 | -0.87 (large) | ⚪ tie |
| MultiStart | Rust + Python callbacks | 29.551 vs 30.093 | -0.096 [-0.543, +0.352] | 3 / 2 / 0 | 1.000 | -0.33 (medium) | ⚪ tie |
| PSO | Rust + Python callbacks | 6.972 vs 10.038 | -2.748 [-3.481, -0.706] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| RKO-default | Rust + Python callbacks | 12.149 vs 9.496 | +2.559 [+0.341, +4.292] | 0 / 5 / 0 | 0.750 | +1.00 (large) | ⚪ tie |
| SA | Rust + Python callbacks | 10.342 vs 12.882 | -0.938 [-3.407, +0.277] | 4 / 1 / 0 | 0.750 | -0.87 (large) | ⚪ tie |
| VNS | Rust + Python callbacks | 7.700 vs 36.508 | -17.229 [-34.097, -2.058] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| BRKGA | Rust + Numba objective | 0.671 vs 8.347 | -7.465 [-8.755, -3.720] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| BRKGA-CS | Rust + Numba objective | 0.213 vs 19.143 | -18.995 [-33.238, -7.314] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| GA | Rust + Numba objective | 4.110 vs 9.833 | -5.269 [-6.157, -2.010] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| GRASP | Rust + Numba objective | 0.602 vs 30.568 | -29.461 [-36.076, -7.635] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| ILS | Rust + Numba objective | 0.176 vs 22.162 | -22.042 [-34.895, -7.891] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| IPR | Rust + Numba objective | 28.849 vs 34.360 | -4.097 [-7.964, -1.320] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| LNS | Rust + Numba objective | 2.669 vs 13.908 | -11.048 [-11.468, -4.040] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| MultiStart | Rust + Numba objective | 28.668 vs 30.093 | -1.242 [-1.699, -0.298] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| PSO | Rust + Numba objective | 1.693 vs 10.038 | -8.081 [-8.761, -2.977] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| RKO-default | Rust + Numba objective | 0.099 vs 9.496 | -9.447 [-10.354, -4.389] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| SA | Rust + Numba objective | 2.729 vs 12.882 | -9.617 [-11.019, -2.901] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |
| VNS | Rust + Numba objective | 0.554 vs 36.508 | -35.266 [-38.844, -6.672] | 5 / 0 / 0 | 0.750 | -1.00 (large) | ⚪ tie |

Elapsed seconds, median (maximum): Python engine 2.21 s (max 3.21) · Rust + Python callbacks 2.21 s (max 2.27) · Rust + NumPy block objective 2.34 s (max 2.69) · Rust + Numba objective 2.66 s (max 3.97).

⚠️ With 5 instances and 12 solvers even an all-wins column cannot reach Holm p < 0.05; read the effect sizes, not the verdicts.

</details>

<details><summary><b>C++ backend against the pinned C++ driver — Knapsack</b> (15 instances, score: gap to exact optimum, %)</summary>

_Does wrapping the reference inside rko leave its results unchanged?_ Parity is the goal: a tie is a pass, equivalence is tested explicitly.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner | Parity (±0.25) |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- | :---: |
| BRKGA | C++ backend in rko | 0.939 vs 1.175 | +0.000 [-0.108, +0.014] | 6 / 4 / 5 | 1.000 | -0.42 (medium) | ⚪ tie | ✅ equivalent |
| BRKGA-CS | C++ backend in rko | 0.406 vs 0.586 | +0.000 [-0.192, +0.258] | 6 / 5 / 4 | 1.000 | +0.21 (small) | ⚪ tie | ✅ equivalent |
| GA | C++ backend in rko | 4.197 vs 4.293 | +0.000 [-0.160, +0.070] | 7 / 5 / 3 | 1.000 | -0.15 (small) | ⚪ tie | ✅ equivalent |
| GRASP | C++ backend in rko | 0.763 vs 0.918 | +0.000 [-0.283, +0.000] | 7 / 4 / 4 | 1.000 | -0.39 (medium) | ⚪ tie | ❔ inconclusive |
| ILS | C++ backend in rko | 0.282 vs 0.349 | -0.107 [-0.410, +0.000] | 10 / 1 / 4 | 0.020 | -0.97 (large) | 🟢 **C++ backend in rko** | ❔ inconclusive |
| IPR | C++ backend in rko | 7.867 vs 7.927 | +0.002 [-0.080, +0.177] | 6 / 9 / 0 | 1.000 | +0.22 (small) | ⚪ tie | ✅ equivalent |
| LNS | C++ backend in rko | 2.784 vs 2.747 | +0.000 [-0.240, +0.027] | 7 / 4 / 4 | 0.336 | -0.70 (large) | ⚪ tie | ✅ equivalent |
| PSO | C++ backend in rko | 3.172 vs 3.041 | -0.006 [-0.043, +0.000] | 8 / 4 / 3 | 1.000 | -0.08 (negligible) | ⚪ tie | ✅ equivalent |
| RKO-default | C++ backend in rko | 0.155 vs 0.274 | -0.109 [-0.254, +0.000] | 11 / 0 / 4 | 0.011 | -1.00 (large) | 🟢 **C++ backend in rko** | ❔ inconclusive |
| SA | C++ backend in rko | 3.754 vs 3.975 | -0.039 [-0.173, +0.000] | 8 / 4 / 3 | 1.000 | -0.31 (medium) | ⚪ tie | ✅ equivalent |
| VNS | C++ backend in rko | 0.212 vs 0.381 | -0.166 [-0.503, +0.000] | 10 / 0 / 5 | 0.020 | -1.00 (large) | 🟢 **C++ backend in rko** | ❔ inconclusive |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 2.74) · C++ backend in rko 2.01 s (max 2.74).

</details>

<details><summary><b>C++ backend against the pinned C++ driver — TSP</b> (12 instances, score: gap to best tour, %)</summary>

_Does wrapping the reference inside rko leave its results unchanged?_ Parity is the goal: a tie is a pass, equivalence is tested explicitly.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner | Parity (±2) |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- | :---: |
| BRKGA | C++ backend in rko | 132.465 vs 143.419 | -7.483 [-18.202, -1.134] | 10 / 2 / 0 | 0.093 | -0.82 (large) | ⚪ tie | ❔ inconclusive |
| BRKGA-CS | C++ backend in rko | 22.811 vs 20.276 | +2.486 [-2.687, +3.938] | 4 / 8 / 0 | 1.000 | +0.21 (small) | ⚪ tie | ❔ inconclusive |
| GA | C++ backend in rko | 214.334 vs 226.258 | -5.534 [-9.436, -3.599] | 11 / 1 / 0 | 0.011 | -0.97 (large) | 🟢 **C++ backend in rko** | ❔ inconclusive |
| GRASP | C++ backend in rko | 12.678 vs 8.697 | +2.754 [+0.974, +3.710] | 2 / 10 / 0 | 0.382 | +0.67 (large) | ⚪ tie | ❔ inconclusive |
| ILS | C++ backend in rko | 9.749 vs 11.384 | -0.677 [-2.828, +0.794] | 8 / 4 / 0 | 1.000 | -0.38 (medium) | ⚪ tie | ❔ inconclusive |
| IPR | C++ backend in rko | 486.802 vs 478.493 | -2.665 [-8.755, +3.337] | 7 / 5 / 0 | 1.000 | -0.33 (medium) | ⚪ tie | ❔ inconclusive |
| LNS | C++ backend in rko | 64.248 vs 67.809 | -1.664 [-6.574, +2.724] | 7 / 5 / 0 | 1.000 | -0.36 (medium) | ⚪ tie | ❔ inconclusive |
| PSO | C++ backend in rko | 212.886 vs 214.255 | -1.011 [-4.298, +5.647] | 6 / 6 / 0 | 1.000 | +0.10 (small) | ⚪ tie | ❔ inconclusive |
| RKO-default | C++ backend in rko | 24.927 vs 25.892 | -0.455 [-3.558, +2.195] | 8 / 4 / 0 | 1.000 | -0.18 (small) | ⚪ tie | ❔ inconclusive |
| SA | C++ backend in rko | 228.485 vs 238.012 | -3.219 [-10.264, +0.915] | 8 / 4 / 0 | 0.512 | -0.62 (large) | ⚪ tie | ❔ inconclusive |
| VNS | C++ backend in rko | 9.647 vs 8.375 | +1.402 [-2.049, +2.880] | 4 / 8 / 0 | 1.000 | +0.18 (small) | ⚪ tie | ❔ inconclusive |

Elapsed seconds, median (maximum): C++ reference 2.01 s (max 15.38) · C++ backend in rko 2.01 s (max 15.38).

</details>

<details><summary><b>C++ backend against the pinned C++ driver — Rastrigin</b> (12 instances, score: log10(max(objective, 0.01)))</summary>

_Does wrapping the reference inside rko leave its results unchanged?_ Parity is the goal: a tie is a pass, equivalence is tested explicitly.

| Solver | Contender | Median score (contender vs reference) | Δ median [95% CI] | Better / worse / tied | Holm p | Effect r | Winner | Parity (±0.1) |
| --- | --- | ---: | ---: | :---: | ---: | :---: | --- | :---: |
| BRKGA | C++ backend in rko | -0.366 vs -0.379 | +0.055 [-0.048, +0.117] | 5 / 7 / 0 | 1.000 | +0.49 (medium) | ⚪ tie | ❔ inconclusive |
| BRKGA-CS | C++ backend in rko | -0.418 vs -0.468 | +0.004 [-0.027, +0.090] | 6 / 6 / 0 | 1.000 | +0.26 (small) | ⚪ tie | ✅ equivalent |
| GA | C++ backend in rko | 0.004 vs -0.005 | +0.000 [+0.000, +0.014] | 2 / 6 / 4 | 1.000 | +0.28 (small) | ⚪ tie | ✅ equivalent |
| GRASP | C++ backend in rko | -1.571 vs -1.596 | +0.000 [+0.000, +0.054] | 2 / 4 / 6 | 1.000 | +0.71 (large) | ⚪ tie | ✅ equivalent |
| ILS | C++ backend in rko | -1.552 vs -1.586 | +0.000 [-0.006, +0.016] | 3 / 3 / 6 | 1.000 | +0.33 (medium) | ⚪ tie | ✅ equivalent |
| IPR | C++ backend in rko | 2.834 vs 2.843 | -0.007 [-0.021, +0.005] | 9 / 3 / 0 | 1.000 | -0.44 (medium) | ⚪ tie | ✅ equivalent |
| LNS | C++ backend in rko | -0.372 vs -0.379 | +0.000 [-0.017, +0.000] | 4 / 2 / 6 | 1.000 | -0.33 (medium) | ⚪ tie | ✅ equivalent |
| PSO | C++ backend in rko | -0.252 vs -0.232 | +0.000 [-0.013, +0.003] | 3 / 3 / 6 | 1.000 | +0.05 (negligible) | ⚪ tie | ✅ equivalent |
| RKO-default | C++ backend in rko | -2.000 vs -2.000 | +0.000 [+0.000, +0.000] | 1 / 0 / 11 | 1.000 | -1.00 (large) | ⚪ tie | ✅ equivalent |
| SA | C++ backend in rko | 0.454 vs 0.477 | +0.009 [-0.007, +0.054] | 6 / 6 / 0 | 1.000 | +0.33 (medium) | ⚪ tie | ✅ equivalent |
| VNS | C++ backend in rko | -1.585 vs -1.608 | +0.000 [-0.013, +0.000] | 5 / 1 / 6 | 1.000 | -0.62 (large) | ⚪ tie | ✅ equivalent |

Elapsed seconds, median (maximum): C++ reference 2.00 s (max 2.10) · C++ backend in rko 2.00 s (max 2.10).

</details>

<!-- native-report:end -->

### What changed after the first held-out round

A first held-out round (seed `20261029`) was run before the descent-order change below and
is **not** part of the evidence above. It showed the default portfolio worse than C++ in TSP
(2 / 10 / 0, medians 23.97 against 21.11) and ILS, GRASP and VNS worse there. Investigation:

- Per-evaluation cost was equal (C++ 1.2 microseconds and native 1.4 on 100 cities; 5.4 and
  5.6 on 300), the ILS iteration counts were equal (about 65 against 58 per 2 s), and the
  Q-learning exploration schedule had no effect (tested, null).
- The first local-search descent from random vectors ended at a worse optimum: 300 runs
  gave a mean tour cost of 11,495 (+-46) with the reference's random neighborhood order,
  11,341 (+-47) for the C++ driver (its `rand()` is unseeded, so its sequence is fixed) and
  10,801 (+-39) with the cheap sweeps first, using fewer evaluations.
- Every order that leaves the quadratic swap sweep last beat random order on calibration
  Knapsack, TSP and Rastrigin, so the descent now runs mirror, Farey, Nelder-Mead, swap.
  This is a documented deviation from the reference, chosen on calibration instances only.

### The first C++ backend round (not evidence)

A first round on seeds `20261031` found the backend significantly worse on Rastrigin BRKGA
(0 / 12 / 0) and worse on SA and GA. The cause was a `thread_local` generator: its accesses
through the position-independent TLS model cost about 7 % of the evaluations in the inner
loops (1.42 to 1.53 million against 1.6 million for SA), which mattered more than the
difference suggests because SA quality is steep in evaluations. The generator is now reached
through a pointer in an initial-exec thread-local slot, restoring 1.53 to 1.60 million
evaluations. That round informed the change, so it is not evidence; the table uses fresh seeds.

### Excluded from the evidence

- Only Knapsack, TSP and Rastrigin were measured, on one WSL2 machine; no Windows, macOS or
  free-threaded Python measurements exist (CI builds and tests the extension on Ubuntu and
  Windows, which is not performance evidence).
- Numba objectives are unsafe by contract (pure, reentrant, never raising); a violation is
  undefined behavior.
- The C++ driver ran its own parameter grids and unmodified algorithms, apart from the
  patches in the protocol; it ignores deadlines inside local-search sweeps.
- Pool prefill remains opt-in; a 12-algorithm screen showed it helps or hurts depending on
  algorithm and problem, so it was not part of the default comparison.
- Throughput numbers from discovery microbenchmarks are not evidence.

### Reproduce

```bash
uv run --locked python -m benchmarks.engines.native_study --instance-seed 20261031 \
  --output /tmp/native-kp.csv --budget-seconds 2 --repetitions 3 \
  --solvers BRKGA,BRKGA-CS,GA,GRASP,ILS,IPR,LNS,MultiStart,PSO,SA,VNS,RKO-default \
  --implementations cpp64,rust --rust-grid cpp
uv run --locked python -m benchmarks.engines.native_problem_study --problem tsp --per-size 6 \
  --instance-seed 20261031 --output /tmp/native-tsp.csv --budget-seconds 2 --repetitions 3 \
  --solvers BRKGA,BRKGA-CS,GA,GRASP,ILS,IPR,LNS,MultiStart,PSO,SA,VNS,RKO-default
uv run --locked python -m benchmarks.engines.native_problem_study --problem tsp --per-size 6 \
  --instance-seed 20261031 --output /tmp/native-tsp-py.csv --solvers RKO-default,SA,ILS \
  --implementations cpp64,rust-numba,rust-batch --subject rust-numba
uv run --locked python -m benchmarks.engines.native_study --instance-seed 20261031 --instances 5 \
  --output /tmp/native-ladder.csv --implementations python,rust-callback,rust-batch,rust-numba \
  --subject rust-callback
```

Add `--match-reference-time` for equal wall time. `--instance-seed 20261031` selects the
held-out Knapsack, TSP and Rastrigin instances for every table above except the C++ backend
check, which uses the seeds named in its section.

### Data and regenerating this section

`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/native-evidence.csv.gz` (about 140 KB) holds one row per trial with only what the
statistics need: round, family, instance, solver, implementation, replicate, budget,
elapsed seconds, objective and score. The full per-trial CSVs the studies write (about 5 MB,
40-odd metadata columns) are not kept in Git: nothing in the package reads them and a rerun
reproduces the tables to within timing noise. The "Results at a glance" block and
`figures/*.svg` are generated, and a test fails if they drift from the evidence:

```bash
uv run python -m benchmarks.engines.native_report ingest --raw <directory with the study CSVs>
uv run python -m benchmarks.engines.native_report render --evidence results/native-evidence.csv.gz  # rewrite the block and figures; fetch the verified copy first with benchmarks.references.store.ensure('native-evidence.csv.gz')
uv run python -m benchmarks.engines.native_report render --check  # exit 1 when stale
```

## Automatic engine

`engine="auto"` ([guide](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/native.md#automatic-engine)) runs short probes of every
candidate on the user's own problem and then the full budget on the winner.
`benchmarks/engines/auto_engine_study.py` measures it against every fixed candidate at **equal total
compute time**: auto runs first, then each fixed candidate gets the search seconds plus the
selection seconds auto actually used. Five problem types, three instances each, three
replicates, 10 s searches, default selection budget (1 s), WSL2 machine as above:

- scalar-callback Knapsack (300 items) and TSP (100 cities), where the interpreter lock
  serializes the callbacks;
- a heavy NumPy objective (a 1500 x 400 matrix product per evaluation, which releases the lock);
- a heavy pure-Python objective (a bytecode loop of about a millisecond per evaluation);
- a Numba TSP objective.

Median per-instance gap to the best cost any strategy reached on the instance, percent (lower
is better); 207 runs, none failed. Instance seed `20261122`:

| Problem | auto | rust | rust-threads | process | cpp | auto chose |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Knapsack callbacks | 0.150 | **0.132** | 0.152 | 0.192 | 1.130 | rust 9 |
| TSP callbacks | 9.441 | **6.780** | 39.697 | 17.605 | 53.357 | rust 9 |
| Heavy NumPy | 157.394 | **19.795** | 141.818 | 3004.635 | 1153.905 | rust 9 |
| Heavy pure Python | 1.819 | 0.126 | **0.014** | 0.435 | 0.072 | rust 9 |
| Numba TSP | 6.568 | **3.227** | - | - | 4.716 | rust 9 |

The bold cell marks the best fixed candidate of each row. The candidates were labelled
`native` and `native-threads` when measured; they were renamed `rust` and `rust-threads` before
the first prerelease, and the numbers are unchanged.

- **The choice was good.** Over the 45 auto runs, the chosen candidate's own long-run result was
  within one percentage point of the best fixed candidate's in 39 (median regret 0, mean 0.6
  points). It never chose `process` or `cpp`.
- **The selection is not free.** At equal total time auto was worse than plain `rust` on 12
  of 15 instances and better on 3 (exact signed-rank test, p = 0.008, median difference 1.8
  points). The median selection took 2.5 s (90th percentile 4.1 s, maximum 4.1 s) for a 10 s
  search, mostly worker-process startup, and bought nothing because `rust` won anyway.
  Against the package default `process`, auto was better on 7 of 12 callback instances and
  worse on 5 (p = 0.23, not significant).
- **Reading.** For problems of these kinds `engine="rust"` is simply the right choice and
  `auto` adds cost; `auto` is protection for objectives where the preferred candidate might lose,
  which this study did not contain (no measured case where the probe found a candidate that is
  clearly better than `rust`).

### What informed the design

A calibration round (seed `20261120`, 5 s searches, 4 s selection) set the preference order
(`rust` first, then labelled `native`): `rust` was the best fixed candidate in every problem of that round, and `cpp`
was far behind it on scalar callbacks. A first held-out round (seed `20261121`) was **not** kept as evidence: on
the heavy pure-Python problem the probe chose `process` (about 2 percent ahead after 0.125 s) in 8 of 9
runs and lost the long run (gap 0.56 against 0.12 for `rust`). Replaying the recorded probe
scores showed that requiring a 5 percent advantage over the preferred candidate keeps `rust`
there and changes little elsewhere (the Knapsack mean gap 0.13 to 0.14), so that margin was added; the sub-second C++ budget limit
was lifted at the same time so that all candidates probe for the same time. Round `20261122`
above is the final one and is not used for any decision.

### Reproduce

```bash
RKO_BUILD_CPP=1 uv sync
uv run python -m benchmarks.engines.auto_engine_study --output /tmp/auto.csv --seconds 10 \
  --instances 3 --repetitions 3 --instance-seed 20261122
```

The raw rows (about 200 per round) are not versioned, like the other raw study files; the
study prints the per-problem medians and the choice frequencies.

## Python versus C++ Knapsack comparison

**Historical evidence, not current-code parity.** PR #3's runner and completed
2-second reference are integrated without changing the ongoing 120-second run,
which remains pinned to Python `7ee93ca`. The preliminary CSV predates that run and
all later corrections. No unfinished 120-second CSV or new quality claim is part
of this merge. A fresh invocation runs the current checkout; it does not replay
the old implementation merely because the historical CSV is present.

This benchmark compares the standalone Python RKO library with the pinned C++
reference on the same 500-item 0/1 Knapsack inputs. It measures each of the 11
single algorithms (BRKGA, BRKGA-CS, GA, GRASP, ILS, IPR, LNS, MultiStart,
PSO, SA, and VNS) and the default 10-algorithm portfolio separately. The
portfolio is SA, ILS, VNS, BRKGA, BRKGA-CS, PSO, GA, LNS, GRASP, and IPR; it
excludes MultiStart. The benchmark does not form a composite score or claim
algorithmic equivalence.

### Reproduce

**Do not start a competing local run while the protected experiment is active.**
These examples use new output/cache locations, not the running experiment's files.
Historical replay/resume requires its original frozen source; never resume its CSV
from a corrected checkout or mix the two revisions' rows.

From the repository root, Python downloads and verifies the KPLIB inputs, computes
exact dynamic-programming optima, extracts and builds the pinned C++ source in a
temporary directory, then appends every trial to a raw CSV. No C++ source or
instance data is committed or changed in the historical checkout.

```bash
uv run --locked python -m benchmarks.engines.cpp_python_knapsack \
  --output /tmp/rko-cpp-python-new-run/trials.csv \
  --cache-dir /tmp/rko-cpp-python-new-cache
```

The approved main run uses a **120-second search budget** and **5 repetitions per
implementation, solver configuration, and instance**, for 1,800 trials. At the
measured runtime this is expected to take about 60 hours. The pilot option runs
BRKGA, BRKGA-CS, and the full portfolio on one instance for one second; pilot output is
excluded from analysis.

```bash
uv run --locked python -m benchmarks.engines.cpp_python_knapsack --pilot \
  --output /tmp/rko-cpp-python-new-run/pilot.csv \
  --cache-dir /tmp/rko-cpp-python-new-cache
```

Interrupted main runs can continue with `--resume` only when the raw CSV has the
same source/configuration hash and schema. The integrated runner now fingerprints
packaged TOMLs and the extracted optimum helper as well as Python code, closing
an omission in the frozen historical runner. That changes new-run signatures;
it does not rewrite old measurements. Companion `*-summary.csv` files are generated
analysis, not identified references: keep them outside Git (as in these examples).

### Fixed workload and provenance

The sample is pinned to KPLIB commit
`c5bea0df8169749caaba5ce7dfcf21437aa1ca5c`. Three IDs were selected from each
family's 100 `R01000` files using Python seed `20261019`; the selector and SHA-256
checks are in the runner. The paths below are relative to the KPLIB repository;
all are under `n00500/R01000`.

| Family | File | SHA-256 |
| --- | --- | --- |
| `00Uncorrelated` | `s041.kp` | `b764f09ca075cb3b05c9704a7ff57a23a33d73816d0fe7758d3ea34f91a20655` |
| `00Uncorrelated` | `s075.kp` | `6512ca8db5837337ae58a867e88d41be74d61689bdded3b9db54dc7829ea11fc` |
| `00Uncorrelated` | `s092.kp` | `28c37692613a1e3af6b0979f2e27d19b3c0e5d32cec4eb7866c0b87f8cc59f45` |
| `01WeaklyCorrelated` | `s015.kp` | `a5b3f5c82db8f0f6ae3d5790a2ec1aa39573be6e435b44762a84961c45a727c2` |
| `01WeaklyCorrelated` | `s027.kp` | `5009309ca808e864b6c9cc604281e06934cd55f79cf681e41c57a5cbc0eb480f` |
| `01WeaklyCorrelated` | `s060.kp` | `bd44328fd09454961870c69a3b9e7b8d975491584f20245d0287bb3767e4fd65` |
| `02StronglyCorrelated` | `s034.kp` | `d840a1121e0d29e99554ed95267558247180397877c1ea73e4e02cb9da01c6f9` |
| `02StronglyCorrelated` | `s037.kp` | `26e58386ea06bb4eeb0a70dd189dc51c04261c652fe4ae8de49b3e3181519d20` |
| `02StronglyCorrelated` | `s069.kp` | `bf043da2b0ef25e44ade43c55cfcb00365dbe9dfe5db73d59f706a110d0deb96` |
| `05SubsetSum` | `s003.kp` | `1b0783a6ffa08b616b2ff6cf8ebbecce4e10905060abd1b4702f449663aaec97` |
| `05SubsetSum` | `s044.kp` | `951803299442fab73f11adf98f6a06f25599433ea3f0f06baba6ecc104ec8ba4` |
| `05SubsetSum` | `s091.kp` | `04a7bdc7d87ad555d8eb7d776fd521eca6f02c247f7397e485045deb8f635495` |
| `07SpannerUncorrelated` | `s000.kp` | `3dd36adec09e23cbf24b71d1663c315fb5cd7c0456f846b23cd95abd1a3b85dd` |
| `07SpannerUncorrelated` | `s017.kp` | `ee673cd708aba7046f9cbacbf60aaa1ba70d20e0811746d8c0999d9a5aee2ab4` |
| `07SpannerUncorrelated` | `s092.kp` | `f574a32e6b87a832c9c70bc70bb7e2b73567caa3615c7ebb173fb7a075d45652` |

The raw CSV includes each input hash, capacity, exact optimum, Python seed, C++
seed when available, execution mode, compiler flags, source fingerprints, and
host/runtime versions. Exact optimum computation is outside solver timing. The
KPLIB data is downloaded to an external cache and is not redistributed here;
attribute the instances to KPLIB (Kellerer, Pferschy, and Pisinger). The
[official README](https://github.com/likr/kplib/tree/c5bea0df8169749caaba5ce7dfcf21437aa1ca5c)
states CC BY 4.0.

### Method and interpretation

Python solo algorithms run serially. The historical Python portfolio used one
process per algorithm; fresh runs inherit the current CPU-bounded process default.
C++ solo algorithms request one OpenMP thread, and its ten-member portfolio requests
ten. This runner does not equalize those resources or report completed algorithm
stages, so it is not the full [current acceptance protocol](../docs/performance.md).
Python uses online control, pool size 10, default-off shared prefill, and its default
local search. C++ uses `control=1`, pool size 10 and `strategy=1`, but the audited
[neighborhood bodies continue their sweeps](../docs/cpp-compatibility.md#checked-neighborhood-contracts)
rather than implementing strict immediate first-improvement. Parameters, RNG,
initialization and execution models differ. This is a configured-product comparison,
not a conformance, equal-resource or parameter-parity test.

The temporary C++ copy is built with `g++` and OpenMP using the exact flags
recorded in each row. Its only evaluator correction changes the knapsack cost
and penalty multiplication to 64-bit arithmetic. The historical C++ evaluator
uses signed 32-bit `int`; a UBSan run overflowed during actual search on the
selected 500-item workload. Results are therefore labeled **C++ (64-bit objective
fix)**, not an untouched C++ build. No algorithm or random-draw code is changed.

Time-to-target starts immediately before Python `RKO.solve()` or at the C++
search-start marker, and misses are right-censored at the common 120-second search
budget in the approved run. Targets are feasible profits within 10%, 1%, and 0% of the exact optimum;
first feasible candidate evaluations trigger benchmark-only telemetry. The raw
CSV separately records process-launch-to-exit time, including process startup and
orchestration but excluding post-run verification and analysis. The pilot validates
build, input, telemetry, and runner behavior; its measurements are not pooled with
the main sample. Algorithms may finish a generation after the configured budget;
raw elapsed time exposes this overrun, and capped target times never count hits
beyond the budget.

C++ clock-derived engine seeds are recorded, but exact replay is not guaranteed:
the reference creates additional `std::random_device` engines for GRASP and
BRKGA-CS shuffles. Python trials use recorded independent seeds. Trials alternate
Python/C++ order within each cell and run sequentially, with no concurrent
benchmark job.

For each solver and metric, the approved summary first reduces 5 repetitions
within each instance (median for objective/time, mean for feasibility/success rates), then
compares the 15 paired instance summaries using an exact two-sided sign test. It
reports the median paired difference and a deterministic 95% bootstrap percentile
interval over instances (10,000 resamples). Failed trials count as misses for
feasibility and target success, and are censored at the budget for target latency;
objective summaries use verified successful outputs. The summary reports success
and failure counts for each implementation. Holm correction is applied separately
across the 12 solver configurations for each of five reported endpoints:
normalized reference-objective difference, feasibility rate, 1%-target success
rate, capped search-time-to-1%, and process-launch-to-exit latency. Search-time
latency is capped at the common budget; process latency exposes startup and
algorithm overruns. Ties are excluded from the sign-test
binomial count and reported. A nonsignificant result is inconclusive, not proof of
equivalence. These 15 selected instances do not establish general Knapsack or
hardware performance. For background, see [COCO performance assessment](https://numbbo.github.io/coco-doc/perf-assessment/)
and [García and Herrera (2008)](https://jmlr.csail.mit.edu/papers/volume9/garcia08a/garcia08a.pdf).

### Approved 120-second run

The approved 120-second × 5-repetition run covers 12 configurations × 15 instances
× 5 repetitions × two implementations (1,800 trials) and is underway on frozen
Python `7ee93ca`. Completed and independently validated results require a separate
publication; this integration does not claim those trials have finished or replaced
the preliminary reference.

### Preliminary 2-second run (superseded)

**Do not treat the following tables as the requested comparison.** They summarize
an earlier 2-second × 30-repetition experiment; the budget was too short to answer
the intended question. The raw file is retained only as a diagnostic. The approved
120-second run uses five repetitions per cell and will receive separate results.

The preliminary run completed all **10,800/10,800 trials**: 12 configurations × 15
instances × 30 repetitions × two implementations. All trials returned valid
records (zero failures), with one source/run signature and no target time beyond
the 2-second censoring budget. Each table reports the median of 15 per-instance
summaries; `Δ` is the median paired Python-minus-C++ difference, with a
10,000-resample bootstrap 95% CI over instances. `p` is the exact paired sign-test
p-value after Holm correction across 12 configurations for that metric. At α=.05,
positive `Δ` favors C++ for lower-is-better metrics and negative `Δ` favors C++
for higher-is-better rates. These results compare the tested configurations, not
algorithmic equivalence.

Penalized objective difference is `100 × (returned minimization objective + exact
optimum) / exact optimum`; it includes the historical overweight penalty, so the
very large Python IPR value reflects infeasible terminal solutions and is
interpreted alongside feasibility. Target-time values are capped at 2 seconds,
with misses scored at the 2-second cap used in this preliminary run. Process latency is measured from process launch
to exit, not just search time.

#### Penalized objective difference from exact optimum (%)

| Solver | Python | C++ (64-bit fix) | Paired Δ Python−C++ (95% CI), pp | Holm p |
|---|---:|---:|---:|---:|
| BRKGA | 5.9 | 2.6 | +2.4 [+1.2, +7.1] | 0.0007324 |
| BRKGA-CS | 8.1 | 0.9 | +7.7 [+1.7, +24.8] | 0.0009766 |
| GA | 5.8 | 4.5 | +1.0 [+0.6, +3.3] | 0.0007324 |
| GRASP | 8.6 | 1.0 | +8.2 [+1.4, +28.5] | 0.0007324 |
| ILS | 9.0 | 0.7 | +8.3 [+2.9, +29.4] | 0.0007324 |
| IPR | 105537.0 | 7.5 | +105526.7 [+37676.1, +119582.6] | 0.0007324 |
| LNS | 6.6 | 2.9 | +3.0 [+2.0, +5.0] | 0.0007324 |
| MultiStart | 7.8 | 7.3 | +0.4 [+0.2, +0.6] | 0.0007324 |
| PSO | 5.9 | 3.4 | +1.7 [+1.2, +3.1] | 0.0007324 |
| SA | 6.8 | 4.0 | +1.9 [+1.4, +3.2] | 0.0007324 |
| VNS | 9.3 | 0.7 | +8.5 [+1.9, +11.7] | 0.0007324 |
| RKO-default | 6.9 | 1.0 | +6.1 [+2.4, +7.3] | 0.0009766 |

#### Feasible terminal solutions (%)

| Solver | Python | C++ (64-bit fix) | Paired Δ Python−C++ (95% CI), pp | Holm p |
|---|---:|---:|---:|---:|
| BRKGA | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| BRKGA-CS | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| GA | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| GRASP | 73.3 | 100.0 | -26.7 [-30.0, -23.3] | 0.0007324 |
| ILS | 73.3 | 100.0 | -26.7 [-33.3, -16.7] | 0.0007324 |
| IPR | 36.7 | 100.0 | -63.3 [-66.7, -50.0] | 0.0007324 |
| LNS | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| MultiStart | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| PSO | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| SA | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |
| VNS | 73.3 | 100.0 | -26.7 [-30.0, -20.0] | 0.0007324 |
| RKO-default | 100.0 | 100.0 | +0.0 [+0.0, +0.0] | 1 |

#### Runs reaching the 1%-optimality-gap target within 2 seconds (%)

| Solver | Python | C++ (64-bit fix) | Paired Δ Python−C++ (95% CI), pp | Holm p |
|---|---:|---:|---:|---:|
| BRKGA | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| BRKGA-CS | 0.0 | 66.7 | +0.0 [-66.7, +0.0] | 0.125 |
| GA | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| GRASP | 0.0 | 46.7 | -43.3 [-100.0, +0.0] | 0.009766 |
| ILS | 0.0 | 70.0 | -56.7 [-96.7, +0.0] | 0.009766 |
| IPR | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| LNS | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| MultiStart | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| PSO | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| SA | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | 1 |
| VNS | 0.0 | 63.3 | -40.0 [-96.7, -3.3] | 0.005859 |
| RKO-default | 0.0 | 53.3 | -36.7 [-60.0, -20.0] | 0.005859 |

#### Capped time-to-1%-gap (seconds)

| Solver | Python | C++ (64-bit fix) | Paired Δ Python−C++ (95% CI), s | Holm p |
|---|---:|---:|---:|---:|
| BRKGA | 2.000 | 2.000 | +0.000 [+0.000, +0.017] | 0.875 |
| BRKGA-CS | 2.000 | 1.411 | +0.018 [+0.000, +0.870] | 0.07031 |
| GA | 2.000 | 2.000 | +0.000 [+0.000, +0.000] | 1 |
| GRASP | 2.000 | 2.000 | +0.000 [+0.000, +1.505] | 0.125 |
| ILS | 2.000 | 0.640 | +0.777 [+0.000, +1.510] | 0.04297 |
| IPR | 2.000 | 2.000 | +0.000 [+0.000, +0.000] | 1 |
| LNS | 2.000 | 2.000 | +0.000 [+0.000, +0.013] | 0.875 |
| MultiStart | 2.000 | 2.000 | +0.000 [+0.000, +0.000] | 1 |
| PSO | 2.000 | 2.000 | +0.000 [+0.000, +0.000] | 1 |
| SA | 2.000 | 2.000 | +0.000 [+0.000, +0.000] | 1 |
| VNS | 2.000 | 0.714 | +0.546 [+0.000, +1.392] | 0.04297 |
| RKO-default | 2.000 | 1.949 | +0.051 [+0.000, +0.611] | 0.02344 |

#### Process launch-to-exit latency (seconds)

| Solver | Python | C++ (64-bit fix) | Paired Δ Python−C++ (95% CI), s | Holm p |
|---|---:|---:|---:|---:|
| BRKGA | 2.400 | 2.013 | +0.387 [+0.340, +0.651] | 0.0007324 |
| BRKGA-CS | 2.405 | 3.018 | -0.490 [-1.366, -0.430] | 0.00293 |
| GA | 2.384 | 2.019 | +0.363 [+0.313, +0.456] | 0.0007324 |
| GRASP | 2.340 | 2.369 | -0.006 [-0.109, +0.026] | 0.3018 |
| ILS | 2.339 | 2.598 | -0.208 [-0.347, -0.190] | 0.0007324 |
| IPR | 2.304 | 2.004 | +0.300 [+0.281, +0.351] | 0.0007324 |
| LNS | 2.334 | 2.009 | +0.324 [+0.278, +0.392] | 0.0007324 |
| MultiStart | 2.357 | 2.004 | +0.353 [+0.323, +0.426] | 0.0007324 |
| PSO | 2.351 | 2.013 | +0.337 [+0.285, +0.377] | 0.0007324 |
| SA | 2.352 | 2.011 | +0.342 [+0.293, +0.458] | 0.0007324 |
| VNS | 2.336 | 2.528 | -0.192 [-0.413, -0.074] | 0.2369 |
| RKO-default | 4.555 | 2.014 | +2.541 [+2.365, +3.872] | 0.0007324 |

The strongest within-sample signal is lower penalized objective difference for C++
in all 12 configurations after Holm correction. C++ also returned feasible
solutions more often for GRASP, ILS, IPR, and VNS, and reached the 1%-gap target
more often within budget for GRASP, ILS, VNS, and the default portfolio. Only ILS,
VNS, and RKO-default had Holm-significant lower time-to-target; many other
configurations never attained that target within 2 seconds. These conclusions are
limited to this workload and the configured implementations.

The process-latency table includes launch and runtime startup. C++ BRKGA-CS and
ILS had higher median process latency than Python, while Python RKO-default had
higher latency than the ten-thread C++ portfolio. Because stopping is cooperative,
returned terminal quality can reflect work completed after the nominal budget;
search-time target results are censored at 2 seconds, while process latency and
this caveat should be considered when interpreting quality comparisons.

The preliminary raw diagnostic is
[`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/cpp-python-knapsack-2s-preliminary.csv`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/cpp-python-knapsack-2s-preliminary.csv), with
10,800 trial rows and full per-trial provenance. The measured Python baseline is commit
`759309a0d8a74324806faba6b41f806eb3721dbc`; its exact source-state hash is
`30ec92bcaaa681be0b7e2f841e997c44d39d263a141a0b667cff1c42b745c142`. After the
run, the exact-profit DP helper was moved unchanged into portable
`benchmarks/problems/knapsack_utils.py` so Windows CI can import the runner; the raw hash
still records the measured pre-move source. Integration normalizes only CSV line
endings from CRLF to LF for Git; all 10,800 parsed records are unchanged and their
normalized file digest is regression-tested. Later changes on `main` are also not
represented, so this is a historical snapshot rather than a performance claim
about newer revisions. The companion summary is regenerated from the raw CSV and
is not committed.

## Bounded process-worker resources

A positive `n_jobs` now keeps the complete selected portfolio while limiting
search processes. Assignments are round-robin. At dispatch, a worker divides its
remaining common-deadline time among its remaining searches. Shorter groups can
use their entire budget; early completion benefits searches queued in that worker.
No new deadline, cross-worker work stealing or restart of finished searches is added. `n_jobs=None` now defaults to
process-usable logical CPUs, capped by portfolio size (one if discovery is unavailable).
Explicit positive limits override CPU discovery. One additional process hosts the pool;
BLAS/OpenMP threads are outside the search-worker limit.

```bash
uv run --locked python -m benchmarks.runtime.process_budget > /tmp/rko-process-budget.jsonl
```

The updated script compares automatic defaults against an explicit full-portfolio
worker limit and verifies every seeded initial candidate, worker count and result.
An identified [automatic-default reference](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/process-auto-reference.jsonl),
2026-10-20, **predates remaining-time scheduling** and retains fixed longest-group
slices. It uses the same Linux-local editable source/dependency environment for
both variants: four available CPUs, CPython 3.14.8 / NumPy 2.4.3, ten algorithms,
offline control, 128 keys and a one-second common budget. Three seeds per neutral
adapter, with alternating trial order, gave these medians:

| Adapter | Requested workers | Observed workers | End-to-end (s) | Sampled parent/children RSS sum (MiB) |
| --- | --- | ---: | ---: | ---: |
| Sphere | Automatic (`None`) | 4 | 2.550 | 287.03 |
| Sphere | Explicit 10 | 10 | 3.856 | 560.58 |
| Ordering | Automatic (`None`) | 4 | 2.413 | 287.19 |
| Ordering | Explicit 10 | 10 | 3.432 | 560.41 |

Two earlier complete repetitions also verified all initial vectors and worker
counts, with sampled RSS medians around 287/560 MiB and variable latency medians.
This is a worker-resource comparison within one source/environment, NOT a
filesystem migration or fixed-work throughput/quality result. All 36 solves
retained the full selection; different slices and live cooperation change search
work/results. RSS sums double-count shared pages and are sampled, not unique
physical memory or exact peaks. No native-thread cap or machine-wide admission
control is implied. See [migration/limits](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/process-workers.md).

The historical reference below predates automatic defaults and compares explicit
four-worker scheduling against the then-default ten dedicated workers:
2026-10-19, four-CPU WSL2, CPython 3.14.8 / NumPy 2.4.3, GIL enabled,
packaged ten-algorithm portfolio, offline control, 128 keys and a one-second
common search budget. Three seeds per numerical sphere/permutation adapter,
alternating dedicated/limited execution order, produced these medians:

| Adapter | Worker limit | Observed search workers | First decode (s) | End-to-end (s) | Sampled worker RSS sum (MiB) | Sampled parent/children RSS sum (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sphere | None | 10 | 6.632 | 8.122 | 390.4 | 481.9 |
| Sphere | 4 | 4 | 5.465 | 6.637 | 156.3 | 247.6 |
| Permutation | None | 10 | 9.772 | 11.254 | 391.7 | 483.4 |
| Permutation | 4 | 4 | 7.384 | 8.721 | 156.6 | 248.1 |

All twelve runs recorded every algorithm's seeded first decode, respected the
worker cap and returned finite, independently checked objectives and valid keys.
Memory sampling uses Linux procfs every ~20 ms. Reported peaks are maxima of
sampled RSS sums, not exact high-water marks or unique physical memory; shared
pages are counted once per process. The total includes the coordinator, manager,
workers and resource tracker. Other platforms report unavailable RSS as null.
The observation decoder adds instrumentation overhead to both variants.
Absolute startup times varied materially between reference runs on this host;
all six final limited/dedicated trial pairs used less RSS and elapsed time with
four workers, but do not treat these times as portable startup guarantees.

**These are different budget allocations**, not equal-work speedups. Ten searches
on four workers in these HISTORICAL references received at most a nominal one-third
slice each, and shorter groups finished early without redistributing idle time. First-decode latency is an
observable startup bound, not pure import time. Neither long-budget performance
nor better optimization quality is established. Active callback overruns can leave
queued algorithms less time or no time. Native thread policy and cross-worker load
balancing remain separate work; local remaining-time allocation is measured below.

An exploratory versioned elite-snapshot cache made repeated unchanged large
snapshot queries faster, but corrected full-search trials did not demonstrate a
reliable general benefit and small cases sometimes regressed. It was discarded;
no cache or additional retained worker snapshots were shipped.

## Remaining-time worker scheduling

```bash
uv run --locked python -m benchmarks.runtime.scheduling --baseline-source /absolute/path/to/trusted-baseline/src
```

Use an archived **ff70a92** checkout as the baseline. This executes trusted local
source in fresh interpreters; do not point it at untrusted downloaded Python.
Place both source trees on the same filesystem and use one interpreter/dependency
environment. The runner verifies the actual imported source paths and copies the
same one-thread native launch settings into both policies without mutating itself.

[Identified reference](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/worker-scheduling-reference.jsonl): four usable CPUs,
CPython 3.14.8 / NumPy 2.4.3, Linux-local sources/dependencies, offline parameters,
64 keys, 1.2-second common budgets. Two balanced-order repeats over three seeds,
sphere/ordering objectives and three portfolios produced **72 real spawned solves**.
All algorithm seeds, initial keys, worker counts and independent result costs passed;
none reported `not_started`. No full-trajectory equivalence is implied.

| Portfolio / workers | Median unused session time, fixed | Remaining-time policy |
| --- | ---: | ---: |
| Four searches / two workers, sphere | 0.0017 s | 0.0017 s |
| Five searches / two workers, sphere | 0.4015 s | 0.0021 s |
| Five searches / two workers, ordering | 0.4003 s | 0.0018 s |
| Default ten / four workers, sphere | 0.7972 s | 0.0024 s |
| Default ten / four workers, ordering | 0.7989 s | 0.0061 s |

Unused time is summed per worker as max(0, budget minus its search-session wall
seconds). The ten-search cases have 4.8 worker-seconds available. Sessions include
waiting and callback overruns; this is **not a CPU-utilization measurement**.
Dispatch/collection overhead is outside session timing. Dedicated and balanced
workers do not inherently gain extra time from this policy.

The measured benefit is reclaiming a known idle tail in uneven groups, not lower
end-to-end latency or universal evaluation throughput. Paired evaluation ratios
(current/fixed) ranged **0.918–1.063** across the six case/workload medians. Costs
were mixed: uneven ordering's median was 43707 versus 43719 (known minimum 43680),
while the default portfolio sphere reached zero under both policies. More allocated
work is not necessarily better search quality; live elite cooperation and unequal
algorithm budgets change trajectories. Broader scientific-quality validation remains
open. Early-return reuse is covered by deterministic worker tests; built-in searches
generally consume their limit, so these real measurements primarily test shorter groups.

See [allocation contract and migration limits](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/process-workers.md).

## Native-thread launch controls

```bash
uv run --locked --with threadpoolctl==3.7.0 python -m benchmarks.runtime.native_threads
```

This diagnostic-only dependency is not added to RKO runtime or dev dependencies.
The runner launches fresh interpreters using copied inherited/one-thread native
environments and leaves its own environment/runtime limits unchanged. Three repeats
cover sphere, matrix-vector and dense matrix-matrix callbacks with one/four actual
spawned population searches. Oversized populations stop at 64 finite evaluations,
before full generations or asynchronous elite feedback. Assigned initial keys,
complete candidate fingerprints, counts and independent costs are checked; native
teams are inspected IN workers, not inferred from a parent-only controller.

[Identified reference](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/native-threads-reference.jsonl): 2026-10-20, CPython 3.14.8,
NumPy 2.4.3 / OpenBLAS 0.3.31.dev, four usable CPUs, 512 keys, same Linux-local
source/dependency environment for both variants. The final dense four-worker prefix
measured slowest-search medians **6.016 vs 3.491 s**, end-to-end **7.564 vs 4.860 s**
and summed callback process CPU **18.574 vs 7.967 s**, inherited four-thread teams
versus one per worker. Two complete passes preserve all 36 paired candidate/count
comparisons (72 primary solves) plus four parent-only negative controls. The earlier
pass also improved dense callbacks, with variable absolute timings. Cheap/vector
search timings were mixed. Parent-only negative controls kept workers at four
threads even while the parent reported one.

This is a fixed initialization-prefix/workload-specific result, not a full-solver,
quality or native-language parity claim. Callback CPU includes native worker threads
but excludes manager/coordinator CPU. Warm-up is excluded from callback timing but
included in search/end-to-end timing. BLAS roundoff is checked tolerantly. The private
benchmark stop signal is not a supported callback protocol. Windows CI runs only:

```bash
uv run --locked --with threadpoolctl==3.7.0 python -m benchmarks.runtime.native_threads --repeats 1 --dimension 8 --evaluations 2 --workers 1
```

No Windows performance comparison or automatic library-level native cap is claimed.
See [launch recipes, scope and sources](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/native-threads.md).

## Adaptive state-graph initialization and startup

Adaptive controllers formerly compared every state against every other state to
find transitions differing in at most one parameter. Exact-width finite builtin
numeric states now use all-but-one-coordinate signature indexes; candidate labels are
sorted before weights are drawn. State/filter order, duplicate values, action
order, initial weights and first-winner maxima are unchanged. Other scalar types
and nonfinite standalone inputs keep the original pairwise behavior; no input
coercion, skipped validation, grid caching or default parameter change is used.
Dense/duplicate-heavy graphs still need all their output edges and can remain
quadratic; indexing adds temporary memory, not a universal memory improvement.

```bash
uv run --locked python -m benchmarks.algorithms.q_learning > /tmp/rko-q-learning.jsonl
uv run --locked python -m benchmarks.runtime.startup > /tmp/rko-startup.jsonl
```

Reference: 2026-10-19, four-CPU WSL2, GIL-enabled CPython 3.14.8 / NumPy 2.4.3.
The graph benchmark keeps the exact former builder body, warms and alternates
both functions, and checks serialized states and final RNG state. Four-axis,
unique-value grids in the last reference gave these median paired ratios:

| States | Pairwise/indexed initialization ratio |
| ---: | ---: |
| 1 | 1.01× |
| 81 | 3.12× |
| 625 | 16.87× |
| 2,401 | 63.28× |

One-state timings varied around parity, including minor regressions in earlier
runs; no universal gain is claimed. Separately traced graph allocation peaks
were 68,728 → 91,864 bytes at 81 states and 938,040 → 865,280 at 625. Retained traces were 68,728 → 81,728 and
938,040 → 790,880 respectively. Traces include interpreter allocation caches,
exclude input grids, and are not whole-process RSS or pure live-graph sizes.

The same runner swaps builders on the **same controller class** inside complete
PSO searches, using a valid five-value-per-axis grid (625 states). Both variants
run 2,000 evaluations, actual local search/callback isolation and final pool
fingerprinting. Three seeds × three repeats × two dimensions × three workloads
give **54 exact pairs per invocation**. Three runs passed all 162 pairs, including
costs, keys, counts, final pools and both RNG fingerprints.

To isolate search semantics, the adaptive elapsed clock is frozen while callback
stopping still works. This is **not** a real adaptive time policy or whole-RKO
speedup comparison. Latest median paired **wall / process CPU** ratios:

| Keys | Sphere | Rugged numerical | Stable permutation |
| ---: | ---: | ---: | ---: |
| 32 | 3.85 / 3.90 | 2.91 / 3.05 | 3.77 / 3.76 |
| 1,000 | 1.37 / 1.38 | 1.30 / 1.34 | 1.24 / 1.24 |

The separate startup runner executes six real, cold-spawn PSO solves on the same
checkout/environment, alternating original/indexed graph builders for three
seeds. A temporary valid 625-state TOML configuration is re-read normally; the
worker wrapper measures graph creation and the first decoder records its time
and seeded keys. All first-key hashes and final objective accounting passed.
The latest graph phase took 0.390–0.712 s pairwise versus 0.017–0.050 s indexed.
**End-to-end times were mixed:** 5.81–6.66 s versus 4.75–7.06 s for 0.1-second
budgets. Startup/import variation dominated, so these six solves do not establish
whole-process latency gains. A first callback can still exceed its budget.

A preceding instrumented default-portfolio investigation found only 0.12–0.24 s
in parent-side algorithm construction, against 1.92–3.93 s manager startup and
roughly 2.07–3.41 s between manager readiness and worker entry. It did not justify
removing fail-fast constructor validation. Import/spawn latency remains open;
never compare Linux `/tmp` and Windows-mounted checkouts as a code speedup.

## Filter-before-allocation adaptive states

A follow-up preserves the indexed graph but enumerates parameter combinations
with `itertools.product`, applying the feasibility predicate **before** creating
a `QState`. Rejected combinations no longer allocate state records, action lists
or Q-value lists. Axes are snapshotted before predicate visits; mutable predicate
payloads retain their identities. Labels, graph/action order, weights and RNG
consumption remain unchanged for valid grids. Dense accepted graphs still need
all their output edges; predicates retaining rejected payloads keep that memory.

Compare against the **indexed** implementation preceding this follow-up, rather
than crediting the earlier pairwise-to-indexed change again:

```bash
git show 65aa389:src/rko_solver/components/adaptive_control/q_learning.py > /tmp/rko-q-materialized.py
uv run --locked python -m benchmarks.algorithms.q_state_memory \
  --reference /tmp/rko-q-materialized.py > /tmp/rko-q-state-memory.jsonl
```

Only execute a trusted reference file. The benchmark alternates seven seeded
builds per synthetic grid/filter and compares every state field and RNG state.
Reference: 2026-10-19, the same WSL2 / CPython 3.14.8 / NumPy 2.4.3 setup above.
Two invocations reproduced these traced allocation peaks exactly:

| Combinations | Accepted states | Former peak bytes | New peak bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 625 | 125 | 243,920 | 161,696 | 33.7% |
| 2,401 | 343 | 957,008 | 532,344 | 44.4% |
| 15,625 | 3,125 | 6,530,080 | 5,603,360 | 14.2% |

These are filtered-grid construction peaks, **not RSS or general solver memory**.
Traces include interpreter allocation caches, not just live graph storage.
All-accepted grids showed essentially unchanged peaks; a one-combination grid
added 416 traced bytes. More selective filters showed larger reductions, but
those synthetic singleton cases are not representative search-quality evidence.

The same runner also completed **108 exact fixed-work adaptive PSO pairs** across
two invocations (sphere/rugged/permutation; 32/1,000 keys). Costs, keys, evaluation
counts, final pools and both RNG fingerprints matched. Whole-search timing was
mixed, so **no reliable full-solver speedup is established**. Adaptive clocks are
frozen only for this replay check; real time-based adaptation and cold process
startup were not benchmarked by this follow-up. No parameter defaults, RNG
implementation, callback isolation or runtime dependencies changed.

## Managed IPR selected elite transfer

IPR previously fetched the whole managed elite pool and then selected two ranks.
The built-in proxy now draws the same two ranks **in the requesting process** and
asks the server to copy only those entries under one lock. Pool occupancy never
decreases, so ranks from the preceding count remain valid if a writer adds
entries. Both entries come from the same current snapshot, in selection order.
No revision cache, stale local snapshot or server-side RNG was introduced.

```bash
uv run --locked python -m benchmarks.algorithms.elite_pair > /tmp/rko-elite-pair.jsonl
```

Only built-in managed proxies expose the private sampling capability. Local and
custom pools retain full-snapshot sampling with the unchanged `ElitePool`
protocol; two-entry pools also retain it because there is nothing to avoid
transferring. Public `get_elite`, key types, source isolation and validation are
unchanged. The count and pair still require **two RPCs**: this reduces their
payload, not their number. Concurrent timed portfolios remain nondeterministic;
sampling before instead of after a snapshot RPC can change interleavings.

The runner swaps the former and production `solve` methods on the **same IPR
class**, with the same production relinking kernel and real spawned pool server.
Each search starts with ten fresh workload-consistent elites. Both paths warm up
before measurement; execution order alternates and collection occurs before
search timing. At 32 keys each search completes 20,000 evaluations; at
1,000/10,000 it completes 2,000. Three seeds × three repeats × three workloads ×
three dimensions yield **81 exact paired searches per invocation**. Each pair
checks keys, costs, counts, final pool and Python/NumPy RNG fingerprints. The
original method and caller streams are restored in `finally`.

Reference: 2026-10-19, four-CPU WSL2, GIL-enabled CPython 3.14.8 / NumPy 2.4.3.
Two production runs passed all 162 paired comparisons. The following is the last
run's median paired snapshot/selected-transfer ratio, **wall / client CPU**:

| Keys | Sphere | Rugged numerical | Stable permutation |
| ---: | ---: | ---: | ---: |
| 32 | 1.01 / 1.01 | 1.03 / 1.02 | 1.05 / 1.05 |
| 1,000 | 1.45 / 1.30 | 1.16 / 1.11 | 1.15 / 1.10 |
| 10,000 | 2.08 / 1.86 | 1.20 / 1.11 | 1.11 / 1.06 |

Large-vector gains repeated; small-case timing varied in exploratory runs and
individual paired trials can be slower. These results do not establish a
universal gain. **Client CPU excludes server CPU**; wall time includes RPC waits.
Server startup, pool creation/seeding and final fingerprint queries are outside
search timing. No concurrent portfolio writers are used for this timing test;
separate regression coverage tests spawned publication and concurrent writes.

Isolated retrieval median ratios were 2.67× at 1,000 keys and 4.50× at 10,000.
Serializing returned entries with default `pickle` measured 90,175 → 18,046 bytes
at 1,000 keys and 900,463 → 180,100 at 10,000, approximately **80% less entry
data** for a ten-entry pool. These are not packet sizes: RPC envelopes and
transport overhead are excluded. There is no whole-process RSS or total-CPU
claim, and process startup latency is **not** addressed by this change. Full
portfolio speed and scientific solution quality require separate measurements.

## IPR fixed-work block copying

IPR now assigns multi-gene guide blocks with NumPy slices instead of a Python
loop. Single-gene blocks use direct scalar assignment. Candidate ownership,
callback isolation, path order, first-best tie handling and RNG sources remain
unchanged; no dependency or default configuration was added.

```bash
uv run --locked python -m benchmarks.algorithms.ipr > /tmp/rko-ipr.jsonl
```

The executable scalar reference retains the former `_relink` method body.
Measurements swap that method on the **same IPR class**, avoiding inherited-versus-
direct dispatch differences. All other components are production code, including
SearchSession's protective copies and SolutionPool operations. Initial elites use
the actual workload objective and an independent RNG; they do not count as search
evaluations. Both variants warm up before measurement, alternate order, and restore
the original method and caller RNG states on exit.

Reference: 2026-10-19, four-CPU WSL2, GIL-enabled CPython 3.14.8 / NumPy 2.4.3,
after integrating main's operator-override and property/mutation-testing PRs.
Three seeds × three repeats × three workloads × seven dimensions yielded **189
paired searches**. Every pair matched exact best keys, costs, evaluation counts,
final elite-pool contents and Python/NumPy RNG fingerprints. Runs used 20,000
completed search evaluations through 80 keys and 2,000 at 1,000/10,000 keys.

Median paired scalar/production ratios, **wall / process CPU**; values below one
are slower, not improvements:

| Keys | Sphere | Rugged numerical | Stable permutation |
| ---: | ---: | ---: | ---: |
| 1 | 1.06 / 1.06 | 0.99 / 0.99 | 1.00 / 1.00 |
| 8 | 1.11 / 1.11 | 0.99 / 0.99 | 1.00 / 1.00 |
| 32 | 0.87 / 0.88 | 0.97 / 0.97 | 0.98 / 0.98 |
| 79 | 1.17 / 1.17 | 0.99 / 0.99 | 1.12 / 1.12 |
| 80 | 1.13 / 1.13 | 1.07 / 1.07 | 1.10 / 1.10 |
| 1,000 | 2.47 / 2.47 | 1.34 / 1.34 | 1.30 / 1.30 |
| 10,000 | 3.46 / 3.46 | 1.45 / 1.45 | 1.22 / 1.22 |

Large-vector benefits repeated across exploratory runs; absolute timings varied.
Small cases were inconsistent, including regressions: no universal or small-vector
speedup is claimed. Extra repeated comparisons do not turn these synthetic
workloads into independent real-world problem families.

Separately warmed, isolated `_relink` tracing measured the same peak for both
variants: 40,560 bytes at 1,000 keys and 400,560 at 10,000. Inputs were allocated
before tracing. Full candidate copies remain; this is not a whole-solver memory
or RSS improvement. Forty independent list-model regression cases compare every
evaluated candidate bit-for-bit, including signed zero, partial blocks, stable
ordering ties, source immutability and positive/negative-stride inputs.

These measurements cover complete **serial IPR searches**, not just assignment
microbenchmarks. They exclude process startup, manager IPC, expensive external
callbacks, scientific optimization quality and C++/Rust parity. The runner may
take several minutes on this reference host and is not part of normal CI.

## PSO fixed-work searches

PSO now uses NumPy for independent genes within a particle at 32+ dimensions,
while moving particles sequentially and preserving the two Python RNG draws per
gene, arithmetic order, boundary reversion and callback sequence. Smaller vectors
retain scalar movement. No compiler/JIT or new runtime dependency is required.

A 2026-10-19 Python 3.14.8 / NumPy 2.4.3 WSL2 reference run (four CPUs,
GIL enabled, baseline `577b3c4`) compared the former scalar formula against batched movement using actual PSO, local search, elite exchange
and callback isolation. Each pair has exactly 2,000 evaluations; execution order
alternates across three seeds and three repeats. The table gives median paired
wall-time ratios (**scalar / production**), not microkernel speedups:

| Keys | Sphere | Rugged numerical | Permutation |
| ---: | ---: | ---: | ---: |
| 8 | 1.12× | 0.98× | 0.85× |
| 32 | 1.67× | 1.45× | 1.77× |
| 100 | 1.72× | 1.44× | 1.39× |
| 1,000 | 1.12× | 1.13× | 1.10× |

All 108 pairs matched exact best-key hashes, costs, evaluation counts and both RNG
state hashes. All 54 pairs at 32/100 keys were faster in this run. Eight-key
movement remains scalar; its variable timing is not an improvement claim. Gains
at 1,000 keys were smaller and varied between runs, including a slower rugged
case in an earlier run. Local-search and objective costs limit total benefit.
No general portfolio, process-backend, expensive-callback or quality gain follows.

```bash
uv run --locked python -m benchmarks.algorithms.pso > /tmp/rko-pso-paired.jsonl
```

The runner reports CPU time separately from elapsed time and traces movement
allocations outside timing. The scalar reference overrides only movement;
production PSO control flow is shared. This introduces the same method-call
boundary on both sides, so tiny-dimensional comparison with the original inline
loop is approximate. Batching needs temporary O(n) scratch: about 40.5 KB peak
for 1,000 keys versus about 120 bytes in the isolated scalar movement probe.
This is a runtime/scratch-allocation tradeoff, not a memory-reduction claim.
All arrays and traces are local; no whole-process RSS measurement is implied.

## Knapsack process reference

Latest measurement: **2026-10-18**, starting at 15:36 UTC, on standalone solver
revision `daa2e94fb1379994705168d5d6f3c2cc8674ba58`. Cleanup moves this runner but
does not change it or the solver. Host: WSL2/Linux, Python 3.14.8 with the GIL,
four available CPUs. This is one reproducible reference experiment, not a
performance guarantee or a release certification.

### Reproduce

The CPU-accounting runner requires Linux/WSL; the library itself is tested on
Windows too. From the repository root:

```bash
uv sync --locked --group dev
curl -fL https://raw.githubusercontent.com/likr/kplib/c5bea0df8169749caaba5ce7dfcf21437aa1ca5c/00Uncorrelated/n01000/R01000/s000.kp \
  -o /tmp/rko-s000.kp
uv run --locked python -m benchmarks.engines.knapsack \
  /tmp/rko-s000.kp benchmarks/results/knapsack.csv
```

Generated `results/` directories are ignored. Do not overwrite the checked-in
[reference CSV](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/knapsack-reference.csv) without rerunning the experiment and
updating its date, tested revision and interpretation here.

Data: KPLIB, 1000 items, capacity 252480, pinned upstream revision
`c5bea0df8169749caaba5ce7dfcf21437aa1ca5c`.
SHA256: `8f555b2b40dff1298d841a8e5abc327a8f1135ce8188e84249cd1352f959ffed`.
The runner verifies that fingerprint. The external instance is not redistributed
because its licensing has not been verified.

### Method

SA/BRKGA/GA/PSO, online control, pool size 10, 15 search seconds, seeds 42/43/44;
process backend uses four workers, compared with four Python threads. The
threshold decoder (`key > 0.5`) and reference penalty objective are unchanged.
The runner computes an independent 0/1 capacity-DP optimum, self-checks that
oracle on smaller cases and verifies returned cost/decision accounting. CPU
seconds include the parent and reaped children; elapsed time includes startup.
Thread initialization differs from process streams, so trajectories are not
matched. Six runs take approximately two minutes on this host.

Exact optimum: **400811**, DP time 2.669 s. Profit/weight greedy: **400792**,
gap **0.00474%**.

### Current results

All six trials completed without errors and returned feasible solutions with
independently checked costs.

| Execution | Seed | Profit | Gap % | End-to-end seconds |
| --- | ---: | ---: | ---: | ---: |
| process | 42 | 329395 | 17.8179 | 17.2681 |
| process | 43 | 322273 | 19.5948 | 17.5249 |
| process | 44 | 324203 | 19.1132 | 17.6503 |
| thread | 42 | 315909 | 21.1826 | 15.0152 |
| thread | 43 | 310570 | 22.5146 | 15.0109 |
| thread | 44 | 304355 | 24.0652 | 15.0372 |

Mean process gap: **18.8420%**, elapsed 17.4811 s, CPU use 2.8560 cores.
Mean thread gap: **22.5875%**, elapsed 15.0211 s, CPU use 1.0420 cores.

**Quality remains poor**, well behind greedy. Multicore CPU usage is established;
fixed-work speedup, statistical superiority and competitive optimization are not.
Timed searches vary with scheduling/elite exchange even with fixed seeds. One
instance and three seeds are insufficient to generalize or attribute changes
between measurements. Older snapshots remain in Git history, not as a growing
set of dated reports in the current tree.

Problem-aware decoding/initialization, more instance families, independent RNGs
and fixed-work profiling remain [open work](../docs/status.md). Do not silently
replace the reference decoder or omit negative results to improve presentation.

## Blending throughput comparison

A five-seed, 2-second serial SA experiment on a synthetic 1,000-key sphere
objective measured median **3,150 evaluations/s** with the former blending loop
and **4,150 evaluations/s** with the batched offspring-selection implementation
(**31.7% higher throughput**). The optimized function consumes the same Python
random draws in the same order; only offspring selection/complement work is
batched. This synthetic, single-thread result does not imply process or expensive
callback speedups.

Reproduce from the repository root:

```bash
uv run --locked python -m benchmarks.algorithms.blending
```

The script prints every seed and median throughput. It restores the production
blending operator even if a search fails.

## Genetic-algorithm population memory

A one-generation GA allocation probe used an identity decoder and a sphere
objective with 100 chromosomes of 5,000 keys. Peak `tracemalloc` allocation
fell from **11.72 MiB** at `36c1b8f` to **8.08 MiB** after releasing the previous
population once parent selection is complete (**31.0% lower**). The seeded best
objective stayed exactly `1594.6759`. This isolates population-transition
allocations; the benchmark stubs Nelder-Mead and is not whole-solver RSS evidence.

Run from the repository root:

```bash
uv run --locked python -m benchmarks.algorithms.ga_population_memory
```

To compare a baseline checkout, copy the runner into that checkout and run the
same command there. Keep dimensions, population size, seeds, Python and NumPy
versions fixed when comparing results.

## Shared incumbent and elite-pool allocations

On Python 3.14.8 / NumPy 2.4.3, the shared callback boundary now retains its
already-detached NumPy key snapshot instead of materializing a Python float list
at every improvement. Public result keys are still lists. Both protective decoder
copies, finite-objective validation and deadline handling remain enabled.

A 1,000-evaluation stream over 10,000 keys with an improving objective measured
retained traced allocation **322,704 → 80,376 bytes** (-75.1%) and peak allocation
**800,608 → 240,656 bytes** (-69.9%). The untraced callback-stream time was
0.2321 → 0.0082 seconds; this deliberately improvement-heavy stream is not a
whole-search throughput claim. Periodic improvements and plateaus are included
in the runner to expose workload sensitivity.

The elite pool also reuses its first validated private list copy rather than
copying that copy again. A capacity-one pool accepting 100 successive improvements
with 10,000 keys measured peak traced allocation **242,008 → 163,512 bytes**
(-32.4%) against `0f3b426`. Retained pool storage is unchanged. These figures
exclude preallocated source data and do not measure process RSS or IPC.

```bash
uv run --locked python -m benchmarks.runtime.search_session
uv run --locked python -m benchmarks.runtime.fixed_work > /tmp/rko-fixed-work.jsonl
git show 0f3b426:src/rko_solver/orchestration/search.py > /tmp/rko-baseline-search.py
uv run --locked python -m benchmarks.runtime.fixed_work \
  --baseline-search /tmp/rko-baseline-search.py > /tmp/rko-paired-search.jsonl
```

The first runner contains the prior incumbent evaluator as a reference; copy it
into the baseline checkout to compare pool allocation. The second runs actual
SA, GA and BRKGA searches with sphere, rugged numerical and stable-permutation
decoders/objectives: three seeds and exactly 2,000 evaluations per search, with
real local search and elite exchange. Compare matching JSON records across
checkouts; costs, key fingerprints, evaluation counts and both RNG fingerprints
must agree before interpreting elapsed times. The optional baseline flag executes
that trusted module and alternates implementations in the same process for three
repeats; other components, including the elite pool, use production code in both
variants. In 81 paired searches all replay checks matched, and per-workload median
paired elapsed changes ranged from -2.6% to +2.6%: no reliable whole-search runtime
gain was established. Avoid interpreting separate Linux-filesystem and mounted
Windows checkouts as a controlled runtime comparison. Serial timing excludes
process startup, configuration I/O and transport, and does not establish
native-code parity.

## Owned RNG replay and overhead

`random_streams.py` compares production searches using private Python/NumPy
streams against a **trusted pre-isolation source package** loaded under a separate
namespace. It warms each case, balances execution order over two repeats and
three seeds, and checks 1,000 evaluations at 64 keys for all eleven algorithms,
only where BOTH constructors share the search contract and requested control.
SA now has an adaptive path absent from the historical pre-isolation baseline;
that mode is `not_comparable`, never mislabeled as equivalent online runs.
GRASP's sampled-lattice and subsequent construction-count/subset corrections change
both modes. Earlier near-only and lattice-only references without the matching
internal replay-contract token are `not_comparable` for both. This
avoids reporting intentional candidate/RNG changes as isolation regressions.
IPR's unchanged-block callback pruning also requires a matching replay token;
older unpruned IPR is explicitly `not_comparable` for RNG-only comparisons.
Offline SA remains comparable; historical 342-pair reference files retain their
original algorithm scope, not coverage of the new GRASP policy. Costs, keys, final elites and both final
RNG states must match exactly. Adaptive policy clocks are frozen, not real timed
cooperation. The reference package executes Python code and must be trusted.

```bash
git worktree add --detach /tmp/rko-rng-baseline-a281c6a a281c6a
uv run --locked python -m benchmarks.algorithms.random_streams \
  --reference /tmp/rko-rng-baseline-a281c6a/src/rko_solver > /tmp/rko-rng-replay.jsonl
```

One WSL2 reference passed all **342 pairs**. Across its 57 case medians, the median
baseline/owned wall and CPU ratios were **0.981 / 0.983**; individual cases varied
substantially in both directions. These are short serial fixed-work measurements,
not an aggregate throughput ratio or proof of a universal overhead bound.
Per-pair timings are retained in the JSON output. Stream construction, imports,
configuration reads and process startup are outside the timed region.

This is a correctness change, not a speed optimization: independent searches no
longer reseed global generators, and seeded thread searches are now supported.
Callback-global draws are neither implicitly seeded nor rolled back; stochastic
callbacks must own their generators. Standalone built-in operators retain global
RNG compatibility. No RSS, whole-portfolio speedup or quality improvement follows
from these replay checks.

## Shared startup matched-work pilot (not timing)

```bash
uv run --locked python -m benchmarks.algorithms.prefill_work > /tmp/prefill-work.jsonl
```

`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/prefill-work-reference.jsonl` identifies 60 paired / 120 real serial Python trials:
IPR, GRASP and MultiStart; four pure objective families; 20 keys; capacity 10;
five seeds; **256 total completed objectives including startup** per trial.
Policy clocks are frozen offline, with a separate real emergency guard. Both
arms also make exactly one final unscored decoder call, recorded explicitly.
Actual search seeds/first search chromosomes match within pairs; initial raw
prefill slots match across algorithm/workload groups for the same seed. Two full
runs reproduced byte-identical JSONL in the identified environment.

IPR improved on 15/15 non-flat pairs and improved beyond its startup best in all
15. GRASP had 1 better / 11 tied / 3 worse; MultiStart 1 better / 14 tied. Flat
pairs all tied. These are small fixed-work pilot observations, not statistical
superiority or a recommendation to enable prefill globally. No timings, throughput,
Knapsack feasibility or C++ parity were measured. See
[controls, results and limits](../docs/prefill-matched-work.md). The runner uses an
internal cooperative stop seam; it does not add a public fixed-evaluation API.

The [hosted expansion](../docs/prefill-expanded-work.md) covers 20/100/500 keys,
256/1024 total evaluations and 20 paired seeds: 1,440 pairs / 2,880 trials.
`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/prefill-expanded-pairs.csv` and `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/prefill-expanded-summary.json` retain compact
paired evidence/provenance; `prefill_report.py` validates raw controls and recomputes
family-specific summaries. Across non-flat pairs, IPR is 342 better/18 worse,
GRASP 150/139/71 and MultiStart 7/342/11 (better/tied/worse). No default switch.
All 102 GRASP wins at 500 keys retain the startup best; neither budget can finish
its first construction (minimum 25,262 objectives at packaged settings). Interpret
these as limited-budget observations, not improved complete-GRASP cycles. Adaptive,
real-time, application and native-performance evidence remains separate.

## IPR work and population diagnosis (not timing)

```bash
uv run --locked python -m benchmarks.algorithms.ipr_diagnosis
```

`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ipr-diagnosis-reference.jsonl` contains 36 cases: three seeds, three synthetic
objectives, two starting-population modes and a separately labeled exact-vector
admission control, each charged exactly 1,024 completed objective evaluations.
Production two-seed cases use 2 seed + 1,022 path evaluations; ten-elite cases use
11 + 1,013, including production IPR's unconditional extra initial draw.

In the historical `0c3a573` reference, all three ordinary-bootstrap sphere cases
collapse to one distinct vector in ten pool slots. Rejecting exact clones in the isolated control eliminates identical
parents but does not improve the best score in any of the nine two-seed cases.
A direct one-differing-block pair makes 55 evaluations for only two unique vectors.
More initial seeds improve the sphere/threshold examples here, not all domains;
combining larger populations with duplicate rejection has mixed relative outcomes.

See [diagnostic contracts and findings](../docs/ipr-diagnosis.md) for seed-prefix
matching, source fingerprints, work accounting and reference-source limitations.
The diagnosis itself changed no production policy or active Knapsack benchmark.
The subsequent [chromosome-uniqueness correction](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/elite-diversity.md) is
recorded separately in `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ipr-unique-elites-reference.jsonl`: all 36 cases retain
unique chromosomes and select zero identical-parent pairs. Equal-budget production
traces now match the isolated control; initialization remains fully charged. Scores
are unchanged in the two-seed cases and mixed versus old ten-seed production.
The header also fingerprints the pool source so admission changes are identifiable.
The subsequent [unchanged-block correction](../docs/ipr-block-pruning.md) has its
own `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ipr-pruned-blocks-reference.jsonl`: the direct one-differing-block case falls
from 55 to two callbacks, preserving the virtual path and deterministic minimum.
All 36 cases still charge exactly 1,024 completed evaluations; full-search path/RNG
counts can therefore differ from older work records. Stateful/stochastic callback
results can change. This is not a throughput, feasibility, C++ parity or native
backend result.

The per-gene `ScalarIPR` control in `benchmarks/algorithms/ipr.py` shares current pruning and
virtual-step rules, so new copy-kernel comparisons vary copying alone. Historical
IPR speed data retains its original policy/version; no new speedup is measured.

RNG-isolation replay deliberately injects the current `SolutionPool` into both
historical and current algorithm implementations. That controls the shared pool
context; it is not a replay of historical application admission semantics or a
reinterpretation of historical timing/result files.

## Parameter tuning bake-off

`benchmarks/tuning/` compares ways of choosing the fixed (offline) parameters of SA, BRKGA and
GRASP: random search with successive halving, iterated racing in the style of irace (not irace
itself), Optuna's TPE sampler with median pruning, and RKO tuning RKO. It measures how much each
gains over the packaged default and over a random configuration, and reports where it loses.

**Protocol.** Each session gives a tuner the same budget of solver runs (1,000 by default) on 12
training instances of one problem family (Knapsack with 300 items, TSP with 60 cities, shifted
Rastrigin in 30 dimensions), then scores the configuration it returns on 20 held-out instances
with 5 seeds that no tuner saw. Runs use the Rust engine, one worker and a limit of 50,000
evaluations, so the work never depends on machine speed. A score is the cost normalized per
instance: 0 equals the best of longer default-parameter runs, 1 equals a barely started search
and negative values beat that reference. The default and one random configuration per repetition
go through the identical held-out scoring. Tables give bootstrap 95% intervals that resample both
repetitions and instances.

```bash
uv run --locked --group tuning python -m benchmarks.tuning run --directory tuning-work --workers 4
uv run --locked --group tuning python -m benchmarks.tuning report --directory tuning-work
```

`run` resumes: sessions already in `tuning-work/results.jsonl` are skipped. Conclusions hold for
the evaluation budget and the problem families measured and are not a claim about other budgets
or problems; in particular a default that is poor at 50,000 evaluations may be adequate at
millions.

### Results of the 2026-10 run

Reference data: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-bakeoff-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-bakeoff-reference.jsonl) holds all 459
sessions (3 algorithms, 3 families, 4 tuners and the baselines, 10 repetitions each) and
[`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-confirm-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-confirm-reference.jsonl) the longer-budget check. They were
produced on one 6-core machine with the Rust engine and 4 workers. The harness is the one merged as
`38b29db`; four fixes to it that do not change any score (memory use of workers, plain floats from
the search space, failing fast, start and end logs) landed during the run. Re-running four of the
earliest sessions with the final code reproduced their configurations and held-out scores exactly.
`uv run --group tuning python -m benchmarks.tuning report --results https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-bakeoff-reference.jsonl`
regenerates every per-cell table with its intervals.

Mean held-out gap (0 is the calibration reference, 1 a barely started search; lower is better):

| Cell | default | random | random_halving | racing | optuna_tpe | rko |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SA on kp | 0.538 | 0.437 | 0.172 | 0.124 | 0.156 | 0.188 |
| SA on tsp | 0.571 | 0.328 | 0.095 | 0.071 | 0.087 | 0.088 |
| SA on rastrigin | 0.473 | 0.374 | 0.010 | 0.008 | 0.011 | 0.010 |
| BRKGA on kp | 0.250 | 0.284 | 0.076 | 0.034 | 0.042 | 0.090 |
| BRKGA on tsp | 0.181 | 0.193 | 0.157 | 0.157 | 0.156 | 0.161 |
| BRKGA on rastrigin | 0.036 | 0.042 | 0.019 | 0.019 | 0.018 | 0.020 |
| GRASP on kp | 0.219 | 0.336 | 0.168 | 0.156 | 0.154 | 0.161 |
| GRASP on tsp | 0.061 | 0.068 | 0.066 | 0.066 | 0.065 | 0.068 |
| GRASP on rastrigin | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |

Mean cost of a tuning session:

| Tuner | Mean tuning time per session (s) | Mean solver runs |
| --- | ---: | ---: |
| random_halving | 99 | 994 |
| racing | 85 | 987 |
| optuna_tpe | 81 | 1000 |
| rko | 82 | 1000 |

What the data show, and what it does not:

- **SA's packaged default loses clearly in every family.** Its gap is 0.47 to 0.57 against 0.008 to
  0.17 after tuning, and every tuner beats it in all 10 repetitions of all three cells. A random
  configuration is not enough: random draws tie with the default in two of the three SA cells, so
  the gain comes from tuning and not from leaving the default.
- **That is not only a short-budget effect.** Re-scoring the configurations chosen by iterated
  racing at ten times the budget (500,000 evaluations, 10 held-out instances, 3 fresh seeds each)
  leaves the SA default at 0.20 (Knapsack), 0.25 (TSP) and 0.11 (Rastrigin) against 0.006, 0.018 and
  0.000 for the tuned configurations.
- **BRKGA** improves in all three families at the tuning budget (Knapsack 0.25 to 0.034 with racing).
  At ten times the budget the gain remains on Knapsack (0.028 to 0.001) and vanishes elsewhere, where
  the default is already at 0.000 (Rastrigin) or ties (TSP).
- **GRASP's default is close to what tuning finds.** Tuning helps on Knapsack (0.219 to between 0.154 and 0.168 depending on the tuner)
  and the difference is gone at ten times the budget. On TSP the tuned configurations are slightly
  worse than the default (+0.004 to +0.008; racing, random halving and RKO are significantly
  worse, Optuna ties): twelve noisy training instances cannot improve a default that is already
  near the floor, and picking the best of many noisy candidates adds a little of its own noise.
  On Rastrigin every method sits at the 0.001 floor.
- **The four tuners are close to each other and far from the default.** Per cell, iterated racing
  is the best or indistinguishable from the best in 9 of 9 cells, Optuna's TPE in 6, random search
  with halving in 5 and RKO-on-RKO in 3 (paired bootstrap on the same instances). Racing is clearly
  best on SA (Knapsack, Rastrigin) and on BRKGA Knapsack; elsewhere the differences are within the
  intervals. All four spend about 80 to 100 seconds per session on this machine.

Limitations that matter when reading these numbers:

- **Search bounds were binding.** The tuned SA configurations cluster at the lower bounds of the
  space (`t0` 1e3, `alpha` 0.9, `beta_max` 0.01, `sa_max` 10 on Rastrigin) and BRKGA's population
  at 500 on Knapsack and 10 on TSP and Rastrigin. These gains and tuner rankings are conditional
  on the ranges. Wider ranges require separate held-out measurement; the gains are not guaranteed
  lower bounds on what a finite-budget tuner would achieve in a larger space.
- **One size per family, one engine, one budget (plus its tenfold check).** Nothing here covers
  larger instances, other problem types or the other eight algorithms.
- **Gaps are relative to a calibration reference** built from default-parameter runs, so a negative
  gap means beating that reference, not optimality.
- **The default row is one deterministic configuration.** Its interval reflects held-out instances
  only; the tuners' intervals reflect instances and repetitions.
- **Racing is irace-style, not irace.** No conclusion about the irace package follows.
- **No default was changed.** The held-out instances have now been looked at. Choosing new packaged
  defaults from this run would need wider bounds and a fresh held-out set.

### Expanded-range follow-up protocol

The follow-up freezes **iterated racing**, selected from the first study, and compares the
original and expanded ranges on the **same new cohort** (`--seed-offset 1000000`). No first-study
instance or calibration file is reused. Both profiles retain the same 12 training instances,
20 test instances, five test seeds, ten tuning repetitions, 1,000 training runs per repetition
and 50,000 evaluations per run. Only SA is re-measured; the expanded BRKGA ranges are provided
and validated but not measured in this follow-up. No packaged default changes.

The `original` profile is unchanged. The `expanded` profile widens SA's `sa_max` to [1, 5000],
`t0` to [0.01, 1e8], `alpha` to [0.5, 0.999], `beta_min` to [1e-5, 0.1], and `beta_max` to
[1e-4, 0.5], with the same scales and joint-constraint repair. BRKGA's population range widens to
[4, 2000]; its other axes remain unchanged. Results store the profile, seed offset, parameter
ranges and source commit. Resuming with different budgets, cohorts or ranges is rejected.

```bash
uv run --locked --group tuning python -m benchmarks.tuning run --directory "$HOME/rko-tuning-wide" --results "$HOME/rko-tuning-wide/original.jsonl" --algorithms SA --tuners racing --space-profile original --seed-offset 1000000
uv run --locked --group tuning python -m benchmarks.tuning run --directory "$HOME/rko-tuning-wide" --results "$HOME/rko-tuning-wide/expanded.jsonl" --algorithms SA --tuners racing --space-profile expanded --seed-offset 1000000
```

Do not compare normalized gaps across cohorts directly: calibration references differ. Compare
profiles within the new cohort using paired repetitions and instances. These exploratory
intervals describe this fixed comparison, not equivalence or a universal tuning ranking.

### Expanded-range results

Source: `2455be0` (protocol and tests committed before measurement). All **126 sessions** completed,
followed by **66 configuration re-scores** at 500,000 evaluations without retuning. The second
check uses the first ten new test instances and three fresh solver seeds (31000–31002). The
agent monitored both processes with blocking waits; neither run reported an error. Total
process-group memory peaked near 1.5 GB under a 5 GB cap.

The reference files retain settings, source identity, chosen configurations and per-instance scores:

- Original ranges: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-original-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-original-reference.jsonl).
- Expanded ranges: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-reference.jsonl).
- Longer-budget original: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-original-confirm-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-original-confirm-reference.jsonl).
- Longer-budget expanded: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-confirm-reference.jsonl`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-confirm-reference.jsonl).

At **50,000 evaluations**, mean normalized test gap, lower is better:

| Family | Packaged fixed default | Original-range racing | Expanded-range racing | Expanded minus original (95% interval) |
| --- | ---: | ---: | ---: | --- |
| Knapsack | 0.53329 | 0.12873 | 0.07207 | -0.05666 (-0.06432 to -0.04838) |
| Travelling salesperson | 0.56122 | 0.06635 | 0.05084 | -0.01551 (-0.02356 to -0.00783) |
| Rastrigin | 0.47462 | 0.00815 | 0.00470 | -0.00345 (-0.00390 to -0.00300) |

At **500,000 evaluations**, using the same configurations:

| Family | Packaged fixed default | Original-range racing | Expanded-range racing | Expanded minus original (95% interval) |
| --- | ---: | ---: | ---: | --- |
| Knapsack | 0.22481 | 0.01474 | -0.02600 | -0.04074 (-0.04794 to -0.03388) |
| Travelling salesperson | 0.25116 | 0.01710 | 0.01386 | -0.00324 (-0.01028 to +0.00431) |
| Rastrigin | 0.11630 | -0.00029 | -0.00035 | -0.00006 (-0.00008 to -0.00005) |

Widening the ranges helps on all three families at the tuning budget. At the longer budget,
Knapsack retains a clear gain, the travelling-salesperson comparison has no detected difference,
and Rastrigin's gain is very small. A negative gap beats the calibration reference, not a proven
optimum. All tuned comparisons remain specific to fixed-parameter simulated annealing, not the
library's default adaptive mode.

Both profiles use paired repetition seeds and test-instance columns. The difference intervals
resample those pairs together, not two independent collections of runs. The packaged-default
scores match exactly between profiles at both budgets. These 95% percentile intervals use 4,000
resamples with seed zero; they are exploratory, without multiple-comparison correction.

The bounds still matter: median selected `sa_max` is 4,872 on Knapsack and 4,658 on the
travelling-salesperson family, near the upper bound of 5,000. Median initial temperatures differ
widely across families (about 0.53, 96 and 0.042 respectively). Thus these results do not identify
a single generally suitable replacement default. The tested instances have now been inspected;
selecting a cross-family default needs a training-only selection rule and another untouched
confirmation set. No packaged parameters or production solver code changed.

To regenerate the primary paired differences from the committed references:

```bash
uv run --locked --group tuning python - <<'PY'
from pathlib import Path
from benchmarks.tuning.analysis import Analysis
old = Analysis(Path("https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-original-reference.jsonl"))
new = Analysis(Path("https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-reference.jsonl"))
for family in ("kp", "tsp", "rastrigin"):
    first = old.matrices("SA", family)["racing"]
    second = new.matrices("SA", family)["racing"]
    print(family, new.interval(second - first))
PY
```

### One cross-family fixed-preset validation

`benchmarks.tuning.preset` selects one configuration using **training data only**, then seals it
before generating a separate confirmation set. This evidence-only experiment does not change
packaged parameters and makes no claim about the library's configured adaptive mode.

The candidate pool contains all 30 trained simulated-annealing configurations from
`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tuning-wide-expanded-reference.jsonl`, without filtering on their historical test scores,
plus the packaged fixed default. Exact configurations are deduplicated. The selection score
averages sizes and budgets within each family, then gives all three families equal weight.
Candidates losing more than 0.02 normalized-gap units in any training cell are ineligible;
the fixed default remains an eligible fallback. Ties prefer the default, then a stable identifier.

Frozen design:

- Knapsack: 100 and 600 items; travelling salesperson: 30 and 100 cities; Rastrigin: 10 and 60 dimensions.
- Two budgets: 50,000 and 500,000 evaluations; Rust engine, one search worker, fixed parameters.
- Six training instances per context, two shared solver seeds per instance.
- Twelve untouched confirmation instances per context, five fresh shared solver seeds per instance.
- Base cohort offset 2,000,000, with separate offsets 10,000 apart for the six size/family contexts.
- Calibration uses the existing default-parameter reference and short-search anchor, not tuned results.

The predeclared confirmation gates both must pass:

1. The family-balanced candidate-minus-default difference has a one-sided 95% bootstrap upper
   bound below zero.
2. Every one of the twelve family/size/budget cells has an upper bound no larger than **0.02**
   normalized-gap units. These upper bounds use the Bonferroni-adjusted percentile
   `1 - 0.05 / 12`. This margin is not two percent of raw objective value.

The 20,000 bootstrap draws resample paired instances, sharing index draws across budgets within
each context. Percentile-bootstrap coverage and its multiplicity adjustment are approximate.
A failed gate is a negative result, not permission to relax the margin or reselect on test data.

```bash
uv run --locked --group tuning python -m benchmarks.tuning.preset select --directory "$HOME/rko-general-preset" --workers 3
uv run --locked --group tuning python -m benchmarks.tuning.preset confirm --directory "$HOME/rko-general-preset" --workers 3
uv run --locked --group tuning python -m benchmarks.tuning.preset report --directory "$HOME/rko-general-preset"
```

The work directory holds `protocol.json`, `train.jsonl`, a hash-bound `selection.json`,
`test.jsonl` and `summary.json`. Selection and scoring require the same frozen source revision;
read-only reporting verifies the recorded hashes without reselecting a configuration. Interrupted
scoring resumes completed cells, but changing the design, pool or source revision is rejected.

#### Cross-family preset results

Reference: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-reference.json`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-reference.json). The full protocol
was committed at `aa9f29e` before measurement. All 372 training cells completed; the candidate
was locked while zero confirmation instance files existed. Only then were 72 confirmation
instances generated, followed by 24 paired scoring cells. The reference contains all measurements,
calibration scales, instance hashes and the sealed selection; no packaged parameters changed.

Training selected candidate `2c10f3beab1c2e7b` from the fixed pool of 31 configurations:

| Fixed parameter | Packaged value | Locked candidate |
| --- | ---: | ---: |
| `sa_max` | 1000 | 1027 |
| `t0` | 1000000 | 340.3863933617792 |
| `alpha` | 0.99 | 0.8601360548373771 |
| `beta_min` | 0.01 | 0.0035204893377555175 |
| `beta_max` | 0.05 | 0.008242788398191462 |

Confirmation results below report normalized gaps, not percentages of objective value. The upper
bounds are the predeclared multiplicity-adjusted one-sided bounds. A cell passes if its upper
bound is at most +0.02; all twelve observed bounds were below zero.

| Family | Size | Evaluations | Fixed default | Candidate | Difference | Adjusted upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Knapsack | 100 | 50,000 | 0.49698 | 0.12533 | -0.37165 | -0.34740 |
| Knapsack | 100 | 500,000 | 0.14515 | 0.03662 | -0.10854 | -0.08999 |
| Knapsack | 600 | 50,000 | 0.57347 | 0.13368 | -0.43979 | -0.42148 |
| Knapsack | 600 | 500,000 | 0.31963 | -0.02354 | -0.34317 | -0.33293 |
| Travelling salesperson | 30 | 50,000 | 0.62919 | 0.04898 | -0.58021 | -0.53609 |
| Travelling salesperson | 30 | 500,000 | 0.26049 | 0.00847 | -0.25202 | -0.21784 |
| Travelling salesperson | 100 | 50,000 | 0.53202 | 0.05712 | -0.47490 | -0.45377 |
| Travelling salesperson | 100 | 500,000 | 0.26066 | -0.01095 | -0.27161 | -0.26093 |
| Rastrigin | 10 | 50,000 | 1.04121 | 0.04935 | -0.99186 | -0.92626 |
| Rastrigin | 10 | 500,000 | 0.37387 | 0.00011 | -0.37376 | -0.33131 |
| Rastrigin | 60 | 50,000 | 0.38230 | 0.06421 | -0.31809 | -0.29816 |
| Rastrigin | 60 | 500,000 | 0.09482 | 0.00037 | -0.09445 | -0.08938 |

**Both frozen gates passed.** The family-balanced mean candidate-minus-default difference was
-0.38500, with a one-sided 95% upper bound of -0.37809. No candidate was reselected, no regression
margin was relaxed and no test score fed back into training. Negative gaps beat the calibration
reference; values above one are also possible because the anchor is a short reference search,
not a bound on every algorithm's outcome.

This supports proposing the **exact tested fixed preset** separately; rounding or modifying it
would create another candidate requiring validation. It does not establish optimality or a
universal default: only three synthetic families, two sizes, two evaluation budgets and the Rust
engine were measured. Arbitrary objective rescaling, wall-clock budgets, Python/C++ quality and
adaptive-control behavior remain outside this evidence. Shared parameter-file changes require a
separate compatibility and cross-engine quality review; none is made here.

To recompute the selection and confirmation decision directly from the committed measurement:

```bash
uv run --locked --group tuning python - <<'PY'
import json
from pathlib import Path
from benchmarks.tuning.preset_analysis import PresetAnalysis, PresetDesign
data = json.loads(Path("https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-reference.json").read_text())
analysis = PresetAnalysis(PresetDesign(**data["protocol"]["design"]))
print(analysis.ranking(data["training"], set(data["protocol"]["candidates"]))[0])
print(analysis.confirmation(data["confirmation"], data["selection"]["candidate"]))
PY
```

#### Cross-engine validation protocol

`benchmarks.tuning.engine_confirmation` replays the **same locked configuration** and archived
fixed default on Python and C++, without another training or candidate-selection step. This is
an extension to unmeasured engines, not a new claim that the already inspected instance set is
untouched. Every one of the original 72 confirmation instances is included; no cohort or cell
is filtered using its Rust outcome. File hashes and archived calibration scales must match.

Before either engine is measured, the design is frozen as follows:

- Keep the original sizes, 50,000/500,000 search-evaluation budgets, five solver seeds per instance,
  exact candidate values, default configuration, family weights and 20,000 bootstrap draws.
- Apply the original overall-improvement and +0.02 cell-regression gates **separately per engine**.
  All engines must pass before proposing a shared fixed-default change; averaging away a losing
  engine or relaxing a gate is forbidden. Bounds retain the original per-engine interpretation.
- Run Python sequentially inside each spawned scoring worker. Use native compiled objectives on
  C++ and call the same compiled objective through identity-decoder callbacks on Python.
- Require each simulated-annealing search to exhaust its evaluation budget. These budgets count
  search work, excluding native pool initialization; C++ always performs that additional startup.
- Pair observations by instance. C++ also uses unseeded process-global `rand()` in the reference
  neighborhood operator, so a common `random_state` does not fully control its internal draws or
  guarantee bitwise reproduction. Report this limitation rather than silently reseeding internals.
- No parameter changes, candidate rounding or retuning follow a failed gate.

```bash
RKO_BUILD_CPP=1 UV_PYTHON=/usr/bin/python3.14 uv run --locked --group tuning python -m benchmarks.tuning.engine_confirmation run --directory "$HOME/rko-preset-engines" --engine python --workers 3
RKO_BUILD_CPP=1 UV_PYTHON=/usr/bin/python3.14 uv run --locked --group tuning python -m benchmarks.tuning.engine_confirmation run --directory "$HOME/rko-preset-engines" --engine cpp --workers 3
```

Each engine has separate `protocol.json`, `test.jsonl` and `summary.json` files. Replay and resume
require the frozen source and reference; read-only reporting verifies the stored scientific
inputs without selecting again. New instance and score files use canonical line endings so
reference hashes remain portable. No packaged solver parameter is changed by this workflow.

#### Cross-engine validation results

The protocol and runner were committed at **`1a544ca` before either engine was scored**.
Reference: [`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-engines-reference.json`](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-engines-reference.json).
All 24 scoring cells completed on Python, then all 24 on C++; the candidate, instance panel,
calibration scales, solver seeds and regression limits stayed unchanged. Every individual search
reached its declared evaluation limit; a truncated search would have failed the run.

Both newly measured engines passed both gates. Results are **candidate minus that engine's own
fixed default**, in normalized-gap units, with lower values better:

| Engine | Family-balanced difference | One-sided 95% upper bound | Cell gates passed | Largest adjusted cell upper bound |
| --- | ---: | ---: | ---: | ---: |
| Python | -0.38412 | -0.37510 | 12/12 | -0.08673 |
| C++ | -0.40026 | -0.39466 | 12/12 | -0.12111 |

All adjusted cell bounds were negative, not merely below the +0.02 allowed-regression limit:

| Family | Size | Evaluations | Python difference | Python adjusted upper | C++ difference | C++ adjusted upper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Knapsack | 100 | 50,000 | -0.33566 | -0.31009 | -0.41067 | -0.38929 |
| Knapsack | 100 | 500,000 | -0.11445 | -0.10489 | -0.13604 | -0.12111 |
| Knapsack | 600 | 50,000 | -0.42490 | -0.40533 | -0.52567 | -0.51092 |
| Knapsack | 600 | 500,000 | -0.32776 | -0.31681 | -0.41024 | -0.38733 |
| Travelling salesperson | 30 | 50,000 | -0.58851 | -0.53244 | -0.60285 | -0.57289 |
| Travelling salesperson | 30 | 500,000 | -0.25253 | -0.22054 | -0.23270 | -0.21041 |
| Travelling salesperson | 100 | 50,000 | -0.47250 | -0.45731 | -0.55914 | -0.54105 |
| Travelling salesperson | 100 | 500,000 | -0.28061 | -0.27048 | -0.34874 | -0.33531 |
| Rastrigin | 10 | 50,000 | -1.03688 | -0.93055 | -0.78997 | -0.72212 |
| Rastrigin | 10 | 500,000 | -0.37790 | -0.32593 | -0.25641 | -0.23140 |
| Rastrigin | 60 | 50,000 | -0.30752 | -0.29620 | -0.39486 | -0.37084 |
| Rastrigin | 60 | 500,000 | -0.09020 | -0.08673 | -0.13583 | -0.12783 |

These are within-engine configuration comparisons, **not a ranking of engines** or a speed claim.
Bounds resample instances after averaging the fixed five-run seed panel; they do not estimate
uncertainty over a newly sampled seed population. C++ retains its partly uncontrolled reference
randomness. Its additional pool initialization is outside the per-search budget, and no
cross-engine equality of total startup work is claimed.

Together with the original Rust confirmation, this clears the predeclared scientific conditions
for a separate proposal of the **exact tested fixed preset** on these three synthetic families.
It does not establish adaptive-mode quality, arbitrary objective-scale robustness, wall-clock
quality or a universal optimum. Before touching shared files, review whether fixed-parameter
settings also feed adaptive-control initialization or grids. **No packaged default changes here.**

To reproduce the two decisions from the committed measurement without running searches:

```bash
uv run --locked --group tuning python - <<'PY'
import json
from pathlib import Path
from benchmarks.tuning.preset_analysis import PresetAnalysis, PresetDesign
root = Path("benchmarks")
original = json.loads((root / "https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-reference.json").read_text())
data = json.loads((root / "https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/general-sa-preset-engines-reference.json").read_text())
analysis = PresetAnalysis(PresetDesign(**original["protocol"]["design"]))
for engine, records in data["measurements"].items():
    print(engine, analysis.confirmation(records, data["selection"]["candidate"]))
PY
```

## Priority decoder pilot (training-free, Knapsack only)

Sources: the [Q-RKO proposal](../docs/references.md#q-rko-proposal) (unpublished, machine-generated) for the
residual-priority and quantile decoders, and [Pisinger 2005](../docs/references.md#knapsack-instance-families)
for the instance families.

`benchmarks/engines/priority_decoder_study.py` asks whether an analytic item prior inside the
decoder helps the default portfolio, before any network is trained. The decoders live in
`examples/priority_decoders.py`: the plain sort decoder, a residual-priority decoder
(`(1 - score) + spread * (key - 0.5)`, where keys at 0.5 give the greedy value/weight solution) and
a quantile-codec decoder that draws each position with softmax probabilities of the score.

```bash
uv run --locked python -m benchmarks.engines.priority_decoder_study --output results/priority-decoder-e1.json
```

The study uses 24 test instances (three Pisinger families, 100 and 300 items, seeds 2000-2003,
exact optima from the NumPy DP oracle). The hyperparameters were chosen on validation seeds 1000
and then frozen. Budgets, seeds, portfolio and cost are identical across decoders.

Mean optimality gap in percent, lower is better
([reference](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/priority-decoder-e1-reference.json), one WSL2 machine, one run):

| Decoder | 2 s | 10 s | Wins/losses/ties vs sort (2 s, 10 s) |
|---|---:|---:|---|
| threshold (C++ reference rule) | 2.694 | 1.094 | 1/22/1, 0/24/0 |
| sort | 1.003 | 0.378 | reference |
| priority (spread 0.25) | 0.009 | 0.005 | 22/0/2, 21/0/3 |
| quantile (temperature 0.05) | 0.021 | 0.012 | 22/0/2, 21/0/3 |

The paired difference against sort has a 95 percent bootstrap interval of -1.58 to -0.56 at 2 s and
-0.50 to -0.25 at 10 s for the priority decoder. The greedy value/weight solution alone (keys at
0.5, no search) has a mean gap of 0.257, so search around the prior still improves on it.

Scope: the prior is hand-written for Knapsack (value/weight), so this is an example of a
caller-supplied, problem-specific decoder and not a general capability of the solver. Nothing in
`rko_solver` changes. The measured fact is narrow: when the user can encode a good prior in the
decoder, the portfolio gains from it, and `initial_keys` already lets a user warm-start from one.
A claim that the solver improves on arbitrary problems would need a problem-agnostic mechanism
measured on several unrelated problem families, which this study does not do.

Limits: only Knapsack with at most 300 items and three generated families, one machine, one run,
and the chosen spread sits at the edge of its grid. The remaining headroom on these families is
under 0.01 percent, so there is little left for a learned prior to gain here. The quantile decoder
costs one cumulative sum per position, which did not cost it wins at these sizes, but it was not
tested beyond 300 items.

### Control: seeding instead of a decoder

The priority decoder and the quantile decoder were compared only with the plain sort decoder, so the
gain could come from the decoder or merely from starting near the greedy solution. The control gives
the plain sort decoder the same prior through `initial_keys`: one key vector whose ascending order is
the greedy value/weight order. It reruns the same 24 instances, seeds and budgets
([reference](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/priority-seeding-control-reference.json)):

```bash
uv run --locked python -m benchmarks.engines.priority_decoder_study --candidates sort sort_seeded
```

| Variant (mean gap, percent) | 2 s | 10 s |
|---|---:|---:|
| sort, this run | 0.966 | 0.492 |
| sort + `initial_keys` (greedy order) | 0.003 | 0.0005 |
| priority decoder, earlier run | 0.009 | 0.005 |

Seeded sort beats sort on 22 of 24 instances at 2 s (paired 95 percent interval -1.47 to -0.53) and on
18 of 24 at 10 s (-0.75 to -0.27). Against the priority decoder the paired difference is not
distinguishable from zero at either budget (2 s: +0.006, interval -0.004 to +0.020; 10 s: +0.004,
interval -0.001 to +0.014). Rerunning plain sort moved its mean gap by -0.04 at 2 s and +0.11 at
10 s against the earlier run, with intervals that include zero, so differences below about 0.1 are
inside run-to-run noise.

Reading: on this study the prior is worth the same whether it enters through the decoder or through
one seed, so the decoders add nothing over `initial_keys`. What matters is a good starting solution,
and the open question for a general solver is where one comes from when nothing is known about the
problem.
This holds for Knapsack, where the greedy solution is nearly optimal. On a five-constraint packing family
the prior inside a residual decoder beats the same prior used as a seed; see
[learned item priorities](#learned-item-priorities-the-learned-priority-design-of-the-q-rko-proposal).

## Surrogate seeds across unrelated problems (negative result)

Sources: none; this is an [experiment without a source paper](../docs/references.md#experiments-without-a-source-paper).

`benchmarks/engines/surrogate_seed_study.py` asks whether starting keys built from a model fitted only
to `(keys, cost)` pairs, with no domain features, improve the default portfolio after charging probing
to the search allowance. It tests one candidate mechanism, not every possible learned decoder. The
priority-decoder control above motivates asking whether useful starting keys can be obtained without
hand-written domain features.

Five benchmark groups share one decoder/cost interface: Knapsack with a sort decoder, Knapsack with
the threshold decoder, the traveling salesman problem with a sort decoder, a shifted sphere and a
shifted Rastrigin function. The two Knapsack groups are decoder variants, not independent families. The
surrogate samples `4n` uniform keys, fits a ridge regression of cost rank on key (penalty chosen on a
held-out fifth) and offers three keys that move against the fitted gradient. A held-out correlation
below 0.2 means no signal and no seed is offered. Arms: plain, plain repeated (noise floor), the three
best sampled keys (to separate the surrogate from sampling) and the surrogate. Sampling and fitting
time is taken out of the search allowance, but this is not a strict end-to-end deadline: process
startup and seed evaluation are extra, and the 0.05-second search minimum can overrun the allowance.
The score is the gap
`(cost - best_known) / (median_random - best_known)`, where `best_known` is the lowest cost any arm
found on the instance.

Decision rule, fixed in the commit before the first result: promising only if the surrogate beats
plain on at least three of five families with a 95 percent bootstrap interval entirely below zero,
loses significantly on none, and also beats best-random on the families it wins.

```bash
uv run --locked python -m benchmarks.engines.surrogate_seed_study --output results/surrogate-seed-study.json
uv run --locked python -m benchmarks.engines.surrogate_seed_study --size 300 --instances 8 --output results/surrogate-seed-study-n300.json
```

| Run | Keys | Instances per family | Families won | Significant losses | Verdict |
|---|---:|---:|---|---|---|
| [confirmatory](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/surrogate-seed-study-n100-reference.json) | 100 | 12 | none | Knapsack threshold | not promising |
| [exploratory](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/surrogate-seed-study-n300-reference.json) | 300 | 8 | Knapsack sort, sphere | none | not promising (2 of 5) |

Confirmatory run, 2 s: plain RKO is already at a normalized gap of 0.000 to 0.025 on every family, so
there is almost nothing to improve and the test has little power. The surrogate is statistically tied
with plain on four families and loses on the Knapsack threshold decoder (+0.001, interval +0.000 to
+0.003).

The exploratory run used 300 keys because plain was measurably short of the optimum there in the
priority-decoder study. This choice was made after seeing the 100-key result, so it is exploratory and
not a second confirmation. Mean normalized gap, lower is better:

| Family | plain | plain repeat | best-random | surrogate | Held-out correlation | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| Knapsack, sort decoder | 0.028 | 0.053 | 0.035 | 0.001 | 0.76 | 0/8 |
| Knapsack, threshold decoder | 0.009 | 0.010 | 0.006 | 0.012 | 0.57 | 0/8 |
| TSP, sort decoder | 0.077 | 0.070 | 0.061 | 0.054 | 0.00 | 8/8 |
| Shifted sphere | 0.001 | 0.003 | 0.003 | 0.000 | 0.81 | 0/8 |
| Shifted Rastrigin | 0.047 | 0.046 | 0.036 | 0.045 | 0.15 | 6/8 |

Where the surrogate wins, its paired interval against plain is -0.043 to -0.011 on Knapsack sort and
-0.002 to -0.000 on the sphere, and it also beats best-random (-0.047 to -0.023 and -0.004 to -0.001),
so the gain is not just sampling.

What this supports and what it does not:

- In this run, the linear surrogate finds more predictive signal on Knapsack and the sphere:
  validation correlation is 0.57 to 0.81 there, about 0 on the traveling salesman problem with a sort
  decoder and 0.15 on Rastrigin, where it mostly falls back to plain. On those two families the ties
  say nothing about seeding itself, because no seeds were offered.
- Even where it finds structure, the gain is not uniform: Knapsack with the threshold decoder shows
  none and a small significant loss at 100 keys.
- The noise floor is large. Plain rerun against plain differs by +0.025 on Knapsack sort at 300 keys
  with an interval of +0.001 to +0.049, comparable to the size of the surrogate's gain, although the
  surrogate's mean gap (0.001) is far below both plain runs (0.028 and 0.053).
- Eight instances per family, one machine and one run per trial. Only a linear surrogate was tried, with
  fixed sample size, amplitudes and fallback threshold; a nonlinear or neural model might do better and
  this study does not say otherwise.

Conclusion for the linear candidate: it fails its acceptance rule, with a partial positive on two
benchmark groups. This does not establish that neural decoders cannot work. Model conversion and
decoder self-evolution remain separate mechanisms; these experiments neither replace nor invalidate
them.

### Nonlinear seed pilot: a small NumPy network

Sources: none; see [experiments without a source paper](../docs/references.md#experiments-without-a-source-paper).

The follow-up trains a one-hidden-layer neural network on sampled `(keys, cost)` pairs for each
instance. It is a neural cost predictor that proposes starting keys, not a learned replacement for
the user's decoder. No problem-specific features or pretrained weights enter the model. No public
solver code, runtime dependency or library feature changes.

Protocol commit: `73fda98`, before the full run. The model has 16 tanh hidden units, trains for
150 full-batch Adam epochs on 80 percent of 1,200 samples, and selects a checkpoint using the other
20 percent. Correlation below 0.2 produces no seeds. Otherwise, three best sampled keys take
30 projected gradient steps through the network. The rule remains three qualifying wins, no
significant loss, and better mean quality than best-random on the winning groups.

```bash
uv run --locked python -m benchmarks.engines.surrogate_seed_study --model mlp --size 300 --instances 12 --budget 2 --output results/surrogate-seed-study-mlp-n300.json
```

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/surrogate-seed-study-mlp-n300-reference.json): 240 trials, 12 instances
per group, 300 keys, nominal 2-second allowance, one machine. Scores below are normalized gaps, not
percent optimality gaps; lower is better. Intervals are unadjusted paired 95 percent bootstrap
intervals for network minus plain, resampling instances.

| Group | Plain | Network | Difference interval | No-seed fallbacks |
|---|---:|---:|---|---:|
| Knapsack, sort decoder | 0.0324 | 0.0142 | -0.0418 to +0.0051 | 0/12 |
| Knapsack, threshold decoder | 0.0191 | 0.0256 | -0.0140 to +0.0254 | 0/12 |
| Traveling salesman, sort decoder | 0.0411 | 0.2817 | +0.1301 to +0.3737 | 12/12 |
| Shifted sphere | 0.0139 | 0.1326 | +0.0443 to +0.2015 | 0/12 |
| Shifted Rastrigin | 0.0305 | 0.4859 | +0.3055 to +0.5945 | 9/12 |

The network has zero qualifying wins and three significant losses under the declared rule. Its
Knapsack-sort mean improves and beats best-random in this comparison, but the interval against plain
still crosses zero. For the traveling salesman group, every run offers zero seeds, so that loss
cannot be attributed to bad proposed seeds: probing consumes time without contributing a warm start.

Timing qualification matters. Mean end-to-end times in the full run were 3.215 seconds for plain and
3.278 for the network, including startup. The original full-run records did not separate sampling,
training and search time, so they do not establish which phase caused each loss. Later repeated
training checks were much slower than the initial 0.2–0.3-second preflight; that initial timing is
not a reliable overhead estimate.

A separately labeled [timing diagnostic](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/surrogate-seed-study-mlp-timing-reference.json)
adds phase timing fields without changing the model or rule. On the first instance of each group,
sampling plus training and seed generation took 1.05–2.80 seconds, leaving 0.05–0.95 seconds of search.
Three of the five probes exhausted the nominal 2-second allowance; the existing 0.05-second minimum
then overruns it. This diagnostic is not a replacement full study or a new acceptance result. It
shows that this fixed training procedure cannot reliably fit the proposed short budget on this host.

Limits: one small network, one architecture and seed-generation strategy, one machine, one run per
trial, and twelve instances per group. Instance seeds 3000–3011 reuse the earlier study workload;
the first seed was also used for timing preflight. These are not an untouched new test set. The
checkpoint-selection subset also supplies the correlation threshold, so its score is not an
independent estimate after model selection. No deeper network, long-budget training, learned
constructive decoder or direct comparison with model conversion or decoder self-evolution was tested.

Decision: do not promote this implementation to a general solver feature on the present evidence.
That is a result about this short-budget neural seeding procedure, not proof that deep-learning
decoders are impossible. The experiment still requires an existing decoder and therefore does not
solve automatic decoder construction.

### Learned key distributions composed with the user's decoder

Sources: no source paper for the design; the [denoising autoencoder](../docs/references.md#denoising-autoencoder)
is the one published component, and
[related neural combinatorial optimization](../docs/references.md#neural-combinatorial-optimization) is listed.

The previous pilot used a network to predict costs. This one tests a different mechanism, closer to a
neural decoder: learn a distribution of good keys from an archive of evaluated solutions and compose it
with the caller's unchanged decoder, with no problem features. `neural_key_adapter.py` fits a denoising
autoencoder whose small hidden layer is a bottleneck; `coupled_key_distribution.py` fits a
full-dimensional conditional shift that keeps every search direction and has an inverse. Both retain a
protected uniform route, so any original key vector stays reachable, and both fall back to an
independent-coordinate distribution when training is skipped or fails its validation. They are benchmark
prototypes, not part of the installed package.

`neural_adapter_study.py` collects a bounded archive with a warm-up search and compares four arms at an
equal charged total: plain RKO, the same warm start without a model (`seeded`), a non-neural
independent-coordinate logit distribution (`marginal`) and the network (`neural`). Warm-up time is
charged to every adapted arm. Screening rule, fixed before the first run: the network must beat plain on
at least three of five groups with an unadjusted paired 95 percent bootstrap interval below zero, lose
significantly on none, beat the seeded arm on those groups, and beat the marginal control significantly on
at least one. Six development screens, four instances per group, were run; each had its protocol committed
before it ran, and confirmation seeds 4000 and above were never used.

| Screen | Setup | Wins | Significant losses | Valid? |
|---|---|---|---|---|
| [1](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-1-reference.json) | bottleneck network, served per evaluation, 2 s, 300 keys | 0 | 4 | archive and seed defects below |
| [2](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-2-reference.json) | full-dimensional coupling, same setup | 0 | 4 | same defects |
| [3](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-3-reference.json) | coupling proposes keys checked once, original decoder serves | 0 | 2 | same defects |
| [4](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-4-reference.json) | as 3 with 60 s preparation (your allowance), 300 keys | 0 | 1 | archive defect collapsed the archives; no headroom |
| [5](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-5-reference.json) | as 4 at 1,000 keys, archive fixed | 0 | 0 | uninformative: warm-up shared the plain arm's seed |
| [6](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/neural-adapter-screen-6-reference.json) | as 5 at 3,000 keys, independent warm-up seed | 0 | 1 | has headroom; see below |

Two harness defects were found along the way and fixed with tests that failed first. The archive recorder
re-admitted a stalled incumbent on every evaluation, so a long warm-up left copies of one vector (one
distinct row on the sphere); screens 1 to 4 ran before that fix, and it mattered most in screen 4. The
warm-up search used the same algorithm and seed as the plain arm, so at 60 s every adapted arm replayed
plain's own trajectory; screens 1 to 5 ran before that fix and screen 5 tied by construction. A pilot on
throwaway seeds showed plain RKO still varied between seeds at 3,000 keys (62 s runs differed by 0.02 to
0.10 of the random-to-best scale) but was saturated on three groups at 1,000 keys, hence screen 6.

Screen 6 mean normalized gaps (lower is better), 62 s charged to every arm:

| Group | plain | seeded | marginal | neural |
|---|---:|---:|---:|---:|
| Knapsack, sort decoder | 0.0000 | 0.0762 | 0.0762 | 0.0784 |
| Knapsack, threshold decoder | 0.0060 | 0.0112 | 0.0112 | 0.0112 |
| Traveling salesman, sort decoder | 0.0227 | 0.0038 | 0.0038 | 0.0038 |
| Shifted sphere | 0.0035 | 0.0160 | 0.0160 | 0.0160 |
| Shifted Rastrigin | 0.0031 | 0.0041 | 0.0041 | 0.0041 |

The network never beat the warm start or the non-neural control. On four groups its final cost equalled
both on every instance (paired differences exactly zero), and on Knapsack with the sort decoder it was
slightly worse (+0.0022, one loss of four). Its proposals did not improve on the incumbent of a 60 s
warm-up. The seeded arm also lost to plain on Knapsack with the sort decoder (0.0762 against 0.0000, zero
wins in four), which the warm-up running through a recording wrapper may partly explain; this was not
isolated. At 3,000 keys the network's own preparation (training plus checking 32 proposals) took about
1.9 s, so its final search received about 0.09 s against 1.98 s for the seeded arm. That cost is charged,
as the rule requires, but it means the final search could not act on the proposals.

Limits: four instances per group, one machine and one run per trial; six screens were adapted in
sequence on development seeds, so none is a confirmation; one warm-up algorithm and one archive source (a
single simulated-annealing trajectory, which is narrow); two small architectures, fixed hyperparameters,
no hosted accelerator and no pretrained weights; the two Knapsack groups are decoder variants of one
problem. This does not test a model that builds solutions step by step or learns from several searches.

Decision: the screening rule was not met in any of six screens and the last screen, which had headroom
and independent seeds, showed no gain over the non-neural controls. Do not promote either generator to a
solver feature on this evidence. This result concerns learned key distributions fitted to one search
trajectory; it does not show that a differently built neural decoder cannot help.

### Learned item priorities (the learned-priority design of the Q-RKO proposal)

Sources: the [Q-RKO proposal](../docs/references.md#q-rko-proposal);
[REINFORCE and the leave-one-out baseline](../docs/references.md#reinforce-and-the-leave-one-out-baseline);
[ranking model and order sampling](../docs/references.md#ranking-model-and-order-sampling);
[Adam](../docs/references.md#adam-optimizer).

The earlier pilots tested mechanisms of my own. This one tests the design the Q-RKO proposal gives for a
learned decoder prior: a small per-family network scores each item from instance features, a
residual-priority decoder adds the scores to the keys, and the network is trained offline with REINFORCE
and a leave-one-out baseline. The proposal is a machine-generated method proposal that reports no trained
model, not a peer-reviewed result; see the [reference index](../docs/references.md#unpublished-proposals).

`packing_problems.py` holds two families that share one decoder: Knapsack with one strongly correlated
constraint, where the hand-written ratio rule is nearly optimal, and a five-constraint packing family
(weights uniform on 0 to 1000, tightness 0.25, profits tied to the weights) where no single ratio rule is
obvious. `priority_scorer.py` holds the scorer (one hidden layer of 16 tanh units over relative profit,
profit rank and relative weights), the Plackett-Luce sampler, its exact gradient and the trainer; the
gradient is checked against finite differences and the sampler against exact order probabilities.
`learned_priority_study.py` trains one scorer per family on 1,000 generated instances (seeds 100000 to
100999), chooses each residual spread on validation seeds 6000 to 6005, and runs five arms on test seeds
7000 to 7011 at 250 items with the default portfolio and one wall allowance per instance, with each
arm's score computation charged to it: plain sort decoder, hand prior as a seed, learned prior as a seed,
hand prior in a residual decoder and learned prior in a residual decoder.

```bash
uv run --locked python -m benchmarks.engines.learned_priority_study --seed 0 --output results/learned-priority-study.json
```

Decision rule, committed in `f412135` before the run: advance only if, on the five-constraint family at
both budgets, the learned prior beats the hand prior with the same mechanism (seeded and residual) and
beats plain, each with a paired 95 percent bootstrap interval below zero, and on plain Knapsack no
learned-minus-hand interval lies above zero.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/learned-priority-study-reference.json), 12 test instances per family,
one machine, one run. Mean percentage gap below the best profit any arm found (lower is better):

| Family and budget | plain | hand seed | learned seed | hand residual | learned residual |
|---|---:|---:|---:|---:|---:|
| Five constraints, 2 s | 11.76 | 1.16 | 1.11 | 0.24 | 0.18 |
| Five constraints, 10 s | 5.13 | 0.63 | 0.71 | 0.04 | 0.08 |
| Knapsack, 2 s | 2.01 | 0.03 | 0.05 | 0.01 | 0.01 |
| Knapsack, 10 s | 0.90 | 0.00 | 0.00 | 0.01 | 0.01 |

The rule was not met. Learned minus hand has a paired difference of -0.06 to +0.07 percentage points on
the five-constraint family and every interval includes zero; on Knapsack the differences are 0.00 to
0.02 with intervals around zero. Training took 47 s (Knapsack) and 39 s (five constraints) of CPU, and a
scorer's own greedy order reached 0.997 of the hand rule's profit on the five-constraint validation
seeds, so the learned prior matches the hand-written one and does not beat it. Scoring an instance costs about 0.2 ms.

Both priors are far better than plain RKO (11.76 percent to 0.18 percent at 2 s on the five-constraint
family), and the learned scorer got there without any hand-written rule.

A comparison made after the verdict, so not part of the rule: on the five-constraint family the residual
decoder beats seeding with the same prior in all 12 instances at both budgets (hand prior 0.24 against
1.16 at 2 s and 0.04 against 0.63 at 10 s; learned prior 0.18 against 1.11 and 0.08 against 0.71, paired
intervals below zero). On Knapsack residual and seeded are tied. This corrects the scope of the earlier
control: decoders add nothing over `initial_keys` only where the greedy solution is already close to
optimal. A follow-up with a stronger prior, a stronger seeding control and a rule fixed beforehand is in
[decoder form against fair seeding controls](#decoder-form-against-fair-seeding-controls).

Limits: 12 test instances per family; two packing families with a greedy-fill decoder, so this says
nothing about routing or scheduling; the hand prior for the five-constraint family is one standard rule
and no stronger hand-written rule was tried; all four residual spreads sit at the lowest grid value
(0.25), so tuning is not settled; the training reward divides profit by the hand-prior fill profit, a
per-instance scale that does not enter the gradient direction within an instance; the best-known profit
is the best any arm found, not a proven optimum; one machine, one run; training on a laptop processor, no
hosted accelerator, no PyTorch comparison.

Decision: do not build a library API for learned priorities from this evidence. A learned scorer can
replace a hand-written prior with no loss on these families, which is useful where nobody knows a good
rule, but it needs per-item features, an instance generator and about a minute of training per family, and
it did not exceed the hand rule. The finding to act on is the decoder form: a prior inside the decoder
beat seeding by a wide margin on the harder family.

### Decoder form against fair seeding controls

The learned-priority study found, after its verdict, that a prior inside the residual decoder beat the
same prior used as one `initial_keys` seed in 12 of 12 instances. That comparison was weak in three ways:
the seed was a single key vector, the best spread sat at the lower edge of its grid, and it covered one
family with one hand rule. This study strengthens each and fixes its rule before running.

Sources: no source paper for the design. The residual-priority decoder is the Q-RKO proposal's
(unpublished and machine-generated). The benchmark problem is the multidimensional knapsack, studied by
Chu and Beasley, "A Genetic Algorithm for the Multidimensional Knapsack Problem", *Journal of Heuristics*
4(1), 63-86, 1998 ([DOI](https://doi.org/10.1023/a:1009642405419)); the instance generators here are this
repository's own and the dual pseudo-utility below is implemented from its definition, not taken from that
paper's text.

`packing_problems.py` gains a ten-constraint family (tightness 0.5, profits independent of the weights)
next to the five-constraint one, and a dual prior: the multipliers of the linear relaxation's Lagrangian
dual, found by 300 projected subgradient steps (about 8 ms at 250 items), give each item the score profit
over the multiplier-weighted scaled weight. The same multipliers give a valid upper bound, so every result
is also reported as a gap to that bound. `decoder_form_study.py` runs eight arms per instance at one
charged allowance: plain RKO; the ratio prior and the dual prior each seeded with one key vector (`seed1`),
seeded with 32 perturbed orders (`seed32`, noise 0.25 on the log scores) and placed in a residual decoder
(`resid`); and a rerun of the dual residual arm with another solver seed, which measures run-to-run noise.
Each residual spread is chosen on validation seeds 6500 to 6505 from {0.05, 0.1, 0.25, 0.5, 1, 2} at the 2 s
budget. Test seeds are 8000 to 8011 per family, not the seeds of the earlier study.

```bash
uv run --locked python -m benchmarks.engines.decoder_form_study --output results/decoder-form-study.json
```

Rule, committed in `4829290` before the run: advance only if, for the dual prior on both families at both
budgets, the residual decoder beats 32-order seeding and beats plain RKO, each with a paired 95 percent
bootstrap interval entirely below zero. The ratio prior and the noise floor are reported, not decisive.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/decoder-form-study-reference.json), 12 test instances per family, 250
items, default portfolio, one machine, one run, 384 trials with every decoded profit re-verified. Mean
percentage gap below the best profit any arm found (lower is better):

| Family, budget | plain | ratio seed1 | ratio seed32 | ratio resid | dual seed1 | dual seed32 | dual resid | dual resid rerun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Five constraints, 2 s | 11.85 | 1.56 | 1.32 | 0.34 | 0.65 | 0.55 | 0.11 | 0.10 |
| Five constraints, 10 s | 6.26 | 0.74 | 0.91 | 0.19 | 0.41 | 0.27 | 0.06 | 0.02 |
| Ten constraints, 2 s | 14.74 | 0.66 | 0.41 | 0.22 | 0.62 | 0.41 | 0.15 | 0.11 |
| Ten constraints, 10 s | 5.22 | 0.22 | 0.20 | 0.11 | 0.28 | 0.23 | 0.10 | 0.07 |

The rule is met. Dual residual minus dual 32-order seeding, paired difference in percentage points with its
95 percent interval and wins/losses/ties of the residual arm:

| Family, budget | Difference | Interval | W/L/T |
|---|---:|---|---|
| Five constraints, 2 s | -0.44 | -0.65 to -0.24 | 11/0/1 |
| Five constraints, 10 s | -0.22 | -0.29 to -0.15 | 12/0/0 |
| Ten constraints, 2 s | -0.26 | -0.41 to -0.15 | 11/1/0 |
| Ten constraints, 10 s | -0.13 | -0.20 to -0.07 | 11/1/0 |

Against plain RKO the dual residual arm is 5.1 to 14.6 points better in every cell, in 12 of 12 instances.
In profit terms the residual decoder is 0.13 to 0.44 percent above 32-order seeding and 5 to 17 percent
above plain RKO. The ratio prior shows the same ordering; its smallest margin over 32-order seeding is
-0.09 points on the ten-constraint family at 10 s (interval -0.17 to -0.006, 8 wins and 4 losses). Chosen
spreads are 0.1 for the dual prior on both families and 0.25 and 0.1 for the ratio prior, so none sits at
the grid's lower edge. The rerun differs from the residual arm by 0.03 points on average, with intervals
that include zero in three of four cells, so differences below about 0.05 points are inside run-to-run
noise.

Limits: 12 test instances per family; two packing families whose decoder fills items greedily in priority
order, so this says nothing about problems where the order is not the solution, such as routing or
scheduling; both priors are hand-built, and the dual prior needs the relaxation's multipliers; the seeding
control was strengthened but not tuned (32 orders at one noise level), so a better seeding variant could
close part of the gap; the dual bound is an upper bound and not the optimum, and on the ten-constraint
family every informed arm sits 2.1 to 2.6 percent below it, so the bound cannot separate them there and the
remaining distance may be the relaxation's own integrality gap, which was not measured; wall time per solve
includes about one second of process startup, equal for every arm; one machine, one run; seeds 8000 to
8011 were fresh for this study but its design followed the earlier one, so it is not a confirmation.

Decision: under fair controls a prior inside the residual decoder beats the same prior seeded through
`initial_keys`, by a small but consistent margin, and both beat plain RKO by a wide one. This supports
building an opt-in helper that turns a user-supplied per-item priority into the residual decoder: its form
does not depend on the problem, because the user supplies the scores. It does not yet justify one, because
only greedy-fill packing was tested. The test on a different decoder class, a sort decoder for the
traveling salesman problem, is in [decoder form on the traveling-salesman problem](#decoder-form-on-the-traveling-salesman-problem); it did not confirm the result.

### Decoder form on the traveling-salesman problem

The packing result held for a decoder that fills items greedily in priority order. This study asks
whether it holds for a permutation sort decoder, where the prior is a whole tour. It reuses the arms,
the paired statistics and the decision rule of the packing study, through the shared `FormStudy` base.

Sources: no source paper for the design; the residual-priority decoder is the Q-RKO proposal's
(unpublished and machine-generated). The 1-tree lower bound follows the idea of Held and Karp, "The
Traveling-Salesman Problem and Minimum Spanning Trees", *Operations Research* 18(6), 1138-1162, 1970
([DOI](https://doi.org/10.1287/opre.18.6.1138)), and the 2-opt move is the edge exchange of Croes, "A
Method for Solving Traveling-Salesman Problems", *Operations Research* 6(6), 791-812, 1958
([DOI](https://doi.org/10.1287/opre.6.6.791)); the text of neither was opened, and the implementations
here are this repository's own (see [the reference index](../docs/references.md)).

`tsp_problems.py` generates uniform and clustered Euclidean instances (six Gaussian clusters), builds a
nearest-neighbour tour and a 2-opt tour from it, and computes the 1-tree bound (300 projected subgradient
steps). `TspDecoder` sorts cities by the rank-normalized position in the prior tour plus a spread times
the centered key. `tsp_decoder_form_study.py` runs the eight arms of the packing study with the tours as
priors: plain RKO; each tour seeded as one key vector (`seed1`) and as 32 perturbed orders (`seed32`);
each tour inside the residual decoder (`resid`); and a rerun of the 2-opt residual arm. Unlike the packing
study, the seeding noise is tuned as well as the residual spread, each on validation seeds 6500 to 6503
at the 2 s budget by tour length over the bound, so the seeding control is tuned as much as the decoder.
Test seeds are 8000 to 8011 per family, 100 cities, budgets 2 s and 10 s.

```bash
uv run --locked python -m benchmarks.engines.tsp_decoder_form_study --output results/tsp-decoder-form-study.json
```

Design choices made before the study, after two throwaway smoke runs on seeds from 9000 that are not in
the results: at 250 cities the key-space search could not improve a 2-opt tour in the allowance, and the
packing spread grid (0.05 and up) decoded random keys to near-random tours. The study therefore uses 100
cities and positional grids of 0.01 to 0.5 for the spread and 0.005 to 0.3 for the seeding noise.

Rule, committed in `2d10f8b` before the run (the commit was `60c1e58` before the branch was rebased onto
the merged reference index; the content is the same): advance only if, for both priors, both families and both
budgets, the residual decoder beats 32-order seeding and beats plain RKO, each with a paired 95 percent
bootstrap interval entirely below zero; the 2-opt prior alone is a partial result and does not advance.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tsp-decoder-form-study-reference.json), 12 test instances per family,
384 trials with every decoded tour length re-verified. Mean percentage gap above the shortest tour any
arm found (lower is better):

| Family, budget | plain | NN seed1 | NN seed32 | NN resid | 2-opt seed1 | 2-opt seed32 | 2-opt resid | 2-opt resid rerun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform, 2 s | 76.25 | 8.78 | 9.44 | 14.70 | 0.19 | 0.15 | 0.46 | 0.44 |
| Uniform, 10 s | 41.34 | 6.14 | 6.62 | 12.88 | 0.05 | 0.09 | 0.43 | 0.43 |
| Clustered, 2 s | 95.28 | 10.03 | 10.33 | 14.48 | 0.35 | 0.25 | 0.89 | 0.89 |
| Clustered, 10 s | 58.21 | 5.85 | 5.73 | 14.15 | 0.00 | 0.06 | 0.89 | 0.89 |

The rule is not met, and the direction is the opposite of the packing result. 2-opt residual minus 2-opt
32-order seeding, paired difference in percentage points with its 95 percent interval and wins/losses/ties
of the residual arm (positive means the residual arm is worse):

| Family, budget | Difference | Interval | W/L/T |
|---|---:|---|---|
| Uniform, 2 s | +0.32 | +0.07 to +0.67 | 1/7/4 |
| Uniform, 10 s | +0.34 | +0.09 to +0.69 | 0/7/5 |
| Clustered, 2 s | +0.65 | +0.39 to +0.93 | 0/11/1 |
| Clustered, 10 s | +0.84 | +0.52 to +1.19 | 0/12/0 |

With the nearest-neighbour prior seeding wins by 4.2 to 8.4 points, and the residual arm beats 32-order seeding
in 2 of 48 instance and budget pairs. Against plain RKO both residual arms are far better (28 to 94 points,
12 of 12 instances in every cell), and so is seeding. The residual arm with the 2-opt prior returns
almost exactly the prior tour: on the clustered family at 10 s it is 0.89 percent above the best tour
found, which is the same amount by which the unchanged 2-opt tour trails the one-vector seeded result
on average, so the search added almost nothing to the prior. The
rerun gives the identical length on all 12 instances in three of the four cells and on 6 of 12 in the
fourth, so the decoder is nearly deterministic at the chosen spreads, and the noise floor is 0.005
points. Every 2-opt arm ends 4.7 to 7.5 percent above the lower bound, so the bound does not separate
them.

Limits: 12 test instances per family and 100 cities; two Euclidean families; two hand-built priors; one
decoder class, a plain sort of positions, with no local search inside the decoder; three tuned values sit
at the edge of their grid (the clustered 2-opt spread, 0.01, is the smallest, and the 2-opt seeding noise,
0.3, is the largest for both families). A smaller spread can only approach the prior tour itself, which
is already worse than the seeded result, so that edge does not threaten the verdict; a larger seeding
noise may favor seeding further. The 2-opt prior leaves little headroom (0.3 to 0.9 percent), so a
weaker, cheaper prior is the better test of the form and there the residual lost by more. Why the
residual form loses here is not tested: a plausible reading is that a small spread only lets neighboring
cities swap positions, a much smaller neighborhood than the one seeded search reaches through the
portfolio's operators, but this is an inference. Wall time per solve includes about one second of process
startup, equal for every arm; one machine, one run; the design followed the packing study and two smoke
runs, so this is a development study and not a confirmation.

Decision: the decoder-form advantage does not carry over from greedy-fill packing to a permutation sort
decoder; there, seeding the same prior through `initial_keys` is better, by 0.3 to 0.8 points for a good
tour and 4 to 8 points for a rough one. This does not support an opt-in residual-decoder helper in the
library. `initial_keys` remains the general way to use a prior, and the residual form is supported only
for greedy-fill packing, a single decoder class.

### Sequential quantile-codec decoder on the traveling-salesman problem

The residual decoder is one forward pass of the prior per instance, then a classical sort. The
Q-RKO proposal also describes a fully sequential codec: one inverse-CDF draw per city per
candidate, the mechanism `examples/priority_decoders.py` already implements for Knapsack as
`QuantileDecoder`. This asks whether that sequential form beats 32-order seeding and plain RKO for
the same prior tours on TSP, reusing the instances, priors and lower bound of the decoder-form
study above rather than its residual decoder, since the quantile decoder has no spread to tune.

Sources: no source paper for the design; the sequential quantile codec is the Q-RKO proposal's
(unpublished and machine-generated); see [the reference index](../docs/references.md).

`TspQuantileDecoder` (`tsp_problems.py`) scores cities by their rank-normalized position in the
prior tour and draws the visiting order through `QuantileCodec.order`, the same inverse-CDF draw
the Knapsack decoder uses. Six arms per instance: plain RKO; each prior seeded with 32 perturbed
orders (`seed32`, as in the decoder-form study); each prior through the quantile decoder
(`quantile`); and a rerun of the 2-opt quantile arm for noise. The temperature is chosen on
validation instances at the shorter budget by tour length over the lower bound.

```bash
uv run --locked python -m benchmarks.engines.tsp_quantile_study --output results/tsp-quantile-study.json
```

Design fixed before the study, after a smoke check on validation seeds: `QuantileCodec`'s softmax,
`exp((scores - scores.max()) / temperature)`, underflows every weight but the maximum below about
temperature 0.0013 in float64, which degenerates the draw into a non-permutation. The grid starts
at 0.003, and the chosen temperature sits at that floor on every family and prior; this is
disclosed rather than hidden by choosing a grid that avoids the floor.

Rule, committed in `944f78d` before the run: advance only if, for both priors, both families and
both budgets, the quantile decoder beats 32-order seeding and beats plain RKO, each with a paired
95 percent bootstrap interval entirely below zero; the 2-opt prior alone is a partial result and
does not advance.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tsp-quantile-study-reference.json), 12 test instances per
family, 288 trials with every decoded tour length re-verified. Mean percentage gap above the
shortest tour any arm found (lower is better):

| Family, budget | plain | NN seed32 | NN quantile | 2-opt seed32 | 2-opt quantile | 2-opt quantile rerun |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, 2 s | 85.66 | 10.64 | 17.33 | 0.21 | 0.46 | 0.47 |
| Uniform, 10 s | 49.21 | 6.52 | 15.35 | 0.00 | 0.43 | 0.47 |
| Clustered, 2 s | 103.29 | 10.46 | 17.23 | 0.22 | 0.84 | 0.82 |
| Clustered, 10 s | 62.73 | 6.23 | 16.73 | 0.00 | 0.81 | 0.81 |

The rule is not met. 2-opt quantile minus 2-opt 32-order seeding, paired difference in percentage
points with its 95 percent interval and wins/losses/ties of the quantile arm (positive means the
quantile arm is worse):

| Family, budget | Difference | Interval | W/L/T |
|---|---:|---|---|
| Uniform, 2 s | +0.25 | +0.08 to +0.47 | 0/9/3 |
| Uniform, 10 s | +0.44 | +0.15 to +0.80 | 0/8/4 |
| Clustered, 2 s | +0.63 | +0.41 to +0.86 | 0/12/0 |
| Clustered, 10 s | +0.81 | +0.51 to +1.11 | 0/12/0 |

With the nearest-neighbour prior seeding wins by 6.7 to 10.5 points. Against plain RKO both arms
are far better than no prior (34 to 102 points, 12 of 12 instances in every cell), and so is
seeding. The rerun agrees with the quantile arm in 11 of 12 comparisons in three cells and in all
12 in the fourth, so the noise floor is small (0.016 points), and the differences above are not
noise. The 2-opt quantile arm sits 5.1 to 7.5 percent above the lower bound, close to where the
decoder-form study's 2-opt residual arm sat (4.7 to 7.5), so the sequential codec reaches about the
same absolute quality as the residual decoder while losing to seeding by a similar margin.

Limits: 12 test instances per family and 100 cities, the decoder-form study's sizes; two Euclidean
families; two hand-built priors; the softmax temperature sits at the smallest value the codec can
represent without underflowing, so a continuous mechanism without that floor might do better, but
this was not tested; one machine, one run; the design reused the decoder-form study's instances and
bound rather than being chosen independently, so this is a development study and not a
confirmation.

Decision: the sequential quantile-codec form does not beat seeding either, matching the residual
decoder's result on TSP. Between the two decoder forms tested here, seeding through `initial_keys`
is the better mechanism for a prior tour on this problem; neither decoder form is justified as a
library helper from TSP evidence. The quantile codec itself remains supported as a
Knapsack-specific example, unchanged by this study.

### A trained scorer against the 2-opt prior, CPU only

The two decoder-form studies above compared mechanisms with the prior tour fixed. This asks a
different question: does training a per-city scorer with REINFORCE, the same architecture already
used for packing, do better than the hand-written 2-opt heuristic it is trained against? Training
runs entirely on CPU, no GPU, as capacity probes below show diminishing returns well inside what a
few minutes of CPU time can reach.

Sources: no source paper for the design. REINFORCE and the leave-one-out baseline follow
[REINFORCE and the leave-one-out baseline](../docs/references.md#reinforce-and-the-leave-one-out-baseline);
the scorer architecture is the same one already used for packing. 2-opt is the heuristic of
[Croes 1958](../docs/references.md#traveling-salesman-instances-tours-and-bound).

`TspFamily.features` (`tsp_problems.py`) returns five instance-only per-city columns: coordinates
centered on the centroid, rank-normalized distance to the centroid and to the nearest other city,
and the polar angle around the centroid. A one-hidden-layer tanh scorer (`PriorityScorer`, 32
hidden units) is trained per family with `ReinforceTrainer`, 3000 updates, batch 16, 32 sampled
orders per instance, all on training seeds disjoint from validation and test. The training reward
is the 2-opt tour's length divided by the sampled order's length, so the 2-opt prior scores exactly
1 as its own reference.

Five arms per instance reuse the decoder-form study's strongest mechanisms for the 2-opt prior:
plain RKO; the learned score as a sort order seeded with 32 perturbed orders (`learned_seed32`);
the learned score inside the residual decoder (`learned_resid`); and the 2-opt prior through the
same two mechanisms (`twoopt_seed32`, `twoopt_resid`), both already shown in the decoder-form study
to beat plain RKO by a wide margin. The residual spread for both `_resid` arms is chosen on
validation instances the same way as in the decoder-form study.

```bash
uv run --locked python -m benchmarks.engines.tsp_learned_study --output results/tsp-learned-study.json
```

Design fixed before the study, from capacity probes run on training seeds before any test or
validation instance was touched (not committed as code, but disclosed here): without the polar
angle feature the trained mean validation reward plateaued near 0.39-0.47 after up to 8000 steps;
adding it raised the plateau to about 0.60-0.64, so the angle feature is kept. Doubling the hidden
width from 16 to 64 at fixed steps changed the reward by at most 0.004, so width was fixed at 32.
Training reward kept rising from 500 to 4000 steps but with falling marginal gain per additional
100 steps past about 2000; the study uses 3000 as a middle point, not a search for the best
possible scorer. None of these probes used a validation or test seed.

Rule, committed in `698432b` before the run: advance only if, on both families and both budgets,
the learned score beats the 2-opt prior with the same mechanism (seeded and residual), each with a
paired 95 percent bootstrap interval entirely below zero.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/tsp-learned-study-reference.json), 12 test instances per
family, 240 trials with every decoded tour length re-verified. Training took 117 and 124 seconds
per family (CPU only); mean validation reward after training was 0.573 (uniform) and 0.576
(clustered), against 0.21 and 0.18 before training. Mean percentage gap above the shortest tour any
arm found (lower is better):

| Family, budget | plain | learned seed32 | learned resid | 2-opt seed32 | 2-opt resid |
|---|---:|---:|---:|---:|---:|
| Uniform, 2 s | 78.73 | 17.12 | 12.21 | 0.28 | 0.67 |
| Uniform, 10 s | 44.27 | 7.10 | 9.01 | 0.12 | 0.67 |
| Clustered, 2 s | 95.87 | 27.24 | 18.27 | 0.56 | 0.98 |
| Clustered, 10 s | 60.47 | 10.14 | 9.36 | 0.00 | 0.87 |

The rule is not met, by a wide margin in both directions. Learned minus 2-opt, paired difference in
percentage points with its 95 percent interval and wins/losses/ties of the learned arm:

| Family, budget | Seeded (learned vs 2-opt) | Residual (learned vs 2-opt) |
|---|---|---|
| Uniform, 2 s | +16.84 [+13.00, +20.42], 0/12/0 | +11.54 [+8.10, +15.12], 0/12/0 |
| Uniform, 10 s | +6.98 [+4.10, +9.91], 1/11/0 | +8.34 [+5.37, +11.34], 0/12/0 |
| Clustered, 2 s | +26.69 [+22.19, +31.59], 0/12/0 | +17.29 [+13.36, +21.40], 0/12/0 |
| Clustered, 10 s | +10.14 [+7.43, +13.34], 0/12/0 | +8.49 [+6.53, +10.57], 0/12/0 |

The learned arm never beats the 2-opt baseline: 0 wins in 47 of 48 instance-and-budget comparisons,
1 in the remaining one. Both learned arms do beat plain RKO by a wide margin (35 to 92 points, 12 of
12 instances in every cell), so the scorer learned something real, just not something close to
2-opt. The chosen residual spreads (0.1 and 0.2 for the learned prior, 0.01 and 0.05 for 2-opt) are
interior to the grid used by the decoder-form study.

Limits: 12 test instances per family and 100 cities, reused from the earlier TSP studies; two
Euclidean families; one scorer architecture (a one-hidden-layer network over five geometric
features), not a search over architectures; training ran on CPU only, with no GPU available in this
session, so a larger network or more training steps on a GPU were not tested, though the capacity
probes above suggest the CPU-reachable plateau was not far from the ceiling of this architecture and
feature set; the training reward (2-opt-relative tour length) differs from the test metric (gap to
the best arm, and to the lower bound), so the two are not on identical scales; one machine, one run;
this is a development study, not a confirmation.

Decision: a REINFORCE-trained per-city scorer, with the capacity this session could train on CPU,
does not come close to the hand-written 2-opt heuristic on this problem. It beats having no prior at
all, so the training is not broken, but the test gives no reason to prefer a trained scorer over a
classical local-search heuristic for a problem where one already exists and is cheap. This closes
the sequential per-decision Q-RKO direction for TSP: the residual decoder, the quantile codec and a
trained scorer were all tested and none beat the simplest tested mechanism, a hand-built 2-opt prior
seeded through `initial_keys`.

## State-dependent quantile construction with a trained scorer (Tour and Cover)

Sources: the [Q-RKO proposal](../docs/references.md#q-rko-proposal) (unpublished, machine-generated)
for the sequential per-decision policy. The studies above tested scorers that rank items once from
instance features, and the quantile codec with hand-written scores. This one tests the remaining
direction: a small scorer that sees the **partial construction** (distance from the current city,
distance home, remaining mean distance, progress) and chooses each next city through exact
inverse-CDF intervals, so every admissible trace can be re-encoded into keys and handed to RKO as
`initial_keys`. It lives in `benchmarks/quantile/`; nothing in `src/rko_solver` changes.

Code: `tasks.py` (exact Tour and positive-cost Cover semantics with an independent checker),
`codec.py` (`TrajectoryCodec`: keys to checked solution, trace to keys), `solver.py`,
`model.py` (data-only frozen scorer, NumPy only), `instances.py`, and `training/`, an isolated uv
project (Python 3.13, PyTorch CPU) that exports weights as JSON, so the solver environment never
imports a neural framework. Three phases, each with its rule fixed before it ran:

1. **Training (F4).** REINFORCE with a detached leave-one-out baseline, 400 updates after 100
   teacher steps, 100 nodes, about 450 processor-seconds per family.
2. **Search screen (F5).** The frozen scorer against classical search, Tour and Cover.
3. **Confirmation (F5b).** The frozen Tour scorer against the 2-opt seeded baseline.

```bash
uv run --project benchmarks/quantile/training --locked python -m benchmarks.quantile.training.cli \
  --family tour --output results/quantile/tour
uv run --locked python -m benchmarks.quantile.study_cli \
  --tour-model results/quantile/tour/best-model.json \
  --cover-model results/quantile/cover/best-model.json --output results/quantile/screen
uv run --locked python -m benchmarks.quantile.confirm_cli \
  --tour-model results/quantile/tour/best-model.json --output results/quantile/confirm
```

### Training: the scorer beats the cheap controls at construction

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/quantile-contextual-training-reference.json), validation seeds
600000 and up, mean sampled-construction cost divided by the analytic greedy cost (lower is better),
export parity 72 and 73 states with no decision mismatch:

| Family | analytic scorer | linear control | trained scorer | trained minus linear |
|---|---:|---:|---:|---|
| Tour | 2.52 | 1.77 | 1.20 | -0.57 [-0.62, -0.51] |
| Cover | 2.33 | 1.48 | 1.43 | -0.06 [-0.14, +0.02] |

Tour clears both controls. Cover clears the analytic scorer but its interval against the linear
control includes zero, which F5 below shows was a warning. These intervals are exploratory, not a
confirmation. They measure construction only, not search.

### Search screen: Tour wins, Cover is inconclusive

Four arms on one process worker and one wall allowance, all started from the same checked trace:
`classical` (BRKGA, analytic codec), `independent` (MultiStart, frozen scorer), `genetic` (BRKGA,
frozen scorer), `portfolio` (BRKGA, SA, ILS, frozen scorer). Cell rule, fixed before the run: a
cell wins if `genetic` or `portfolio` beats `independent` with a paired 95 percent bootstrap
interval below zero and neither is beaten by `classical` with an interval above zero; the screen
advances only if all four family-and-budget cells win. [Reference
measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/quantile-contextual-search-screen-reference.json): 10 test instances per
family (seeds 710000 and up), 3 randomizations, 480 trials, every solution re-verified. Paired
differences in raw cost (negative favors the left arm):

| Cell | genetic - independent | portfolio - independent | genetic - classical | portfolio - classical | Won |
|---|---|---|---|---|---|
| Tour, 10 s | -0.42 [-0.49, -0.36] | -0.21 [-0.30, -0.13] | -0.47 [-0.60, -0.36] | -0.26 [-0.41, -0.14] | yes |
| Tour, 60 s | -0.62 [-0.69, -0.55] | -0.56 [-0.62, -0.49] | -0.67 [-0.81, -0.55] | -0.61 [-0.74, -0.49] | yes |
| Cover, 10 s | -1.57 [-3.30, 0.00] | -0.10 [-0.33, +0.07] | -1.13 [-2.63, 0.00] | +0.33 [-0.33, +1.33] | no |
| Cover, 60 s | -2.07 [-4.43, +0.03] | +0.30 [-0.23, +1.00] | +1.50 [-3.10, +7.67] | +3.87 [-0.40, +9.43] | no |

The screen does not advance. Cover's intervals are wide and cross zero on 10 instances, so it is
inconclusive rather than negative. Cover was not retrained after seeing this.

### Confirmation against the 2-opt seeded baseline: the scorer loses

The screen's baseline was weak: the earlier studies had already shown that seeding the nearest-
neighbour plus 2-opt tour through `initial_keys` beats every decoder form tried on TSP. The
confirmation adds that baseline. Four arms: the frozen scorer under BRKGA (`genetic`) and under the
BRKGA, SA and ILS portfolio (`portfolio`), and the 2-opt tour with 31 perturbed variants under the
same two algorithm sets (`twoopt_genetic`, `twoopt_portfolio`). Each arm is charged its own setup
time. The seed noise was tuned on four validation instances (grid 0.005 to 0.3, chose 0.1).

Rule, committed in `1f85a41` before any measurement: advance only if `genetic` beats
`twoopt_genetic` or `portfolio` beats `twoopt_portfolio` with a paired 95 percent bootstrap
interval entirely below zero. [Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/quantile-tour-confirmation-reference.json):
20 fresh instances (seeds 720000 and up, none used by training or the screen), 100 cities, 60 s,
one randomization, 80 trials, every tour re-verified.

| Comparison | Difference (tour length) | Interval | Neural wins |
|---|---:|---|---:|
| `genetic` - `twoopt_genetic` | +0.234 (+2.99 percent) | [+0.142, +0.317] | 3 of 20 |
| `portfolio` - `twoopt_portfolio` | +0.284 (+3.60 percent) | [+0.200, +0.364] | 3 of 20 |

Mean tour length: `genetic` 8.19, `portfolio` 8.24, both 2-opt arms 7.95. **The rule is not met, and
the intervals lie entirely above zero: the frozen scorer is significantly worse.** Median
evaluations in 60 s were about 4.6 thousand for the neural arms against 1.9 million (BRKGA) and 2.9
million (portfolio) for the 2-opt arms: one neural decode runs the network at every construction
step, and the 2-opt arms also start from a far shorter tour. Both 2-opt arms reached the same
length on all 20 instances (16 improved on the seed tour, 4 did not); whether that length is optimal
was not checked.

Limits: Tour at 100 cities and one family of random Euclidean instances; one small network and one
training run (a single seed, 400 updates); Cover not retrained and left inconclusive; one machine,
one randomization in the confirmation; two comparisons examined, so a narrow win would have been
weak evidence (not an issue for this result). These are development seeds, not a release
confirmation. The earlier quantile study's underflow finding no longer applies to the codec: the
`QuantileCodec.order` repeated-index defect at near-zero temperature is fixed in this change, with
a regression test.

Decision: a trained, state-dependent scorer through the sequential quantile codec beats classical
BRKGA with the analytic codec on Tour, but loses to the simplest strong baseline, a 2-opt tour
seeded through `initial_keys`, by about 3 percent in tour length at equal wall time. Together with
the three studies above this closes the sequential per-decision Q-RKO direction on TSP: nothing
here is promoted to a library helper, and `src/rko_solver/experimental/quantile/` is not created.
Cover would need a stronger checkpoint and more instances before it can be judged either way.

## Shaking-intensity sensitivity, plateau-then-chaos

The Q-RKO proposal's only executed evidence for its own untrained neural quantile codec, never
implemented as a library feature, is a sensitivity test: small key perturbations (epsilon=0.001)
change about 3 percent of decoded trajectories, larger ones (epsilon=0.05) change 80-88 percent.
It flags the transition as abrupt rather than gradual, a real risk for RKO's own shaking operators
if the same holds for the sort decoders this repository actually ships.

Source: no source paper for this measurement; it tests the proposal's risk claim against code that
exists. `rko_solver.components.shaking.random.shake` is RKO's own perturbation operator, called by
every offline and Q-learning-controlled `SA`, `ILS`, `VNS` and `LNS` run, with `beta_min`/`beta_max`
defaults between 0.05 and 0.40 hardcoded across those four modules.

`benchmarks/engines/shake_sensitivity_study.py` draws one random key vector per test instance,
decodes it, then calls `shake` at nine intensities from 0.01 to 1.0 (bracketing every shipped
default), decoding the shaken keys each time and recording the fraction of decoded positions that
changed: the selected item set for packing (`PackingDecoder`), the visited order for the
traveling-salesman problem (`TspDecoder`). Four decoders are measured: the plain sort/greedy-fill
form and the residual-decoder form (hand-written 2-opt prior, packing's dual prior) from the
decoder-form study (PR 59/60). Separately, each of `shake`'s three named-function moves (`mirror`,
`swap`, `neighbor_swap`) is applied once in isolation, repeated, to attribute the aggregate curve
to a mechanism rather than only describe it; `shake`'s fourth move, an inline single-index
reassignment with no named function, is not isolated here.

```bash
uv run --locked python -m benchmarks.engines.shake_sensitivity_study --output results/shake-sensitivity-study.json
```

This is a measurement, not a kill-or-continue comparison: no design decision follows mechanically
from either a gradual or an abrupt profile, so there is no pre-registered rule and no `advance`
verdict.

[Reference measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/shake-sensitivity-study-reference.json), 200 items/cities, 10
test instances, 5 repeats per intensity and 1800 decoded trials for the aggregate curve, plus 20
repeats per operator and 2400 trials for the isolated-operator breakdown, every changed fraction
with a bootstrap interval. Mean changed fraction against `shake`'s own intensity parameter (both
`beta_min` and `beta_max` set equal, since the library already samples a point intensity from that
range before shaking):

| Intensity | packing plain | packing resid | TSP plain | TSP resid |
|---:|---:|---:|---:|---:|
| 0.01 | 0.028 | 0.003 | 0.435 | 0.143 |
| 0.025 | 0.037 | 0.007 | 0.561 | 0.265 |
| 0.05 | 0.053 | 0.011 | 0.667 | 0.424 |
| 0.10 | 0.077 | 0.020 | 0.787 | 0.603 |
| 0.15 | 0.102 | 0.021 | 0.806 | 0.678 |
| 0.25 | 0.144 | 0.024 | 0.884 | 0.788 |
| 0.40 | 0.186 | 0.029 | 0.922 | 0.834 |
| 0.60 | 0.237 | 0.036 | 0.947 | 0.873 |
| 1.00 | 0.292 | 0.039 | 0.969 | 0.915 |

Packing rises gradually and stays well under half-changed even at the top of the grid: the
proposal's plateau-then-chaos pattern is not visible here. TSP is qualitatively different: both
TSP decoders already sit far from zero at the smallest intensity tested (0.01), well before any
`beta_min`/`beta_max` default. The isolated-operator breakdown explains why. Mean changed fraction
from one single call of one operator, no intensity parameter involved:

| Decoder | mirror | swap | neighbor_swap |
|---|---:|---:|---:|
| packing plain | 0.013 | 0.009 | 0.011 |
| packing resid | 0.001 | 0.002 | 0.001 |
| TSP plain | 0.522 | 0.010 | 0.010 |
| TSP resid | 0.052 | 0.068 | 0.065 |

`mirror_shake` reflects one key across 0.5 (`1 - key`), moving that key from near one end of the
unit interval to near the other. On the plain TSP sort decoder, that is a full-vector reorder: the
reflected city jumps from one end of the visiting order to the other, changing the relative order
of every city strictly between its old and new position, about half the tour on average, in one
call, independent of intensity, which is exactly the flat ~0.52 in the table. `swap` and
`neighbor_swap` only exchange two positions and barely touch the rest of the order. Packing's
greedy fill only changes the selected set when a moved item crosses the capacity margin, so the
same mirror jump has little effect there. The residual decoder (`tsp_resid`) also damps the mirror
effect, from 0.52 down to 0.05, because `spread * (key - 0.5)` bounds how far any one key can move
the decoded priority regardless of the key's own jump; this is an incidental second finding, not
the one the study set out to measure.

Limits: two Euclidean/packing families already used by earlier studies, not a survey of decoder
shapes; `shake`'s three named-function moves, not every possible shaking design; one residual
spread (0.1), not a spread sweep; one machine, one run.

Decision: none required, by design. The plateau-then-chaos risk the proposal raises is real for a
decoder that sorts by key over the whole vector (TSP here), driven by a specific operator
(`mirror_shake`) rather than being a function of perturbation size; it is largely absent for a
decoder whose outcome depends only on items near a capacity margin (packing). The residual-decoder
form, independently rejected as a search mechanism in PR 60, happens to also reduce this
sensitivity, which is worth keeping in mind if `mirror_shake`'s all-or-nothing jump is ever revisited
for a full-sort decoder, but that is future work this measurement does not scope.


## Expanded utility study

`python -m benchmarks.algorithms.utility_cli` has `manifest`, `pilot`, `pilot-report`, `run`
and `analyze` subcommands. Build a manifest once, run a baseline-only pilot before any
candidate data, then run each mechanism (`adaptive` toggles `progress_schedule`;
`temperature` uses the native `--sa-t0-auto` estimator) and combine the rows with `analyze`.
Outputs are never overwritten, a manifest whose digest does not match is refused, and an
incomplete campaign is reported as incomplete, never as evidence. A timed profile is only
interpretable when the pilot's median coefficient of variation stays at or below 0.05.

## Decoder key-feasibility baseline

`modeling/key_feasibility.py` decodes seeded uniform random keys with the current model decoder
and reports how many reach a feasible solution and how far those are from the known optimum
(issue 125, phase 0). It measures sampled keys only, not search quality, and throughput is
descriptive. Fixtures: the cited practical cases plus `modeling/structure_cases.py`
(coupled equality, cardinality with linking, set cover).

```bash
uv run --locked --group model-validation python -m benchmarks.modeling.key_feasibility \
  --keys 2048 --seed 2026 --output results/key-feasibility.json
```

Baseline of the decoder at `f4ddbfd` (2048 keys, seed 2026, 1,024-sweep restoration cap, Python
3.14.7, NumPy 2.5.4, i7-1255U, 6 CPUs; raw file `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/key-feasibility-baseline-f4ddbfd.json`).
Gaps are relative to the known optimum, positive is worse.

| Case | Box only | Restoration | Best gap | Median gap |
| --- | ---: | ---: | ---: | ---: |
| production_lp | 1409 | 2048 | 0.000 | 0.229 |
| production_integer | 1410 | 1410 | 0.000 | 0.381 |
| production_setup | 674 | 2048 | 0.000 | 0.403 |
| transport_lp | 0 | 2048 | 0.172 | 0.498 |
| transport_equalities | 0 | 2048 | 0.001 | 0.258 |
| knapsack_50 | 707 | 707 | 0.094 | 0.302 |
| assignment | 2 | 2 | 0.094 | 0.123 |
| coupled_equality | 0 | 2048 | 0.003 | 0.496 |
| cardinality_linking | 0 | 619 | 0.000 | 2.125 |
| set_cover | 1383 | 1383 | 0.000 | 1.000 |

Restoration repairs continuous coupling (equalities) but leaves integer structure untouched:
assignment (2 of 2048), cardinality (619) and knapsack (707) show where a structure-aware decoder
could add value. Convergence trajectories under SA and IPR are not measured yet.

## Decoder convergence baseline

`modeling/key_convergence.py` runs `RKO.from_model` (MathOpt frontend, Python engine, sequential,
one algorithm per run) at fixed **evaluation** budgets, with fresh searches per budget and seed.
It reports the best feasible objective as a gap to the known optimum (positive is worse), the
number of runs that found a feasible solution, and the wall-clock time of the first one
(issue 125, phase 0). Budgets are exact evaluation counts, never wall-clock.

```bash
uv run --locked --group model-validation python -m benchmarks.modeling.key_convergence \
  --output results/key-convergence.json
```

Baseline at `9a2968f` (SA, IPR and BRKGA; budgets 200, 800, 3200; seeds 0 to 2; same host as the
feasibility baseline). Full summary: `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/key-convergence-baseline-9a2968f.json`. Median gap
over feasible runs; the count is shown only when some of the 3 runs found nothing feasible.

| Case | SA 200 | SA 3200 | BRKGA 200 | BRKGA 3200 |
| --- | ---: | ---: | ---: | ---: |
| production_lp | 0.006 | 0.000 | 0.000 | 0.000 |
| production_integer | 0.035 | -0.000 | 0.027 | -0.000 |
| production_setup | 0.004 | 0.000 | 0.001 | 0.001 |
| transport_lp | 0.257 | 0.133 | 0.124 | 0.105 |
| transport_equalities | 0.041 | 0.004 | 0.011 | 0.000 |
| knapsack_50 | 0.201 | 0.107 | 0.148 | 0.034 |
| assignment | none | 0.170 (2/3) | 0.151 (1/3) | 0.208 |
| coupled_equality | 0.086 | 0.013 | 0.084 | 0.014 |
| cardinality_linking | 0.516 | 0.000 | 0.250 | 0.000 |
| set_cover | 0.000 | 0.000 | 0.000 | 0.000 |

With only three seeds these are descriptive, not a ranking. IPR alone stays flat at every budget
(it refines an elite pool, so a one-algorithm portfolio does not evolve) and is kept in the
reference file as a degenerate baseline. The assignment case is the hard one: SA finds no
feasible point in 800 evaluations and BRKGA stalls at a gap above 0.2; transport_lp and knapsack_50
do not reach the optimum within 3200 evaluations either.

## Structure-aware construction prototype (issue 125, layer L1)

`modeling/structure_construction.py` is a benchmark-only prototype passed to `RKO.from_model` as
`construction=`. It detects rows whose variables are all free binaries with coefficient one
(assignment, cardinality, covering, packing) and reads each key as a priority: variables are taken in
decreasing key order (ties by index) while every touching row stays within its upper bound, then rows
below their lower bound are topped up. Everything else keeps the default box mapping, and continuous
restoration still runs afterwards. It keeps one key per free variable, so `n_keys` is unchanged.

```bash
uv run --locked --group model-validation python -m benchmarks.modeling.key_feasibility --structure
uv run --locked --group model-validation python -m benchmarks.modeling.key_convergence --decoder structure
```

Same host, seeds and budgets as the baselines above (measured at `e9b5ab6`; files
`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/key-feasibility-structure-e9b5ab6.json` and `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/key-convergence-structure-e9b5ab6.json`).
Feasible keys out of 2048: assignment 2 to 2048, cardinality_linking 619 to 2048, set_cover 1383 to 2048;
every other case is unchanged. Median gap to the optimum (positive is worse):

| Case | SA 800 default | SA 800 structure | BRKGA 800 default | BRKGA 800 structure | SA 3200 default | SA 3200 structure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| production_lp | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| production_integer | 0.015 | 0.015 | 0.027 | 0.027 | -0.000 | -0.000 |
| production_setup | 0.001 | 0.001 | 0.001 | 0.001 | 0.000 | 0.000 |
| transport_lp | 0.188 | 0.188 | 0.105 | 0.105 | 0.133 | 0.133 |
| transport_equalities | 0.028 | 0.028 | 0.000 | 0.000 | 0.004 | 0.004 |
| knapsack_50 | 0.174 | 0.174 | 0.087 | 0.087 | 0.107 | 0.107 |
| assignment | none | 0.000 | 0.208 | 0.000 | 0.170 (2/3) | 0.000 |
| coupled_equality | 0.028 | 0.028 | 0.018 | 0.018 | 0.013 | 0.013 |
| cardinality_linking | 0.106 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| set_cover | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The seven cases without detected structure are identical to the default decoder at every budget, so the
prototype changes only what it recognises. The cost is decode speed on structured models (for example
187 against 696 decodes per second on cardinality_linking, about 2 to 4 times slower, in pure Python).
Not measured: IPR-only portfolios beyond the summary file, larger instances, rows with non-unit
coefficients such as Knapsack (left untouched), and any effect on exploration diversity.

### General binary-linear construction experiment

The follow-up to issue 125's L1 prototype accepts nonzero coefficients of either sign over free
binary variables. No problem name, objective shape or fixture identifier participates in decoding.
A tentative selection may activate one negative-coefficient helper per overflowing row; if the
remaining overflow cannot be resolved, selections are undone. Affine row constants are folded into
the row bounds. The original evaluator remains authoritative for feasibility and objective values.

This is **not** a complete constructor for arbitrary mixed-integer models. Mixed continuous/integer
rows are still handled by the original evaluator and continuous restoration. Helpers do not recurse;
negative lower-bound cases, interacting rows and longer implication chains can still yield infeasible
assignments. No infeasibility certificate is produced. Structural decisions use a fixed internal
`1e-9` guard; final feasibility uses the original model tolerances.

The two new fixtures are facility location (assignment plus signed linking rows) and budgeted project
selection (weighted budget plus precedence). Their optima, 19 and 14, are checked with hand witnesses
and separately with HiGHS. These are test inputs, not algorithm special cases.

Measurements: base `e5a773c`, 12 cases, 2048 random keys (seed 2026), plus 324 fresh searches **per
decoder** over SA, IPR and BRKGA, budgets 200/800/3200 and seeds 0/1/2. References:
`key-feasibility-binary-linear-e5a773c.json`, `key-convergence-default-general-e5a773c.json`,
`key-convergence-binary-linear-e5a773c.json`, and `key-binary-linear-e5a773c-metadata.json` in
`references/`. All searches completed their exact evaluation budgets. The default and prototype
campaigns ran concurrently, so their elapsed times are not a controlled speed comparison.

| Fixture | Default feasible keys | Prototype feasible keys | SA median gap at 3200, default / prototype | BRKGA median gap at 3200, default / prototype |
| --- | ---: | ---: | ---: | ---: |
| knapsack_50 | 707 | 2048 | 0.107 / 0.094 | 0.034 / 0.007 |
| facility_location | 6 | 2048 | 0.263 / 0.000 | 0.053 / 0.000 |
| project_selection | 617 | 2048 | 0.000 / 0.000 | 0.000 / 0.000 |

All sampled prototype assignments agreed with the independent feasibility checker. Improved feasibility
is not automatically improved quality: project selection already reached the optimum with SA/BRKGA.
The original assignment improvement is retained. Larger models, deeper implications, diversity and
quality at equal wall time remain unqualified. The earlier all-ones measurements above are historical;
their claim that non-unit rows are untouched does not apply to this follow-up.

### Decoder qualification at equal total time (negative result)

`modeling/decoder_qualification.py` compares the default decoder with the benchmark-only structure
prototype on six generated stress families (binary chains, general integers, mixed
activation/coupling; 48 and 192 variables). Every family has an analytic optimum certified
independently by HiGHS (`status=certified_optimal`). Each search arm charges model setup to a
2-second total; SA and BRKGA run separately with five paired seeds, alternating arm order. Fixed-key
probes use 128 keys per decoder and report exact output collisions, not evolving-population diversity.

Reference: `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/decoder-qualification-8b85975.jsonl` (metadata revision `b1e688d`; 120 search
records, 0 errors; the campaign completed). An earlier run was stopped during a probe and is not
retained; its partial output does not contribute to any table.

| Family | Default feasible keys (of 128) | Prototype feasible keys | Prototype unique outputs | Prototype probe time |
| --- | ---: | ---: | ---: | ---: |
| binary_chain_48 | 0 | 0 | 2 | 0.08 s |
| binary_chain_192 | 0 | 0 | 4 | 0.3 s |
| ranged_integer_48 | 35 | 35 | 128 | 0.04 s |
| ranged_integer_192 | 0 | 0 | 128 | 0.1 s |
| mixed_48 | 0 | 0 | 128 | 50.7 s |
| mixed_192 | 0 | 0 | 128 | 173.5 s |

Findings, all descriptive:

- **Search results are mostly infeasible.** With a 2-second total, no arm found a feasible solution in
  any binary-chain or mixed fixture (0 of 5 seeds each), and the prototype did not change that.
- **The prototype does not improve feasibility on these families.** It only collapses outputs on
  binary chains (2 to 4 distinct assignments from 128 keys, zero feasible).
- **Decode cost is a blocking problem.** The prototype spends 50.7 s and 173.5 s on 128 keys for the
  48- and 192-variable mixed fixtures, against about 0.1 s for the default. This is unrelated to
  search quality and would make any equal-time comparison meaningless on such models.
- **The ranged-integer control is not identical across arms.** It contains no binary rows, so the
  prototype should behave exactly like the default there. Its probe outputs match, but search gaps
  differ (for example BRKGA 0.042 against 0.125). Equal wall time makes evaluation counts vary between
  runs, so these differences show measurement noise, not decoder effect.
- Three seeds and five-seed pairs cannot support any ranking claim.

Conclusion: the prototype does not qualify for promotion to `src/`. Its feasibility gain was limited
to the earlier assignment/cardinality fixtures; on these broader families it fails on diversity,
feasibility, and decode cost. Any future construction work needs a faster implementation and a
diversity-preserving design before it can be measured again. Typing: `decoder_qualification.py` has
mypy complaints about forwarding `**` keyword arguments into `RKO.from_model`; this module is not in
the project's gates and the reference was recorded before any change.

### Greedy violation descent (issue 125 follow-up, mixed result)

`modeling/violation_construction.py` maps keys with the default box mapping and, while any row is
violated, applies the single unit move on a free integer or binary coordinate that most lowers total
violation (row constants included, ties by index, 50-sweep cap). It uses rows and bounds only, with no
fixture or objective shape. Continuous restoration still follows. It is deterministic for fixed keys;
adaptive per-row penalty weights were not tested, because weights changing between evaluations would
break that contract.

Equal evaluation budget (SA, IPR and BRKGA; budgets 200/800/3200; seeds 0 to 2; references
`key-convergence-violation-$SHA.json` and `key-convergence-default-violation-run-$SHA.json`), median
gap of feasible runs:

- Gains: assignment (none or 0.208 to 0.000), facility_location (0.263 to 0.000 for SA; 0.368 to 0.000
  for BRKGA at 800), knapsack_50 (SA 3200: 0.107 to 0.047; BRKGA 3200: 0.034 to 0.007),
  cardinality_linking (SA 800: 0.106 to 0.069).
- No regression beyond noise in the other fixtures.

Equal total wall time (2 s, setup included, 5 seeds, SA and BRKGA), median gap of feasible runs:

| Fixture | Algorithm | Default (feasible/5) | Violation (feasible/5) |
| --- | --- | --- | --- |
| assignment | SA | 0.245 (4) | 0.000 (5) |
| assignment | BRKGA | 0.113 (5) | 0.000 (5) |
| facility_location | SA | 0.211 (5) | 0.000 (5) |
| facility_location | BRKGA | 0.053 (5) | 0.000 (5) |
| knapsack_50 | SA | 0.074 (5) | 0.047 (5) |
| knapsack_50 | BRKGA | 0.013 (5) | 0.013 (5) |
| cardinality_linking | SA | 0.134 (5) | 0.079 (5) |
| cardinality_linking | BRKGA | 0.000 (5) | 0.000 (5) |

Generated families, 64 fixed keys (feasible count and decode time): binary_chain_48 0/64 both
(descent 1.3 s); binary_chain_192 0/64 both (110 s); mixed_48 0/64 both (1.5 s); mixed_192 0/64 both
(50 s). ranged_integer_48: default 22/64, violation 64/64. ranged_integer_192: default 1/64, violation
64/64, but about 100 ms per decode against 0.3 ms.

Equal total wall time on the ranged-integer families (2 s, 3 seeds): the violation arm is **worse**.
ranged_integer_48 SA median gap 1.125 (default) against 3.125 (violation); BRKGA 0.0 against 1.417.
ranged_integer_192 SA 2.333 against 4.042; BRKGA 1.146 against 3.594. The descent finds feasible points
but evaluates far fewer candidates in the same time.

Reading: the descent helps where its moves reach feasibility cheaply (assignment, facility location,
some knapsack and cardinality rows) and costs too much where it does not (generic integer families at
192 variables, long chains and mixed models, where it finds nothing). It is not a general solution.
Development used these same fixtures, so there is no held-out set; the generated families are the
only separate check.

Open: an incremental violation update (changing only rows touching the moved variable) would cut the
decode cost substantially and could change the equal-time result. That is untested.

### Incremental violation scoring: much faster, still not general

`modeling/violation_incremental_study.py` compares the merged full-row-rescan decoder with the
incremental version. The latter caches row activities and recomputes only rows incident to each
candidate variable move. The `FullRescanViolation` class preserves the old benchmark algorithm as a
reference; neither approach changes `src/`.

[Decode measurement](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/violation-incremental-decode-64.json): 64 identical seeded keys per
generated family and size (48, 192). Timing includes complete model decoding and protected
assignment evaluation. Exact assignments agree except on 41 of 64 `mixed_192` keys; there the
objective delta is zero and the maximum total-violation delta is 7.1e-15, consistent with floating-
point tie ordering. Feasibility counts agree in all six cases.

| Family | Size | Full rescan (s) | Incremental (s) | Speedup | Exact assignments |
| --- | ---: | ---: | ---: | ---: | ---: |
| binary_chain | 48 | 1.19 | 0.06 | 18.3x | 64/64 |
| binary_chain | 192 | 89.86 | 0.79 | 114.0x | 64/64 |
| ranged_integer | 48 | 0.15 | 0.02 | 6.9x | 64/64 |
| ranged_integer | 192 | 9.00 | 0.17 | 52.1x | 64/64 |
| mixed | 48 | 2.46 | 0.10 | 23.5x | 64/64 |
| mixed | 192 | 51.15 | 0.38 | 134.1x | 23/64 |

Equal-wall-time search used 10 seeds (0–9), 5 seconds per run including setup, SA and BRKGA, at both
sizes. It covered 240 runs total. [Raw records and summaries](references/):
`violation-incremental-search-binary-chain.json`,
`violation-incremental-search-ranged-integer.json`, and
`violation-incremental-search-mixed.json`. Median completed evaluations and feasible objective gaps:

| Family | Size | Algorithm | Evaluations: old → incremental | Feasible: old → incremental | Median gap: old → incremental | Paired W/T/L |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| binary_chain | 48 | SA | 210 → 4,586 | 2/10 → 10/10 | 0.281 → 0.000 | 10/0/0 |
| binary_chain | 48 | BRKGA | 172 → 2,660 | 10/10 → 10/10 | 0.063 → 0.000 | 6/4/0 |
| binary_chain | 192 | SA | 3 → 469 | 0/10 → 0/10 | n/a | 0/10/0 |
| binary_chain | 192 | BRKGA | 4 → 286 | 0/10 → 0/10 | n/a | 0/10/0 |
| ranged_integer | 48 | SA | 1,912 → 15,156 | 10/10 → 10/10 | 1.896 → 0.646 | 9/1/0 |
| ranged_integer | 48 | BRKGA | 989 → 8,196 | 10/10 → 10/10 | 0.625 → 0.000 | 10/0/0 |
| ranged_integer | 192 | SA | 28 → 2,322 | 10/10 → 10/10 | 3.958 → 1.646 | 10/0/0 |
| ranged_integer | 192 | BRKGA | 35 → 2,123 | 10/10 → 10/10 | 3.563 → 1.219 | 10/0/0 |
| mixed | 48 | SA | 156 → 2,788 | 0/10 → 0/10 | n/a | 0/10/0 |
| mixed | 48 | BRKGA | 180 → 2,254 | 0/10 → 7/10 | n/a → 0.185 | 7/3/0 |
| mixed | 192 | SA | 5 → 742 | 0/10 → 0/10 | n/a | 0/10/0 |
| mixed | 192 | BRKGA | 8 → 912 | 0/10 → 0/10 | n/a | 0/10/0 |

`Paired W/T/L` counts seeds where incremental has a better/tied/worse feasible gap; if only one arm
found a feasible assignment, that counts as a win or loss for the arm that found one. This is a
10-seed screen, not a broad generalization claim. Incremental scoring gains most where the old
implementation could barely evaluate; the 192-variable binary-chain and mixed families remain
unsolved. The 5-second budget was not a strict ceiling: the slow full-rescan arm could overrun by up
to 1.32 s while finishing a non-interruptible decode, which gives the baseline extra time and does
not explain its lower evaluation count.

Reproduce decode timing:

```bash
uv run python -m benchmarks.modeling.violation_incremental_study --mode decode --samples 64 --sizes 48 192 --output /tmp/violation-decode.json
```

Reproduce one 10-seed search family (repeat with `binary_chain`, `ranged_integer`, `mixed`):

```bash
uv run python -m benchmarks.modeling.violation_incremental_study --mode search --seconds 5 --seeds 10 --sizes 48 192 --algorithms SA BRKGA --families ranged_integer --output /tmp/violation-search.json
```

The next useful experiment is stronger adversarial model generation or a solver-based completion
step for the still-infeasible large binary and mixed cases. This optimization is benchmark-only and
not a general decoder guarantee.

## Reference data

Identified reference outputs are not stored in Git (issue 183). They are assets of the
[`references-v1` release](https://github.com/MarcosPTProenca/rko-solver/releases/tag/references-v1).
Each file's SHA-256 is in [`references/MANIFEST.json`](references/MANIFEST.json). Code and tests get a
file through `benchmarks.references.store.ensure(name)`, which uses a verified local copy when one
exists, downloads otherwise, and never accepts a file whose digest does not match. Set
`RKO_REFERENCE_CACHE` to choose the cache directory. A failed download raises an error; it is never a pass.

### Elite-pool cost in process mode (issue 136, one host)

`runtime/pool_cost_study.py` runs one `execution="process"` solve with `runtime/pool_call_probe.py`
imported first, so spawned workers time each manager round trip. Totals are written once a second per
process, so each worker's final partial second is not counted, and the probe adds two clock reads per call.
[Raw records](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/pool-cost-process-wsl2.jsonl): WSL2, five seconds, seeds 1 to 3, fixtures
correlated knapsacks 100x5 and 300x5 (see `modeling/hard_cases.py`).

| Fixture | Algorithms | Pool share of worker time (median) | Range | Calls per 1000 evaluations | Ceiling if pool were free |
| --- | --- | ---: | ---: | ---: | ---: |
| 100x5 | IPR | 12.6% | 11.8–14.3% | 66.1 | ×1.14 |
| 100x5 | BRKGA / GA / SA | 2.4% / 2.4% / 0.5% | — | 8.3 / 8.6 / 1.3 | ×1.02 / ×1.03 / ×1.01 |
| 100x5 | IPR+BRKGA+GA+SA | 3.6% | 3.5–3.8% | 16.2 | ×1.04 |
| 300x5 | IPR | 10.4% | 10.2–10.8% | 69.9 | ×1.12 |
| 300x5 | BRKGA / GA / SA | 1.1% / 1.1% / 0.4% | — | 4.3 / 4.4 / 1.7 | ×1.01 |
| 300x5 | IPR+BRKGA+GA+SA | 2.5% | 2.5–2.8% | 14.9 | ×1.03 |

### Shared versus manager elite pool at equal wall time (issue 136, one host, 30 seeds)

`runtime/pool_quality_study.py` solves each instance with the default process portfolio, four workers
and a 10-second budget, once with the manager-hosted pool and once with the shared-memory pool, paired by
seed. [Raw records](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/pool-quality-process-wsl2.jsonl): WSL2, 6 CPUs, 300-item correlated Knapsack
and 300-dimensional shifted Rastrigin. Summarize with `python -m benchmarks.runtime.pool_quality_study --summarize <file>`.

| Instance | Paired mean difference (shared minus manager) | 95% CI | Shared better / worse | Exact sign-test p |
| --- | ---: | ---: | ---: | ---: |
| Knapsack 300 | −2.7 (cost; manager mean −10930) | [−26.7, 21.2] (≈ −0.24% to +0.19%) | 16 / 14 | 0.86 |
| Rastrigin 300 | +8.7 (manager mean 773) | [−26.3, 43.8] (≈ −3.4% to +5.7%) | 13 / 17 | 0.58 |

No detectable quality difference. The Knapsack interval excludes a loss above 0.2%; the Rastrigin interval
does not exclude a difference of several percent, so that instance is inconclusive. This is one host; the
second-host acceptance criterion of issue 136 is not verified.

### Simulated-annealing start temperature on KPLIB Knapsack (issue 96)

`sa_t0_diagnosis.py` runs `rko_bench` with the packaged SA vector and 100,000 evaluations, once with
the packaged start temperature and once with `--sa-t0-auto`, on one pilot-role input per KPLIB family
and size. [Raw records](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/sa-t0-diagnosis-kplib-wsl2.jsonl): WSL2, seed 1, one thread.
`rko_bench` now prints each SA search's `t0`, `cutoff`, `levels`, and the median and maximum of the
calibration's sampled uphill cost differences.

| Items | Family | Baseline cost | Estimator cost | Estimated t0 | Packaged t0 | Cutoff (estimator) | Levels | Sampled uphill delta median / max |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 00Uncorrelated | -202310 | -184791 | 2.27e+08 | 340.4 | 22.7 | 73 | 3.86e+07 / 1.76e+08 |
| 500 | 01WeaklyCorrelated | -139907 | -134314 | 1.97e+08 | 340.4 | 19.7 | 76 | 3.85e+07 / 1.37e+08 |
| 500 | 02StronglyCorrelated | -156717 | -154000 | 2.23e+08 | 340.4 | 22.3 | 75 | 4.04e+07 / 1.67e+08 |
| 500 | 05SubsetSum | -125430 | -125430 | 1.86e+08 | 340.4 | 18.6 | 78 | 4.94e+07 / 8.8e+07 |
| 500 | 07SpannerUncorrelated | -76752 | -73190 | 1.22e+08 | 340.4 | 12.2 | 75 | 2.62e+07 / 4.68e+07 |
| 1000 | 00Uncorrelated | -397826 | -347621 | 2.81e+08 | 340.4 | 28.1 | 57 | 5.26e+07 / 2.11e+08 |
| 1000 | 01WeaklyCorrelated | -269787 | -261173 | 3.81e+08 | 340.4 | 38.1 | 58 | 6.81e+07 / 2.56e+08 |
| 1000 | 02StronglyCorrelated | -315182 | -308449 | 3.64e+08 | 340.4 | 36.4 | 59 | 6.82e+07 / 1.77e+08 |
| 1000 | 05SubsetSum | -240886 | -240886 | 2.98e+08 | 340.4 | 29.8 | 65 | 7.29e+07 / 1.39e+08 |
| 1000 | 07SpannerUncorrelated | -208632 | -177779 | 2e+08 | 340.4 | 20 | 58 | 4.06e+07 / 9.8e+07 |

Measured mechanism. The estimator samples 32 shaken neighbours of a random start. A random start is
feasible in only 37% to 47% of cases on these inputs (200 draws per input), so the start is not
heavily infeasible. The sampled uphill differences are dominated by the penalty scale: 1e5 per unit of
capacity excess, which makes a neighbour that crosses the capacity cost tens of millions more (median
about 4e7). The estimated `t0` is therefore about 10^5 to 10^6 times the packaged 340, and the cutoff
`t0 * 1e-7` ends cooling at 12 to 38 instead of 1e-4. Starting from a feasible point would not remove
that penalty scale for neighbours that cross the capacity, so this is not a start-feasibility effect.

Two candidate explanations were tested and rejected:
- A fixed cutoff of 1e-4 with the same estimator gave identical costs on all ten inputs. The 100,000
  evaluation budget ends the search at 57 to 78 levels, before the cutoff matters; the start
  temperature is the controlling factor.
- A zero-key start for calibration gave no uphill sample at all (shaken zero keys select no item), so
  the estimator fell back to the fixed value.

Verdict (issue 96, accepted by the owner): the sampled start temperature does not serve this
penalised Knapsack objective. No change to the estimator is made. The packaged start temperature stays
the default, and `--sa-t0-auto` remains a research option whose results on these ten inputs are the
ones in the table above. The verdict covers KPLIB Knapsack only: routes and continuous problems were
not measured for this section, because no change to the estimator was made.

Reading: the issue's 3–14% estimate holds at the top only for IPR. A pool-free IPR would gain at most
about 12–14% in evaluations per second, and halving the round trips (option 3) at most about 6%. Ceilings
are upper bounds; they say nothing about the quality effect of any change. The shares are from one host
only; the issue's acceptance asks for at least two, so this does not yet meet it. Nothing in `src/` changed.

### Does IPR improve quality in a process-mode portfolio? (issue 136, one host)

`runtime/ipr_contribution_study.py` runs the default portfolio (SA, IPR, BRKGA, GA) and the same portfolio
without IPR (SA, BRKGA, GA), in process mode, five seconds each, on the correlated knapsacks 100x5 and
300x5, 30 paired seeds. Arms alternate order by seed and run one at a time.
[Raw records and summary](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ipr-contribution-process-wsl2.json).

| Fixture | Mean difference (with − without IPR) | Median difference | Wins / losses | Exact sign test (two-sided) |
| --- | ---: | ---: | ---: | ---: |
| 100x5 | +40.9 (about +0.13%) | +25.2 | 18 / 12 | p = 0.36 |
| 300x5 | +40.0 (about +0.04%) | −12.5 | 14 / 16 | p = 0.86 |

Reading: no detectable quality contribution from IPR at equal wall time here. The mean difference is about
one standard error (paired differences vary by roughly ±200 objective units), and the sign tests do not
separate the arms. With the pool-cost ceiling from above (IPR spends about 12% of its worker time in pool
calls), even a free pool would not change this picture. The result is one host, two generated families and
five-second runs; it does not show that IPR is useless on other problems.

### ILS acceptance and restart screen (issue 113, one family)

`algorithms/ils_acceptance_study.py` compares the shipped strict-improvement rule with late acceptance
(list length 20) and with a restart after 30 non-improving iterations, all sharing the shipped `shake` and
`rvnd`, on correlated knapsacks with 100 items, 60 seconds per run, 10 paired seeds.
[Raw records](https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ils-acceptance-knapsack100-60s.json).

- Iteration rate limits the regime: about 4 iterations in 10 seconds at 300 items, so stagnation cannot
  arise there; at 100 items the run reaches about 350 iterations in 60 seconds.
- Late acceptance against strict: 3 better, 7 worse, exact sign test p = 0.34; mean difference +76.
- Restart against strict: 0 better, 10 worse, p = 0.002; mean difference +163 (restarts were about 9 per run).

Reading: on this family and budget, strict improvement is not stalling, and neither option helps. Restart
clearly hurts. The screen covers one family, one size and one budget, and the list length and restart count
were set from the iteration rate, not tuned; the issue's three-family ablation is still open.

### ILS acceptance on two more families (issue 113, 48 variables)

`algorithms/ils_acceptance_study.py --family` runs the same three arms (strict, late acceptance, restart)
on `binary_chain_48` and `ranged_integer_48`, 60 s per run, 10 paired seeds. Records:
`https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ils-acceptance-binary-chain48-60s.json`, `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/ils-acceptance-ranged-integer48-60s.json`.

- Every arm reaches the analytic optimum in every run of both families: no run differs, so the paired
  comparison is all ties.
- At 192 variables a single `rvnd` call does not return within the 900-second guard that stopped a 10-second
  smoke run. `rvnd` has no internal time check, so ILS can overrun its budget. Iteration counts at 192 keys
  therefore cannot support an equal-time screen.

Reading: the three families screened are either solved by every arm (48 variables) or cannot be timed (192).
Issue 113 cannot be decided from these families with the current Python local search. The screen with the
correlated knapsack (above) found no benefit from late acceptance and a clear loss from restart, on one family.

### Timed-run variance controls (issue 99, one host)

Pilot re-runs with the shipped `utility_cli pilot`, order seed 20261201, 12 instances (4 per class), 3 repeats each,
2 s and 10 s profiles. `algorithms/timing_cv_summary.py` computes the median per-instance coefficient of
variation (CV) of completed evaluations per class and profile.
Records: `references/timing-cv-*.jsonl`.

| Run | Continuous 2 s / 10 s | Item 2 s / 10 s | Route 2 s / 10 s | Median CV of evals/s (2 s) |
| --- | ---: | ---: | ---: | ---: |
| temperature, free | 0.179 / 0.135 | 0.432 / 0.146 | 0.285 / 0.230 | 0.285 |
| temperature, pinned to CPU 1 | 0.152 / 0.121 | 0.186 / 0.125 | 0.226 / 0.251 | 0.170 |
| adaptive, pinned to CPU 1 | 0.228 / 0.203 | 0.199 / 0.129 | 0.299 / 0.120 | 0.245 |

Reading:
- Target is a median CV of 0.05 or less. No run reaches it in any class and profile.
- CPU pinning (`taskset -c 1`) lowers the rate variance but does not remove it, so scheduling across cores is
  not the main source.
- The temperature arm runs with `--fixed` (no Q-learning), so the legacy Q-learning clock read named in the
  issue cannot be the only cause; the same noise appears without it.
- The raw evaluation rate varies between repeats even when pinned, so the variance is host-level throughput on
  this WSL2 machine. The timed comparisons remain uninterpretable on this host.
- Superseded by the idle-host control below. The loaded runs above were taken under host load (median 2.6 to 19),
  so their conclusion about the host is withdrawn. A second host is still not run. Evaluation-limited
  runs are unaffected and remain the basis for comparisons.

#### Idle-host control (issue 99)

Same shipped `utility_cli pilot`, same manifest and order seed, 108 trials per arm. Each mechanism ran pinned to CPU 2
and unpinned, on commit `7ab9714`. The load of the host was recorded every 10 seconds during each run.

| Mechanism | Condition | Load 1-min median (max) | Max CV across classes and profiles | Interpretable | Deterministic on evaluation repeats |
| --- | --- | ---: | ---: | --- | --- |
| temperature | pinned CPU 2 | 1.02 (1.20) | 0.012 | all | yes, 0 mismatches |
| temperature | unpinned | 1.07 (1.23) | 0.012 | all | yes, 0 mismatches |
| adaptive | pinned CPU 2 | 1.36 (1.79) | 0.015 | all | yes, 0 mismatches |
| adaptive | unpinned | 1.07 (1.32) | 0.032 | all | yes, 0 mismatches |

Reading:
- Every CV is below the 0.05 bound, for both mechanisms and both conditions. The adaptive mechanism passes too.
- The loaded failures do not reproduce on an idle host, so their source was host contention, not the controller.
- CPU pinning did not change the CV visibly, so with an idle host it is not needed to meet the bound.
- Limit: one host (WSL2, 6 CPUs) and one idle window. The idle condition was checked by the recorded load, not by
  a guarantee that no other process started later. A second host is still needed before a general claim.
- Raw rows are kept on the measuring host, not committed, so this table is the record.

## Upstream RKO C++ 3.0 reference (#230)

`upstream_v3/` builds the owner-supplied RKO C++ 3.0 archive (SHA-256 verified, never committed)
and compares it with the repository engines under paired seeds, at a fixed evaluation budget and
at equal wall time. The protocol, commands, limitations and unsupported families are in
[upstream_v3/README.md](upstream_v3/README.md). The measured reference is
`references/upstream-v3-230/`, and its LaTeX report is `upstream_v3/report/report.tex`. At the
fixed budget of 20 000 evaluations, the repository engines are inconclusive against the
decoder-matched upstream search on both families; against the upstream as shipped, TSP is inferior
to the upstream as shipped, while the decoder-matched control leaves TSP inconclusive; the decoder
difference is the likely cause, not isolated by this study. KP is inconclusive against both. The equal-time regime has no admissible run,
because the shared host was saturated.
