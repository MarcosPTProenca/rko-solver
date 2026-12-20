# Upstream RKO C++ 3.0 reference (issue 230)

This package measures the original RKO C++ 3.0 as a reproducible reference for the
repository's solvers. It does not add a metaheuristic and does not change any search
policy of this project.

## What is supported

| Item | Status |
| --- | --- |
| Upstream build from the owner's archive | Supported; the archive is verified by SHA-256 and never committed |
| Instrumented evaluation count and budget | Opt-in build (`RKO_INSTRUMENT`); default build is unchanged upstream code |
| TSP (`ProblemTSP`) | Supported: berlin52 and kroA100 from the verified TSPLIB mirror |
| Knapsack (`ProblemKP`) | Supported: bundled `kp50` and KPLIB `00Uncorrelated/s041.kp` |
| MDKP, QAP, continuous families | **Not supported**: RKO C++ 3.0 ships no decoder for them; not run |

## Provenance and licensing

The archive is the owner-supplied MIT-licensed `RKO_cpp_v3.0.zip`
(SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`). The
package reads it from a path given on the command line, extracts it into a folder outside the
repository and compiles it there. Nothing from the archive is copied into the repository except
the instrumentation patch, which adds lines only (zero context) and is listed in
`instrumentation.patch`. Upstream attribution (Antonio Augusto Chaves and Mauricio G. C. Resende,
MIT) is recorded in `NOTICE`.

## Instrumentation patch

The patch was first committed with explanatory comments (SHA-256 `fe6b7cb4…`, recorded in the
manifest of the measured results). It was then rewritten without any comment (SHA-256
`986e4157…`). The comment-free source compiles to an instrumented TSP binary with the same SHA-256
as the measured binary (`998c5ae5…`), so the measurements are not affected by the rewrite. The current
patch (SHA-256 `249b9da2…`) only removes trailing spaces from one added include line; rebuilding the
TSP binary from it gives the same SHA-256 (`998c5ae5…`). Two removed lines keep the upstream's trailing
spaces, because the patch must match upstream bytes to apply.

`instrumentation.patch` changes four upstream files and adds one header, all behind
`-DRKO_INSTRUMENT`:

- `Instrument.h` (new): an atomic decoder-call counter, an optional global budget read from
  `RKO_EVAL_BUDGET`, and a report line printed on exit.
- Each decoder (`ProblemTSP.h`, `ProblemKP.h`) calls `RKO_EVAL_ADMIT()` first. Without the flag the
  macro is `true`, so the decoder is unchanged.
- `main.cpp` stops the run loop once the budget is exhausted (`RKO_EVAL_EXHAUSTED()`).
- `Output.h` prints solution keys with 17 significant digits instead of three, so the independent
  verifier can decode exactly what the search returned.

The search itself is unchanged: the budget only refuses decoder calls after the limit, and the
existing stop flag ends every metaheuristic at its next `StopCondition` check.

## Reproduce

Run from the repository root with the locked environment. The repository binaries must be
built first:

```bash
cargo build --release -p rko-core --bin rko_bench
RKO_BUILD_CPP=1 cargo build --release -p rko-cpp --bin rko_bench_cpp
uv run --locked python -m benchmarks.upstream_v3 run \
    --archive "/path/to/RKO_cpp_v3.0.zip" --work /path/to/new-work-1 --repo . \
    --regimes fixed_work
uv run --locked python -m benchmarks.upstream_v3 run \
    --archive "/path/to/RKO_cpp_v3.0.zip" --work /path/to/new-work-2 --repo . \
    --regimes equal_time
uv run --locked python -m benchmarks.upstream_v3 merge \
    --sources /path/to/new-work-1/results /path/to/new-work-2/results \
    --output /path/to/merged-results
uv run --locked python -m benchmarks.upstream_v3 report \
    --results /path/to/merged-results --output /path/to/report.tex
pdflatex -output-directory /tmp/rko-report /path/to/report.tex
```

The regimes may run in separate sessions, as above, because equal-time runs are only admissible on a
quiet host (see below). The reported study ran both regimes in one invocation (`study-final`). `merge` concatenates the raw rows of runs that used the same archive, then rebuilds the
summary. `analyze` does the same for one folder without rerunning anything. Work folders must be new;
builds and runs are never reused silently.

## Protocol (preregistered)

Parameters are frozen in `protocol.Protocol` and were committed (`2c80824`) before any measurement;
the changes made afterwards are listed under Process record:

- Ten paired seeds (1–10), identical in every arm; four workers (`BRKGA`, `SA`, `ILS`, `VNS`).
- Fixed work: total budgets 1 000 to 50 000 evaluations; the decision uses 20 000. The instrumented
  upstream build applies a global budget; the upstream program itself has none. The repository binaries use a per-search budget of the total divided by four,
  and the summed evaluations are checked against the total.
- Equal time: two seconds of wall-clock time, process startup included. An equal-time run is
  admissible only when other processes used at most 25 % of the host's capacity during it
  (`external_load`, from `/proc/stat` minus the child's own CPU time). Inadmissible runs are kept
  in `raw.csv` with `clean = False` and counted as excluded; fixed-work runs are not affected by host
  load because their evaluation counts are exact.
- Quality ratios are paired per (instance, seed), above one when the arm is better. A 95 % bootstrap
  interval over pairs and an exact two-sided sign test decide the outcome.
- Four arms: the repository's Rust engine (`rko_main`), the repository's C++ v2 engine
  (`rko_v2_cpp`), the upstream C++ 3.0 as shipped (`upstream_v3`), and the decoder-matched control
  `upstream_v3_repo_decoder`, which is the same upstream search with the repository's decoder
  semantics (`-DRKO_DECODER_REPOSITORY`). Four comparisons are reported: each engine against each
  upstream reference. The matched control isolates the search from the decoder.
- Non-inferior: the interval's lower bound is at least 0.99. Superior: the lower bound exceeds one
  and `p < 0.05`. Inferior: the upper bound is below 0.99. Otherwise inconclusive.
- A run whose solution is infeasible or whose reported objective disagrees with the independent
  recomputation is excluded from its pairs and counted.

## Process record

The protocol was committed (`2c80824`) before any measurement. Three changes followed, and each
is disclosed:

- The host-load rule was added after observing heavy contention from other projects on the shared
  host, and before any measured run was collected. The relative-path fix (`087e9cc`) corrected a
  crash of the first attempt, which produced no raw rows.
- Peak memory was first read from `wait4`, which inherits the Python parent's counter and reported
  the parent's memory for every arm. The measurement was switched to GNU `time`, and the study was
  rerun from scratch; only the rerun results are reported.
- The per-instance decisions and the throughput at the largest budget were added after the first
  fixed-work results were read. The preregistered decisions (pooled per family, final budget 20 000)
  are unchanged; the additions are descriptive.

## Limitations

- Decoders differ. Upstream TSP uses cheapest insertion over the three smallest keys; the
  repository decodes a tour by sorting keys. Upstream KP penalises infeasibility with the profit
  sum plus one, the repository with 100 000 per unit of excess. Ratios against the upstream as
  shipped therefore compare algorithm-plus-decoder pairs; the decoder-matched control is the only
  comparison that isolates the search. Feasible KP profits are directly comparable; infeasible
  objectives are not.
- Upstream runs with a time-based Nelder–Mead schedule and time-based restart cycles, so seeded
  trajectories are reproduced only when the search does not depend on timing. The test suite
  checks single-worker reproducibility; any mismatch is reported, not hidden.
- The host is a shared WSL machine. Load is recorded per run from `/proc/stat`, but it is not
  controlled. The counter has a 10 ms resolution, so it is only meaningful for runs of seconds.
- Upstream reads whole-second time limits; equal-time runs therefore use two seconds for every arm.
- The C++ v2 engine and the Rust engine share the repository's decoders, so their comparison
  isolates the search, not the decoder.
