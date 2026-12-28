# Native Intermediate Representation Compilation

> **Scientific/reference scope (Full Rust, 2026-12-28):** Preserve the original revision, hypotheses, measurements, independent oracles and code references below. Python/C++ comparisons and historical authoring paths are isolated research or transition evidence, not active product interfaces. The Rust-only consolidation ([#356](https://github.com/MarcosPTProenca/rko-solver/issues/356)) does not establish new performance or quality claims. See [migration](migration.md).

RKO (Random-Key Optimizer) validates two intermediate representations in Python
and compiles them into native Rust problems:

- `MathModelIR` supports bounded continuous, integer, and binary variables,
  affine constraints, and affine or quadratic objectives.
- `DecoderProgramIR` supports typed scalars, fixed-length scratch arrays, acyclic
  pure functions, bounded loops, conditionals, and explicit violation recording.

Both use the same compilation and verified-solve entry points:

```python
from rko_solver import MathModel, compile_problem, solve_compiled

model = MathModel("bounded_example")
x = model.add_var("x", lower=0.0, upper=10.0)
model.minimize(x)
compiled = compile_problem(model)
outcome = solve_compiled(
    compiled,
    time_limit=5.0,
    algorithms=("SA",),
    n_jobs=1,
    random_state=7,
    max_evaluations=1000,
    verify_oracle=True,
)
```

Native evaluation does not invoke a Python callback. `compile_problem` rejects
raw callables with `TypeError`. Unsupported constructs such as unbounded
non-binary variables, recursion, and unbounded loops fail with named validation
errors. `MathModelOracle` and `DecoderProgramOracle` independently check results
in Python.

## Schema compatibility

The runtime payloads use `MATH_MODEL_IR_SCHEMA_VERSION` and
`PROGRAM_IR_SCHEMA_VERSION`, both currently `1`. Benchmark fixtures use a
separate format: `benchmarks.engines.general_ir_spec` defines math fixture
version `2` and decoder fixture versions `1` and `2`. These versions are not
interchangeable. Production code does not import benchmark modules.

A counted or conditional loop may complete on its last allowed iteration. If
it still needs another iteration after `max_steps`, both evaluators report
`LOOP_LIMIT_EXCEEDED` instead of returning a partial result.

## Qualification

Run both qualification modes from the repository root on an otherwise idle host:

```bash
uv run python -m benchmarks.engines.ir_qualification --mode equal-work --evaluations 3000
uv run python -m benchmarks.engines.ir_qualification --mode equal-time --seconds 2
```

Compare the Python callback and one-worker Rust arms. The two-worker Rust arm
uses a different portfolio and is supplementary. Equal-work mode checks that
both compared arms complete the requested count. Equal-time mode bounds search
time and reports completed counts and measured end-to-end durations, which
include startup outside the search budget.

The C++ arm is `not_applicable`: the pinned C++ reference has no loader or
execution path for either compiled payload. Running Python callbacks through
another engine would not measure equivalent native execution.

The fixed-evaluation run alone does not establish a speedup. Qualification also
requires equal-wall-time evidence on a quiet host, which the matched study below
reports with its limits.

## Hot-path instrumentation

Three probes check the declared hot path of a compiled search. Each carries a positive control, so a
zero count cannot come from a counter that observes nothing.

```bash
uv run python -m benchmarks.runtime.native_hot_path_probe --workers 1 2
cargo run --release -p rko-probe
```

- `benchmarks/runtime/native_hot_path_probe.py` enables `sys.monitoring` around the native entry
  point and counts Python function entries. The control runs the same search with Python decode
  and score callbacks and must show one entry of each per evaluation.
- With the lock counters, the same probe reports `PyEval_SaveThread`, `PyEval_RestoreThread`,
  `PyGILState_Ensure` and `PyGILState_Release` calls inside that window. Build the launcher from
  `benchmarks/runtime/native_probe/` with `gcc`, link it against the interpreter's shared library,
  export its symbols with `-Wl,--export-dynamic` and run the probe module with it. `LD_PRELOAD`
  does not work with the uv interpreter.
- `engines/rust/rko-probe` wraps the system allocator outside `rko-core`, which forbids `unsafe`,
  and counts allocation requests per worker thread for the evaluation region only.

Measured on 512 evaluations per worker count: the control showed 512 decoder and 512 score entries
and 1,537 lock acquisitions at one worker (3,074 at two). The math-model and decoder-program paths
showed zero Python entries and one save/restore pair with zero ensure/release calls. Warmed
evaluation made zero allocation requests per worker at one, two and four workers over 2,048
evaluations. The first evaluation of each worker allocates once for the model path (32 bytes) and
six times for the decoder path (288 bytes), which is the worker's scratch buffers.

These results cover the facility model and the tour decoder, with the lock probe run at one and
two workers. They do not cover the full search loop's allocations or other workloads.

## Matched Python and Rust study

`benchmarks/engines/ir_matched_study.py` pairs a Python reference arm with a native arm per
workload and seed. Each arm is a fresh process pinned to one logical CPU, arm order alternates,
and every incumbent is verified by an independent oracle after timing. Rows tagged contaminated
(CPU pressure, sibling hardware-thread load, or a low CPU-to-wall ratio) stay in the file and are
excluded from timing medians, and failed pairs are counted.

```bash
uv run python -m benchmarks.engines.ir_matched_study run 4 5 /tmp/matched.jsonl
uv run python -m benchmarks.engines.ir_matched_study summary /tmp/matched.jsonl
```

The raw rows of the reference measurement are in
`benchmarks/references/ir-matched-local-1-707fd99.jsonl` (160 rows, 80 pairs, no failed arm,
every arm feasible and oracle-verified) with `.meta.json` for the host and thresholds. It ran on a
shared WSL2 host, one worker, simulated annealing, 2,000 evaluations for fixed work and 0.6 seconds
for fixed time. Contaminated pairs were 22 of 80 and are excluded below.

| Workload | Clean fixed-work pairs | Median Python/Rust solve time | Clean fixed-time pairs | Median Rust/Python evaluations |
| --- | ---: | ---: | ---: | ---: |
| Facility (math model) | 8 | 24.4× | 5 | 287.8× |
| Scheduling | 7 | 29.2× | 8 | 57.6× |
| TSP fixture | 7 | 34.9× | 5 | 66.0× |
| TSP independent | 9 | 44.8× | 9 | 65.7× |

Quality: scheduling and both TSP workloads tied in every clean pair. Facility favored Rust in 5 of 8
fixed-work pairs and Python in 3, and Rust in all 5 fixed-time pairs. The arms are the Python
callback path and a Python reference interpreter, not the C++ backend or a just-in-time-compiled
Python path. The run is not a quiet-host result, so it supports no unconditional speedup claim.

The original lot-sizing model uses exact inventory-balance equalities. Rust
and the independent checker agree on a known feasible assignment and on
violations in both directions. Searching with inventory as a separate key
coordinate can still return an infeasible incumbent.

An equivalent formulation substitutes cumulative production minus cumulative
demand for each inventory variable, retaining its bounds and holding cost.
The native search test uses five fixed seeds with no supplied feasible plan,
reconstructs the inventory of each returned plan, and verifies feasibility and
objective against the original model. This is explicit reformulation, not an
automatic equality repair or a relaxation of the original rows.

## Thread isolation

Worker isolation is tested in both languages. Rust tests run one, two and four workers over a
shared compiled model and decoder. Python tests do the same through `evaluate` from threads. The
Rust test `clears_decoder_scratch_after_runtime_error` failed (panic at
`vm/expressions.rs:116`) when the scratch reset in `VmScratch::prepare` was removed, and passes
with it.
