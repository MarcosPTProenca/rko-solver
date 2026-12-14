# Declarative decoder compiler (experimental, Slice 1)

!!! note "Experimental capability (Issue #208, Slice 1)"
    This guide documents the Slice 1 minimum viable declarative decoder pipeline.
    It compiles a restricted typed IR v1 assignment decoder to Rust and does not yet
    support general mathematical expressions, bounded loops, or multi-family benchmarks.

The declarative decoder compiler lets you describe a deterministic random-key decoder in
Python, validate it into a versioned intermediate representation (`schema_version = 1`),
transfer immutable instance buffers once into Rust, and solve it through `RKO(..., engine="rust")`
with zero Python callbacks or GIL acquisition during candidate evaluation.

## Minimal end-to-end example

```python
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import RKO

data = DecoderData.from_arrays(
    demands=[1, 1, 1],
    capacities=[2, 1],
    eligibility_offsets=[0, 2, 3, 4],
    eligibility_ids=[1, 0, 1, 0],
    costs=[10.0, 25.0],
)

decoder = Decoder.define(key_layout={"priority": 3})
order = decoder.sort("entities", by=decoder.keys("priority"))
assignments = decoder.assign(
    order,
    candidates="eligibility",
    policy="first_feasible",
    capacity="capacities",
    demand="demands",
)
decoder.minimize(decoder.assignment_cost(assignments, "costs"))

program = decoder.compile(data, target="rust")
result = RKO(
    program,
    engine="rust",
    algorithms=["ILS"],
    random_state=42,
).solve(10)
decoded = program.decode(result.keys)
assert result.engine == "rust"
assert decoded.feasible
```

You can also run the packaged CLI script directly from the repository root:

```bash
uv run python examples/declarative_decoder.py
```

## Supported IR v1 capabilities

- **Immutable instance data (`DecoderData.from_arrays`):** Copies and freezes 1-D integer
  `demands` (`int64`), `capacities` (`int64`), CSR `eligibility_offsets` / `eligibility_ids`
  (`uint32`), and non-negative finite `costs` (`float64`). Booleans, NaN/Inf, negative entries,
  and out-of-bounds CSR structures raise `ValueError`.
- **Contiguous key layout (`Decoder.define`):** Partitions `[0, dimension)` into named
  non-overlapping random-key slices.
- **Deterministic sorting (`Decoder.sort`):** Orders `0..entity_count` deterministically by ascending
  `(key, entity_id)`, treating `-0.0` and `+0.0` identically under deterministic tie-breaking.
- **Greedy CSR assignment (`Decoder.assign`):** Scans each entity's CSR candidate row in order
  and assigns the first resource with `remaining[r] >= demand[e]`, recording `UNASSIGNED = -1`
  when no candidate fits.
- **Explicit cost modes (`Decoder.assignment_cost`):** Supports `"per_assignment"` (linear sum
  of `costs[r]` per assigned entity) and `"fixed_activation"` (sum of `costs[r]` once per
  distinct resource with at least one assigned entity), plus explicit `infeasibility_penalty`
  applied per unassigned entity (`score = objective + penalty * unassigned_count`).
- **Native Rust execution (`target="rust"`):** Transfers validated buffers once through
  `CompiledDecoderProblem` and runs across all RKO metaheuristics using thread-local scratch
  buffers with zero per-evaluation heap allocation or Python callbacks.

## Explicit unsupported capabilities and failure behavior

Slice 1 fails explicitly with `ValueError` rather than falling back silently to Python
callbacks or discarding unsupported constraints:

- **Unsupported execution targets:** `decoder.compile(data, target="python")` raises
  `ValueError`. Passing a compiled `program` to `RKO(program, engine="python")` (or omitting
  `engine="rust"` / `"cpp"` / `"auto"`) raises `ValueError`.
- **Unsupported assignment policies and buffers:** Any `policy` other than `"first_feasible"` or
  unknown buffer names raise `ValueError`.
- **Unsupported IR operations and control flow:** Arbitrary Python functions/AST compilation,
  general mathematical model expressions, `group` / `split` operators, compatibility predicates,
  bounded `for`/`while` loops, conditional branching, and `Incremental` delta evaluation are not
  implemented in Slice 1.
- **Performance status:** Slice 1 established end-to-end correctness, zero-GIL native execution,
  and differential parity against the Slice 0 reference oracle. Slice 3 runtime optimizations
  and controlled qualification results are summarized below; see
  [the architecture decision record](declarative-decoder-adr.md),
  [native engine behavior](native.md), and [current development limits](status.md).

## Runtime optimization and qualification (Slice 3)

### Profiled hot-path optimizations

Profiling Slice 1 revealed two main sources of avoidable work, both optimized without changing
tie-breaking, floating-point summation order, or search algorithms:

1. **Contiguous sortable key packing in Rust (`rko-core/src/decoder/runtime.rs`):** Replaced
   indirect float-slice comparisons inside `sort_unstable_by` with an IEEE-754 order-preserving
   `(sortable_key(key), entity_id)` tuple (`Vec<(u64, u32)>`) reused in thread-local scratch.
   Canonicalizing `key + 0.0` before bit-flipping guarantees `-0.0` and `+0.0` map to identical
   keys and tie-break deterministically by ascending `entity_id`.
2. **Zero-copy Python-to-Rust `evaluate()` (`rko-py/src/decoder.rs`, `src/rko_solver/declarative/program.py`):**
   Added `CompiledDecoder::evaluate_checked` (no `DecodedAssignment` heap allocations), borrowed
   contiguous `PyReadonlyArray1<f64>` slices directly in PyO3, and avoided Python list
   materialization in `_prepare_keys` for already-contiguous 1-D `float64` arrays. Direct Python
   `evaluate()` CPU time dropped 5.6×–11.9× (`10.88 → 1.95 µs` on `small_fixed_24x8`;
   `101.46 → 8.54 µs` on `large_linear_250x50`) with ~0.4–1.2 B/eval Python heap delta.

### Controlled benchmark matrix and methodology

- **Harness:** `benchmarks/engines/declarative_decoder_study.py` using
  `benchmarks/measurement/paired.py` (interleaved paired seed ordering, 95% geometric-mean
  bootstrap CIs, exact two-sided sign test, `/proc/stat` busy fraction).
- **Instances:** 5 deterministic CSR assignment instances (`small_fixed_24x8`,
  `medium_linear_80x20`, `medium_fixed_80x20`, `large_linear_250x50`, `large_fixed_250x50`)
  spanning both `per_assignment` and `fixed_activation` modes, 10 paired seeds (`0..9`), SA
  single-worker comparisons, plus 1/2/4-worker native scaling (`SA`, `ILS`, `VNS`, `BRKGA`).
- **Matched arms:** `python_callbacks_python`, `python_callbacks_rust`, `declarative_rust`,
  `numba_rust`, and `native_c_objective_rust` (`cc -O2` + `ctypes`). `cpp_reference` is recorded
  as `not_equivalent` because its built-in problems do not match the CSR assignment fixture.
- **Reference data:** `benchmarks/references/declarative_decoder_slice3_reference.json`
  (WSL2 Linux, Python 3.12.14, NumPy 2.5.4, Numba 0.68.1; shared host with median busy fraction
  0.45–0.925).

### Equal-work paired speedups (`other / declarative_rust`, 10/10 equal-work pairs)

| Instance | vs `python_callbacks_python` | vs `python_callbacks_rust` | vs `numba_rust` | vs `native_c_objective_rust` | Startup: Decl vs Numba |
| --- | --- | --- | --- | --- | --- |
| `small_fixed_24x8` | **8.57×** `[7.75, 9.59]`, p=0.002 | **5.58×** `[5.12, 6.13]`, p=0.002 | 0.96× `[0.90, 1.01]`, p=0.344 (inconclusive) | 1.05× `[1.00, 1.10]`, p=0.109 | 0.0018 s vs 3.45 s |
| `medium_linear_80x20` | **13.64×** `[9.55, 19.93]`, p=0.002 | **9.94×** `[8.18, 12.39]`, p=0.002 | 1.05× `[0.89, 1.27]`, p=1.000 (inconclusive) | 1.20× `[0.88, 1.76]`, p=1.000 | 0.0027 s vs 1.29 s |
| `medium_fixed_80x20` | **15.91×** `[11.40, 21.67]`, p=0.002 | **14.02×** `[11.04, 18.28]`, p=0.002 | **1.74×** `[1.24, 2.59]`, p=0.021 | 1.72× `[1.23, 2.38]`, p=0.109 | 0.0594 s vs 28.80 s |
| `large_linear_250x50` | **17.70×** `[12.77, 26.30]`, p=0.002 | **11.41×** `[9.77, 13.06]`, p=0.002 | 1.21× `[1.09, 1.35]`, p=0.109 | **1.90×** `[1.68, 2.15]`, p=0.002 | 0.0039 s vs 3.87 s |
| `large_fixed_250x50` | **15.20×** `[11.85, 19.60]`, p=0.002 | **9.92×** `[7.55, 13.13]`, p=0.002 | 1.20× `[1.02, 1.40]`, p=0.109 | 1.48× `[1.19, 1.86]`, p=0.109 | 0.0060 s vs 6.67 s |

### Equal-wall-time quality (0.3 s) and multi-worker scaling

- **Oracle parity:** 100% of returned incumbents across all arms, seeds, and 1/2/4-worker runs
  matched the independent Python oracle within `1e-9`.
- **Fixed-wall-time quality:** On `large_linear_250x50`, `declarative_rust` found the best
  feasible objective (`13839.30` vs `13865.26` Numba, `13925.42` C-ABI, `14094.20` Python). On
  `medium_fixed_80x20`, `declarative_rust`, `numba_rust`, and `native_c_objective_rust` reached
  `1283.28` with 100% feasibility, whereas `python_callbacks_python` had 80% feasibility and
  `python_callbacks_rust` stopped at `1323.46`. Caveat: on `medium_linear_80x20`,
  `declarative_rust` had 90% feasibility (9/10 seeds feasible within 0.3 s) versus 100% for
  `numba_rust`.
- **Multi-worker scaling (1, 2, 4 native workers):** Throughput scaled `2.88×–8.24×` from 1 to 4
  workers with flat peak RSS (~176–181 MiB, `< 3 MiB` growth) and 100% parity. Super-linear
  scaling ratios on `small_fixed_24x8` and `medium_linear_80x20` reflect shared-host contention
  during 1-worker baselines (`cpu_util` 0.32–0.69) and must not be read as super-linear hardware
  efficiency.

### Decision and VISION alignment

- **Qualification decision:** **Keep experimental (opt-in `rko_solver.declarative`).** Do **not**
  change the default `RKO` backend (`engine="python"`) or add automatic declarative selection.
- **Rationale:**
  1. Strong, statistically significant equal-work speedups over Python callbacks (`5.6×–17.7×`)
     and 2–3 orders of magnitude lower startup latency than Numba JIT (`2–60 ms` vs `1.3–28.8 s`)
     validate the zero-GIL Rust IR architecture.
  2. Steady-state solve speed versus `numba_rust` is inconclusive on small/medium linear instances
     (`0.96×–1.05×`), and all runs were measured on a loaded WSL2 host (`host_busy_median`
     `0.45–0.925`).
  3. Per `VISION.md` and the #208 scope correction, the current IR v1 covers only the restricted
     CSR assignment subset; default backend promotion requires quiet-host evidence across general
     Mathematical Model IR and Decoder Program IR workloads.
