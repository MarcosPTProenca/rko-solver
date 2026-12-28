# Declarative decoder compiler (experimental, Slice 1 and Slice 2)

> **Full Rust product transition (2026-12-28):** Retain existing native IR semantics and VM; the Python builder is not a planned active product interface. The final migration is tracked in [#357](https://github.com/MarcosPTProenca/rko-solver/issues/357). See [native CLI](native-cli.md) and [migration](migration.md). This note does not assert that legacy code has already been removed.

!!! note "Experimental capability (Issue #208, Slice 1 + Slice 2)"
    This guide documents the experimental typed declarative decoder compiler for schema versions
    `1` and `2`. It compiles typed predicates, candidate filtering, greedy assignment, compatible
    grouping, capacity splitting, and separated objective reduction to Rust without runtime Python
    callbacks. Multi-period horizons, cross-period precedence graphs, dynamic multi-pass priority
    heuristics, and general AST/Python loop translation remain outside Slice 2 scope.

The declarative decoder compiler lets you express deterministic random-key decoders in Python,
validate them into a versioned intermediate representation (`schema_version = 1` or `2`), transfer
immutable instance buffers once into Rust, and solve them through `RKO(..., engine="rust")` with
zero Python callbacks, zero per-evaluation allocations, and zero GIL acquisition during search.

## Slice 1 minimal assignment example (`schema_version = 1`)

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

## Slice 2 grouped & split planning example (`schema_version = 2`)

```python
from rko_solver import CostSpec
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import GroupConfig
from rko_solver import IntervalTable
from rko_solver import RKO
from rko_solver import RelationCsr

data = (
    DecoderData.from_arrays(
        demands=[3, 3, 2],
        capacities=[6, 6],
        eligibility_offsets=[0, 2, 4, 6],
        eligibility_ids=[0, 1, 0, 1, 0, 1],
        costs=[1.0, 2.0],
    )
    .with_entity_attributes({"group_key": [10, 10, 20], "owner": [0, 1, 0]})
    .with_resource_attributes({"open": [1, 1]})
    .with_resource_capacities({"sub_caps": [4, 4], "max_groups": [2, 1], "max_splits": [2, 2]})
    .with_resource_costs({"open_hours": [10.0, 20.0], "sub_hours": [3.0, 5.0]})
    .with_relations(
        {
            "compat": RelationCsr.from_pairs(
                domain="entity_entity", row_count=3, pairs=[(0, 1)], symmetric=True
            )
        }
    )
    .with_resource_intervals({"slots": IntervalTable.from_arrays(starts=[0, 2], ends=[2, 4])})
)

dec = Decoder.define(key_layout={"priority": 3})
order = dec.sort("entities", by=dec.keys("priority"))
cand = dec.filter_candidates(dec.eq("resource", "open", 1))
grp = dec.group_compatible(
    order,
    candidates=cand,
    predicate=dec.all_of(
        dec.compatible("compat", mode="forbid"),
        dec.same_attribute("group_key"),
        dec.no_time_conflict("slots", owner="owner"),
    ),
    config=GroupConfig(capacity="capacities", max_groups="max_groups"),
)
splits = dec.split_by_capacity(grp, sub_capacity="sub_caps", max_splits="max_splits")
dec.minimize(
    dec.reduce_cost(
        splits,
        CostSpec(
            mode="composite",
            per_assignment="costs",
            activation="open_hours",
            split_activation="sub_hours",
            infeasibility_penalty=1000.0,
        ),
    )
)
program = dec.compile(data, target="rust")
decoded = program.decode([0.1, 0.2, 0.3])
assert program.schema_version == 2
assert decoded.feasible
assert decoded.activation_cost == 51.0
res = RKO(program, engine="rust", algorithms=["ILS"], random_state=42, max_evaluations=200).solve(5)
assert res.engine == "rust"
```

Runnable CLI examples from the repository root:

```bash
uv run python examples/declarative_decoder.py
uv run python examples/academic_planning_decoder.py
```

## Supported Slice 1 and Slice 2 capabilities

- **Immutable instance tables (`DecoderData`):** Supports v1 arrays (`demands`, `capacities`,
  CSR `eligibility_*`, `costs`) plus v2 `.with_entity_attributes`, `.with_resource_attributes`,
  `.with_resource_capacities`, `.with_resource_costs`, `.with_relations` (`RelationCsr`), and
  `.with_resource_intervals` (`IntervalTable`). Booleans, NaN/Inf, negative costs/capacities,
  and unsorted CSR target rows fail eagerly with `ValueError`.
- **Typed native predicates (`PredicateBuilderMixin`):**
  - Equality & set membership: `attr_eq(entity_attr, resource_attr)`, `eq(subject, attr, value)`,
    and sorted constant `in_set(subject, attr, values)`.
  - Compatibility relations: `compatible(relation, mode="allow"|"forbid")` over `entity_resource`
    (in `filter_candidates`) or symmetric `entity_entity` (in `group_compatible`).
  - Group uniformity: `same_attribute(attr, when=...)` requiring members to share `attr` with
    their group head unconditionally or when a static resource predicate `when` holds.
  - Resource feasibility: `capacity_fits(capacity, demand="demands")` and non-overlapping
    half-open intervals `no_time_conflict(intervals, owner=..., resource_owner=...)`.
  - Conjunctions: `all_of(...)` combining arbitrary flat or nested trees natively.
- **Structured operators:**
  - `filter_candidates`: chained native CSR filtering without allocation during search.
  - `assign`: hard (`first_feasible`) or soft (`first_feasible_soft_capacity`) greedy assignment
    over primary or named capacity buffers.
  - `group_compatible`: deterministic compatible grouping enforcing predicates, capacity, and
    optional `max_groups`, with optional two-pass `allow_capacity_overflow` tracking exact overflow.
  - `split_by_capacity`: deterministic sub-group splitting bounded by `sub_capacity` and optional
    `max_splits` (recording split capacity violations cleanly without dropping members).
- **Separated objective & witness (`CostSpec`, `DecodedAssignment`):** Separates
  `per_assignment_cost`, unique group/split `activation_cost` (shared hours counted once per opened
  group and split, never per entity), `unassigned_count`, `capacity_violation`, `feasible`,
  unpenalized `objective`, and penalized search `score`.

## Academic reference support matrix (reduced fixture, not full notebook parity)

`examples/academic_planning_decoder.py` demonstrates a **reduced single-period academic
class-planning fixture** (`AcademicFixture`) verified against an independent Python oracle
(`reference_decode_academic`). It does **not** claim parity with the full external CP-SAT / MIP
notebook across multi-period or heuristic extensions:

| Model constraint or objective term | Slice 2 status | Scope / diagnostic note |
| :--- | :--- | :--- |
| Cohort content match, open offers, modalities | Supported | Native `filter_candidates` with `attr_eq`, `eq`, `in_set` |
| Campus eligibility & pairwise brand exclusion | Supported | Native CSR `compatible(..., mode="allow"|"forbid")` |
| Conditional in-person campus & live shift uniformity | Supported | `same_attribute(..., when=...)` on `group_compatible` |
| Cohort personal weekly time-slot conflict | Supported | `no_time_conflict(..., owner="cohort_group")` |
| Classroom capacity & breakout sub-room splitting | Supported | `group_compatible` + `split_by_capacity` |
| Separated shared offer hours + material cost | Supported | `CostSpec(mode="composite")` without double-counting |
| General 5-level `(E,F,L,B,S)` join penalty ladder | Partial | Single guarded `same_attribute` rules instead of `theta` ladder |
| Break count floor/ceiling (`A'`) and `beta` overrides | Partial | Static per-split activation cost and overflow penalty |
| Soft classroom capacity toggle | Partial | Global soft overflow pass vs entity-level override policy |
| Multi-period horizon (`K > 1`) and per-entity period windows (`w`) | Supported for `assign` | `PeriodHorizon` expands `(resource, period)` pairs into virtual resources; see below |
| Cross-entity precedence (`u`) | Unsupported | Deferred; needs a period-ordering rule, see below |
| Dynamic multi-pass re-sorting (`ngc`, `hd`), modality ratio `rho`, minimum hours `H[c]` | Unsupported | Deferred follow-up issue |

## Multi-period horizons through virtual resources (PR A, issue #208)

`rko_solver.declarative.PeriodHorizon` models `K` periods without a schema change. Each pair
`(resource r, period k)` becomes one virtual resource with identifier `k * R + r`, so ascending
identifiers equal lexicographic `(period, resource)` order. An entity's eligibility row expands to
every eligible `(r, k)` whose period lies in the entity's inclusive window.

```python
from rko_solver.declarative import PeriodHorizon

horizon = PeriodHorizon.from_arrays(capacities=[[1, 1], [1, 1]], costs=[[1.0, 1.0], [2.0, 2.0]])
data = horizon.expand(
    demands=[1, 1],
    eligibility_offsets=[0, 2, 3],
    eligibility_ids=[0, 1, 0],
    window_start=[0, 1],
    window_end=[1, 1],
)
# compile `data` as usual; decode with horizon.decode(decoded.assignments) -> (period, resource)
```

Semantics and limits:

- Capacity is per `(resource, period)`. A demand consumes only the pair it was assigned to.
- An empty window (`start > end`) or a window outside `[0, K)` raises `ValueError`.
- Entities with no expanded candidate remain unassigned and count against `feasible`.
- Timeline conflicts (`no_time_conflict`) are checked per virtual resource, so intervals are not
  compared across different periods. Do not attach resource intervals to a period horizon.
- `group_compatible` is not period-aware in this PR. A group that spans periods has no defined
  activation cost, so grouping with a horizon is not supported.
- Precedence between entities is not represented. An assignment cannot require one entity to be
  placed in an earlier period than another.

## Explicit unsupported capabilities and failure behavior

- Calling Python callables in predicates/filters (`decoder.filter_candidates(lambda ...)`), passing
  non-`"rust"` targets (`compile(data, target="python")`), binding `"composite"` costs on IR v1,
  mixing `allow_capacity_overflow=True` with `capacity_fits`, or passing booleans as integers
  fail immediately with `ValueError` rather than falling back to Python execution.
- See [the architecture decision record](declarative-decoder-adr.md),
  [native engine behavior](native.md), and [current development limits](status.md) for context
  on measurement boundaries. Slice 3 runtime optimizations and controlled qualification results
  are summarized below.

## Runtime optimization and qualification (Slice 3)

### Profiled hot-path optimizations

Profiling Slice 1 revealed two main sources of avoidable work, both optimized without changing
tie-breaking, floating-point summation order, or search algorithms:

1. **Contiguous sortable key packing in Rust (`rko-core/src/decoder/ops.rs`, `scratch.rs`):**
   Replaced indirect float-slice comparisons inside `sort_unstable_by` with an IEEE-754
   order-preserving `(sortable_key(key), entity_id)` tuple (`Vec<(u64, u32)>`) reused in
   thread-local scratch. Canonicalizing `key + 0.0` before bit-flipping guarantees `-0.0` and
   `+0.0` map to identical keys and tie-break deterministically by ascending `entity_id`.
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
