# Declarative decoder compiler (experimental, Slice 1 and Slice 2)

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
| Multi-period horizon (`K > 1`), windows (`w`), precedence (`u`) | Unsupported | Deferred follow-up issue |
| Dynamic multi-pass re-sorting (`ngc`, `hd`), modality ratio `rho`, minimum hours `H[c]` | Unsupported | Deferred follow-up issue |

## Explicit unsupported capabilities and failure behavior

- Calling Python callables in predicates/filters (`decoder.filter_candidates(lambda ...)`), passing
  non-`"rust"` targets (`compile(data, target="python")`), binding `"composite"` costs on IR v1,
  mixing `allow_capacity_overflow=True` with `capacity_fits`, or passing booleans as integers
  fail immediately with `ValueError` rather than falling back to Python execution.
- See [the architecture decision record](declarative-decoder-adr.md),
  [native engine behavior](native.md), and [current development limits](status.md) for context
  on measurement boundaries (throughput benchmarking belongs to Slice 3).
