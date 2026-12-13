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
- **Performance status:** Slice 1 establishes end-to-end correctness, zero-GIL native execution,
  and differential parity against the Slice 0 reference oracle. Throughput and equal-wall-time
  comparisons belong to later qualification work; see [the architecture decision record](declarative-decoder-adr.md),
  [native engine behavior](native.md), and [current development limits](status.md).
