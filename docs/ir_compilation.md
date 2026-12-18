# Native Intermediate Representation Compilation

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
requires equal-wall-time evidence on a quiet host. No interpreter-lock or
per-evaluation allocation claim is made here.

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
