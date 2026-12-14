# Native IR Compilation (`MathModelIR` & `DecoderProgramIR`)

RKO provides two general, versioned, statically validated Intermediate Representations (IRs) that compile once from Python into lock-free Rust problems (`rko_solver._native`), eliminating Python callbacks and GIL contention during portfolio search:

1. **`MathModelIR` (`MathModel` -> `CompiledMathModel`)**: Typed algebraic modeling for bounded continuous, integer, and binary linear/MILP formulations, reusing `CompiledLinearModel` validation and sparse CSR evaluation in Rust.
2. **`DecoderProgramIR` (`DecoderProgramBuilder` -> `CompiledDecoderProgram`)**: A general, typed, bounded constructive decoder programming language with local scalars (`f64`/`i64`/`bool`), fixed-length mutable scratch arrays, acyclic pure helper functions, bounded `for_range`/`while_bounded` loops, conditionals, explicit feasibility violation recording, and reusable native kernels (`sort_key_indices`, `sort_by_score`, `argmin_masked`).

Both IRs share a unified compilation and verified-solve boundary:

```python
from rko_solver import compile_problem, solve_compiled

compiled = compile_problem(model_or_program)
outcome = solve_compiled(
    model_or_program,
    time_limit=5.0,
    algorithms=("SA", "ILS"),
    n_jobs=2,
    random_state=7,
    max_evaluations=1000,
    verify_oracle=True,
)
```

## Safety & No Silent Fallback Guarantees

- **Explicit unsupported diagnostics**: Non-linear variable products, unbounded domains, non-finite constants, recursive pure functions (`UNSUPPORTED_RECURSION`), unbounded loops (`UNSUPPORTED_UNBOUNDED_LOOP`), and arbitrary Python callbacks fail explicitly at compile time.
- **No silent callback fallback**: `compile_problem` raises `TypeError` for raw Python callables instead of silently wrapping them in GIL-bound callbacks.
- **Independent Python Oracles**: Both `MathModelOracle` and `DecoderProgramOracle` execute the frozen IR independently in pure Python for differential parity verification against Rust.
- **Zero per-evaluation heap allocation in Rust**: `CompiledMathModel` and `CompiledDecoderProgram` reuse thread-local scratch buffers across evaluations and run lock-free across worker threads.

## Reproducible Qualification Measurements

Run the qualification benchmark from the repository root:

```bash
PYTHONPATH=. uv run python benchmarks/ir_qualification.py
```

Reference measurement (`max_evaluations=3000`, `seed=208`, Linux x86_64, release build):

| Workload | IR | Compile (ms) | Py (eval/s) | Rust 1w (eval/s) | Rust 2w (eval/s) | Speedup (1w/Py) | Scaling (2w/1w) | Feasible | Oracle |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| Facility Location (MathModelIR) | `math_model` | 9.52 | 3,374 | 197,465 | 681,317 | 58.5x | 3.45x | True | True |
| TSP + Adjacent Swap (DecoderProgramIR) | `decoder_program` | 1.07 | 1,114 | 48,978 | 64,619 | 44.0x | 1.32x | True | True |
| Capacitated Scheduling (DecoderProgramIR) | `decoder_program` | 0.76 | 674 | 35,760 | 41,464 | 53.0x | 1.16x | True | True |

Notes on limitations and scaling:
- On short fixed-evaluation runs (3,000 evaluations per algorithm, ~40–70 ms wall clock), `DecoderProgramIR` 2-worker throughput scaling (`1.16x`–`1.32x`) is bounded by fixed portfolio thread startup and pool synchronization overhead relative to the sub-100ms search window; longer budgets amortize startup overhead.
- `MathModelIR` currently supports bounded linear objectives and ranged linear constraints (continuous, integer, binary); nonlinear expressions are rejected explicitly at build time.
- `DecoderProgramIR` enforces explicit positive `max_steps` on all loops, finite `max_fuel`, and acyclic pure functions; dynamic heap allocation and recursion are intentionally excluded to preserve determinism and lock-free zero-allocation execution.
