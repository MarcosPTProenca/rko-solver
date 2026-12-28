# General Mathematical Model & Programmable Decoder IR Specification and ADR (PR 0, #208)

> **Scientific/reference scope (Full Rust, 2026-12-28):** Preserve the original revision, hypotheses, measurements, independent oracles and code references below. Python/C++ comparisons and historical authoring paths are isolated research or transition evidence, not active product interfaces. The Rust-only consolidation ([#357](https://github.com/MarcosPTProenca/rko-solver/issues/357)) does not establish new performance or quality claims. See [migration](migration.md).

- **Status:** Proposed (Issue #208, PR 0).
- **Date:** 2026-12-13
- **Base revision:** `fab39b252525f7846284185f9a2229ec9b3874cf` (`origin/main`, post-PR #211 merge)
- **Vision alignment verdict:** Aligns with [the approved project vision](https://github.com/MarcosPTProenca/rko-solver/blob/main/VISION.md#declarative-decoders-and-compilation-independent-execution) (`Declarative decoders and compilation-independent execution`, merged via PR #209): optional typed declarative contracts, inspectable domain-neutral IR, explicit failures without silent Python fallback, reuse of `rko-core` search and `from_model` contracts, and reproducible multi-family baseline evidence preceding any promotion or speedup claim.

## Context and Issue Boundaries

Under the 2026-12-12 scope correction on Issue #208, RKO targets **general mathematical optimization expressible in the supported modeling and decoder IRs**, rather than a fixed assignment-only DSL or hardcoded academic domain. PR 0 formalizes the language contract, capability/unsupported matrices, four-family golden oracles, and reproducible multi-backend baseline without adding new solver runtime behavior.

| Issue / Doc | Ownership boundary |
| --- | --- |
| **#158** (`from_model` native evaluation) | Owns Rust `LinearModelProblem` evaluation of compiled bounded linear models from `RKO.from_model` (`PR 1`). `GeneralIRValidator` does not introduce a second LP/MILP parser. |
| **#170** (Numba structured decoder) | Retained as an official compiled control and escape-hatch backend alongside C-ABI `NativeObjective` (#169). |
| **#116** (Stateful `Incremental`) | Owns optional delta-evaluation trait `rko_core::problem::Incremental`; future declarative delta support must reuse it rather than invent a parallel delta protocol. |
| **#190** (Phenotype diagnostics) | Owns phenotype redundancy and landscape diagnostics; PR 0 adds no competing diagnostic harness. |
| **#102 / #192** (Modeling & roadmap) | Govern modeling qualification and scientific priority order; PR 0 makes no backend promotion or speedup claim. |
| [Slice 0 ADR](declarative-decoder-adr.md) & [Slice 1 guide](declarative-decoder.md) | Slice 0 (`PR #210`) pinned the CSR assignment fixture and `rko-core::decoder` scratch layout; Slice 1 (`PR #211`) shipped v1 (`sort_entities`, `assign_first_feasible`, `reduce_cost`) on Rust. |

## Architectural Decisions (PR 0 ADR)

### 1. Strict Separation of Two Complementary IR Layers

**Decision:** Keep **Mathematical Model IR** (`MathModelSpec`, *what* to optimize) strictly separate from **Decoder Program IR** (`DecoderProgramSpec`, *how* random keys decode into candidate phenotypes and scores), connected only through explicit boundary validation (`GeneralIRValidator.validate_boundary`).

```text
Mathematical Model IR (what)                   Decoder Program IR (how)
- Typed variables (binary/integer/continuous)  - Contiguous KeySliceDecl over [0, dim)
- Closed finite bounds                         - Static per-worker ScratchDecl (f64/i64/u32/bool)
- Affine & bounded quadratic terms             - Acyclic PureFunctionDecl (3-color DFS checked)
- Linear/quadratic constraints (<=, >=, ==)    - Bounded for_bounded / while_bounded / if_branch
- Reuses RKO.from_model / #158 (no 2nd parser) - v1 kernels + v2 control flow + explicit max_fuel
                     \                                  /
                      +--> Independent Original-Model <--+
                           & Phenotype Verifier (Oracle)
```

**Rationale:** Mathematical problem structure does not automatically yield a high-quality random-key decoder, and constructive decoding heuristics should not duplicate mathematical constraint verification. Keeping both layers separate lets `PR 1` reuse `from_model` / `#158` while `PR 2` lowers bounded `DecoderProgramSpec` programs onto `rko-core`.

### 2. Model/Decoder Boundary and Verifier Ownership

- `MathModelSpec` ownership stays anchored in `rko_solver.modeling` (`RKO.from_model` + `LinearCompiler`), never duplicating Pyomo/PuLP/MathOpt extractors or embedding CP-SAT.
- `DecoderProgramSpec` ownership belongs to `rko_solver.declarative`, compiling strictly to `target="rust"` (`schema_version` 1 or 2 additive superset of Slice 1 v1).
- Every candidate incumbent returned by any backend must pass an **independent Python original-model and phenotype oracle** (`FamilyOutcome`) that separates original `objective` and `feasible` status from penalized search `score` and records explicit `violations`.

### 3. Numerical Semantics, Determinism, and Bounded Execution

- **Types & bounds:** `f64` real scalars, `i64` integer counters/demands/capacities, `u32` entity/resource indices (`UNASSIGNED = -1` in Python, `u32::MAX` in Rust), `bool`, dense arrays, CSR adjacency lists (`offsets`, `targets`), and static `ScratchDecl` buffers. Booleans (`bool`, `numpy.bool_`) are rejected by numeric extractors; `NaN`/`Inf` constants or bounds fail at compile time with `UNSUPPORTED_NON_FINITE`.
- **Deterministic tie-breaking:** Ordering over keys uses ascending `(key, stable_id)` treating `-0.0` and `+0.0` as equal (`-0.0 == +0.0`), breaking ties solely by ascending entity ID.
- **Termination & memory bounds:** All loops (`for_bounded`, `while_bounded`) require `0 < max_steps <= max_fuel`; function calls require acyclic static call graphs (`UNSUPPORTED_RECURSION` on direct or mutual cycles); total worst-case static step budget must not exceed `max_fuel` (`FUEL_EXCEEDED`). Native hot paths use fixed-capacity thread-local scratch with zero per-evaluation heap allocation.

### 4. First-Class Compiled Extension Escape Hatch ABI

Models requiring semantics beyond current IR expressivity (`UNSUPPORTED_*`) route explicitly through existing compiled extension contracts rather than hidden Python callbacks:

- `@numba.njit` / `numba.cfunc` (`rko_solver.Numba`, no global dicts) for user-compiled machine code;
- C-ABI shared libraries (`rko_solver.NativeObjective`) exporting `double fn(const double *keys, long n)`;
- Native Rust `rko_core::Problem` (+ optional `rko_core::problem::Incremental` per `#116`).

## Declarative Coverage Matrix and Explicit Unsupported Matrix

Implemented and validated in `benchmarks/engines/general_ir_spec.py` (`COVERAGE_MATRIX`, `UNSUPPORTED_CONSTRUCTS`) and `benchmarks/engines/general_ir_validator.py`:

| Layer | Construct | Status (PR 0) | Owner | Diagnostic code | Scope / Notes |
| --- | --- | --- | --- | --- | --- |
| `math_ir` | `bounded_linear_vars_and_rows` | `supported_python_and_planned_pr1` | `#102/#158` | `NONE` | Reuses `RKO.from_model` + `LinearCompiler`; native handoff in `#158`. |
| `math_ir` | `bounded_quadratic_terms` | `supported_objective_pr8` | `#208` | `LOWERED_PR8_OBJECTIVE` | Quadratic objective terms `c·x_i·x_j` (including squares) over bounded variables are lowered natively and verified by `MathModelOracle`. Quadratic constraints are not expressible: products of variables in constraints raise `UNSUPPORTED_NONLINEAR_EXPR`. |
| `math_ir` | `unbounded_vars_or_general_minlp` | `unsupported` | `#208` | `UNSUPPORTED_GENERAL_MINLP` | Open bounds, trig/transcendental ops, and CP-SAT globals fail explicitly. |
| `decoder_ir` | `sort_assign_reduce_v1` | `supported_rust_v1` | `#208` | `NONE` | Slice 1 `CompiledDecoder`: `sort_entities`, `assign_first_feasible`, `reduce_cost`. |
| `decoder_ir` | `bounded_loops_if_scratch_pure_fn_v2` | `spec_only_pr0_planned_pr2` | `#208` | `NOT_YET_LOWERED_PR2` | Validated in PR 0; Rust lowering belongs to PR 2 / Slice 2. |
| `decoder_ir` | `unbounded_loops_recursion_python_ast` | `unsupported` | `#208` | `UNSUPPORTED_PYTHON_AST` | Unbounded loops, recursion, Python AST, IO, heap alloc fail explicitly. |
| `escape_hatch` | `numba_c_abi_or_rust_problem` | `supported_rust` | `#169/#170/#116` | `NONE` | Existing compiled paths preserve GIL-free search and optional `Incremental`. |
| `verification` | `independent_post_solve_oracle` | `required_all_slices` | `#102/#208` | `PARITY_MISMATCH` | Verifies returned incumbents against original math/phenotype constraints. |

Explicit compile-time rejection codes enforced by `GeneralIRValidator` (`UNSUPPORTED_CONSTRUCTS`):

| Unsupported construct / failure | Raised `IRValidationError.code` | Contract rule |
| --- | --- | --- |
| `unbounded_while` / `while_unbounded` | `UNSUPPORTED_UNBOUNDED_LOOP` | All loops must declare finite positive `max_steps <= max_fuel`. |
| `recursive_call` (direct or mutual cycle) | `UNSUPPORTED_RECURSION` | Pure helper call graph must form a DAG. |
| `arbitrary_python_ast` / `python_callback` | `UNSUPPORTED_PYTHON_AST` / `UNSUPPORTED_PYTHON_CALLBACK` | No arbitrary Python bytecode/AST translation or per-eval callbacks. |
| `target != "rust"` / `silent_fallback` | `UNSUPPORTED_TARGET` / `UNSUPPORTED_SILENT_FALLBACK` | Unsupported targets reject explicitly instead of running Python silently. |
| `dynamic_alloc` / `external_io` / `rng_draw` | `UNSUPPORTED_DYNAMIC_ALLOCATION` / `UNSUPPORTED_EXTERNAL_IO` / `UNSUPPORTED_STOCHASTIC_DECODER` | Hot-path evaluation must be deterministic and statically bounded. |
| `general_minlp` / `unbounded_variable` / `cpsat_global_constraint` | `UNSUPPORTED_GENERAL_MINLP` / `UNSUPPORTED_UNBOUNDED_VARIABLE` / `UNSUPPORTED_GLOBAL_CONSTRAINT` | Model constructs outside bounded affine/quadratic scope fail explicitly. |
| `dropped_constraint` / `non_finite_constant` | `UNSUPPORTED_DROPPED_CONSTRAINT` / `UNSUPPORTED_NON_FINITE` | Every constraint and constant must be finite and represented. |

## Four-Family Golden Fixtures and Reproducible Baseline

Implemented across `benchmarks/engines/general_ir_fixtures.py` and `benchmarks/engines/general_ir_workloads.py`:

| Family | Dimension | Fixture SHA-256 prefix | Key invariants verified by independent oracle |
| --- | ---: | --- | --- |
| `facility_location` | 3 | `96be4a2123bc7683...` | Reuses Slice 0 CSR fixture under `fixed_activation` (`35.0` feasible vs `45.0` linear); proves 2 customers on 1 open facility pay `10.0` once (`single_open_check`), plus signed-zero tie `(0.0, -0.0, 0.5) -> 1035.0`. |
| `tsp` | 4 | `3a9579a9dda50791...` | Asymmetric 4-city closed tour; deterministic `(key, city_id)` tie-break (`(0.0, 0.9, -0.0, 0.5) -> (0, 2, 3, 1)`, cost `21.0`); permutation completeness checked. |
| `scheduling` | 4 | `e49dae372daea41b...` | CSR eligibility, integer capacities, time-overlap conflicts `(0, 1)`, directed precedence `(0, 2)`, and once-per-active-resource cost (`30.0` feasible vs `1025.0` overlap/precedence traps). |
| `continuous_numeric` | 3 | `e1f71af5ce9b8519...` | Unit-interval keys `[0, 1]` affine-mapped to `[-2, 3]^3`, weighted quadratic objective (`QuadTerm`), linear budget `sum(x) <= 2.0` (`0.0` optimum, `3.25` boundary, `523.25` infeasible). |

### Observed Multi-Family Baseline (Clean Commit `44cc90b`)

Reproducible command run from the repository root:

```bash
uv run --locked --no-sync python -m benchmarks.engines.general_ir_baseline --max-evaluations 500 --seeds 0,1,2 --eval-repeats 1000
```

- **Provenance:** commit `44cc90b2835a9bb147c5816155f26e86b0b78753` (`git_dirty=False`), `rko-solver 0.3.0a4`, CPython `3.12.14`, `numpy 2.5.4`, `numba 0.68.1`, `rustc 1.98.0 (88d9e12ae 2026-08-18)`, `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43`, `_native` available (`cpp_available=False`), 1-minute host load average `14.74`.

| Family | Arm | Engine | Status | Startup (s) | Direct eval (us) | Mean `SA` solve (s) | Mean evals/s | Oracle parity |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `facility_location` | `python_callbacks_python` | `python` | `ok` | 0.0001 | 64.24 | 0.0551 | 9426.1 | 20 vecs (`diff=0.0e+00`) |
| `facility_location` | `python_callbacks_rust` | `rust` | `ok` | 0.0001 | 61.28 | 0.0774 | 7075.5 | 20 vecs (`diff=0.0e+00`) |
| `facility_location` | `numba_rust` | `rust` | `ok` | 10.0602 | 0.60 | 0.0546 | 10170.8 | 20 vecs (`diff=0.0e+00`) |
| `facility_location` | `native_declarative_rust` | `rust` | `ok` | 0.0082 | 50.62 | 0.0512 | 11098.8 | 20 vecs (`diff=0.0e+00`) |
| `tsp` | `python_callbacks_python` | `python` | `ok` | 0.0001 | 10.28 | 0.0476 | 10981.4 | 20 vecs (`diff=0.0e+00`) |
| `tsp` | `python_callbacks_rust` | `rust` | `ok` | 0.0000 | 6.21 | 0.0391 | 14234.5 | 20 vecs (`diff=0.0e+00`) |
| `tsp` | `numba_rust` | `rust` | `ok` | 1.8675 | 3.88 | 0.0313 | 16244.4 | 20 vecs (`diff=0.0e+00`) |
| `tsp` | `native_declarative_rust` | `rust` | `not_yet_supported` | - | - | - | - | PR 0 spec only: `tsp` needs PR 2 bounded IR control flow |
| `scheduling` | `python_callbacks_python` | `python` | `ok` | 0.0001 | 32.81 | 0.0742 | 6776.1 | 20 vecs (`diff=0.0e+00`) |
| `scheduling` | `python_callbacks_rust` | `rust` | `ok` | 0.0001 | 67.16 | 0.0695 | 7563.9 | 20 vecs (`diff=0.0e+00`) |
| `scheduling` | `numba_rust` | `rust` | `ok` | 5.1935 | 0.77 | 0.0255 | 19800.7 | 20 vecs (`diff=0.0e+00`) |
| `scheduling` | `native_declarative_rust` | `rust` | `not_yet_supported` | - | - | - | - | PR 0 spec only: `scheduling` needs PR 2 bounded IR control flow |
| `continuous_numeric` | `python_callbacks_python` | `python` | `ok` | 0.0000 | 8.92 | 0.0505 | 10026.6 | 19 vecs (`diff=0.0e+00`) |
| `continuous_numeric` | `python_callbacks_rust` | `rust` | `ok` | 0.0000 | 12.47 | 0.0328 | 16511.8 | 19 vecs (`diff=0.0e+00`) |
| `continuous_numeric` | `numba_rust` | `rust` | `ok` | 0.4808 | 4.72 | 0.0217 | 24135.2 | 19 vecs (`diff=3.6e-15`) |
| `continuous_numeric` | `native_declarative_rust` | `rust` | `not_yet_supported` | - | - | - | - | PR 0 spec only: `continuous_numeric` needs PR 2 bounded IR control flow |

**Measurement boundaries:** These tiny-instance single-host WSL2 figures establish parity and compilation/invocation overhead baselines (`git_dirty=False`, `load_1m=14.74`), **not** a scientific throughput or solution-quality claim. Notice `facility_location` direct eval (`50.62 us` via `program.evaluate(...)`) crosses PyO3 on Python calls whereas in-search `Problem::evaluate` runs inside Rust without the GIL; `numba_rust` incurs cold `@njit` compilation (`0.48 s`–`10.06 s`) before search. Comparative qualification belongs to equal-work and equal-wall-time studies across scaled workloads (`benchmarks/`, [performance boundaries](performance.md), [modeling guide](modeling.md), [native guide](native.md), and [current status](status.md)).
