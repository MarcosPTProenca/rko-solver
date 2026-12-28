# ADR: Declarative Decoder Compiler Contract and Architecture (Slice 0, #208)

> **Scientific/reference scope (Full Rust, 2026-12-28):** Preserve the original revision, hypotheses, measurements, independent oracles and code references below. Python/C++ comparisons and historical authoring paths are isolated research or transition evidence, not active product interfaces. The Rust-only consolidation ([#356](https://github.com/MarcosPTProenca/rko-solver/issues/356)) does not establish new performance or quality claims. See [migration](migration.md).

- **Status:** Proposed (Issue #208, Slice 0).
- **Date:** 2026-12-12
- **Base revision:** `66c4f920792ca7c376f73b2bc51e69db2ec0c833` (`origin/main`)
- **Vision alignment status:** Aligns with the current approved [project vision](https://github.com/MarcosPTProenca/rko-solver/blob/main/VISION.md) on `main` (user defines problem, RKO owns search, Python accessibility, technology-independent performance, domain-neutral core, scientific evidence before promotion). [PR #209](https://github.com/MarcosPTProenca/rko-solver/pull/209) (`docs/vision-declarative-decoder-ir-208`) and Slice 1 [PR #211](https://github.com/MarcosPTProenca/rko-solver/pull/211) have since merged into `main`; see [the PR 0 general IR specification and ADR](declarative-ir-spec.md) for the dual-layer Mathematical Model IR / Decoder Program IR contract.

## Context and Issue Boundaries

RKO supports Python callbacks (`Callbacks`), NumPy block objectives (`Blocks`), Numba JIT objectives (`Numba`), external C symbols (`NativeObjective`), built-in Rust problems (`rko_solver.problems`), and bounded linear models (`RKO.from_model`). Writing custom native extensions in Rust or C++ lowers per-candidate evaluation overhead on large workloads, but requires native toolchain fluency from end users.

Slice 0 establishes the architectural contract, memory-ownership boundary, pinned reference fixture, and reproducible existing-backend baseline for an **opt-in declarative decoder compiler** targeting:

```text
Python Builder (declaration only)
        |
validate schema, types, domains, DAG, key layout
        |
Versioned Typed DecoderIR + Immutable InstanceData
        |
PyO3 One-Time Transfer (no Python/GIL during search)
        |
Rust CompiledDecoder : rko_core::Problem (Sync + thread-local scratch)
        |
Existing RKO Search Engine (Search::eval, operators, algorithms, Pool, Rng)
        |
Best Keys + Native Score -> Independent Python Post-Solve Checker
```

To avoid duplicate implementations and conflicting contracts across open issues:

- **#158 (native linear-model evaluation):** Owns Rust evaluation (`LinearModelProblem`) of already compiled bounded linear models from `RKO.from_model`. The declarative decoder IR does not duplicate closed-form MIP row evaluation.
- **#170 (Numba structured-decoder pattern):** Documents `@njit` + immutable typed array packs + stable `mergesort` tie-breaking + independent parity checks. Retained as an official baseline arm and control, not replaced.
- **#116 (stateful incremental evaluation):** Owns the `rko_core::problem::Incremental` protocol (`reset`, `probe`, `commit`, `is_delta`). Future incremental support for declarative decoders must reuse that trait rather than inventing a parallel delta API.
- **#190 (decoder landscape and phenotype redundancy):** Owns redundancy/locality diagnostics; Slice 0 adds no competing landscape study.
- **#192 (vision-aligned roadmap):** Tracks #208 on the owner-directed compiler track; Slice 0 ships zero new public APIs and makes no speedup or backend-promotion claims.

## Architectural Decisions

### 1. Where the IR and Native Evaluator Live

**Decision:** Place the validated IR structures, interpreter, and `Problem` implementation inside a cohesive submodule of the existing pure-Rust core crate (`engines/rust/rko-core/src/decoder/`, exposed via `engines/rust/rko-py`), with JSON/YAML schema parsing (when added later) kept on the Python side before the PyO3 handoff.

**Rationale:** `rko-core` already owns `Problem`, `Search`, `Pool`, `EngineError`, and the 11 metaheuristics, with zero external crate dependencies and `#![forbid(unsafe_code)]`. Keeping the typed IR inside `rko-core` avoids cross-crate duplication, preserves license/dependency hygiene (`deny.toml`, `engines/THIRD_PARTY_LICENSES.txt`), and lets `rko-py` pass validated numeric buffers in one boundary crossing. Extracting a separate `rko-decoder` crate remains straightforward later if dependency or build boundaries require it.

### 2. Native Execution and Memory/Scratch Ownership

**Decision:**

1. `CompiledDecoder` implements the existing `rko_core::problem::Problem: Sync` contract (`dimension()`, `evaluate()`, default `batch_size() = 1`, `check_stride() = 8`, `incremental() = None` in Slice 1).
2. Immutable `InstanceData` and the compiled `DecoderPlan` live inside `Arc<CompiledDecoderPayload>` shared across worker threads without locks.
3. Mutable per-evaluation working buffers (entity sort buffer, remaining resource capacities, assignment slot buffer) live in `thread_local! { static SCRATCH: RefCell<DecoderScratch> }` following the proven pattern in `engines/rust/rko-core/src/tsp.rs`, optionally pre-sized via `Problem::with_thread_context`.

**Rationale:**

- `Problem::evaluate(&self, keys: &[f64]) -> f64` takes `&self` and runs concurrently across worker threads inside `std::thread::scope` (`engines/rust/rko-core/src/engine.rs`).
- Thread-local `RefCell` buffers eliminate per-evaluation heap allocations, avoid `Mutex` lock contention across threads, require zero `unsafe` code, and prevent cross-worker state leakage.
- `rko-py` releases the GIL (`py.detach`) for the entire portfolio run; `CompiledDecoder` never re-attaches to Python or invokes user callbacks during search.

### 3. Execution Strategy in Rust

**Decision:** Implement a deterministic typed IR interpreter over dense numeric slot IDs and pre-validated CSR adjacency arrays in Slices 1–3, rather than generating Rust/C source code, invoking LLVM/Cranelift, or translating arbitrary Python ASTs.

**Rationale:** An interpreter over pre-resolved dense slots keeps compilation instantaneous (milliseconds), avoids runtime system-compiler dependencies in wheels, preserves deterministic validation and overflow bounds, and isolates optimization work behind a simple contract.

## Minimal Architectural Contract (IR v1)

### 1. Versioning and Compile-Time Validation

- Every compiled artifact carries `schema_version: u32` (pinned to `1`), input buffer SHA-256 `instance_digest`, and compiler/runtime metadata.
- Unsupported schema versions, unknown opcodes, non-finite constants/costs, negative demands/capacities, out-of-bounds CSR offsets/targets, duplicate or overlapping key slices, and cyclic or mistyped operation graphs **fail explicitly at compile time** with `ValueError`.
- Unsupported features never silently fall back to Python execution while claiming native execution.

### 2. Typed Entity Sets and Immutable Numeric Buffers

- **Entity sets:** Fixed-size contiguous ID ranges `0..size` (`u32`), immutable after construction.
- **Buffer types:** Read-only typed buffers `f64`, `i64`, `u32`, `bool`, plus CSR edge lists (`offsets: [u32; n + 1]`, `targets: [u32; nnz]`).
- **Sentinels:** Unassigned entity entries use `UNASSIGNED = -1` (`i64` in Python/C oracle) mapped to `u32::MAX` in compact Rust IR buffers; every valid resource index satisfies `0 <= r < resource_count <= u32::MAX - 1`.

### 3. Random-Key Slices and Deterministic Ordering

- **Key layout:** A partition of `[0, dimension)` into named, non-overlapping contiguous slices `(name, offset, length)` whose lengths sum strictly to `dimension()`.
- **Key domain:** Every key passed to `evaluate` must be finite (`keys[i].is_finite()`); non-finite keys or scores abort search through `Search::eval` / `EngineError::InvalidCost` identically to existing RKO problems.
- **Deterministic tie-breaking:** `SortEntities` produces a total order over `0..entity_count` by ascending `(key[entity], entity_id)` (or declared numeric key fields followed by `(key, stable_id)`), never unstable sort order.

### 4. Operation Graph (DAG) Inputs, Outputs, and Dependencies

- Operations form an explicit acyclic graph consuming named key slices, immutable buffers, and outputs of earlier operations; no hidden global state or mutating user hooks exist.
- Minimum v1 primitives (Slice 1 target):
  - `SortEntities(set, key_slice) -> EntityOrder`
  - `AssignFirstFeasible(order, candidates_csr, demand, capacity) -> AssignmentResult { assignments, remaining_capacity, unassigned_count }`
  - `ReduceCost(assignments, resource_costs, cost_mode, infeasibility_penalty) -> ScoreResult { objective, unassigned_count, feasible, score }`
- **Explicit cost-mode semantics:** `ReduceCost` distinguishes `per_assignment` (linear sum of `resource_costs[r]` per assigned entity) from `fixed_activation` (sum of `resource_costs[r]` once per distinct resource used by at least one entity). Fixed opening costs must never be silently approximated by per-assignment summation.

Illustrative v1 IR fragment (non-normative serialization shape for Slice 1):

```json
{
  "schema_version": 1,
  "entity_sets": {"entities": 3, "resources": 2},
  "key_slices": [{"name": "priority", "offset": 0, "length": 3}],
  "operations": [
    {
      "id": "order",
      "op": "sort_entities",
      "set": "entities",
      "by": [{"kind": "key", "slice": "priority"}, {"kind": "stable_id"}]
    },
    {
      "id": "assign",
      "op": "assign_first_feasible",
      "order": "order",
      "candidates": "eligibility_csr",
      "capacity": "resource_capacities",
      "demand": "entity_demands"
    },
    {
      "id": "cost",
      "op": "reduce_cost",
      "assignments": "assign",
      "resource_costs": "resource_costs",
      "cost_mode": "per_assignment",
      "infeasibility_penalty": 1000.0
    }
  ],
  "result": "cost"
}
```

### 5. Feasibility and Objective Semantics

- `feasible = (unassigned_count == 0)`.
- `score = objective + infeasibility_penalty * unassigned_count` (minimization, finite `f64`).
- Integer capacity subtraction (`remaining[r] >= demand[e]`) uses `i64` checked arithmetic at validation/construction time; cumulative `f64` objective totals validate finite bounds.
- Original `objective` and `feasible` status are tracked separately from the scalar search `score` and re-verified post-solve by an independent Python oracle.

### 6. Compatibility with Existing RKO APIs

- Slice 0 adds **no new public API** to `rko_solver` or `engines/`.
- Existing paths (`Callbacks`, `Numba`, `Blocks`, `NativeObjective`, `rko_solver.problems.Knapsack`, `RKO.from_model`) remain unchanged.
- In Slice 1+, the compiled native decoder object implements the existing `NativeProblem` protocol (`dimension: int`, `native() -> object`) consumed by `NativeRunner` (`src/rko_solver/engines/rust/runner.py`).

## Alternatives Rejected

| Alternative | Reason rejected |
| --- | --- |
| New `rko-decoder` crate in Slice 0/1 | Premature Cargo workspace split; `rko-core` already enforces pure Rust, zero dependencies, and `forbid(unsafe_code)`. |
| Per-evaluation heap allocations in Rust | Violates `AGENTS.md` hot-path rule and causes allocator churn across parallel threads. |
| `Mutex`-guarded shared scratch buffer | Serializes parallel search workers on every candidate evaluation. |
| Changing `Problem::evaluate` to `&mut self` | Breaks existing `Problem: Sync` solver architecture across 11 algorithms and `Pool`. |
| Runtime Rust/C codegen or LLVM/Cranelift JIT | Requires heavy compiler toolchains or external runtime dependencies in wheels; out of scope prior to comparative evidence. |
| Translating arbitrary Python functions via AST | Violates `VISION.md` ("RKO does not promise to compile arbitrary Python") and creates brittle hidden semantics. |
| Reusing or replacing #158 / #170 | #158 targets closed-form linear models; #170 targets explicit `@njit` functions; both stay intact. |

## Expected Extension Points

- **Slice 1 (MVP vertical slice):** Typed Python builder + IR schema validator + Rust `CompiledDecoder` implementing `SortEntities`, `AssignFirstFeasible`, and `ReduceCost` (`per_assignment` and `fixed_activation`), wired through `NativeRunner` with zero-GIL and zero-allocation checks.
- **Slice 2 (generic predicates/ops):** Only domain-neutral predicates/operators backed by formally specified semantics and independent parity tests (e.g., compatibility bitsets, `GroupCompatible`, `SplitByCapacity` if justified by an external reference workload without embedding university-specific types into `rko-core`).
- **Slice 3 (throughput and quality qualification):** Profiled scratch reuse, optional independent-candidate `evaluate_batch`, multi-worker parity tests, and equal-work / equal-wall-time studies against `Callbacks`, `Numba`, and matched references.
- **Future optional hooks:** Optional Python JSON/YAML IR serialization validating against the pinned schema, and optional `#116` `Incremental` delta evaluation where formally proven exact.

## Pinned Reference Fixture and Observed Baseline

### Fixture Specification (`ReferenceAssignmentFixture.canonical()`)

Implemented in `benchmarks/engines/declarative_decoder_fixture.py` (SHA-256 digest `96be4a2123bc768320e3085accda7c43b9f571d4646d1cb5f09660472f72b7e6`):

- **Entities / Resources:** `entity_count = 3`, `resource_count = 2`
- **Demands:** `(1, 1, 1)` | **Capacities:** `(2, 1)`
- **Sparse CSR Eligibility:** `offsets = (0, 2, 3, 4)`, `targets = (1, 0, 1, 0)` (4 of 6 possible edges: entity 0 -> `[1, 0]`, entity 1 -> `[1]`, entity 2 -> `[0]`)
- **Resource Costs:** `(10.0, 25.0)` | **Infeasibility Penalty:** `1000.0` per unassigned entity

| Scenario | Keys | Order | Assignments | Remaining | Feasible | `per_assignment` (obj / score) | `fixed_activation` (obj / score) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `feasible_fallback` | `(0.8, 0.2, 0.5)` | `(1, 2, 0)` | `(0, 1, 0)` | `(0, 0)` | `True` | `45.0 / 45.0` | `35.0 / 35.0` |
| `infeasible_starvation` | `(0.1, 0.5, 0.9)` | `(0, 1, 2)` | `(1, -1, 0)` | `(1, 0)` | `False` | `35.0 / 1035.0` | `35.0 / 1035.0` |
| `tied_all_equal` | `(0.5, 0.5, 0.5)` | `(0, 1, 2)` | `(1, -1, 0)` | `(1, 0)` | `False` | `35.0 / 1035.0` | `35.0 / 1035.0` |
| `tied_boundary_flip` | `(0.5, 0.5, 0.1)` | `(2, 0, 1)` | `(1, -1, 0)` | `(1, 0)` | `False` | `35.0 / 1035.0` | `35.0 / 1035.0` |
| `tied_feasible` | `(0.5, 0.2, 0.5)` | `(1, 0, 2)` | `(0, 1, 0)` | `(0, 0)` | `True` | `45.0 / 45.0` | `35.0 / 35.0` |

### Reproducible Baseline Command and Observed Results

Command executed from the repository root:

```bash
uv run --locked python -m benchmarks.engines.declarative_decoder_baseline --max-evaluations 2000 --seeds 0,1,2 --eval-repeats 5000
```

- **Environment observed:** `rko-solver 0.3.0a4`, CPython `3.14.7` (free-threaded build), `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43`, 6 CPUs, `numpy 2.5.4`, `numba 0.68.1`, `rustc 1.98.0`, `cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0`, `_native` present (`cpp=False`), base commit `66c4f920792ca7c376f73b2bc51e69db2ec0c833` (`dirty=True`, uncommitted Slice 0 branch worktree), host 1-minute load average `17.87` during measurement.

| Arm | Engine | Status | Startup (s) | Direct eval (us) | Mean `SA` solve (s) | Mean evals/s | Oracle parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `python_callbacks_python` | `python` (`sequential`) | `ok` | `0.0003` | `26.20` | `0.2662` | `8289.1` | 69 vecs (`diff=0.0e+00`), all 3 solves verified (`45.0`) |
| `python_callbacks_rust` | `rust` (`n_jobs=1`) | `ok` | `0.0001` | `20.47` | `0.0878` | `27699.3` | 69 vecs (`diff=0.0e+00`), all 3 solves verified (`45.0`) |
| `numba_rust` | `rust` (`n_jobs=1`) | `ok` | `13.5383` | `0.90` | `0.0152` | `147339.1` | 69 vecs (`diff=0.0e+00`), all 3 solves verified (`45.0`) |
| `native_c_objective_rust` | `rust` (`n_jobs=1`) | `ok` | `0.6546` | `45.36` | `0.0404` | `51200.7` | 69 vecs (`diff=0.0e+00`), all 3 solves verified (`45.0`) |
| `builtin_rust_problem` | `rust` | `not_equivalent` | - | - | - | - | Built-in `rko-core` problems (`Knapsack`, `Tsp`, `Rastrigin`) do not model sparse CSR assignment |

**Measurement boundaries:**

1. This 3-entity, 2-resource fixture is a deterministic contract and overhead baseline, not a representative performance benchmark or speedup claim (see [performance boundaries](performance.md) and [current limitations](status.md)).
2. `native_c_objective_rust` direct micro-evaluation (`45.36 us`) reflects Python-to-`ctypes` FFI dispatch per call under host load `17.87`, whereas inside `RKO(NativeObjective, engine="rust")` Rust invokes the C symbol directly without Python/GIL overhead (`0.0404 s` mean wall time for 2,000 `SA` evaluations).
3. `numba_rust` pays a `13.5383 s` one-time cold `@njit` + `cfunc` compilation cost before search (`startup_seconds`), which dominates short runs on tiny workloads.
4. No claims about future declarative IR throughput or solution quality are made in Slice 0; comparative fixed-work and equal-wall-time qualification belongs to Slice 3.
