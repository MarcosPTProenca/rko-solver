# Migration to the native command line

[Documentation index](index.md) · [Native command line](native-cli.md)

New problem projects use the [native command line](native-cli.md). Existing Python programs
do not have to move: nothing is removed, renamed or switched to another engine. A version
pin keeps working.

## What the labels mean

| Label | Meaning |
| --- | --- |
| **Keep** | Maintained and part of the direction |
| **Maintenance** | Supported and fixed; no new features |
| **Retire after replacement** | Maintenance, and a removal candidate only once a replacement is qualified and the owner approves a versioned, documented break |

Maintenance is a documentation statement. No deprecation warning is raised and no behaviour
changes.

## Inventory

### Native code

| Item | Where | Label |
| --- | --- | --- |
| Search core: `Problem`, algorithms, budgets, results | `engines/rust/rko-core` | Keep |
| `rko new` | `engines/rust/rko-cli` | Keep |
| Problem packages with their `validate`, `solve`, `verify` | `examples/native-*` | Keep |
| Native decoder evolution, experimental | `engines/rust/rko-evolve` | Keep |
| Benchmark driver `rko_bench` and allocation probe, developer tooling | `rko-core/src/bin`, `engines/rust/rko-probe` | Keep |
| Agent skills `rko-problem` and `rko-evolve` | `skills/` | Keep |
| Python bindings `rko_solver._native` | `engines/rust/rko-py` | Keep, optional |
| C++ v2 reference engine, `engine="cpp"` | `research/cpp-reference` | Keep as reference |

### Python package `rko-solver`

The wheel holds `rko_solver`, its parameter TOML files, the service templates, the compiled
extension and one command, `rko-solver-service`. Its only required dependency is NumPy.
None of this is needed to run a native executable.

| Item | Label | Native counterpart today |
| --- | --- | --- |
| `RKO`, `RKOResult`, `engine="rust"` and `engine="auto"` | Keep, optional SDK | Problem package, for one problem compiled in Rust |
| Algorithms `DE`, `EILS`, `TS`, `EDA`, `ACOR` and experimental `[run]` options, `engine="rust"` only | Keep, experimental | In `rko-core`, not selectable from the command line |
| `engine="python"` (default) with `process`, `thread`, `sequential` | Maintenance | None for Python callbacks |
| The eleven solver classes in `rko_solver.metaheuristics`, custom kernels in `rko_solver.components` | Maintenance | None: a package runs a fixed BRKGA and ILS portfolio |
| `Callbacks` | Maintenance | Rewrite as `Problem` in Rust |
| `Blocks` vectorized objectives | Maintenance | None |
| `Numba`, `NativeObjective`, the `compiled` extra | Maintenance | Rewrite in Rust |
| Built-in `rko_solver.problems` | Maintenance | Knapsack and TSP examples only, with their own readers |
| `rko_solver.run` compatibility adapter | Retire after replacement | `RKO(...).solve(...)`, already available |
| Declarative decoder (experimental) | Maintenance | None |
| `MathModel`, `DecoderProgramIR`, the native VM and their Python oracles | Keep, no expansion | None on the command line |
| `RKO.from_model` with the `pyomo`, `pulp`, `mathopt` extras | Maintenance | None |
| `assess_result`, reports, tracing, explanations, `worker_thread_limit` | Maintenance | `verify` replaces only the witness check |
| Private service, `service` extra, `rko-solver-service` | Maintenance | None |
| Python Self-Evolve and locked studies, `rko_solver.experimental` | Retire after replacement | `rko-evolve` covers one Knapsack package |

### Tooling, evidence and continuous integration

| Item | Label |
| --- | --- |
| `benchmarks/`, including the v3 C++ reference studies and stored evidence | Keep, developer tooling in Python |
| `examples/*.py` and `examples/instances/` | Maintenance |
| Jobs `native-knapsack` (also builds and tests the archive) and `native-self-evolve` | Keep |
| Jobs `changes`, `quality` and its two `required` summaries, `quality-gate`, `coverage`, `minimum-rust`, `cpp-backend` | Keep |
| Jobs `model-frontends`, `minimum-numpy`, `engine-ratio`, and the Wheels, Distribution, release and service workflows | Keep while the Python package is supported |
| Documentation, mutation, scheduled and study workflows | Keep |

### Users

There is no telemetry and no list of consumers. Prereleases `0.3.0a2` to `0.3.0a4` are
on PyPI (`0.3.0a1` reached only TestPyPI), so treat every public Python name as potentially in use.

## Keep running a Python workflow

Stay on the published prerelease:

```bash
uv run --isolated --no-project --python 3.14 --with "rko-solver==0.3.0a4" python your_script.py
```

Or use a checkout at a recorded revision, as in [installation](installation.md):

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python -m examples.instance_pipeline
```

The published version and the development checkout differ; see
[version boundaries](installation.md). The default is still `engine="python"` with
`execution="process"`.

## Move one problem to Rust

1. Create a package: `rko new my-problem --family knapsack --core-rev COMMIT`
   (or `tsp`), choosing the closest family.
2. Replace the reader in `instance.rs`, `decoder.rs`, `objective.rs` and the independent
   check in `verify.rs`. The decoder must be deterministic; the core minimizes, so report the
   original direction in the objective.
3. Keep your Python program as the oracle: evaluate the same solutions in both and compare
   objective and feasibility on tiny and boundary instances.
4. Compare solution quality and time on your own instances before switching. A different
   portfolio and random stream give different trajectories, and no equivalence or speedup is
   promised.

Do not move when the problem depends on a Python library, Numba-specific code, block
objectives, a modeling frontend, algorithm selection, adaptive control, hyperparameters, pool
prefill, `target_cost`, `patience`, initial keys or reports. The native command line offers none of these today.

## Owner decision: Rust only

Decided on 2026-12-28 and tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356).
It replaces the labels above: everything Python and the active C++ backend will be retired, and
the labels describe only the state before that work.

| Retired | Kept as |
| --- | --- |
| `rko_solver`, `rko-py`, wheels, service, Numba, callbacks, block objectives, model frontends | Source at revision `284653b` and the published prereleases |
| `research/cpp-reference` as a backend | Pinned reference sources under `research/` |
| `benchmarks/` as maintained tooling | Frozen research with its data and raw results, run against `284653b` |

Publishing a release stays a separate decision (issue 108).
