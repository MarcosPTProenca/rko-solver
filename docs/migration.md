# Migration to the native command line

[Documentation index](index.md) · [Native command line](native-cli.md)

New problem projects use the [native command line](native-cli.md). The owner-approved target is a Rust-only product ([#357](https://github.com/MarcosPTProenca/rko-solver/issues/357)). Python and C++ active product interfaces, wheel/bindings, engine selectors and service are retirement targets after a reviewed versioned migration. They still exist in current main; this documentation is not their implementation removal. Existing users can pin a prior release/revision. Do not silently switch engines or discard unsupported semantics.

## What the labels mean

| Label | Meaning |
| --- | --- |
| **Keep** | Maintained and part of the direction |
| **Maintenance** | Transitional legacy or retained native semantics; no feature expansion |
| **Retire after replacement** | Active product path targeted for removal; retain essential functionality through verified native replacements or document the explicit reviewed breaking migration |

Labels describe the target and remaining work under #357; no runtime warning or behavior change is implemented here. Optional independent research oracles and historical artifacts are not active product paths.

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
| Python bindings `rko_solver._native` | `engines/rust/rko-py` | Retire from product |
| C++ v2 reference engine, `engine="cpp"` | `engines/cpp` | Retire active backend; isolate pinned reference |

### Transitional Python package `rko-solver` (product retirement target)

The existing legacy wheel holds `rko_solver`, its parameter TOML files, the service templates, the compiled
extension and one command, `rko-solver-service`. Its only required dependency is NumPy.
None of this is needed to run a native executable. All Python API rows below are legacy migration/retirement inventory, not competing active product strategies; native core features and scientific references remain.

| Item | Label | Native counterpart today |
| --- | --- | --- |
| `RKO`, `RKOResult`, `engine="rust"` and `engine="auto"` | Retire active SDK | Problem package, for one problem compiled in Rust |
| Algorithms `DE`, `EILS`, `TS`, `EDA`, `ACOR` and experimental `[run]` options, `engine="rust"` only | Keep native core capability; retire Python surface | In `rko-core`, not selectable from the command line |
| `engine="python"` (default) with `process`, `thread`, `sequential` | Maintenance | None for Python callbacks |
| The eleven solver classes in `rko_solver.metaheuristics`, custom kernels in `rko_solver.components` | Maintenance | None: a package runs a fixed BRKGA and ILS portfolio |
| `Callbacks` | Maintenance | Rewrite as `Problem` in Rust |
| `Blocks` vectorized objectives | Maintenance | None |
| `Numba`, `NativeObjective`, the `compiled` extra | Maintenance | Rewrite in Rust |
| Built-in `rko_solver.problems` | Maintenance | Knapsack and TSP examples only, with their own readers |
| `rko_solver.run` compatibility adapter | Retire after replacement | `RKO(...).solve(...)`, already available |
| Declarative decoder (experimental) | Maintenance | None |
| `MathModel`, `DecoderProgramIR`, the native VM and their Python oracles | Keep native IR/VM, retire Python product builder; isolate independent oracles | None on the command line |
| `RKO.from_model` with the `pyomo`, `pulp`, `mathopt` extras | Maintenance | None |
| `assess_result`, reports, tracing, explanations, `worker_thread_limit` | Maintenance | `verify` replaces only the witness check |
| Private service, `service` extra, `rko-solver-service` | Maintenance | None |
| Python Self-Evolve and locked studies, `rko_solver.experimental` | Retire after replacement | `rko-evolve` covers one Knapsack package |

### Tooling, evidence and continuous integration

| Item | Label |
| --- | --- |
| `benchmarks/`, including the v3 C++ reference studies and stored evidence | Keep as isolated research tooling, not product requirements |
| `examples/*.py` and `examples/instances/` | Maintenance |
| Jobs `native-knapsack` (also builds and tests the archive) and `native-self-evolve` | Keep |
| Jobs `changes`, `quality` and its two `required` summaries, `quality-gate`, `coverage`, `minimum-rust`, `cpp-backend` | Keep |
| Jobs `model-frontends`, `minimum-numpy`, `engine-ratio`, and the Wheels, Distribution, release and service workflows | Retire product jobs with the legacy distribution after equivalent retained coverage |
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

## Decisions for the owner

The following are remaining migration or release decisions, not completed work:

- Remove `rko_solver.run` in a versioned release.
- Preserve native `rko-evolve` and independent historical Python Self-Evolve artifacts; extend beyond Knapsack only with evidence.
- Retire the active Python API and C++ backend rather than switch their defaults silently. Verify retained native coverage and document the versioned break. No automatic algorithm-policy promotion without evidence.
- Publish the native archive: registry or GitHub release, version scheme, signing and support
  policy. Publication follows `RELEASING.md` and issue 108.
- Support and test further targets (aarch64, musl, Windows, macOS).
