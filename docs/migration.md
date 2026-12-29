# Migration guide: 0.3 (Python and C++) to Rust only

[Documentation index](index.md) · [Installation](installation.md)

This is a **breaking change**, decided on 2026-12-28 and tracked in
[#356](https://github.com/MarcosPTProenca/rko-solver/issues/356). It is on `main` and not yet released. The last mixed-language revision
is [`284653b`](https://github.com/MarcosPTProenca/rko-solver/tree/284653b).
It ships first in the native release candidate `0.1.0` (CHANGELOG, 2026-12-29), which is not yet published.

## Staying on the Python package

Nothing published was removed. Pin the prerelease:

```bash
uv run --isolated --no-project --python 3.14 --with "rko-solver==0.3.0a4" python your_script.py
```

`0.3.0a4` is older than `284653b`. For that exact revision, check it out and use its own
installation guide. Neither receives fixes.

## Interface map

| 0.3 interface | Rust-only replacement |
| --- | --- |
| `RKO(...).solve()` | A problem package's `solve`, or `rko_core::engine::run_portfolio` |
| `decoder`, `objective`, `validate` callbacks | `decoder.rs`, `objective.rs`, `verify.rs` |
| `read_data` | `instance.rs` |
| `engine=`, `execution=` | Removed; there is one engine with threads |
| `algorithms=`, `adaptation=` | `solve --algorithms`, `--adaptation`; `rko_core::presets::spec` |
| Default portfolio | `rko_core::presets::portfolio()` |
| `hyperparameters=`, TOML parameter files | `Spec::offline` and `Spec::states` |
| `config.toml` `[run]` options | Fields of `rko_core::engine::Config` |
| `max_evaluations`, `initial_keys`, `n_jobs`, `random_state` | `Config::max_evaluations`, `initial_keys`, `threads`, `seed` |
| `target_cost`, `patience` | None |
| `Blocks` objectives | `Problem::evaluate_batch` and `batch_size` |
| Numba and `NativeObjective` | Write the objective in Rust |
| `MathModel`, `DecoderProgramIR` builders | `rko_core::math_model` and `program_ir` types; no builder or parser |
| Pyomo, PuLP, MathOpt frontends | None |
| Python oracles of the IR | None on `main`; at `284653b` |
| Reports, tracing, diagrams, decision traces | None; `solve` prints versioned JSON |
| FastAPI and Docker service | None |
| Python Self-Evolve | `rko-evolve`, native problem packages |
| `engine="cpp"` | None; reference kept in `research/cpp-reference` |

The command line of a problem package runs BRKGA and ILS unless `--algorithms` selects others.
It does not set hyperparameters; use the library for that.

## Move one problem

1. `rko new my-problem --family knapsack --core-rev COMMIT` (or `tsp`), the closest family.
2. Replace the reader, decoder, objective and verifier. The core minimizes; report the original
   direction in the objective.
3. Keep your Python program as an oracle: evaluate the same solutions in both and compare
   objective and feasibility on tiny and boundary instances.
4. Compare quality and time on your own instances. Portfolios and random streams differ, so no
   equivalence or speedup is promised.

Stay on 0.3 if the problem depends on a Python library that you cannot replace.

## What was preserved

- `rko_core::presets` holds the former parameter files. Seeded runs of all 18 algorithm and
  portfolio configurations matched the former Rust engine bit for bit when ported.
- `benchmarks/` (datasets, raw results, reports) is frozen; reproduce at `284653b`.
- `research/cpp-reference` holds the pinned C++ v2.0 headers and their adapter.
- `examples/instances/` and all licenses and attribution.
