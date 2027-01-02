# Current limitations

[Documentation index](index.md) · [Migration guide](migration.md)

Reviewed on **2026-12-28** for development `main`. This is an alpha project.

| Area | Boundary |
| --- | --- |
| Distribution | `rko` 0.1.0 is an unsigned GitHub [pre-release](https://github.com/MarcosPTProenca/rko-solver/releases/tag/rko-v0.1.0), Linux x86_64 only. Nothing is in a package registry. |
| Command line | A problem package runs BRKGA and ILS unless `--algorithms` selects others; hyperparameters need the library. |
| Scaffolding | `rko new` offers Knapsack and TSP. |
| Instance formats | JSON for Knapsack, a TSPLIB `EUC_2D` subset for TSP. |
| Time limits | Cooperative: a slow evaluation can overrun. |
| Reproducibility | Repeatable with one thread, a fixed seed and an evaluation limit reached first. |
| Feasibility | A verifier rejects a wrong witness; no decoder is guaranteed to reach a feasible or optimal one. |
| Typed IR | Library types only: no parser, builder or command-line use. No repair of exact equalities: the [#229](https://github.com/MarcosPTProenca/rko-solver/issues/229) lot-sizing model with inventory balances stayed infeasible under search, and substituting the inventory away was the workaround. That study and its test were Python, at `284653b`. |
| Decoder evolution | Native problem packages, rootless Podman on Linux, not a service for hostile code. Real containers are [tested in CI](self-evolve.md#tested-boundary) for the Knapsack and TSP examples only. |
| Evolved decoders | One [sealed study](https://github.com/MarcosPTProenca/rko-solver/tree/main/benchmarks/confirmation_study), at equal evaluations: an evolved TSP decoder (a 2-opt heuristic) beat the seed decoder; Knapsack showed no gain. It does not show that evolution generally improves decoders. |
| Coding agents | The skills are tested with a shell, not with a live agent. |
| Research code | `benchmarks/` runs against `284653b`; nothing keeps `research/` in step with the core. |
| Science | No quality or speed claim follows from the move to Rust. |

## Roadmap

The open plan is tracked in [#192](https://github.com/MarcosPTProenca/rko-solver/issues/192): qualification of the RKO 3.0 components
([#279](https://github.com/MarcosPTProenca/rko-solver/issues/279)), comparative measurement ([#105](https://github.com/MarcosPTProenca/rko-solver/issues/105)) and release
readiness ([#108](https://github.com/MarcosPTProenca/rko-solver/issues/108)).
