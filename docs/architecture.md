# Architecture

[Documentation index](index.md) · [Extending the core](extending.md)

One optimization engine, two official interfaces: the native command line and the Rust library.

```text
problem package (your crate)                      coding agent
  instance.rs  reader, validation   <-- writes --  skills/rko-problem
  decoder.rs   keys -> decision     <-- evolves -- rko-evolve (isolated, review-gated)
  objective.rs decision -> cost
  verify.rs    independent check
  main.rs      validate | solve | verify  (versioned JSON)
      |
      | Problem trait
      v
rko-core
  engine      portfolio, threads, budgets, restarts
  mh          metaheuristics        presets   default parameters
  search      evaluation accounting pool      shared elite pool
  qlearning   parameter control     math_model, program_ir, decoder   typed IR
```

| Path | Content |
| --- | --- |
| `engines/rust/rko-core` | Engine; dependency-free and `unsafe` forbidden |
| `engines/rust/rko-cli` | `rko new`, which copies a verified example package |
| `engines/rust/rko-evolve` | Experimental decoder evolution; its own workspace |
| `engines/rust/rko-probe` | Allocation probe of the evaluation hot path |
| `examples/native-*` | Problem packages, each its own workspace and lock file |
| `tools/` | Release scripts and repository gates |
| `benchmarks/`, `research/` | Frozen research; outside every product build |

Rules that keep the boundaries:

- A problem package links the core and never copies or forks it.
- Readers, verifiers and boundary dependencies stay outside `rko-core`.
- A verifier does not reuse the decoder or the objective.
- Every candidate is counted through `Search`, and each search owns its random stream.
