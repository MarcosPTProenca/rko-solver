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
| `xtask` | Repository gates and hooks, run as `cargo xtask`; outside every product build |
| `tools/` | Release scripts |
| `benchmarks/`, `research/` | Frozen research; outside every product build |

Rules that keep the boundaries:

- A problem package links the core and never copies or forks it.
- Readers, verifiers and boundary dependencies stay outside `rko-core`.
- A verifier does not reuse the decoder or the objective.
- Every candidate is counted through `Search`, and each search owns its random stream.

## Architecture contract

`architecture.toml` states these boundaries and `cargo xtask architecture` enforces them
locally and in CI.

| Layer | Packages | May depend on |
| --- | --- | --- |
| `core` | `rko-core` | nothing |
| `cli` | `rko-cli` | nothing |
| `probe` | `rko-probe` | `core` |
| `tooling` | `xtask` | nothing; isolated from every other layer |
| `problem` | `examples/native-*` | `core` |
| `evolve` | `rko-evolve` | `problem` |
| `benchmark`, `research` | `benchmarks/`, `research/` | `core`; isolated from every other layer |

| Rule | Fails when | Evidence |
| --- | --- | --- |
| `undeclared-package`, `unauthorized-dependency`, `layer-direction`, `layer-root` | a package or dependency is not declared, or points against the table | `cargo metadata --locked` |
| `unauthorized-source` | a package compiles a file outside its directory, through `#[path]`, `include!` or `include_str!` | dep-info of `cargo check --all-targets` |
| `research-isolation` | a product package depends on or compiles an isolated file; no exception applies | both |
| `reader-`, `decoder-`, `objective-`, `verifier-independence` | a module of a problem package reaches a module outside its boundary | a generated crate with only the allowed modules |
| `stale-allowance`, `stale-exception`, `missing-module` | the contract lists something that the sources no longer use | both |

| Module boundary | Modules compiled together |
| --- | --- |
| reader | `input`, `instance` |
| decoder | reader and `decoder` |
| objective | reader, `verify` (the witness type) and `objective` |
| verifier | reader and `verify` |

The gate does not prove that two modules do not contain copied logic, that the core stays free of
domain concepts, that candidates are counted through `Search` or that internal core modules follow
an order. It sees only what compiles for the host target and default features: code behind another
`cfg`, unit tests inside a boundary module and files read while a program runs are not checked.
Research and benchmark packages are never compiled, so only their Cargo dependencies are checked.
A pull request can widen the contract; review of `architecture.toml` is what decides that.
