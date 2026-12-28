# RKO

### Write a decoder. Not a metaheuristic.

[![CI](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml)
[Development documentation](https://marcosptproenca.github.io/rko-solver/) · **Alpha** · [Vision](VISION.md)

RKO is a general-purpose random-key optimization framework with a native Rust search core.
Represent a candidate by keys in `[0, 1)`, define how those keys become a solution,
and let the cooperating metaheuristics search. You or a coding agent implement the problem,
not the search algorithms.

**Product direction: Rust-only, CLI-first, AI-first.** The native command line and external
Rust problem packages are implemented and experimental. The final removal of redundant
Python/C++ product paths is tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356);
those paths still exist during migration. Prior Python releases and pinned C++ scientific
references are preserved. No new Python/C++ product engine or required LLM integration.

## Get started

Install the native CLI from a checkout (Rust 1.90+ and a linker are required for compilation):

```bash
git clone https://github.com/MarcosPTProenca/rko-solver.git
cd rko-solver
cargo install --locked --path engines/rust/rko-cli
rko new my-knapsack --family knapsack --core-path "$PWD/engines/rust/rko-core"
cd my-knapsack
cargo test --release --locked
cargo build --release --locked
target/release/my-knapsack solve --instance instances/tiny.json
```

For portable builds, pin the core to a public commit with `--core-rev COMMIT`. The
[native command-line guide](https://marcosptproenca.github.io/rko-solver/native-cli/)
documents the verified Knapsack and TSP examples, archive installation, exact flags,
JSON results, `verify` and platform limits. Compiled native executables require no Python.
Native archives are experimental and unpublished; do not confuse a CI artifact with a released package.

## What you implement

| Component | Responsibility |
| --- | --- |
| Reader / instance | Load once, validate schema and prepare immutable typed data. |
| Decoder | Convert random keys to domain decisions deterministically. |
| Objective | Evaluate the original problem, mapped to the core's finite minimization cost. |
| Independent verifier | Recompute the objective and check original constraints and returned witnesses. |

A generated Rust problem package statically links the existing `rko-core`. The solver owns
the algorithms, worker coordination, elite pool, budgets, reproducible random streams and results.
No subprocess or interpreter is called per objective evaluation. Custom readers and decoders
are compiled before solving. Existing native IR and VM are retained without a second search engine.

## Use with coding agents

Follow the [coding-agent and Self-Evolve workflow](https://marcosptproenca.github.io/rko-solver/coding-agents/)
or load the portable skills directly into Claude Code, Codex, Pi or another harness:

- [`rko-problem`](skills/rko-problem/SKILL.md): scaffold a problem, confirm its mathematical
  formulation, implement typed readers/decoders and independent checks, test and solve.
- [`rko-evolve`](skills/rko-evolve/SKILL.md): experimental native decoder hill climbing
  (currently Knapsack, Linux/rootless Podman, exact-source human review). The harness proposes
  only the decoder; RKO controls evaluation and incumbents, with no direct LLM API.
  See [Self-Evolve](https://marcosptproenca.github.io/rko-solver/self-evolve/#native-rust-decoders).

## Architecture and roadmap

- [Native architecture](https://marcosptproenca.github.io/rko-solver/architecture/), [native CLI](https://marcosptproenca.github.io/rko-solver/native-cli/) and [migration](https://marcosptproenca.github.io/rko-solver/migration/).
- [#356 — Final Rust-only consolidation](https://github.com/MarcosPTProenca/rko-solver/issues/356): remove redundant product build/runtime/packaging paths once retained functionality has verified replacements; do not rewrite the core.
- [#192 — Roadmap](https://github.com/MarcosPTProenca/rko-solver/issues/192): RKO v3 adaptation, bounded Vector-Guided RKO and optional Self-Evolve.
- [Current limitations](https://marcosptproenca.github.io/rko-solver/status/): native template limits, compatibility and outstanding qualification.
- [Contributing](CONTRIBUTING.md) · [Release policy](RELEASING.md).

Older Python/C++ usage is documented for transition and reproducibility in the
[migration guide](https://marcosptproenca.github.io/rko-solver/migration/), not as an alternative
future product. A previous release and a checkout at a later revision are different artifacts.

## Evidence and attribution

RKO is inspired by [RKO C++ v2](https://github.com/RKO-solver/RKO_Cpp_v2.0) and adapts the
supplied v3 reference. The [benchmarks](benchmarks/README.md) retain source identities,
fixed-work/equal-time methodology, raw results and limitations; no universal speed or
solution-quality claim follows from using Rust or passing tests. Independent Python oracles
and pinned C++ references remain scientific assets, not product backends.

See [LICENSE](LICENSE), [NOTICE](NOTICE) and [scientific references](https://marcosptproenca.github.io/rko-solver/references/).
Report reproducible issues through [GitHub](https://github.com/MarcosPTProenca/rko-solver/issues).
