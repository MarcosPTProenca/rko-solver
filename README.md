# RKO

### Write a decoder. Not a metaheuristic.

[![CI](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml)
[Development documentation](https://marcosptproenca.github.io/rko-solver/) · **Alpha** · [Vision](VISION.md)

RKO is a general-purpose random-key optimization framework with a native Rust search core.
Represent a candidate by keys in `[0, 1)`, define how those keys become a solution,
and let the cooperating metaheuristics search. You or a coding agent implement the problem,
not the search algorithms.

**Rust-only, CLI-first, AI-first.** The native command line and external Rust problem packages
are experimental. A compiled problem needs no Python, C++ compiler or language model to run.
Coming from the Python package? Read the [migration guide](docs/migration.md).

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
[native command-line guide](https://marcosptproenca.github.io/rko-solver/native-cli.html)
documents the verified Knapsack and TSP examples, archive installation, exact flags,
JSON results, `verify` and platform limits. Compiled native executables require no Python.
The Linux x86_64 archive is published as an unsigned [pre-release](https://github.com/MarcosPTProenca/rko-solver/releases/tag/rko-v0.1.0); a CI artifact is not a release.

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

## Use the library

`rko-core` is a dependency-free crate. Implement `Problem`, pick searches from
`rko_core::presets` and run them:

```rust
use rko_core::engine::{Config, run_portfolio};
use rko_core::presets;
use rko_core::problem::Problem;

struct Sorted;

impl Problem for Sorted {
    fn dimension(&self) -> usize {
        16
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.windows(2).filter(|pair| pair[0] > pair[1]).count() as f64
    }
}

fn main() {
    let config = Config {
        time_limit: 1.0,
        seed: 7,
        ..Config::default()
    };
    let result = run_portfolio(&Sorted, &presets::portfolio(), &config).expect("valid settings");
    println!("{}", result.best_cost);
}
```

The default portfolio is SA, ILS, VNS, LNS, BRKGA, BRKGA-CS, PSO, GA, GRASP and IPR with
Q-learning parameter control. `presets::spec` also selects MultiStart, DE, E-ILS, TS, EDA,
ACOR, AILS-II or ALNS, fixed or adaptive.

## Use with coding agents

Follow the [coding-agent and Self-Evolve workflow](https://marcosptproenca.github.io/rko-solver/coding-agents.html)
or load the portable skills directly into Claude Code, Codex, Pi or another harness:

- [`rko-problem`](skills/rko-problem/SKILL.md): scaffold a problem, confirm its mathematical
  formulation, implement typed readers/decoders and independent checks, test and solve.
- [`rko-evolve`](skills/rko-evolve/SKILL.md): experimental native decoder hill climbing
  (native problem packages, Linux/rootless Podman, exact-source human review; CI runs the
  Knapsack and TSP examples in real containers). The harness proposes
  only the decoder; RKO controls evaluation and incumbents, with no direct LLM API.
  See [Self-Evolve](https://marcosptproenca.github.io/rko-solver/self-evolve.html#native-rust-decoders).

## Architecture and roadmap

- [Native architecture](https://marcosptproenca.github.io/rko-solver/architecture.html), [native CLI](https://marcosptproenca.github.io/rko-solver/native-cli.html) and [migration](https://marcosptproenca.github.io/rko-solver/migration.html).
- [#192 — Roadmap](https://github.com/MarcosPTProenca/rko-solver/issues/192): RKO v3 adaptation, bounded Vector-Guided RKO and optional Self-Evolve.
- [Current limitations](https://marcosptproenca.github.io/rko-solver/status.html): native template limits, compatibility and outstanding qualification.
- [Contributing](CONTRIBUTING.md) · [Release policy](RELEASING.md).

The earlier Python prereleases stay on PyPI and are no longer developed; see the
[migration guide](https://marcosptproenca.github.io/rko-solver/migration.html).

## Evidence and attribution

RKO is inspired by [RKO C++ v2](https://github.com/RKO-solver/RKO_Cpp_v2.0) and adapts the
supplied v3 reference. The [benchmarks](benchmarks/README.md) retain source identities,
fixed-work/equal-time methodology, raw results and limitations; reproduce them at revision
`284653b`. No universal speed or solution-quality claim follows from using Rust or passing
tests. The pinned C++ reference in `research/` is a scientific asset, not a product backend.

See [LICENSE](LICENSE), [NOTICE](NOTICE) and [scientific references](https://marcosptproenca.github.io/rko-solver/references.html).
Report reproducible issues through [GitHub](https://github.com/MarcosPTProenca/rko-solver/issues).
