# RKO

[![CI](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MarcosPTProenca/rko-solver/actions/workflows/ci.yml)

[Development documentation](https://marcosptproenca.github.io/rko-solver/)

A domain-neutral **random-key optimization** solver written in Rust, with cooperating
metaheuristics, inspired by [RKO C++ v2](https://github.com/RKO-solver/RKO_Cpp_v2.0).
You describe a problem as a small Rust package; a coding agent can write it for you. RKO owns
the search. It is CLI-first: a compiled problem needs no Python, no C++ compiler and no language
model to run.

Coming from the Python package? Read the [migration guide](docs/migration.md).

## What you implement

| Your code | Responsibility |
| --- | --- |
| Reader | Read and validate the instance once, into typed immutable data. |
| Decoder | Turn a key vector into a decision, deterministically. |
| Objective | Give the cost of a decision, to **minimize**. |
| Verifier | Check the reported solution independently of the decoder and objective. |

## First solve

Needs Rust 1.90 or newer and a checkout of this repository.

```bash
git clone https://github.com/MarcosPTProenca/rko-solver
cd rko-solver
cargo install --locked --path engines/rust/rko-cli
rko new ../my-knapsack --family knapsack --core-path engines/rust/rko-core
cd ../my-knapsack
cargo build --release --locked
target/release/my-knapsack solve --instance instances/tiny.json --seed 7 --max-evaluations 2000 --threads 1 > solution.json
target/release/my-knapsack verify --instance instances/tiny.json --solution solution.json
```

`rko new` copies a tested Knapsack or TSP package. Replace its reader, decoder, objective and
verifier with yours. See [native problem packages](docs/native-problems.md) and
[the command line](docs/native-cli.md).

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
Q-learning parameter control. `presets::spec` also selects MultiStart, DE, E-ILS, TS, EDA or
ACOR, fixed or adaptive. A typed decoder IR and math model IR are available as library types.

## Coding agents

- [`skills/rko-problem`](skills/rko-problem/SKILL.md): from a problem statement to a verified
  solution with Claude Code, Codex, Pi or another harness.
- [`skills/rko-evolve`](skills/rko-evolve/SKILL.md): experimental, review-gated improvement of a
  decoder in isolated containers ([details](docs/self-evolve.md)).

RKO calls no model and stores no key.

## Repository layout

| Path | Content |
| --- | --- |
| `engines/rust/rko-core` | The one optimization engine |
| `engines/rust/rko-cli` | `rko new` |
| `engines/rust/rko-evolve` | Experimental decoder evolution |
| `examples/native-*` | Verified problem packages |
| `skills/` | Agent skills |
| `tools/` | Release scripts and repository gates |
| `benchmarks/`, `research/` | Frozen research and the pinned C++ reference; not part of the product |

## Status and attribution

This is an **alpha** project: not a stable API, not a universal performance guarantee, and
nothing is published for the Rust product yet. Read the [current limitations](docs/status.md).

The [LICENSE](LICENSE) and [NOTICE](NOTICE) retain project, fixture and vendored-code
attribution. Every publication requires separate owner approval. Report reproducible bugs
through [GitHub issues](https://github.com/MarcosPTProenca/rko-solver/issues). Contributions: [CONTRIBUTING](CONTRIBUTING.md).
