# RKO documentation

RKO is a **Rust-only product in transition**, CLI-first and designed for humans and coding
agents. Define typed data, a random-key decoder, original objective and independent verifier;
the shared Rust core owns the search. One product engine, no mandatory Python, C++ or LLM.
The native CLI exists today; [#357](https://github.com/MarcosPTProenca/rko-solver/issues/357)
tracks final legacy removal. This is development `main`, not a published or stable native release.

## Start here

1. [Native command line](native-cli.md): install/build, scaffold a Rust problem, solve and verify.
2. [Installation and version boundaries](installation.md): native artifacts and legacy versions.
3. [Architecture](architecture.md): native core, external problem packages, independent verification.
4. [Migration](migration.md): legacy paths, current native coverage and planned retirement.
5. [Current limitations](status.md): implemented behavior, supported platforms and research limits.

## Choose a workflow

| Goal | Guide |
| --- | --- |
| Formulate and solve a new problem | [Native CLI](native-cli.md) and [problem skill](https://github.com/MarcosPTProenca/rko-solver/blob/main/skills/rko-problem/SKILL.md) |
| Improve an existing native decoder | [Native Self-Evolve](self-evolve.md#native-rust-decoders) |
| Understand scientific evidence | [Benchmarks](performance-baseline.md), [references](references.md), [guarantees](guarantees.md) |
| Evaluate retained declarative semantics | [IR compilation](ir_compilation.md) |
| Reproduce an older Python or C++ workflow | [Migration](migration.md) and the legacy/reference section in the site navigation |
| Contribute and release | [Contributing](https://github.com/MarcosPTProenca/rko-solver/blob/main/CONTRIBUTING.md), [release policy](https://github.com/MarcosPTProenca/rko-solver/blob/main/RELEASING.md), [documentation site](documentation-site.md) |

## Understand the limits

Native Knapsack and TSP problem templates are implemented; they do not expose every feature
from the prior Python API. The native decoder evolution workflow covers a single Knapsack
family and requires qualified isolation and review. See [native CLI limits](native-cli.md)
and [migration](migration.md). Existing legacy documentation is retained for migration and
reproducibility; it is not a recommendation to build another engine or install an interpreter
for a new native project. Scientific performance and quality claims require separate controlled
evidence, not compilation or functional tests. See [identified measurements](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md).
