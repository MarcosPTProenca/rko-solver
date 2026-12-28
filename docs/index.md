# RKO documentation

RKO minimizes an objective over random-key vectors. You write a Rust problem package (reader,
decoder, objective and verifier); RKO provides the searches and the cooperating portfolio.
Running a compiled problem needs no Python, C++ compiler or language model.

This is the **development site for `main`**. Start with
[installation](installation.md) and read the [current limitations](status.md).

## Use

| Goal | Guide |
| --- | --- |
| Build and install | [Installation](installation.md), [native command line](native-cli.md) |
| Write a problem | [Native problem packages](native-problems.md) |
| Work with a coding agent | [Coding agents and Self-Evolve](coding-agents.md) |
| Coming from the Python package | [Migration guide](migration.md) |
| Improve a decoder with a coding agent | [Experimental evolution](self-evolve.md) |

## Understand

- [Architecture](architecture.md) and [extending the core](extending.md)
- [Convergence guarantees](guarantees.md)
- [Scientific references](references.md)

## Historical research

These pages record measurements and designs made while the repository also held Python and C++
product code. Their commands and APIs exist at revision
[`284653b`](https://github.com/MarcosPTProenca/rko-solver/tree/284653b), not on `main`.

- [Performance criteria](performance.md), [baseline](performance-baseline.md),
  [invocation profile](invocation-profile.md)
- [GRASP alpha](grasp-alpha.md), [GRASP line search](grasp-line-search.md),
  [IPR diagnosis](ipr-diagnosis.md), [IPR block pruning](ipr-block-pruning.md)
- [Matched prefill](prefill-matched-work.md), [expanded prefill](prefill-expanded-work.md),
  [driver initialization](driver-initialization.md)
- [Locked artifact studies](confirmation-study.md), [model qualification](model-validation.md),
  [C++ compatibility](cpp-compatibility.md)
- [Declarative decoder ADR](declarative-decoder-adr.md), [IR specification](declarative-ir-spec.md)
