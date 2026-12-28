# Extend the core

[Documentation index](index.md) · [Architecture](architecture.md)

Most needs are met by a [problem package](native-problems.md) without touching the core.

## A new metaheuristic

1. Add `engines/rust/rko-core/src/mh/NAME.rs` with a `run(&Spec, &mut Context)` entry that
   evaluates every candidate through `Search`.
2. Register it in `mh/mod.rs` (`Algorithm`, `NAMES`, `RUNNERS`) and validate its parameters.
3. Add its offline values and online axes to `presets.rs`.
4. Add tests, then freeze its runs: add the case to `tests/golden/runs.txt` and run
   `RKO_UPDATE_GOLDEN=1 cargo test -p rko-core --test golden_runs`.
5. Record the source in [the references](references.md).

## Operators and policies

Behavior changes are opt-in `Config` fields that keep the existing default. Hot loops must not
allocate per evaluation. A claim of better quality or speed needs its own measurement; tests
only show correctness.
