---
name: rko-problem
description: Create, test and solve a native RKO optimization problem package in Rust from a problem statement or an existing model. Use when a user wants to optimize something with RKO random keys, add a problem reader, decoder, objective or verifier, or run and check an RKO problem from the command line. Needs Cargo; no Python and no LLM API.
license: Apache-2.0
---

# Author a native RKO problem

You write a small Rust package that defines one problem. RKO owns the search: never edit
`rko-core`, add a search algorithm or call a model provider from the package.

## 1. Agree on the formulation

Read the original statement, model or code. Write down, and ask the user to confirm:

- the data, with units, ranges and how items refer to each other;
- what a solution is (a subset, an order, an assignment);
- every hard constraint;
- the objective, its direction and its exact arithmetic, including rounding;
- what the original has that this package will not support.

Do not guess a missing constraint or direction, and do not turn a hard constraint into a
penalty without telling the user. Stop here until the user confirms the formulation.

## 2. Scaffold

Pick the family whose decision is closest: `knapsack` for a subset or yes/no choices with
JSON data, `tsp` for an order or priorities with a text format. Install the command once from
an RKO checkout with `cargo install --locked --path engines/rust/rko-cli`.

`NAME` is the new directory and package name, `FAMILY` the family and `RKO` the checkout:

```bash
rko new "$NAME" --family "$FAMILY" --core-path "$RKO/engines/rust/rko-core"
cd "$NAME"
cargo test --release --locked
```

For a package that must build on other machines, replace `--core-path` with
`--core-rev COMMIT`, a full commit id of the public repository. The tests must pass before
you edit anything.

## 3. Adapt the problem

Work in this order. Each file starts with a header that states its contract; keep it true.

| File | Write |
| --- | --- |
| `src/lib.rs` | The confirmed formulation, under `Specification`. |
| `src/instance.rs` | Typed data. Read once, bound the file size, and check sizes, ids, references, dimensions, ranges and finite numbers. Reject what you do not support by name. |
| `src/verify.rs` | `Claim` and a checker of every constraint and of the objective, recomputed from the instance. |
| `src/objective.rs` | Finite cost to **minimize**; negate a maximized value. `is_feasible` must separate feasible costs from penalties. |
| `src/decoder.rs` | Keys in `[0, 1)` to a decision. Deterministic, no I/O, no allocation per call. |
| `src/problem.rs` | Number of keys, buffers and the claim built from a decision. |
| `src/report.rs` | JSON fields of the solution. Every one must be checked by `saved_claim` or `verify`. |
| `instances/` | A `tiny` instance small enough to enumerate, and a realistic one. |
| `tests/library.rs` | The checks of step 4. |

Leave `build.rs`, `src/main.rs`, `src/cli.rs`, `src/input.rs`, `src/solve.rs`,
`src/telemetry.rs` and `tests/cli.rs` as they are.

The verifier is the judge, so it must not import `decoder` or `objective`, call them, or
reuse values they computed. Never weaken it to make a run pass.

## 4. Test

Cover in `tests/library.rs`:

- each malformed or invalid input, checking the reason and not only that it fails;
- known solutions, accepted and rejected, one per constraint and one per wrong total;
- ties and keys at 0 and just below 1;
- several hundred random key vectors: each decodes to a claim that `verify` accepts, or to a
  cost that `is_feasible` rejects;
- the optimum of `tiny` by enumeration, from its own copy of the numbers and its own
  arithmetic, never better than what the solver reports;
- equal results for equal seeds with one worker, and different keys for another seed.

Then break the decoder on purpose, for example by ignoring a constraint, and confirm that no
result is reported. Restore it.

## 5. Build, run and inspect

`INSTANCE` is an instance file:

```bash
cargo test --release --locked
cargo build --release --locked
"target/release/$NAME" validate --instance "$INSTANCE"
"target/release/$NAME" solve --instance "$INSTANCE" --seed 1 --threads 1 --max-evaluations 2000 > solution.json
"target/release/$NAME" verify --instance "$INSTANCE" --solution solution.json
```

Exit code 0 is success, 1 a data, engine or verification error and 2 a usage error. In
`solution.json` check that:

- `status` is `ok`; `no_result` means that no feasible solution was found;
- `objective` has the direction and units the user confirmed;
- each entry of `searches` has the expected `stop_reason`, and `evaluations` matches the
  budget, which applies to each search separately;
- `core` names the expected revision and `dirty` is not `true`.

## 6. Report

Tell the user the objective value, the seed, the budget, the core revision, which tests ran
and what is not supported. The result is a verified feasible solution of a heuristic: do not
call it optimal unless an independent method proved it.
