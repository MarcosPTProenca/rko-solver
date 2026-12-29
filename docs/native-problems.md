# Native problem packages

[Documentation index](index.md) · [Native command line](native-cli.md)

A native problem package is an independent Cargo package (its own workspace and lock file)
that links `rko-core`, defines one problem and builds one executable. Nothing in it needs
Python. The repository has two, and `rko new` copies them:

| Family | Example | Decision | Instance format |
| --- | --- | --- | --- |
| `knapsack` | `examples/native-knapsack` | subset, maximize profit | JSON |
| `tsp` | `examples/native-tsp` | order, minimize tour length | TSPLIB subset |

They are examples built from a checkout, not published packages, and make no performance
claim.

## Create a package

Run from the repository root with Rust 1.90 or newer:

```bash
cargo install --locked --path engines/rust/rko-cli
rko new ../my-problem --family tsp --core-path engines/rust/rko-core
cd ../my-problem
cargo test --release --locked
```

The directory must not exist; its last component is the package and executable name (at most
40 lowercase letters, digits or `-`). The new package is the tested example with that name,
so it builds and passes its tests before any edit. The core source is always explicit:

- `--core-path DIRECTORY` links a local checkout. The package follows that checkout, and
  each result records its revision and whether it had uncommitted changes.
- `--core-rev COMMIT` pins a full commit id of the public repository in `Cargo.toml` and
  `Cargo.lock`. The first build downloads it.

`Cargo.lock` also pins the other dependencies; build with `--locked` to keep them.

## Author a problem with a coding agent

`skills/rko-problem/SKILL.md` is a portable [Agent Skill](https://agentskills.io) with the
steps from the original formulation to a verified result. Copy or link the `rko-problem`
directory into the skill directory of your harness, for example `~/.claude/skills/` for
Claude Code; for Codex, Pi and others, see their documentation. The skill uses only files and
the command line. RKO calls no language model, and you confirm the formulation before code is
written. The tests run the commands of the skill with a shell, not with a live agent.

## Files

| File | Role |
| --- | --- |
| `src/lib.rs` | Specification: data, decision, constraints, objective, keys, unsupported cases |
| `src/instance.rs` | Reader and validated, immutable data, with the number of keys |
| `src/decoder.rs` | Keys to a decision |
| `src/objective.rs` | Decision to a cost that the engine minimizes, and to a claimed solution |
| `src/verify.rs` | Claimed solution and its independent check |
| `build.rs`, `tests/cli.rs` and the other files of `src/` | Independent of the problem |

In the repository the common files exist once, in `examples/native-knapsack`, and
`examples/native-tsp` refers to them by path. A scaffolded package has its own copy.

**Reader.** `input::load` reads the file once, before the search, stops at `MAX_FILE_BYTES`
and calls `Instance::parse`. A reader must check sizes, ids, references,
dimensions, ranges and finite numbers, and name what it does not support. For JSON, derive
`serde::Deserialize` with `deny_unknown_fields` and wrap each structure in `input::Object`,
because `serde` alone also accepts an array of the fields. For another format, write a parser
that returns the same typed `Instance`, as `examples/native-tsp/src/instance.rs` does.

**Decoder.** `decode` receives the instance, one key in `[0, 1)` per element, reusable
`Scratch` buffers and the decision to fill. Keep it deterministic and free of I/O and of
allocation per call. To improve the search, edit only this file and rebuild. The verifier
does not use the decoder or the objective, so a wrong decoder cannot approve its own result:
an over-capacity selection ends in `no_result`, and a tour that is not a permutation ends in
a verification error. No decoder is guaranteed to reach a feasible or optimal solution.

## Build and run an example

```bash
cargo build --release --locked --manifest-path examples/native-knapsack/Cargo.toml
BIN=examples/native-knapsack/target/release/rko-knapsack
INSTANCE=examples/native-knapsack/instances/tiny.json
$BIN validate --instance "$INSTANCE"
$BIN solve --instance "$INSTANCE" --seed 7 --max-evaluations 20000 --threads 1 > solution.json
$BIN verify --instance "$INSTANCE" --solution solution.json
```

For the TSP, use `native-tsp`, `rko-tsp` and `instances/tiny.tsp`. `$BIN --help` lists the
options.

## Instance formats

**Knapsack.** One JSON object of at most 8 MiB:

```json
{"format_version": 1, "capacity": 10, "items": [{"id": "a", "weight": 6, "profit": 9}]}
```

Unknown fields are rejected. There are 1 to 100000 items with unique ids of 1 to 128 bytes;
capacity, weights and profits are non-negative integers, and total weight and total profit
are at most 2^53.

**TSP.** A UTF-8 TSPLIB file of at most 1 MiB with 3 to 2000 cities:

```text
NAME : tri
TYPE : TSP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 0
3 0 4
EOF
```

The four keywords appear exactly once; `COMMENT` lines are ignored and `EOF` is optional. Ids
are 1 to `DIMENSION` in any order, and coordinates are finite and at most 1e6 in magnitude.
Distances are rounded with `floor(d + 0.5)`. Other keywords, sections, problem types and
distance types (`GEO`, `ATT`, `CEIL_2D`, explicit matrices) are rejected.

## Budgets and reproducibility

By default `solve` runs a fixed portfolio through `engine::run_portfolio`: offline BRKGA
`[50, 0.15, 0.10, 0.70]` and offline ILS `[0.10, 0.20]`, with no prefill.

- `--algorithms LIST` selects searches by name, separated by commas, with the parameters of
  `rko_core::presets`.
- `--adaptation adaptive` lets Q-learning control the parameters; the default is `fixed`.
- `--pool-size N` sets the capacity of the elite pool.

- `--max-evaluations N` limits **each search separately**, so the total is up to `N` times the number of searches.
- `--time-limit SECONDS` (default 10) is shared by the portfolio and also applies when an
  evaluation limit is given; each search reports which limit stopped it.
- `--threads N` caps the workers (default: one per search). `--seed` defaults to 0.

A run is repeatable with the same binary, seed, `--threads 1` and an evaluation limit that
is reached before the time limit. Multiworker runs depend on timing. A heuristic result is
not a proof of optimality.

## Output

Standard output carries one JSON document with `schema_version` 2. A `solve` document has
`status`, `feasible`, the solution fields, `objective` (direction and value), `searches`
(algorithm, seed, evaluations, stop reason, seconds), `evaluations` (total, initialization,
per search), `seed`, `configuration`, `core` (version, Git revision and dirty flag of
`rko-core`) and `timings` (read, solve, verify). The solution fields are `items`, `capacity`,
`selected`, `profit` and `weight` for the Knapsack, and `name`, `cities`, `tour` and `length`
for the TSP. The witness is verified against the instance before it is printed. Without a
feasible result, `status` is `no_result` and the witness fields are `null`.

`verify` checks the version, the status, the feasibility, the objective and every solution
field against the instance; it does not check telemetry, configuration, core identity or
timings.

Diagnostics go to standard error. Exit code 0 means success, 1 a data, engine or
verification error and 2 a usage error; a failed command prints no document. For a core
linked by path, the build reads the revision from Git; set `RKO_CORE_REVISION` when Git is
not available.
