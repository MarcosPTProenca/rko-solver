# Coding agents and Self-Evolve workflow

[Documentation index](index.md) · [Native command line](native-cli.md) · [Self-Evolve reference](self-evolve.md)

RKO is designed to work with external coding harnesses — **Claude Code**, **Codex**, **Pi** and
any other terminal-capable agent — through its native Rust CLI and portable Agent Skills
(`skills/rko-problem/SKILL.md` and `skills/rko-evolve/SKILL.md`).

RKO does **not** embed an LLM API, provider SDK or credential store. The coding harness runs in
its own authorized session, writes Rust problem code in an external Cargo package, and invokes
compiled native executables. The `rko-core` search engine is statically linked and never modified
by the agent.

## End-to-end workflow

### 1. Initialize an optimization problem

Install the `rko` scaffold binary once from a checkout of `rko-solver` (requires Rust 1.90+ and
a C linker; no Python):

```bash
cargo install --locked --path engines/rust/rko-cli
```

Confirm the mathematical formulation first (data schema, units, decision representation, hard
constraints, objective direction and exact arithmetic), then scaffold an external Cargo package
using the closest template family (`knapsack` for subset/binary choices with JSON input; `tsp`
for permutation/ordering problems with text input):

```bash
rko new my-problem --family knapsack --core-path /path/to/rko-solver/engines/rust/rko-core
cd my-problem
cargo test --release --locked
```

For portable packages that build on other machines, replace `--core-path` with
`--core-rev <40-digit-commit>` pointing to a commit in the public repository. Record the
confirmed formulation under `Specification` in `src/lib.rs`.

### 2. Create an instance reader

Implement `src/instance.rs` to parse the problem file **once**, outside the search loop:

- Set `MAX_FILE_BYTES` and validate sizes, identifiers, cross-references, dimensions, ranges and
  finite numeric values.
- Wrap JSON inputs in `input::Object` and reject unsupported fields or problem features by name.
- Expose `dimension` (the random-key vector length) and `summary` (instance metadata that saved
  solutions must match).
- Return an immutable typed `Instance` shared across solver workers.

### 3. Implement a decoder

Implement `src/decoder.rs` to map a random-key vector `keys: &[f64]` with values in `[0, 1)` to
a domain decision:

- Keep decoding **deterministic**, bounded in time and memory, and free of I/O or per-evaluation
  heap allocations in the hot path.
- Never modify `rko-core` or add a custom metaheuristic loop; RKO owns the search algorithms,
  elite pool, RNG streams and stopping criteria.

### 4. Define the objective function

Implement `src/objective.rs`:

- Define `Choice` (the decision taken per key) and return a finite `f64` cost to **minimize**
  (negate a maximized domain objective).
- Implement `is_feasible` to separate valid feasible costs from penalty values.
- Build the `Claim` struct representing the decoded solution for JSON output.

### 5. Implement an independent verifier

Implement `src/verify.rs` as an independent judge:

- Define `Claim`, its `DIRECTION` (`minimize` or `maximize`) and `value`.
- Recompute every hard constraint and the exact domain objective directly from `Instance` and
  `Claim`.
- **Never** import `decoder` or `objective`, call them, or reuse values they computed.
- Check every field of `Claim`; the template's `tests/cli.rs` mutates each field and asserts
  that `verify` rejects the tampered document.

### 6. Execute correctness tests

Add problem-specific tests in `tests/library.rs` covering:

- Malformed and out-of-range inputs (asserting the failure reason, not only nonzero exit).
- Known feasible solutions (accepted) and invalid solutions (one per constraint and one per
  wrong objective total, all rejected).
- Tie-breaking and boundary keys (`0.0` and values just below `1.0`).
- Several hundred random key vectors verifying that every decoded candidate is either accepted
  by `verify` or rejected by `is_feasible`.
- Brute-force enumeration of a `tiny` instance using independent arithmetic; confirm the solver
  never reports a better objective than the exact optimum.
- Determinism: identical seeds with `--threads 1` yield identical results, while distinct seeds
  explore distinct keys.

Run the full package test suite:

```bash
cargo test --release --locked
```

As a sanity check on the verifier, temporarily break one constraint in `src/decoder.rs`, confirm
that no invalid solution is accepted, and restore the decoder.

### 7. Execute the solver via the CLI

Build the release executable and run `validate`, `solve` and `verify`:

```bash
cargo build --release --locked
target/release/my-problem validate --instance instances/tiny.json
target/release/my-problem solve \
  --instance instances/tiny.json \
  --seed 7 \
  --threads 1 \
  --max-evaluations 2000 \
  --format json > solution.json
target/release/my-problem verify \
  --instance instances/tiny.json \
  --solution solution.json
```

Currently supported `solve` flags are `--instance`, `--seed`, `--max-evaluations`,
`--time-limit`, `--threads` and `--format json`. Unknown flags or missing values exit `2` with
empty stdout; data, solver or verification errors exit `1`.

### 8. Interpret structured results

Inspect the versioned JSON document written by `solve`:

| Field | What to check |
| --- | --- |
| `status` | `ok` when a verified feasible solution was found; `no_result` when none was found. |
| `objective` | Matches the confirmed optimization direction (`minimize` / `maximize`) and units. |
| `searches` | Each worker's `stop_reason` and `evaluations` match the configured budget (applied per search). |
| `core` | Records the pinned `rko-core` revision and confirms `dirty` is not `true`. |

Do not report a heuristic solution as optimal unless an independent exact method proved it.

### 9. Propose decoder improvements (Self-Evolve)

To improve a decoder iteratively without touching `rko-core`, use `rko-evolve` (see
[Self-Evolve reference](self-evolve.md) and `skills/rko-evolve/SKILL.md` for image setup and
configuration details):

```bash
rko-evolve request "$CAMPAIGN"
```

Read the returned request JSON (`request_sha256`, incumbent source and loss, panel summary,
contract bounds and prior attempts). Produce one complete replacement `decoder.rs` making one
focused change per attempt, then submit it with explicit provenance:

```bash
rko-evolve submit "$CAMPAIGN" \
  --request "$REQUEST_SHA256" \
  --source "$NEW_DECODER_PATH" \
  --hypothesis "Short falsifiable description of the decoder change" \
  --harness "claude-code|codex|pi (version)" \
  --model "model-id-or-unknown" \
  --usage "reported-usage-or-unknown"
```

`submit` screens the source statically without executing it and transitions the attempt to
`pending_review` (or `rejected` with a reason).

### 10. Execute controlled hill-climbing experiments

Initialize and calibrate a campaign once before the first proposal (all limits and instances
freeze at `create`):

```bash
rko-evolve create "$CAMPAIGN" --config "$CONFIG"
rko-evolve qualify "$CAMPAIGN"
rko-evolve calibrate "$CAMPAIGN"
```

For each submitted proposal, review the exact file at `source_path`, its `source_sha256`, the
diff against the incumbent and its loop bounds. Only after explicit human approval of that hash,
evaluate or reject the proposal inside the isolated rootless Podman container (no network,
delegated cgroup v2 `cpu`, `memory` and `pids` controllers, no host fallback):

```bash
rko-evolve approve "$CAMPAIGN" --sha256 "$SOURCE_SHA256" --reviewed-local-work
# or
rko-evolve reject "$CAMPAIGN" --reason "Reason for rejection"
```

Use `rko-evolve status "$CAMPAIGN"` to inspect or resume after an interruption,
`rko-evolve stop "$CAMPAIGN"` to close a campaign, and `rko-evolve export` /
`rko-evolve replay` to reproduce a recorded decoder hash against an instance.

### 11. Accept or reject changes based on evidence

`rko-evolve` enforces strict hill climbing:

- `advanced`: mean panel loss fell strictly below the current incumbent by more than
  `min_improvement`, with every cell verified independently.
- `rejected`: ties, candidates that only beat the seed (not the incumbent), or any failed,
  partial or unverifiable cell.
- `halted`: container/runtime failure; stop and inspect rather than falling back to the host.

Panel progress is development evidence only. Generalization or scientific superiority claims
require the sealed confirmation protocol tracked in
[#179](https://github.com/MarcosPTProenca/rko-solver/issues/179).

## Immutable Self-Evolve boundary

During Self-Evolve, the coding agent is permitted to edit **only `src/decoder.rs`**. The
following components are fixed outside the proposer's editable scope and must never be altered
to produce artificial improvements:

- Instance reader (`src/instance.rs`) and evaluation instances
- Objective function (`src/objective.rs`) and problem constraints
- Independent verifier (`src/verify.rs`)
- Search engine (`rko-core`)
- Dependency manifests (`Cargo.toml`, `Cargo.lock`), build scripts, tests and container image
- Campaign configuration, frozen panel, seeds, budgets and stopping limits

## Known CLI and Self-Evolve gaps

This guide documents only implemented commands. Two follow-up capabilities are tracked as open
issues rather than assumed to exist today:

- **Generalizing `rko-evolve` beyond Knapsack** ([#361](https://github.com/MarcosPTProenca/rko-solver/issues/361)):
  today `rko-evolve` targets only `examples/native-knapsack` on Linux with rootless Podman.
  Steps 1–8 work for any external Rust problem package; steps 9–11 currently apply to the
  Knapsack family until #361 lands.
- **CLI algorithm and preset selection** ([#362](https://github.com/MarcosPTProenca/rko-solver/issues/362)):
  scaffolded `solve` executables do not yet expose flags to select individual metaheuristics,
  adaptation modes or target costs without editing `src/solve.rs`.
