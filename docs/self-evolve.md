# Experimental decoder evolution

[Documentation index](index.md) · [Native problem packages](native-problems.md) ·
[Coding agents workflow](coding-agents.md)

## Native Rust decoders

`rko-evolve` improves `src/decoder.rs` of any [native problem package](native-problems.md)
following the `rko new` contract (defaulting to `examples/native-knapsack`, and supporting
external packages such as `examples/native-tsp`) by hill climbing. A coding harness that
you already use, such as Claude Code, Codex or Pi, writes the proposals in its own session.
RKO calls no model, stores no key and needs no Python here. The command is experimental,
runs on Linux and is built from a checkout:

```bash
git clone https://github.com/MarcosPTProenca/rko-solver
cd rko-solver
cargo install --locked --path engines/rust/rko-evolve
```

## Build the runtime image

Candidates are compiled and run only in rootless Podman with cgroup v2 and the `cpu`, `memory`
and `pids` controllers delegated to your user. Without them every command that would run a
candidate fails; there is no host fallback and no option that adds one. If `rko-evolve qualify`
reports a missing controller although `podman info` lists it, the current session or unit was
started without delegation; run the command through
`systemd-run --user --wait --pipe --property=Delegate=yes`. The image contains the
toolchain, the vendored dependencies and the trusted sources of one commit. Build it from the
commit that built the command:

```bash
revision=$(git rev-parse HEAD)
context=$(mktemp -d)
git archive "$revision" Cargo.toml engines/rust/rko-core examples/native-knapsack \
  engines/rust/rko-evolve/Containerfile | tar -x -C "$context"
podman build --tag localhost/rko-native-evolve --build-arg RKO_CORE_REVISION="$revision" \
  --file "$context/engines/rust/rko-evolve/Containerfile" "$context"
podman image inspect --format '{{.Id}}' localhost/rko-native-evolve
```

For another native problem package (for example `examples/native-tsp` or a package created
with `rko new`), pass `PACKAGE_DIR` and `PACKAGE_BIN` as build arguments. The image builds
an immutable `/opt/rko/bin/verifier` binary from the untouched package at image build time
so candidate decoders can never modify or bypass `verify.rs`, `objective.rs` or `instance.rs`:

```bash
git archive "$revision" Cargo.toml engines/rust/rko-core examples/native-knapsack \
  examples/native-tsp engines/rust/rko-evolve/Containerfile | tar -x -C "$context"
podman build --tag localhost/rko-native-evolve-tsp \
  --build-arg RKO_CORE_REVISION="$revision" \
  --build-arg PACKAGE_DIR=examples/native-tsp \
  --build-arg PACKAGE_BIN=rko-tsp \
  --file "$context/engines/rust/rko-evolve/Containerfile" "$context"
```

`qualify` checks the restrictions from inside a container and names the first one that is
missing. It also refuses mounts that the engine adds by configuration: on Fedora and RHEL,
an empty `~/.config/containers/mounts.conf` removes the default `/run/secrets`.

The build downloads the base image and the locked crates. Later containers have no network. The
command compares the revision label of the image with its own, so keep both for the life of a
campaign and of its exports.

## Run a campaign

`skills/rko-evolve/SKILL.md` has the configuration, the steps for an agent and the resume table.
Copy or link its directory into the skill directory of your harness. In short:

```bash
rko-evolve create "$CAMPAIGN" --config "$CONFIG"
rko-evolve qualify "$CAMPAIGN"
rko-evolve calibrate "$CAMPAIGN"
rko-evolve request "$CAMPAIGN"
rko-evolve submit "$CAMPAIGN" --request "$REQUEST" --source "$SOURCE" --hypothesis "$HYPOTHESIS"
rko-evolve approve "$CAMPAIGN" --sha256 "$HASH" --reviewed-local-work
rko-evolve reject "$CAMPAIGN" --reason "$REASON"
rko-evolve status "$CAMPAIGN"
rko-evolve stop "$CAMPAIGN"
rko-evolve export "$CAMPAIGN" --output "$EXPORT"
rko-evolve replay "$EXPORT" --sha256 "$HASH" --instance "$INSTANCE"
```

`create` freezes the seed, the instances with their exact optima, the solver seeds, the
evaluations per search, the margin and the limits. `calibrate` measures the seed. Each `request`
reserves one attempt before the harness sees it, and only one can be open. `submit` screens the
file without running it. `approve` runs it; `reject` closes the attempt instead.

The loss of a cell for the built-in Knapsack family is `(optimum - verified profit) / optimum`.
For external packages (`family` other than `"knapsack"`), set `objective_direction` to
`"minimize"` or `"maximize"` and optionally provide per-instance positive `references`: with
references, loss is `(verified - reference) / reference` (minimize) or
`(reference - verified) / reference` (maximize); without references, loss is the verified
objective (minimize) or its negation (maximize). In every case, lower loss is better and
every witness is verified independently by the immutable verifier. The score is the mean over
instances of the mean over seeds. A candidate becomes the incumbent only if its score is lower
than the current incumbent by more than `min_improvement`. A tie, a candidate that only beats
the seed, and any failed, partial or unverifiable cell are rejections.

| Limit | Default | Ceiling |
| --- | --- | --- |
| `proposals` | 10 | 10 |
| `cpu_seconds`, charged as container wall time on one processor | 1800 | 1800 |
| `elapsed_seconds` since `calibrate`, reviews included | 5400 | 5400 |
| `compile_seconds` | 300 | 600 |
| `cell_seconds` | 20 | 60 |
| `patience`, consecutive attempts without progress | none | 10 |

Work starts only if its worst case still fits, and that reservation is written before it starts.
One evaluation reserves `compile_seconds + 40`, plus `cell_seconds + 40` per cell (`cell_seconds +
95` for external packages, whose verifier has its own container). A cell is one instance with one
solver seed. `create` and `batch-authorize` refuse limits below one reservation: with the defaults,
an external package can have at most 12 cells. Fewer cells leave room for more proposals.
If the controller dies during an evaluation, the reservation stays charged and the campaign
blocks. Check that nothing runs, then give the attempt up:

```bash
podman ps --all --filter label=io.rko.evolve
rko-evolve reject "$CAMPAIGN" --reason "$REASON" --confirmed-stopped
```

A runtime failure, such as a container that cannot be removed, ends the campaign. `approve` and
`reject` exit 0 when they reach a verdict, so read `status` in the document.

`replay` runs one instance with the evaluations of the campaign unless `--max-evaluations` says
otherwise. To score a reviewed decoder on several instances that the search never saw, with
references and several seeds, `create` a second campaign with that decoder as `seed_decoder` and
those instances, and run only `calibrate`. Keep those instances out of every other campaign.

## Authorized batch

Reviewing each hash before it runs stays the default. The owner can instead authorize a batch
of 1 to 20 attempts once; its candidates then **run without anyone reading them first**:

```bash
rko-evolve batch-authorize "$BATCH" --config "$CONFIG" --attempts 20 --run-without-review
rko-evolve batch-next "$BATCH"
rko-evolve batch-submit "$BATCH" --request "$REQUEST" --source "$SOURCE" --hypothesis "$HYPOTHESIS"
rko-evolve batch-status "$BATCH"
rko-evolve batch-stop "$BATCH"
rko-evolve batch-export "$BATCH" --output "$EXPORT"
```

`batch-next` calibrates when needed and returns the open request; calling it again returns the
same one. `batch-submit` screens the source and evaluates it at once, in the same container,
verifier and screen as `approve`. The harness alternates the two until the status is no longer
`requested`.

The attempts are split over linked campaigns under `$BATCH/campaigns/`, each with at most 10.
A linked campaign starts from the previous incumbent, which it measures again, with the same
protocol, and inherits the seen sources and the patience count. `--cpu-seconds` and
`--elapsed-seconds` set one total for the batch, at most the configured limit of a campaign
times the number of campaigns, which is also the default. Requests of a linked campaign carry no
feedback from earlier ones; a repeated source is still refused and uses an attempt.

The batch ends when the attempts are used, patience or a budget runs out, the runtime fails or
`batch-stop` is called. `batch-stop` cannot interrupt a running evaluation. A runtime that does not qualify runs nothing; `batch-next` resumes
later. If the controller dies during an evaluation, that attempt is never run again: check that
no container runs, then `rko-evolve reject "$BATCH/campaigns/N" --reason "$REASON"
--confirmed-stopped` and call `batch-next`.

### Review before adoption

Nothing adopts a result. The campaign exports and the timeline say `review: pending`. Before you
use a decoder, read it and check that its search spends the evaluations it reports: an unread
candidate can stay contained and still game the development score, and then steer every later
attempt of the batch.

### Timeline

`batch-export` writes `timeline.json` (`timeline_version` 1), every retained decoder under
`decoders/<sha256>.rs` and `incumbent-loss.svg`, the verified incumbent loss against elapsed
seconds drawn from the timeline alone. Each entry is a calibration or an attempt with its
campaign, index, times, parent, source and incumbent hashes, provenance with the hypothesis,
`authorization`, verdict and reason, loss, cells and charged seconds. A fact that was not
recorded is `null`; an interrupted execution has the verdict `unknown_end`, an unused request
`open`.

## Threat model of the native command

Trusted: the owner and their account, the campaign directory, the installed command, the image,
Podman, the kernel, and the Rust toolchain inside the image. Untrusted: the bytes of a proposed
`decoder.rs`, the compiler output, the executable and everything it prints.

| Attempt of a hostile `decoder.rs` | Defense |
| --- | --- |
| Change the reader, objective, verifier, core, manifest, lockfile or tests | One bounded file replaces `src/decoder.rs` in a copy that dies with its container. The originals are in a read-only image. |
| Read host files with `include_str!`, `#[path]` or `std::fs` | No host path is mounted; source, executable, instance and results travel through pipes. |
| Read credentials or `env!` | The host environment is not passed on. |
| Use the network | Containers have only a loopback interface. |
| Use `unsafe`, `extern` or link attributes | The package forbids `unsafe`; the container also has no capabilities, `no_new_privs`, seccomp and an unprivileged user. |
| Hang, exhaust memory, fork or flood the output | Time, memory, process and output limits, enforced inside and outside the container. |
| Leave files or symbolic links for the evaluator | The evaluator reads no file from a container, and every cell has a new one. |
| Print a forged result or exit early | The command verifies the witness against its own copy of the instance and recomputes the profit. |
| Run before anyone read it (authorized batch) | The same container limits; the reading happens before adoption, not before execution. |
| Hide code from the reviewer | Only printable ASCII is accepted, and the approved hash is checked again on the bytes that are compiled. |

`submit` also refuses identifiers such as `include_str`, `fs`, `process`, `extern`, `unsafe`,
`static` and every package path except `crate::instance`. This narrows a review. It is not the
security boundary.

What it does **not** stop:

- A candidate runs in the same process as the search. It can lie about evaluations or seeds, or
  search in ways the contract forbids. Its solution is still feasible and its profit is correct,
  but its work is not proven. The review has to find this.
- A candidate can memorize or fit the development instances. Held-out instances are needed for
  any wider claim; see [locked studies](confirmation-study.md). The one
  [sealed study](https://github.com/MarcosPTProenca/rko-solver/tree/main/benchmarks/confirmation_study)
  succeeded for TSP and not for Knapsack.
- A flaw in the kernel, Podman or its helpers can break the isolation. This is not a service for
  hostile code.
- The command cannot know who runs `approve`. A harness that can run commands in your account can
  also write to the campaign directory. Restrict its permissions if that matters to you.
- Provider, harness, model, temperature and usage are what the submitter declares. The journal
  records each undeclared one as `unknown`; it does not keep the harness prompt or transcript.

The image and the frozen files identify an evaluation. Hashes prove identity, not safety. A
campaign gives development evidence only, no statistical result and no change of a default.

## Tested boundary

On each push, and on pull requests that change more than Markdown files, CI builds one image
for `examples/native-knapsack` and one for `examples/native-tsp` from the checked-out commit and
runs real rootless Podman containers:

| Package | Ignored test | What it exercises |
| --- | --- | --- |
| Knapsack | `--test isolation` | A campaign with export and replay, and hostile decoders. |
| TSP | `--test isolation_tsp` | A minimizing external campaign: verification by the image's verifier, strict improvement, export and replay. |
| Both | `--test isolation_study` | A tiny [sealed study](confirmation-study.md#study-tooling) with a fake seed: freeze, cohort, collection and report. It needs both images. |

Other packages that follow the `rko new` contract use the same path, but none of them is tested
individually. This is technical evidence, not a claim about solution quality.

To run the TSP test on your own host, build the `rko-native-evolve-tsp` image as above from a
clean checkout of the commit under test, then run it in a delegated session. It fails when the
variable, Podman or the image is missing:

```bash
export RKO_NATIVE_EVOLVE_TSP_IMAGE=$(podman image inspect --format '{{.Id}}' localhost/rko-native-evolve-tsp)
systemd-run --user --wait --pipe --collect --property=Delegate=yes --working-directory="$PWD" \
  --setenv=PATH --setenv=HOME --setenv=RKO_NATIVE_EVOLVE_TSP_IMAGE \
  cargo test --manifest-path engines/rust/rko-evolve/Cargo.toml --release --locked \
  --test isolation_tsp -- --ignored --test-threads 1
```

## Scope

The `random-edit` and `study-*` commands run the registered
[confirmation study](confirmation-study.md#study-tooling) over finished campaigns.

A campaign gives development evidence only. The earlier Python
pilot, its Pi transport and its locked studies are preserved at revision
[`284653b`](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/docs/self-evolve.md).
