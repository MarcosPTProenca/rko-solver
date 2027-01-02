# Contributing

Contribute to `MarcosPTProenca/rko-solver`, branch `main`. Read [AGENTS](AGENTS.md)
for repository coding conventions and [current limitations](docs/status.md) before
interpreting a passing test suite as release or scientific validation.

## Development setup

Use a [Rust toolchain](https://rustup.rs/) (1.90 or newer) and Git; building and running
RKO needs nothing else. The repository gates are the `xtask` workspace package. Only the
benchmark campaigns still use Python 3.12 and [uv](https://docs.astral.sh/uv/), until
[#431](https://github.com/MarcosPTProenca/rko-solver/issues/431) ports them.

```bash
git clone https://github.com/MarcosPTProenca/rko-solver.git
cd rko-solver
cargo build --release
cargo xtask install-hooks
```

## Validate a change

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --release
cargo deny check
cargo test -p xtask
cargo xtask hook pre-push
cargo xtask licenses --check
```

`cargo xtask hook pre-commit` runs the faster checks on staged files. `install-hooks` refuses when
`core.hooksPath` is set: call the two hook commands from the hooks there. After changing a
benchmark campaign, also run:

```bash
uvx ruff@0.15.7 check tests
uvx ruff@0.15.7 format --check tests
uv run --no-project --python 3.12 --with pytest==9.2.0 --with pyyaml==6.0.3 pytest tests -q
```

`cargo xtask quality` keeps files under 600 lines and functions under complexity 10, 100 lines and
6 parameters, and limits comments inside functions. `cargo xtask debt` counts functions of
complexity 8 or more, duplicated blocks and items that nothing names. Code that predates these limits
is recorded in `.quality/*.json`: it may stay but never get worse. After improving a recorded
function, run the gate with `--tighten` and commit the smaller baseline. Never raise a recorded
value to make a failure pass.

[`architecture.toml`](architecture.toml) declares the layer and allowed dependencies of every
package, the module boundaries of problem packages and each reviewed inclusion of another
package's file. `cargo xtask architecture` reports rule, source, target and file. A new package,
dependency or inclusion changes the contract in the same pull request; an entry that nothing uses
fails too.

Coverage is a ratchet: `rko-core` must keep at least 93 percent line coverage from its own tests,
benchmark runners excluded. Run `cargo llvm-cov -p rko-core --release
--ignore-filename-regex '(bench|/bin/)' --summary-only` locally.

`engines/rust/rko-core/tests/golden_runs.rs` freezes seeded results of every algorithm preset.
If a behavior change is intended, run it with `RKO_UPDATE_GOLDEN=1` and review the diff of
`tests/golden/runs.txt`.

The [weekly mutation workflow](.github/workflows/mutation.yml) runs `cargo-mutants` on core
modules; `cargo xtask mutation` fails when a module drops below its recorded floor.

## Automation and policy

A documentation page needs an entry in [`docs/SUMMARY.md`](docs/SUMMARY.md);
[the site guide](docs/documentation-site.md) covers building and publishing.

Pull requests merge only when the required CI checks pass. A new Markdown file outside `docs/`
navigation and the allowlist in `xtask/src/document_noise.rs` fails that gate.

[Dependabot](.github/dependabot.yml) updates Cargo lock files and pinned GitHub Actions. When a
Cargo update fails the license inventory check, regenerate
`engines/NATIVE_THIRD_PARTY_LICENSES.txt` with `cargo xtask licenses`.

The pull request description follows [the template](.github/pull_request_template.md). Report
security issues as described in [SECURITY](SECURITY.md), not in a public issue.

## Community conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). Report
unacceptable behavior through the owner's GitHub profile linked there.

## Bugs and pull requests

For a bug report, include a minimal problem package or failing input, the RKO revision, Rust
version, OS, algorithms, parameters, seed, thread limit and the complete error output. Remove
private data and credentials.

A pull request explains **why** the change is needed, the public contract it affects, tests
actually run and remaining limits. Add a focused regression test for a behavior fix. Do not
change algorithm semantics or defaults silently.

## Performance and scientific evidence

Do not run competing timing experiments alongside an active benchmark. Keep raw failures and
provenance, and predeclare workloads and comparison rules. `benchmarks/` holds frozen research
from the mixed-language repository; reproduce it at revision `284653b`.

## Before a release

A version in source is not evidence of publication. Publication needs the owner's separate
authorization and follows [RELEASING](RELEASING.md): preserve the attribution in
[NOTICE](NOTICE), review third-party additions and record a changelog entry.
