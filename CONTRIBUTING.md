# Contributing

Contribute to `MarcosPTProenca/rko-solver`, branch `main`. Read [AGENTS](AGENTS.md)
for repository coding conventions and [current limitations](docs/status.md) before
interpreting a passing test suite as release or scientific validation.

## Development setup

The product is Rust only. Use a [Rust toolchain](https://rustup.rs/) (1.90 or newer). The
repository gates and documentation site are small developer scripts that additionally need
Python 3.12 and [uv](https://docs.astral.sh/uv/); neither is needed to build or run RKO.

```bash
git clone https://github.com/MarcosPTProenca/rko-solver.git
cd rko-solver
cargo build --release
uvx pre-commit install
```

## Validate a change

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --release
cargo deny check
python3 tools/architecture_gate.py
uvx pre-commit run --all-files
uvx pre-commit run --all-files --hook-stage pre-push
uv run --no-project --with lizard==1.25.1 --with vulture==2.14 --with mypy==1.19.1 \
  --with pytest==9.2.0 --with pyyaml==6.0.3 --with mkdocs==1.6.1 pytest tests -q
```

The quality gate keeps files under 600 lines and functions under complexity 10, 100 lines and
6 parameters, and forbids explanatory comments inside functions. Code that predates these limits
is recorded in `.quality/*.json`: it may stay but never get worse. After improving a recorded
function, run `tools/quality_gate.py --tighten` and commit the smaller baseline. Never
regenerate a baseline to make a failure pass.

[`architecture.toml`](architecture.toml) declares the layer and allowed dependencies of every
package, the module boundaries of problem packages and each reviewed inclusion of another
package's file. `tools/architecture_gate.py` needs Python 3.12, Cargo and Git, and reports rule,
source, target and file. A new package, dependency or inclusion changes the contract in the same
pull request; an entry that nothing uses fails too.

Coverage is a ratchet: `rko-core` must keep at least 93 percent line coverage from its own tests,
benchmark runners excluded. Run `cargo llvm-cov -p rko-core --release
--ignore-filename-regex '(bench|/bin/)' --summary-only` locally.

`engines/rust/rko-core/tests/golden_runs.rs` freezes seeded results of every algorithm preset.
If a behavior change is intended, run it with `RKO_UPDATE_GOLDEN=1` and review the diff of
`tests/golden/runs.txt`.

The [weekly mutation workflow](.github/workflows/mutation.yml) runs `cargo-mutants` on core
modules; `tools/mutation_report.py` fails when a module drops below its recorded floor.

## Automation and policy

Pull requests merge only when the required CI checks pass. A new Markdown file outside `docs/`
navigation and the allowlist in `tools/document_noise_gate.py` fails that gate.

[Dependabot](.github/dependabot.yml) updates Cargo lock files and pinned GitHub Actions. When a
Cargo update fails the license inventory check, regenerate
`engines/NATIVE_THIRD_PARTY_LICENSES.txt` with `python3 tools/third_party_licenses.py`.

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
