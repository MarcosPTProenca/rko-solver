# Contributing

## Primary product workflow — Rust-only

Read [VISION](VISION.md) and [AGENTS](AGENTS.md); the final selective consolidation
is tracked by [#357](https://github.com/MarcosPTProenca/rko-solver/issues/357). Build
new features in the single Rust core, native CLI and external problem crates; do not
add Python/C++ product interfaces, backends or provider APIs. See [native CLI](docs/native-cli.md)
and [migration](docs/migration.md). Run Cargo formatting, Clippy, tests and affected
repository CI; keep independent witness verification and a bounded fixed-work smoke.
Scientific claims require separately tracked qualification, not blockers for technical
PRs. Previous Python/C++ tooling below applies only to existing legacy paths and
isolated research during retirement; do not weaken current required checks or port
obsolete code just to preserve it.

Contribute to `MarcosPTProenca/rko-solver`, branch `main`. This is the standalone
library. Read [AGENTS](AGENTS.md)
for repository coding conventions and [current limitations](docs/status.md) before
interpreting a passing test suite as release or scientific validation.

## Development setup

The [architecture guide](docs/architecture.md) maps the public API, the three engines
(`src/rko_solver`, `engines/rust`, `engines/cpp`) and where to change what.

Use Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a [Rust toolchain](https://rustup.rs/).
[Installation/version boundaries](docs/installation.md) explain why this source checkout
can differ from a published package with the same version string:

```bash
git clone https://github.com/MarcosPTProenca/rko-solver.git
cd rko-solver
uv sync --locked --group dev
uv run --locked pre-commit install
```

Run tools from the repository root. NumPy is the only runtime Python dependency;
the native extension in `engines/` needs a Rust toolchain at build time. `uv sync`
rebuilds the extension when Rust sources change. Keep callback/result contracts
and packaged TOML/fixture resources intact.

## Validate a change

Start with tests covering the touched behavior, then run the complete checks on
an otherwise idle machine or CI:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --release
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python tools/quality_gate.py
uv run --locked lint-imports --no-cache
uv run --locked vulture
cargo deny check
uv run --locked pytest tests -q
uv run --locked pre-commit run --all-files
uv run --locked pre-commit run --all-files --hook-stage pre-push
uv build
```

The quality gate keeps files under 600 lines and functions under complexity 10, 100 lines and
6 parameters (Python and Rust, tests excluded), forbids explanatory comments inside functions and
stops `mypy` errors from growing per file. Code that predates these limits is recorded in
`.quality/*.json`: it may stay but never get worse, and a new violation always fails. After
improving a recorded function, run `uv run python tools/quality_gate.py --tighten` and commit
the smaller baseline. Do not regenerate the baselines with `--write-baseline` to make a failure
pass; refactor instead. `--skip-types` runs the fast subset used by the pre-commit hook.

Import Linter enforces the [import boundaries](docs/architecture.md#import-boundaries) configured
in `pyproject.toml`. It runs in the continuous-integration quality job and a local pre-commit hook
when library source files or the policy change. Run `uv run --locked lint-imports --no-cache` before
adding dependencies between package areas. `tests/test_import_boundaries.py` checks the same policy
against small isolated packages, including prohibited direct, indirect and type-only imports.
The modeling boundary intentionally checks direct numerical imports only: the public solver and
orchestration retain the supported model-conversion integration.

Every Python block in the README and `docs/*.md` is executed by
`tests/test_documentation_examples.py`: complete programs (with an
`if __name__ == "__main__":` guard) run as scripts, fragments run in order on their page with
`decode`, `objective`, `n_variables` and Knapsack data predefined, and `RKO.solve` is capped
at half a second. A block that cannot run in CI carries an invisible comment right before its
fence, `<!-- doc-test: skip <reason> -->` or `<!-- doc-test: requires cpp|numba|plotly -->`.
`test_property_fuzz.py` generates configurations, objective values and mutated parameter files
with Hypothesis; `RKO_FUZZ_SCALE=20` multiplies every example count for a deeper run (about a
minute at 20x). Failing examples are reproducible because Hypothesis runs derandomized. The Rust
core has seeded property tests in `engines/rust/rko-core/tests/properties.rs`; the crate stays
dependency-free, so they use its own `Rng` instead of `proptest`.
`test_best_cost_monotonic.py` checks, for generated portfolios on every engine, that the reported
best cost equals the lowest objective value any evaluation returned and that every history is
non-increasing, so no step between a search, the shared pool and the result can lose an improvement.
`test_brkga_survival_bound.py` checks, on a target of known uniform-key mass, that BRKGA's miss rate
stays under `(1 - mu)^(p + m*G)` (see `docs/guarantees.md`) and that every engine finds the target.
`test_golden_runs.py` freezes seeded results of every algorithm on the reproducible
configurations; if a behavior change is intended, regenerate with
`RKO_UPDATE_GOLDEN=1 uv run pytest tests/test_golden_runs.py` and review the
diff of `tests/golden/runs.json`.

Coverage is a ratchet from measured values, not a target: the Python package must keep at least
89 percent combined line and branch coverage (hosted runs measured 89.2 to 89.8 with the service and
reports extras and the C++ engine installed; the floor is `fail_under` in `pyproject.toml`) and the Rust engines at
least 93 percent line coverage from the Rust tests alone (measured 96.7, benchmark runners
excluded). Raise a floor when a change durably improves the measurement; never lower one to make
a change pass. Run `uv run --extra service --extra reports --group service-test pytest
tests --cov` and `cargo llvm-cov -p rko-core -p rko-cpp --release
--ignore-filename-regex '(bench|/bin/)' --summary-only` locally. Code that runs only in spawned
processes or the generated service container counts less than it should, so a number below the
floor needs a look at what is actually untested before anything else.

A performance gate (`benchmarks/engines/engine_ratio.py`, CI job `engine-ratio`) fails when the Rust engine's
throughput relative to the Python engine on the same Knapsack falls more than 30 percent below the
reference for the same processor model. The ratio depends on the processor: hosted runners mix AMD
EPYC 7763, 9V45, 9V74 and Intel Xeon 8573C, and BRKGA and SA read about 28 percent lower on a 9V45
than on a 7763, while one model repeats within 3 to 6 percent. So `https://github.com/MarcosPTProenca/rko-solver/releases/download/references-v1/engine-ratio-reference.json`
has one entry per model, built from CI runs, and an unknown model is measured and reported but not
gated. If a new model appears in the log, add its median from several CI runs; do not copy another
model's numbers. This is a regression gate and says nothing about absolute speed.

Mutation testing asks whether the tests would notice a deliberate bug: a tool makes one small
change at a time (`<` to `<=`, a return value replaced) and a mutant counts as killed when a test
fails. The [weekly workflow](.github/workflows/mutation.yml) runs `mutmut` on the Python modules
listed under `[tool.mutmut]` in `pyproject.toml` and `cargo-mutants` on the Rust core's pool,
operators, Q-learning, random-number, search and config modules (about 35 and 20 minutes; the Rust
run uses the default profile, which is eight times faster than release with the same survivors).
`tools/mutation_report.py` prints the score per module and fails when one drops below its floor in
`.quality/mutation-baseline.json`, five points under the measured score; a timeout counts as
killed and unviable or untested mutants count for nothing. To see survivors locally run
`mutmut run` and `mutmut results`, or `cargo mutants -p rko-core --file <file>` and read
`mutants.out/missed.txt`. A survivor is a question about the tests, not a defect: either add a test
that kills it or decide the mutation is equivalent to the original code.

Supported minimums, each tested in CI: Python 3.12, NumPy 2.3.2 (the first release with a
Python 3.14 wheel; the previous `>=2.0.0` bound could never be installed or tested on 3.14) and
Rust 1.90 (`rust-version`; the code compiles on 1.88 but not 1.85, and 1.90 is the tested floor).
The main job runs on Ubuntu, Windows and macOS. [Scheduled deep checks](.github/workflows/scheduled.yml)
run every night and on demand: the property and fuzz tests at 20x the example count and a larger
paired comparison of the C++ engine with the pinned C++ reference on TSP and Rastrigin (raw trials
are kept for 14 days). The comparison job asserts that every trial completed and was verified; it
does not assert statistical equivalence, so read the printed summary. A failed scheduled run only
marks the workflow red.

[CI](.github/workflows/ci.yml) checks Ubuntu/Windows/macOS, benchmark diagnostics, and
isolated wheel/sdist installations using `tools/smoke_installed.py`. A source-tree
import alone does not prove an installed package works. CI tests Python 3.12, 3.13
and 3.14; additional interpreter/platform support needs explicit coverage.

Documentation changes should keep relative links and runnable examples correct.
Keep the [README](README.md) as the entry point and detailed contracts in
[the documentation index](docs/index.md). Preserve a complete runnable first solve;
link optional-feature instructions instead of duplicating their full programs.
Keep [installation](docs/installation.md), [status](docs/status.md) and release notes
consistent with verified index publication, not only the source version string. Use [the extension guide](docs/extending.md)
when implementing an algorithm or replacing operators. Update the
[parameter reference](docs/parameters.md) alongside defaults or validation changes.
Link new user-facing pages from an existing guide.

## Automation and policy

Pull requests merge only when the required CI (continuous integration) checks pass.

`pre-commit install` registers two hook types. The commit hooks are fast: Ruff, import contracts,
the structure and comment gate, the document-noise gate for new Markdown, dead-code detection,
and a hook that regenerates the service image lock when `uv.lock` or `pyproject.toml` change.
The push hooks add the type-error ratchet and the debt counters. Run them without pushing with
`uv run --locked pre-commit run --all-files --hook-stage pre-push`. The hosted `quality-gate` job
runs the same checks plus the network-bound dependency audits (`pip-audit`, `cargo deny`).
`tests/test_repository_automation.py` fails when a hosted check that can run locally has no hook.
After pulling this change, run `uv run --locked pre-commit install` again to register the push hook.

A new Markdown file outside `docs/` navigation and the short allowlist in
`tools/document_noise_gate.py` fails that gate. Add the exact path only for maintained project
documentation; keep session notes in the ignored `temp_docs/` directory.

[Dependabot](.github/dependabot.yml) opens at most two grouped pull requests per ecosystem each
week, waits seven days after a release, and uses `lockfile-only` for Cargo and uv. It therefore
refreshes `Cargo.lock` and `uv.lock` within the existing constraints and never edits the exact
pins, the tested minimum NumPy, the qualified model-frontend extras or the studies' pinned
dependencies; change those by hand and say why. GitHub Actions are pinned to commit SHAs; the
bot updates the SHA, so adjust the version in the step name when it merges a new release. Cargo
updates change `Cargo.lock`, so regenerate `engines/THIRD_PARTY_LICENSES.txt` and
`engines/NATIVE_THIRD_PARTY_LICENSES.txt` with
`uv run python tools/third_party_licenses.py` when the license inventory check fails. A uv
update that moves a runtime dependency also changes the hash-pinned `requirements.lock` of the
service image, which the hosted `service` job compares with a fresh export; run
`uv run --locked pre-commit run service-lock --all-files`, which rewrites the file and fails
once, then commit the result.

The pull request description follows [the template](.github/pull_request_template.md). Report
security issues as described in [SECURITY](SECURITY.md), not in a public issue.

## Documentation website

Preview the same maintained Markdown with the built-in MkDocs theme:

```bash
uv run --locked --only-group docs mkdocs serve
```

Use the reported `/rko-solver/` URL. Docs tools are a separate locked group, not
runtime dependencies. Before a docs change, run:

```bash
uv run --locked --group docs pytest tests/test_documentation_site.py -q
uv run --locked --only-group docs mkdocs build --strict
```

Navigation is the publication allowlist; do not add ignored/internal material.
See [site maintenance and owner setup](docs/documentation-site.md) for file
boundaries, main-only Pages deployment and recovery. Do not advertise a live URL
until deployment succeeds, or confuse development docs with a stable release.

## Community conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). Report
unacceptable behavior through the owner's GitHub profile linked there.

## Bugs and pull requests

For a bug report, include a minimal reader/decoder/objective, failing input or a
small shareable substitute, Python/NumPy/package versions, OS, engine, execution, algorithms,
parameters, seed, worker limits and the complete traceback. Remove private data
and credentials. Explain expected versus observed behavior. For process issues,
show the guarded entry point and whether callbacks are importable.

A pull request should explain **why** the change is needed, the public contract
it affects, tests actually run, and any remaining limits. Add a focused regression
test for a behavior fix. Do not change algorithm semantics or defaults silently;
record intentional differences from C++ and update relevant examples/docs.

## Performance and scientific evidence

Follow [the C++ performance target and acceptance gates](docs/performance.md).
Do not run competing timing experiments alongside an active benchmark or modify
another run's source, cache, output or processes. Use a separate revision/output
for new experiments. Keep raw failures and provenance; predeclare workloads and
comparison rules rather than selecting only favorable cases.

Microbenchmarks, fixed-work traces, quality-at-time results and memory probes
measure different things. Test durations are not performance evidence; RSS sums
are not unique physical memory. Do not infer general C++ parity from one kernel,
one instance or synthetic objectives. Reproducible measurement code and identified
reference observations belong in `benchmarks/`; local audits, plans and generated
analysis stay ignored under the repository's existing conventions.

## Before a release

A version in source is **not evidence of publication or stable readiness**.
Published alpha versions are immutable snapshots, not stable-release certification.
Development can advance without an immediate version bump; the next publication
needs a new version and verified artifacts under [RELEASING](RELEASING.md).
Before tagging/publishing each version:

- Preserve the attribution in [NOTICE](NOTICE)
  and review new third-party additions. Do not replace licenses, relicense historical
  artifacts or claim that a compiler port settles provenance.
- Define supported Python/platform versions and the public API/deprecation policy.
- Review API/error documentation, stopping limits and current compatibility gaps.
- Run source, wheel/sdist and clean-install checks for every supported target.
- Record a versioned changelog note and reproduce any published claims.
- Establish the release owner and authenticated publishing process; no new PyPI
  release or native-wheel support is implied by these instructions.

Do not represent this checklist as completed or add speed/platform badges before
the corresponding evidence and distribution path exist.
