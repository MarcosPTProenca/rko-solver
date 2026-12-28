# RKO

Canonical repository: `MarcosPTProenca/rko-solver`, branch `main`.
Run all tooling from this repository root.
Memory scope: workspace `default`, project `marcosptproenca-rko-python`.
Keep this existing memory scope despite the repository rename to preserve history.
Public limitations: `docs/status.md`. Reproducible measurements: `benchmarks/`.
Do not commit local audits, agent plans, migration diaries, generated analysis or
editor settings. Keep those ignored; retain only maintained user documentation,
benchmark code and an explicitly identified reference measurement in Git.
Project vision: `VISION.md`. Consult it when proposing scope, architecture or
algorithmic changes; RKO owns the evidence required to promote changes.

## Project vision and acceptance

- Read [VISION.md](VISION.md) from the current branch at the start of every task, before selecting issues, designing changes, or implementing code. It is the canonical strategic scope and acceptance policy; AGENTS.md governs execution and does not override it.
- Before creating or picking up an issue, identify the specific vision principle it advances, the user or research outcome, existing evidence, dependencies, and the smallest independently verifiable slice. Check for duplicates, obsolete assumptions and negative results first.
- Reject or re-scope out-of-vision work rather than implementing it because it is in the backlog. Use #192 for execution order, not as authority to override the vision. If VISION.md is missing or a material conflict cannot be resolved, stop and ask the owner; do not silently rewrite the vision.
- Before opening a PR and before declaring an issue complete, re-read VISION.md and record a concise **Vision alignment** verdict in the PR: principle, concrete benefit, scope/non-goals, compatibility and complexity impact, evidence and remaining limitations. A reviewer must independently check the actual diff against these claims and the vision's acceptance and resistance criteria.
- Preserve a domain-neutral random-key core, lightweight optional modules, stable public contracts and scientifically qualified applicability/fallbacks. Prefer existing extension contracts and measured vertical slices over speculative abstractions or duplicate backends.
- Do not promote an algorithmic, modeling, performance or adaptive-policy change on tests alone; apply the scientific protocol below, including equal-work and equal-wall-time evidence where relevant. For documentation, CI and correctness-only changes, state why no optimization-performance claim is made and provide the corresponding verification evidence.
- For owner-authorized backlog triage, close duplicate, superseded or out-of-scope issues with an explicit reason and link to retained work/evidence where relevant; never describe unimplemented or unverified research as completed.

## Rust-only product consolidation (owner decision, 2026-12-28)

- Follow VISION.md and #357; #283/#345/#346/#335/#347 are completed initial native slices, not proof that redundant product paths are removed. Continue v3 in the existing Rust core, native CLI and external problem projects. No new engine, Python SDK, dynamic plugin, C++ backend, service, or provider API.
- Retire active Python execution, callbacks/blocks/Numba, PyO3/Maturin/wheel and C++ backend paths through reviewed versioned migration. Do not port redundant features; port only justified retained gaps. Keep previous releases, isolated scientific oracles/benchmarks and pinned C++ references with licenses and raw evidence. The final product build, distribution and runtime must not require Python or a C++ compiler.
- Native problem packages use a pinned core, typed validated reader, deterministic compiled decoder, original objective and independent verifier. Keep native Self-Evolve opt-in, decoder-only, protected and review-gated; compile/run generated code only in qualified isolation. No direct LLM API or credentials in RKO. Retain existing native IR/VM without new compiler/parser.
- One focused implementation PR per coherent slice; compile, test, verify witnesses, run applicable Cargo and required repository CI gates, document exact evidence, open the PR. Scientific campaigns (#105/#179/#279), unavailable quiet host and LLM quota never block a correct code PR. Do not bypass real correctness, security or CI failures. Retire obsolete Python/product CI gates only with the corresponding retired code and reviewed equivalent retained coverage. Legacy/reference Python checks apply only where those paths are still present and affected or required by existing CI; no mandatory new Python checks for the Rust product.

## DO

Python-specific templates and commands below apply only to retained legacy/reference Python files until retirement; Rust code follows the native rules. No expansion of legacy product API.

- Write production-grade code, prioritizing readability, consistency, and maintainability.
- Every class and every function must include a clear, objective docstring describing purpose, parameters, return values, and possible exceptions.
- Use a module docstring as a mandatory technical header at the top of every file.
- The technical header must explain, in technical terms, what the module implements and how it works (e.g., for metaheuristics, describe strategy, steps, acceptance/stop criteria, and expected complexity when applicable).
- Always include a high-level flow/pseudocode section in the header to support maintenance and review.
- Follow the fixed module docstring template below.
- Follow the fixed class and function/method docstring templates below.
- Always use complete type hints: inputs and outputs must be typed in functions, methods, and public signatures.
- Organize imports at the top of the file, one import per line, in this exact order: external libraries first, then internal imports, with no blank lines between them.
- For Python changes or affected Python contracts, run Ruff and only consider the task complete when lint passes with no errors. Native-only changes follow Rust gates and required repository CI.
- While retained Python code or tooling has applicable Ruff/pre-commit checks, keep them working until a reviewed retirement; do not make Ruff a requirement for the final native product.
- For a single logical responsibility, centralize the implementation in one cohesive class, avoiding fragmentation into multiple loose functions.
- The agent output must be entirely in English (responses, explanations, summaries, and generated text).
- For Python tooling use `uv run ...`; for native Rust, run `cargo` from the repository root (or an external problem package where documented). Do not make Python a runtime dependency of native CLI deliverables.

### Mandatory module docstring template (header)

```python
"""
<Technical module title>

Objective:
- <what the module solves>

Technical approach:
- <how it solves it>
- <main structures/strategies>

Flow (pseudocode):
1. <step 1>
2. <step 2>
3. <step 3>

Important criteria:
- <stopping, acceptance, constraints, invariants>

Inputs/Outputs:
- Input: <types and meaning>
- Output: <types and meaning>
"""
```

### Mandatory class docstring template

```python
"""<What the class does technically>.

Responsibilities:
- <main responsibility 1>
- <main responsibility 2>

Attributes:
	attribute (type): <objective description>
"""
```

### Mandatory function/method docstring template

```python
"""<What the function/method does technically>.

Args:
	arg_name (type): <objective input description>.

Returns:
	type: <objective output description>.

Raises:
	ExceptionType: <when it can occur>.
"""
```

Additional rules for function/method docstrings:
- `Args` must list all input parameters with type and meaning.
- `Returns` is mandatory when a return value exists.
- `Raises` is mandatory when exceptions are possible; if none apply, do not invent exceptions.
- The opening description must be technical, direct, and focused on implementation behavior.

### Python quality commands (mandatory for Python changes, affected shared/public Python contracts and required repository gates)

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest tests -q
```

## Rust (native engines in `engines/`)

- Native core lives in `engines/rust/rko-core` (pure Rust, no dependencies, `unsafe` forbidden); `engines/rust/rko-py` (PyO3) is a legacy removal target under #357. CLI and external problem examples use the existing core from the Cargo workspace or documented external package; keep boundary dependencies outside the core. Run workspace `cargo` from the repository root.
- Every public item and every module carries rustdoc; a `//!` header states objective,
  approach, flow, criteria and inputs/outputs like the Python module template. No `//` comments.
- Hot loops must not allocate per evaluation: reuse caller-owned buffers, route every
  candidate through `Search::eval`/`Search::probe`, and never read the clock outside `Search`.
- Each search owns its `Rng`; never share generators or mutable state between threads except
  through `Pool` and the cancel flag.
- Mandatory after Rust changes:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --release
```

- A native speed or quality claim needs `benchmarks/engines/native_study.py` evidence against the
  pinned C++ reference or the Python engine, with losses and failures reported.

## DON'T

- Do not generate comments in code (neither inline comments nor block comments).
- Do not leave classes, functions, or methods without docstrings.
- Do not leave functions without input and output type hints.
- Do not skip Ruff for Python changes, affected Python contracts or required repository gates.
- Do not split a single logic into multiple separate functions unnecessarily; prefer one cohesive class.

## Code quality rules

- Always meet the project quality rules before calling a change finished: `tools/quality_gate.py`, `tools/debt_counter.py`, `lint-imports`, Ruff and the mypy ratchet. A change that fails a gate is not finished.
- Never raise a recorded baseline in `.quality/*.json` to make a gate pass, and never run `--write-baseline` for that purpose. Refactor until the gate passes.
- Do not add a parameter to a function that is already above the 6-parameter limit. Group the related values into one value object and pass that object instead.
- Do not suppress a check (`# type: ignore`, `# noqa`) except for a third-party false positive; name that false positive in the docstring of the function that carries the suppression.
- If a gate cannot be met without a design decision, stop and ask the owner with the options. Do not choose the baseline increase or the public API change yourself.

## Delivery and scientific qualification are separate gates

**RKO 3.0 incorporation (owner decision, 2026-12-20).** The implementation issues #231–#266 are technical vertical slices. Their scientific campaigns are tracked separately in #279, #274 (pool), #267 (profiles) and #268 (integrated portfolio). This explicitly supersedes their previous requirements to complete full scientific campaigns before finishing code. It does not supersede correctness, safety, compatibility, quality gates, or VISION.md's promotion policy.

- **Implementation PR:** establish the baseline gap and upstream algorithm fidelity; implement the smallest opt-in vertical slice using existing contracts; add deterministic unit/integration/system and regression tests as applicable (including independent objective witness, feasible results, evaluation budgets and cancellation); execute the mandatory Rust/Python and applicable CI gates; update maintained documentation and changelog. A small bounded fixed-evaluation smoke run may establish end-to-end behavior. Keep existing defaults unchanged. Record what was actually tested, the implementation commit/PR and the linked research item. No claim of improved optimization quality, speed, non-inferiority or automatic applicability. Close the technical issue after its implementation criteria are verified and any research obligations are linked.
- **Scientific qualification PR:** execute the full protocol below for claims about performance, solution quality, deployment/default promotion or autonomous selection. Full campaigns, large paired seed sweeps, equal-wall-time tests, statistical reports and LaTeX are not merge requirements for correct opt-in v3 implementation PRs. Research-only issues (including #190, #267–#272, #279, #274) still require their scientific deliverables; a negative or inconclusive result is valid when accurately reported.
- **External blockers:** if a qualification depends on a quiet host, unavailable data, a reference decoder or an unfinished research harness, record the specific blocked experiment and link its tracker; do not repeatedly rerun it while the technical criteria are satisfied. Do not weaken a preregistered threshold or report unrun results as passing. A completion/finish guard must distinguish mandatory technical checks from deferred scientific checks. Do not bypass a real correctness or CI failure. If a local hook still enforces stale criteria, report the hook/config conflict rather than retrying indefinitely or falsifying evidence.
- Maintain one code PR per implementation issue. Do not add an unused backend or speculative abstraction. Preserve the original source provenance, MIT attribution, existing user API and safe search semantics. The owner/reviewer decides merge; do not require a benchmark-only follow-up to finish unrelated code.

## Scientific evidence for qualification and promotion

Every performance or quality claim, novel research conclusion and default/automatic policy promotion requires its own evidence, written as a short scientific report. The protocol is defined in #177. Experimental v3 and native migration implementation PRs follow the technical gate above and link the appropriate deferred scientific qualification queue.

- Write the hypothesis and the success and failure criteria before running anything.
- Run the experiment on the paper benchmark set (#178: TSP from TSPLIB, MDKP from OR-Library mknapcb, QAP from QAPLIB), at an equal evaluation budget, against the current `main` as baseline, with at least 10 paired seeds.
- Measure with the paired, interleaved design of #176: arms alternate, work is fixed by `max_evaluations`, and the host load is recorded per run. Do not require an idle host.
- Report a table (outcome, paired differences, 95% intervals, sign-test p-value, evaluation counts, load) and a plot (convergence against evaluations, distribution of paired differences), both generated by a committed script.
- Write the result as a short LaTeX section next to the experiment, using the `latex-document-skill`.
- Report negative and inconclusive results in the same format. Do not omit them.
- For sealed scientific Self-Evolve confirmation, preserve the model decision OpenAI Codex `gpt-6-luna` in #179 unless the owner approves a revised preregistered protocol. The development transport is harness-agnostic (#335), no API integration. Record provider/model/temperature/calls and harness/version/provenance when observable; explicitly record unknown values, never fabricate or silently substitute. Use the sealed test split defined in #179.
- Tests and gates prove correctness, not improvement. A speed or quality claim without the experiment above is not accepted.

## Workflow autonomy

- Do not ask whether to open a pull request when a piece of work is finished. Open it, following the commit-pr-conventions skill, and report the URL.
- For scientific qualification issues, follow the registered protocol and resource limits; do not ask about routine measurements within that scope. Record external blockers rather than retrying indefinitely. Do not expand an implementation PR into a scientific campaign; link the qualification tracker and proceed with the verified code.
- Close an implementation issue only after its technical criteria are met and deferred scientific work is linked. Close a scientific issue only when its evidence criteria are met, its protocol produces a documented negative/inconclusive decision, or the owner explicitly retires it. Never describe unverified evidence as complete.
- Every finished piece of work ends in a pull request, not a local commit or an unpublished branch.
- When reporting the next steps to the user, give only the recommended next issue to attack. Do not list other options or ask for confirmation of it.
