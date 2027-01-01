# Vision

RKO exists to make high-performance, general-purpose metaheuristic optimization accessible without requiring users or their coding agents to implement or tune their own search algorithms.
It serves researchers, operations research practitioners, software engineers and coding-agent workflows through a Rust library, a native command-line interface and reusable problem-authoring contracts.
It owns exactly one thing: solving optimization problems through random-key search, independently of how users formulate them.

## The user defines the problem; RKO owns the search

The user or coding agent defines typed problem data, a decoder, an objective and independent feasibility verification in Rust, or describes equivalent logic through the typed declarative IR of the core.
Random keys are the fundamental search representation, not necessarily a mandatory user-facing abstraction.
RKO owns the search, its algorithms, budgets, coordination, memory and stopping criteria; the user should not need to choose an implementation backend. A coding agent can author a native problem package without modifying the solver. The ordinary user can invoke a compiled problem through the CLI without writing or interpreting any language at runtime.
The search core remains domain-neutral. Preserve independent verification of feasibility and objective values, explicit supported semantics and existing stable contracts during migration.

## One Rust core, CLI-first native problem projects

The owner-approved direction (2026-12-28, #356) is **Rust only**: one search engine, `rko-core`, with a native command line and a Rust library as the official product interfaces. Python and C++ are not product languages, execution backends or build or runtime dependencies. This supersedes the Python compatibility clauses of the 2026-12-27 decision (#283). Preserve the existing `Problem`, search, evaluation-budget, RNG, elite-pool, adaptation, cancellation and result contracts. The core remains dependency-light and domain-neutral; installable native executables and external Rust problem packages statically link the same pinned core using Cargo. The CLI scaffolds packages and each compiled problem validates, solves and verifies with versioned machine-readable results; it does not call a process for every evaluation, duplicate the search engine or load arbitrary code. Do not require publication or add speculative SDKs or infrastructure.

A native problem package separates:
- **Reader/instance**: parse once outside search, validate dimensions, ranges, identifiers and schema; prepare immutable typed input shared by workers. Use ordinary Rust parsing/serialization libraries at the boundary where justified, not a second model engine. Support standard formats and custom readers through the same narrow contract, extending formats only for demonstrated needs.
- **Decoder**: map random keys to a decision representation via deterministic, bounded native code. The problem adapter uses the existing finite minimization evaluation contract and avoids unnecessary allocations and I/O in the hot path. Compile before solving; external decoder changes do not require editing RKO source.
- **Objective/evaluator and verifier**: preserve the original objective direction, constraints, independent witness reconstruction and exact/declared numeric semantics. Use unit, integration, property and tiny exact/reference tests for correctness where applicable; no blanket guarantee of feasibility or optimality. Keep independent verification separate from mutable decoder logic.

Offer a portable Agent Skills workflow to help Claude Code, Codex, Pi and other harnesses author, test and run these packages. The user may also write Rust directly. RKO does not require a specific harness, inference provider or subscription. Do not introduce Python-to-Rust transpilation, a second runtime, a generic plugin ABI, a general-purpose compiler, a new DSL or an arbitrary code loader. The typed `DecoderProgramIR` and `MathModelIR` and their native VM are retained as library features; do not add a parser, engine or authoring stack around them without demonstrated need and a separate owner decision.

Retired code, the pinned C++ v2/v3 references, datasets, raw results and independent oracles are preserved as research assets outside the product build, with attribution and reproduction instructions. Published releases are not removed. Each breaking change is versioned and listed in the migration guide.

RKO pursues leadership through solution quality, computational efficiency and ease of use. Rust is the strategic target, not a claim of universal superiority; scientific evidence precedes performance claims and semantic/default promotion.

## RKO 3.0 and autonomous search

Incorporating and qualifying the supplied RKO 3.0 reference is a first-order product priority. Implement its catalog and search mechanisms once in the Rust core, using existing native problem/search contracts, deterministic tests and independent witnesses; do not add further engines or rewrite the pinned reference.
RKO assumes responsibility for selecting, configuring and coordinating algorithms, operators, resource allocation and restart strategies.
Initialization, neighborhoods, local search, perturbation, acceptance, evaluation and cooperation use cohesive existing contracts preserving random-key search and problem semantics.
Reinforcement learning and cooperation within the v3 track are retained; their benefits must be demonstrated against strong fixed, independent and single-algorithm baselines. Observable decisions and individual algorithms/fixed configurations remain supported.
Prioritize completion of the v3 implementation slices, a verified native CLI/problem-authoring workflow and sound qualification before broader speculative algorithms, adaptive frameworks or modeling integrations. New internal abstractions must solve a demonstrated current need.

## Bounded Vector-Guided RKO and Self-Evolve

Preserve the owner-approved Vector-Guided RKO research track (#190, #269–#272): evaluate whether geometry of already evaluated random keys adds measurable value to existing IPR, Nelder–Mead, restart and coordination mechanisms. Begin with diagnostics, exact bounded distance scans and existing pool/search contracts. Do not assume cosine distance is phenotype similarity, add a vector database, or introduce approximate indexes, a new scheduler or a metric framework without prior evidence and a separate owner decision. Qualify each consumer independently and retain negative results.

Preserve optional Self-Evolve (#335, #179, #118): a coding harness proposes bounded modifications to only the external problem's native decoder; RKO controls evaluation, resource limits, durable lineage and strict improvement over the current incumbent. Keep reader, instances, objective, verifier, core, dependencies, build configuration, tests and benchmark protocol outside the proposer's editable scope. Compile and evaluate generated code in a qualified isolated environment with independent trusted verification, not in the trusted host or via raw fallback. Exact-source review before execution is the default. An owner may instead authorize, once and explicitly, a bounded development batch whose candidates run unreviewed under the same isolation, source screening, independent verification and fixed budgets; its results stay marked as pending review and are reviewed before anything adopts them. Sealed confirmation keeps exact-source review. No blanket hostile-code security guarantee. The harness uses its own authorized session; RKO has no LLM API, provider SDK or credential requirement. Existing pilot/evidence is retained; no wholesale rewrite of research tooling. Only after independent decoder evidence, consider bounded discovery of composable operators or strategies (#118). The experiment is optional, and ordinary optimization never requires it or a separate AI execution backend.

These are retained research features, not additional production search engines. Respect their scientific prerequisites, keep them opt-in, and prioritize the v3 implementation and native CLI/core; research must not block those deliveries.

## Scientific evidence precedes promotion

Scientific evaluation is a permanent development discipline, and proposed algorithmic, modeling and computational improvements carry the burden of demonstrating their value.
Experiments begin with falsifiable hypotheses, strong baselines including fixed configurations for adaptive methods, paired seeds, declared resources and predefined superiority or non-inferiority criteria.
Fixed-work efficiency and quality at equal wall time are assessed separately, including initialization, compilation, coordination and selection overhead where relevant.
General claims require representative problem families and independent confirmation instances, and specialized claims are limited to their qualified applicability conditions.
Qualification distinguishes individual components, selection policies and integrated solver behavior, including generalization, component interactions and regression protection outside the intended scope.
Aggregate gains do not excuse hidden material regressions in individual problem classes, and default promotion requires the relevant qualification and applicability evidence.
Versioned protocols, reference instances, raw results and reproducible analyses preserve negative and inconclusive outcomes alongside positive ones.
Software tests establish correctness, not scientific superiority, and novelty alone never justifies promotion.
As agreed for v3 (#177, #279), correct, reviewed experimental opt-in implementation slices may land with deterministic tests, source fidelity, verified witnesses, budget and CI checks, compatibility and documented research follow-ups. Full scientific campaigns are separate qualification work, not an external-host blocker for those code PRs; no unverified performance claim or default promotion is allowed.

## Correctness, stability and architectural integrity

Returned solutions and objectives are independently verifiable, with explicit evaluation budgets, stopping semantics and documented resource limits.
Randomness, numerical behavior, supported compilation semantics and reproducibility are documented without promising identical stochastic trajectories or unsupported feasibility, optimality or performance guarantees.
Stable public interfaces are commitments to users, and breaking changes require exceptional justification, explicit versioning and a documented migration path.
Public contracts and architectural changes are designed before implementation with compatibility, downstream impact and long-term maintenance in mind.
Cohesion, readability and low complexity take precedence over speculative abstractions, duplication and fragmented responsibilities.
Human-written and AI-generated code meet the same design, testing, review and maintainability standards.
Experimental capabilities declare their maturity and compatibility limits and may evolve without destabilizing established interfaces.

## Scope and resistance criteria

RKO maintains one modular repository for its random-key core, native CLI/problem templates and preserved scientific evidence. External problem projects use the same fixed core, never a forked search engine.
The active roadmap is: v3 technical adaptation and qualification; verified Rust-native CLI and external problem authoring (#345/#346); isolated native decoder Self-Evolve (#335); the Rust-only consolidation and versioned migration (#356); maintenance of the existing declarative IR; reproducible scientific evidence directly supporting these tracks. Technical code slices do not wait for independent scientific campaigns.
Python model frontends are retired; do not expand into a general mathematical programming platform. Exact methods and specialized solvers may serve as independent references, not competing RKO product features.
Vector-Guided RKO and isolated Self-Evolve remain approved secondary research tracks with the bounds above. New service/deployment functionality, additional backends, unrelated modeling integrations and speculative scheduling or plugin infrastructure are outside the active scope. Preserve historical code and evidence; they are not active expansion commitments. Conventional optimization remains independent of LLM providers and external AI services. Reopening retired lines requires a separate owner decision and a bounded, evidenced hypothesis after the core priorities.
RKO is not an exact mathematical programming solver, a universal competitor to every optimization paradigm, an application platform, a hosted optimization service or a general-purpose AI framework.

A change aligns when it demonstrably advances v3 fidelity, verified native problem authoring, qualified optimization outcomes, correctness, architectural integrity or reproducible scientific evaluation while preserving the random-key contract and user simplicity.
A change should be resisted when it duplicates execution strategies, expands beyond the active scope, bypasses existing contracts, hardcodes domain logic, destabilizes supported interfaces without justification, adds unnecessary complexity or dependencies, or promotes unsupported claims.
