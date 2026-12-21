# Vision

RKO exists to make high-performance, general-purpose metaheuristic optimization accessible without requiring users to implement or tune their own search algorithms.
It serves researchers, operations research practitioners and software engineers through a user-friendly framework for solving optimization problems across domains.
It owns exactly one thing: solving optimization problems through random-key search, independently of how users formulate them.

## The user defines the problem; RKO owns the search

The user defines problem data, a decoder and an objective, or describes equivalent logic through the supported declarative modeling interface.
Random keys are the fundamental search representation, not necessarily a mandatory user-facing abstraction.
RKO owns the search, its algorithms, budgets, coordination, memory and stopping criteria; the user should not need to choose an implementation backend or write Rust or C++.
The search core remains domain-neutral. Preserve independent verification of feasibility and objective values, explicit supported semantics and existing stable contracts during migration.

## One search core, two problem-authoring styles

Python is the primary public interface. The target architecture is one maintained, high-performance Rust search core exposed through Python bindings.
Prioritize two complementary ways to define problems, both using that same core:

1. **Compiled Python decoder and objective.** Use the existing Numba/LLVM native evaluation path as the preferred candidate for typed, general-purpose custom logic. Prepare data outside the search, compile before solving, verify correctness and call the native evaluator without per-candidate Python interpretation. Support a documented subset of Python; report unsupported types or operations explicitly, without a silent interpreted fallback.
2. **SQL-like declarative decoder and model.** Preserve the existing typed builder and validation/compilation of `DecoderProgramIR` and `MathModelIR` to the Rust runtime. Let users describe what to compute while RKO owns execution. Maintain the existing IR's versioning, bounded semantics, independent oracles and supported constraints. This is a second authoring interface, not a second search engine, and does not mandate an SQL parser or a replacement DSL.

Both use the same native search, evaluation-budget, RNG, elite-pool, adaptation, cancellation and result contracts. Their evaluator representations may differ; do not duplicate search implementations or introduce alternative public execution strategies. Reuse existing extension contracts, PyO3/Maturin bindings and native runtime, compact typed data and reusable worker state where justified by measurements. RKO does not promise to compile arbitrary Python.

Existing Python callbacks, block objectives, Python search engine, C/C++ and native-specific public choices enter maintenance-only migration rather than feature expansion. Do not remove supported functionality or change defaults merely by declaring this direction. Qualify the compiled path relative to matched native and existing reference paths across representative problems, document limitations and errors, then use a reviewed versioned migration with compatible replacements or explicit deprecation and owner approval for breaking changes. Keep native reference problems, independent Python oracles and pinned C++ v2/v3 code for internal validation and scientific comparisons; they are not competing product backends. No new engine, general-purpose Python compiler, parallel evaluator framework or automatic backend-selection policy without a demonstrated unavoidable need, representative evidence and explicit owner approval.

RKO pursues leadership among random-key metaheuristic frameworks through solution quality, computational efficiency and ease of use. Rust and Numba are the current strategic targets, not a claim of universal superiority; measured evidence must qualify adoption and future architectural decisions (#283).

## RKO 3.0 and autonomous search

Incorporating and qualifying the supplied RKO 3.0 reference is a first-order product priority. Implement its catalog and search mechanisms once in the Rust core, using existing public Python/problem contracts and independent witnesses; do not replicate them across legacy engines or rewrite the pinned reference.
RKO assumes responsibility for selecting, configuring and coordinating algorithms, operators, resource allocation and restart strategies.
Initialization, neighborhoods, local search, perturbation, acceptance, evaluation and cooperation use cohesive existing contracts preserving random-key search and problem semantics.
Reinforcement learning and cooperation within the v3 track are retained; their benefits must be demonstrated against strong fixed, independent and single-algorithm baselines. Observable decisions and individual algorithms/fixed configurations remain supported.
Prioritize completion of the v3 implementation slices, a usable compiled/declarative workflow and sound qualification before broader speculative algorithms, adaptive frameworks or modeling integrations. New internal abstractions must solve a demonstrated current need.

## Bounded Vector-Guided RKO and Self-Evolve

Preserve the owner-approved Vector-Guided RKO research track (#190, #269–#272): evaluate whether geometry of already evaluated random keys adds measurable value to existing IPR, Nelder–Mead, restart and coordination mechanisms. Begin with diagnostics, exact bounded distance scans and existing pool/search contracts. Do not assume cosine distance is phenotype similarity, add a vector database, or introduce approximate indexes, a new scheduler or a metric framework without prior evidence and a separate owner decision. Qualify each consumer independently and retain negative results.

Preserve optional Self-Evolve (#179, #118): isolated AI-assisted discovery of decoders and, only after qualified decoder evidence, bounded discovery of composable operators or strategies. Reuse the same problem/search contracts; generated artifacts must obey original objective, constraints, budgets and independent validation. The experiment is offline and optional; the solver never requires LLM inference or a separate AI execution backend. No mandatory service, LLM dependency, or general-purpose algorithm-generation platform.

These are retained research features, not additional production search engines. Respect their scientific prerequisites, keep them opt-in, and prioritize the v3 implementation and compiled/declarative core; research must not block those deliveries.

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

RKO maintains one modular repository for its random-key core, the two authoring interfaces and scientific evaluation infrastructure.
The active roadmap is: v3 technical adaptation and qualification; convergence on the single Rust search core and compiled Python workflow; continued, bounded development of the existing SQL-like declarative decoder/IR; correctness, distribution and reproducible scientific evidence directly supporting those tracks.
Existing supported modeling integrations are maintained for correctness and migration only; do not expand into a general mathematical programming platform. Exact methods and specialized solvers may serve as independent references, not competing RKO product features.
Vector-Guided RKO and isolated Self-Evolve remain approved secondary research tracks with the bounds above. New service/deployment functionality, additional backends, unrelated modeling integrations and speculative scheduling or plugin infrastructure are outside the active scope. Preserve historical code/evidence and supported compatibility as needed; they are not active expansion commitments. Conventional optimization remains independent of LLM providers and external AI services. Reopening retired lines requires a separate owner decision and a bounded, evidenced hypothesis after the core priorities.
RKO is not an exact mathematical programming solver, a universal competitor to every optimization paradigm, an application platform, a hosted optimization service or a general-purpose AI framework.

A change aligns when it demonstrably advances v3 fidelity, useful modeling through the two authoring styles, qualified optimization outcomes, correctness, architectural integrity or reproducible scientific evaluation while preserving the random-key contract and user simplicity.
A change should be resisted when it duplicates execution strategies, expands beyond the active scope, bypasses existing contracts, hardcodes domain logic, destabilizes supported interfaces without justification, adds unnecessary complexity or dependencies, or promotes unsupported claims.
