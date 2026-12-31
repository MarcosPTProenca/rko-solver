# Locked decoder artifact studies

## Native status (issue 179, audited 2026-12-29)

The sealed study ran once and finished on 2026-12-31: the evolved TSP decoder succeeded against
both controls and Knapsack did not. See the
[results, limits and deviations](https://github.com/MarcosPTProenca/rko-solver/tree/main/benchmarks/confirmation_study).
The table records the earlier audit of 2026-12-29, which opened no test data and called no model. The [study tooling](#study-tooling) added afterwards covers the
evaluation, freeze, collector, analysis, random-edit and TSP reference rows; the other gaps
remain.

| Part | On `main` | Gap before a sealed study | Effort |
| --- | --- | --- | --- |
| Isolated execution | `rko-evolve` compiles and runs one decoder in rootless Podman ([tested in CI](self-evolve.md#tested-boundary) on Knapsack and TSP) | None for execution. A study needs its own image identity and resource allowance | None |
| Evaluation of a fixed decoder | `evaluation::evaluate` scores one source on a panel; `replay` runs one instance and compiles each time | `evaluate` stops at the first failed cell. A study needs every cell, with loss one for a failure, and interleaved arms | Small to medium |
| Study freeze and collector | A campaign freezes its development panel only | Manifest of test cohorts and artifacts, check against every exposed instance hash, resumable ledger, one-time execution | Medium |
| Analysis | None; a campaign compares mean losses | Paired per-family differences, intervals, a preregistered test and multiplicity correction, plus the report of [#177](https://github.com/MarcosPTProenca/rko-solver/issues/177) | Medium |
| Families | Native packages for Knapsack and TSP | No native scheduling or set cover package or verifier | Medium each |
| Exact references | Knapsack dynamic programming, checked against enumeration; other packages take references typed by the owner | Independent exact references for every other family in the study | Small to medium each |
| Controls | Seed decoder, lineage, a greedy control for Knapsack | No random-edit arm with the same budget, no random-key or fixed-key arm, no constructive control outside Knapsack. The first proposal is retained but not labelled | Small to medium |
| Provenance | Request documents, decoder sources, provider, harness, model, temperature and usage as declared, journal times, runtime identity | Harness prompts and transcripts are not stored; calls and tokens are free text; evaluations per cell follow from the frozen budget | Small |

A campaign is not a collector: it takes at most 8 instances of 64 KiB and 8 solver seeds, with
ceilings of 10 proposals and 1800 charged seconds.

The study below is Python. It left `main` with the Python product and cannot evaluate a Rust
decoder, so its results stay separate evidence and are not native measurements. Its artifacts and
raw cells were recorded under `~/.local/share/rko/self-evolve/`; that directory was not present on
the audit host, so their preservation is unverified.

## Native protocol, registered 2026-12-29

On 2026-12-29 the owner delegated these choices to the coding agent. They are registered before any
sealed data exists, nothing below has been run, and the owner may revise them until the seed of the
sealed cohorts is drawn.

**Hypothesis.** For Knapsack and for TSP, the decoder chosen by an evolution campaign has a lower
loss on unseen instances than the seed decoder and than a decoder chosen by random edits with the
same number of proposals.

| Item | Choice |
| --- | --- |
| Families | Knapsack and TSP, the two native packages with isolated execution. Scheduling, set cover, MDKP and QAP are not part of this study |
| Arms | Seed decoder; evolved incumbent; incumbent of random edits; first proposal of the campaign (secondary) |
| Random edit | One operator drawn uniformly: double or halve one numeric literal, reverse one comparison, swap two sort-key terms, delete one optional improvement pass. An edit that does not compile consumes its proposal |
| Instances | Sealed: 20 of each size per family, 40 in total; Knapsack 200 and 500 items, TSP 100 and 200 cities, uniform random |
| Seeds and budget | 10 paired solver seeds per instance; `1000 * n` evaluations per run; arms interleaved on one host with load recorded |
| Reference | Knapsack: dynamic programming optimum. TSP: the best of a multistart 2-opt and Or-opt tour computed before any arm runs, so a gap may be negative |
| Loss | `0.5 * g / (1 + g)` for relative gap `g`, with negative `g` counted as zero; one for a failure or infeasible result |
| Unit and test | The instance, with seeds averaged; paired differences; one-sided sign test; 95% bootstrap interval; Holm over the four primary comparisons (two controls, two families) |
| Practical effect | Mean loss reduction of at least 0.001, the value used by the historical study |
| Sample | 40 instances give about 80% power at a one-sided 0.0125 level when the evolved arm wins on 75% of the instances. It is not a power statement about the effect size |
| Compute | 10 proposals per campaign and 10 per random-edit arm, per family; at most 200,000 reported tokens per campaign; at most 12 CPU-hours for the sealed run |
| Model | `gpt-6-luna`, the owner's earlier decision. If the harness cannot use it, the study stops; no substitute |
| Sealed data | A committed generator, run with a secret 64-bit seed that the owner draws after every arm artifact is frozen. The agent that evolves decoders never holds it |
| Code identity | Core revision and container image recorded when the artifacts are frozen |

**Success** for a family and control: the Holm-adjusted sign test is below 0.05, the 95% interval of
the paired difference (evolved minus control) lies below zero and the mean reduction is at least
0.001. **Failure**: any of these is missing; a negative or inconclusive result is reported in the
same format. No result changes a default.

### Study tooling

`rko-evolve` implements the protocol. Until the sealed study above, it had run only in tests,
with fake seeds and tiny sizes.

**1. Campaigns.** For each family, run one evolution and one random-edit campaign from the same
configuration, hence the same seed decoder, panel, budget, image and limit of 10 proposals.
Evolution follows the [evolution workflow](self-evolve.md), and every `submit` declares
`--model gpt-6-luna`. In the other campaign, each attempt is one registered edit of its
incumbent, which the owner reviews and approves like any proposal. Both campaigns of a family
must use the same number of attempts.

```bash
rko-evolve random-edit "$RANDOM_CAMPAIGN" --seed 7
```

**2. Freeze.** The configuration names the four campaigns and every other instance file that a
proposer or a test has seen; paths are relative to it:

```json
{
  "knapsack": { "evolved": "knapsack-evolved", "random": "knapsack-random" },
  "tsp": { "evolved": "tsp-evolved", "random": "tsp-random" },
  "exposed": ["instances/medium.json"]
}
```

```bash
rko-evolve study-freeze "$STUDY" --config "$STUDY_CONFIG" --reviewed-local-work
```

It writes the decoders of the four arms of each family, the core revision, the images, the
declared proposals, the design and the exposed hashes to `study.json`, and prints the hash of
that file. A first proposal that the source screen refused is frozen but never compiled. A first
proposal that was never approved is compiled, so the confirmation covers it.

**3. Cohort.** Only now does the owner draw the seed, where no agent can read it, for example
with `(umask 077; od -An -N8 -tu8 /dev/urandom > "$SEED_FILE")`. The generator creates the 40
instances of each family and their references, refuses an exposed instance, and runs once per
study. The seed is not stored or printed; keep it to reproduce the cohort.

```bash
rko-evolve study-cohort "$STUDY" --seed-file "$SEED_FILE"
```

**4. Collect.** 3200 cells, on one host, in a delegated session with rootless Podman. Repeat the
command to resume after an interruption between cells.

```bash
rko-evolve study-run "$STUDY" --sha256 "$MANIFEST_SHA256"
rko-evolve study-status "$STUDY"
```

A cell that was running when the controller or the runtime failed is never run again: after
checking that no container runs, `--confirmed-stopped` records it with loss one.

**5. Report.** Only a complete study has one: `analysis.json`, raw `cells.csv`,
`comparisons.csv`, `differences.svg` and `section.tex`.

```bash
rko-evolve study-report "$STUDY" --output "$REPORT"
```

### Choices where the protocol is silent

These were fixed with the tooling, before any sealed data. The owner may revise them, in the
code, until the seed is drawn.

| Point | Implemented |
| --- | --- |
| Knapsack distribution | Integer weights and profits uniform in 1 to 1000; capacity is half of the total weight, rounded down |
| TSP distribution | Integer coordinates uniform in 0 to 10000 in both axes |
| Solver seeds | 1 to 10 |
| `1000 * n` evaluations per run | The total of a run, split equally: each of its two searches gets `500 * n` as its `--max-evaluations` |
| TSP reference | Nearest-neighbour tour from every city, each improved by 2-opt and Or-opt moves of 1 to 3 cities to a local optimum; the shortest |
| Time ceilings | 300 s per run and per compilation; reaching one is a failure |
| Random edit: draw | The operator is uniform among those with a site in the parent, then the site, then double or half |
| Random edit: sites | Decimal literals other than zero; spaced `<`, `<=`, `>`, `>=` and `cmp`, `total_cmp`, `partial_cmp` calls; terms of a `then` chain or `*_by_key` tuple; loops and local calls at the top level of `decode` after the first one |
| Random edit: wasted attempts | A repeated source, or a parent without any site, consumes its attempt |
| Sign test and interval | Ties are dropped; percentile bootstrap of 10000 resamples over instances, not stratified by size |
| Order | Blocks of one instance and solver seed, and arms inside them, permuted by the manifest hash |
| Lost and uncompilable work | A given-up cell has loss one; a decoder that does not compile loses all its cells and is not compiled again |
| Budget | 12 hours of container wall time on one processor, compilations included; work that might not fit does not start |

Not covered by the tooling:

- The limit of 200,000 tokens per campaign and the model are what the submitter declares. The
  freeze refuses another declared model; it cannot verify either fact. A proposal that the source
  screen refused leaves no declaration in the journal, so it is not checked.
- There is no convergence plot against evaluations, because solver documents carry no history.
- No equal-wall-time regime and no load threshold were registered. Load average and processor
  use are recorded for every cell and no cell is excluded.
- Exposure is checked by the hash of exact files, not by similarity.

## Historical study

> **Historical record** from the mixed-language repository. The code, commands and APIs named
> here exist at revision [`284653b`](https://github.com/MarcosPTProenca/rko-solver/tree/284653b), not on `main`.

The Self-Evolve pilot is adaptive development evidence, not confirmation. This
opt-in collector and analyzer freeze an **artifact case study** before test results
are opened. They do not establish reliability of the evolution method, authorize
production deployment, or guarantee statistical significance.

No substantial confirmation run is started automatically. Its compute allowance,
practical effect, sample sizes and power justification must be chosen separately.

## What is frozen

`rko_solver.experimental.self_evolve.study.ConfirmationStudy` requires:

- All three families: knapsack, scheduling and set cover.
- Existing `seed`, `first_shot` and selected `candidate` artifacts per family.
  First-shot means the first valid modification of that seed, including a
  screen-rejected source. It receives a **complete** test panel, not cascade censoring.
- Fresh exact-reference instances, unique within the study and disjoint from the
  supplied hashes of **all** previously exposed development/validation/smoke cases.
  Hash exclusion catches exact overlap, not every semantic near-duplicate; the
  operator remains responsible for genuinely fresh sampling.
- A declared solver-seed panel, inner runtime, pinned image, CPU/elapsed limits,
  practical threshold in **absolute bounded-loss units**, and analysis settings.
- Optional size/structure stratum labels: at least two independent cases per
  stratum. Resampling preserves their fixed weights. Omission declares a single
  mixture stratum, not an undocumented stratified design.

The `transport` declaration is `per_job` by default or explicitly `persistent_exec`.
The latter reuses a leased rootless container, but starts a **fresh supervised Python
process and private temporary directory for every job**. It requires qualified GNU
timeout and init reaping; there is no fallback if those controls fail. Source file
I/O remains forbidden, and the container's bounded writable filesystem is shared
between jobs: this is not a stronger hostile-code security claim. Any failed exec
retires the entire lease and requires explicit requalification before more work.
Container leases expire automatically after controller loss. Startup charges are
recorded once per qualified session rather than hidden or repeated for every job.

The source bytes, problem data/references, randomized execution order, collector
code, NumPy/Python versions and analysis settings are hash-bound. An old export
bound to another image is rejected unless runtime rebinding is explicitly requested.
Rebinding copies **unchanged source**, records the original image and freezes the
new runtime; it does not relabel old measurements as new evidence.

`claim="exploratory"` is the default. A `confirmatory` declaration additionally
requires an external `power_plan` with a nonempty `method`, `planned_power >= 0.8`
and at least ten `calibration_instances`. This is an operator declaration requiring
scientific review—not a power calculation or certification performed by this tool.
Use independent calibration, not a convenient post-test explanation.

## API and design file

Create artifacts through the existing non-executing `DecoderArtifact.load`. Supply
`artifacts[family][role]` and `instances[family]` explicitly; do not ask the collector
to generate a missing decoder or silently choose a budget.

<!-- doc-test: skip Requires caller-supplied private instances, frozen artifacts and owner-approved budgets. -->
```python
from rko_solver.experimental.self_evolve.study import ConfirmationStudy

study = ConfirmationStudy.create(
    output_directory,
    artifacts=frozen_artifacts,
    instances=fresh_test_instances,
    prior_instance_hashes=all_previously_exposed_hashes,
    image=pinned_image_id,
    seeds=declared_solver_seeds,
    seconds=declared_inner_seconds,
    cpu_budget=approved_evaluation_cpu_seconds,
    elapsed_budget=approved_elapsed_seconds,
    minimum_effect=declared_absolute_loss_reduction,
    strata=declared_strata,
    claim="exploratory",
)
print(study.digest, study.progress())
```

All names in this example are caller-supplied values, not implicit defaults or
approval to spend those resources. `ConfirmationStudy.instance_hash(problem)`
produces identities for development and test manifests.

The CLI accepts the same declaration in JSON. `artifacts` contains paths relative
to the design file, and `instances` contains raw family data dictionaries. Other
keys match `create`, excluding `path` and `allow_runtime_rebind` (the latter is the
explicit CLI flag). This file may contain private instance data; keep it outside
proposer contexts.

```bash
uv run python -m rko_solver.experimental.self_evolve study-create design.json /private/study
uv run python -m rko_solver.experimental.self_evolve study-progress /private/study
uv run python -m rko_solver.experimental.self_evolve study-run /private/study \
  --approve-spec EXACT_STUDY_SHA256 --max-jobs 12
uv run python -m rko_solver.experimental.self_evolve study-report /private/study
```

Use `study-create --rebind-runtime` only when deliberately evaluating unchanged
old source under a new declared runtime. Study execution uses its frozen image;
there is no runtime override at collection time. Actual execution requires live
rootless qualification before every CLI collection chunk. Use the study-owned
runtime lifecycle for Python collection too:

<!-- doc-test: skip Requires an owner-approved frozen study and qualified Linux rootless runtime. -->
```python
with study.runtime(approved_spec=owner_approved_study_digest) as runner:
    study.run(runner, approved_spec=owner_approved_study_digest)
print(study.progress())
```

The lifecycle durably reserves **900 seconds before constructing or qualifying**
the runtime, including a sixty-second cleanup reserve. This deliberately
pessimistic admission bound covers bounded administrative calls and the complete
qualification probe sequence; it is not a startup forecast or extra allocation.
The remaining CPU and elapsed budgets must fit that reserve plus another job.
Known completed setup/cleanup is charged by its measured conservative wall bound;
cleanup is never truncated to its reserve, and an overrun invalidates the runtime.
Unknown/failed setup retains its reserve and permanently stops this panel.
Qualification records remain in `qualifications.jsonl`; their setup charge is
part of the declared allocation. Already exhausted/invalid panels cannot launch
another runtime. Real runners passed directly without this lifecycle are rejected.

## Collection and failure policy

Every paired instance/solver-seed block contains all six arms: seed RKO, independent
constructive baseline, first-shot RKO, candidate RKO, candidate random-key sampling
and candidate fixed-key decoding. Block order and within-block arm order are
randomized **before** collection. All use the same fixed serial SA/configuration
where RKO applies; controls use the same runtime/resource allowance.

The conservative grace reservation covers exec launch, guardian and cleanup delays;
failed/interrupted jobs retain it. Startup is charged separately for persistent
sessions, including requalification restarts, and never refunded as free compute.

SQLite commits a conservative reservation before launching each job and replaces
it with the charged upper bound only after a complete result. Known consumption is
never clipped to the reservation: an overrun retains its full charge, disables the
runtime and durably blocks further collection and inference as an infrastructure
error, even when it exceeds the entire allocation. Pausing between jobs
with `--max-jobs` is resumable; the elapsed clock is not reset. Failures/timeouts
remain observations with loss one and consume their full reserve. An interrupted
controller leaves an unknown cell reserved: it is not silently retried, dropped or
invented as a successful result, and it blocks collection and inference. A stale lock requires
operator inspection, as in the development campaign.

Budget exhaustion returns incomplete progress, not a favorable partial p-value.
Runtime integrity or exact-reference contradictions durably stop the study,
including after reopening it with a newly qualified runner. Worker claims that
contradict independent witness verification are integrity errors, not ordinary
candidate quality observations. Invalid or
infeasible candidate outputs fail the strict candidate gate; constructive-control
failure also blocks passing the study's numerical checks. Source code is never
modified or replaced by the collector.

The progress estimate exposes total nominal inner allowances and the deliberately
pessimistic sum of all full reservations. Neither is a measured wall-time forecast.
Account for reserved runtime setup in the collection ledger; analysis and any
LLM discovery cost remain separate from evaluation allowances.

## Analysis and interpretation

The fixed primary loss is one for failure/no feasible solution. Otherwise, with an
independent exact optimum `f*`, use `g = abs(f - f*) / max(1, abs(f*))` and
`loss = 0.5 * g / (1 + g)`. A feasible value contradicting the reference is an error,
not an improvement to reward. This utility is **not** the optimizer's internal score
or a certified solver gap. Raw objective/feasibility measurements remain available.

Analysis runs only on a complete panel:

1. Average solver seeds **within each instance**. More seeds are not more independent
   problem instances. The inference target is conditional on the declared seed panel.
2. Bootstrap paired instance differences, within declared strata. Display marginal
   95% percentile intervals. Practical-effect checks use a Bonferroni one-sided
   lower bound over the six primary comparisons; bootstrap coverage is approximate,
   especially in small/degenerate samples.
3. Test positive baseline-minus-candidate effects with paired sign flips: enumerate
   exactly up to sixteen instances, otherwise use seeded Monte Carlo with
   `(extreme_count + 1) / (draws + 1)`, never a zero estimated p-value. The null requires
   paired-label exchangeability/symmetric instance effects; it is not assumption-free.
4. Apply Holm correction jointly to the six predeclared seed/constructive-by-family
   hypotheses. Never correct only favorable comparisons. First-shot/random/fixed
   summaries remain descriptive secondary controls, not additional corrected claims.

An exploratory report can never pass the confirmatory decision flag. Even a
confirmatory report that passes its declared numerical checks never automatically
promotes production code, proves hostile-code safety, or establishes evolution-method
reliability. Independent full evolution campaigns and a crossed/hierarchical analysis
are needed for the latter; this collector intentionally does not fake replication.

## Executed exploratory calibration

The 2026-10-25 replacement panel completed **540/540 cells**, with fifteen
independent cases per family, two declared solver seeds and no interrupted cells.
The frozen specification is
`5ae8738962451ecf7735c941f538c18210bdcabf834446a5302c6274e3e0b895`;
controller `ab23207` used the explicitly qualified `persistent_exec` transport.
Cumulative conservative charges were **2346.264/2700 seconds**, including the
original interrupted attempt; the replacement collection window was 2655 seconds.

**The original numerical report is not valid inferential evidence.** Subsequent
pre-upload investigation recovered Podman journal timestamps showing roughly
24.5/25.2 seconds before the failing exec events, against a 25.5-second host deadline.
Those outer transport timeouts had been misattributed as candidate failures. Raw
cells and the original report remain preserved, not repaired by dropping/retrying
cells. The historical scheduling/set-cover numerical passes must not be cited as
validated improvement. Descriptively, random-key means were lower than candidate
RKO in every family; no optimizer contribution or promotion is established.

The corrected leased transport disables qualification on a host I/O timeout and
stops collection as an infrastructure error, blocking inference. Qualification
probes cannot count a host timeout as proof of worker enforcement. Failure ledgers
retain the machine-readable reason and phase. Worker-guardian expiry is recorded
separately; it bounds the worker process, not proof of an infinite decoder loop.
No timeout limits were increased.

Durable protocol, complete raw cells, diagnostics, reports, controller packages,
runtime OCI archive and checksums are stored outside the worktree at
`~/.local/share/rko/self-evolve/calibration-2026-10-25-exec/`. The original incomplete
panel remains unchanged alongside it, without inference. Approve a fresh resource
allocation and practical effect/power design before a new sealed study;
these calibration instances are now exposed and cannot be reused as sealed tests.

## Separately frozen fresh exploratory panel

The later panel `ae4fda0487ac51fedf336689d8827454e7158db683679d40c9b3d5d950d93eaf`
completed **1080/1080 cells**, with thirty new independent cases per family, ten
cases in each fixed size stratum, and two declared solver seeds. There were no
failed or interrupted cells. It used **1778.240/2700 charged seconds**, including
prepaid setup/cleanup, within **1720.412/5400 collection seconds**. The owner
explicitly approved the new allocation and **0.001 absolute normalized-loss**
practical target before collection.

All six predeclared exploratory numerical checks passed, with the strict candidate
and constructive gates true. This is **not powered confirmation or promotion**.
Random-key controls had lower descriptive mean loss for knapsack/scheduling and
tied set cover, so added value from RKO search is still not established.

The measured controller was `d189d12`/version `0.3.0a1` in the former repository,
with image `sha256:36b2082b7a44d5b6972395dd865b7e2bf1e235ea9d2bf08754d62a34194c801c`.
These are not measurements of this standalone repository's `0.3.0a2` integration
or subsequent structure refactors. That integration has its own validation.
Exact protocol, source bundles, raw cells, complete numerical report, packages,
OCI archive and checksums are preserved at
`~/.local/share/rko/self-evolve/study-2026-10-26-prepublication/`.
The earlier invalid panel remains unchanged; none of its cells were replaced.
All these instances are now exposed, not reusable sealed tests.

Implementation references: [SciPy permutation-test documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
for exact/randomized paired resampling and the conservative plus-one convention;
[SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
for paired resampling. SciPy itself is **not** an added dependency.
