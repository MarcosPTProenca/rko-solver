# Decoder-based multiobjective RKO: research spike protocol (#413)

Status: preregistered before any comparative run. This is a research spike, not a product
feature. `rko-core`, the CLI, the IR schema and every default are unchanged, and nothing here
is a native multiobjective engine.

## Question

Can an external native problem package approximate a biobjective Pareto front well enough with
the unchanged scalar core, or is there a measured deficit that would justify proposing a
separately approved Pareto-aware experiment?

## What the core provides

Audited at `20a5ef1`. `Problem::evaluate` returns one `f64`; the search incumbent, the elite
pool, population ranking and `PortfolioResult` all order by that scalar. A preference-fixed
solve therefore needs no new contract, and a run returns one solution, not a front. A front has
to be assembled outside the engine, either from run incumbents or by observing every decoded
vector inside `Problem::evaluate`.

## Components

- Problem: biobjective 0/1 knapsack, both objectives maximized.
- Decoder: items in descending key order, kept when they fit. Shared by all arms.
- Verifier: `src/verify.rs`, sharing no code with the decoder.
- Archive: nondominated, one witness per objective vector (first offered wins), capacity
  100,000, crowding-based truncation that keeps the extremes and is counted.
- Scalarizations: normalized weighted sum and augmented Tchebycheff (augmentation 0.001),
  reference point one above the Dantzig bound of each objective, weights
  `((k + 0.5) / K, 1 - (k + 0.5) / K)`. Epsilon-constraint is not implemented.
- Decomposition: `K` independent single-thread BRKGA runs (`presets::spec`), each with its own
  pool; the last decoder call of each run rebuilds and verifies its incumbent.
- NSGA-II: population 100, binary tournament, uniform crossover, per-key reset with
  probability `1/n`. It is written for this spike and is not validated against a published
  implementation.

## Data

`mobkp-instances` by Gonçalo Lopes, MIT licence, <https://github.com/gaplopes/mobkp-instances>,
commit `3e973b5d81e385f86eacc8fab8a862021667b3c5`. Each file ends with the complete
nondominated set published by its author; its completeness is not re-proven here. No instance
is committed to this repository.

| File under `instances/` | SHA-256 |
|---|---|
| `random/2D/100_1.in` | `7f22dc4f284fa69a7db121351ca5095caf505fe48d4035325ec2bec570fefda6` |
| `positive/2D/100_1_0.500000.in` | `c42f8439bf0cb00b19536fe3e6a17af556e86a5f40073efe319bc582cab68002` |
| `negative/2D/100_1_-0.500000.in` | `a54b061d7cac381cd7d0ebb7955f044015aaa1f5e7b8a06d817e11f4080d9fea` |

Public biobjective TSP instances are not used.

## Smoke comparison

- Arms: weighted sum and Tchebycheff with `K = 20`, and NSGA-II.
- Budget: 100,000 decoder calls in total per arm, witness rebuilds included.
- Seeds: 1, 2, 3, shared by the arms. Fixed work only; no wall time is measured.
- Outputs per arm: the incumbent archive (decomposition only) and the archive of all evaluated
  vectors.
- Indicators, normalized by the ideal and nadir of the published front: hypervolume ratio with
  reference point 0.1 below the nadir, IGD+, exact reference points found, and points that
  dominate a reference point (must be zero).

Descriptive readings, fixed in advance:

1. Incumbent archives are inadequate if they hold fewer than half of the reference points on
   every instance. With `K = 20` they hold at most 20 points by construction.
2. A deficit signal is an evaluated-vector archive of both decompositions whose hypervolume
   ratio is more than 0.02 below that of NSGA-II on at least two instances, on every seed.
3. Three seeds, three instances, one `K` and an unvalidated reference arm cannot support
   superiority, noninferiority or a go decision. A signal only motivates the qualification.

```bash
git clone https://github.com/gaplopes/mobkp-instances /tmp/mobkp-instances
git -C /tmp/mobkp-instances checkout 3e973b5d81e385f86eacc8fab8a862021667b3c5
cd benchmarks/multiobjective
cargo test --release
I=/tmp/mobkp-instances/instances
cargo run --release -- "$I/random/2D/100_1.in" "$I/positive/2D/100_1_0.500000.in" \
  "$I/negative/2D/100_1_-0.500000.in" > smoke.csv
```

## Deferred qualification (not run)

A separate, owner-approved campaign following #177 and #176:

- At least 10 paired seeds; several instances of each correlation class at `n` of 100, 200 and
  500; a sweep of `K`; `epsilon`-constraint as a third decomposition.
- A validated independent NSGA-II (checked against a reference implementation). NS-BRKGA only
  if a reproducible reference implementation or specification exists.
- Equal total evaluations, and a separate equal-wall-time experiment including archive
  overhead, with host load recorded per run.
- Primary endpoint: paired hypervolume ratio; secondary: IGD+, coverage, feasibility,
  evaluation counts, runtime. Noninferiority margin of external decomposition against NSGA-II:
  0.01 in hypervolume ratio with a 95% interval; superiority needs an interval above zero and a
  sign test with `p < 0.05`.
- Decision gate: if external decomposition is noninferior, document the recipe and stop.
  Otherwise propose an opt-in Pareto-aware BRKGA experiment to the owner. No automatic
  promotion.

## Smoke observations (added after the preregistration commit)

Raw rows are in `smoke.csv` (45 rows: 3 instances, 3 seeds, 5 fronts). They were produced by
the code of the preregistration commit `f110a5b`, and a second run gave an identical file. Every
arm made exactly 100,000 decoder calls, every retained witness passed the verifier, no point
dominated a published point and no archive was truncated. These are descriptive observations of
a smoke run, not a performance claim.

Ranges over the nine instance-seed cells:

| Front | Points | Reference points found | Hypervolume ratio | IGD+ |
|---|---|---|---|---|
| Weighted sum, incumbents | 7 to 16 | 0 to 1 | 0.845 to 0.920 | 0.039 to 0.084 |
| Tchebycheff, incumbents | 9 to 19 | 0 | 0.804 to 0.889 | 0.057 to 0.100 |
| Weighted sum, evaluated | 40 to 127 | 0 to 4 | 0.866 to 0.960 | 0.021 to 0.076 |
| Tchebycheff, evaluated | 29 to 114 | 0 to 2 | 0.866 to 0.925 | 0.042 to 0.070 |
| NSGA-II, evaluated | 99 to 300 | 97 to 199 | 0.961 to 0.996 | 0.001 to 0.012 |

The published fronts hold 124 (random), 160 (positive) and 453 (negative) points.

- Reading 1 holds: incumbent archives held far fewer than half of the reference points in every
  cell. Keeping every evaluated vector raised the point count and, in every cell, the
  hypervolume ratio, so sampling only incumbents loses useful candidates.
- Reading 2 holds on the random and positive instances: both decompositions were more than 0.02
  below NSGA-II on every seed. On the negative instance this holds for Tchebycheff only; the
  weighted-sum gap was about 0.012 to 0.022.

Limits: the decompositions split the budget into 20 runs of about 5,000 calls that share nothing,
while NSGA-II keeps one population for 100,000 calls; `K`, BRKGA parameters and NSGA-II
parameters were not tuned or swept; NSGA-II is unvalidated; there is one decoder, one problem
family, one size and three seeds; wall time and archive overhead were not measured.

## Decision

**No-go for a native multiobjective core contract on this evidence; the question stays open.**

- One fixed scalarization per run, keeping only incumbents, is not an adequate way to obtain a
  front here and should not be documented as a recipe.
- The deficit signal motivates the deferred qualification. It does not show that the core needs
  a new contract: the reference arm that did better is itself an external search over the same
  decoder, and whether decomposition closes the gap with another `K` or with cooperation is
  untested.
- Whether to fund the qualification, or any Pareto-aware experiment, is the owner's decision.
