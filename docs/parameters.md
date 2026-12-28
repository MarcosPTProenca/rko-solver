# Parameter reference

> **Full Rust product transition (2026-12-28):** Retain applicable underlying Rust algorithm contracts; the Python-facing API/examples are legacy. The final migration is tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356). See [native CLI](native-cli.md) and [migration](migration.md). This note does not assert that legacy code has already been removed.

[Documentation index](index.md) · [Standalone algorithms](standalone.md)

## Fixed versus adaptive

| Public option | Legacy spelling | What actually happens |
| --- | --- | --- |
| `adaptation="fixed"` | `control=0`, called **offline** | Choose parameters before searching; values remain fixed |
| `adaptation="adaptive"` | `control=1`, called **online** | Q-learning selects feasible parameter combinations during searching |

Neither mode requires internet access. Fixed mode does not run a separate tuning
experiment, and adaptive mode is not a learned decoder. Both optimize the same
objective. Adaptive control has overhead and is **not** guaranteed to improve
quality. IPR and MultiStart have no adaptive parameter axes.

RKO and every public algorithm solver retain the same configured default with
`adaptation=None` (the packaged config currently requests adaptive control).
Choose `adaptation="fixed"` explicitly when supplying manual scalar overrides. Existing `control`
calls continue to work without warnings. The legacy name is retained for
compatibility, not removed in this change. If both names are supplied, they must
agree or a `ValueError` is raised. Validation occurs when `RKO.solve()` starts.

In TOML, `[run] adaptation = "fixed"` can replace `[run] control = 0`. Python
settings override TOML defaults. Contradictory names **within** a TOML file are
rejected. Existing `[offline]` and `[online]` table names stay unchanged.

## Q-learning schedule

By default adaptive control uses the legacy schedule: epsilon windows of
`max(1, int(0.1 * horizon))` whole seconds (a single window below 10 s) and a penalty for a worse
candidate scaled by at least 1. This is the behavior of prior releases and the default on the
Python and Rust engines.

`[run] progress_schedule = true` selects the opt-in progress schedule instead. It follows search
progress, the larger of the elapsed share of the time budget and the share of `max_evaluations`
used, clamped to 0 to 1. Epsilon restarts its cosine every tenth of progress while its ceiling
falls by 0.1 per restart down to 0.1, and the learning factor is `1 - 0.9 * progress`. The schedule
therefore has the same shape for a 2 s and a 100 s run and for a run bounded only by evaluations.
Its penalty for a worse candidate is
`-min(1, (candidate - previous) / max(|previous|, |candidate|))`: it does not depend on the scale of
the objective, equal costs give 0 and a strict improvement gives 1. It is a boolean under `[run]`,
defaults to `false`, applies to the Python and Rust engines, and is not read by the C++ reference
engine, which keeps its own schedule. The progress schedule is not a measured quality improvement;
it exists because the legacy schedule never anneals for runs under about 20 s, where its first
window spans the whole run.

## Q-learning action space

`[run] action_space = "unrestricted"` (default) keeps the legacy links: a state is connected to
every other online state that differs in at most one parameter, including jumps across missing
grid values. Under `action_space = "adjacent"` a state can only stay, or move one parameter one
position up or down in its sorted list of distinct values. Infeasible positions are never skipped:
if the next value makes the state infeasible, that move does not exist. Every state therefore has at
most `2m + 1` actions for `m` parameters, and isolated states can only stay.

To opt in, set `action_space = "adjacent"` under `[run]` in your parameter directory's
`config.toml` and pass the directory as `params_dir` to `RKO`. Use adaptive control
(`adaptation="adaptive"` or `control = 1`) with the Rust engine (`engine="rust"`).
The Python and C++ engines reject this option instead of falling back. The option does not
change rewards, epsilon, learning rates, discount or Q-table persistence.

The transition sets match `CreateStates` in `Program/src/lib/ql/QLearning.h` from the
owner-supplied RKO C++ 3.0 reference recorded in
[issue #240](https://github.com/MarcosPTProenca/rko-solver/issues/240) on a sorted, distinct,
fully feasible grid. The reference enumerates the full product in the supplied axis order
and inserts stay first, then the previous and next position per axis. The Rust policy
normalizes values, filters unavailable neighbors, and sorts targets by existing state
identifier. This preserves the filtered state order without accepting infeasible settings;
it does not promise an identical seeded trajectory to the reference.

The policy is experimental and unqualified; see
[issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279) for deferred qualification.
At an equal budget of 100000 evaluations (15 test instances, 10 paired
replicates per family, gate margin 0.02 with a 0.05 floor), `adjacent` did not beat `unrestricted` on
knapsack, rastrigin-100 or rastrigin-300, and it did not pass the non-inferiority gate on any of them.
At a 2 s time budget (alone on the host, 6 CPUs against 10 engine threads, so timings are noisy),
`adjacent` passed non-inferiority on knapsack and rastrigin-100 with negligible mean differences, and
failed on rastrigin-300. A fixed-parameter baseline (`control = 0`) beat `unrestricted` on knapsack
and rastrigin-100 at equal evaluations. The limits are one split, two budgets, and no TSP, MDKP or QAP
families; non-inferiority is not superiority. Treat the option as experimental.

## Set fixed values in Python

```python
from rko_solver.metaheuristics import SA

solver = SA(
    decode, objective, 20, adaptation="fixed", execution="sequential",
    hyperparameters={"SA": {"sa_max": 100, "t0": 1000.0, "alpha": 0.98}},
)
result = solver.solve(time_limit=60.0)
```

For a portfolio, nest the same settings by algorithm:

```python
from rko_solver import RKO

solver = RKO(
    decode, objective, 20, algorithms=["SA", "PSO"], adaptation="fixed",
    hyperparameters={"SA": {"t0": 1000.0}, "PSO": {"w": 0.6}},
    execution="sequential",
)
```

Only supplied values change. Installed TOMLs are never rewritten. Unknown keys,
booleans, NaN/infinity, fractional integer settings and invalid joint domains
are rejected. Scalar overrides cannot be combined with adaptive mode: configure
adaptive choices in `[online]` named TOML axes through `params_dir` instead.

## Algorithm parameters

The defaults below are the **packaged fixed TOML defaults** used by the public individual solvers
and RKO, not necessarily the defaults of direct class constructors. They are
starting points, not recommendations for every problem. Costs are assumed to be
minimized; temperature scales depend on your objective's magnitude.

### SA — simulated annealing

| Key | Default | Valid domain | Meaning and trade-off |
| --- | --- | --- | --- |
| `sa_max` | 1027 | integer >= 1 | Proposals per temperature level; more proposals spend longer at each temperature |
| `t0` | 340.3863933617792 | > 0 | Initial temperature scale; higher values accept more deteriorations for the same cost difference |
| `alpha` | 0.8601360548373771 | 0 < value < 1 | Cooling multiplier; nearer one cools more slowly |
| `beta_min` | 0.0035204893377555175 | [0, 1] | Lower shaking-intensity factor relative to chromosome length |
| `beta_max` | 0.008242788398191462 | [0, 1], >= `beta_min` | Upper shaking-intensity factor; larger values apply more operations |

These fixed values are used only when `adaptation="fixed"` (or `control=0`). The default
adaptive mode ignores them and starts from its own `[online]` grid. They are the exact
configuration that was selected using training data alone and then confirmed on held-out
instances; see the cross-family preset section of `benchmarks/README.md`. The evidence covers
three synthetic families (Knapsack, travelling salesperson, shifted Rastrigin), two sizes each and
50,000 and 500,000 evaluations on the Rust, Python and C++ engines. It does not cover other
problem types, objective scales or evaluation budgets far outside that range, so keep tuning for
your own problem. The previous fixed values were `sa_max=1000`, `t0=1000000.0`, `alpha=0.99`,
`beta_min=0.01` and `beta_max=0.05`.

Adaptive choices are made per temperature level. A selected `t0` governs the next
schedule, not a reset of an active temperature. See [SA control](sa-control.md).

### ILS — iterated local search

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `beta_min` | 0.10 | [0, 1] | Minimum shaking-intensity factor before RVND refinement |
| `beta_max` | 0.20 | [0, 1], >= `beta_min` | Maximum shaking-intensity factor; larger intervals encourage escaping the incumbent basin |

### TS — adaptive tabu search (experimental, Rust engine only)

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `max_no_improvement` | 1000 | integer >= 1 | Stagnant iterations before shaking the current solution and clearing tabu memory |
| `tabu_tenure` | 20 | integer >= 0 | Iterations a changed key stays tabu (capped at `max(1, floor(0.25 * n))`) |
| `neighborhood_size` | 0.50 | > 0 | Multiplier `nu` for `max(1, ceil(nu * n))` sampled neighbors per iteration |
| `beta_min` | 0.05 | [0, 1] | Minimum stagnation-shaking intensity |
| `beta_max` | 0.25 | [0, 1], >= `beta_min` | Maximum stagnation-shaking intensity |

`TS` is opt-in (absent from the default portfolio), runs only on `engine="rust"`, and supports
both fixed (`ts.toml` `[offline]`) and adaptive Q-learning (`ts.toml` `[online]`) modes. It is
**experimental and unqualified**: no speed or solution-quality claim is made; scientific
qualification is tracked in [issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279).

### VNS — variable neighborhood search

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `k_max` | 5 | integer >= 1 | Maximum neighborhood index before the outer loop restarts |
| `beta_min` | 0.05 | [0, 1] | Base shaking intensity; level k uses [k * beta_min, (k + 1) * beta_min] |

Shaking performs `int(n_variables * sampled_intensity) + 1` random perturbation
operations (at least one), which may touch the same coordinate repeatedly. These
are **not** exact counts of distinct changed keys. VNS scales the interval by its
neighborhood index; it can exceed one and is not capped to one by the operator.

### LNS — large neighborhood search

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `beta_min` | 0.10 | [0, 1] | Minimum fraction destroyed before repair |
| `beta_max` | 0.30 | [0, 1], >= `beta_min` | Maximum destroy fraction; larger fractions increase repair work |
| `t0` | 10000.0 | > 0 | Metropolis temperature scale for accepting worse repaired candidates |
| `alpha_lns` | 0.95 | 0 < value < 1 | Geometric cooling factor; nearer one cools more slowly |

### BRKGA and BRKGA-CS — biased random-key genetic searches

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `p` | 50 | integer >= 2 | Population size; larger populations cost more evaluations per generation |
| `pe` | 0.15 | [0, 1], subject to joint check | Fraction retained as elite parents (at least one elite) |
| `pm` | 0.10 | [0, 1], subject to joint check | BRKGA: random-mutant fraction; **BRKGA-CS: per-gene mutation probability** |
| `rhoe` | 0.70 | [0, 1] | Probability of inheriting an elite-parent gene during crossover |

BRKGA requires `max(1, int(p * pe)) + int(p * pm) < p` so offspring slots remain, and
`int(p * pm) >= 1` so every generation draws at least one fresh random mutant. Without
mutants the only new key values come from the elite local step, and the search loses the
uniform fresh sample that keeps every region of the key space reachable. Offline settings
that break either rule raise `ValueError` in every engine; adaptive grids skip such states
and fail only when no state remains. With the default `pm = 0.10` this means `p >= 10`.
BRKGA-CS requires `max(1, int(p * pe)) < p`; its `pm` is not a mutant count.
Do not transfer parameter interpretations blindly between these two variants.
The Rust engine accepts `[run] brkga_cs_community = "v3"` (experimental, requires BRKGA_CS)
to use the RKO 3.0 community trigger and refinement cap; the default `"legacy"` keeps the
existing schedule. See `docs/native.md` for the deviations from the reference.
The direct BRKGA-CS constructor also exposes `sigma=0.6`, a positive correlation
threshold for community detection. It is not a configurable scalar in the
high-level TOML/override schema; inspect the constructor for that advanced use.

Experimental Rust-only `restart_fraction` (`1.0` default, legacy single cycle) splits the time
limit into restart cycles of the given fraction in `(0, 1]`, each with a fresh elite pool and
independent seeds, while the per-search `max_evaluations` budget and the verified incumbent carry
across cycles. It is unqualified; see [native engine notes](native.md#behavior-to-know) and
[issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279).

Two experimental Rust-only `[run]` options control BRKGA mating and adaptive resize independently:
`brkga_parent_selection` (`"non_elite"` default, or `"mixed"` for RKO 3.0 mixed second-parent
selection with distinct-parent enforcement and cost-ordered `rhoe` bias; requires a `BRKGA`
search) and `brkga_population_growth` (`"random"` default, or `"offspring"` to fill new slots by
crossover when adaptive resize increases `p`; requires adaptive control and a `BRKGA` search).
Both are unqualified; see [native engine notes](native.md#behavior-to-know) and
[issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279).

The opt-in `DE` algorithm uses the `[offline]` and `[online]` tables of `de.toml` for
`p` (population, at least 4), `cr` (crossover probability in `[0, 1]`) and `f` (positive
differential weight). It runs only on `engine='rust'` and is not part of the default
`active_metaheuristics` list. Two experimental Rust-only `[run]` flags, `de_metropolis` and
`de_best_refinement` (both `false` by default), each require a `DE` search in the portfolio.
Three experimental Rust-only `[run]` options choose the per-generation refinement of each method:
`brkga_intensification`, `ga_intensification` and `pso_intensification`. The default
`"nelder_mead"` keeps the legacy Nelder-Mead refinement; `"rvnd"` runs one RVND call on the best
newly evaluated candidate of the generation instead. Each `"rvnd"` value requires its matching
search (`BRKGA`, `GA` or `PSO`). Unqualified; see [native engine notes](native.md#behavior-to-know).

The experimental Rust-only `[run] ga_generation` option selects the `GA` generation policy:
`"legacy"` (default) mutates only crossed pairs and has no elitism; `"v3"` requires a `GA` search.
Unqualified; see [native engine notes](native.md#behavior-to-know).

Three experimental Rust-only `[run]` options control interval-gated Nelder-Mead information
exchange (`TimeForNM`): `nm_exchange_gating` (`false` default), `tau_min_nm` (`0.005` default,
minimum normalized progress interval after an improvement) and `tau_max_nm` (`0.20` default,
maximum normalized progress interval during stagnation), with `0 <= tau_min_nm <= tau_max_nm <= 1`.
Custom `tau_min_nm`/`tau_max_nm` values require `nm_exchange_gating = true`, and the portfolio
must include at least one metaheuristic with Nelder-Mead exchange. These options are unqualified;
see [native engine notes](native.md#behavior-to-know) and
Three independent experimental Rust-only `[run]` options control RKO 3.0 Simulated Annealing
cycle behavior: `sa_cycle_qlearning` (`false` default; fixes one
Q-learning state per complete annealing cycle with a single binary reward on completion,
requiring adaptive `SA`), `sa_improving_level_rvnd` (`false` default; runs bounded RVND on the
saved `SA` best after improving temperature levels), and `sa_nonimproving_cycle_restart`
(`false` default; restarts non-improving completed cycles from a pool elite or `0.3`-shaken
saved best while preserving the saved best witness). All three require an `SA` search and are
unqualified; see [native engine notes](native.md#behavior-to-know) and
[issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279).

One experimental Rust-only `[run]` option selects the IPR path relinking: `ipr_strategy`. The
default `"legacy"` keeps the greedy one-way path over `floor(0.1 n)` blocks and publishes every
path result. `"one_way"`, `"back_and_forth"`, `"mixed"`, `"grapr"`, `"truncated"` and
`"external"` run the RKO 3.0 path shapes over `ceil(alpha n)` blocks with alpha 0.10 and publish
only results that strictly beat both endpoints; `"online"` chooses alpha in {0.05, 0.10, 0.20} and
the path shape per relinking. Non-legacy values require an `IPR` search. Unqualified; see
[native engine notes](native.md#behavior-to-know) and
[issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279).

### GA — genetic algorithm

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `size_pop` | 50 | integer >= 3 | Population size for three-way tournament selection |
| `prob_cros` | 0.80 | [0, 1] | Pair-level crossover gate, not elite inheritance probability |
| `prob_mut` | 0.02 | [0, 1] | Probability of replacing each mutated gene with a new random key |

### PSO — particle swarm optimization

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `p_size` | 30 | integer >= 1 | Number of particles, not elite-pool size |
| `c1` | 2.0 | >= 0 | Personal-best attraction coefficient |
| `c2` | 2.0 | >= 0 | Global-best attraction coefficient |
| `w` | 0.70 | >= 0 | Inertia/constriction multiplier in this implementation's velocity formula |

The implemented update is `V = w * (V + c1*r1*(Pbest-X) + c2*r2*(Gbest-X))`,
not a guarantee of the common textbook `w*V + ...` variant. Out-of-range gene
positions revert to their previous values and their velocity components become zero.
For opt-in Rust-only PSO extensions (`boundary = "reflect"`, `pso_ring_topology`,
`pso_velocity_init`, `pso_reflect_velocity`, and `pso_stagnation_restart`), see
[Rust and C++ engines](native.md#behavior-to-know).

### GRASP — construction plus local refinement

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `hs` | 0.125 | > 0 | Initial line-search step size; coarser steps reduce grid resolution |
| `he` | 0.00098 | > 0 and <= `hs` | Final step threshold; smaller values allow finer search and more work |

The adaptive `alpha_grasp` axis is retained for reference state-graph compatibility
but does **not** control a restricted candidate list or directly change construction.
It is not a fixed scalar override. See [alpha contract](grasp-alpha.md) and
[line-search behavior](grasp-line-search.md). The step is halved after construction
fails to improve the global best, not unconditionally on every iteration.

### EILS — enhanced iterated local search (experimental, Rust engine only)

Selected with `algorithms=["EILS"]` and `adaptation="fixed"`; it is not in the default
portfolio. Offline values come from `[offline]` in `eils.toml`: `beta_min` and `beta_max` are
the perturbation intensities of the first and last of five levels
(`0 <= beta_min <= beta_max <= 1`), and `nmax` is the number of consecutive non-improving
iterations tolerated per level (an integer of at least 1). The defaults are `0.10`, `0.40` and
`3`. The `[online]` grid is empty because Q-learning control is not supported. The option is
experimental and unqualified; see `docs/native.md`.

### EDA — sparse edge-histogram estimation of distribution (experimental, Rust engine only)

Selected with `algorithms=["EDA"]` in either `fixed` or `adaptive` mode; it is not in the
default portfolio. Offline values come from `[offline]` in `eda.toml`: `p` is the population
size (integer `>= 6`, default `40`), `cut` is the template cut ratio (`0 < cut <= 1`, default
`0.35`), `alpha` is the edge-histogram EMA learning rate (`0 < alpha < 1`, default `0.20`),
`epsilon` is the uniform exploration smoothing weight (`>= 0`, default `0.10`), and
`pool_injection` is the explicit shared-pool elite injection count (integer `>= 0`, default `0`
disabled; `4` matches RKO 3.0 injection every third generation). The `[online]` grid adapts
`(p, cut, alpha, epsilon)`. Applicability is intended for order-based phenotypes without
automatic selection (issue 190). The option is experimental and unqualified; qualification is
tracked in issue 279 (see `docs/native.md`).

### ACOR — continuous ant colony optimization (experimental, Rust engine only)

Selected with `algorithms=["ACOR"]` on `engine="rust"`; it is not in the default portfolio.
Both `adaptation="fixed"` and `adaptation="adaptive"` (Q-learning) are supported from
`acor.toml`.

| Key | Default | Valid domain | Meaning |
| --- | --- | --- | --- |
| `k` | 50 | integer >= 2 | Ranked solution archive size retained across generations |
| `m` | 2 | integer >= 1 | Number of ant solutions constructed per generation |
| `q` | 0.01 | > 0 | Intensification factor controlling Gaussian rank-weight decay |
| `xi` | 0.85 | > 0 | Convergence-speed multiplier on per-coordinate archive dispersion |

The packaged `[online]` grid covers `k = [50.0, 75.0]`, `m = [2.0, 3.0]`,
`q = [0.01, 0.1, 0.3]` and `xi = [0.80, 0.85]`. The option is experimental and unqualified;
qualification is tracked in issue 279 (see `docs/native.md`).

### IPR and MultiStart

Neither exposes tunable fixed/adaptive search hyperparameters. IPR depends on
elite diversity and enough pool capacity to retain a pair; MultiStart simply
samples independent random keys. Neither can guarantee feasibility or optimality.

## Population, pool and budget are different

`pool_size` controls shared elite retention; `p`, `size_pop` and `p_size` control
algorithm populations. They are not interchangeable. A larger population can
consume a short budget before completing a generation. Likewise, adaptive grids
with many combinations can add initialization/control overhead. Benchmark choices
with your actual decoder rather than assuming larger means better.

Inspect `result.searches[0].parameters` and `.parameter_grid` for validated initial
settings and adaptive axes. They are snapshots, not final parameters or a history
of Q-learning state transitions. See [result accounting](usage.md#result-accounting-and-configuration-snapshots).

## Binary epoch reward (experimental)

`[run] binary_epoch_reward = true` replaces the penalty of an adaptive epoch with a binary reward:
1 when the algorithm's own best strictly improves on the best it held at the start of the epoch,
and 0 otherwise. Worse and equal candidates both earn 0. The default is `false`, which keeps the
magnitude reward of the active schedule.

- The comparison uses only the algorithm-local best. Improvements that other searches publish to
  the shared elite pool never change it, so they earn no credit.
- Each epoch is credited at most once, and the credit is applied after the epoch's outcome is
  observed. An epoch interrupted by the evaluation budget, the time limit or cancellation before
  its outcome is observed is not credited.
- The flag is independent of `progress_schedule`: it changes only the reward, not the epsilon or
  learning schedule.
- It requires `control = 1`, the Rust engine and at least one adaptive search. Other engines and
  offline configurations reject it instead of falling back.

This option is experimental. It carries no performance or solution-quality claim; its scientific
qualification is tracked in issue 279 (implementation issue 241).

## Improvement schedule (experimental)

`[run] improvement_schedule = true` drives the adaptive epsilon from each epoch's best-cost change
instead of the whole-second windows or the progress cosine. Epsilon starts at 0.95. After an
adaptive epoch whose best cost strictly improves on the best it held at the epoch start, epsilon
becomes `max(0.1, epsilon * (1 - delta))`, where `delta` is the relative improvement
`(previous - candidate) / |previous|` capped at 0.1. A previous cost whose magnitude is below
`f64::MIN_POSITIVE` (the Rust `REWARD_SCALE_FLOOR`, in practice exact zero) has no relative scale
and uses the cap; any other previous cost, negative or positive, uses the relative formula. Equal and worse epochs leave epsilon
unchanged, non-finite costs are ignored, and epsilon never falls below 0.1. A constant objective
therefore keeps epsilon at 0.95 for the whole run.

- The learning factor is `1 - 0.9 * progress` and the discount factor is 0.8, as in the progress
  schedule.
- The reward is independent: `binary_epoch_reward` and the magnitude reward keep their meaning, and
  the cosine restart counter and the algorithms' own restart rules are not changed.
- With `restart_fraction` below one, every restart cycle builds a fresh controller, so epsilon
  starts again at 0.95 in each cycle; the per-search evaluation budget still spans all cycles.
- It requires `control = 1`, the Rust engine and at least one adaptive search. It cannot be
  combined with `progress_schedule = true`; that pair, offline configurations and other engines are
  rejected instead of falling back. The default `false` keeps the earlier schedule.

Cancellation: `run_portfolio` creates its own cancel flag, so a caller cannot cancel it through the
public entry point. The schedule's stop behavior is tested through the per-worker path, with a
caller-owned `Search` cancel flag, which proves the run stops and keeps a witnessed incumbent. The
public-API cancellation is a stated limitation and is not covered.

Known deviations from the owner-supplied RKO 3.0 source (`src/lib/ql/QLearning.h`, `ComputeDelta`
and `SetQLParameter`; `src/mh/ILS.h` and `src/mh/GA.h` callers). They are documented, not
corrected; each is pinned or stated by a test or code path:

- Epoch gain versus per-step maximum. v3 computes `delta` as the maximum of the capped relative
  gains of each individual best improvement inside the iteration (`delta = max(delta,
  ComputeDelta(...))`, GA and ILS), and applies `epsilon * (1 - delta)` once per iteration. The
  Rust engine caps the single gain from the epoch start to the epoch end. Two successive 7%
  improvements in one epoch therefore give epsilon `* 0.90` in Rust (cap) and `* 0.93` in v3
  (pinned by `qlearning/tests.rs`, `improvement_schedule_caps_the_whole_epoch_gain_once`).
- Zero threshold. v3 treats an old best with `|old| < 1e-12` (absolute) as zero and uses the cap.
  Rust uses `|previous| < f64::MIN_POSITIVE`, so a small non-zero previous cost such as `1e-13` uses
  the relative formula in Rust and the cap in v3.
- Non-finite and worsening values. v3 has no guard for them; Rust ignores non-finite pairs and any
  epoch without a strict improvement, which is a safety deviation.
- v3 ILS assigns, rather than maximizes, the delta of its local-best update before the current-best
  update; Rust uses the epoch-level gain described above and does not reproduce that ordering.
- Learning factor. v3 decays the learning factor with elapsed time over `MAXTIME * restart`; Rust
  uses the search progress, the larger of the time and evaluation fractions of the current restart
  cycle. Both clamp to `[0.1, 1]`; the difference is not changed by this option.

This option is experimental and unqualified. It carries no performance or solution-quality claim.
The implementation is tracked in issue 242; scientific qualification against the time, progress and
fixed-schedule baselines is tracked in issue 279.

## RVND orchestration (experimental)

By default the Rust engine runs RVND in a fixed cheap-first order (`mirror`, `Farey`,
`Nelder-Mead`, `swap`), resetting to the first neighborhood after each strict improvement and
continuing until all active neighborhoods fail in a row. Three `[run]` options let you ablate
RKO 3.0 `RVND` orchestration independently of `[run] chaos_local_search`:

- `rvnd_order`: `"fixed"` (default) or `"random"`. Under `"random"`, each step draws the next
  untried neighborhood uniformly without replacement, refreshes the active list after a strict
  improvement and removes a non-improving neighborhood.
- `rvnd_max_sweeps`: integer from `0` to `10000` (`0` default keeps unbounded sweeps; `20`
  matches RKO 3.0 `numLS * 5` for four neighborhoods). Stops the RVND call after at most that
  many neighborhood sweeps while preserving the best solution found.
- `rvnd_nelder_mead`: boolean (`true` default keeps Nelder-Mead inline inside RVND; `false`
  omits inline Nelder-Mead so RVND runs only over swap, mirror, Farey and optional chaos).

All three options require `engine="rust"`; `python`, `cpp` and `auto` engines reject non-default
values instead of falling back. These options are **experimental and unqualified**: no performance
or solution-quality claim is made; implementation is tracked in issue 237 and scientific
qualification in issue 279.
