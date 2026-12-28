# Rust and C++ engines

> **Full Rust product transition (2026-12-28):** The standalone native problem-package sections remain relevant; the old engine selectors/bindings and measured legacy comparisons are transition/reference material. The final migration is tracked in [#357](https://github.com/MarcosPTProenca/rko-solver/issues/357). See [native CLI](native-cli.md) and [migration](migration.md). This note does not assert that legacy code has already been removed.

`engine="rust"` runs the eleven algorithms, Q-learning control and the shared elite
pool in a compiled Rust extension (`rko_solver._native`, sources in `engines/`). The Python API,
TOML parameter files, hyperparameter overrides and result metadata are unchanged: Python
still loads and validates every parameter and only passes numeric vectors to the engine.

Measured results against the pinned C++ reference and the Python engine, with their
limits, are in [benchmarks](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#native-engine-versus-c-and-python).
They are not a general speed guarantee.

## Four ways to define a problem

Pick by how much of the objective you can compile or vectorize. Evaluations per second
below are 2-second SA/BRKGA/ILS runs on one 500-item Knapsack, same machine, same
algorithms ([study](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#native-engine-versus-c-and-python) has the
controlled comparison). These measurements used a lock-enabled interpreter; the
lock column describes that setup, not a free-threading performance claim:

| Style | You write | Interpreter lock | Evaluations (millions) |
| --- | --- | --- | ---: |
| Python callbacks | `decoder`, `cost` (any Python) | held per call | 0.04 |
| Block objective | one NumPy function over a `(rows, n)` array | held per block | 0.5 to 3.3 |
| Compiled objective | one Numba `@njit` function over one key vector | **released** | 0.8 to 8.7 |
| Native problem | implement `Problem` in `engines/rust/rko-core` | **released** | 0.8 to 6.6 |

**Python callbacks (compatible).** The decoder and objective you already have:

```python
import rko_solver
from rko_solver import RKO

result = RKO(
    rko_solver.Callbacks(decoder, cost, n_variables), engine="rust", random_state=42
).solve(10.0)
```

Each call receives a fresh NumPy array, exceptions raised in callbacks propagate
unchanged, and non-finite objectives fail the solve. When the global interpreter
lock is enabled, callbacks require it and worker threads take turns. A free-threaded
build removes that lock constraint, not the need for thread-safe callback state or
separate evidence of a speedup. See [installation limits](installation.md#platforms-c-and-free-threading).

**Block objective (vectorize).** One function receives a fresh `(rows, n)` float array and
returns one finite cost per row (a NumPy array or a list):

```python
import numpy as np


def batch_objective(keys):
    chosen = keys > 0.5
    return 100000.0 * np.maximum(0.0, chosen @ weights - capacity) - chosen @ profits

result = RKO(
    rko_solver.Blocks(batch_objective, n_variables, batch_size=64), engine="rust", random_state=42
).solve(10.0)
```

The engine fills blocks with candidates that are independent (population offspring,
IPR neighbors, LNS repairs, GRASP line searches, Nelder-Mead reflection/expansion/
contraction points) and, for sequential first-improvement local-search sweeps, scores
blocks of upcoming moves speculatively: when a move is accepted the rest of the block is
scored again against the new base, so the accepted trajectory is the sequential one and only
those stale scores are wasted. SA consumes blocks of neighbors up to the first acceptance.
`batch_size` (1 to 4096, default 64) bounds the work of one call, which cannot be
interrupted. The Python engine accepts the same function and calls it with one row.

**Compiled objective (Numba).** An `@njit` function of one key vector; the engine calls its
machine code from every worker thread without the interpreter lock:

<!-- doc-test: requires numba -->
```python
import numba

@numba.njit
def objective(keys):
    profit, weight = 0.0, 0.0
    for i in range(keys.shape[0]):
        if keys[i] > 0.5:
            profit += profits[i]
            weight += weights[i]
    return 100000.0 * max(0.0, weight - capacity) - profit

result = RKO(rko_solver.Numba(objective, n_variables), engine="rust", random_state=42).solve(10.0)
```

The function must be pure: reentrant, free of Python objects, never raising, and must not
write through or keep the key array (it is a view of engine memory during the call). A
`numba.cfunc` with signature `float64(CPointer(float64), intp)` is also accepted.
Compilation happens before the timed search. Numba is optional; select the `compiled`
extra using [the installation workflow matching your source or package](installation.md#optional-features).

For the recommended authoring pattern (typed `namedtuple` data, stable ties, separate decoder and cost,
compilation cost and independent parity checks), see [Numba decoders and objectives](numba-decoders.md).

If the decoder and objective are already separate `@njit` functions, pass the objective as
`cost=`; they compile into one entry point, equal to `njit(lambda keys: cost(decode(keys)))`:

<!-- doc-test: requires numba -->
```python
import numba
import numpy as np
import rko_solver
from rko_solver import RKO

@numba.njit
def decode(keys):
    return np.argsort(keys)

@numba.njit
def cost(order):
    return float(order[0])

result = RKO(
    rko_solver.Numba(decode, 3, cost=cost), engine="rust", random_state=42
).solve(10.0)
```

Both must be Numba dispatchers, and a cfunc is not accepted as the decoder in this form. The
decoder cannot return a Python object such as a list or a tuple of arrays: `cost` must accept
whatever `decode` returns inside nopython mode.

**Your own C objective (shared library).** If your decoder and objective already exist in C or C++,
compile them into a shared library exporting one reentrant function with the signature
`double objective(const double *keys, long n)`. It must not raise and must return a finite value.
`NativeObjective` loads it and runs it on the `rust` and `cpp` engines without any Rust code:

<!-- doc-test: skip needs a compiled shared library on disk -->
```python
from rko_solver import RKO, NativeObjective

result = RKO(
    NativeObjective("build/libobjective.so", "objective", n_variables=60),
    engine="rust",
    random_state=42,
).solve(10.0)
```

The function is called from every worker thread without the interpreter lock, so it must not
keep state between calls, and it must not write through or keep the key pointer. The library and
symbol are resolved once when the object is created. Decoders that return Python objects cannot
be used this way; the decoding has to happen inside the C function.

**Native problem (fastest to start).** The decoder and objective run inside Rust. Python
exposes a built-in 0/1 Knapsack as an example (`RKO(rko_solver.problems.Knapsack(...), engine="rust")`); the
Rust core also contains TSP and Rastrigin problems used by the benchmarks. Built-in and
Numba problems run on the `rust` and `cpp` engines only; `engine="python"` rejects them. To call a
new native problem from Python, implement the `Problem` trait in `engines/rust/rko-core`
(optionally `evaluate_batch` and the `Incremental` trait); there is no Python-level API for
defining one. To run it without Python or changes to the core, create a
[standalone package](#standalone-native-problem-packages).

## Behavior to know

- `n_jobs` sets Rust worker threads. By default problems that run without the interpreter
  lock (native, Numba) use one thread per algorithm, as the C++ driver does. Python callbacks
  and NumPy block objectives default to **one** thread on a lock-enabled interpreter. On a
  free-threaded build they default to one thread per algorithm, because the lock no longer
  serializes them. This is a default: it is not a measured speedup, and callback state must be
  thread-safe ([issue 143](https://github.com/MarcosPTProenca/rko-solver/issues/143)).
  On a lock-enabled interpreter, extra threads contend for the lock. The default worker
  runs the algorithms one after another, each with an equal share of the
  remaining time. On a ten-algorithm portfolio at 2 s, one thread beat ten for NumPy block
  objectives on TSP (36.3k against 51.1k tour length), Rastrigin (0.5 against 136) and
  Knapsack, and tied for scalar callbacks. An explicit `n_jobs` always wins, and with fewer
  threads than algorithms each worker splits its remaining time among its searches.
- Seeds make a single-worker run reproducible only up to timing, as in every engine.
  Random streams are the engine's own, so trajectories differ from the Python engine.
- `max_evaluations=N` caps each search at `N` completed evaluations. Block objectives
  score only the rows that fit; the time limit can stop a search before it reaches the cap.
- `prefill_pool=True` fills the pool with `pool_size` random evaluated vectors first and
  reports it as `PoolInitializationMetadata`; the default stays off.
- With `RKO(..., engine="rust", params_dir=...)`, set `pool_replacement = "rank_cosine"`
  in the `[run]` table of `config.toml`. Omit it or use `"current"` for the
  default (evict the worst entry). `"rank"` is the rank-only comparison: it also evicts
  the worst entry. `"rank_cosine"` combines the normalized cost rank and cosine
  similarity with equal weights. The Python, C++ and automatic engines reject the
  experimental policies. The low-level native `run` continues to accept the policy
  as the third element of `flags`; older two-element tuples still use `"current"`.
- The low-level `flags` tuple accepts an optional fifth element, the boolean binary epoch reward
  (`binary_epoch_reward`, false by default). It is refused for offline portfolios and by the
  Python, C++ and automatic engines; see [Binary epoch reward](parameters.md#binary-epoch-reward-experimental).
- Set `pso_ring_topology = true` in the `[run]` table of `config.toml` (Rust engine only; the
  native `run` takes it as the thirteenth element of `flags`) to replace PSO's global-best social
  term by the best personal best of each particle's ring neighbourhood: the particle itself and
  its left and right neighbours, wrapping at both ends. Ties keep the particle, then prefer the
  left neighbour over the right one. The neighbourhood is read from the current personal bests at
  each move, so no stale choice is kept; the global best is still tracked for the incumbent and
  the pool. The option requires a PSO search in the portfolio and is refused otherwise. The
  default `false` keeps the global best and the original velocity update. The option is
  **experimental and unqualified**: this change does not verify its fidelity against the
  owner-supplied RKO 3.0 `PSO` source, and no speed or quality benefit has been established.
  See [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  and the ring topology issue (#259).
- With `RKO(..., engine="rust", params_dir=...)`, set `nelder_mead_budget = N` (a positive
  integer) in the `[run]` table of `config.toml` to cap each cooperative Nelder-Mead call at
  `N` completed evaluations. Cooperative calls are those that take their simplex vertices from
  the shared elite pool, made by SA, LNS, GA, PSO and VNS. The cap is nested under
  `max_evaluations`: a call stops before any evaluation that would exceed it, and the search
  still stops at the global limit. A capped call returns the best point it has evaluated
  and never writes the pool or the incumbent directly. Random-pool Nelder-Mead (BRKGA,
  BRKGA-CS, ILS, GRASP and their RVND calls) is unaffected. The default `0` keeps the legacy
  unbounded call. The option is experimental and makes no performance or quality claim;
  qualification is tracked in issue 279 (issue 233). The Python, C++ and automatic
  engines reject a positive value. The low-level native `run` accepts it as the seventh element
  of `flags`, where `0` disables it.
- Independent instances (experimental, Rust engine only): `algorithms=["SA:2", "ILS"]`, or
  `list = ["SA:2", "ILS"]` in `[active_metaheuristics]`, runs two independent SA searches and one
  ILS. `NAME:K` accepts K from 1 to 8, and a run holds at most 32 instances. A bare name keeps one
  search, and listing the same name twice is still rejected. Each instance has the stable identity
  `NAME#K` in `RKOResult.searches[*].worker`, its own derived seed, Q-learning controller, scratch
  and incumbent; the elite pool is shared. `time_limit` is one shared deadline, while
  `max_evaluations` caps each instance separately, as it does for every algorithm, so total work
  can reach K times the cap. The global best is the best incumbent across instances and the pool.
  The Python, C++ and automatic engines reject K > 1. The default configuration is unchanged.
  Experimental and unqualified: no speed or quality claim; qualification is tracked in issue 279
  ([#279](https://github.com/MarcosPTProenca/rko-solver/issues/279), issue 244).
- The low-level `flags` tuple accepts an optional eighth element, the boolean improvement schedule
  (`improvement_schedule`, false by default). It requires adaptive control and is refused with
  `progress_schedule`, by offline portfolios, and by the Python, C++ and automatic engines; see
  [Improvement schedule](parameters.md#improvement-schedule-experimental).
- With `RKO(..., engine="rust", params_dir=...)`, set `swap_neighborhood = "sampled"` in the
  `[run]` table of `config.toml` (Rust engine only; the native `run` takes it as the ninth
  element of `flags`) to bound the swap sweep. The default `"exhaustive"` enumerates all
  `n(n-1)/2` coordinate pairs, as before. The sampled policy evaluates
  `min(n(n-1)/2, 20n)` distinct pairs: when the full count is not larger than `20n`, every pair
  is evaluated exactly as in the exhaustive sweep; otherwise the pairs are drawn uniformly
  without replacement (Floyd's algorithm, memory `O(20n)`, bounded draws) and swept in
  ascending index order, so a fixed seed and one worker reproduce the run. The cap nests under
  `max_evaluations` like the other budgets. The option is **experimental and unqualified**:
  it makes no speed or quality claim, and its scientific comparison against the exhaustive
  sweep is deferred to issue 279 (issue 235). Other engines reject `"sampled"`.
- With `RKO(..., engine="rust", params_dir=...)`, set `ils_acceptance = "stagnation_restart"`
  in the `[run]` table of `config.toml` (Rust engine only; the native `run` takes it as the
  fourteenth element of `flags`) to enable the RKO 3.0 ILS trajectory acceptance rule
  (`ILS_ACCEPT_RESTART`, `ILS_MAX_NO_IMPROV = 10` in `Program/src/mh/ILS.h`). The default
  `"strict"` keeps legacy strict-improvement moves, where the perturbed trajectory stays equal
  to the global best. Under `"stagnation_restart"`, ILS tracks the current trajectory separately
  from its global best and accepts a non-improving local optimum (equal or worse) once 10
  consecutive iterations pass without an accepted trajectory move, resetting the counter on
  acceptance. Equal-cost moves do not reset the counter before the threshold, and the global
  best and elite pool only ever accept strict improvements. The option is **experimental and
  unqualified**: it makes no speed or quality claim, and its scientific comparison against
  strict ILS is deferred to issue 279 (issue 265). Other engines reject `"stagnation_restart"`.
- Select `"EILS"` in `algorithms` on the Rust engine to run the opt-in Enhanced Iterated Local
  Search (`Program/src/mh/EILS.h`, offline branch; `mh/eils.rs`). It perturbs the global best
  at one of five levels spanning `[beta_min, beta_max]`, escalates to the next level after
  `nmax` consecutive non-improving iterations, and resets to the minimum level after any
  improvement or after the last level. Candidates are refined by the shared RVND and accepted
  only on strict improvement. EILS is **not** part of the default portfolio, requires
  `adaptation="fixed"` (Q-learning control is rejected explicitly), and other engines
  (`python`, `cpp`, `auto`) reject it. The C++ reference backend does not implement it. The
  option is **experimental and unqualified**: it makes no speed or quality claim, and its
  comparison against fixed-intensity ILS is deferred to issue 279 (issue 252).
- Select `"TS"` in `algorithms` on the Rust engine to run the opt-in Adaptive Tabu Search
  (`Program/src/mh/TS.h`, MIT License, Chaves and Resende; `mh/ts.rs`). Each iteration samples
  `max(1, ceil(neighborhood_size * n))` neighbors using roulette-wheel selection over five
  random-key move families (swap, sorted-midpoint insert, sorted-order block reversal up to
  `0.2 * n` keys, uniform/reflected-step reassign, and mirror). Changed keys stay tabu for
  `min(tabu_tenure, max(1, floor(0.25 * n)))` iterations unless a tabu neighbor strictly
  improves the global best (aspiration), with best-tabu fallback if every sampled neighbor is
  tabu. Move weights update every 20 iterations (`reaction = 0.1`, floor `0.05`, scores
  `33`/`9`/`1`). A new global best runs RVND on a copy while the tabu trajectory continues,
  and `max_no_improvement` consecutive stagnant iterations shake the current solution in
  `[beta_min, beta_max]` and clear the tabu memory. Both `adaptation="fixed"` and
  `adaptation="adaptive"` (Q-learning over all five parameters in `ts.toml`) are supported;
  Q-learning rewards follow the shared `Adapter` contract (`binary_epoch_reward` when enabled,
  otherwise the active schedule reward) rather than hardcoding binary reward, and stagnation
  shaking also updates the tracked incumbent if it happens to beat it. TS is **not** part of
  the default portfolio, and other engines (`python`, `cpp`, `auto`) reject it. The C++
  reference backend does not implement it. The option is **experimental and unqualified**: it
  makes no speed or quality claim, and its scientific qualification is deferred to issue 279
  (issue 251).
- Select `"EDA"` in `algorithms` on the Rust engine to run the opt-in sparse edge-histogram
  Estimation of Distribution Algorithm (`Program/src/mh/EDA.h`, sparse EHBSA/WT; `mh/eda.rs`).
  It learns a bounded sparse circular edge histogram (at most 32 weighted neighbors per key,
  directed weight `1.0`, reverse `0.5`, EMA smoothing `alpha`, pruning `< 0.02`) over the top
  40% elite permutations, samples offspring with circular template retention (`cut`) and
  uniform exploration smoothing (`epsilon`), intensifies the best offspring per generation with
  the shared RVND, and supports both fixed and adaptive Q-learning modes over
  `(p, cut, alpha, epsilon)`. Shared-pool elite injection is an explicit separate policy
  controlled by `pool_injection` in `eda.toml` (`0` default disables pool reads; `4` enables
  RKO 3.0 injection of up to four pool elites every third generation). EDA is **not** part of
  the default portfolio, other engines (`python`, `cpp`, `auto`) reject it, and the C++
  reference backend does not implement it. Applicability is limited to order-based phenotypes
  where relative key adjacency carries structure; there is no automatic selection without issue
  190. The option is **experimental and unqualified**: it makes no speed or quality claim, and
  scientific qualification is deferred to issue 279 (issue 250).
- Select `"ACOR"` in `algorithms` on the Rust engine to run the opt-in Continuous Ant Colony
  Optimization over random keys (`Program/src/mh/ACO.h`; `mh/acor.rs`). It maintains a ranked
  archive of `k` solutions, computes Gaussian rank weights `w_l` parameterized by `q`, constructs
  `m` ants per generation using per-coordinate mean absolute dispersion scaled by `xi` (with
  positive floor `1e-3`), refines the best ant with the shared RVND, retains the top `k`
  solutions, and supports optional Q-learning over `(k, m, q, xi)` as well as interval-gated
  Nelder-Mead leader exchange when `nm_exchange_gating = true`. Documented safety deviation from
  `ACO.h`: truncated Gaussian rejection sampling into `[0, 1)` is bounded to `64` retries per
  coordinate with a uniform `[0, 1)` fallback so extreme dispersion cannot spin unboundedly, and
  `k >= 2` is enforced at configuration validation. ACOR is **not** part of the default
  portfolio, and other engines (`python`, `cpp`, `auto`) reject it. The C++ reference backend
  does not implement it. The option is **experimental and unqualified**: it makes no speed or
  quality claim, and scientific qualification is deferred to issue 279 (issue 249).
- With `RKO(..., engine="rust", params_dir=...)`, two independent `[run]` options expose
  RKO 3.0 VNS behavior (`Program/src/mh/VNS.h`, Rust engine only; native `run` accepts them
  as the fourteenth and fifteenth elements of `flags`):
  `vns_init_starts` (integer 1 to 100, default `1`; `10` matches RKO 3.0 best-of-10 random
  initialization) evaluates that many random starts under the normal search budget and keeps
  the best; `vns_plateau_acceptance` (boolean, default `false`) replaces the current solution
  on equal-cost moves while advancing `k`, resets `k = 1` on any strict improvement over the
  current solution, and clamps shaking intensity bounds `[k * beta_min, (k + 1) * beta_min]`
  to `[0, 1]`. Defaults are unchanged, global-best and pool updates remain strict, and other
  engines reject non-default values. Both options are **experimental and unqualified**: no
  speed or quality claim is made, and scientific qualification is deferred to issue 279
  (issue 266).
- With `RKO(..., engine="rust", params_dir=...)`, set `grasp_construction = "v3_rcl"` in the
  `[run]` table of `config.toml` (Rust engine only; the native `run` takes it as the fourteenth
  element of `flags`) to enable RKO 3.0 sampled RCL GRASP construction
  (`Program/src/mh/GRASP.h`): partial randomization of `ceil(U(0.3, 0.7) * n)` keys before
  each construction, `max(2, ceil(log2(max(2, n))))` unfixed candidates per step scored with
  the existing logarithmic lattice line search, uniform selection from the restricted candidate
  list `cost <= min + alpha * (max - min)` (`alpha` from online Q-learning or `U(0.1, 0.9)`
  offline), relative grid endpoint tolerance `h >= he * (1 - 1e-6)`, and a 10% per-construction
  time subbudget checked through `Search`. The default `"legacy"` keeps the greedy 10%-sample
  construction unchanged, and other engines reject `"v3_rcl"`. The option is **experimental and
  unqualified**: no speed or quality claim is made, and scientific qualification is deferred to
  issue 279 (issue 264).
- With `RKO(..., engine="rust", params_dir=...)`, set `brkga_cs_community = "v3"` in the
  `[run]` table of `config.toml` (Rust engine only, and the portfolio must contain `BRKGA_CS`;
  the native `run` takes it as the twenty-second element of `flags`) to enable the RKO 3.0 community
  schedule of BRKGA-CS (`Program/src/mh/BRKGA_CS.h`, MIT License, Chaves and Resende, read as a
  reference). After each generation that strictly improves the best elite, or after more than
  ten consecutive non-improving generations, the elites are clustered by the existing
  correlation graph (an edge joins a pair with signed Pearson `r > sigma`, default `sigma = 0.6`,
  weighted by `r`, as `IC()` in the reference) and label propagation (at most 100 passes), the
  best-ranked member of each community is its representative, and RVND refines only the
  first five representatives in rank order. Representatives beyond the fifth keep their keys
  and cost, and the other elites are randomized gene by gene with probability `1 - rhoe` and
  re-evaluated. Every evaluation and local search goes through `Search`, so the global budget and
  cancellation apply unchanged. The default `"legacy"` keeps the existing schedule (every tenth
  stagnant generation, Nelder-Mead beyond the first representative) and its random stream.
  Deviations from the reference: ties in label propagation follow neighbour encounter order
  instead of ascending label order; the elite count and offspring breeding keep the existing
  floor rule and mutants instead of the reference's rounding and generation; and only the
  leader of the population after the community step is published to the elite pool, whereas the
  reference publishes each improvement made inside the step. The Q-learning reward uses the
  offspring best measured before the step. The option
  is **experimental and unqualified**: no speed or quality claim is made, and scientific
  qualification is deferred to issue 279 (issue 258).
- With `RKO(..., engine="rust", params_dir=...)`, set `qtable_export_dir` in `[run]` to a directory
  to write one data-only Q-table snapshot file per adaptive search, and `qtable_import` to a
  snapshot path to warm-start every adaptive search of that snapshot's algorithm from it. Both
  default to the empty string (no file is read or written); other engines reject them. A snapshot
  is the versioned text document `RKO-QTABLE 1` (algorithm, parameter axes, state count, provenance
  of the producing search, then each state's parameters and `destination:q` actions): no pickle,
  finite values only, and an import is refused unless the grid and the action graph of the
  receiving search match exactly. File names are `<ALGORITHM>-seed<seed>-search<index>.qtable`. The export directory is created and
  probed before the search, so an unusable path raises `ValueError` before any run. Exports are
  written after the search and never overwrite: when the name is taken (for example a rerun with the
  same seed), the next free suffix `-1`, `-2`, ... is used. If an export fails with an I/O error, a
  `RuntimeWarning` names the search and the error, and the solve result is still returned; that
  snapshot is not persisted and the run must be repeated to obtain it. The option is **experimental and unqualified**: no speed or
  quality claim is made, and the cold versus warm comparison is deferred to issue 279 (issue 243).
  The Q-table transport adapts the save and load of the RKO 3.0 reference (`Program/src/lib/ql/QLearning.h`,
  MIT); deviations are the versioned schema, strict validation, explicit paths instead of a
  compiled-in folder, and atomic exclusive writes.
- With `RKO(..., engine="rust", params_dir=...)`, set `pool_credit = true` in the `[run]` table
  of `config.toml` (Rust engine only; the native `run` takes it as the twenty-ninth element of
  `flags`) to record elite-pool improvement credit. The public result exposes it as
  `RKOResult.pool_credit`, a frozen `PoolCredit` (`None` when the option is off or the engine
  is not Rust). Read it as follows:
  - `pool_credit.workers`: one `PoolCreditWorker` per search, in portfolio order, with the same
    `NAME#K` identity as `result.searches[i].worker`; fields `admitted` (pool publications),
    `best_updates` (strict run-incumbent improvements), `gain` (summed decrease) and `share`
    (fraction of `initial_best - final_best`, zero without improvement).
  - `pool_credit.trajectory`: at most 4096 `PoolCreditEvent` records in the order the pool
    recorded them, with `worker`, `evaluations` (that search's count), `elapsed_seconds` (seconds
    since the run started, after the initial pool), and `prior_best` / `new_best`.
    `trajectory_dropped` counts improvements omitted by the cap.
  - `initial_best` is the incumbent of the initial pool; without an initial pool it is the first
    admitted publication, which earns no gain. `final_best` is the best cost **published to the
    elite pool**. `result.cost` can be lower: a search may improve locally and stop before it
    publishes that point, so `final_best >= result.cost` and the two are not equal in general.
  - `pool_credit.to_dict()` returns a JSON-compatible copy with the same values and order.

  The default `false` changes nothing in the search. Other engines reject `true` before a search
  starts. The record is bookkeeping only: it makes no causal claim, and the option is
  **experimental and unqualified** (issue 245; reference `Program/src/lib/PoolCredit.h` of the
  owner-supplied MIT-licensed RKO 3.0 archive). Failing callbacks stop the run and raise as
  usual, and no partial credit is returned.
- The cosine rule follows `UpdatePoolSolutions` in `Program/src/lib/Method.h` of the
  owner-supplied MIT-licensed RKO 3.0 C++ archive (SHA-256
  `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`).
  It protects the upper half, considers only entries strictly worse than the
  proposed candidate, rescales cosine among eligible entries and breaks score ties
  by first eligible position. A zero-norm key has cosine zero; equal similarities
  give every eligible entry the same similarity term. Unlike the reference's
  near-equal-cost deduplication, Rust retains distinct keys with equal cost when
  they meet the admission rule. It rejects non-finite objectives and keeps pool
  snapshots consistent without calling the decoder under the lock.
- Cosine compares key direction, not decoded solutions. The policy is **experimental
  and unqualified**. No speed, quality or diversity benefit has been established.
  See [pool qualification (#274)](https://github.com/MarcosPTProenca/rko-solver/issues/274)
  and [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `shake_moves = "rank_block:<keys>"` in the `[run]` table of `config.toml` (Rust engine
  only; the native `run` takes it as the sixth element of `flags`) to add a fifth shaking
  move to ILS, VNS, SA and the SA temperature probe. The move reverses the keys of `<keys>`
  consecutive sorted ranks, ordered by ascending key with ties broken by gene index. The
  block must have from 2 to the problem dimension keys; other sizes are rejected before
  the search starts. The move is drawn uniformly with the four classic moves, and
  intensity keeps the classic formula. The default `"classic"` keeps the original four
  moves and random stream. The option is **experimental and unqualified**: this change
  does not verify its fidelity against the owner-supplied RKO 3.0 `Shaking` source, and
  no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `blend_kernel = "sparse"` and `blend_mutation_rate = <rate>` in the `[run]` table of
  `config.toml` (Rust engine only; the native `run` takes them as the tenth and
  eleventh elements of `flags`) to change the blending crossover used by Nelder-Mead. The default
  `"dense"` kernel draws one word per gene; `"sparse"` draws geometric gaps between
  mutations and packs parent-choice bits. Both kernels mutate each gene independently with
  the configured rate, which must lie in `[0, 1]`; the default is `0.02`, and `0` and `1`
  mutate never and always. The sparse kernel consumes the random stream differently, so a
  seeded trajectory is not bit-identical to the dense one. The option applies only to
  blending calls, such as Nelder-Mead, and is **experimental and unqualified**: no speed or
  quality benefit has been established, and no 1% versus 2% comparison is claimed. The rate is
  independent of the kernel: `blend_kernel = "dense"` with `blend_mutation_rate = 0.01` selects
  the dense kernel at 1%, and the legacy `"dense"` / `0.02` pair is unchanged. The 1% versus 2%
  and sparse versus dense comparison is run with the existing gate, `--candidate-option` and
  `--baseline-option` (see `benchmarks/README.md`); it makes no quality or speed claim. The v3
  `Blending` source (`Method.h`) uses a fixed 0.01 rate with the same gap, parent-bit and complement
  clamp; the 2% default is RKO's legacy setting. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `boundary = "reflect"` in the `[run]` table of `config.toml` (Rust engine only; the
  native `run` takes it as the twelfth element of `flags`) to fold a PSO position proposal
  outside `[0, 1)` back into the interval by reflection across the walls. The fold has period
  2 with a strict upper bound below one, and non-finite proposals are refused. The default
  `"reject"` keeps the legacy rule, which keeps the position and zeroes the velocity. The
  option requires a PSO search in the portfolio; other combinations are rejected before the
  search starts. The reusable operator is `rko_core::boundary::reflect_unit`. The option is
  **experimental and unqualified**: this change does not verify fidelity against the
  owner-supplied RKO 3.0 source, and no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `pso_velocity_init = "symmetric"` and/or `pso_reflect_velocity = true` in the `[run]`
  table of `config.toml` (Rust engine only; eighteenth and nineteenth elements of `flags`,
  both requiring a PSO search in the portfolio) to enable the RKO 3.0 PSO symmetric initial
  velocities (`[-0.1, 0.1)`) and reflected velocity sign reversal (`PSOMoveKey`). The defaults
  `"unit"` and `false` keep legacy `[0, 1)` velocities and unchanged velocity sign on
  reflection. `pso_reflect_velocity = true` also requires `boundary = "reflect"` and is
  rejected otherwise. Both options are **experimental and unqualified**: no speed or quality
  benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `pso_stagnation_restart = true` in the `[run]` table of `config.toml` (Rust engine only;
  twenty-fifth element of `flags`, requiring a PSO search in the portfolio) to enable the
  RKO 3.0 stagnation-triggered partial PSO swarm restart (`Program/src/mh/PSO.h`): after 20
  consecutive generations without strictly improving the swarm's global best,
  `max(1, ceil(0.2 * p_size))` distinct particles are selected uniformly at random, each
  restarting from a random elite pool entry with probability 0.5 (falling back to a fresh
  evaluated random position when the pool has no compatible entry) with velocity reset via the
  active velocity initializer while retaining historical personal bests (`pbest`) and the global
  incumbent unless strictly improved. The default `false` disables restarts and keeps the legacy
  PSO trajectory unchanged, and non-Rust engines or non-PSO portfolios are rejected. This option
  is **experimental and unqualified**: no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279) and
  issue #261.
- Set `chaos_local_search = true` in the `[run]` table of `config.toml` (Rust engine only;
  twentieth element of `flags`) to append the RKO 3.0 Lorenz/logistic chaotic neighborhood
  (`ChaosLS`, `18n` candidate cap, 500-step Lorenz warmup, 20-step skip, adaptive radius in
  `[0.01, 0.50]` and reflected keys) to RVND. The default `false` keeps the legacy
  four-neighborhood RVND unchanged. This option is **experimental and unqualified**: prior
  issue #87 found negative evidence for a different plateau-triggered chaos approach, and no
  speed or quality benefit is claimed here. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `relative_temperature = true` in the `[run]` table of `config.toml` (Rust engine only;
  twenty-first element of `flags`, requiring an SA or GRASP search) to normalize Metropolis
  acceptance by a running EMA of objective differences (`SA`: `0.99/0.01` over `|delta|`,
  cutoff `0.01`, reheat `0.5 * T0`; `GRASP`: `0.9/0.1` over positive uphill deltas, linear
  dimensionless cooling `1 - t/budget`). The default `false` keeps legacy absolute acceptance
  unchanged. This option is **experimental and unqualified**: no speed or quality benefit has
  been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279).
- Set `rvnd_order = "random"`, `rvnd_max_sweeps = N` (1 to 10000; 20 in RKO 3.0) and/or
  `rvnd_nelder_mead = false` in the `[run]` table of `config.toml` (Rust engine only;
  twenty-sixth, twenty-seventh and twenty-eighth elements of `flags`) to ablate RKO 3.0 `RVND`
  orchestration independently of `chaos_local_search`: uniform random selection among untried
  neighborhoods with full-list refresh on strict improvement, an explicit per-call sweep cap,
  and omitting inline Nelder-Mead. Combining `rvnd_order = "random"`, `rvnd_max_sweeps = 20`,
  `rvnd_nelder_mead = false` and `chaos_local_search = true` matches the RKO 3.0 `RVND`
  structure. Defaults (`"fixed"`, `0`, `true`) keep the legacy cheap-first order, unbounded
  sweeps and inline Nelder-Mead unchanged, and other engines reject non-default values. These
  options are **experimental and unqualified**: no speed or quality benefit has been
  established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  and [RVND orchestration (#237)](https://github.com/MarcosPTProenca/rko-solver/issues/237).
- Set `restart_fraction` in the `[run]` table of `config.toml` to a value in `(0, 1]` (Rust engine
  only; forty-first element of `flags`, default `1.0`) to split the time limit into restart
  cycles of that fraction, the last cycle ending at the limit. Each cycle creates a fresh elite
  pool, fresh search state and independent seed streams; cycle zero keeps the configured seed, so
  `1.0` is the legacy single cycle. The invocation deadline, the per-search `max_evaluations`
  budget across all cycles and the verified global incumbent carry over; pool initialization in
  later cycles is charged to the time limit rather than granting a new startup allowance. Fractions
  yielding more than 1000 cycles, Q-table export and pool credit with more than one cycle are
  rejected. Non-Rust engines reject non-default values. The option is **experimental and
  unqualified**: no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  (issue 247).
- Set `brkga_parent_selection = "mixed"` and/or `brkga_population_growth = "offspring"` in the
  `[run]` table of `config.toml` (Rust engine only; thirtieth and thirty-first elements of
  `flags`) to independently enable RKO 3.0 BRKGA mixed second-parent selection (`PUX`: non-elite
  half the time, otherwise any distinct parent, with the lower-cost parent receiving `rhoe`)
  and offspring-based population growth (`UpdatePopSize`: new chromosomes created by crossover
  from the existing population when adaptive resize increases `p`). `brkga_parent_selection = "mixed"`
  requires a `BRKGA` search in the portfolio; `brkga_population_growth = "offspring"` requires an
  adaptive `BRKGA` search. Defaults `"non_elite"` and `"random"` keep legacy behavior unchanged,
  and non-Rust engines reject non-default values. Both options are **experimental and
  unqualified**: no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  (issue 256).
- Select the opt-in `DE` algorithm (Rust engine only; not in any default portfolio) by adding
  `"DE"` to `active_metaheuristics`, or with `algorithms=["DE"]`. It is the RKO 3.0 differential
  evolution over random keys (`Program/src/mh/DE.h`, MIT License, Chaves and Resende): trials
  use DE/rand/1 or DE/current-to-best/1 chosen per target with probability 0.5 (the latter
  with the named `best - r1` term), distinct donors, forced binomial crossover and reflected
  bounds. The population `p` must be an integer of at least 4 (`p >= 4`), `cr` lies in
  `[0, 1]` and `f` is positive. Deliberate deviations from the C++ reference: each generation
  builds and scores all trials synchronously in one `eval_rows` block, so the best donor is the
  incumbent at generation start; the time-triggered Nelder-Mead calls are omitted, because
  the Rust search reads no clock outside `Search`; adaptive growth appends uniform random
  vectors and shrinking keeps the best ranked ones. Two independent `[run]` flags are
  experimental: `de_metropolis = true` accepts worse trials with the spread-scaled Metropolis
  probability (`T = std(costs) (1 - progress)`), and `de_best_refinement = true` runs RVND on
  the best trial of each generation, bounded by `rvnd_max_sweeps`. Both require a `DE` search;
  the defaults `false` keep greedy selection without refinement. Other engines reject `DE`
  and non-default values. The option is **experimental and unqualified**: no speed or quality
  benefit has been established; see [issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  and the DE slice (issue 248).
- Set `brkga_intensification`, `ga_intensification` and/or `pso_intensification` to `"rvnd"` in
  the `[run]` table of `config.toml` (Rust engine only; thirty-second to thirty-fourth elements
  of `flags`, in that order: BRKGA, GA, PSO) to replace the in-generation Nelder-Mead refinement of
  that method by one RVND call (`LocalSearch::rvnd`, with the `rvnd_*` options) on the best newly
  evaluated candidate of the generation. BRKGA refines the best crossover offspring; GA refines the
  best crossed (re-evaluated) offspring, so unchanged offspring are never re-evaluated; PSO refines
  the generation's best particle, and its personal and global bests change only on a strict
  improvement. Elite and personal-best slots are overwritten only by verified improvements.
  Each `"rvnd"` value requires its own search in the portfolio. Default `"nelder_mead"` keeps the
  legacy behavior, and non-Rust engines reject non-default values. This is an intensification
  slice, not the cooperative Nelder-Mead scheduling of RKO 3.0: the in-generation Nelder-Mead is
  replaced, not gated. Experimental and **unqualified**: no speed or quality benefit has been
  established. See [issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279) and
  [issue #257](https://github.com/MarcosPTProenca/rko-solver/issues/257).
- Set `ga_generation = "v3"` in the `[run]` table of `config.toml` (Rust engine only; forty-fifth
  element of `flags`; requires a `GA` search) for the RKO 3.0 mutation and elitism of the genetic
  algorithm (`Program/src/mh/GA.h`): each gene of every offspring, including the unpaired one of an
  odd population, is redrawn with probability below `prob_mut` whether or not the pair crossed;
  only crossed or mutated offspring are scored; with `ga_intensification = "rvnd"` only the best of
  them is refined; the best individual of the previous population replaces the worst offspring when
  strictly cheaper (when no offspring is more expensive, its keys are not carried over); and an
  adaptive population shrink keeps the cheapest individuals. Deviations from the C++ 3.0 source:
  crossover keeps this engine's two independent exchange draws per gene instead of one swap; the
  in-generation refinement follows `ga_intensification` (default `"nelder_mead"` still refines one
  random offspring, which C++ 3.0 does not); and Nelder-Mead exchange gating and Q-learning remain
  this engine's. The default `"legacy"` keeps the seeded trajectory and other engines reject
  `"v3"`. Experimental and **unqualified**: no speed or quality benefit has been established; see
  [issue #279](https://github.com/MarcosPTProenca/rko-solver/issues/279) and
  [issue #333](https://github.com/MarcosPTProenca/rko-solver/issues/333).
- Set `nm_exchange_gating = true` (and optionally `tau_min_nm`, `tau_max_nm` in `[0, 1]` with
  `tau_min_nm <= tau_max_nm`, defaults `0.005` and `0.20`) in the `[run]` table of `config.toml`
  (Rust engine only; thirty-fifth to thirty-seventh elements of `flags`) to enable RKO 3.0
  interval-gated Nelder-Mead information exchange (`TimeForNM`): each worker tracks its own
  progress since its last exchange and runs a cooperative Nelder-Mead exchange (honoring
  `nelder_mead_budget` for any pool policy) only when `(improved && delta >= tau_min_nm)` or
  `delta >= tau_max_nm`. Combine with `rvnd_nelder_mead = false` to separate local-only RVND
  intensification from gated pool cooperation. Direct pool reads outside this gate remain
  explicit exceptions (`IPR` relinking and `PSO` stagnation restarts). Requires at least one
  metaheuristic with Nelder-Mead exchange (not `IPR`/`MultiStart` alone); defaults (`false`,
  `0.005`, `0.20`) keep legacy ungated behavior unchanged, and non-Rust engines reject
  non-default values. These options are **experimental and unqualified**: no speed or quality
  benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  and [interval-gated Nelder-Mead exchange (#246)](https://github.com/MarcosPTProenca/rko-solver/issues/246).
- Set `sa_cycle_qlearning = true`, `sa_improving_level_rvnd = true`, and/or
  `sa_nonimproving_cycle_restart = true` in the `[run]` table of `config.toml` (Rust engine
  only; thirty-eighth to fortieth elements of `flags`, independently toggleable) to enable
  RKO 3.0 Simulated Annealing cycle controls: fixing one Q-learning
  parameter state per complete annealing cycle with a single binary reward on cycle completion
  (requires adaptive `SA`; interrupted cycles are not rewarded), running bounded RVND on the
  saved `SA` best incumbent after each improving temperature level, and restarting failed
  completed cycles from a random pool elite or a `0.3`-shaken copy of the saved `SA` best while
  retaining the saved best witness. Defaults (`false`) keep legacy `SA` unchanged, and non-Rust
  engines or portfolios without `SA` reject `true`. These options are **experimental and
  unqualified**: no speed or quality benefit has been established. See
  [RKO 3.0 qualification (#279)](https://github.com/MarcosPTProenca/rko-solver/issues/279)
  and [SA cycle controls (#263)](https://github.com/MarcosPTProenca/rko-solver/issues/263).
- Set `ipr_strategy` in the `[run]` table of `config.toml` (Rust engine only; forty-second element
  of `flags`) to select an opt-in IPR path shape. `"legacy"` (default) keeps the greedy one-way
  path over `floor(0.1 n)` blocks, publishes every path result and consumes the same random
  stream, so seeded runs match the previous engine. The RKO 3.0 strategies (`one_way`,
  `back_and_forth`, `mixed`, `grapr`, `truncated`, `external`, `online`) use `ceil(alpha n)` blocks,
  break ties toward the forward path, draw GRAPR and online choices from the private stream, and
  publish only a path best that strictly beats both endpoints. Deviations from the RKO 3.0 source
  (`IPR.h`): the block size uses the ceiling stated in issue 255 where the C++ source truncates;
  the GRAPR restricted list is ordered by (cost, position) instead of an unstable sort; and
  `online` uses an epsilon-greedy sample-average bandit (epsilon 0.1, round-robin over the 18 arms)
  instead of the shared Q-learning controller, with no Q-table import or export. Non-legacy values
  require an `IPR` search in the portfolio and are rejected by other engines. Experimental and
  unqualified: no speed or quality benefit has been established (issue 255, research tracker 279).
- Nelder-Mead takes its two pool vertices from the best pool entries for SA, GA, LNS, PSO
  and VNS (and may return one of them when better than the incumbent), and from two
  random entries for BRKGA, BRKGA-CS, GRASP and ILS. The choice came from a Knapsack plus
  TSP screen; the Python engine always uses the best entries and the C++ reference random
  entries.
- Local-search sweeps accept an improving move immediately and continue from it
  (strategy 1, the C++ benchmark setting); the Python engine's RVND uses fixed-base
  best improvement.
- The descent used by ILS, VNS, GRASP and BRKGA-CS tries the neighborhoods in the fixed
  order mirror, Farey, Nelder-Mead, swap and returns to the first after each improvement.
  The reference draws the next neighborhood at random; the fixed order, with the quadratic
  swap sweep last, reached better optima with fewer evaluations on Knapsack, TSP and
  Rastrigin calibration instances and removed a large TSP deficit
  ([study](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#what-changed-after-the-first-held-out-round)).
- IPR seeds an empty pool up to its capacity with random evaluated vectors before relinking,
  so it works as a single algorithm; inside a portfolio peers fill the pool first.
- `verbose=True` prints lifecycle lines only; live pool progress is not available.
- Windows, Linux and macOS builds use the same sources; only Linux has measurements.

## Optional C++ reference engine

`engine="cpp"` runs the original RKO C++ v2.0 algorithms (vendored unchanged under
`engines/cpp/vendor`, MIT license, see [NOTICE](https://github.com/MarcosPTProenca/rko-solver/blob/main/NOTICE))
behind the same problem types as the Rust engine: built-in problems, Python callbacks,
`rko_solver.Numba` objectives and the full parameter, Q-learning and result interface. It exists
to compare engines on identical objectives and for users who want the published
algorithms with the documented wrapper limits. Linux release artifacts include it;
non-Linux release artifacts do not. Source builds opt in explicitly and need a suitable
C++ compiler and OpenMP runtime. For a Linux source build with GNU C++ and OpenMP
(Open Multi-Processing):

```bash
RKO_BUILD_CPP=1 uv sync --locked
RKO_BUILD_CPP=1 uv run --locked python -c "from rko_solver import _native; print(_native.cpp_available())"
```

<!-- doc-test: requires cpp -->
```python
problem = rko_solver.problems.Knapsack(profits.tolist(), weights.tolist(), capacity)
solver = RKO(problem, engine="cpp", random_state=7)
result = solver.solve(10)
```

The checkout's `uv` cache keys include `RKO_BUILD_CPP`. Keep that setting on subsequent
`uv run` commands; changing it can synchronize a build without the C++ engine. Other
installation workflows may reuse cached artifacts, so inspect actual availability rather
than assuming an environment variable changed an already built package. Without it,
`engine="cpp"` raises an error that names `RKO_BUILD_CPP`.

Differences from the Rust engine, all imposed by the reference code:

- Budgets are at least 0.05 seconds (the reference counts whole seconds, so a fractional budget
  is a shortened last second); there is no worker cap (`n_jobs` is rejected) because the
  reference runs one OpenMP thread per algorithm and, as in the original, stops all of them
  when the deadline passes.
- IPR needs at least 10 keys: the reference computes its block size as `dimension / 10` and
  crashes the process with a division by zero below that, so the wrapper rejects it first.
  `RKO(...)` raises `ValueError` at construction when `engine="cpp"` has fewer keys and IPR is
  selected (explicitly, or by the default portfolio). Check `n_variables >= rko_solver.MIN_KEYS_CPP_IPR`
  to choose another engine, or leave IPR out of `algorithms`. A custom `params_dir` without
  `algorithms` is checked when `solve` runs.
- Runs are serialized inside a process (the reference keeps its elite pool in a global).
- `max_evaluations` is enforced by the driver without touching the reference headers: the stop
  flag they poll also reports a per-thread limit, and the first objective call after the limit
  throws a private exception that ends that algorithm (the reference's IPR polls only its own
  timer). Counts are exact, and algorithms that reach their limit stop while the others go on.
- `history_limit` records the incumbent history the way the other engines do: each improvement
  is a sample, the list is halved when it passes the cap, and a closing sample ends it at the
  final incumbent. Trajectory telemetry beyond that is not recorded, and every search reports the
  shared engine seed; the reference
  also draws part of its local-search neighborhood from an unseeded `rand()`, so equal
  `random_state` values do not give equal results.
- Python callbacks run on the reference's threads and require the global interpreter
  lock when it is enabled. With free threading, callback state must still be thread-safe.
- With plain Python callbacks (no `Numba`, `Blocks` or built-in problem), `engine="rust"` and
  `engine="cpp"` were slower than `engine="python", execution="process"` in one user report
  (issue 74: 2x to 7x fewer evaluations per second across 7 instances of 7 to 245 keys, 6 cores,
  Linux under WSL2, 20 to 30 s budgets, same decoder, objective and seed, same final objective).
  This is a single workload, not a guarantee. Use the process execution for plain Python
  callbacks unless you measure otherwise, or `engine="auto"` to let short probes decide.

## Automatic engine

`engine="auto"` chooses the engine for your specific problem by running short probes of every
candidate that can run it, then runs the full budget on the winner:

```python
solver = RKO(
    rko_solver.Callbacks(decoder, cost, n_variables), engine="auto", auto_time=2.0, random_state=7
)
result = solver.solve(30)
print(result.engine, result.execution, result.auto.chosen, result.auto.reason, result.auto.scores)
```

- **Candidates.** Python callbacks: `rust`, `rust-threads` (all CPUs), `process` (the Python
  engine with process execution) and, when built, `cpp`. NumPy block objectives: `rust`,
  `rust-threads`, `cpp`. Built-in problems and Numba objectives: `rust`, `cpp`. Restrict them
  with `auto_candidates=["rust", "process"]`.
- **Probes.** Every candidate runs twice with the same two seeds; each probe gets
  `auto_time / (2 * candidates)` seconds (at least 0.05). `auto_time` is separate from the
  `time_limit` of the final run and defaults to 10 percent of it. The selection takes longer
  than `auto_time` when `process` is a candidate, because starting worker processes is not part
  of a probe's budget but is real time; `result.auto.selection_seconds` reports it.
- **Decision.** The lowest mean probe cost wins, but the preferred candidate (the order above)
  is kept unless the winner beats it by more than the probe noise (half the spread of its two
  probes) and by more than 5 percent of its cost. A short probe can favor a candidate that loses
  over the full budget, so leaving the preferred one needs a clear advantage.
- **Result.** The returned solution is the best of all probes and the final run; `result.engine` and
  `result.execution` name the executed engine and `result.auto` records every probe, the scores, the margin, the
  reason and the seconds spent. A candidate that fails (for example unpicklable callbacks for
  `process`) is excluded and its error is kept; if all fail, `RuntimeError` is raised.
- **Not reproducible bit for bit.** The choice depends on wall-clock timing, so equal
  `random_state` values can select different engines. `n_jobs` cannot be combined with auto.

**What the evidence says.** On 15 held-out instances of five problem types (two scalar-callback
problems, a heavy NumPy objective, a heavy pure-Python objective and a Numba objective, 10 s
searches) the choice was within one percentage point of the best fixed candidate in 39 of 45 runs
(median regret 0, mean 0.6 points), and it never selected `process`. But the selection time is
not free: at equal total compute time `auto` was worse than simply running `rust` on 12 of
15 instances (exact signed-rank p = 0.008), because the median 2.5 s of probing (26 percent of the
search budget) buys nothing when the preferred candidate wins anyway. Use `auto` when you do not
know which engine suits an objective and the budget is long compared with the selection; for
problems like those measured, `engine="rust"` is already the right choice. Details and losses:
[benchmarks](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#automatic-engine).

## Limits

- A portfolio of **scalar Python callbacks** is worse on the Rust engine than on
  `execution="process"` (0 of 5 instances better in the study): the callbacks hold the
  interpreter lock, so the portfolio runs one search at a time while process execution uses
  one interpreter per worker. Single algorithms are better on the Rust engine, and a
  vectorized or Numba objective removes the gap.
- NumPy block objectives win for some algorithms (SA on Knapsack) but lose to the C++
  reference for the TSP and Rastrigin portfolios; for performance prefer a Numba objective or
  a native problem.
- Against the pinned C++ reference on held-out Knapsack, TSP and Rastrigin instances at 2 s,
  no algorithm was significantly worse and the default portfolio was better on Knapsack and
  TSP and tied on Rastrigin; IPR, MultiStart and some single algorithms are ties
  ([study](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#native-engine-versus-c-and-python)).
- Only Knapsack, TSP and Rastrigin were measured, on one Linux (WSL2) machine.
- A compiled objective is an unsafe boundary: an impure, non-reentrant or raising function
  is undefined behavior, not a Python exception.
- PSO scores one particle per call even with a block objective, because each particle uses
  the global best updated by the previous one.

## Build and test

`uv sync` builds the extension (a Rust toolchain is required). After changing Rust code:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --release
uv run pytest tests/rko/test_rust_engine.py -q
```

## Standalone native problem packages

A native problem package is an independent Cargo package (its own workspace and lock file)
that links `rko-core`, defines one problem and builds one executable. Nothing in it needs
Python. The repository has two, and `rko new` copies them:

| Family | Example | Decision | Instance format |
| --- | --- | --- | --- |
| `knapsack` | `examples/native-knapsack` | subset, maximize profit | JSON |
| `tsp` | `examples/native-tsp` | order, minimize tour length | TSPLIB subset |

They are examples built from a checkout, not published packages, and make no performance
claim.

### Create a package

Run from the repository root with Rust 1.90 or newer:

```bash
cargo install --locked --path engines/rust/rko-cli
rko new ../my-problem --family tsp --core-path engines/rust/rko-core
cd ../my-problem
cargo test --release --locked
```

The directory must not exist; its last component is the package and executable name (at most
40 lowercase letters, digits or `-`). The new package is the tested example with that name,
so it builds and passes its tests before any edit. The core source is always explicit:

- `--core-path DIRECTORY` links a local checkout. The package follows that checkout, and
  each result records its revision and whether it had uncommitted changes.
- `--core-rev COMMIT` pins a full commit id of the public repository in `Cargo.toml` and
  `Cargo.lock`. The first build downloads it.

`Cargo.lock` also pins the other dependencies; build with `--locked` to keep them.

### Author a problem with a coding agent

`skills/rko-problem/SKILL.md` is a portable [Agent Skill](https://agentskills.io) with the
steps from the original formulation to a verified result. Copy or link the `rko-problem`
directory into the skill directory of your harness, for example `~/.claude/skills/` for
Claude Code; for Codex, Pi and others, see their documentation. The skill uses only files and
the command line. RKO calls no language model, and you confirm the formulation before code is
written. The tests run the commands of the skill with a shell, not with a live agent.

### Files

| File | Role |
| --- | --- |
| `src/lib.rs` | Specification: data, decision, constraints, objective, keys, unsupported cases |
| `src/instance.rs` | Reader and validated, immutable data, with the number of keys |
| `src/decoder.rs` | Keys to a decision |
| `src/objective.rs` | Decision to a cost that the engine minimizes, and to a claimed solution |
| `src/verify.rs` | Claimed solution and its independent check |
| `build.rs`, `tests/cli.rs` and the other files of `src/` | Independent of the problem |

In the repository the common files exist once, in `examples/native-knapsack`, and
`examples/native-tsp` refers to them by path. A scaffolded package has its own copy.

**Reader.** `input::load` reads the file once, before the search, stops at `MAX_FILE_BYTES`
and calls `Instance::parse`. A reader must check sizes, ids, references,
dimensions, ranges and finite numbers, and name what it does not support. For JSON, derive
`serde::Deserialize` with `deny_unknown_fields` and wrap each structure in `input::Object`,
because `serde` alone also accepts an array of the fields. For another format, write a parser
that returns the same typed `Instance`, as `examples/native-tsp/src/instance.rs` does.

**Decoder.** `decode` receives the instance, one key in `[0, 1)` per element, reusable
`Scratch` buffers and the decision to fill. Keep it deterministic and free of I/O and of
allocation per call. To improve the search, edit only this file and rebuild. The verifier
does not use the decoder or the objective, so a wrong decoder cannot approve its own result:
an over-capacity selection ends in `no_result`, and a tour that is not a permutation ends in
a verification error. No decoder is guaranteed to reach a feasible or optimal solution.

### Build and run an example

```bash
cargo build --release --locked --manifest-path examples/native-knapsack/Cargo.toml
BIN=examples/native-knapsack/target/release/rko-knapsack
INSTANCE=examples/native-knapsack/instances/tiny.json
$BIN validate --instance "$INSTANCE"
$BIN solve --instance "$INSTANCE" --seed 7 --max-evaluations 20000 --threads 1 > solution.json
$BIN verify --instance "$INSTANCE" --solution solution.json
```

For the TSP, use `native-tsp`, `rko-tsp` and `instances/tiny.tsp`. `$BIN --help` lists the
options.

### Instance formats

**Knapsack.** One JSON object of at most 8 MiB:

```json
{"format_version": 1, "capacity": 10, "items": [{"id": "a", "weight": 6, "profit": 9}]}
```

Unknown fields are rejected. There are 1 to 100000 items with unique ids of 1 to 128 bytes;
capacity, weights and profits are non-negative integers, and total weight and total profit
are at most 2^53.

**TSP.** A UTF-8 TSPLIB file of at most 1 MiB with 3 to 2000 cities:

```text
NAME : tri
TYPE : TSP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 0
3 0 4
EOF
```

The four keywords appear exactly once; `COMMENT` lines are ignored and `EOF` is optional. Ids
are 1 to `DIMENSION` in any order, and coordinates are finite and at most 1e6 in magnitude.
Distances are rounded with `floor(d + 0.5)`. Other keywords, sections, problem types and
distance types (`GEO`, `ATT`, `CEIL_2D`, explicit matrices) are rejected.

### Budgets and reproducibility

`solve` runs a fixed portfolio through `engine::run_portfolio`: offline BRKGA
`[50, 0.15, 0.10, 0.70]` and offline ILS `[0.10, 0.20]`, with no prefill.

- `--max-evaluations N` limits **each search separately**, so the total is up to `2 N`.
- `--time-limit SECONDS` (default 10) is shared by the portfolio and also applies when an
  evaluation limit is given; each search reports which limit stopped it.
- `--threads N` caps the workers (default: one per search). `--seed` defaults to 0.

A run is repeatable with the same binary, seed, `--threads 1` and an evaluation limit that
is reached before the time limit. Multiworker runs depend on timing. A heuristic result is
not a proof of optimality.

### Output

Standard output carries one JSON document with `schema_version` 2. A `solve` document has
`status`, `feasible`, the solution fields, `objective` (direction and value), `searches`
(algorithm, seed, evaluations, stop reason, seconds), `evaluations` (total, initialization,
per search), `seed`, `configuration`, `core` (version, Git revision and dirty flag of
`rko-core`) and `timings` (read, solve, verify). The solution fields are `items`, `capacity`,
`selected`, `profit` and `weight` for the Knapsack, and `name`, `cities`, `tour` and `length`
for the TSP. The witness is verified against the instance before it is printed. Without a
feasible result, `status` is `no_result` and the witness fields are `null`.

`verify` checks the version, the status, the feasibility, the objective and every solution
field against the instance; it does not check telemetry, configuration, core identity or
timings.

Diagnostics go to standard error. Exit code 0 means success, 1 a data, engine or
verification error and 2 a usage error; a failed command prints no document. For a core
linked by path, the build reads the revision from Git; set `RKO_CORE_REVISION` when Git is
not available.
