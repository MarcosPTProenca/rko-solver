# Numba decoders and objectives

> **Full Rust product transition (2026-12-28):** Use the native problem/CLI workflow for new code. Existing commands below remain only for legacy compatibility and historical reproducibility. The final migration is tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356). See [native CLI](native-cli.md) and [migration](migration.md). This note does not assert that legacy code has already been removed.

This page describes the preferred workflow for writing a decoder and objective in Python and
running them on the compiled engines: typed Numba functions passed to `rko_solver.Numba`.
It documents the existing path only and makes no general speed claim. How much faster this is
than other styles depends on the objective; the measured comparisons, with their limits, are in
[Rust and C++ engines](native.md) and in the [benchmarks](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md#native-engine-versus-c-and-python).

The workflow has six parts:

1. Keep the instance data in a `namedtuple` of NumPy arrays and scalars, as a module global.
2. Write the decoder and the cost as separate `@njit` functions.
3. Use `kind="mergesort"` wherever the decoder sorts keys, so ties resolve by index.
4. Pass both to `rko_solver.Numba(decode, n_variables, cost=cost)`.
5. Measure the compilation cost separately from the search budget.
6. Check the returned cost against an independent NumPy implementation.

The example below is a complete, runnable setup: a greedy knapsack decoder that inserts items in
key order, a separate Numba cost, a solve on the Rust engine, and the independent reference that
the later sections reuse.

<!-- doc-test: requires numba -->
```python
from collections import namedtuple

import numba
import numpy as np
from rko_solver import RKO, Numba

Knapsack = namedtuple("Knapsack", ["profits", "weights", "capacity"])
N_ITEMS = 60
DATA = Knapsack(
    profits=np.array([10.0 + (index * 37) % 91 for index in range(N_ITEMS)]),
    weights=np.array([5.0 + (index * 53) % 47 for index in range(N_ITEMS)]),
    capacity=700.0,
)


@numba.njit
def decode(keys):
    order = np.argsort(keys, kind="mergesort")
    chosen = np.zeros(keys.shape[0], dtype=np.bool_)
    load = 0.0
    for index in order:
        if load + DATA.weights[index] <= DATA.capacity:
            chosen[index] = True
            load += DATA.weights[index]
    return chosen


@numba.njit
def cost(chosen):
    profit = 0.0
    for index in range(chosen.shape[0]):
        if chosen[index]:
            profit += DATA.profits[index]
    return -profit


def reference_cost(keys):
    order = np.argsort(keys, kind="stable")
    chosen = np.zeros(len(keys), dtype=bool)
    load = 0.0
    for index in order:
        if load + DATA.weights[index] <= DATA.capacity:
            chosen[index] = True
            load += DATA.weights[index]
    return -float(DATA.profits[chosen].sum())


problem = Numba(decode, N_ITEMS, cost=cost)
result = RKO(problem, engine="rust", random_state=42).solve(2.0)
assert result.cost == reference_cost(result.keys)
```

## Typed immutable data

Numba compiles a function against the types of the globals it reads, and it freezes their
values at the first compilation. A `namedtuple` of arrays and scalars is a typed, immutable
container, so compiled code can read `DATA.weights[index]` directly. A global `dict` is not
typed, and compilation fails:

<!-- doc-test: requires numba -->
```python
import numba
import numpy as np
from numba.core.errors import TypingError

LOOKUP = {"weights": np.arange(4.0)}


@numba.njit
def uses_dict(keys):
    return float(LOOKUP["weights"][0] + keys[0])


try:
    uses_dict(np.array([1.0]))
except TypingError as error:
    print([line for line in str(error).splitlines() if "Untyped global" in line][0])
```

Because globals are frozen at compilation, rebinding `DATA` after the first compilation in the
same process does not change the compiled objective. Build a new `Numba` problem from new data
instead of rebinding module globals.

## Stable ties

Keys often tie, for example after rounding or when two items share a value. The order of tied
entries decides the decoded solution, so the decoder must sort with a stable algorithm. Use
`np.argsort(keys, kind="mergesort")` inside Numba: it resolves ties by index, as NumPy's
`kind="stable"` does on the Python side. The default `kind="quicksort"` does not keep tied
entries in index order. In a check run while writing this page, 2000 random tie-heavy key vectors
(24 keys each, values in quarters) matched NumPy's stable order every time with `mergesort`, and
the default quicksort differed from it in every one of them.

<!-- doc-test: requires numba -->
```python
import numba
import numpy as np


@numba.njit
def stable_order(keys):
    return np.argsort(keys, kind="mergesort")


ties = np.array([0.5, 0.1, 0.5, 0.1, 0.9])
assert np.array_equal(stable_order(ties), np.argsort(ties, kind="stable"))
print(stable_order(ties))
```

## Separate decoder and cost

Keep the decoder (keys to a structured solution) and the cost (solution to a number) as two
functions, and pass the cost with `cost=`. rko-solver then compiles one native entry point,
equal to `cost(decode(keys))`. The decoder's output must be something `cost` accepts inside
Numba's nopython mode, as the boolean array in the example does. Both arguments must be Numba
dispatchers. The single-function form and its rules are described in
[Rust and C++ engines](native.md).

Separate functions also make the parity check below simple: each half can be compared with its
own NumPy reference.

## Compilation cost and search time

Constructing `Numba(...)` compiles the functions. That work happens before `solve` starts its
search, and `time_limit` counts only the search, not startup. On the development machine (WSL2,
Numba 0.68.1), a first construction of the example took between about 2 and 21 seconds across
runs, and a second construction of the same dispatchers in the same process took under one
second. So compilation is a fixed cost paid when the problem is built, and the search cost grows
with the budget. For short budgets, measure both:

<!-- doc-test: skip needs a multi-second compile; timing is reported, not asserted -->
```python
import time

start = time.perf_counter()
problem = Numba(decode, N_ITEMS, cost=cost)
compiled_at = time.perf_counter()
result = RKO(problem, engine="rust", random_state=42).solve(10.0)
print(f"compile {compiled_at - start:.1f} s, solve {result.elapsed_seconds:.1f} s")
```

## Explicit errors

Validation happens when the problem object is built, before any search starts. These cases
raise `ValueError` with the messages shown below (checked on the development machine):

<!-- doc-test: requires numba -->
```python
import numba
from rko_solver import Numba


@numba.njit
def objective(keys):
    return float(keys[0])


def plain_python(keys):
    return float(keys[0])


for label, build in [
    ("plain Python function", lambda: Numba(plain_python, 8)),
    ("non-positive dimension", lambda: Numba(objective, 0)),
    ("cost with a non-Numba decoder", lambda: Numba(plain_python, 8, cost=objective)),
]:
    try:
        build()
    except ValueError as error:
        print(label, "->", str(error).splitlines()[0])
```

Two failures happen during the solve rather than at construction. A non-finite objective value
fails the solve with `ValueError: Objective callbacks must return finite costs.`. A `Numba`
problem with `engine="python"` is rejected with a `ValueError` that asks for `rust`, `cpp` or
`auto`.

## Score parity

Each returned solution should be checked by an implementation that shares no code with the
compiled path. The check below compares `cost(decode(keys))` with the NumPy reference on 40 random
key vectors, half of them with heavy ties. It reuses `decode`, `cost` and `reference_cost` from
the first example:

<!-- doc-test: requires numba -->
```python
rng = np.random.default_rng(0)
for trial in range(40):
    if trial % 2:
        keys = rng.random(N_ITEMS)
    else:
        keys = rng.integers(0, 4, size=N_ITEMS) / 4.0
    assert abs(cost(decode(keys)) - reference_cost(keys)) <= 1e-9
print("parity ok on 40 key vectors")
```

The example's costs are sums of integer-valued floats, so the two sides agree exactly. For
general real-valued data, use a tolerance and state it. The first example also checks the
engine's returned cost against the reference evaluated on the returned keys, which covers the
whole path from the engine's best vector to the score.

## Rules for the objective

- The function must be pure and reentrant, must not use Python objects, and must return a finite
  float for every key vector.
- It must not keep or write through the key array; it is a view of engine memory during the call.
- A raising function is undefined behavior in a compiled objective, not a Python exception.
  Validate data before the solve.
- Numba is optional. Install the `compiled` extra as described in
  [installation](installation.md#optional-features).
