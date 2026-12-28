# Cooperative budgets for standalone local search

> **Full Rust product transition (2026-12-28):** Use the native problem/CLI workflow for new code. Existing commands below remain only for legacy compatibility and historical reproducibility. The final migration is tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356). See [native CLI](native-cli.md) and [migration](migration.md). This note does not assert that legacy code has already been removed.

The `should_stop` keyword lets a caller bound standalone Python local-search components
without changing their existing default behavior. It accepts a zero-argument predicate
that returns `True` when the caller's deadline, evaluation allowance or cancellation
condition requires stopping.

`rvnd`, `swap_ls`, `mirror_ls`, `farey_ls` and `nelder_mead_search` accept the same
predicate. `rvnd` forwards it to the selected neighborhood. Swap, mirror and Farey
sweeps poll before each candidate; a stop returns the best fully evaluated candidate.
RVND polls before each neighborhood and keeps a better result returned by a neighborhood.
Nelder-Mead completes simplex initialization before its first poll, then polls between
iterations. One Nelder-Mead iteration is an indivisible unit and can include several
objective calls.

The predicate cannot interrupt a decoder or objective callback already in progress. A
slow callback can therefore exceed the requested wall-clock deadline. The callback should
be cheap and should not consume random values. Evaluation limits should count completed
objective calls in the caller's predicate; local-search code does not impose an implicit
candidate cap.

The default `should_stop=None` path preserves prior standalone behavior. The solver's
managed Python searches continue to use `SearchSession` callback checks; this opt-in hook is
for standalone component callers and bounded research drivers. The ILS acceptance study
passes an absolute-deadline predicate so each local-search call returns its best completed
result instead of running an unbounded RVND sweep.

## Compiled Rust search boundaries

`max_evaluations` applies per search. Public `time_limit` covers search, not all preparation
or startup; the assigned per-search duration depends on execution mode. See [execution
accounting](usage.md#execution-modes) and [startup accounting](driver-initialization.md).
Each scalar `eval` and each `probe` counts as one
logical candidate, including incremental delta probes; delta work is also reported
separately. Batch evaluation counts each completed row and truncates a batch at the exact
evaluation limit. Callers using batches must keep each block within the problem's declared
`batch_size`; one block is indivisible after it starts.

Rust checks cancellation on each scalar call and amortizes wall-clock reads across
`Problem.check_stride()` evaluations (default 8). The first valid evaluation is allowed even
if the deadline has passed. Batch evaluation checks before a block. These are cooperative
boundaries, not hard real-time guarantees: a callback or batch already in progress cannot be
preempted. User-defined Rust problems can choose a smaller stride when callback cost warrants
more frequent clock reads.

This is a stopping and incumbent-retention contract, not a performance claim. Performance
changes still require the [declared comparison protocol](performance.md) and qualified
baselines.
