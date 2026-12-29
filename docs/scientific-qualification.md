# Scientific qualification protocol

[Documentation index](index.md) · [PR section template](scientific-qualification-pr-template.md) ·
[LaTeX skeleton](https://github.com/MarcosPTProenca/rko-solver/blob/main/docs/scientific-qualification-skeleton.tex) ·
[Measurement harness](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/measurement/paired.py) ·
[Issue 177](https://github.com/MarcosPTProenca/rko-solver/issues/177)

This protocol applies to every claim that RKO is faster, better in solution quality, or should
be promoted to a default or automatic policy. It follows [VISION.md](https://github.com/MarcosPTProenca/rko-solver/blob/main/VISION.md)
and AGENTS.md: scientific evidence precedes promotion, and tests prove correctness, not improvement.

## When it applies

| Change | Protocol | Declaration |
| --- | --- | --- |
| Performance, solution-quality or time-to-target claim | Required | `Scientific claim: yes` |
| Default, automatic or adaptive policy promotion | Required, plus confirmation instances | `Scientific claim: yes` |
| Opt-in v3 implementation slice, documentation, CI or correctness-only change | Not required; state no improvement claim | `Scientific claim: none` |

An opt-in implementation PR keeps existing defaults, links its deferred qualification issue
(for example #279 or #274), and records what was actually tested. Full campaigns are not a merge
requirement for it. A PR whose experiment is only planned is not a qualification PR; it must not
describe the outcome as established.

## 1. Write the hypothesis first

Before running anything, commit a protocol file that states:

- the hypothesis and the claimed regime (problem family, dimensions, budgets, resources);
- the **success** criterion (for example, a lower confidence bound above a practical margin);
- the **failure** criterion (for example, an upper bound below the negative margin);
- the **inconclusive** outcome when the interval spans both criteria;
- the exclusion rules for runs, including the load threshold, and any tuning versus confirmation split.

Record the commit hash of the protocol in the report. Results obtained before that commit cannot
be used to choose its criteria.

## 2. Benchmark set (#178)

Use the paper set of [issue 178](https://github.com/MarcosPTProenca/rko-solver/issues/178):

- **TSP**: TSPLIB, the ten fixed `EUC_2D` instances listed in the
  [benchmark README](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/README.md)
  (eil51 to rat783), hash-verified in [`benchmarks/public/sources.py`](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/public/sources.py).
- **MDKP**: OR-Library `mknap1` (seven instances with declared optima) and the first ten instances
  of `mknapcb1`. The `mknapcb1` header zeros mean *unknown*, not an optimum of zero, so outcomes
  there are reported relative to the baseline rather than as a gap to a known optimum.
- **QAP**: the six pinned QAPLIB instances nug12, nug14, nug20, had12, chr12a and tai12a. Their
  reference values come from a mirror that the official QAPLIB table did not check.

Generalization claims need independent confirmation instances declared before the run, in addition
to the instances used for development (VISION.md, "Scientific evidence precedes promotion").
Claims are limited to the families actually tested.

## 3. Baseline and arms

- The baseline is the current `main` at the commit recorded in the report. The candidate is a
  named revision. Both are built with the same toolchain and `Cargo.lock`.
- Fixed configurations and single-algorithm baselines are required when an adaptive policy is
  claimed, so that the policy is compared with what a user could select without it.
- Non-default options are declared in the protocol, and the arms differ only in the declared option.

## 4. Two budget regimes, assessed separately

The same comparison is reported under two regimes. They are never pooled.

1. **Equal evaluation budget (fixed work).** Each run stops at the same `max_evaluations` for both
   arms. Quality is compared at that budget. The evaluation count of every run is recorded and must
   match the declared budget; wall time is recorded as a secondary measure.
2. **Equal wall time.** Both arms receive the same declared time limit and the same number of cores
   or CPU-seconds. Evaluation counts will differ and are reported. Initialization, compilation,
   coordination and selection overhead are included in the measured time.

Declare the worker or thread count of each arm and record its CPU-seconds. A nominal time limit or
pool capacity does not prove equal work; verify the counts recorded by the run.

## 5. Seeds and pairing

- Use at least **10 paired seeds** per instance. A pair is the same seed run once with each arm.
  The seed list is committed with the protocol.
- Run the arms **interleaved**: each pair runs A and B back to back, and the order inside each pair is
  randomized (AB or BA) from a committed generator seed. Record the order of every run.
- The host does not need to be idle. Record the load for every run: the CPU busy fraction over the
  run and the load average. Runs above the preregistered load threshold are reported, not dropped
  silently.

The measurement module [`benchmarks/measurement/paired.py`](https://github.com/MarcosPTProenca/rko-solver/blob/main/benchmarks/measurement/paired.py)
implements the interleaved order, the CPU busy fraction from kernel counters, an exact sign test and a
bootstrap over pairs. It currently alternates A and B in a fixed order and does not randomize AB/BA;
that randomization, and the complete harness, belong to [issue 176](https://github.com/MarcosPTProenca/rko-solver/issues/176),
which is still open. Until it lands, a report must state the order actually used.

## 6. Statistics

- **Unit of inference is the instance.** Compute the per-instance paired difference (for example the
  mean over its seeds). Seeds within an instance are not independent instances.
- Report the paired differences with a **95% bootstrap interval over instances**, not only over
  seeds. Report the **exact two-sided sign-test p-value** on the instance-level winners.
- Report means and medians for each arm, the evaluation counts, the CPU-seconds and the load.
- **Practical margins** are preregistered per family and per regime. A difference inside the margin
  is equivalence, not a win. A non-inferiority claim requires the lower bound to exceed the negative
  margin. The protocol does not fix a universal numeric margin; each report must state its own.
- When several families or regimes are declared confirmatory, state the multiple-comparison
  correction in the protocol.

## 7. Required artifacts

Each qualification produces, under the experiment directory and committed with it:

- the **experiment script** that runs the protocol and writes raw per-run rows;
- a **table** (outcome, paired differences, 95% intervals, sign-test p-value, evaluation counts,
  CPU-seconds, load), generated by the committed script;
- a **plot** of convergence against evaluations and the distribution of paired differences,
  generated by the same script;
- a short **LaTeX report** next to the experiment, starting from
  [the skeleton](https://github.com/MarcosPTProenca/rko-solver/blob/main/docs/scientific-qualification-skeleton.tex).
  The `latex-document-skill` named in issue 177 is not part of this repository; the skeleton is
  self-contained.

Negative and inconclusive results use the same artifacts and the same format. They are never
omitted, and an inconclusive result is a valid, reportable decision.

## 8. Decision labels

- **Supported**: the success criterion is met in the declared regime, and no declared family shows a
  material regression beyond its margin.
- **Not supported**: the failure criterion is met, or a material regression is found in a declared family.
- **Inconclusive**: neither criterion is met. Report the interval and the runs that could not be used.

## 9. Sealed Self-Evolve confirmation

Sealed confirmation of the Self-Evolve track follows [issue 179](https://github.com/MarcosPTProenca/rko-solver/issues/179),
including its recorded proposer decision and its sealed test split. Record the provider, model,
temperature, calls and harness version when they are observable, and record unknown values as unknown.

## 10. Declaring a PR and the gate

Every PR body states exactly one declaration line:

```text
Scientific claim: none
```

or, when the PR makes a claim, `Scientific claim: yes` followed by one line per artifact:

```text
Protocol: <committed protocol file>
Experiment: <committed script>
Table: <committed table, .csv or .md>
Plot: <committed plot, .png, .svg or .pdf>
Report: <committed LaTeX file, .tex>
```

The [`tools/scientific_claim_gate.py`](https://github.com/MarcosPTProenca/rko-solver/blob/main/tools/scientific_claim_gate.py)
check in CI runs on pull requests. It fails when the declaration is missing, repeated or malformed, and
when a declared `yes` lacks an existing artifact of the required kind inside the repository. The gate is
a presence check. It **cannot** detect an undeclared claim, verify that a protocol was committed before
its results, check that a table matches its raw rows, or judge the quality of an experiment. Reviewers
must check those points against the diff.
