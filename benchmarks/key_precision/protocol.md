# Preregistered Protocol: Mixed-Precision and Fixed-Point Random Keys, Stage 1 (#414)

## Scope

Stage 1 only: precision diagnostics on read-only quantized views of `f64` random keys, adversarial boundary fixtures, deterministic tests and a kernel harness. Nothing in `engines/rust` changes. No packed population is wired into a solver; the kernel harness times isolated loops over packed arrays. This protocol is committed before any diagnostic or timing run.

## Arms

Every arm keeps objective, verification and cost in `f64`. A view quantizes a key and expands it back to `f64`.

| Arm | Quantization of `x` in `[0, 1)` | Stored bytes per key | Role |
| --- | --- | --- | --- |
| `f64` | identity | 8 | baseline |
| `f32` | round to nearest binary32; a result of `1.0` becomes the largest binary32 below one | 4 | candidate |
| `u32` | `floor(x * 2^32)`, decoded as `q / 2^32` | 4 | candidate |
| `u16` | `floor(x * 2^16)`, decoded as `q / 2^16` | 2 | aggressive diagnostic |
| `u24` | `floor(x * 2^24)`, decoded as `q / 2^24` | 4 | hypothetical uniform grid, diagnostic only |

Inputs outside `[0, 1)` are clamped into the arm domain and counted. Fixed-point floor biases each key downward by less than one grid step. `f32` rounding is unbiased except at the upper boundary.

## Hypotheses

- **H1 (benefit):** compact 32-bit storage reduces the time of a BRKGA candidate pipeline (parent crossover, expansion into `f64` scratch, decode) enough to matter.
- **H2 (grid):** `u32` produces fewer rank collisions than `u24` and than real `f32` at the same or double the nominal resolution, and `u16` produces frequent collisions on large permutations.

## Samples

- **Instances (digest-verified, #178):** TSP `eil51`, `st70`, `kroA100`, `a280`, `rat783`; QAP `nug20`, `chr12a`, `tai12a`; MDKP `mknapcb1` indices 0, 1, 2; continuous control: shifted Rastrigin with 50 keys.
- **`uniform` source:** 2000 chromosomes per instance from the core generator.
- **`trajectory` source:** every 20th evaluated chromosome of the core BRKGA preset, one thread, 20000 evaluations, seeds 0 to 9 per instance, unchanged `f64` search. These are read-only snapshots; no claim is made about trajectories of a quantized search.

## Diagnostic metrics per (instance, source, arm)

Chromosomes that lose a distinct key value (new tie), phenotype change rate (canonical TSP edge set, QAP assignment, MDKP selection; for Rastrigin the decoded solution is unchanged when the objective differs by at most a relative `1e-6`), objective change rate and largest relative objective difference, exact incremental-swap rate of the core TSP evaluator, neutral single-key move rate at perturbations `0.05` and `0.000001`, largest per-key absolute error, largest relative error of L2 distance and cosine dissimilarity between consecutive chromosomes.

## Kernel harness

- **Kernels:** quantize, expand, copy, crossover (one core RNG draw per gene), rank sort, threshold decode, and two candidate pipelines (crossover with 10% mutants, expansion, then a rank-sort decoder or a five-constraint threshold decoder).
- **Cells:** dimensions 100, 783, 5000 and population sizes 100, 1000.
- **Design:** 15 paired rounds; in each round the arms of a kernel and cell run back to back in a shuffled order with identical work. One-minute load average is recorded for each sample. Timing runs only while the unrelated sealed study on this host is inactive.
- **Statistics:** per cell, the geometric mean of the paired time ratio arm/`f64`, its 95% bootstrap interval and the two-sided sign test.
- **Memory:** resident-set growth after allocating and writing one population per representation and cell, plus the arithmetic key bytes.
- **Instance decode cost:** time per `f64` evaluation on each instance, for comparison with expansion cost.

## Success and failure thresholds

Applied separately to each candidate arm (`f32`, `u32`).

- **R1:** phenotype change rate at most `0.001` in every (instance, source) cell.
- **R2:** exact incremental-swap rate falls by at most `0.001` in every TSP cell.
- **R3:** neutral move rate differs from `f64` by at most `0.001` in every cell at both perturbations.
- **R4:** every boundary fixture stays in `[0, 1)` and behaves as the arm table states.
- **G1 (speed):** in at least one cell, a candidate pipeline ratio is at most `0.90` with the upper bound of its 95% interval below `0.95`.
- **G2 (memory):** key-buffer saving of at least 64 MiB for the two BRKGA population buffers at a paper-set-scale configuration (at most 783 keys and a population of at most 200, the largest preset value).
- **H2 is supported** when, on `uniform` keys, `u32` collision chromosomes are at most one tenth of those of `u24` (or both are zero, which is inconclusive), and `u16` collides in more than half of the chromosomes at 783 keys or more.

**Go to stage 2** for an arm only when R1 to R4 hold and G1 or G2 holds for that arm. A go is limited to the cells that passed. Anything else is **no-go**: retain `f64`. Thresholds are not changed after results are observed; a post-hoc observation is labelled as such.

## Outputs

`diagnostics.csv`, `kernels.csv` (raw samples), `kernel_summary.csv`, `memory.csv`, `decode_cost.csv`, `pipeline_ratios.svg`, `report.tex`, all in this directory, produced by `run_study.py`.

## Post-hoc control (added after the timing results)

The preregistered run passed G1 for `u32` only through crossover, where `u32` took about a third of the `f64` time while the narrower `u16` and the equally wide `f32` did not. That pattern points to the code the compiler emitted for the per-gene parent selection, not to the stored width. This control, written and committed before it ran, repeats the crossover and both pipelines with every arm selecting through `std::hint::select_unpredictable`, with the same cells, rounds and statistics. It writes `control.csv` and `control_summary.csv`.

**Reading:** the speed benefit is attributed to storage only if a `u32` pipeline still meets the G1 numbers in this control. The preregistered verdict in `verdicts.csv` is reported unchanged either way.

## Second post-hoc control (added after the first one)

The first control left the `f64` crossover time where it was, so the hint most likely did not change the emitted selection and the control could not separate code generation from storage width. A second control, committed before it ran, makes every arm select with the same integer bit mask over its stored bits (`*_masked` kernels). Its reading rule replaces the first one: the speed benefit is attributed to storage only if a `u32` pipeline meets the G1 numbers with masked selection. `control.csv` is rerun with both sets.

## Third post-hoc control (added after the second one)

With masked selection `u32` was still about three times faster than `f64` in crossover, while `u16` and `f32` were not. Disassembly of the preregistered kernels shows the cause: the compiler selects the parent with a conditional move for `u32` and with a conditional branch, which mispredicts, for `f64` and `u16`. The second control did not remove that difference, so its reading rule cannot attribute anything. The third control, committed before it ran, selects each gene by indexing a two-element array (`*_indexed` kernels), which needs no branch for any stored type. Its reading rule replaces the second one: the speed benefit is attributed to storage only if a `u32` pipeline meets the G1 numbers with indexed selection.
