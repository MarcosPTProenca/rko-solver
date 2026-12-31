# Sealed confirmation of evolved decoders (#179)

Result of the [native protocol](../../docs/confirmation-study.md#native-protocol-registered-2026-12-29),
registered before any sealed data existed. 3200 of 3200 cells completed on 2026-12-31.

## Outcome

| Family | Result |
| --- | --- |
| TSP | Success against the seed decoder and against random edits |
| Knapsack | Not successful: inconclusive against both controls |

[`table.md`](table.md) has the comparisons. Differences are evolved minus control per instance,
with 10 solver seeds averaged; a negative value favors the evolved decoder.

![Paired differences](differences.svg)

## What the result does and does not show

- **TSP is a heuristic, not better search.** The evolved decoder is nearest neighbour followed by
  two passes of 2-opt. Random keys only pick the start city and break ties.
- **TSP has one effective control.** Random edits never advanced, so that arm is the seed decoder.
- **Equal evaluations, unequal time.** Mean seconds per cell were 6.4 (evolved) and 2.9 (seed) at
  100 cities, and 35.4 and 3.8 at 200. No equal-wall-time regime was registered.
- **Knapsack could not succeed against the seed.** Its campaign never advanced, so the evolved
  decoder is byte for byte the seed decoder. The 30 s campaign limit per run probably contributed.
- **First proposals say nothing.** The Knapsack one removes an already removed item in its swap
  loop, miscounts the weight and fails 399 of 400 cells. The TSP one only rotates the tour, so its
  400 objectives equal the seed's. Both comparisons are descriptive.
- TSP references come from multistart 2-opt and Or-opt, not from proven optima.
- There is no convergence plot: solver documents carry no history.
- No result changes a default.

## Deviations and provenance

| Item | What happened |
| --- | --- |
| Campaign limits | The first campaigns could not hold 10 proposals and were discarded before the freeze. They were restarted with 4 panel cells, 30 s per run and 120 s per compilation. |
| Run time ceiling | The registered 12 hours were too low. The first run was stopped after 54 cells and left unused; the ceiling was raised to 30 hours. The owner approved this after some individual results and failure counts had been seen, before any arm comparison was computed. |
| Controller | Core revision `4a2695b` plus the one-line ceiling change in `rko-evolve`; `rko-core` is unchanged. |
| Cohorts | The same secret seed reproduced identical instances for the second run. The owner drew it after the decoders were frozen. |
| Decoder review | The coding agent approved every proposal on the owner's behalf, which is less independent than an owner review. |
| Model | `gpt-6-luna` through Codex CLI 0.167.1, with tools disabled and instance contents removed from requests. Temperature unknown. Model and token use are declared by the submitter and not verified. |
| Load | Other work ran on the host. Load average: median 1.7, 95th percentile 9.8, maximum 16.4. No cell was excluded, interrupted or timed out. |

The amendments were recorded on [#179](https://github.com/MarcosPTProenca/rko-solver/issues/179).
Total charged time was 13.3 hours.

## Files

| File | Content |
| --- | --- |
| `cells.csv` | Every cell: loss, objective, evaluations, seconds, load and binary hash |
| `comparisons.csv`, `analysis.json`, `section.tex` | Output of `rko-evolve study-report` |
| `report.py`, `table.md` | Independent recalculation of every comparison except the bootstrap interval |
| `manifest.json` | Frozen study description |
| `decoders/` | The frozen decoder sources, named by SHA-256 |

Recheck with `python3 -I benchmarks/confirmation_study/report.py`.
