# Preregistered Protocol: Random-Key Decoder Landscape and Phenotype Redundancy (#190)

## Scope and motivation

Issue #190 is the VG-RKO Phase 0 diagnostic gate (prerequisite for #269, #270, #271, and #272; absorbing deferred #111/#112 initialization and shaking diagnostics). It measures whether read-only metrics on random keys retrieve nearby decoded phenotypes or nearest-better candidates better than raw cosine dissimilarity and uniform random ranking, and quantifies decoder-induced neutrality and initialization phenotype coverage across TSP, MDKP, QAP, and a continuous control.

**Zero runtime changes:** no production code in `engines/rust/rko-core` is modified.

## Hypotheses and falsification

- **H1 (metric retrieval lift):** For at least one declared decoder/representation family, a read-only key-space metric (`norm_l2`, `manhattan`, `kendall_rank`, or `threshold_hamming`) achieves Spearman rank correlation `>= 0.50` with the exact decoded phenotype distance oracle and top-5 neighbor overlap `>= +0.20` above both uniform random retrieval and raw cosine dissimilarity, with query overhead `< 50 us`.
- **H2 (neutrality and initialization coverage):** Small continuous perturbations (`delta = 0.05`) produce materially higher neutral-move rates (identical decoded phenotype) on combinatorial decoders than larger perturbations (`delta = 0.20`), and stratified (Latin Hypercube) or opposition starts do not uniformly dominate uniform random starts on phenotype coverage across all families.
- **Falsification / no-go:** When distances concentrate (IQR/median `< 0.10`), Spearman correlation with phenotype distance is `< 0.30`, top-5 overlap lift over random is `< 0.10`, or degenerate/counterexample failures dominate, the metric is marked **NO-GO** for that representation contract and #269/#270 must fall back to random/current policies.

## Benchmark set and families (#178 + continuous control)

- **TSP (sort-order tour decoder; exact cyclic edge-set Jaccard phenotype oracle):** `eil51`, `berlin52`, `st70`.
- **MDKP (threshold + greedy feasibility-repair decoder; exact feasible-selection Jaccard phenotype oracle):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (sort-order assignment decoder; exact assignment Hamming phenotype oracle):** `nug12`, `had12`, `chr12a`.
- **Continuous control (direct identity decoder on `Sphere`/`Rastrigin` at `d = 20, 50`; exact normalized L2 oracle):** `sphere20`, `rastrigin50`.

## Sampling, seeds and numeric counterexamples

- **Seeds:** 10 paired seeds `[0..9]` per instance.
- **Per-seed sample:** 64 reference candidates (32 uniform + 32 perturbed from a local baseline) and 16 query candidates; exact `k = 5` nearest-neighbor overlap and nearest-better phenotypic distance ratio against random; plus 64-sample initialization coverage comparison (`uniform` vs `lhs` vs `opposition`).
- **Mandatory numeric counterexamples (unit-tested):**
  1. `(0.2, 0.4, 0.3)` vs `(0.4, 0.8, 0.6)`: raw cosine = 1.0 (dissimilarity 0.0), threshold-0.5 signatures `(0,0,0)` vs `(0,1,1)` (Hamming 2/3, Jaccard 1.0).
  2. `(0.1, 0.2, 0.3)` vs `(0.7, 0.8, 0.9)`: normalized L2 = 0.6, identical sort permutation `(0,1,2)` (Kendall 0.0).
  3. Degenerate cases: tied keys, zero-norm vectors, constant vectors, `n = 1`, equal objective with distinct phenotypes, symmetric TSP reverse/rotation equivalence, repaired MDKP feasibility.

## Outputs and decision matrix

- `benchmarks/landscape/summary.csv`: per-family, per-metric retrieval, correlation, concentration, nearest-better, neutrality, and runtime metrics.
- `benchmarks/landscape/decision_matrix.csv`: versioned `{representation_contract, metric_or_no_go, allowed_use, failure_mode, cost_us, evidence_ref}` for #269–#272.
- `benchmarks/landscape/metric_comparison.svg`: visual comparison of Spearman correlation and top-5 recall by family and metric.
- `benchmarks/landscape/report.tex`: standalone LaTeX report with tables, counterexamples, negative results, and go/no-go verdicts.
