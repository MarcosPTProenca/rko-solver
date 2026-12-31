# Preregistered Protocol: Integrated RKO v3-Capable Portfolio Qualification (#268)

## Scope and motivation

Individual opt-in RKO 3.0 mechanisms have been implemented in `rko-core` and evaluated in isolation:
- `#274` qualified elite pool replacement policies (`current` vs `rank` and `rank_cosine` at pool capacities `10` and `20`), finding both **Inconclusive** (with `rank_cosine` leaning negative on TSP at capacity `20`).
- `#267` qualified `ParameterProfile::V3` (v3 offline defaults and `ActionSpace::Adjacent` online grids), finding both adaptive and fixed-offline `V3` **Inconclusive** (leaning negative on fixed-eval TSP).
- `#230` qualified the pinned original RKO C++ 3.0 reference (`benchmarks/references/upstream-v3-230/`), showing that `rko_main` is **Inconclusive** vs `upstream_v3_repo_decoder` when decoders are matched, while shipped `upstream_v3` differs substantially on TSP because of its cheapest-insertion decoder (and ships no MDKP or QAP decoder).

Issue `#268` qualifies the **integrated v3-capable portfolio** in native Rust (`rko-core` via `rko-paper-set`) against:
1. the frozen `main` default adaptive portfolio (`baseline_default`),
2. strong fixed-offline and single-algorithm baselines (`fixed_default`, `single_brkga`),
3. four **leave-one-component-out (LOCO)** ablations of the integrated v3 portfolio,
4. multi-core (`threads = 4`) equal-wall scaling of `baseline_default` vs `v3_integrated`, and
5. the pinned `#230` original RKO C++ 3.0 reference (`benchmarks/references/upstream-v3-230/summary.json`, SHA-256 archive provenance `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`).

No `rko-core` runtime defaults are changed by this study.

## Hypotheses

- **H1 (Integrated v3 vs Default baseline):** Combining the opt-in v3 portfolio settings (`ParameterProfile::V3`, `pool_size = 20`, `pool_replacement = rank_cosine`, `ipr_strategy = online`) improves solution quality over the frozen `main` default portfolio (`ParameterProfile::Default`, `pool_size = 10`, `pool_replacement = current`, `ipr_strategy = legacy`) across TSP, MDKP, and QAP at equal evaluation budgets and equal wall time (1 and 4 threads) without material regression in any family.
- **H2 (Component attribution via LOCO):** Removing any single integrated v3 component (`v3_profile`, `rank_cosine`, `pool_size = 20`, or `ipr_strategy = online`) changes solution quality relative to `v3_integrated`, isolating whether any gain or regression is driven by a specific component or interaction.
- **H3 (Portfolio vs strong fixed/single baselines):** Both `baseline_default` and `v3_integrated` remain competitive with fixed-offline `fixed_default` and single-algorithm `single_brkga` at equal evaluation budgets and equal wall time.

## Arms and contrasts

All portfolio arms run the 10-algorithm `DEFAULT_PORTFOLIO`; `single_brkga` runs a single adaptive `BRKGA` search with the full evaluation budget (`10_000` evaluations) or full wall-time limit.

| Arm | Profile | Adaptation | Pool size | Replacement | IPR strategy | Threads |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline_default` | `default` | `adaptive` | `10` | `current` | `legacy` | `1` / `4` |
| `v3_integrated` | `v3` | `adaptive` | `20` | `rank_cosine` | `online` | `1` / `4` |
| `loco_no_v3_profile` | `default` | `adaptive` | `20` | `rank_cosine` | `online` | `1` |
| `loco_no_rank_cosine` | `v3` | `adaptive` | `20` | `current` | `online` | `1` |
| `loco_no_pool20` | `v3` | `adaptive` | `10` | `rank_cosine` | `online` | `1` |
| `loco_no_online_ipr` | `v3` | `adaptive` | `20` | `rank_cosine` | `legacy` | `1` |
| `fixed_default` | `default` | `fixed` | `10` | `current` | `legacy` | `1` |
| `single_brkga` | `default` | `adaptive` | `10` | `current` | `legacy` | `1` |

Contrasts (arm A vs arm B, positive relative gain favors B):
1. `integrated_vs_default`: `baseline_default` (A) vs `v3_integrated` (B) — evaluated in `fixed_eval` (1 thread), `equal_wall_1t` (1 thread), and `equal_wall_4t` (4 threads).
2. `loco_no_v3_profile`: `v3_integrated` (A) vs `loco_no_v3_profile` (B) — `fixed_eval` and `equal_wall_1t`.
3. `loco_no_rank_cosine`: `v3_integrated` (A) vs `loco_no_rank_cosine` (B) — `fixed_eval` and `equal_wall_1t`.
4. `loco_no_pool20`: `v3_integrated` (A) vs `loco_no_pool20` (B) — `fixed_eval` and `equal_wall_1t`.
5. `loco_no_online_ipr`: `v3_integrated` (A) vs `loco_no_online_ipr` (B) — `fixed_eval` and `equal_wall_1t`.
6. `v3_vs_fixed_default`: `fixed_default` (A) vs `v3_integrated` (B) — `fixed_eval` and `equal_wall_1t`.
7. `v3_vs_single_brkga`: `single_brkga` (A) vs `v3_integrated` (B) — `fixed_eval` and `equal_wall_1t`.

## Benchmark set and instances (#178)

Nine digest-verified instances from `benchmarks/paper_set/catalog.py`:
- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; converted to minimization cost `-profit`):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent must pass independent verification in `rko-paper-set` (`verified == true`).

## Budget regimes (assessed separately)

1. **`fixed_eval` (equal evaluation budget, 1 thread):** `total_evaluations = 10_000` (1,000 per algorithm for 10-algorithm portfolios; 10,000 for `single_brkga`), `time_limit = 3600.0`.
2. **`equal_wall_1t` (equal wall time, 1 thread):** `time_limit = 0.08` s, `max_evaluations = None`.
3. **`equal_wall_4t` (equal wall time, 4 threads):** `time_limit = 0.08` s, `max_evaluations = None`, `threads = 4` (for `integrated_vs_default`).

## Seeds, pairing, resources and load recording (#176)

- **Paired seeds:** 10 seeds per instance `[0..9]`.
- **Interleaving:** Balanced randomized AB/BA order seeded deterministically per block (`26800 + block_index * 100 + inst_offset`).
- **Resource and load monitoring:** Wall time, child CPU-seconds (user + system), evaluation counts, and `/proc/stat` host busy fraction + 1-minute load average recorded per run. Pairs with busy fraction `> 0.85` are flagged and never dropped silently.

## Statistical analysis and decision criteria (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors arm B), summarized per `(regime, contrast, family)` with median, mean, 95% bootstrap CI (5,000 resamples, RNG seed `268`), and exact two-sided sign-test p-value.
- **Practical margins:** superiority `+0.005` (+0.5%), material regression `-0.005` (-0.5%).
- **Supported (for `integrated_vs_default`):** Lower 95% CI `> +0.005` with sign-test `p < 0.05` in at least one family and no family with upper 95% CI `< -0.005` in any regime (`fixed_eval`, `equal_wall_1t`, `equal_wall_4t`).
- **Not supported:** Any family with upper 95% CI `< -0.005` (material regression) in `integrated_vs_default`.
- **Inconclusive:** Neither criterion met. Existing `main` defaults remain unchanged; all v3 components remain opt-in.

## Pinned RKO C++ 3.0 reference and limitations (#230/#275)

The owner-supplied `RKO_cpp_v3.0.zip` archive is not locally present in this workspace; therefore, the report synthesizes the frozen, digest-verified `#230` reference study (`benchmarks/references/upstream-v3-230/summary.json`, 4 workers, `berlin52`, `kroA100`, `kp50`, `kplib-s041`) alongside the native Rust integrated portfolio campaign. Decoder-equivalence limitations (upstream cheapest-insertion TSP vs repository sorted-keys TSP; absence of MDKP and QAP decoders in upstream C++ 3.0) and host-load conditions are reported explicitly.
