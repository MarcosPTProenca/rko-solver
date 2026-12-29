# Preregistered Protocol: RKO v3 Parameter Profile Benchmark (#267)

## Scope and motivation

Distributed RKO 3.0 offline defaults and online Q-learning grids (`ParametersOffline.txt`, `ParametersOnline.txt`, adjacent state-grid transitions) differ from the repository's current defaults in `rko_core::presets`. Copying v3 parameters globally would confound algorithm and parameter effects.

Issue #267 introduces an explicit, versioned, opt-in `ParameterProfile::V3` in `rko_core::presets` (preserving `ParameterProfile::Default` and all golden runs bit-for-bit) and benchmarks `Default` versus `V3` on the exact same 10-algorithm portfolio (`DEFAULT_PORTFOLIO`) before any default promotion is considered.

Reference provenance: owner-supplied MIT-licensed `RKO_cpp_v3.0.zip` (SHA-256 `878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96`), `Program/config/ParametersOffline.txt`, `Program/config/ParametersOnline.txt`.

## Hypotheses

- **H1 (adaptive `v3` vs adaptive `default`):** Running `DEFAULT_PORTFOLIO` with `ParameterProfile::V3` (v3 offline defaults, v3 online grids, and `ActionSpace::Adjacent`) improves solution quality relative to `ParameterProfile::Default` (`ActionSpace::Unrestricted`) at equal evaluation budgets and equal wall time without material regression in any family.
- **H2 (fixed offline `v3` vs fixed offline `default`):** Running `DEFAULT_PORTFOLIO` in fixed offline mode (`adaptive = false`) with `ParameterProfile::V3` improves solution quality relative to `ParameterProfile::Default` at equal evaluation budgets and equal wall time.

## Supported methods and unit/mapping documentation

- Supported by `ParameterProfile::V3`: `SA`, `ILS`, `VNS`, `LNS`, `BRKGA`, `BRKGA_CS`, `PSO`, `GA`, `GRASP`, `IPR`, `DE`, `EILS`, `TS`, `EDA`, `ACOR`, `AILS2`, `ALNS`.
- Explicitly rejected by `ParameterProfile::V3`: `MultiStart` (no v3 parameter table; callers receive an explicit error rather than silent fallback).
- Population-based methods (`BRKGA`, `BRKGA_CS`, `GA`, `PSO`) use larger v3 offline populations (`100` for BRKGA/BRKGA_CS/GA, `50` for PSO) and v3 online grids with `ActionSpace::Adjacent` (one-step sorted axis transitions).

## Benchmark set and instances (#178)

Nine digest-verified instances from `benchmarks/paper_set/catalog.py`:

- **TSP (TSPLIB `EUC_2D`, minimize tour length):** `eil51`, `berlin52`, `st70`.
- **MDKP (OR-Library `mknap1`, maximize profit; converted to minimization cost `-profit`):** `mknap1:0`, `mknap1:1`, `mknap1:2`.
- **QAP (QAPLIB, minimize quadratic assignment cost):** `nug12`, `had12`, `chr12a`.

Every reported incumbent is checked by the independent verifier in `rko-paper-set` (`verified == true`).

## Contrasts and two budget regimes (assessed separately)

All arms use the unchanged 10-algorithm `DEFAULT_PORTFOLIO` with `threads = 1` and default `Config` settings (`pool_size = 10`, `pool_replacement = Current`). Only the parameter profile varies:

1. `default_adaptive` (A) vs `v3_adaptive` (B)
2. `default_offline` (A) vs `v3_offline` (B)

Regimes:
1. **Equal evaluation budget (fixed work):** `total_evaluations = 10_000` (1,000 per algorithm), `time_limit = 3600.0`.
2. **Equal wall time:** `time_limit = 0.08` seconds per run, `max_evaluations = None`.

## Seeds, pairing and load recording (#176)

- **Paired seeds:** 10 seeds per instance `[0..9]`.
- **Interleaving:** Balanced randomized AB/BA order seeded deterministically per block (`26700 + block_index * 100 + inst_offset`).
- **Load monitoring:** One-minute load average and `/proc/stat` busy fraction recorded per run; pairs with busy fraction `> 0.85` are flagged and never dropped silently.

## Statistical analysis and decision criteria (#177, #115)

- **Primary outcome:** Paired relative objective improvement `(cost_A - cost_B) / max(|cost_A|, 1e-12)` (positive favors `V3`), summarized per `(regime, mode, family)` with median, mean, 95% bootstrap CI (5,000 resamples, RNG seed 267), and exact two-sided sign-test p-value.
- **Practical margins:** superiority `+0.005` (+0.5%), material regression `-0.005` (-0.5%).
- **Supported:** Lower 95% CI `> +0.005` with sign-test `p < 0.05` in at least one family and no family with upper 95% CI `< -0.005` in either regime.
- **Not supported:** Any family with upper 95% CI `< -0.005` (material regression).
- **Inconclusive:** Neither criterion met. Existing `Default` profile remains the default; `V3` remains opt-in.
