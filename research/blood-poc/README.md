# Blood vs Rust Proof of Concept (#370)

This directory is an isolated, offline research experiment evaluating [Blood](https://github.com/anomalyco/blood) (`v0.0.26`) against Rust (`1.90.0`) on representative RKO random-key kernels and a native TSP decoder. It is **not** part of the RKO product, the Cargo workspace, default CI, release archives, or supported product languages. Rust remains the sole implementation language of RKO (`VISION.md`, `#356`).

## Preregistration and Screening Criteria

The protocol is frozen in [`protocol.json`](protocol.json) and was executed without post-hoc workload filtering:

- **H1:** On equivalent random-key vector kernels and native stable-rank TSP decoding/evaluation, Blood delivers at least **15% higher throughput** (`>= 1.15x`) over matched/tuned Rust with a paired 95% bootstrap CI excluding `1.0`, zero semantic failures, and at most `+10%` peak RSS (`<= 1.10x`).
- **Null:** Matched implementations show no material advantage (`< 1.15x` or 95% CI covers `1.0`), results are workload-specific, or gains are reproducible in Rust.
- **H2 (optional agent-tooling probe):** Deferred; not run because H1 did not pass screening and Blood `v0.0.26` showed no kernel/decoder throughput advantage over Rust.
- **Numeric tolerances:** Cosine similarity absolute error `<= 1e-12` against analytical oracle; TSP permutation and closed tour length exact match across all arms and independent coordinate recomputation.
- **Measurement design:** Paired interleaved rounds (`15` rounds x `4` arms, order reversed on odd rounds, `2` warmup runs per arm) on the same host inside one offline container, matching `benchmarks/measurement/paired.py` (geometric mean of paired ratios, 5,000-sample bootstrap 95% CI, exact two-sided sign test, `/usr/bin/time -v` peak RSS, `/proc/loadavg` and `/proc/stat`).

## Pinned Environment and Toolchains

| Item | Value |
| --- | --- |
| RKO `main` base commit | `3e4a4822e66a98a074b76e7f0f37c24d33a02d0d` |
| Reference implementations | `engines/rust/rko-core/src/pool.rs` (`cosine`), `examples/native-tsp/src/{decoder,objective,verify}.rs` |
| Container base | `rust:1.90-slim-bookworm` |
| Rust toolchain | `rustc 1.90.0 (1159e78c4 2025-09-14)`, `cargo 1.90.0 (840b83a10 2025-07-30)` |
| Blood release | `blood 0.0.26 (#9278c48e, store vintage #33f2e756)` |
| Blood archive & SHA-256 | `blood-0.0.26-linux-x86_64.tar.gz` (`48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6`) |
| C/LLVM backend | `Debian clang version 16.0.6 (15~deb12u1)` |
| Host OS / CPU | `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.36`, 12th Gen Intel Core i7-1255U (6 logical CPUs) |
| Matched flags | `target-cpu=x86-64-v3`, `opt-level=3` / `--opt 3`, `lto=fat` / `--lto full`, single-threaded |

**Fairness controls:** Blood defaults to `BLOOD_CPU=x86-64-v3` (AVX2) and keeps integer overflow checks enabled in release builds. To remove both confounders, all Rust arms were compiled with `-C target-cpu=x86-64-v3`, and `rust_checked` additionally enabled `-C overflow-checks=yes`.

## Arms

1. `rust_baseline`: Exact RKO `pool.rs::cosine` and `native-tsp` indirect index `sort_unstable_by` + `length`, `opt-level=3`, `lto="fat"`, `codegen-units=1`, `target-cpu=x86-64-v3`.
2. `rust_checked`: Identical to `rust_baseline` with `-C overflow-checks=yes` to match Blood's default release integer overflow traps.
3. `blood_matched`: Semantics-, layout-, and algorithm-matched Blood implementation (`--release --opt 3 --lto full`, `BLOOD_CPU=x86-64-v3`).
4. `rust_tuned`: Same per-evaluation work and identical outputs as `rust_baseline`, using 4-way unrolled cosine accumulation and a reusable packed `(f64, u32)` scratch buffer for TSP sorting to avoid indirect `keys[idx]` cache misses.

## One-Command Reproduction

From the repository root:

```bash
docker build -t rko-blood-poc:v0.0.26 -f research/blood-poc/Containerfile research/blood-poc
python3 research/blood-poc/generate_fixtures.py --out-dir /tmp/rko-blood-poc-fixtures
docker run --rm --network none \
  -v "$PWD/research/blood-poc:/src:ro" \
  -v "/tmp/rko-blood-poc-fixtures:/fixtures:ro" \
  -v "$PWD/research/blood-poc/measurements:/out" \
  rko-blood-poc:v0.0.26 \
  python3 /src/run_poc.py --src-dir /src --fixtures-dir /fixtures --out-dir /out
```

The benchmark container runs with `--network none` and mounts only `/src` (read-only), `/fixtures` (read-only), and `/out`. No host credentials or user data are exposed.

## Verification and Parity Results

All verification checks passed across all four arms before timing began:

- **Unit tests:** `cargo test --release` and `blood test --release` passed.
- **Cosine edge cases (11 pairs):** zero vectors, constant vectors, antiparallel, orthogonal, `1e200` overflow, `NaN`, `Inf`, `1e-200` subnormal, and analytical `8/13` — max absolute error `2.22e-16` across all 4 arms.
- **TSP decoding & objective (5 instances x 256 key sets):** `tiny` (8 cities, opt 198), `grid36` (36 cities, opt 360), `berlin52` (52 cities, opt 7542), `kroA100` (100 cities, opt 21282), and `a280` (280 cities, opt 2579). Every tour passed independent permutation uniqueness and coordinate-based `EUC_2D` length recomputation, deterministic tie-breaking on equal-key vectors, and exact cross-arm `TOTAL` checksum equality.
- **Hot-path allocations & equal work:** `heap_allocs = 0` on every timed round (verified via `std.perf.heap_allocs()` in Blood and reusable buffers in Rust) and `equal_work = true` on all 14 workloads.

## Build and Binary Footprint

| Metric | `rust_baseline` | `rust_checked` | `blood_matched` |
| --- | ---: | ---: | ---: |
| Clean release build (s) | 11.565 | 10.574 | 17.002 |
| Typecheck (`blood check`, s) | — | — | 0.407 |
| Stripped/release binary size (bytes) | 464,176 | 464,472 | 193,760 |

## Paired Timing Results (15 Interleaved Rounds per Workload)

Throughput ratios are `blood_matched / reference` (`> 1.0` means Blood is faster). Full raw data and per-round records are committed in [`measurements/raw_measurements.json`](measurements/raw_measurements.json) and [`measurements/summary.json`](measurements/summary.json).

### 1. Random-Key Cosine Similarity Kernel (`cosine_batch`)

| Workload | `rust_baseline` med (Mops/s) | `blood_matched` med (Mops/s) | Blood / Rust Base [95% CI] | Sign p | Blood / Rust Checked [95% CI] | Blood / Rust Tuned [95% CI] | RSS Ratio (B/R) | Load1 med |
| --- | ---: | ---: | --- | ---: | --- | --- | ---: | ---: |
| `dim52_pool32` | 15.50 | 11.35 | **0.802x** [0.726, 0.897] | 0.0074 | **0.778x** [0.726, 0.833] | **0.811x** [0.748, 0.881] | 0.854x | 8.69 |
| `dim100_pool64` | 7.94 | 6.53 | **0.822x** [0.732, 0.930] | 0.0352 | **0.790x** [0.716, 0.864] | **0.887x** [0.790, 1.001] | 0.881x | 8.58 |
| `dim280_pool64` | 3.10 | 2.44 | **0.758x** [0.695, 0.824] | 0.0010 | **0.786x** [0.729, 0.842] | **0.794x** [0.716, 0.881] | 0.922x | 8.70 |
| `dim500_pool64` | 1.59 | 1.38 | **0.822x** [0.726, 0.923] | 0.3018 | **0.833x** [0.772, 0.900] | **0.792x** [0.702, 0.895] | 0.940x | 8.60 |

### 2. Native Stable-Rank TSP Decoder (`tsp_decode` and `tsp_eval`)

| Workload | `rust_baseline` med (kops/s) | `blood_matched` med (kops/s) | `rust_tuned` med (kops/s) | Blood / Rust Base [95% CI] | Blood / Rust Checked [95% CI] | Blood / Rust Tuned [95% CI] | Tuned / Base Rust [95% CI] | RSS Ratio (B/R) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| `tsp_decode:tiny` | 12,298 | 6,812 | 10,455 | **0.602x** [0.490, 0.753] | **0.578x** [0.496, 0.668] | **0.633x** [0.545, 0.734] | 0.951x [0.806, 1.126] | 0.876x |
| `tsp_eval:tiny` | 12,488 | 5,377 | 8,865 | **0.493x** [0.413, 0.591] | **0.580x** [0.501, 0.686] | **0.589x** [0.527, 0.663] | 0.836x [0.715, 0.986] | 0.883x |
| `tsp_decode:grid36` | 685.6 | 583.3 | 821.0 | **0.894x** [0.841, 0.956] | **0.969x** [0.903, 1.052] | **0.711x** [0.663, 0.757] | **1.258x** [1.165, 1.369] | 0.824x |
| `tsp_eval:grid36` | 646.7 | 605.1 | 773.7 | **0.927x** [0.824, 1.020] | **0.915x** [0.828, 1.002] | **0.728x** [0.671, 0.783] | **1.272x** [1.159, 1.382] | 0.792x |
| `tsp_decode:berlin52` | 410.3 | 407.1 | 528.2 | **0.991x** [0.924, 1.065] | **0.900x** [0.859, 0.944] | **0.749x** [0.705, 0.793] | **1.324x** [1.241, 1.412] | 0.866x |
| `tsp_eval:berlin52` | 403.9 | 386.4 | 537.7 | **0.980x** [0.916, 1.062] | **0.973x** [0.914, 1.034] | **0.714x** [0.668, 0.760] | **1.374x** [1.271, 1.504] | 0.866x |
| `tsp_decode:kroA100` | 193.8 | 202.2 | 255.3 | **1.053x** [0.998, 1.114] | **1.064x** [0.993, 1.142] | **0.790x** [0.738, 0.850] | **1.334x** [1.211, 1.466] | 0.913x |
| `tsp_eval:kroA100` | 178.6 | 180.1 | 219.9 | **1.011x** [0.952, 1.076] | **0.996x** [0.948, 1.043] | **0.754x** [0.720, 0.789] | **1.341x** [1.254, 1.435] | 0.903x |
| `tsp_decode:a280` | 71.6 | 67.5 | 103.4 | **0.978x** [0.917, 1.043] | **0.942x** [0.895, 0.994] | **0.689x** [0.651, 0.731] | **1.420x** [1.313, 1.535] | 0.949x |
| `tsp_eval:a280` | 65.0 | 59.8 | 83.8 | **0.923x** [0.860, 0.988] | **0.961x** [0.902, 1.022] | **0.725x** [0.680, 0.771] | **1.273x** [1.182, 1.374] | 0.934x |

## Analysis and Attribution

1. **Random-key cosine kernel:** Blood `v0.0.26` was consistently **18%–24% slower** than Rust across all 4 dimensions (`0.758x–0.822x` vs `rust_baseline`, `0.778x–0.833x` vs `rust_checked`), with 95% CIs strictly below `1.0`. Enabling `-C overflow-checks=yes` in Rust had negligible effect on floating-point cosine throughput, indicating the gap is compiler/codegen/bounds-check efficiency rather than integer overflow checking.
2. **TSP decoder & objective:** Against `rust_baseline` (indirect index sort), Blood was much slower on `tiny` (`0.493x–0.602x`) and statistically near parity on `grid36`–`a280` (`0.894x–1.053x`, with all CIs either below `1.0` or covering `1.0`). Against `rust_tuned` (reusable packed `(f64, u32)` sort), Blood was consistently **21%–41% slower** (`0.589x–0.790x`, 0–1 wins out of 15 pairs across every single TSP workload).
3. **Transferable optimization within Rust:** Replacing indirect `keys[idx]` comparisons in TSP decoding with a reusable packed `(f64, u32)` scratch buffer delivered a **+26% to +42%** throughput gain in Rust on `grid36` through `a280` (`1.258x–1.420x`, 95% CIs strictly above `1.15x`, zero RSS increase, exact bit-for-bit output parity), while slightly regressing on `tiny` (8 cities) due to copy overhead.
4. **Memory footprint:** Blood used **6%–21% less peak RSS** (`1.6–3.3 MB` vs Rust's `1.8–3.6 MB`) and produced a smaller binary (`194 KB` vs `464 KB`), satisfying the RSS criterion.

## Limitations and Falsification Conditions

- **Shared WSL2 host load:** Median 1-minute load during timing was `8.57–10.48`. Paired interleaved execution cancels slow load drift and kept CIs tight enough to separate every main effect, but absolute wall-clock rates are host-specific.
- **Compiler maturity & scope:** Blood `v0.0.26` is pre-alpha; we did not test Blood's explicit `std.simd` intrinsics, `@overflow(wrap)`, or PGO (`--pgo`), nor did we test Rust's explicit SIMD or PGO. Both arms used standard idiomatic scalar loops with `-O3` / full LTO / `x86-64-v3`.
- **What would falsify this decision:** A future mature Blood release achieving `>= 1.15x` paired throughput (95% CI excluding `1.0`) over a tuned Rust implementation on representative RKO kernels and decoders under matched CPU/optimization settings, with zero semantic failures, acceptable memory use, and production toolchain stability.

## Decision

**Retain Rust only.**

Blood `v0.0.26` passed all correctness, parity, zero-allocation, and memory-footprint checks, but met the predeclared `>= 1.15x` throughput screening criterion on **0 of 14 workloads** (and trailed `rust_tuned` by 11%–41% across all 14 workloads). No deeper Blood study or migration is warranted. The only actionable performance finding from this PoC is a **transferable Rust-only optimization** (reusable packed `(f64, u32)` scratch sorting for permutation decoders on `n >= 32`), which can be evaluated separately within Rust if desired.
