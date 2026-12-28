# Pinned C++ v2.0 reference

This directory is a research asset. It is not part of the RKO product, the Cargo workspace,
any release archive or continuous integration.

- `vendor/rko_cpp_v2/` holds the unchanged RKO C++ v2.0 algorithm headers (MIT). The revision
  and attribution are recorded in [NOTICE](../../NOTICE).
- `cpp/`, `src/` and `build.rs` adapt those headers to the `rko_core` problem contract so both
  can run the same built-in benchmark problems.

## Reproduce

The stored comparisons in `benchmarks/` were measured with the mixed-language repository. Run
them at revision `284653b`.

To build the adapter against the current core you need a C++17 compiler:

```bash
cargo build --release --manifest-path research/cpp-reference/Cargo.toml --bin rko_bench_cpp
```

Nothing keeps this build in step with the core after this revision.
