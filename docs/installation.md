# Installation

[Documentation index](index.md) · [Native command line](native-cli.md)

`rko` 0.1.0 is a GitHub [pre-release](https://github.com/MarcosPTProenca/rko-solver/releases/tag/rko-v0.1.0) for Linux x86_64. Nothing is published to a package
registry. Download the archive and its `.sha256` file and run `sha256sum -c`, or install from a
checkout.

## Requirements

- Rust 1.90 or newer with Cargo, and a C linker.
- Linux x86_64 is the tested platform for the release archive. The workspace is also built and
  tested on Windows in continuous integration.
- No Python and no C++ compiler.

## From a checkout

```bash
git clone https://github.com/MarcosPTProenca/rko-solver
cd rko-solver
cargo install --locked --path engines/rust/rko-cli
rko --help
```

## Standalone archive

`tools/native_release.sh OUTPUT_DIRECTORY` builds `rko`, `rko-knapsack` and `rko-tsp` with
their licenses. See [build the archive](native-cli.md#build-the-archive).

## As a library

`rko-core` is not on crates.io. Depend on a pinned revision:

```toml
[dependencies]
rko-core = { git = "https://github.com/MarcosPTProenca/rko-solver", rev = "FULL_COMMIT_ID" }
```

## The earlier Python package

The prereleases `0.3.0a2` to `0.3.0a4` remain on
[PyPI](https://pypi.org/project/rko-solver/) and are no longer developed. See the
[migration guide](migration.md).
