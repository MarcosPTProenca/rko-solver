# Native command line

[Documentation index](index.md) · [Migration guide](migration.md)

New problem projects start here: a Rust problem package statically linked to `rko-core`,
run from the command line. Using a compiled executable needs no Python. This is the primary Rust-only product interface. Legacy Python/C++ product paths remain temporarily available during the versioned retirement tracked in [#356](https://github.com/MarcosPTProenca/rko-solver/issues/356); their current behavior has not been removed by this documentation change.

This path is experimental and unpublished. No package registry or GitHub release carries it:
build the archive from a checkout, or take the `rko-native-linux` artifact of a continuous
integration run on `main`. An artifact of a pull request names a temporary merge commit.

## What the archive holds

| Path | Content |
| --- | --- |
| `bin/rko` | `rko new`, which writes a problem package |
| `bin/rko-knapsack`, `bin/rko-tsp` | The two verified example problems, already compiled |
| `instances/` | Instances for those two executables |
| `VERSION` | CLI version, source revision, core version, target and toolchain |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.txt`, `licenses/rust/` | Source, crate and Rust library notices |

`rko-evolve` is not included: the experimental
[decoder evolution](self-evolve.md) needs a runtime image built from a checkout.

## Build the archive

From a clean checkout, with Git and Docker on Linux:

```bash
tools/native_release.sh release
```

The script builds the committed `HEAD` in a Rust image pinned by digest, from the committed
lock files, and writes `rko-VERSION-TARGET.tar.gz` with its `.sha256` file. Python is not
used. Two runs over the same commit, image and locked crates are expected to give the same
bytes; compare the checksums rather than assume it.

## Install and solve

```bash
sha256sum -c rko-*.tar.gz.sha256
tar -xzf rko-*.tar.gz
cd rko-*/
bin/rko-knapsack solve --instance instances/knapsack/tiny.json --seed 7 --max-evaluations 2000 --threads 1 > solution.json
bin/rko-knapsack verify --instance instances/knapsack/tiny.json --solution solution.json
```

A checksum detects a damaged download. It is not a signature and does not prove who built
the archive.

`solve` prints one versioned JSON document and `verify` replays its claim against the
instance. Usage errors exit 2, other failures exit 1. The `--help` of each executable lists
every flag; an unknown command or flag is an error, never ignored.

## Supported platforms

| Platform | State |
| --- | --- |
| Linux x86_64, glibc 2.34 or newer | Built and tested |
| Linux aarch64 | The script builds for the host; not tested, so not supported yet |
| Linux with musl (for example Alpine) | Not supported |
| Windows, macOS | No native archive; native checkout build not qualified here. Legacy published Python versions are documented for transition in [installation](installation.md) |

## Custom decoders need Rust

The compiled executables solve only their own problem. A new reader, decoder, objective or
verifier is Rust code that you compile, so authoring needs Rust 1.90 or newer with Cargo, a C
linker, and network access for the first build (crates and, with `--core-rev`, this
repository). Pin the core to the revision of your archive:

```bash
revision=$(sed -n 's/^revision=//p' VERSION)
bin/rko new ../my-knapsack --family knapsack --core-rev "$revision"
cd ../my-knapsack
cargo build --release --locked
target/release/my-knapsack solve --instance instances/tiny.json
```

`--core-rev` needs a commit that the public repository holds. For an archive built from a
local, unpushed commit use `--core-path` with that checkout instead. The portable workflow
for coding agents is `skills/rko-problem/SKILL.md`.

## Cost

Three costs are separate, and a run of one says nothing about the others:

- **Cold build**: the first `cargo build` of a package, including downloads.
- **Runtime**: one `solve` followed by `verify` with an already compiled executable.
- **End to end**: from `rko new` to a verified solution, including the cold build.

`tools/native_smoke.sh ARCHIVE REVISION` prints all three. One observation on 2026-12-28
(Intel Core i7-1255U, WSL2 with Docker, `--max-evaluations 2000 --threads 1`, two packaged
instances per family):

| Measurement | Knapsack | TSP |
| --- | --- | --- |
| Cold build | 52.9 s | 54.5 s |
| Runtime, per instance, container already running | 0.004 to 0.023 s | 0.003 to 0.008 s |
| End to end | 52.9 s | 54.6 s |

This is a single unrepeated observation, dominated by network and compiler work. It is not a
benchmark and supports no speed comparison with any other engine or language.
