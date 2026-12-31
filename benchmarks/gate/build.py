"""Resolve a gate arm from executable paths or a git revision (#115).

Objective:
- Let one command compare two revisions without the caller preparing builds by hand.

Technical approach:
- An argument that names an existing file is used as the `rko-gate` executable. Anything else is a
  git revision: its tree is exported with `git archive` into a scratch directory outside the
  repository and built with `cargo build --release --locked`.

Flow (pseudocode):
1. Return the given file, or export the revision and build the needed crates.

Important criteria:
- The working tree and git worktree list are never touched.
- A revision that cannot be exported or built raises; there is no fallback.

Inputs/Outputs:
- Input: path or revision, scratch directory and whether `rko-paper-set` is needed.
- Output: executable paths and the resolved commit.
"""

from __future__ import annotations

import subprocess
import tarfile
from benchmarks.gate.solvers import GateError
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Build:
    """Executables of one arm.

    Attributes:
        gate (Path): `rko-gate`.
        paper (Path | None): `rko-paper-set`, when available.
        commit (str | None): Commit built from, None for a given path.
    """

    gate: Path
    paper: Path | None
    commit: str | None


def resolve(spec: str, paper: Path | None, scratch: Path, need_paper: bool) -> Build:
    """Turn a path or revision into executables.

    Args:
        spec (str): Path of an `rko-gate` executable, or a git revision of this repository.
        paper (Path | None): `rko-paper-set` executable when `spec` is a path.
        scratch (Path): Empty-or-new directory outside the repository for this arm.
        need_paper (bool): Whether to build `rko-paper-set` from a revision.

    Returns:
        Build: Executables to run.

    Raises:
        GateError: If the revision is unknown, the build fails or `paper` is given for a revision.
    """
    if Path(spec).is_file():
        return Build(Path(spec).resolve(), None if paper is None else paper.resolve(), None)
    if paper is not None:
        raise GateError("a paper-set path is only accepted together with an rko-gate path")
    commit = _checked(["git", "-C", str(ROOT), "rev-parse", "--verify", f"{spec}^{{commit}}"])
    source = scratch / "source"
    source.mkdir(parents=True)
    archive = scratch / "source.tar"
    _checked(["git", "-C", str(ROOT), "archive", "--output", str(archive), commit])
    with tarfile.open(archive) as bundle:
        bundle.extractall(source, filter="data")
    gate = _cargo(source / "benchmarks" / "gate", scratch / "target-gate", "rko-gate")
    built_paper = None
    if need_paper:
        built_paper = _cargo(
            source / "benchmarks" / "paper_set", scratch / "target-paper", "rko-paper-set"
        )
    return Build(gate, built_paper, commit)


def _cargo(package: Path, target: Path, name: str) -> Path:
    """Build one standalone benchmark crate in release mode.

    Args:
        package (Path): Crate directory.
        target (Path): Cargo target directory.
        name (str): Binary name.

    Returns:
        Path: Built executable.
    """
    manifest = str(package / "Cargo.toml")
    _checked(
        ["cargo", "build", "--release", "--locked", "--manifest-path", manifest]
        + ["--target-dir", str(target)]
    )
    return target / "release" / name


def _checked(argv: list[str]) -> str:
    """Run a command that must succeed.

    Args:
        argv (list[str]): Command line.

    Returns:
        str: Stripped standard output.

    Raises:
        GateError: If the command fails.
    """
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise GateError(f"{' '.join(argv[:3])} failed: {done.stderr.strip()}")
    return done.stdout.strip()
