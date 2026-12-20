"""Compile one upstream RKO C++ 3.0 problem binary, optionally with the instrumentation patch.

Objective:
- Produce the pristine upstream binary, the instrumented binary, or the decoder-matched control,
  each from a scratch copy of the archive's `Program/` folder, and record the evidence needed to
  reproduce it.

Technical approach:
- The upstream tree is copied, the instrumentation patch is applied with `patch -p1` (only for
  instrumented builds), and `src/main/main.cpp` is compiled for one problem with g++, OpenMP and
  C++17, using the same flags as the upstream Makefile.
- The compiler line, the command, and the SHA-256 of the executable and of the patch are returned
  so that a later run can be tied to its exact binary.

Flow (pseudocode):
1. Validate the problem and the requested variant.
2. Refuse an existing scratch folder, then copy the upstream tree into it.
3. If instrumented, apply the patch and record its digest.
4. Build the compiler command for the variant, run it and record the compiler version.
5. Return the `Build` record with digests.

Important criteria:
- The pristine upstream tree is never modified; the patch touches only the scratch copy.
- The repository decoder is defined only in the instrumented build, so it cannot run unmeasured.
- Failed patches or compilations raise with the captured log; a broken binary is never returned.

Inputs/Outputs:
- Input: upstream `Program/` folder, scratch folder, problem name and variant flags.
- Output: a `Build` record with the binary path, variant, compiler line, command and digests.
"""

from __future__ import annotations

import shutil
import subprocess
from benchmarks.upstream_v3.archive import sha256_file
from dataclasses import dataclass
from pathlib import Path

PATCH_PATH = Path(__file__).with_name("instrumentation.patch")
PROBLEMS = ("ProblemTSP", "ProblemKP")


class BuildError(RuntimeError):
    """Raised when a patch does not apply or the compiler fails."""


@dataclass(frozen=True, slots=True)
class Build:
    """A compiled upstream binary and the evidence needed to reproduce it.

    Attributes:
        binary (Path): Compiled executable.
        variant (str): `pristine` (unmodified upstream) or `instrumented` (with the patch).
        problem (str): Upstream problem header name, such as `ProblemTSP`.
        compiler (str): First line of the compiler version output.
        command (tuple[str, ...]): Compiler command line used.
        binary_sha256 (str): SHA-256 of the executable.
        patch_sha256 (str | None): SHA-256 of the instrumentation patch, when applied.
        decoder (str): `native` for the upstream decoders, `repository` for the decoder-matched
            control built with `RKO_DECODER_REPOSITORY`.
    """

    binary: Path
    variant: str
    problem: str
    compiler: str
    command: tuple[str, ...]
    binary_sha256: str
    patch_sha256: str | None
    decoder: str = "native"


def build_upstream(
    program: Path,
    scratch: Path,
    problem: str,
    instrumented: bool,
    repository_decoder: bool = False,
    compiler: str = "g++",
) -> Build:
    """Compile one upstream problem binary, optionally with the instrumentation patch.

    Args:
        program (Path): Upstream `Program/` folder, read but never modified.
        scratch (Path): Folder where the build tree is created; it must not already exist.
        problem (str): Problem header, `ProblemTSP` or `ProblemKP`.
        instrumented (bool): Apply `instrumentation.patch` and define `RKO_INSTRUMENT`.
        repository_decoder (bool): Also define `RKO_DECODER_REPOSITORY`, which replaces the
            upstream decoder with the repository's decoder semantics; requires `instrumented`.
        compiler (str): C++ compiler executable with OpenMP support.

    Returns:
        Build: The binary path, compiler line, command and digests.

    Raises:
        ValueError: If `problem` is unsupported, or the repository decoder is requested without
            the instrumented build.
        BuildError: If the scratch folder exists, the patch fails or compilation fails.
    """
    _check_request(problem, instrumented, repository_decoder)
    if scratch.exists():
        raise BuildError(f"scratch folder already exists: {scratch}")
    tree = scratch / "Program"
    shutil.copytree(program, tree)
    patch_digest = _apply_patch(tree) if instrumented else None
    binary = tree / f"RKOsolver_{problem}"
    command = compile_command(problem, instrumented, repository_decoder, compiler, binary)
    _run_compiler(command, tree)
    return Build(
        binary=binary,
        variant="instrumented" if instrumented else "pristine",
        problem=problem,
        compiler=_compiler_version(compiler),
        command=tuple(command),
        binary_sha256=sha256_file(binary),
        patch_sha256=patch_digest,
        decoder="repository" if repository_decoder else "native",
    )


def _check_request(problem: str, instrumented: bool, repository_decoder: bool) -> None:
    """Validate the problem and the variant flags before any file is written.

    Args:
        problem (str): Problem header name.
        instrumented (bool): Whether the instrumentation patch is requested.
        repository_decoder (bool): Whether the decoder-matched control is requested.

    Raises:
        ValueError: If the problem is unsupported or the control lacks the instrumented build.
    """
    if problem not in PROBLEMS:
        raise ValueError(f"unsupported upstream problem: {problem}")
    if repository_decoder and not instrumented:
        raise ValueError("the repository decoder control requires the instrumented build")


def _apply_patch(tree: Path) -> str:
    """Apply the instrumentation patch to a scratch tree and return its digest.

    Args:
        tree (Path): Scratch copy of the upstream `Program/` folder.

    Returns:
        str: SHA-256 of the patch file that was applied.

    Raises:
        BuildError: If the patch does not apply cleanly.
    """
    applied = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "-i", str(PATCH_PATH)],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    if applied.returncode != 0:
        raise BuildError(f"instrumentation patch failed:\n{applied.stdout}{applied.stderr}")
    return sha256_file(PATCH_PATH)


def compile_command(
    problem: str,
    instrumented: bool,
    repository_decoder: bool,
    compiler: str,
    binary: Path,
) -> list[str]:
    """Return the compiler command line for one variant, in the upstream Makefile's flag order.

    Args:
        problem (str): Problem header name, without the `.h` suffix.
        instrumented (bool): Whether to define `RKO_INSTRUMENT`.
        repository_decoder (bool): Whether to define `RKO_DECODER_REPOSITORY`.
        compiler (str): Compiler executable.
        binary (Path): Output executable path.

    Returns:
        list[str]: The argument vector, ready for `subprocess.run` without a shell.
    """
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-fopenmp",
        f'-DRKO_PROBLEM="{problem}.h"',
    ]
    if instrumented:
        command.append("-DRKO_INSTRUMENT")
    if repository_decoder:
        command.append("-DRKO_DECODER_REPOSITORY")
    command.extend(["src/main/main.cpp", "-o", str(binary)])
    return command


def _run_compiler(command: list[str], tree: Path) -> None:
    """Run the compiler in the build tree and raise with its log on failure.

    Args:
        command (list[str]): Compiler argument vector.
        tree (Path): Working directory of the compilation.

    Raises:
        BuildError: If the compiler exits with a non-zero status.
    """
    compiled = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=False)
    if compiled.returncode != 0:
        raise BuildError(f"compilation failed:\n{compiled.stderr}")


def _compiler_version(compiler: str) -> str:
    """Return the first line of the compiler's version output.

    Args:
        compiler (str): Compiler executable.

    Returns:
        str: The version line recorded in the manifest.
    """
    return subprocess.run(
        [compiler, "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[0]
