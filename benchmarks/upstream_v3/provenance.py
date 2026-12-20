"""Build context and provenance manifest of the upstream RKO C++ 3.0 study.

Objective:
- Hold the built artifacts shared by a study's runs and describe, in one JSON-ready record, the
  archive, builds, binaries, protocol and host that produced the raw rows.

Technical approach:
- `Context` is a mutable record filled once by the study runner. `manifest` reads it together with
  the verified archive digest and the repository commit, so every number can be traced to a build.
- The CPU model comes from `/proc/cpuinfo`, with the platform name as fallback.

Flow (pseudocode):
1. The runner fills the builds and repository binary digests in a `Context`.
2. `manifest` verifies the archive digest and reads the repository commit.
3. It collects the builds, the protocol as a dictionary and the host description.
4. The caller writes the returned dictionary as JSON.

Important criteria:
- The archive digest is checked again when the manifest is written, not only at the start.
- A missing CPU model is recorded as the platform name, never as an empty string.

Inputs/Outputs:
- Input: a filled `Context`, the protocol, the archive path and the repository path.
- Output: a JSON-serializable dictionary.
"""

from __future__ import annotations

import os
import platform
import subprocess
from benchmarks.upstream_v3.archive import EXPECTED_SHA256
from benchmarks.upstream_v3.archive import verify_archive
from benchmarks.upstream_v3.build import Build
from benchmarks.upstream_v3.protocol import Protocol
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path


@dataclass(slots=True)
class Context:
    """Built artifacts shared by every run of one study.

    Attributes:
        program_config (Path): Upstream `config/` folder.
        builds (dict[tuple[str, str], Build]): Instrumented upstream build per family and decoder
            (`native` or `repository`).
        bench (dict[str, Path]): Repository benchmark binaries per arm.
        bench_hash (dict[str, str]): SHA-256 of each repository benchmark binary.
        folder (Path): Root folder for per-run outputs.
    """

    program_config: Path
    builds: dict[tuple[str, str], Build] = field(default_factory=dict)
    bench: dict[str, Path] = field(default_factory=dict)
    bench_hash: dict[str, str] = field(default_factory=dict)
    folder: Path = Path(".")


def manifest(
    context: Context, protocol: Protocol, archive: Path, repository: Path
) -> dict[str, object]:
    """Record the provenance needed to reproduce a study.

    Args:
        context (Context): Built artifacts of the study.
        protocol (Protocol): Study parameters.
        archive (Path): Owner-supplied archive that was verified.
        repository (Path): Repository checkout that produced the repository binaries.

    Returns:
        dict[str, object]: Digests, compiler lines, commands, protocol and host description.
    """
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "repository_commit": commit,
        "archive": {"path_name": archive.name, "sha256": verify_archive(archive, EXPECTED_SHA256)},
        "protocol": asdict(protocol),
        "builds": {
            f"{family}-{decoder}": {
                "variant": built.variant,
                "compiler": built.compiler,
                "command": list(built.command),
                "binary_sha256": built.binary_sha256,
                "patch_sha256": built.patch_sha256,
            }
            for (family, decoder), built in context.builds.items()
        },
        "repository_binaries": context.bench_hash,
        "host": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "cpu": _cpu_model(),
            "logical_cpus": os.cpu_count(),
        },
    }


def _cpu_model() -> str:
    """Return the CPU model name from `/proc/cpuinfo`, or the platform name when absent.

    Returns:
        str: CPU model string recorded in the manifest.
    """
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()
