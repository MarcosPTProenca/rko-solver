"""Run Cargo for the architecture contract and express its output as repository paths.

Objective:
- Give the architecture gate the locked dependency graph and the files each artifact compiled.

Technical approach:
- Call `cargo metadata --locked` and `cargo check --message-format=json`, then read the dep-info
  that `rustc` writes next to every artifact.

Flow (pseudocode):
1. Run the Cargo command from the repository root.
2. Parse its JSON output.
3. Normalize every reported path relative to the root.

Important criteria:
- Build artifacts stay under `target/architecture`.

Inputs/Outputs:
- Input: repository root and manifest paths.
- Output: metadata, check events and repository-relative source files.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

Json = dict[str, Any]


class Cargo:
    """Run Cargo for one repository and translate its output into repository paths.

    Attributes:
        root (Path): Resolved repository root.
        output (Path): Directory for build artifacts and generated boundary crates.
    """

    def __init__(self, root: Path) -> None:
        """Bind Cargo to a repository.

        Args:
            root (Path): Repository root.
        """
        self.root = root.resolve()
        self.output = self.root / "target" / "architecture"

    def relative(self, path: str | Path, base: Path | None = None) -> str:
        """Express a path relative to the repository root.

        Args:
            path (str | Path): Absolute path, or a path relative to `base`.
            base (Path | None): Directory of a relative path; the root when omitted.

        Returns:
            str: Normalized POSIX path, starting with `..` outside the repository.
        """
        joined = os.path.normpath(os.path.join(base or self.root, path))
        return Path(os.path.relpath(joined, self.root)).as_posix()

    def run(self, arguments: list[str]) -> subprocess.CompletedProcess[str]:
        """Run one Cargo command from the repository root.

        Args:
            arguments (list[str]): Arguments after `cargo`.

        Returns:
            subprocess.CompletedProcess[str]: Status, standard output and standard error.

        Raises:
            OSError: If Cargo is not installed.
        """
        return subprocess.run(
            ["cargo", *arguments], cwd=self.root, text=True, capture_output=True, check=False
        )

    def metadata(self, manifest: str) -> Json:
        """Load the locked dependency graph of the workspace that owns a manifest.

        Args:
            manifest (str): Repository-relative `Cargo.toml`.

        Returns:
            Json: Output of `cargo metadata --locked`.

        Raises:
            RuntimeError: If Cargo rejects the manifest or its lock file is out of date.
        """
        result = self.run(
            ["metadata", "--locked", "--format-version", "1", "--manifest-path", manifest]
        )
        if result.returncode != 0:
            raise RuntimeError(f"cargo metadata failed for {manifest}: {result.stderr.strip()}")
        return json.loads(result.stdout)

    def check(self, manifest: str, target: str, flags: list[str]) -> tuple[list[Json], str]:
        """Type-check a workspace and collect the JSON events of Cargo.

        Args:
            manifest (str): Path of the workspace `Cargo.toml`.
            target (str): Subdirectory of the output directory for build artifacts.
            flags (list[str]): Extra `cargo check` flags.

        Returns:
            tuple[list[Json], str]: Events, and the standard error when the check failed or
                an empty string when it passed.
        """
        result = self.run(
            [
                "check",
                "--manifest-path",
                manifest,
                "--target-dir",
                str(self.output / target),
                "--message-format=json",
                *flags,
            ]
        )
        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        return events, result.stderr.strip() if result.returncode else ""

    def compiled(self, event: Json, base: Path) -> set[str]:
        """List the repository files that `rustc` read to build one artifact.

        Args:
            event (Json): A `compiler-artifact` event.
            base (Path): Workspace directory, which dep-info paths are relative to.

        Returns:
            set[str]: Repository-relative source files, without generated build output.

        Raises:
            OSError: If the dep-info file cannot be read.
        """
        files = {
            self.relative(rule, base)
            for info in self.dep_infos(event)
            for rule in self.phony_rules(info.read_text(encoding="utf-8"))
        }
        return {name for name in files if not name.startswith("target/")}

    @staticmethod
    def dep_infos(event: Json) -> list[Path]:
        """Locate the dep-info files of one artifact.

        Args:
            event (Json): A `compiler-artifact` event.

        Returns:
            list[Path]: Dep-info files next to the artifact.
        """
        artifact = Path(event["filenames"][0])
        if "custom-build" in event["target"]["kind"]:
            return list(artifact.parent.glob("*.d"))
        return [artifact.with_name(artifact.stem.removeprefix("lib") + ".d")]

    @staticmethod
    def phony_rules(dep_info: str) -> list[str]:
        """Read the one-file-per-line rules of a dep-info file.

        Args:
            dep_info (str): Content of the file.

        Returns:
            list[str]: Source paths, unescaped.
        """
        return [
            line[:-1].replace("\\ ", " ")
            for line in dep_info.splitlines()
            if line.endswith(":") and not line.startswith("#")
        ]
