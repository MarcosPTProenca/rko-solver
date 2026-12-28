"""Inventory the third-party Rust licenses of the packaged native binaries.

Objective:
- Generate and verify the notice file that must accompany binary wheels, so every crate
  linked into the Python extension or a standalone release binary ships with its license text.

Technical approach:
- Ask `cargo metadata --locked` for the resolved normal-dependency graph of `rko-py`, and of
  `rko-cli` and the standalone problem packages shipped in the release archive.
- For each registry crate, record name, version, SPDX expression and the verbatim license
  files found in its source directory, in a deterministic order.

Flow (pseudocode):
1. Resolve the dependency graph from the committed `Cargo.lock`.
2. Render one block per crate: header, license expression, then each license file.
3. Write both files, or compare them with the committed ones in `--check` mode.

Important criteria:
- The output depends only on the lock files and the crates' sources, never on timestamps.
- A crate without a license file or SPDX expression is a hard error, not a silent gap.
- This inventories notices; it does not certify the combined licensing, which `NOTICE`
  leaves to the owner.

Inputs/Outputs:
- Input: the workspace and problem package manifests, their lock files and the cargo registry.
- Output: `engines/THIRD_PARTY_LICENSES.txt` and `engines/NATIVE_THIRD_PARTY_LICENSES.txt`, or a
  nonzero exit when one is stale.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEPARATOR = "=" * 78


@dataclass(frozen=True)
class Inventory:
    """Describe one notice file and the packages whose dependencies it lists.

    Responsibilities:
    - Name the committed notice file and what its crates are linked into.
    - Name every manifest and package that starts a dependency closure.

    Attributes:
        output (str): Notice file, relative to the repository root.
        subject (str): What the listed crates are linked into.
        sources (tuple[tuple[str, str], ...]): Manifest path and package name pairs.
    """

    output: str
    subject: str
    sources: tuple[tuple[str, str], ...]


INVENTORIES = (
    Inventory(
        "engines/THIRD_PARTY_LICENSES.txt",
        "the native extension",
        (("Cargo.toml", "rko-py"),),
    ),
    Inventory(
        "engines/NATIVE_THIRD_PARTY_LICENSES.txt",
        "the standalone release binaries",
        (
            ("Cargo.toml", "rko-cli"),
            ("examples/native-knapsack/Cargo.toml", "rko-knapsack"),
            ("examples/native-tsp/Cargo.toml", "rko-tsp"),
        ),
    ),
)


class ThirdPartyLicenses:
    """Render one third-party license inventory.

    Responsibilities:
    - Resolve the locked normal-dependency closure of each listed package.
    - Concatenate crate headers and verbatim license files deterministically.

    Attributes:
        inventory (Inventory): Notice file to render.
        root (Path): Repository root containing the manifests.
    """

    def __init__(self, inventory: Inventory, root: Path = ROOT) -> None:
        """Store the target inventory and the repository location.

        Args:
            inventory (Inventory): Notice file to render.
            root (Path): Repository root containing the manifests.
        """
        self.inventory = inventory
        self.root = root

    def metadata(self, manifest: str) -> dict:
        """Read the locked Linux dependency graph of one manifest.

        Args:
            manifest (str): Manifest path relative to the repository root.

        Returns:
            dict: Parsed `cargo metadata` document.

        Raises:
            RuntimeError: If cargo fails.
        """
        process = subprocess.run(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--filter-platform",
                "x86_64-unknown-linux-gnu",
                "--manifest-path",
                manifest,
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode != 0:
            raise RuntimeError(f"cargo metadata failed: {process.stderr[-1000:]}")
        return json.loads(process.stdout)

    @staticmethod
    def edges(metadata: dict) -> dict[str, list[str]]:
        """Keep only the normal dependencies of every resolved package.

        Args:
            metadata (dict): Parsed `cargo metadata` document.

        Returns:
            dict[str, list[str]]: Dependency identifiers by package identifier.
        """
        return {
            node["id"]: [
                dependency["pkg"]
                for dependency in node["deps"]
                if any(kind["kind"] in (None, "normal") for kind in dependency["dep_kinds"])
            ]
            for node in metadata["resolve"]["nodes"]
        }

    @staticmethod
    def reached(edges: dict[str, list[str]], start: list[str]) -> set[str]:
        """Walk the dependency edges from the starting packages.

        Args:
            edges (dict[str, list[str]]): Dependency identifiers by package identifier.
            start (list[str]): Identifiers where the walk begins.

        Returns:
            set[str]: Identifiers of the starting and reached packages.
        """
        pending = list(start)
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                pending.extend(edges[current])
        return seen

    def closure(self, manifest: str, package: str) -> list[dict]:
        """Resolve the registry crates reached by the normal dependencies of one package.

        Args:
            manifest (str): Manifest path relative to the repository root.
            package (str): Package whose dependency closure is resolved.

        Returns:
            list[dict]: `cargo metadata` records of the reached registry crates.

        Raises:
            RuntimeError: If cargo fails.
        """
        metadata = self.metadata(manifest)
        edges = self.edges(metadata)
        packages = {item["id"]: item for item in metadata["packages"]}
        start = [key for key, item in packages.items() if item["name"] == package]
        seen = self.reached(edges, start)
        return [packages[key] for key in seen if packages[key].get("source") is not None]

    def render(self) -> str:
        """Build the inventory text from the locked dependency graphs.

        Returns:
            str: Deterministic notice file contents.

        Raises:
            RuntimeError: If cargo fails or a crate lacks a license expression or file.
        """
        crates = {
            (item["name"], item["version"]): item
            for manifest, package in self.inventory.sources
            for item in self.closure(manifest, package)
        }
        blocks = [
            f"Third-party Rust crates linked into {self.inventory.subject}.\n"
            "Generated by tools/third_party_licenses.py from Cargo.lock; do not edit."
        ]
        for key in sorted(crates):
            item = crates[key]
            expression = item.get("license")
            if not expression:
                raise RuntimeError(f"{item['name']} declares no SPDX license expression")
            directory = Path(item["manifest_path"]).parent
            files = sorted(
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "UNLICENSE"))
            )
            if not files:
                raise RuntimeError(f"{item['name']} {item['version']} ships no license file")
            parts = [f"{SEPARATOR}\n{item['name']} {item['version']}\nLicense: {expression}"]
            for path in files:
                parts.append(f"--- {path.name} ---\n{path.read_text(encoding='utf-8').strip()}")
            blocks.append("\n\n".join(parts))
        return "\n\n".join(blocks) + "\n"

    def run(self, check: bool) -> int:
        """Write the inventory, or verify the committed one is current.

        Args:
            check (bool): Compare instead of writing.

        Returns:
            int: Zero on success, one when `check` finds a stale file.

        Raises:
            RuntimeError: If the inventory cannot be rendered.
        """
        text = self.render()
        output = self.root / self.inventory.output
        if check:
            if not output.exists() or output.read_text(encoding="utf-8") != text:
                print(f"{self.inventory.output} is stale; run tools/third_party_licenses.py")
                return 1
            return 0
        output.write_text(text, encoding="utf-8")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line entry point.

    Args:
        argv (Sequence[str] | None): Optional arguments; `--check` verifies only.

    Returns:
        int: Process exit status.

    Raises:
        RuntimeError: If an inventory cannot be rendered.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args(argv)
    results = [ThirdPartyLicenses(item).run(arguments.check) for item in INVENTORIES]
    return max(results)


if __name__ == "__main__":
    sys.exit(main())
