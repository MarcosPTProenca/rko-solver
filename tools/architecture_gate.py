#!/usr/bin/env python3
"""Enforce the declared package and module boundaries of the Rust sources.

Objective:
- Fail when a package gains a dependency, compiles a file of another package or breaks a module
  boundary that `architecture.toml` does not authorize.

Technical approach:
- Take packages and dependencies from `cargo metadata --locked`, never from manifest text.
- Take compiled files from the dep-info that `rustc` writes during `cargo check`, which covers
  `#[path]`, `include!` and `include_str!`.
- Prove a module boundary by compiling a generated crate that holds only the allowed modules, so
  the compiler rejects every path that reaches any other module.

Flow (pseudocode):
1. Read the contract and discover every tracked `Cargo.toml`.
2. Load each Cargo workspace and compare packages, dependencies and layer direction.
3. Check the sources of product packages and compare their compiled files with the exceptions.
4. Compile the boundary crates of each package of a layer that requires them.
5. Print the sorted violations.

Important criteria:
- Contract entries that nothing uses are violations, so allowances can only shrink silently.
- Isolated layers (research, benchmarks) are read through metadata and never compiled.
- No exception can authorize a product package to reach an isolated layer.

Inputs/Outputs:
- Input: repository root, `architecture.toml`, Cargo and the Rust toolchain.
- Output: violations naming rule, source, target and file; zero when clean, one otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import tomllib
from cargo_workspace import Cargo
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Json = dict[str, Any]

CONTRACT = "architecture.toml"
CONTRACT_VERSION = 1
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"
QUOTED = re.compile(r"`([^`]+)`")


@dataclass(frozen=True, order=True)
class Violation:
    """One broken rule.

    Attributes:
        rule (str): Name of the rule.
        source (str): Package or contract entry that breaks it.
        target (str): Dependency, file or module reached without authorization.
        file (str): Repository file that has to change.
    """

    rule: str
    source: str
    target: str
    file: str

    def __str__(self) -> str:
        """Render the violation on one line.

        Returns:
            str: `rule=… source=… target=… file=…`.
        """
        return f"rule={self.rule} source={self.source} target={self.target} file={self.file}"


class ArchitectureGate:
    """Compare the real Cargo graph and compiled files with the contract.

    Attributes:
        cargo (Cargo): Cargo runner of the repository.
        layers (dict[str, Json]): Layer rules by name.
        packages (dict[str, Json]): Declared packages by directory.
        boundaries (list[Json]): Module boundary rules.
        exceptions (list[Json]): Reviewed cross-package source inclusions.
        violations (set[Violation]): Broken rules found so far.
        coverage (dict[str, int]): Packages, boundary crates and compiled files checked.
    """

    def __init__(self, root: Path) -> None:
        """Read the contract of a repository.

        Args:
            root (Path): Repository root that holds `architecture.toml`.

        Raises:
            RuntimeError: If the contract has an unsupported version or a malformed entry.
            OSError: If the contract cannot be read.
            tomllib.TOMLDecodeError: If the contract is not valid TOML.
        """
        self.cargo = Cargo(root)
        contract = tomllib.loads((self.cargo.root / CONTRACT).read_text(encoding="utf-8"))
        if contract.get("version") != CONTRACT_VERSION:
            raise RuntimeError(f"{CONTRACT}: version must be {CONTRACT_VERSION}")
        self.layers: dict[str, Json] = contract["layers"]
        self.packages = {entry["path"]: entry for entry in contract.get("package", [])}
        self.boundaries: list[Json] = contract.get("boundary", [])
        self.exceptions: list[Json] = contract.get("exception", [])
        self.violations: set[Violation] = set()
        self.coverage = {"packages": 0, "boundary crates": 0, "compiled files": 0}
        self._validate()

    def _validate(self) -> None:
        """Refuse entries with an unknown layer and exceptions without a justification.

        Raises:
            RuntimeError: On the first malformed entry.
        """
        for path, entry in self.packages.items():
            if entry["layer"] not in self.layers:
                raise RuntimeError(f"{CONTRACT}: {path} names unknown layer {entry['layer']}")
        for entry in self.exceptions:
            if not str(entry.get("reason", "")).strip() or entry["package"] not in self.packages:
                raise RuntimeError(
                    f"{CONTRACT}: exception of {entry['package']} needs a declared package "
                    "and a reason"
                )

    def report(self, rule: str, source: str, target: str, file: str) -> None:
        """Record one violation.

        Args:
            rule (str): Broken rule.
            source (str): Package or contract entry.
            target (str): Unauthorized dependency, file or module.
            file (str): File that has to change.
        """
        self.violations.add(Violation(rule, source, target, file))

    def isolated(self, path: str) -> bool:
        """Tell whether a repository path belongs to an isolated layer.

        Args:
            path (str): Repository-relative path.

        Returns:
            bool: True under the root of a layer marked `isolated`.
        """
        return any(
            layer.get("isolated") and path.startswith(layer["root"])
            for layer in self.layers.values()
        )

    def manifests(self) -> list[str]:
        """List tracked and unignored manifests.

        Returns:
            list[str]: Repository-relative `Cargo.toml` paths, shallowest first.

        Raises:
            subprocess.CalledProcessError: If `git ls-files` fails.
        """
        output = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=self.cargo.root,
            text=True,
        )
        found = [
            name
            for name in output.split("\0")
            if Path(name).name == "Cargo.toml" and (self.cargo.root / name).is_file()
        ]
        return sorted(found, key=lambda name: (name.count("/"), name))

    def workspaces(self) -> Iterator[Json]:
        """Load every Cargo workspace of the repository once.

        Yields:
            Json: Metadata of one workspace.

        Raises:
            RuntimeError: If a manifest or lock file is rejected.
        """
        covered: set[str] = set()
        for manifest in self.manifests():
            if manifest in covered:
                continue
            graph = self.cargo.metadata(manifest)
            covered.add(manifest)
            covered.update(
                self.cargo.relative(package["manifest_path"])
                for package in graph["packages"]
                if package["id"] in graph["workspace_members"]
            )
            yield graph

    def directory(self, package: Json) -> str:
        """Locate a package inside the repository.

        Args:
            package (Json): Package entry of Cargo metadata.

        Returns:
            str: Repository-relative directory of its manifest.
        """
        return self.cargo.relative(Path(package["manifest_path"]).parent)

    def dependency(self, declared: Json) -> str:
        """Name one declared dependency the way the contract writes it.

        Args:
            declared (Json): Dependency entry of Cargo metadata.

        Returns:
            str: `<kind> <name> <source>`, with `path:<directory>` for a path dependency.
        """
        if declared.get("path"):
            source = "path:" + self.cargo.relative(declared["path"])
        else:
            source = "crates.io" if declared["source"] == CRATES_IO else declared["source"]
        return f"{declared['kind'] or 'normal'} {declared['name']} {source}"

    def check_dependencies(self, package: Json) -> None:
        """Compare the direct dependencies of a declared package with its allowance.

        Args:
            package (Json): Package entry of Cargo metadata.
        """
        path = self.directory(package)
        allowed = set(self.packages[path].get("dependencies", []))
        actual = {self.dependency(declared) for declared in package["dependencies"]}
        for extra in actual - allowed:
            self.report("unauthorized-dependency", path, extra, f"{path}/Cargo.toml")
        for stale in allowed - actual:
            self.report("stale-allowance", path, stale, CONTRACT)
        for declared in package["dependencies"]:
            if declared.get("path"):
                self.check_direction(path, self.cargo.relative(declared["path"]))

    def check_direction(self, path: str, target: str) -> None:
        """Refuse a path dependency that the layer of a package does not allow.

        Args:
            path (str): Directory of the dependent package.
            target (str): Directory of the dependency.
        """
        may = self.layers[self.packages[path]["layer"]]["may_depend_on"]
        if self.isolated(target) and not self.isolated(f"{path}/"):
            self.report("research-isolation", path, target, f"{path}/Cargo.toml")
        elif self.packages.get(target, {}).get("layer") not in may:
            self.report("layer-direction", path, target, f"{path}/Cargo.toml")

    def check_graph(self, graph: Json) -> Iterator[Json]:
        """Check every local package of a resolved workspace graph.

        Args:
            graph (Json): Metadata of one workspace.

        Yields:
            Json: Each declared workspace member.
        """
        for package in graph["packages"]:
            if package["source"] is not None:
                continue
            path = self.directory(package)
            entry = self.packages.get(path)
            if entry is None:
                self.report("undeclared-package", path, package["name"], f"{path}/Cargo.toml")
            elif package["id"] in graph["workspace_members"]:
                if not f"{path}/".startswith(self.layers[entry["layer"]]["root"]):
                    self.report("layer-root", path, entry["layer"], CONTRACT)
                self.check_dependencies(package)
                yield package

    def sources(self, graph: Json) -> dict[str, set[str]] | None:
        """Type-check a product workspace and list what each member compiled.

        Args:
            graph (Json): Metadata of one workspace.

        Returns:
            dict[str, set[str]] | None: Compiled repository files by package directory, or
                None when the workspace does not compile.
        """
        base = Path(graph["workspace_root"])
        manifest = self.cargo.relative(base / "Cargo.toml")
        flags = ["--workspace", "--all-targets", "--locked"]
        events, failure = self.cargo.check(manifest, "workspaces", flags)
        if failure:
            print(failure)
            self.report("build", manifest, "cargo check", manifest)
            return None
        members = {
            package["id"]: self.directory(package)
            for package in graph["packages"]
            if package["id"] in graph["workspace_members"]
        }
        files: dict[str, set[str]] = {}
        for event in events:
            if event.get("reason") == "compiler-artifact" and event["package_id"] in members:
                path = members[event["package_id"]]
                files.setdefault(path, set()).update(self.cargo.compiled(event, base))
        return files

    def check_sources(self, files: dict[str, set[str]]) -> None:
        """Refuse compiled files of another package unless a reviewed exception lists them.

        Args:
            files (dict[str, set[str]]): Compiled files by package directory.
        """
        for path, compiled in files.items():
            allowed = self.allowed_sources(path)
            foreign = {name for name in compiled if not name.startswith(f"{path}/")}
            for name in foreign:
                self.check_source(path, name, allowed)
            for stale in allowed - foreign:
                self.report("stale-exception", path, stale, CONTRACT)

    def allowed_sources(self, path: str) -> set[str]:
        """Collect the files that the exceptions of a package list.

        Args:
            path (str): Package directory.

        Returns:
            set[str]: Repository-relative files.
        """
        entries = [entry for entry in self.exceptions if entry["package"] == path]
        return set().union(*(entry["files"] for entry in entries))

    def check_source(self, path: str, name: str, allowed: set[str]) -> None:
        """Judge one file that a package compiled from outside its directory.

        Args:
            path (str): Directory of the compiling package.
            name (str): Compiled file.
            allowed (set[str]): Files its exceptions list.
        """
        if self.isolated(name):
            self.report("research-isolation", path, name, name)
        elif name not in allowed:
            self.report("unauthorized-source", path, name, name)

    def probe(self, package: Json, boundary: Json) -> Path:
        """Write the crate that holds only the modules of one boundary.

        Args:
            package (Json): Package entry of Cargo metadata.
            boundary (Json): Rule with its `rule` name and allowed `modules`.

        Returns:
            Path: Directory of the generated crate.

        Raises:
            OSError: If the crate cannot be written.
        """
        path = self.directory(package)
        name = f"probe-{path.replace('/', '-')}-{boundary['rule']}"
        crate = self.cargo.output / "probes" / name
        crate.mkdir(parents=True, exist_ok=True)
        lines = [
            "[workspace]",
            "[package]",
            f'name = "{name}"',
            'version = "0.0.0"',
            f'edition = "{package["edition"]}"',
            "[lib]",
            'path = "lib.rs"',
            "[dependencies]",
        ]
        lines += [
            self.requirement(declared)
            for declared in package["dependencies"]
            if declared["kind"] is None
        ]
        modules = self.packages[path]["modules"]
        source = ["//! Generated module boundary."]
        for module in boundary["modules"]:
            file = json.dumps((self.cargo.root / modules[module]).as_posix())
            source.append(f"#[path = {file}]\npub mod {module};")
        (crate / "Cargo.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (crate / "lib.rs").write_text("\n".join(source) + "\n", encoding="utf-8")
        lock = Path(package["manifest_path"]).parent / "Cargo.lock"
        if lock.is_file():
            (crate / "Cargo.lock").write_bytes(lock.read_bytes())
        return crate

    @staticmethod
    def requirement(declared: Json) -> str:
        """Write one dependency of a package as a TOML line.

        Args:
            declared (Json): Dependency entry of Cargo metadata.

        Returns:
            str: Inline table keyed by the name the sources use.
        """
        fields = {"package": declared["name"], "features": declared["features"]}
        if declared.get("path"):
            fields["path"] = declared["path"]
        else:
            fields["version"] = declared["req"]
        fields["default-features"] = declared["uses_default_features"]
        body = ", ".join(f"{key} = {json.dumps(value)}" for key, value in fields.items())
        return f"{declared['rename'] or declared['name']} = {{ {body} }}"

    def check_boundary(self, package: Json, boundary: Json) -> None:
        """Compile one boundary crate and report what escapes it.

        Args:
            package (Json): Package entry of Cargo metadata.
            boundary (Json): Rule with its `rule` name and allowed `modules`.
        """
        path = self.directory(package)
        crate = self.probe(package, boundary)
        self.coverage["boundary crates"] += 1
        events, failure = self.cargo.check(str(crate / "Cargo.toml"), "boundaries", ["--offline"])
        if failure:
            self.report_errors(path, boundary["rule"], events, failure)
            return
        own = {self.cargo.relative(crate / "lib.rs")}
        allowed = {self.packages[path]["modules"][module] for module in boundary["modules"]}
        for event in events:
            is_probe = event.get("reason") == "compiler-artifact"
            if is_probe and event["target"]["name"].startswith("probe"):
                for name in self.cargo.compiled(event, crate) - own - allowed:
                    self.report(boundary["rule"], path, name, name)

    def report_errors(self, path: str, rule: str, events: Iterable[Json], failure: str) -> None:
        """Turn the compiler errors of a boundary crate into violations.

        Args:
            path (str): Package directory.
            rule (str): Boundary rule.
            events (Iterable[Json]): Cargo events of the failed check.
            failure (str): Standard error of Cargo, printed when no error names a file.
        """
        messages = [event.get("message", {}) for event in events]
        errors = [item for item in messages if item.get("level") == "error" and item.get("spans")]
        for message in errors:
            self.report_error(path, rule, message)
        if not errors:
            print(failure)
            self.report(rule, path, "cargo check", CONTRACT)

    def report_error(self, path: str, rule: str, message: Json) -> None:
        """Record one compiler error with the path it could not reach.

        Args:
            path (str): Package directory.
            rule (str): Boundary rule.
            message (Json): Compiler message with a primary span.
        """
        span = next(span for span in message["spans"] if span["is_primary"])
        name = QUOTED.search(message["message"])
        target = name.group(1) if name else message["message"]
        file = self.cargo.relative(span["file_name"])
        self.report(rule, path, target, f"{file}:{span['line_start']}")

    def check_boundaries(self, package: Json, compiled: set[str]) -> None:
        """Apply every boundary of the package layer.

        Args:
            package (Json): Package entry of Cargo metadata.
            compiled (set[str]): Files the package compiled.
        """
        path = self.directory(package)
        entry = self.packages[path]
        if not self.layers[entry["layer"]].get("module_boundaries"):
            return
        modules = entry.get("modules", {})
        for boundary in self.boundaries:
            unknown = [
                module for module in boundary["modules"] if modules.get(module) not in compiled
            ]
            for module in unknown:
                self.report("missing-module", path, module, CONTRACT)
            if not unknown:
                self.check_boundary(package, boundary)

    def check_workspace(self, graph: Json) -> set[str]:
        """Check one workspace.

        Args:
            graph (Json): Metadata of one workspace.

        Returns:
            set[str]: Directories of the declared members.
        """
        members = list(self.check_graph(graph))
        paths = {self.directory(package) for package in members}
        if all(self.isolated(f"{path}/") for path in paths):
            return paths
        files = self.sources(graph)
        if files is None:
            return paths
        self.coverage["compiled files"] += len(set().union(*files.values()))
        self.check_sources(files)
        for package in members:
            self.check_boundaries(package, files.get(self.directory(package), set()))
        return paths

    def run(self) -> list[Violation]:
        """Check the whole repository.

        Returns:
            list[Violation]: Sorted violations, empty when the contract holds.

        Raises:
            RuntimeError: If a manifest or lock file is rejected.
        """
        seen: set[str] = set()
        for graph in self.workspaces():
            seen |= self.check_workspace(graph)
        self.coverage["packages"] = len(seen)
        for path in set(self.packages) - seen:
            self.report("stale-allowance", path, "package", CONTRACT)
        return sorted(self.violations)


def main() -> int:
    """Run the architecture contract and return the command exit status.

    Returns:
        int: Zero when the contract holds; one otherwise.

    Raises:
        SystemExit: If command-line arguments are invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    started = time.monotonic()
    try:
        gate = ArchitectureGate(args.root)
        violations = gate.run()
    except (RuntimeError, OSError, KeyError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Architecture gate failed: {error}")
        return 1
    if violations:
        print("Architecture gate failed:\n- " + "\n- ".join(map(str, violations)))
    else:
        print("Architecture gate: OK")
    print("Checked: " + ", ".join(f"{count} {name}" for name, count in gate.coverage.items()))
    print(f"Duration: {time.monotonic() - started:.1f} s")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
