"""Positive and negative fixtures of the architecture contract.

Objective:
- Prove that the gate accepts a conforming repository and rejects each forbidden boundary.

Technical approach:
- Generate a small repository of dependency-free crates with the same layers as this one, apply
  one mutation per case and run the gate with the real Cargo and `rustc`.

Flow (pseudocode):
1. Write the crates and `architecture.toml` into a temporary Git repository.
2. Apply the mutation and lock every workspace offline.
3. Compare the reported violations.

Important criteria:
- No case needs the network or a registry crate.

Inputs/Outputs:
- Input: `tools/architecture_gate.py`.
- Output: assertions on rule, source, target and file.
"""

import pytest
import subprocess
import tomllib
from pathlib import Path
from tools import architecture_gate

CORE = "engines/rust/rko-core"
CLI = "engines/rust/rko-cli"
PROBLEM = "examples/native-demo"
RESEARCH = "research/reference"
VERIFY = f"{PROBLEM}/src/verify.rs"

CONTRACT = f"""
version = 1

[layers]
core = {{ root = "engines/", may_depend_on = [] }}
cli = {{ root = "engines/", may_depend_on = [] }}
problem = {{ root = "examples/", may_depend_on = ["core"], module_boundaries = true }}
research = {{ root = "research/", may_depend_on = ["core"], isolated = true }}

[[package]]
path = "{CORE}"
layer = "core"

[[package]]
path = "{CLI}"
layer = "cli"

[[package]]
path = "{PROBLEM}"
layer = "problem"
dependencies = ["normal rko-core path:{CORE}"]

[package.modules]
instance = "{PROBLEM}/src/instance.rs"
decoder = "{PROBLEM}/src/decoder.rs"
objective = "{PROBLEM}/src/objective.rs"
verify = "{VERIFY}"

[[package]]
path = "{RESEARCH}"
layer = "research"
dependencies = ["normal rko-core path:{CORE}"]

[[boundary]]
rule = "verifier-independence"
modules = ["instance", "verify"]

[[exception]]
package = "{CLI}"
reason = "The scaffold embeds the example."
files = ["{PROBLEM}/src/decoder.rs"]
"""

SOURCES = {
    f"{CORE}/src/lib.rs": "//! Core.\n",
    f"{CLI}/src/main.rs": (
        "//! CLI.\nfn main() {\n"
        '    print!("{}", include_str!("../../../../examples/native-demo/src/decoder.rs"));\n}\n'
    ),
    f"{PROBLEM}/src/lib.rs": (
        "//! Problem.\npub mod decoder;\npub mod instance;\npub mod objective;\npub mod verify;\n"
    ),
    f"{PROBLEM}/src/instance.rs": "//! Instance.\n/// Data.\npub struct Instance;\n",
    f"{PROBLEM}/src/decoder.rs": "//! Decoder.\n/// Decodes.\npub fn decode() {}\n",
    f"{PROBLEM}/src/objective.rs": "//! Objective.\n/// Scores.\npub fn score() {}\n",
    VERIFY: "//! Verifier.\n/// Checks.\npub fn verify(_: &crate::instance::Instance) {}\n",
    f"{RESEARCH}/src/lib.rs": "//! Reference.\n",
}


class Repository:
    """Temporary repository that follows the fixture contract.

    Attributes:
        root (Path): Directory of the repository.
    """

    def __init__(self, root: Path) -> None:
        """Write the conforming repository.

        Args:
            root (Path): Empty directory.
        """
        self.root = root
        for path, name in ((CORE, "rko-core"), (CLI, "rko-cli")):
            self.manifest(path, name, {})
        self.manifest(PROBLEM, "rko-demo", {"rko-core": "../../engines/rust/rko-core"})
        self.manifest(RESEARCH, "reference", {"rko-core": "../../engines/rust/rko-core"})
        for path, text in SOURCES.items():
            self.write(path, text)
        self.write("architecture.toml", CONTRACT)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)

    def write(self, path: str, text: str) -> None:
        """Write one file.

        Args:
            path (str): Repository-relative path.
            text (str): Content.
        """
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def append(self, path: str, text: str) -> None:
        """Append to one file.

        Args:
            path (str): Repository-relative path.
            text (str): Appended content.
        """
        self.write(path, (self.root / path).read_text(encoding="utf-8") + text)

    def manifest(self, path: str, name: str, dependencies: dict[str, str]) -> None:
        """Write a standalone manifest with path dependencies.

        Args:
            path (str): Package directory.
            name (str): Package name.
            dependencies (dict[str, str]): Relative path of each dependency.
        """
        lines = ["[workspace]", "[package]", f'name = "{name}"', 'version = "0.1.0"']
        lines += ['edition = "2024"', "[dependencies]"]
        lines += [f'{key} = {{ path = "{value}" }}' for key, value in dependencies.items()]
        self.write(f"{path}/Cargo.toml", "\n".join(lines) + "\n")

    def violations(self) -> list[str]:
        """Lock every workspace offline and run the gate.

        Returns:
            list[str]: Rendered violations.
        """
        for manifest in self.root.glob("*/**/Cargo.toml"):
            if "target" not in manifest.parts:
                subprocess.run(
                    ["cargo", "generate-lockfile", "--offline", "--manifest-path", str(manifest)],
                    check=True,
                    capture_output=True,
                )
        return [str(item) for item in architecture_gate.ArchitectureGate(self.root).run()]


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    """Provide a conforming repository.

    Args:
        tmp_path (Path): Pytest temporary directory.

    Returns:
        Repository: Fresh repository.
    """
    return Repository(tmp_path)


def test_conforming_repository_passes(repository: Repository) -> None:
    """The declared dependencies, exception and boundary are accepted."""
    assert repository.violations() == []


@pytest.mark.parametrize(("name", "path"), [("rko-cli", CLI), ("rko-demo", PROBLEM)])
def test_core_cannot_depend_on_cli_or_problem(repository: Repository, name: str, path: str) -> None:
    """Both directions of dependency report the source, target, rule and file."""
    repository.write(f"{CLI}/src/lib.rs", "//! CLI library.\n")
    if path == PROBLEM:
        repository.manifest(PROBLEM, "rko-demo", {})
        repository.write(VERIFY, "//! Verifier.\n")
    repository.manifest(CORE, "rko-core", {name: f"../../../{path}"})
    found = repository.violations()
    expected = f"source={CORE} target={path} file={CORE}/Cargo.toml"
    assert f"rule=layer-direction {expected}" in found


@pytest.mark.parametrize("module", ["decoder", "objective"])
def test_verifier_cannot_use_decoder_or_objective(repository: Repository, module: str) -> None:
    """The compiler rejects any path from the verifier into a module outside its boundary."""
    function = {"decoder": "decode", "objective": "score"}[module]
    repository.append(VERIFY, f"/// Reuses.\npub fn reuse() {{ crate::{module}::{function}() }}\n")
    found = repository.violations()
    assert [item for item in found if item.startswith("rule=verifier-independence")] == found
    assert found and module in found[0] and f"file={VERIFY}:" in found[0]


def test_verifier_cannot_include_the_decoder_source(repository: Repository) -> None:
    """Textual inclusion compiles, so the dep-info of the boundary crate has to catch it."""
    repository.append(VERIFY, '/// Copy.\npub const COPY: &str = include_str!("decoder.rs");\n')
    decoder = f"{PROBLEM}/src/decoder.rs"
    assert repository.violations() == [
        f"rule=verifier-independence source={PROBLEM} target={decoder} file={decoder}"
    ]


def test_unauthorized_dependency_and_package_fail(repository: Repository) -> None:
    """A new crate and an edge to it both need a reviewed contract entry."""
    repository.manifest("extra", "extra", {})
    repository.write("extra/src/lib.rs", "//! Extra.\n")
    repository.manifest(CORE, "rko-core", {"extra": "../../../extra"})
    found = repository.violations()
    edge = f"source={CORE} target=normal extra path:extra file={CORE}/Cargo.toml"
    assert f"rule=unauthorized-dependency {edge}" in found
    assert "rule=undeclared-package source=extra target=extra file=extra/Cargo.toml" in found


def test_product_cannot_reach_research_by_dependency(repository: Repository) -> None:
    """A dependency on an isolated layer fails as broken research isolation."""
    repository.manifest(CLI, "rko-cli", {"reference": "../../../research/reference"})
    found = repository.violations()
    edge = f"source={CLI} target={RESEARCH} file={CLI}/Cargo.toml"
    assert f"rule=research-isolation {edge}" in found


def test_no_exception_authorizes_research_sources(repository: Repository) -> None:
    """Listing a research file as an exception does not admit it into a product build."""
    file = f"{RESEARCH}/src/lib.rs"
    repository.append(
        f"{CORE}/src/lib.rs",
        f'/// Leak.\npub const LEAK: &str = include_str!("../../../../{file}");\n',
    )
    repository.append(
        "architecture.toml",
        f'[[exception]]\npackage = "{CORE}"\nreason = "Not allowed."\nfiles = ["{file}"]\n',
    )
    assert f"rule=research-isolation source={CORE} target={file} file={file}" in (
        repository.violations()
    )


def test_source_of_another_package_needs_an_exception(repository: Repository) -> None:
    """A `#[path]` module taken from a problem package is not a Cargo edge but still fails."""
    repository.append(
        f"{CORE}/src/lib.rs",
        '#[path = "../../../../examples/native-demo/src/decoder.rs"]\nmod decoder;\n',
    )
    file = f"{PROBLEM}/src/decoder.rs"
    assert repository.violations() == [
        f"rule=unauthorized-source source={CORE} target={file} file={file}"
    ]


def test_unused_allowances_and_exceptions_fail(repository: Repository) -> None:
    """The contract ratchets: what nothing uses has to be deleted."""
    repository.write(f"{CLI}/src/main.rs", "//! CLI.\nfn main() {}\n")
    repository.manifest(RESEARCH, "reference", {})
    assert repository.violations() == [
        f"rule=stale-allowance source={RESEARCH} target=normal rko-core path:{CORE} "
        "file=architecture.toml",
        f"rule=stale-exception source={CLI} target={PROBLEM}/src/decoder.rs file=architecture.toml",
    ]


def test_exception_without_a_reason_is_rejected(repository: Repository) -> None:
    """A reviewed exception states why it exists."""
    repository.append(
        "architecture.toml", f'[[exception]]\npackage = "{CORE}"\nreason = " "\nfiles = []\n'
    )
    with pytest.raises(RuntimeError, match="reason"):
        repository.violations()


def test_stale_lock_file_stops_the_gate(repository: Repository) -> None:
    """Dependencies are read from the locked graph only."""
    repository.violations()
    repository.manifest(CLI, "rko-cli", {"rko-core": "../rko-core"})
    with pytest.raises(RuntimeError, match="cargo metadata"):
        architecture_gate.ArchitectureGate(repository.root).run()


def test_committed_contract_keeps_its_invariants() -> None:
    """Loosening a layer or dropping a boundary takes a test change as well as a contract one."""
    contract = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "architecture.toml").read_text(encoding="utf-8")
    )
    layers = contract["layers"]
    assert layers["core"]["may_depend_on"] == [] and layers["cli"]["may_depend_on"] == []
    assert layers["research"]["isolated"] and layers["benchmark"]["isolated"]
    assert layers["problem"]["module_boundaries"]
    boundaries = {item["rule"]: set(item["modules"]) for item in contract["boundary"]}
    assert boundaries["verifier-independence"] == {"input", "instance", "verify"}
    assert boundaries["decoder-independence"] == {"input", "instance", "decoder"}
    assert boundaries["objective-independence"] == {"input", "instance", "verify", "objective"}
    assert boundaries["reader-independence"] == {"input", "instance"}
