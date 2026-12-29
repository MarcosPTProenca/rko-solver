"""Contract tests for the scientific-claim declaration gate.

Covers declaration parsing outside code blocks, the none and yes branches, artifact path and
suffix checks inside a temporary repository, and the command-line exit status.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from tools import scientific_claim_gate

ARTIFACT_FILES = {
    "docs/protocol.md": "protocol",
    "benchmarks/run.py": "print()",
    "benchmarks/table.csv": "a,b",
    "benchmarks/plot.svg": "<svg/>",
    "benchmarks/report.tex": "\\documentclass{article}",
}
YES_BODY = """Scientific claim: yes
Protocol: docs/protocol.md
Experiment: benchmarks/run.py
Table: benchmarks/table.csv
Plot: benchmarks/plot.svg
Report: benchmarks/report.tex
"""


def _write_repository(root: Path) -> None:
    """Create the artifact files of a valid qualification in a temporary repository.

    Args:
        root (Path): Temporary repository root.
    """
    for name, content in ARTIFACT_FILES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def test_none_declaration_passes_without_artifacts(tmp_path: Path) -> None:
    """A technical PR that declares no claim needs no artifacts.

    Args:
        tmp_path (Path): Temporary repository root.
    """
    declaration = scientific_claim_gate.parse_declaration("Fixes a typo.\n\nScientific claim: none")
    assert declaration.claim == "none"
    assert scientific_claim_gate.artifact_violations(tmp_path, declaration) == []


def test_missing_declaration_is_rejected() -> None:
    """A body without any declaration line cannot pass silently."""
    with pytest.raises(ValueError, match="missing"):
        scientific_claim_gate.parse_declaration("Only a summary.")


def test_repeated_declaration_is_rejected() -> None:
    """Two declarations are ambiguous and must fail."""
    with pytest.raises(ValueError, match="more than once"):
        scientific_claim_gate.parse_declaration("Scientific claim: none\nScientific claim: yes")


def test_placeholder_declaration_is_rejected() -> None:
    """A template line that keeps its placeholder does not count as a declaration."""
    with pytest.raises(ValueError, match="missing"):
        scientific_claim_gate.parse_declaration("Scientific claim: <none | yes>")


def test_declaration_inside_fenced_block_is_ignored() -> None:
    """Examples in code blocks never satisfy or repeat the declaration."""
    body = "```text\nScientific claim: yes\n```\n\nScientific claim: none"
    assert scientific_claim_gate.parse_declaration(body).claim == "none"


@pytest.mark.parametrize(
    "body",
    [
        "Scientific claim: none\nReport: see the CI logs for details.",
        "Scientific claim: none\nExperiment: none",
        "Scientific claim: none\nTable: benchmarks/table.csv",
    ],
)
def test_none_ignores_artifact_like_lines(body: str) -> None:
    """A `none` claim never parses artifact lines, so prose that starts with a kind name passes.

    Args:
        body (str): Pull request body with a `none` declaration and artifact-like prose.
    """
    declaration = scientific_claim_gate.parse_declaration(body)
    assert declaration == scientific_claim_gate.Declaration(claim="none")


def test_yes_requires_every_artifact_kind() -> None:
    """A claim without its report or plot is incomplete."""
    body = "Scientific claim: yes\nTable: benchmarks/table.csv"
    with pytest.raises(ValueError, match="requires artifacts"):
        scientific_claim_gate.parse_declaration(body)


def test_malformed_artifact_line_is_rejected() -> None:
    """A placeholder path with spaces is not an artifact declaration."""
    body = YES_BODY.replace("Table: benchmarks/table.csv", "Table: <committed table, .csv>")
    with pytest.raises(ValueError, match="malformed"):
        scientific_claim_gate.parse_declaration(body)


def test_complete_yes_declaration_passes(tmp_path: Path) -> None:
    """Every declared artifact that exists with its expected suffix satisfies the gate.

    Args:
        tmp_path (Path): Temporary repository root.
    """
    _write_repository(tmp_path)
    declaration = scientific_claim_gate.parse_declaration(YES_BODY)
    assert scientific_claim_gate.artifact_violations(tmp_path, declaration) == []


def test_missing_artifact_file_is_reported(tmp_path: Path) -> None:
    """A declared table that was never committed is a violation.

    Args:
        tmp_path (Path): Temporary repository root.
    """
    _write_repository(tmp_path)
    (tmp_path / "benchmarks/table.csv").unlink()
    declaration = scientific_claim_gate.parse_declaration(YES_BODY)
    violations = scientific_claim_gate.artifact_violations(tmp_path, declaration)
    assert violations == ["Table: file does not exist: benchmarks/table.csv"]


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("/etc/passwd", "must be relative"),
        ("../outside.csv", "must be relative"),
        ("benchmarks\\table.csv", "must be relative"),
    ],
)
def test_paths_outside_the_repository_are_rejected(
    tmp_path: Path, declared: str, expected: str
) -> None:
    """Absolute, parent-relative and backslash paths cannot point outside the repository.

    Args:
        tmp_path (Path): Temporary repository root.
        declared (str): Hostile or malformed path.
        expected (str): Fragment of the expected violation message.
    """
    body = YES_BODY.replace("Table: benchmarks/table.csv", f"Table: {declared}")
    declaration = scientific_claim_gate.parse_declaration(body)
    violations = scientific_claim_gate.artifact_violations(tmp_path, declaration)
    assert any(expected in violation for violation in violations)


def test_wrong_suffix_is_reported(tmp_path: Path) -> None:
    """A plot must be an image or vector file, not a Python script.

    Args:
        tmp_path (Path): Temporary repository root.
    """
    _write_repository(tmp_path)
    body = YES_BODY.replace("Plot: benchmarks/plot.svg", "Plot: benchmarks/run.py")
    declaration = scientific_claim_gate.parse_declaration(body)
    violations = scientific_claim_gate.artifact_violations(tmp_path, declaration)
    assert violations == ["Plot: expected one of .png, .svg, .pdf: benchmarks/run.py"]


def test_main_reads_body_file_and_sets_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command line fails on a missing declaration and passes on a complete one.

    Args:
        tmp_path (Path): Temporary repository root.
        monkeypatch (pytest.MonkeyPatch): Fixture used to set command-line arguments.
    """
    _write_repository(tmp_path)
    body = tmp_path / "body.md"
    monkeypatch.setattr(
        "sys.argv", ["scientific_claim_gate.py", "--root", str(tmp_path), "--body-file", str(body)]
    )
    body.write_text("No declaration here.", encoding="utf-8")
    assert scientific_claim_gate.main() == 1
    body.write_text(YES_BODY, encoding="utf-8")
    assert scientific_claim_gate.main() == 0


def test_read_body_requires_a_source() -> None:
    """Without a file or the PR_BODY variable the gate cannot read a body."""
    with pytest.raises(ValueError, match="PR_BODY"):
        scientific_claim_gate.read_body(None, environ={})


def test_read_body_uses_environment_variable() -> None:
    """The CI job passes the pull request body through the PR_BODY variable."""
    body = scientific_claim_gate.read_body(None, environ={"PR_BODY": "Scientific claim: none"})
    assert body == "Scientific claim: none"
