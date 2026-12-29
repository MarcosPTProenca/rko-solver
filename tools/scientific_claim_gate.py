#!/usr/bin/env python3
"""Require an explicit scientific-claim declaration in pull request descriptions.

Objective:
- Stop a pull request from making a performance, quality or promotion claim without naming the
  committed protocol, experiment script, table, plot and LaTeX report that support it.

Technical approach:
- Read the pull request body from a file or the PR_BODY environment variable.
- Ignore fenced code blocks, so templates and examples never count as declarations.
- Require exactly one `Scientific claim: none|yes` line. A `yes` claim must name one artifact of
  each kind, and each named path must be a file inside the repository with the expected suffix.

Flow (pseudocode):
1. Read the body and drop fenced code blocks.
2. Parse the single declaration; a missing, repeated or malformed declaration is an error.
3. For a `yes` claim, check every declared artifact path against the repository root.
4. Print every violation and return one when any exists.

Important criteria:
- The gate is a presence check. It cannot detect an undeclared claim, verify that a protocol was
  committed before its results, or judge whether a table matches its raw rows.
- Technical, documentation and CI pull requests declare `none` and pass without artifacts.
- Declared paths must be relative, must not contain parent references and must resolve inside the
  repository root.

Inputs/Outputs:
- Input: repository root, optional body file, and the PR_BODY environment variable.
- Output: zero when the declaration and its artifacts are valid; one otherwise.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

DECLARATION = re.compile(r"^Scientific claim: (none|yes)$")
ARTIFACT_LINE = re.compile(r"^(Protocol|Experiment|Table|Plot|Report): (\S+)$")
ARTIFACT_SUFFIXES: dict[str, tuple[str, ...]] = {
    "Protocol": (".md",),
    "Experiment": (".py",),
    "Table": (".csv", ".md"),
    "Plot": (".png", ".svg", ".pdf"),
    "Report": (".tex",),
}
FENCE = re.compile(r"^\s*(```|~~~)")
BODY_ENVIRONMENT = "PR_BODY"


@dataclass(frozen=True)
class Declaration:
    """Parsed scientific-claim declaration of one pull request body.

    Attributes:
        claim (str): Either `none` or `yes`.
        artifacts (dict[str, str]): Declared artifact path for each required kind.
    """

    claim: str
    artifacts: dict[str, str] = field(default_factory=dict)


def visible_lines(body: str) -> list[str]:
    """Return the stripped lines of a body that are outside fenced code blocks.

    Args:
        body (str): Full pull request description.

    Returns:
        list[str]: Stripped lines in order, without the contents of fenced blocks.
    """
    lines: list[str] = []
    fenced = False
    for raw in body.splitlines():
        if FENCE.match(raw):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(raw.strip())
    return lines


def _collect_artifacts(lines: list[str]) -> dict[str, str]:
    """Collect the artifact lines of a body, rejecting malformed or repeated kinds.

    Args:
        lines (list[str]): Visible lines of the pull request description.

    Returns:
        dict[str, str]: Declared path for each artifact kind present.

    Raises:
        ValueError: If an artifact line is malformed or a kind appears more than once.
    """
    artifacts: dict[str, str] = {}
    for line in lines:
        kind = line.split(":", 1)[0]
        if kind not in ARTIFACT_SUFFIXES:
            continue
        match = ARTIFACT_LINE.match(line)
        if match is None or kind in artifacts:
            raise ValueError(f"malformed or repeated '{kind}' artifact line: {line}")
        artifacts[kind] = match.group(2)
    return artifacts


def _check_artifact_set(claim: str, artifacts: dict[str, str]) -> None:
    """Check that the artifact lines match the declared claim.

    Args:
        claim (str): Either `none` or `yes`.
        artifacts (dict[str, str]): Declared artifact paths by kind.

    Raises:
        ValueError: If `none` lists artifacts, or `yes` omits one of the required kinds.
    """
    if claim == "none" and artifacts:
        raise ValueError("'Scientific claim: none' must not list artifacts")
    missing = sorted(set(ARTIFACT_SUFFIXES) - set(artifacts))
    if claim == "yes" and missing:
        raise ValueError(f"'Scientific claim: yes' requires artifacts: {', '.join(missing)}")


def parse_declaration(body: str) -> Declaration:
    """Parse the single scientific-claim declaration of a pull request body.

    Args:
        body (str): Full pull request description.

    Returns:
        Declaration: The declared claim and, for `yes`, its artifact paths.

    Raises:
        ValueError: If the declaration is missing, repeated, malformed, or inconsistent with its
            artifact lines.
    """
    lines = visible_lines(body)
    claims = [match.group(1) for line in lines if (match := DECLARATION.match(line))]
    if not claims:
        raise ValueError("missing 'Scientific claim: none|yes' declaration outside code blocks")
    if len(claims) > 1:
        raise ValueError("the scientific-claim declaration appears more than once")
    artifacts = _collect_artifacts(lines)
    _check_artifact_set(claims[0], artifacts)
    return Declaration(claim=claims[0], artifacts=artifacts)


def _path_violation(base: Path, kind: str, declared: str) -> str | None:
    """Describe why one declared artifact path is unacceptable, if it is.

    Args:
        base (Path): Resolved repository root.
        kind (str): Artifact kind, such as `Table`.
        declared (str): Path written in the pull request body.

    Returns:
        str | None: The violation message, or None when the path is an acceptable file.
    """
    relative = Path(declared)
    if relative.is_absolute() or ".." in relative.parts or "\\" in declared:
        return f"{kind}: path must be relative and stay in the repository: {declared}"
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        return f"{kind}: path escapes the repository: {declared}"
    if not target.is_file():
        return f"{kind}: file does not exist: {declared}"
    if target.suffix not in ARTIFACT_SUFFIXES[kind]:
        expected = ", ".join(ARTIFACT_SUFFIXES[kind])
        return f"{kind}: expected one of {expected}: {declared}"
    return None


def artifact_violations(root: Path, declaration: Declaration) -> list[str]:
    """Check that every declared artifact is an existing repository file of the expected kind.

    Args:
        root (Path): Repository root that declared paths must stay inside.
        declaration (Declaration): Parsed declaration to check.

    Returns:
        list[str]: One message per violation; empty when the claim is `none` or all artifacts pass.
    """
    base = root.resolve()
    violations = [
        _path_violation(base, kind, declared)
        for kind, declared in sorted(declaration.artifacts.items())
    ]
    return [violation for violation in violations if violation is not None]


def read_body(body_file: Path | None, environ: Mapping[str, str] | None = None) -> str:
    """Read the pull request body from a file, or from the PR_BODY environment variable.

    Args:
        body_file (Path | None): Optional body file, preferred over the environment variable.
        environ (Mapping[str, str] | None): Optional environment mapping; defaults to os.environ.

    Returns:
        str: The pull request description, possibly empty.

    Raises:
        ValueError: If neither a body file nor the PR_BODY variable is provided.
        OSError: If the body file cannot be read.
    """
    if body_file is not None:
        return body_file.read_text(encoding="utf-8")
    source = os.environ if environ is None else environ
    if BODY_ENVIRONMENT not in source:
        raise ValueError(f"no pull request body: pass --body-file or set {BODY_ENVIRONMENT}")
    return source[BODY_ENVIRONMENT]


def main() -> int:
    """Run the scientific-claim gate from the command line.

    Returns:
        int: Zero when the declaration and its artifacts are valid; one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--body-file", type=Path, default=None)
    args = parser.parse_args()
    try:
        declaration = parse_declaration(read_body(args.body_file))
    except (OSError, ValueError) as error:
        print(f"scientific claim gate: {error}")
        return 1
    violations = artifact_violations(args.root, declaration)
    for violation in violations:
        print(f"scientific claim gate: {violation}")
    if violations:
        return 1
    print(f"scientific claim gate: 'Scientific claim: {declaration.claim}' is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
