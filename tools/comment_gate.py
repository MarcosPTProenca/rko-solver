#!/usr/bin/env python3
"""Reject explanatory comments added to Python and Rust sources.

Objective:
- Keep source files free of comments that restate code or narrate changes.

Technical approach:
- Read the added line numbers of each changed source file from a base-to-HEAD diff.
- Python: tokenize the HEAD revision and flag COMMENT tokens on added lines, except tool pragmas.
- Rust: flag line comments (`//`) and block comments (`/*`) on added lines, keeping doc comments
  (`///`, `//!`) that the project requires.

Flow (pseudocode):
1. Run `git diff -U0 BASE...HEAD` restricted to `.py` and `.rs` paths.
2. Map every added line to its new line number per file.
3. For each file, read HEAD content and find forbidden comments on added lines.
4. Print every violation and return one when any exists.

Important criteria:
- Doc comments and docstrings are allowed; the project requires them.
- Python pragmas (`noqa`, `type: ignore`, and similar) are allowed.
- Rust detection ignores `//` and `/*` inside string literals on a single line.
- Without a base revision the check is skipped unless `--require-base` is given.

Inputs/Outputs:
- Input: repository root, base revision, and `--require-base`.
- Output: zero on success; one when a forbidden comment or a comparison error exists.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import tokenize
from collections.abc import Mapping
from pathlib import Path

PYTHON_SUFFIX = ".py"
RUST_SUFFIX = ".rs"
PYTHON_PRAGMAS = (
    "noqa",
    "type: ignore",
    "pragma:",
    "nosec",
    "pylint:",
    "pyright:",
    "ruff:",
    "fmt:",
    "isort:",
)
RUST_DOC_PREFIXES = ("///", "//!")
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run one Git command from the selected repository root.

    Args:
        root (Path): Repository directory used as the command working directory.
        *args (str): Git subcommand and arguments.

    Returns:
        subprocess.CompletedProcess[str]: Captured command result.

    Raises:
        OSError: If the Git executable cannot be started.
    """
    return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=False)


def base_ref(environ: Mapping[str, str] | None = None) -> str:
    """Read the comparison base revision from the environment.

    Args:
        environ (Mapping[str, str] | None): Optional environment mapping; defaults to os.environ.

    Returns:
        str: Base revision from BASE_REF, or an empty string when unset.
    """
    env = dict(os.environ if environ is None else environ)
    return env.get("BASE_REF", "")


def parse_added_lines(diff: str) -> dict[str, set[int]]:
    """Map each file in a zero-context unified diff to its added line numbers.

    Args:
        diff (str): Output of `git diff -U0` with `+++ b/<path>` headers and hunk markers.

    Returns:
        dict[str, set[int]]: Repository-relative path to the set of added new-side line numbers.
    """
    added: dict[str, set[int]] = {}
    path = ""
    line_no = 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].removeprefix("b/")
            added.setdefault(path, set())
            continue
        match = HUNK_HEADER.match(raw)
        if match:
            line_no = int(match.group(1))
            continue
        if raw.startswith("+") and path:
            added[path].add(line_no)
            line_no += 1
    return {name: lines for name, lines in added.items() if lines}


def python_violations(source: str, added: set[int]) -> list[tuple[int, str]]:
    """List explanatory Python comments located on added lines.

    Args:
        source (str): Full Python source text of the file at HEAD.
        added (set[int]): One-based line numbers introduced by the change.

    Returns:
        list[tuple[int, str]]: Line number and comment text for each forbidden comment.

    Raises:
        tokenize.TokenError: If the source cannot be tokenized.
        SyntaxError: If the tokenizer detects inconsistent indentation.
    """
    found: list[tuple[int, str]] = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type != tokenize.COMMENT or token.start[0] not in added:
            continue
        text = token.string.lstrip("#").strip()
        if text.lower().startswith(PYTHON_PRAGMAS):
            continue
        found.append((token.start[0], token.string))
    return found


def _rust_comment_start(line: str) -> int | None:
    """Locate a line or block comment outside string literals on one Rust line.

    Args:
        line (str): One source line of Rust code.

    Returns:
        int | None: Column of the comment opener, or None when the line has no comment.
    """
    in_string = False
    index = 0
    while index < len(line):
        char = line[index]
        if char == '"' and (index == 0 or line[index - 1] != "\\"):
            in_string = not in_string
        elif not in_string:
            if line.startswith(RUST_DOC_PREFIXES, index):
                return None
            if line.startswith(("//", "/*"), index):
                return index
        index += 1
    return None


def rust_violations(source: str, added: set[int]) -> list[tuple[int, str]]:
    """List non-doc Rust comments located on added lines.

    Args:
        source (str): Full Rust source text of the file at HEAD.
        added (set[int]): One-based line numbers introduced by the change.

    Returns:
        list[tuple[int, str]]: Line number and stripped text for each forbidden comment.

    Raises:
        None: Malformed Rust is reported as text matches, never as an exception.
    """
    found: list[tuple[int, str]] = []
    for number, line in enumerate(source.splitlines(), start=1):
        if number not in added:
            continue
        if _rust_comment_start(line) is not None:
            found.append((number, line.strip()))
    return found


def comment_violations(root: Path, base: str) -> list[str]:
    """Collect forbidden comments added between a base revision and HEAD.

    Args:
        root (Path): Repository directory to inspect.
        base (str): Git revision used as the left side of the three-dot diff.

    Returns:
        list[str]: Sorted `path:line: text` entries for every forbidden comment.

    Raises:
        ValueError: If the Git diff or a file read at HEAD fails.
    """
    result = _git(root, "diff", "-U0", "--no-ext-diff", f"{base}...HEAD", "--", "*.py", "*.rs")
    if result.returncode != 0:
        raise ValueError(f"cannot compare {base}...HEAD: {result.stderr.strip()}")
    problems: list[str] = []
    for path, lines in sorted(parse_added_lines(result.stdout).items()):
        shown = _git(root, "show", f"HEAD:{path}")
        if shown.returncode != 0:
            raise ValueError(f"cannot read HEAD:{path}: {shown.stderr.strip()}")
        try:
            if path.endswith(PYTHON_SUFFIX):
                hits = python_violations(shown.stdout, lines)
            elif path.endswith(RUST_SUFFIX):
                hits = rust_violations(shown.stdout, lines)
            else:
                continue
        except (tokenize.TokenError, SyntaxError) as error:
            raise ValueError(f"cannot tokenize {path}: {error}") from error
        problems.extend(f"{path}:{number}: {text}" for number, text in hits)
    return problems


def main() -> int:
    """Run the comment gate and return the command exit status.

    Returns:
        int: Zero when no forbidden comment is added or the check is skipped; one otherwise.

    Raises:
        SystemExit: If command-line arguments are invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base-ref", default=base_ref())
    parser.add_argument("--require-base", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()

    if not args.base_ref:
        if args.require_base:
            print("Comment gate failed: base reference is required; provide BASE_REF")
            return 1
        print("Comment gate: skipped (no base reference)")
        return 0

    try:
        problems = comment_violations(root, args.base_ref)
    except ValueError as error:
        print(f"Comment gate failed: {error}")
        return 1

    if problems:
        print(
            "Comment gate failed: added comments are forbidden. Remove them and let names, "
            "types and docstrings carry the meaning:\n- " + "\n- ".join(problems)
        )
        return 1

    print("Comment gate: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
