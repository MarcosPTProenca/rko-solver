"""Contract tests for the explanatory-comment gate.

Covers diff parsing, Python comment detection with pragma allowance, and Rust line and block
comment detection that keeps doc comments and ignores comment markers inside strings.
"""

from __future__ import annotations

import pytest
from tools import comment_gate


def test_parse_added_lines_maps_hunks_to_new_line_numbers() -> None:
    """Added lines are reported with their new-side numbers and removed lines are skipped."""
    diff = (
        "+++ b/src/a.py\n"
        "@@ -3,1 +3,2 @@\n"
        "-old\n"
        "+first\n"
        "+second\n"
        "+++ b/src/b.rs\n"
        "@@ -10,0 +11 @@\n"
        "+let x = 1;\n"
    )

    assert comment_gate.parse_added_lines(diff) == {"src/a.py": {3, 4}, "src/b.rs": {11}}


def test_python_comment_on_added_line_is_reported() -> None:
    """A plain Python comment on an added line is a violation."""
    source = "x = 1\n# restates the assignment\n"

    assert comment_gate.python_violations(source, {2}) == [(2, "# restates the assignment")]


def test_python_comment_on_unchanged_line_is_ignored() -> None:
    """Comments that predate the change are not measured."""
    source = "x = 1\n# old comment\n"

    assert comment_gate.python_violations(source, {1}) == []


@pytest.mark.parametrize(
    "comment",
    ["# noqa: E501", "# type: ignore[attr-defined]", "# pragma: no cover", "# nosec B101"],
)
def test_python_tool_pragmas_are_allowed(comment: str) -> None:
    """Tool directives keep working because they are not explanatory comments."""
    assert comment_gate.python_violations(f"x = 1  {comment}\n", {1}) == []


def test_python_shebang_on_first_line_is_allowed() -> None:
    """The interpreter line of an executable script is not an explanatory comment."""
    source = "#!/usr/bin/env python3\nx = 1\n"

    assert comment_gate.python_violations(source, {1}) == []


def test_python_docstrings_are_not_comments() -> None:
    """Docstrings are required by project rules and never trigger the gate."""
    source = 'def f() -> None:\n    """Does nothing."""\n'

    assert comment_gate.python_violations(source, {1, 2}) == []


@pytest.mark.parametrize(
    "line",
    ["    let x = 1; // why", "// standalone note", "/* block note */ let y = 2;"],
)
def test_rust_plain_comments_are_reported(line: str) -> None:
    """Line and block comments that are not doc comments are violations."""
    assert comment_gate.rust_violations(line + "\n", {1}) == [(1, line.strip())]


@pytest.mark.parametrize("line", ["/// Documented item.", "//! Module header."])
def test_rust_doc_comments_are_allowed(line: str) -> None:
    """Rustdoc lines required by the project are allowed."""
    assert comment_gate.rust_violations(line + "\n", {1}) == []


def test_rust_comment_markers_inside_strings_are_ignored() -> None:
    """A URL or `//` inside a string literal is code, not a comment."""
    line = 'let url = "https://example.com/a//b";'

    assert comment_gate.rust_violations(line + "\n", {1}) == []
