"""Contract tests for the Rust function ratchet.

Covers diagnostic parsing, test-path exclusion, function naming, and the allowance rule that lets
recorded debt stay but never grow.
"""

from __future__ import annotations

import json
import pytest
from pathlib import Path
from tools import rust_function_gate
from tools.rust_function_gate import RustFunctionGate


def _diagnostic(code: str, file_name: str, line: int, value: int, limit: int) -> str:
    """Build one Cargo JSON compiler-message line for a Clippy function lint.

    Args:
        code (str): Lint code such as `clippy::too_many_lines`.
        file_name (str): Repository-relative path reported in the primary span.
        line (int): One-based line of the primary span.
        value (int): Measured value shown in the diagnostic text.
        limit (int): Threshold shown in the diagnostic text.

    Returns:
        str: One JSON object serialized as a line of Cargo output.
    """
    message = {
        "message": f"this function has a value of ({value}/{limit})",
        "code": {"code": code},
        "spans": [{"file_name": file_name, "line_start": line, "is_primary": True}],
    }
    return json.dumps({"reason": "compiler-message", "message": message})


def test_measure_keys_each_function_by_path_and_name() -> None:
    """Each diagnostic is attributed to the function declared above its primary span."""
    source = "fn small() {}\n\npub fn heavy(a: u8) {\n    let x = 1;\n}\n"
    output = _diagnostic("clippy::too_many_lines", "src/lib.rs", 3, 129, 100)

    measured = RustFunctionGate(Path(".")).measure(output, {"src/lib.rs": source})

    assert measured == {"src/lib.rs::heavy": {"too_many_lines": 129}}


def test_measure_keeps_largest_value_per_metric() -> None:
    """Duplicate diagnostics for one function, such as lib and test builds, keep the maximum."""
    source = "fn f() {}\n"
    output = "\n".join(
        [
            _diagnostic("clippy::cognitive_complexity", "src/a.rs", 1, 13, 10),
            _diagnostic("clippy::cognitive_complexity", "src/a.rs", 1, 15, 10),
        ]
    )

    measured = RustFunctionGate(Path(".")).measure(output, {"src/a.rs": source})

    assert measured == {"src/a.rs::f": {"cognitive_complexity": 15}}


@pytest.mark.parametrize(
    "path", ["src/tests.rs", "src/program/tests/runtime.rs", "src/decoder/tests_slice2.rs"]
)
def test_test_sources_are_excluded(path: str) -> None:
    """Test modules are not measured, matching the Python structure gate."""
    output = _diagnostic("clippy::too_many_arguments", path, 1, 7, 6)

    assert RustFunctionGate(Path(".")).measure(output, {path: "fn f() {}\n"}) == {}


def test_unrelated_lints_are_ignored() -> None:
    """Diagnostics from other Clippy lints do not enter the ratchet."""
    output = _diagnostic("clippy::needless_return", "src/a.rs", 1, 1, 1)

    assert RustFunctionGate(Path(".")).measure(output, {"src/a.rs": "fn f() {}\n"}) == {}


def test_function_name_returns_none_without_declaration() -> None:
    """A diagnostic outside any nearby declaration is not attributed to a function."""
    assert rust_function_gate.function_name("const X: u8 = 1;\n", 1) is None


def test_violations_allow_recorded_debt_but_reject_growth() -> None:
    """Recorded debt passes at its value and fails once it grows."""
    gate = RustFunctionGate(Path("."))
    baseline = {"src/a.rs::f": {"too_many_lines": 120}}

    assert gate.violations({"src/a.rs::f": {"too_many_lines": 120}}, baseline) == []
    assert gate.violations({"src/a.rs::f": {"too_many_lines": 121}}, baseline) == [
        "src/a.rs::f: too_many_lines 121 > allowed 120"
    ]


def test_violations_reject_new_function_above_limit() -> None:
    """A function absent from the baseline is limited by the configured threshold."""
    gate = RustFunctionGate(Path("."))

    assert gate.violations({"src/b.rs::g": {"too_many_arguments": 7}}, {}) == [
        "src/b.rs::g: too_many_arguments 7 > allowed 6"
    ]


def test_write_baseline_round_trips_through_load(tmp_path: Path) -> None:
    """A written baseline is read back as the same functions and values."""
    gate = RustFunctionGate(tmp_path)
    measured = {"src/a.rs::f": {"cognitive_complexity": 13}}

    gate.write_baseline(measured)

    assert gate.load_baseline() == measured


def test_missing_baseline_means_no_allowed_debt(tmp_path: Path) -> None:
    """Without a baseline file every measurement is held to the limits."""
    assert RustFunctionGate(tmp_path).load_baseline() == {}
