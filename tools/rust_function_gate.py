#!/usr/bin/env python3
"""Rust function size and complexity ratchet built on Clippy diagnostics.

Objective:
- Keep Rust functions within the same complexity, length and parameter limits used for Python,
  without a second parser, and let recorded legacy debt shrink but never grow.

Technical approach:
- Run `cargo clippy --message-format=json` with the repository lint configuration in
  `tools/rust-clippy/clippy.toml` and the three function lints enabled.
- Keep only primary spans in non-test Rust files, and recover the enclosing function name from
  the first `fn` declaration at or above the reported line.
- Compare each measured value with `max(limit, baselined value)` from
  `.quality/rust-function-baseline.json`.

Flow (pseudocode):
1. Run Clippy in JSON mode with the project thresholds.
2. For each compiler message whose code is a tracked lint, keep the primary span and its value.
3. Name the function, key the measurement as `path::name`, and keep the largest value per lint.
4. Report every value above its allowance, or rewrite the baseline when requested.

Important criteria:
- A missing baseline means no legacy debt is allowed.
- Test sources are excluded, mirroring the Python structure gate.
- Functions with the same name in one file share a key and are measured by their largest value.

Inputs/Outputs:
- Input: repository root, optional `--write-baseline`.
- Output: zero when every function is within its allowance; one otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LINTS = {
    "clippy::cognitive_complexity": "cognitive_complexity",
    "clippy::too_many_lines": "too_many_lines",
    "clippy::too_many_arguments": "too_many_arguments",
}
LIMITS = {"cognitive_complexity": 10, "too_many_lines": 100, "too_many_arguments": 6}
CLIPPY_FLAGS = [
    "-W",
    "clippy::cognitive_complexity",
    "-W",
    "clippy::too_many_lines",
    "-W",
    "clippy::too_many_arguments",
]
CONFIG_DIR = Path("tools") / "rust-clippy"
BASELINE = Path(".quality") / "rust-function-baseline.json"
FN_DECLARATION = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")
MEASURED_VALUE = re.compile(r"\((\d+)/\d+\)")
TEST_STEM = re.compile(r"(^|_)tests?($|_)")
SEARCH_DEPTH = 6


def is_test(path: str) -> bool:
    """Decide whether a Rust source path belongs to test code.

    Args:
        path (str): Repository-relative path reported by Clippy.

    Returns:
        bool: True when a directory is named `tests`/`test` or the file stem marks a test module.
    """
    candidate = Path(path)
    return bool({"tests", "test"} & set(candidate.parts)) or bool(TEST_STEM.search(candidate.stem))


def function_name(source: str, line: int) -> str | None:
    """Find the function declared at or just above a one-based source line.

    Args:
        source (str): Full text of the Rust file.
        line (int): One-based line reported by the diagnostic.

    Returns:
        str | None: Function identifier, or None when no declaration is found nearby.
    """
    lines = source.splitlines()
    for index in range(min(line, len(lines)) - 1, max(-1, line - 1 - SEARCH_DEPTH), -1):
        match = FN_DECLARATION.search(lines[index])
        if match:
            return match.group(1)
    return None


class RustFunctionGate:
    """Measure Rust function lints and enforce them against a recorded baseline.

    Responsibilities:
    - Run Clippy with the project thresholds and parse its JSON diagnostics.
    - Key each measurement by repository path and function name.
    - Compare measurements with the baseline and rewrite the baseline on request.

    Attributes:
        root (Path): Repository root used as the working directory of Cargo.
        baseline (Path): Absolute path of the recorded legacy debt file.
    """

    def __init__(self, root: Path) -> None:
        """Bind the gate to a repository root.

        Args:
            root (Path): Repository root that contains the Cargo workspace.

        Returns:
            None: The constructor only stores paths.

        Raises:
            None: Path construction does not touch the file system.
        """
        self.root = root
        self.baseline = root / BASELINE

    def run_clippy(self) -> str:
        """Run Clippy over every workspace target and capture its JSON diagnostics.

        Returns:
            str: Standard output of Cargo, one JSON object per line.

        Raises:
            RuntimeError: If Cargo cannot run Clippy or reports a build failure.
        """
        environment = {**os.environ, "CLIPPY_CONF_DIR": str(self.root / CONFIG_DIR)}
        command = [
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--message-format=json",
            "--",
            *CLIPPY_FLAGS,
        ]
        result = subprocess.run(
            command, cwd=self.root, env=environment, text=True, capture_output=True, check=False
        )
        if result.returncode != 0:
            raise RuntimeError(f"cargo clippy failed: {result.stderr.strip()[-2000:]}")
        return result.stdout

    def measure(self, output: str, sources: Mapping[str, str]) -> dict[str, dict[str, int]]:
        """Turn Clippy JSON diagnostics into function measurements.

        Args:
            output (str): Cargo standard output in JSON-lines form.
            sources (Mapping[str, str]): Source text of each reported path, keyed by path.

        Returns:
            dict[str, dict[str, int]]: `path::name` mapped to the largest value of each metric.

        Raises:
            json.JSONDecodeError: If a line that Cargo emitted is not valid JSON.
        """
        measured: dict[str, dict[str, int]] = {}
        for message in self._compiler_messages(output):
            located = self._locate(message, sources)
            if located is None:
                continue
            key, metric, value = located
            entry = measured.setdefault(key, {})
            entry[metric] = max(entry.get(metric, 0), value)
        return measured

    @staticmethod
    def _compiler_messages(output: str) -> list[dict[str, Any]]:
        """Extract the compiler message objects from Cargo JSON-lines output.

        Args:
            output (str): Cargo standard output in JSON-lines form.

        Returns:
            list[dict[str, Any]]: Message objects of every compiler-message event.

        Raises:
            json.JSONDecodeError: If a line starting with `{` is not valid JSON.
        """
        messages: list[dict[str, Any]] = []
        for raw in output.splitlines():
            event = json.loads(raw) if raw.startswith("{") else {}
            if event.get("reason") == "compiler-message":
                messages.append(event["message"])
        return messages

    @staticmethod
    def _primary_span(message: dict[str, Any]) -> dict[str, Any] | None:
        """Select the primary span of a compiler message.

        Args:
            message (dict[str, Any]): Compiler message with a `spans` list.

        Returns:
            dict[str, Any] | None: The span flagged as primary, or None when none is flagged.

        Raises:
            KeyError: If the message has no `spans` field.
        """
        return next((span for span in message["spans"] if span["is_primary"]), None)

    @staticmethod
    def _locate(message: dict[str, Any], sources: Mapping[str, str]) -> tuple[str, str, int] | None:
        """Resolve one tracked Clippy diagnostic to its function key, metric and value.

        Args:
            message (dict[str, Any]): Compiler message with code, spans and text.
            sources (Mapping[str, str]): Source text of each reported path, keyed by path.

        Returns:
            tuple[str, str, int] | None: `path::name`, metric name and measured value, or None
            when the diagnostic is not a tracked lint in non-test code.

        Raises:
            KeyError: If the message lacks the `code`, `spans` or `message` fields.
        """
        code = (message.get("code") or {}).get("code")
        primary = RustFunctionGate._primary_span(message)
        if code not in LINTS or primary is None or is_test(primary["file_name"]):
            return None
        path = primary["file_name"]
        name = function_name(sources.get(path, ""), primary["line_start"])
        value = MEASURED_VALUE.search(message["message"])
        if name is None or value is None:
            return None
        return f"{path}::{name}", LINTS[code], int(value.group(1))

    def load_baseline(self) -> dict[str, dict[str, int]]:
        """Read recorded legacy debt, treating a missing file as no allowed debt.

        Returns:
            dict[str, dict[str, int]]: Baseline functions keyed by `path::name`.

        Raises:
            json.JSONDecodeError: If the baseline file exists but is not valid JSON.
        """
        if not self.baseline.exists():
            return {}
        return json.loads(self.baseline.read_text(encoding="utf-8"))["functions"]

    def violations(
        self, measured: Mapping[str, Mapping[str, int]], baseline: Mapping[str, Mapping[str, int]]
    ) -> list[str]:
        """List measurements above their allowance.

        Args:
            measured (Mapping[str, Mapping[str, int]]): Current values keyed by `path::name`.
            baseline (Mapping[str, Mapping[str, int]]): Recorded values keyed by `path::name`.

        Returns:
            list[str]: One message per function metric that exceeds `max(limit, baseline)`.

        Raises:
            None: Missing keys are treated as zero debt.
        """
        problems: list[str] = []
        for key, metrics in sorted(measured.items()):
            for metric, value in sorted(metrics.items()):
                allowed = max(LIMITS[metric], baseline.get(key, {}).get(metric, 0))
                if value > allowed:
                    problems.append(f"{key}: {metric} {value} > allowed {allowed}")
        return problems

    def write_baseline(self, measured: Mapping[str, Mapping[str, int]]) -> None:
        """Record the current measurements as the legacy debt baseline.

        Args:
            measured (Mapping[str, Mapping[str, int]]): Values to store, keyed by `path::name`.

        Returns:
            None: The baseline file is rewritten.

        Raises:
            OSError: If the baseline directory or file cannot be written.
        """
        self.baseline.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "functions": {key: dict(value) for key, value in sorted(measured.items())},
        }
        self.baseline.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def sources_for(self, output: str) -> dict[str, str]:
        """Read the source text of every path that Clippy reported.

        Args:
            output (str): Cargo standard output in JSON-lines form.

        Returns:
            dict[str, str]: Source text keyed by repository-relative path.

        Raises:
            OSError: If a reported source file cannot be read.
        """
        paths = set()
        for raw in output.splitlines():
            if raw.startswith("{") and '"compiler-message"' in raw:
                for span in json.loads(raw)["message"]["spans"]:
                    paths.add(span["file_name"])
        return {path: (self.root / path).read_text(encoding="utf-8") for path in paths}


def main() -> int:
    """Run the Rust function ratchet and return the command exit status.

    Returns:
        int: Zero when every function is within its allowance or the baseline was
            written; one otherwise.

    Raises:
        SystemExit: If command-line arguments are invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()
    gate = RustFunctionGate(args.root.resolve())
    try:
        output = gate.run_clippy()
        measured = gate.measure(output, gate.sources_for(output))
    except (RuntimeError, OSError, json.JSONDecodeError, KeyError) as error:
        print(f"Rust function gate failed: {error}")
        return 1

    if args.write_baseline:
        gate.write_baseline(measured)
        print(f"Rust function baseline written: {len(measured)} functions")
        return 0

    problems = gate.violations(measured, gate.load_baseline())
    if problems:
        print(
            "Rust function gate failed: functions exceed limits or recorded debt:\n- "
            + "\n- ".join(problems)
        )
        return 1
    print("Rust function gate: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
