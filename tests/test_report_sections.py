"""Tests for the LaTeX fragments shared by the #279 qualification reports.

Objective:
- Check the host line fallback and the per-instance wins/ties/losses counts.

Technical approach:
- Call the renderers with synthetic host mappings and paired rows.

Flow (pseudocode):
1. Render the host line with and without recorded provenance.
2. Render the tables and check the counts per instance and contrast.

Important criteria:
- Tests run offline and deterministically.

Inputs/Outputs:
- Input: synthetic mappings and rows.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables


def test_host_text_uses_recorded_keys_only() -> None:
    """Missing provenance is reported as not recorded."""
    assert host_text({}) == "not recorded in the committed data"
    host = {"machine": "x86_64", "cpu_count": 6, "kernel": "6.1_a"}
    assert host_text(host) == r"x86\_64, 6 CPUs, kernel 6.1\_a"


def test_instance_tables_count_wins_ties_losses() -> None:
    """Each instance cell reports wins, ties and losses, or a dash when absent."""
    rows = [
        {"regime": "fixed_eval", "contrast": "a_b", "instance": "eil51", "rel_gain": gain}
        for gain in (0.1, 0.0, 0.0, -0.1)
    ]
    rows.append(
        {"regime": "fixed_eval", "contrast": "c", "instance": "nug12", "rel_gain": 0.2},
    )
    text = instance_tables(rows)
    assert r"eil51 & 1/2/1 & -- \\" in text
    assert r"nug12 & -- & 1/0/0 \\" in text
    assert r"a\_b" in text
