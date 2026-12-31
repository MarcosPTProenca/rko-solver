"""Tests of the preregistered verdicts of the #414 key-precision study.

Objective:
- Keep each threshold of the protocol tied to the rows it judges.

Technical approach:
- Feed small hand-written rows to the report functions.

Flow (pseudocode):
1. Build diagnostic and kernel rows with known outcomes.
2. Check the judged thresholds and the go rule.

Important criteria:
- No instance download, build or timing is performed.

Inputs/Outputs:
- Input: synthetic rows.
- Output: assertions.
"""

from __future__ import annotations

from benchmarks.key_precision import report
from pathlib import Path


def diagnostic(arm: str, changes: int, exact: int = 8000, neutral: int = 500) -> dict[str, str]:
    """Build one diagnostic row.

    Args:
        arm (str): Arm label.
        changes (int): Changed phenotypes out of 1000 chromosomes.
        exact (int): Exact swaps out of 8000.
        neutral (int): Small neutral moves out of 1000.

    Returns:
        dict[str, str]: The row.
    """
    return {
        "instance": "toy",
        "source": "uniform",
        "arm": arm,
        "chromosomes": "1000",
        "collided": str(changes),
        "phenotype_changes": str(changes),
        "exact_swaps": str(exact),
        "swaps": "8000",
        "neutral_large": "10",
        "neutral_small": str(neutral),
        "moves": "1000",
    }


def kernel_rows(fast: int) -> list[dict[str, str]]:
    """Build three paired rounds of one pipeline cell.

    Args:
        fast (int): Nanoseconds of the `f32` arm where `f64` takes 100.

    Returns:
        list[dict[str, str]]: Raw samples.
    """
    return [
        {
            "round": str(index),
            "arm": arm,
            "kernel": "pipeline_sort",
            "dimension": "100",
            "population": "100",
            "genes": "10",
            "nanoseconds": str(time),
        }
        for index in range(3)
        for arm, time in (("f64", 100), ("f32", fast), ("u32", 100))
    ]


def test_go_needs_representation_and_benefit_of_the_same_arm() -> None:
    """A faster arm passes only when its representation thresholds also hold."""
    rows = [diagnostic("f64", 0), diagnostic("f32", 0), diagnostic("u32", 0)]
    summary = report.summarize_kernels(kernel_rows(50))
    decisions = {row["arm"]: row["decision"] for row in report.verdicts(rows, summary)}
    assert decisions == {"f32": "go", "u32": "no-go"}
    rows[1] = diagnostic("f32", 2)
    assert report.verdicts(rows, summary)[0]["decision"] == "no-go"


def test_representation_thresholds_use_the_tolerance() -> None:
    """One change in a thousand passes and larger losses fail."""
    baseline = diagnostic("f64", 0)
    assert report.phenotype_holds([baseline, diagnostic("u32", 1)], "u32")
    assert not report.phenotype_holds([baseline, diagnostic("u32", 2)], "u32")
    assert not report.incremental_holds([baseline, diagnostic("u32", 0, exact=7900)], "u32")
    assert not report.neutrality_holds([baseline, diagnostic("u32", 0, neutral=502)], "u32")


def test_memory_saving_at_paper_scale_is_below_the_threshold() -> None:
    """Key buffers of paper-set scale are far smaller than the materiality threshold."""
    assert report.memory_saving(4) == 2 * 783 * 200 * 4
    assert report.memory_saving(4) < report.MEMORY_BYTES


def test_outputs_are_derived_from_the_raw_files(tmp_path: Path) -> None:
    """The report step writes the summary, verdicts, figure and LaTeX report.

    Args:
        tmp_path (Path): Empty study directory.
    """
    rows = [diagnostic("f64", 0), diagnostic("f32", 2), diagnostic("u32", 0)]
    report.write_rows(tmp_path / "diagnostics.csv", rows)
    report.write_rows(tmp_path / "kernels.csv", kernel_rows(50))
    (tmp_path / "host.json").write_text("{}", encoding="utf-8")
    report.write_outputs(tmp_path)
    decisions = report.read_rows(tmp_path / "verdicts.csv")
    assert [row["decision"] for row in decisions] == ["no-go", "no-go"]
    assert "<svg" in (tmp_path / "pipeline_ratios.svg").read_text(encoding="utf-8")
    assert r"\end{document}" in (tmp_path / "report.tex").read_text(encoding="utf-8")
