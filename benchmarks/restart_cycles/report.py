"""Summary, decision and report rendering for the #279 / #247 restart-cycle qualification.

Objective:
- Turn raw paired rows into per-cell statistics, preregistered decisions, a forest plot and a
  standalone LaTeX report, with every number computed from the raw rows.

Technical approach:
- Reuses the relative-gain, bootstrap and cell-classification rules shared with the #246 study
  (`benchmarks.nm_exchange.report`), which apply the same `+-0.5%` margin and sign test.
- Adds the restart-specific parts: cycle counts, per-regime admissibility and the parity check.

Flow (pseudocode):
1. Group raw rows by `(regime, contrast, family)` and compute cell statistics.
2. Decide each contrast per time-dependent regime and the evaluation-only parity check.
3. Write `summary.csv`, `paired_differences.svg` and `report.tex`.

Important criteria:
- Failed runs stay in every count; they never enter the gain statistics as zeros.
- Admissibility uses the `0.25` CPU busy limit of the #230/#279 rules.

Inputs/Outputs:
- Input: raw pair dicts, host provenance, protocol commit and output directory.
- Output: `summary.csv`, `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import csv
import math
import statistics
from benchmarks.measurement.paired import sign_test_p
from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables
from benchmarks.nm_exchange.report import TIE_TOL
from benchmarks.nm_exchange.report import bootstrap_ci
from benchmarks.nm_exchange.report import classify_cell
from benchmarks.nm_exchange.report import relative_gain
from pathlib import Path
from typing import Any

CALM_HOST_LIMIT = 0.25
BOOTSTRAP_SEED = 247001
PARITY_REGIME = "fixed_eval"
TIME_REGIMES = ("capped", "equal_wall")

SUMMARY_FIELDS = (
    "regime",
    "contrast",
    "family",
    "pairs",
    "verified_pairs",
    "admissible_pairs",
    "wins",
    "ties",
    "losses",
    "mean_rel_gain",
    "median_rel_gain",
    "ci_low",
    "ci_high",
    "sign_p",
    "median_time_ratio",
    "median_eval_ratio",
    "median_cycles_b",
    "verdict",
)

__all__ = ["relative_gain", "summarize_rows", "write_artifacts"]


def _finite(rows: list[dict[str, Any]], key: str) -> list[float]:
    """Collect the finite float values of one column.

    Args:
        rows (list[dict[str, Any]]): Raw paired rows.
        key (str): Column name.

    Returns:
        list[float]: Finite values in row order.
    """
    values = [float(row[key]) for row in rows]
    return [value for value in values if math.isfinite(value)]


def _median(values: list[float]) -> float:
    """Return the median of a list, or NaN when it is empty.

    Args:
        values (list[float]): Finite values.

    Returns:
        float: Median or NaN.
    """
    return statistics.median(values) if values else math.nan


def _admissible(row: dict[str, Any]) -> bool:
    """Tell whether a pair ran on a host calm enough for wall-time claims.

    Args:
        row (dict[str, Any]): Raw paired row.

    Returns:
        bool: True when the pair's maximum CPU busy fraction is finite and at most `0.25`.
    """
    busy = float(row["max_cpu_busy"])
    return math.isfinite(busy) and busy <= CALM_HOST_LIMIT


def _cell(key: tuple[str, str, str], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the statistics of one `(regime, contrast, family)` cell.

    Args:
        key (tuple[str, str, str]): Regime, contrast and family.
        items (list[dict[str, Any]]): Raw rows of the cell.

    Returns:
        dict[str, Any]: One summary row matching `SUMMARY_FIELDS`.
    """
    gains = _finite(items, "rel_gain")
    wins = sum(1 for gain in gains if gain > TIE_TOL)
    losses = sum(1 for gain in gains if gain < -TIE_TOL)
    ci_low, ci_high = bootstrap_ci(gains, BOOTSTRAP_SEED)
    sign_p = sign_test_p(wins, losses)
    return {
        "regime": key[0],
        "contrast": key[1],
        "family": key[2],
        "pairs": len(items),
        "verified_pairs": sum(1 for r in items if bool(r["verified_a"]) and bool(r["verified_b"])),
        "admissible_pairs": sum(1 for r in items if _admissible(r)),
        "wins": wins,
        "ties": len(gains) - wins - losses,
        "losses": losses,
        "mean_rel_gain": statistics.fmean(gains) if gains else math.nan,
        "median_rel_gain": _median(gains),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sign_p": sign_p,
        "median_time_ratio": _median(_finite(items, "time_ratio")),
        "median_eval_ratio": _median(_finite(items, "eval_ratio")),
        "median_cycles_b": _median(_finite(items, "cycles_b")),
        "verdict": classify_cell(ci_low, ci_high, sign_p),
    }


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into per-cell summary rows in first-seen order.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        list[dict[str, Any]]: Summary rows matching `SUMMARY_FIELDS`.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        groups.setdefault(
            (str(row["regime"]), str(row["contrast"]), str(row["family"])), []
        ).append(row)
    return [_cell(key, items) for key, items in groups.items()]


def contrast_decision(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Decide one contrast in one time-dependent regime under the preregistered rule.

    Args:
        rows (list[dict[str, Any]]): Summary rows of one `(regime, contrast)`.

    Returns:
        tuple[str, str]: Decision label and a short reason with the admissible share.
    """
    verdicts = [str(row["verdict"]) for row in rows]
    pairs = sum(int(row["pairs"]) for row in rows)
    admissible = sum(int(row["admissible_pairs"]) for row in rows)
    share = f"{admissible}/{pairs} pairs admissible"
    if "regression" in verdicts:
        return ("Not supported", f"at least one family regressed beyond -0.5%; {share}")
    if "superior" in verdicts:
        if 2 * admissible < pairs:
            return ("Supported, not admissible", f"superior family found on a loaded host; {share}")
        return ("Supported", f"superior family and no regression; {share}")
    return ("Inconclusive", f"no family's whole 95% interval lies beyond +-0.5%; {share}")


def parity_decision(raw_rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Check that evaluation-only runs never restart and match the single-cycle arm exactly.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows of all regimes.

    Returns:
        tuple[str, str]: `Holds` or `Violated`, with the count of conforming pairs.
    """
    rows = [row for row in raw_rows if str(row["regime"]) == PARITY_REGIME]
    conforming = sum(
        1
        for row in rows
        if bool(row["verified_a"])
        and bool(row["verified_b"])
        and math.isfinite(float(row["rel_gain"]))
        and abs(float(row["rel_gain"])) <= TIE_TOL
        and int(row["cycles_b"]) == 1
    )
    label = "Holds" if rows and conforming == len(rows) else "Violated"
    return (label, f"{conforming}/{len(rows)} pairs tie exactly with one executed cycle")


def _tex(text: str) -> str:
    """Escape LaTeX special characters in plain text.

    Args:
        text (str): Raw text.

    Returns:
        str: Escaped text.
    """
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("%", r"\%")
    )


def _num(value: float, pattern: str) -> str:
    """Format a finite number or return `--`.

    Args:
        value (float): Number to format.
        pattern (str): Format specification, for example `+.3f`.

    Returns:
        str: Formatted number or `--`.
    """
    return format(value, pattern) if math.isfinite(value) else "--"


def _table(summaries: list[dict[str, Any]]) -> str:
    """Build the 11-column LaTeX table of primary cells.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.

    Returns:
        str: LaTeX tabular block.
    """
    lines = []
    for row in summaries:
        ci = (
            f"[{_num(float(row['ci_low']) * 100, '+.3f')}, "
            f"{_num(float(row['ci_high']) * 100, '+.3f')}]"
        )
        cells = [
            _tex(str(row["regime"])),
            _tex(str(row["contrast"])),
            str(row["family"]),
            f"{row['wins']}/{row['ties']}/{row['losses']}",
            _num(float(row["mean_rel_gain"]) * 100, "+.3f"),
            ci,
            _num(float(row["sign_p"]), ".4f"),
            _num(float(row["median_eval_ratio"]), ".3f"),
            _num(float(row["median_cycles_b"]), ".1f"),
            f"{row['admissible_pairs']}/{row['pairs']}",
            str(row["verdict"]),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    return (
        "\\begin{center}\n\\scriptsize\n\\begin{tabular}{@{}lllrrrrrrrl@{}}\n\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ (\\%) & 95\\% CI (\\%) & Sign $p$ & "
        "Eval B/A & Cycles B & Admissible & Verdict \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n"
    )


def _decision_items(summaries: list[dict[str, Any]], raw_rows: list[dict[str, Any]]) -> str:
    """Render the preregistered decisions as LaTeX list items.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        str: LaTeX list-item lines.
    """
    label, reason = parity_decision(raw_rows)
    items = [
        f"  \\item Parity (\\texttt{{{_tex(PARITY_REGIME)}}}): \\textbf{{{label}}} --- {reason}."
    ]
    contrasts = list(dict.fromkeys(str(row["contrast"]) for row in summaries))
    for regime in TIME_REGIMES:
        for contrast in contrasts:
            rows = [r for r in summaries if r["regime"] == regime and r["contrast"] == contrast]
            if rows:
                label, reason = contrast_decision(rows)
                items.append(
                    f"  \\item \\texttt{{{_tex(contrast)}}} in \\texttt{{{_tex(regime)}}}: "
                    f"\\textbf{{{_tex(label)}}} --- {_tex(reason)}."
                )
    return "\n".join(items)


def render_tex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX report.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Git hash of the preregistered protocol commit.

    Returns:
        str: LaTeX document compilable by `pdflatex` without extra packages beyond booktabs.
    """
    verified = sum(1 for r in raw_rows if bool(r["verified_a"]) and bool(r["verified_b"]))
    timed = [r for r in raw_rows if str(r["regime"]) in TIME_REGIMES]
    admissible = sum(1 for r in timed if _admissible(r))
    busy = _median(_finite(raw_rows, "max_cpu_busy"))
    commit = _tex(protocol_commit)
    return (
        "\\documentclass[10pt]{article}\n\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#247 Scientific Qualification: Whole-Portfolio Restart Cycles}\n"
        f"\\date{{Protocol commit \\texttt{{{commit}}}}}\n\\begin{{document}}\n\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        "Preregistered protocol: \\texttt{benchmarks/restart\\_cycles/protocol.md} "
        f"(commit \\texttt{{{commit}}}). "
        "Arm A uses one cycle (\\texttt{restart\\_fraction = 1.0}); "
        "Arm B uses \\texttt{0.5} or \\texttt{0.25}. Positive gains favor Arm B.\n"
        f"Total pairs: {len(raw_rows)} ({verified} with both runs verified). "
        f"Time-dependent pairs admissible at CPU busy $\\le 0.25$: {admissible}/{len(timed)}; "
        f"median pair max CPU busy {_num(busy, '.3f')}. Host: {host_text(host)}.\n"
        "\\section*{Results}\n"
        f"{_table(summaries)}"
        "\\section*{Preregistered Decisions}\n\\begin{itemize}\n"
        f"{_decision_items(summaries, raw_rows)}\n\\end{{itemize}}\n"
        "\\section*{Limitations}\n\\begin{itemize}\n"
        "  \\item One thread only; multi-thread restart behavior is not measured.\n"
        "  \\item The only time budget is 0.32 s, shared by ten searches; results do not "
        "extend to longer runs.\n"
        "  \\item No comparison against the pinned upstream RKO C++ 3.0 reference (\\#275).\n"
        "  \\item Sign-test $p$-values are uncorrected across cells.\n"
        "  \\item \\texttt{restart\\_fraction = 1.0} remains the default pending \\#115.\n"
        "\\end{itemize}\n"
        f"{instance_tables(raw_rows)}\\end{{document}}\n"
    )


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a forest plot of mean relative gain with 95% bootstrap intervals.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.

    Returns:
        str: Standalone SVG document.
    """
    top, row_h, left, right, limit = 48, 24, 300, 820, 0.08
    height = top + max(len(summaries), 1) * row_h + 36

    def x_pos(value: float) -> float:
        clamped = max(-limit, min(limit, value)) if math.isfinite(value) else 0.0
        return left + (clamped + limit) / (2 * limit) * (right - left)

    colors = {"superior": "#1b7f3a", "regression": "#b42318"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="16" y="24" font-family="monospace" font-size="13">'
        "RKO #279/#247 restart cycles: mean relative gain, 95% bootstrap CI (+/-8% axis)</text>",
        f'<line x1="{x_pos(0):.1f}" y1="{top - 8}" x2="{x_pos(0):.1f}" y2="{height - 24}" '
        'stroke="#444444" stroke-dasharray="4,3"/>',
    ]
    for index, row in enumerate(summaries):
        y = top + index * row_h + 12
        color = colors.get(str(row["verdict"]), "#344054")
        lines.append(
            f'<text x="12" y="{y + 4}" font-family="monospace" font-size="10">'
            f"{row['regime']} | {row['contrast']} | {row['family']}</text>"
        )
        lines.append(
            f'<line x1="{x_pos(float(row["ci_low"])):.1f}" y1="{y}" '
            f'x2="{x_pos(float(row["ci_high"])):.1f}" y2="{y}" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<circle cx="{x_pos(float(row["mean_rel_gain"])):.1f}" cy="{y}" r="3.5" '
            f'fill="{color}"/>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_artifacts(
    out_dir: Path,
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> list[dict[str, Any]]:
    """Write `summary.csv`, `paired_differences.svg` and `report.tex`.

    Args:
        out_dir (Path): Destination directory.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Git hash of the preregistered protocol commit.

    Returns:
        list[dict[str, Any]]: The summary rows that were written.
    """
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summaries)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_tex(summaries, raw_rows, host, protocol_commit), encoding="utf-8"
    )
    return summaries
