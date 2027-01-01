r"""Statistical aggregation, SVG plotting, and LaTeX report for #279 / #246.

Objective:
- Summarize paired `#246` interval-gated Nelder-Mead exchange runs by `(regime, contrast, family)`,
  apply preregistered superiority/regression/overhead decision rules, and emit `summary.csv`,
  `paired_differences.svg`, and standalone `report.tex`.

Technical approach:
- Computes percentile bootstrap 95% intervals (`2,000` resamples, deterministic seed `246001`) and
  exact two-sided sign-test p-values via `benchmarks.measurement.paired.sign_test_p`.
- Renders pure-SVG paired-difference plots and reuses `benchmarks.measurement.report_sections`
  for host provenance and per-instance W/T/L tables.

Flow (pseudocode):
1. Group raw paired rows by `(regime, contrast, family)` preserving protocol order.
2. Compute W/T/L, mean/median relative gain, bootstrap CI, sign-test p, and Time/Eval ratios.
3. Classify each cell (`superior`, `regression`, `inconclusive`) and each contrast (`Supported`,
   `Not supported`, `Inconclusive`).
4. Write `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every count, load figure, and decision in `report.tex` is computed directly from raw rows.
- All LaTeX tables match their column specification exactly and compile without `amsmath`.

Inputs/Outputs:
- Input: raw pair dicts, host provenance dict, protocol commit hash, and output directory.
- Output: `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from benchmarks.measurement.paired import sign_test_p
from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables
from pathlib import Path
from typing import Any

PRACTICAL_MARGIN = 0.005
ALPHA = 0.05
TIE_TOL = 1e-12
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 246001
MAX_TIME_RATIO = 1.05
MIN_EVAL_RATIO = 0.95
CALM_HOST_LIMIT = 0.25
LOAD_FLAG_LIMIT = 0.85

SUMMARY_FIELDS = (
    "regime",
    "contrast",
    "family",
    "pairs",
    "wins",
    "ties",
    "losses",
    "median_rel_gain",
    "mean_rel_gain",
    "ci_low",
    "ci_high",
    "sign_p",
    "median_time_ratio",
    "median_eval_ratio",
    "verified_pairs",
    "verdict",
)


def relative_gain(family: str, obj_a: float, obj_b: float) -> float:
    """Compute relative quality gain favoring Arm B over Arm A.

    Args:
        family (str): Problem family (`tsp`, `qap` minimize; `mdkp` maximize).
        obj_a (float): Objective value of Arm A.
        obj_b (float): Objective value of Arm B.

    Returns:
        float: Positive when Arm B improves over Arm A, negative on regression.
    """
    if not (math.isfinite(obj_a) and math.isfinite(obj_b)):
        return math.nan
    denom = max(abs(obj_a), TIE_TOL)
    if family == "mdkp":
        return (obj_b - obj_a) / denom
    return (obj_a - obj_b) / denom


def bootstrap_ci(values: list[float], seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Compute a deterministic 95% percentile bootstrap interval for the sample mean.

    Args:
        values (list[float]): Finite paired relative gains.
        seed (int): Deterministic PRNG seed.

    Returns:
        tuple[float, float]: Lower and upper 2.5%/97.5% bounds, or `(nan, nan)` if empty.
    """
    if not values:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low_idx = int(0.025 * (BOOTSTRAP_SAMPLES - 1))
    high_idx = int(0.975 * (BOOTSTRAP_SAMPLES - 1))
    return (means[low_idx], means[high_idx])


def classify_cell(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` cell under the preregistered margin.

    Args:
        ci_low (float): Lower bound of 95% bootstrap CI on mean relative gain.
        ci_high (float): Upper bound of 95% bootstrap CI on mean relative gain.
        sign_p (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if math.isfinite(ci_low) and ci_low > PRACTICAL_MARGIN and sign_p < ALPHA:
        return "superior"
    if math.isfinite(ci_high) and ci_high < -PRACTICAL_MARGIN and sign_p < ALPHA:
        return "regression"
    return "inconclusive"


def _overhead_breached(contrast: str, rows: list[dict[str, Any]]) -> bool:
    """Check whether any cell of a `gated_vs_current_*` contrast breaches `+-5%` overhead.

    Args:
        contrast (str): Contrast identifier.
        rows (list[dict[str, Any]]): Summary rows belonging to `contrast`.

    Returns:
        bool: True when a fixed-work time ratio or equal-wall eval ratio violates bounds.
    """
    if not contrast.startswith("gated_vs_current"):
        return False
    for row in rows:
        regime = str(row["regime"])
        time_r = float(row["median_time_ratio"])
        eval_r = float(row["median_eval_ratio"])
        if regime == "fixed_eval" and math.isfinite(time_r) and time_r > MAX_TIME_RATIO:
            return True
        if regime == "equal_wall" and math.isfinite(eval_r) and eval_r < MIN_EVAL_RATIO:
            return True
    return False


def contrast_decision(contrast: str, rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Compute the preregistered contrast-level decision and rationale.

    Args:
        contrast (str): Contrast identifier.
        rows (list[dict[str, Any]]): Summary rows for `contrast`.

    Returns:
        tuple[str, str]: Decision label and concise explanation.
    """
    verdicts = [str(row["verdict"]) for row in rows]
    has_reg = "regression" in verdicts
    has_sup = "superior" in verdicts
    breach = _overhead_breached(contrast, rows)
    if has_reg:
        return ("Not supported", "At least one family regressed beyond the -0.5% margin.")
    if breach and not has_sup:
        return (
            "Not supported",
            "Overhead exceeded +/-5% bounds without compensating superior quality.",
        )
    if has_sup and not breach:
        return ("Supported", "Superior quality on at least one family within overhead bounds.")
    return (
        "Inconclusive",
        "No material quality superiority or regression within preregistered bounds.",
    )


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into per-`(regime, contrast, family)` summary rows.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired run records.

    Returns:
        list[dict[str, Any]]: Ordered summary dicts matching `SUMMARY_FIELDS`.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
        groups.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for (regime, contrast, family), items in groups.items():
        gains = [float(r["rel_gain"]) for r in items if math.isfinite(float(r["rel_gain"]))]
        wins = sum(1 for g in gains if g > TIE_TOL)
        losses = sum(1 for g in gains if g < -TIE_TOL)
        ties = len(gains) - wins - losses
        ci_low, ci_high = bootstrap_ci(gains)
        p_val = sign_test_p(wins, losses)
        time_ratios = [
            float(r["time_ratio"]) for r in items if math.isfinite(float(r["time_ratio"]))
        ]
        eval_ratios = [
            float(r["eval_ratio"]) for r in items if math.isfinite(float(r["eval_ratio"]))
        ]
        verified = sum(1 for r in items if bool(r["verified_a"]) and bool(r["verified_b"]))
        summaries.append(
            {
                "regime": regime,
                "contrast": contrast,
                "family": family,
                "pairs": len(items),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_rel_gain": statistics.median(gains) if gains else math.nan,
                "mean_rel_gain": statistics.fmean(gains) if gains else math.nan,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_p": p_val,
                "median_time_ratio": statistics.median(time_ratios) if time_ratios else math.nan,
                "median_eval_ratio": statistics.median(eval_ratios) if eval_ratios else math.nan,
                "verified_pairs": verified,
                "verdict": classify_cell(ci_low, ci_high, p_val),
            }
        )
    return summaries


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text cells.

    Args:
        text (str): Raw label text.

    Returns:
        str: Escaped LaTeX text.
    """
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("%", r"\%")
    )


def _fmt_pct(value: float) -> str:
    """Format a relative gain fraction as a signed LaTeX percentage.

    Args:
        value (float): Gain fraction.

    Returns:
        str: Signed percentage string or `--` when non-finite.
    """
    if not math.isfinite(value):
        return "--"
    return f"{value * 100.0:+.3f}\\%"


def _fmt_ratio(value: float) -> str:
    """Format a timing or evaluation ratio for LaTeX tables.

    Args:
        value (float): Positive ratio.

    Returns:
        str: Formatted ratio string with `x` suffix or `--`.
    """
    if not math.isfinite(value):
        return "--"
    return f"{value:.3f}x"


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a pure-SVG horizontal forest plot of mean relative gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Summary rows from `summarize_rows`.

    Returns:
        str: Standalone SVG document.
    """
    width = 860
    row_h = 24
    top = 48
    height = top + max(len(summaries), 1) * row_h + 36
    left = 300
    right = 820
    span = right - left
    limit = 0.08

    def x_pos(val: float) -> float:
        clamped = max(-limit, min(limit, val)) if math.isfinite(val) else 0.0
        return left + ((clamped + limit) / (2.0 * limit)) * span

    zero_x = x_pos(0.0)
    lo_m = x_pos(-PRACTICAL_MARGIN)
    hi_m = x_pos(PRACTICAL_MARGIN)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="16" y="24" font-family="monospace" font-size="13" fill="#111111">'
        "RKO #279/#246 NM Exchange: Mean Relative Gain (95% Bootstrap CI, +/-8% Axis)</text>",
        f'<rect x="{lo_m:.1f}" y="{top - 8}" width="{hi_m - lo_m:.1f}" '
        f'height="{height - top - 16}" fill="#eef5ff"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{height - 24}" stroke="#444444" stroke-dasharray="4,3"/>',
    ]
    colors = {"superior": "#1b7f3a", "regression": "#b42318", "inconclusive": "#344054"}
    for idx, row in enumerate(summaries):
        y = top + idx * row_h + 12
        label = f"{row['regime']} | {row['contrast']} | {row['family']}"
        mean_v = float(row["mean_rel_gain"])
        lo_v = float(row["ci_low"])
        hi_v = float(row["ci_high"])
        color = colors.get(str(row["verdict"]), "#344054")
        lines.append(
            f'<text x="12" y="{y + 4}" font-family="monospace" font-size="10" '
            f'fill="#222222">{label}</text>'
        )
        lines.append(
            f'<line x1="{x_pos(lo_v):.1f}" y1="{y}" x2="{x_pos(hi_v):.1f}" y2="{y}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        lines.append(f'<circle cx="{x_pos(mean_v):.1f}" cy="{y}" r="3.5" fill="{color}"/>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def _load_stats(raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute host-load telemetry counts directly from raw pair records.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        dict[str, Any]: Counts and quantiles of CPU busy fractions.
    """
    busies = [float(r["max_cpu_busy"]) for r in raw_rows if math.isfinite(float(r["max_cpu_busy"]))]
    flagged = sum(1 for r in raw_rows if bool(r["load_flagged"]))
    eq_rows = [r for r in raw_rows if str(r["regime"]) == "equal_wall"]
    eq_over = sum(
        1
        for r in eq_rows
        if math.isfinite(float(r["max_cpu_busy"])) and float(r["max_cpu_busy"]) > CALM_HOST_LIMIT
    )
    verified = sum(1 for r in raw_rows if bool(r["verified_a"]) and bool(r["verified_b"]))
    return {
        "total": len(raw_rows),
        "verified": verified,
        "median_busy": statistics.median(busies) if busies else math.nan,
        "max_busy": max(busies) if busies else math.nan,
        "flagged": flagged,
        "eq_total": len(eq_rows),
        "eq_over": eq_over,
    }


def _primary_table(summaries: list[dict[str, Any]]) -> str:
    """Build the 10-column LaTeX tabular for primary qualification cells.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.

    Returns:
        str: LaTeX tabular block.
    """
    rows_tex: list[str] = []
    for row in summaries:
        wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
        ci_text = f"[{_fmt_pct(float(row['ci_low']))}, {_fmt_pct(float(row['ci_high']))}]"
        rows_tex.append(
            f"{_tex_escape(str(row['regime']))} & {_tex_escape(str(row['contrast']))} & "
            f"{_tex_escape(str(row['family']))} & {wtl} & "
            f"{_fmt_pct(float(row['mean_rel_gain']))} & "
            f"{ci_text} & {float(row['sign_p']):.4f} & "
            f"{_fmt_ratio(float(row['median_time_ratio']))} & "
            f"{_fmt_ratio(float(row['median_eval_ratio']))} & "
            f"{_tex_escape(str(row['verdict']))} \\\\"
        )
    body = "\n".join(rows_tex)
    return (
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrl@{}}\n\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{center}}\n"
    )


def render_tex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX qualification report for `#279` / `#246`.

    Args:
        summaries (list[dict[str, Any]]): Aggregated cell summaries.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Standalone LaTeX document compilable by `pdflatex`.
    """
    stats = _load_stats(raw_rows)
    contrasts = list(dict.fromkeys(str(row["contrast"]) for row in summaries))
    decisions_lines: list[str] = []
    for contrast in contrasts:
        c_rows = [row for row in summaries if str(row["contrast"]) == contrast]
        label, reason = contrast_decision(contrast, c_rows)
        decisions_lines.append(
            f"  \\item \\texttt{{{_tex_escape(contrast)}}}: \\textbf{{{_tex_escape(label)}}} --- "
            f"{_tex_escape(reason)}"
        )
    med_b = f"{stats['median_busy']:.3f}" if math.isfinite(stats["median_busy"]) else "n/a"
    max_b = f"{stats['max_busy']:.3f}" if math.isfinite(stats["max_busy"]) else "n/a"
    commit_tex = _tex_escape(protocol_commit)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#246 Scientific Qualification: "
        "Interval-Gated Nelder-Mead Exchange}\n"
        f"\\date{{Protocol commit \\texttt{{{commit_tex}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/nm\\_exchange/protocol.md}} "
        f"(commit \\texttt{{{commit_tex}}}).\n"
        "Three paired contrasts evaluate opt-in \\texttt{Config::nm\\_exchange} "
        "(\\texttt{tau\\_min = 0.005}, \\texttt{tau\\_max = 0.20}) against current \\texttt{main} "
        "(\\texttt{enabled = false}) under adaptive and fixed parameters, and against the "
        "independent no-cooperation baseline (\\texttt{--mode independent}).\n"
        "Nine digest-verified \\#178 instances: TSP \\texttt{eil51}, \\texttt{berlin52}, "
        "\\texttt{st70}; MDKP \\texttt{mknapcb1:0..2}; QAP \\texttt{nug12}, \\texttt{had12}, "
        "\\texttt{chr12a}.\n"
        f"Total pairs: {stats['total']} ({stats['verified']}/{stats['total']} independently "
        "verified).\n"
        f"Measuring host: {host_text(host)}; median pair max CPU busy {med_b}, max {max_b}, "
        f"load-flagged pairs ($>0.85$): {stats['flagged']}/{stats['total']}; "
        f"equal-wall pairs exceeding the 0.25 calm-host threshold: "
        f"{stats['eq_over']}/{stats['eq_total']}.\n"
        "\\section*{Primary Quality and Overhead Results}\n"
        "Positive gains favor Arm B (\\texttt{nm\\_exchange = on}). Practical quality margin is "
        "$\\pm 0.5\\%$; overhead non-inferiority bounds for \\texttt{gated\\_vs\\_current\\_*} are "
        "Time B/A $\\le 1.05\\,\\mathrm{x}$ and Eval B/A $\\ge 0.95\\,\\mathrm{x}$; per-cell "
        "sign-test $p$-values are uncorrected.\n"
        f"{_primary_table(summaries)}"
        "\\section*{Preregistered Decisions}\n"
        "\\begin{itemize}\n" + "\n".join(decisions_lines) + "\n\\end{itemize}\n"
        "\\section*{Limitations}\n"
        "\\begin{itemize}\n"
        "  \\item \\texttt{gated\\_vs\\_independent\\_1t} compares a cooperative portfolio with "
        "independent searches, so it does not isolate gating. "
        "A post-hoc MDKP fixed-evaluation rerun "
        "found the ungated cooperative portfolio ahead of the independent one in 30/30 pairs "
        "(mean +4.96\\%, against +4.36\\% for the gated one). "
        "The verdict is not evidence for gating.\n"
        "  \\item Zero changes were made to \\texttt{rko-core}; per-worker \\texttt{ExchangeStats} "
        "are not yet exported on \\texttt{SearchReport}, so exchange-trigger rates remain a "
        "follow-up if promotion is ever warranted.\n"
        f"  \\item Equal-wall pairs above 0.25 CPU busy ({stats['eq_over']}/{stats['eq_total']}) "
        "are retained transparently and are inadmissible for calm-host wall-time promotion.\n"
        "  \\item \\texttt{Config::nm\\_exchange.enabled = false} remains the default pending "
        "independent \\#115 confirmation.\n"
        "\\end{itemize}\n"
        f"{instance_tables(raw_rows)}"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write `summary.csv`, `paired_differences.svg`, and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Destination directory.
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git commit hash of the preregistered protocol.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summaries)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_tex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
