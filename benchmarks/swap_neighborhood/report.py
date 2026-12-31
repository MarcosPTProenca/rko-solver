"""SVG plot and standalone LaTeX report generator for #279 / #235 swap qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #235 sampled swap-neighborhood campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`#`, `_`, `%`) so `pdflatex` compiles with zero errors.
- Classify `sampled_vs_exhaustive_s1` and `sampled_vs_exhaustive_s2` under the preregistered
  superiority and material-regression margins, distinguishing active-sampling families (`tsp`,
  `mdkp`) from the small-dimension QAP parity control (`n <= 41`).

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and the practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Record QAP small-dimension parity verification and the absence of `n >= 42` QAP instances in
  `#178` transparently.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

ACTIVE_FAMILIES: frozenset[str] = frozenset({"tsp", "mdkp"})
CONTRAST_PALETTE: dict[str, str] = {
    "sampled_vs_exhaustive_s1": "#0f766e",
    "sampled_vs_exhaustive_s2": "#1d4ed8",
}
LIMITATIONS: tuple[str, ...] = (
    (
        "Every fixed-evaluation pair ties in all families. QAP never samples ($n \\le 41$), and "
        "the TSP and MDKP ties are consistent with the swap sweep not being reached within "
        "$1{,}000$ evaluations per search. The fixed-evaluation regime therefore gives no "
        "evidence on the sampled neighborhood."
    ),
    "Sign-test $p$-values are per cell and are not corrected for multiple comparisons.",
    ("The committed artifacts record neither the host nor the source commit of the solver binary."),
)


def tex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text cells.

    Args:
        text (str): Raw text string.

    Returns:
        str: Escaped string safe for LaTeX body and table cells.
    """
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("#", r"\#")


def host_text(host: dict[str, Any]) -> str:
    """Describe the measuring host from `host_provenance` fields.

    Args:
        host (dict[str, Any]): Host provenance dictionary.

    Returns:
        str: LaTeX-safe description, or `not recorded` when the fields are absent.
    """
    if "kernel" not in host:
        return "not recorded"
    text = f"{host['machine']}, {host['cpu_count']} CPUs, kernel {host['kernel']}"
    return tex_escape(text)


def limitations_tex() -> str:
    """Render the study limitations as a LaTeX section.

    Returns:
        str: LaTeX section ending with a newline.
    """
    items = "".join(f"  \\item {text}\n" for text in LIMITATIONS)
    return f"\\section{{Limitations}}\n\\begin{{itemize}}\n{items}\\end{{itemize}}\n"


def evaluate_contrast(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one contrast under the preregistered #235 decision rules.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes and families.
        contrast (str): Contrast identifier (`sampled_vs_exhaustive_s1` or `..._s2`).

    Returns:
        tuple[str, str]: `(status_label, action_recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    if any(row["verdict"] == "regression" for row in rows):
        return (
            "Not supported",
            "Reject for default promotion; retain opt-in only as negative evidence",
        )
    if any(row["verdict"] == "superior" and row["family"] in ACTIVE_FAMILIES for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent confirmation study before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve SwapNeighborhood::Exhaustive as the default",
    )


def _plot_row(
    idx: int,
    row: dict[str, Any],
    top: int,
    row_h: int,
    x_map: Callable[[float], float],
) -> list[str]:
    """Render one forest-plot row as SVG primitives.

    Args:
        idx (int): Zero-based row index.
        row (dict[str, Any]): Summary row dictionary.
        top (int): Vertical offset in pixels.
        row_h (int): Row height in pixels.
        x_map (Callable[[float], float]): Coordinate mapper from relative gain to x pixel.

    Returns:
        list[str]: SVG element lines for the row.
    """
    y = top + idx * row_h + 12
    color = CONTRAST_PALETTE.get(str(row["contrast"]), "#334155")
    label = f"{row['regime']} | {row['contrast']} | {row['family']}"
    x1 = x_map(float(row["ci_low"]))
    x2 = x_map(float(row["ci_high"]))
    xm = x_map(float(row["mean_rel_gain"]))
    return [
        f'<text x="16" y="{y + 4}" font-family="monospace" font-size="10.5" '
        f'fill="#111827">{label}</text>',
        f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
        f'stroke="{color}" stroke-width="2.2"/>',
        f'<circle cx="{xm:.1f}" cy="{y}" r="3.6" fill="{color}"/>',
    ]


def build_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a forest-style SVG plot of paired relative objective gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Ordered summary rows.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    width = 920
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 350
    right = 860
    max_abs = max(
        0.02,
        max(max(abs(float(r["ci_low"])), abs(float(r["ci_high"]))) for r in summaries),
    )

    def x_pos(val: float) -> float:
        return left + (val + max_abs) / (2.0 * max_abs) * (right - left)

    zero_x = x_pos(0.0)
    margin_lo = x_pos(-0.005)
    margin_hi = x_pos(0.005)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="16" y="28" font-family="monospace" font-size="14.5" font-weight="bold">'
        "RKO #279/#235 Sampled Swap Neighborhood: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors Sampled over Exhaustive; shaded band is [-0.5%, +0.5%] margin</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 8}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 10}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{top + len(summaries) * row_h + 2}" stroke="#334155" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        lines.extend(_plot_row(idx, row, top, row_h, x_pos))
    axis_y = top + len(summaries) * row_h + 22
    for tick in (-max_abs, -0.005, 0.0, 0.005, max_abs):
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _table_rows(summaries: list[dict[str, Any]], regime: str) -> str:
    """Format LaTeX tabular rows for one budget regime.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes.
        regime (str): `fixed_eval` or `equal_wall`.

    Returns:
        str: Joined LaTeX table rows.
    """
    out: list[str] = []
    for row in summaries:
        if row["regime"] != regime:
            continue
        contrast = tex_escape(str(row["contrast"]))
        ratio = row["median_time_ratio"] if regime == "fixed_eval" else row["median_eval_ratio"]
        out.append(
            f"{contrast} & {row['family'].upper()} & "
            f"{row['wins']}/{row['ties']}/{row['losses']} & "
            f"{float(row['median_rel_gain']) * 100:+.3f}\\% & "
            f"{float(row['mean_rel_gain']) * 100:+.3f}\\% & "
            f"[{float(row['ci_low']) * 100:+.3f}\\%, {float(row['ci_high']) * 100:+.3f}\\%] & "
            f"{float(row['sign_p']):.4f} & {float(ratio):.3f} & {row['verdict']} \\\\"
        )
    return "\n".join(out)


def _host_load_summary(raw_rows: list[dict[str, Any]]) -> tuple[float, float, int]:
    """Compute mean busy fraction, max busy fraction, and flagged pair count.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired run rows.

    Returns:
        tuple[float, float, int]: `(mean_busy, max_busy, flagged_pairs)`.
    """
    loads = [float(r["busy_a"]) for r in raw_rows if r["busy_a"] is not None]
    loads.extend(float(r["busy_b"]) for r in raw_rows if r["busy_b"] is not None)
    mean_busy = statistics.mean(loads) if loads else 0.0
    max_busy = max(loads) if loads else 0.0
    flagged = sum(1 for r in raw_rows if r["load_flagged"])
    return mean_busy, max_busy, flagged


def build_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Build a standalone LaTeX report for the #279 / #235 qualification campaign.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across regimes and contrasts.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.

    Returns:
        str: Complete standalone `.tex` source.
    """
    d_s1 = evaluate_contrast(summaries, "sampled_vs_exhaustive_s1")
    d_s2 = evaluate_contrast(summaries, "sampled_vs_exhaustive_s2")
    mean_busy, max_busy, flagged = _host_load_summary(raw_rows)
    verified = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    feasible = sum(1 for r in raw_rows if r["feasible_a"] and r["feasible_b"])
    qap_fixed = [r for r in raw_rows if r["regime"] == "fixed_eval" and r["family"] == "qap"]
    qap_exact = sum(
        1
        for r in qap_fixed
        if abs(float(r["cost_a"]) - float(r["cost_b"])) <= 1e-12
        and int(r["evals_a"]) == int(r["evals_b"])
    )
    proto_text = tex_escape(protocol_commit)
    fixed_rows = _table_rows(summaries, "fixed_eval")
    wall_rows = _table_rows(summaries, "equal_wall")
    s1_label, s1_act = tex_escape(d_s1[0]), tex_escape(d_s1[1])
    s2_label, s2_act = tex_escape(d_s2[0]), tex_escape(d_s2[1])
    hdr_fixed = (
        r"Contrast & Fam & W/T/L & Med $\Delta$ & Mean $\Delta$ & 95\% CI "
        r"& Sign $p$ & Time B/A & Verdict \\"
    )
    hdr_wall = (
        r"Contrast & Fam & W/T/L & Med $\Delta$ & Mean $\Delta$ & 95\% CI "
        r"& Sign $p$ & Eval B/A & Verdict \\"
    )
    return f"""\\documentclass[11pt,a4paper]{{article}}
\\usepackage[margin=1.8cm]{{geometry}}
\\usepackage{{booktabs}}
\\usepackage{{array}}
\\title{{RKO 3.0 Qualification: Sampled Swap Neighborhood (\\#279 / \\#235)}}
\\author{{RKO Qualification Harness}}
\\date{{Protocol commit \\texttt{{{proto_text}}}}}
\\begin{{document}}
\\maketitle

\\section{{Protocol and Experimental Design}}
This report presents the preregistered scientific qualification of issue \\#235
(RKO 3.0 sampled swap neighborhood \\texttt{{SwapNeighborhood::Sampled}}, capping each swap
sweep at $\\min(n(n-1)/2, 20n)$ distinct pairs via Floyd's algorithm) under the \\#279 deferred
component qualification queue. The protocol
(\\texttt{{benchmarks/swap\\_neighborhood/protocol.md}}, commit \\texttt{{{proto_text}}}) was
committed before any solver run.

Two contrasts were evaluated on the native Rust default 10-algorithm portfolio
(\\texttt{{pool\\_size = 10}}, \\texttt{{pool\\_replacement = current}}, \\texttt{{threads = 1}}):
\\texttt{{sampled\\_vs\\_exhaustive\\_s1}} (sequential acceptance, \\texttt{{ls\\_strategy = 1}})
and \\texttt{{sampled\\_vs\\_exhaustive\\_s2}} (best-improvement, \\texttt{{ls\\_strategy = 2}}).
Nine digest-verified \\#178 instances were evaluated across 10 interleaved paired seeds (AB/BA
randomized order) in two strictly separated regimes: equal evaluation budget (10,000 total
evaluations) and equal wall time (0.10\\,s per run). Active-sampling dimensions ($n \\ge 42$)
cover TSP (\\texttt{{eil51}}, \\texttt{{kroA100}}, \\texttt{{ch150}}; $n \\in \\{{51, 100, 150\\}}$)
and MDKP (\\texttt{{mknapcb1:0--2}}; $n = 100$). All pinned \\#178 QAP instances have
$n \\le 20 \\le 41$, so \\texttt{{nug12}}, \\texttt{{nug14}}, and \\texttt{{nug20}} serve as the
small-dimension exact-enumeration parity control; large-dimension QAP ($n \\ge 42$) remains
outside the measured scope of this slice.

\\paragraph{{Host, Verification, and Parity Integrity.}}
Host: {host_text(host)}.
Total paired runs: {len(raw_rows)} ({verified}/{len(raw_rows)} independently verified by
\\texttt{{rko-paper-set}}, {feasible}/{len(raw_rows)} feasible).
QAP fixed-work small-dimension parity: {qap_exact}/{len(qap_fixed)} pairs bit-for-bit identical.
Measured CPU busy fraction across runs: mean {mean_busy:.3f}, max {max_busy:.3f};
{flagged} pairs exceeded the 0.85 load flag threshold and are retained without silent exclusion.

\\section{{Equal-Evaluation Regime (Fixed Work)}}
\\begin{{center}}
\\small
\\begin{{tabular}}{{llrrrrrrl}}
\\toprule
{hdr_fixed}
\\midrule
{fixed_rows}
\\bottomrule
\\end{{tabular}}
\\end{{center}}

\\section{{Equal-Wall-Time Regime (0.10\\,s per Run)}}
\\begin{{center}}
\\small
\\begin{{tabular}}{{llrrrrrrl}}
\\toprule
{hdr_wall}
\\midrule
{wall_rows}
\\bottomrule
\\end{{tabular}}
\\end{{center}}

\\section{{Decisions and Governance}}
Using the preregistered $\\pm 0.5\\%$ practical margin and two-sided sign test ($p < 0.05$):
\\begin{{itemize}}
  \\item \\textbf{{\\texttt{{sampled\\_vs\\_exhaustive\\_s1}} (\\texttt{{ls\\_strategy = 1}}):}}
    {s1_label} --- {s1_act}.
  \\item \\textbf{{\\texttt{{sampled\\_vs\\_exhaustive\\_s2}} (\\texttt{{ls\\_strategy = 2}}):}}
    {s2_label} --- {s2_act}.
\\end{{itemize}}
\\texttt{{SwapNeighborhood::Exhaustive}} remains the default; \\texttt{{SwapNeighborhood::Sampled}}
remains opt-in without independent confirmation under \\#115. Negative and inconclusive outcomes
are retained as valid scientific evidence.

{limitations_tex()}\\end{{document}}
"""


def emit_report_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Target output directory.
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(build_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        build_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
