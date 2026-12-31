"""SVG plot and standalone LaTeX report generator for #279 / #232 prefill qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #232 prefill and collision-handling campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`#`, `_`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`keep_vs_none`, `v3_vs_none`, `v3_vs_keep`) under preregistered
  superiority and material-regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Record initialization evaluations and collision re-evaluations explicitly alongside total work.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRAST_COLORS: dict[str, str] = {
    "keep_vs_none": "#0f766e",
    "v3_vs_none": "#1d4ed8",
    "v3_vs_keep": "#9333ea",
}


def escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text cells.

    Args:
        text (str): Raw text string.

    Returns:
        str: Escaped string safe for LaTeX body and table cells.
    """
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("#", r"\#")


def contrast_decision(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one contrast under the preregistered #232 decision rules.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes and families.
        contrast (str): Contrast identifier (`keep_vs_none`, `v3_vs_none`, or `v3_vs_keep`).

    Returns:
        tuple[str, str]: `(status_label, action_recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    if any(row["verdict"] == "regression" for row in rows):
        return (
            "Not supported",
            "Reject for default promotion; retain opt-in only as negative evidence",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent confirmation study before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve prefill=false and PrefillCollision::Keep as defaults",
    )


def _svg_row(
    idx: int,
    row: dict[str, Any],
    top: int,
    row_h: int,
    x_fn: Callable[[float], float],
) -> list[str]:
    """Render one forest-plot row as SVG primitives.

    Args:
        idx (int): Zero-based row index.
        row (dict[str, Any]): Summary row dictionary.
        top (int): Vertical offset in pixels.
        row_h (int): Row height in pixels.
        x_fn (Callable[[float], float]): Coordinate mapper from relative gain to x pixel.

    Returns:
        list[str]: SVG element lines for the row.
    """
    y = top + idx * row_h + 12
    color = CONTRAST_COLORS.get(str(row["contrast"]), "#334155")
    label = f"{row['regime']} | {row['contrast']} | {row['family']}"
    x1 = x_fn(float(row["ci_low"]))
    x2 = x_fn(float(row["ci_high"]))
    xm = x_fn(float(row["mean_rel_gain"]))
    return [
        f'<text x="16" y="{y + 4}" font-family="monospace" font-size="10.5" '
        f'fill="#111827">{label}</text>',
        f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
        f'stroke="{color}" stroke-width="2.2"/>',
        f'<circle cx="{xm:.1f}" cy="{y}" r="3.6" fill="{color}"/>',
    ]


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a forest-style SVG plot of paired relative objective gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Ordered summary rows.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    width = 860
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 290
    right = 800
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
        "RKO #279/#232 Prefill and Collision Handling: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors candidate B over baseline A; shaded band is [-0.5%, +0.5%] margin</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 8}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 10}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{top + len(summaries) * row_h + 2}" stroke="#334155" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        lines.extend(_svg_row(idx, row, top, row_h, x_pos))
    axis_y = top + len(summaries) * row_h + 22
    for tick in (-max_abs, -0.005, 0.0, 0.005, max_abs):
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _latex_rows(summaries: list[dict[str, Any]], regime: str) -> str:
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
        contrast = escape_tex(str(row["contrast"]))
        ratio = row["median_time_ratio"] if regime == "fixed_eval" else row["median_eval_ratio"]
        out.append(
            f"{contrast} & {row['family'].upper()} & "
            f"{row['wins']}/{row['ties']}/{row['losses']} & "
            f"{float(row['median_rel_gain']) * 100:+.3f}\\% & "
            f"{float(row['mean_rel_gain']) * 100:+.3f}\\% & "
            f"[{float(row['ci_low']) * 100:+.3f}\\%, {float(row['ci_high']) * 100:+.3f}\\%] & "
            f"{float(row['sign_p']):.4f} & {float(ratio):.3f} & "
            f"{float(row['mean_b_collision_evals']):.1f} & {row['verdict']} \\\\"
        )
    return "\n".join(out)


def _load_stats(raw_rows: list[dict[str, Any]]) -> tuple[float, float, int]:
    """Compute mean busy fraction, max busy fraction, and flagged count.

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


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Build a standalone LaTeX report for the #279 / #232 qualification campaign.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across regimes and contrasts.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.

    Returns:
        str: Complete standalone `.tex` source.
    """
    d_kn = contrast_decision(summaries, "keep_vs_none")
    d_vn = contrast_decision(summaries, "v3_vs_none")
    d_vk = contrast_decision(summaries, "v3_vs_keep")
    mean_busy, max_busy, flagged = _load_stats(raw_rows)
    verified = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    feasible = sum(1 for r in raw_rows if r["feasible_a"] and r["feasible_b"])
    cpu_text = escape_tex(str(host.get("cpu", "unknown")))
    plat_text = escape_tex(str(host.get("platform", "unknown")))
    proto_text = escape_tex(protocol_commit)
    fixed_rows = _latex_rows(summaries, "fixed_eval")
    wall_rows = _latex_rows(summaries, "equal_wall")
    kn_label, kn_act = escape_tex(d_kn[0]), escape_tex(d_kn[1])
    vn_label, vn_act = escape_tex(d_vn[0]), escape_tex(d_vn[1])
    vk_label, vk_act = escape_tex(d_vk[0]), escape_tex(d_vk[1])
    hdr_fixed = (
        r"Contrast & Fam & W/T/L & Med $\Delta$ & Mean $\Delta$ & 95\% CI "
        r"& Sign $p$ & Time B/A & Coll.\ Eval & Verdict \\"
    )
    hdr_wall = (
        r"Contrast & Fam & W/T/L & Med $\Delta$ & Mean $\Delta$ & 95\% CI "
        r"& Sign $p$ & Eval B/A & Coll.\ Eval & Verdict \\"
    )
    return f"""\\documentclass[11pt,a4paper]{{article}}
\\usepackage[margin=1.8cm]{{geometry}}
\\usepackage{{booktabs}}
\\usepackage{{array}}
\\title{{RKO 3.0 Qualification: Random Elite-Pool Prefill and Collision Handling (\\#279 / \\#232)}}
\\author{{RKO Qualification Harness}}
\\date{{Protocol commit \\texttt{{{proto_text}}}}}
\\begin{{document}}
\\maketitle

\\section{{Protocol and Experimental Design}}
This report presents the preregistered scientific qualification of issue \\#232
(random elite-pool prefill \\texttt{{Config::prefill}} and RKO 3.0 equal-cost collision
perturbation \\texttt{{PrefillCollision::V3Perturb}}) under the \\#279 deferred component
qualification queue. The protocol (\\texttt{{benchmarks/prefill\\_collision/protocol.md}},
commit \\texttt{{{proto_text}}}) was committed before any solver run.

Three arms were compared on the native Rust default 10-algorithm portfolio
(\\texttt{{pool\\_size = 10}}, \\texttt{{pool\\_replacement = current}}, \\texttt{{threads = 1}}):
\\texttt{{none}} (legacy default, \\texttt{{prefill = false}}), \\texttt{{keep}}
(\\texttt{{prefill = true}}, \\texttt{{Keep}}), and \\texttt{{v3}}
(\\texttt{{prefill = true}}, \\texttt{{V3Perturb}}, \\texttt{{retries = 5}}).
Nine digest-verified \\#178 instances (TSP: \\texttt{{eil51}}, \\texttt{{berlin52}},
\\texttt{{st70}}; MDKP: \\texttt{{mknap1:0--2}}; QAP: \\texttt{{nug12}}, \\texttt{{had12}},
\\texttt{{chr12a}}) were evaluated across 10 interleaved paired seeds (AB/BA randomized order)
in two strictly separated regimes: equal evaluation budget (10,000 total evaluations for
\\texttt{{none}} and \\texttt{{keep}}; 9,990 search evaluations plus prefill and collision
re-evaluations for \\texttt{{v3}}) and equal wall time (0.08\\,s per run).

\\paragraph{{Host and Verification Integrity.}}
Host: \\texttt{{{cpu_text}}} on \\texttt{{{plat_text}}}.
Total paired runs: {len(raw_rows)} ({verified}/{len(raw_rows)} independently verified by
\\texttt{{rko-paper-set}}, {feasible}/{len(raw_rows)} feasible).
Measured CPU busy fraction across runs: mean {mean_busy:.3f}, max {max_busy:.3f};
{flagged} pairs exceeded the 0.85 load flag threshold and are retained without silent exclusion.

\\section{{Equal-Evaluation Regime (Fixed Work)}}
\\begin{{center}}
\\small
\\begin{{tabular}}{{llrrrrrrrl}}
\\toprule
{hdr_fixed}
\\midrule
{fixed_rows}
\\bottomrule
\\end{{tabular}}
\\end{{center}}

\\section{{Equal-Wall-Time Regime (0.08\\,s per Run)}}
\\begin{{center}}
\\small
\\begin{{tabular}}{{llrrrrrrrl}}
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
  \\item \\textbf{{\\texttt{{keep}} vs \\texttt{{none}}:}} {kn_label} --- {kn_act}.
  \\item \\textbf{{\\texttt{{v3}} vs \\texttt{{none}}:}} {vn_label} --- {vn_act}.
  \\item \\textbf{{\\texttt{{v3}} vs \\texttt{{keep}}:}} {vk_label} --- {vk_act}.
\\end{{itemize}}
All options remain opt-in; no default promotion is performed without independent confirmation
under \\#115. Negative and inconclusive outcomes are retained as valid scientific evidence.
\\end{{document}}
"""


def write_artifacts(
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
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
