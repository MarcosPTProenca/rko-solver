"""LaTeX evidence report for the upstream RKO C++ 3.0 qualification study.

Objective:
- Turn the raw rows, summary and manifest of a study into a short LaTeX report with the decision
  tables, throughput, provenance, coverage gaps and two plot families: convergence curves and
  paired differences per seed.

Technical approach:
- Tables are rendered from `summary.json` and `manifest.json`; the plots are native TikZ
  coordinates generated from `convergence.csv` and `raw.csv`, so no plotting dependency is added.
- Text fields from the manifest are escaped for LaTeX before rendering.
- The report is a single self-contained `.tex` file; compilation is left to the caller.

Flow (pseudocode):
1. Load the summary, manifest, convergence rows and raw rows from a results folder.
2. Render the provenance, decision and throughput tables.
3. Render the convergence and paired-difference TikZ pictures.
4. Write the document, including the explicit coverage gaps and limitations.

Important criteria:
- Every number in the report comes from the results folder; nothing is typed by hand.
- Unsupported benchmark families are listed as gaps, not silently omitted.

Inputs/Outputs:
- Input: results folder written by `study.run_study`, and the output path of the `.tex` file.
- Output: the `.tex` file path.
"""

from __future__ import annotations

import csv
import json
import math
from benchmarks.upstream_v3.analysis import pair_rows
from benchmarks.upstream_v3.analysis import read_raw
from benchmarks.upstream_v3.protocol import ARMS
from benchmarks.upstream_v3.protocol import NATIVE_REFERENCE
from benchmarks.upstream_v3.protocol import REPOSITORY_REFERENCE
from pathlib import Path

COVERAGE_GAPS = (
    ("MDKP (multidimensional knapsack)", "no upstream decoder in RKO C++ 3.0; not run"),
    ("QAP (quadratic assignment)", "no upstream decoder in RKO C++ 3.0; not run"),
    ("Continuous families", "upstream 3.0 ships no continuous decoder; not run"),
    ("Upstream budgets per worker", "upstream budget is global; repository budgets are per search"),
    ("Decoder equivalence", "TSP cheapest insertion versus key-order tour; KP penalty differs"),
    ("Seeded reproducibility", "upstream NM scheduling reads the clock; trajectories can differ"),
    ("Host", "shared WSL host; load is recorded per run, not controlled"),
)
ARM_LABEL = {
    "rko_main": "repository (Rust)",
    "rko_v2_cpp": "RKO C++ v2 (repository)",
    NATIVE_REFERENCE: "RKO C++ 3.0 (native decoders)",
    REPOSITORY_REFERENCE: "RKO C++ 3.0 (repository decoder)",
}
PLOT_LABEL = {
    "rko_main": "repo Rust",
    "rko_v2_cpp": "repo C++ v2",
    NATIVE_REFERENCE: "upstream v3",
    REPOSITORY_REFERENCE: "upstream v3, repo decoder",
}
DECISION_ORDER = ("superior", "non-inferior", "inconclusive", "inferior")


def escape(text: object) -> str:
    """Escape the LaTeX special characters of a value.

    Args:
        text (object): Value to render; converted with `str`.

    Returns:
        str: Text safe for LaTeX body content.
    """
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def _fit(lines: list[str]) -> str:
    r"""Scale a tabular to the text width so that wide cells cannot overflow the page.

    Args:
        lines (list[str]): LaTeX lines of one tabular environment.

    Returns:
        str: The tabular wrapped in `\resizebox` to the line width.
    """
    body = "\n".join(lines)
    return "\\resizebox{\\linewidth}{!}{%\n" + body + "\n}"


def _ratio_cell(decision: dict[str, object]) -> str:
    """Format the geometric-mean ratio with its 95% interval.

    Args:
        decision (dict[str, object]): One decision record from the summary.

    Returns:
        str: Text of the form `1.02 [0.99, 1.05]`.
    """
    return f"{decision['geomean_ratio']:.3f} [{decision['ci_low']:.3f}, {decision['ci_high']:.3f}]"


def decision_table(summary: dict[str, object]) -> str:
    """Render the preregistered decisions for every comparison, family and regime.

    Args:
        summary (dict[str, object]): Summary written by `study.summarize`.

    Returns:
        str: A LaTeX tabular environment.
    """
    lines = [
        r"\begin{tabular}{p{3.6cm}p{3.6cm}lllrlrrl}",
        r"\hline",
        r"Arm & Reference & Regime & Family & Pairs & Ratio [95\% CI] & W/L & $p$ & Excluded & "
        r"Decision \\",
        r"\hline",
    ]
    decisions = summary["decisions"]
    exclusions = summary["exclusions"]
    for key in sorted(decisions):
        arm, reference, regime, family = key.split("|")
        decision = decisions[key]
        excluded = exclusions.get(key, 0)
        lines.append(
            f"{escape(ARM_LABEL[arm])} & {escape(ARM_LABEL[reference])} & {escape(regime)} & "
            f"{escape(family.upper())} & "
            f"{decision['pairs']} & {escape(_ratio_cell(decision))} & "
            f"{decision['wins']}/{decision['losses']} & {decision['sign_p']:.3f} & "
            f"{excluded} & {escape(decision['decision'])} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return _fit(lines)


def throughput_table(summary: dict[str, object]) -> str:
    """Render the median evaluations per second and peak memory of each arm.

    Args:
        summary (dict[str, object]): Summary written by `study.summarize`.

    Returns:
        str: A LaTeX tabular environment.
    """
    lines = [
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"Arm & Median evaluations/s & Median peak MiB \\",
        r"\hline",
    ]
    for arm in ARMS:
        record = summary["throughput"][arm]
        lines.append(
            f"{escape(ARM_LABEL[arm])} & {record['median_evaluations_per_second']:.0f} & "
            f"{record['median_peak_mib']:.1f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return _fit(lines)


def provenance_table(manifest: dict[str, object]) -> str:
    """Render the digests, compilers and host of the study.

    Args:
        manifest (dict[str, object]): Manifest written by `study.manifest`.

    Returns:
        str: A LaTeX tabular environment.
    """
    lines = [
        r"\begin{tabular}{ll}",
        r"\hline",
        r"Item & Value \\",
        r"\hline",
        f"Repository commit & {escape(manifest['repository_commit'])} \\\\",
        f"Archive SHA-256 & {escape(manifest['archive']['sha256'])} \\\\",
    ]
    for problem, build in manifest["builds"].items():
        lines.append(f"{escape(problem)} binary SHA-256 & {escape(build['binary_sha256'])} \\\\")
        lines.append(f"{escape(problem)} compiler & {escape(build['compiler'])} \\\\")
    for arm, digest in manifest["repository_binaries"].items():
        lines.append(f"{escape(arm)} binary SHA-256 & {escape(digest)} \\\\")
    host = manifest["host"]
    lines.append(f"CPU & {escape(host['cpu'])}, {escape(host['logical_cpus'])} logical \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return _fit(lines)


def gaps_table() -> str:
    """Render the explicit coverage gaps and limitations of the study.

    Returns:
        str: A LaTeX tabular environment listing each gap and its consequence.
    """
    lines = [r"\begin{tabular}{p{4.2cm}p{9cm}}", r"\hline", r"Item & Consequence \\", r"\hline"]
    for item, consequence in COVERAGE_GAPS:
        lines.append(f"{escape(item)} & {escape(consequence)} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return _fit(lines)


def _scale(value: float, low: float, high: float, width: float) -> float:
    """Map a value into a horizontal or vertical axis length.

    Args:
        value (float): Value to map.
        low (float): Lower bound of the data range.
        high (float): Upper bound of the data range.
        width (float): Axis length in centimetres.

    Returns:
        float: Position on the axis; the midpoint when the range is degenerate.
    """
    if high <= low:
        return width / 2
    return (value - low) / (high - low) * width


def convergence_picture(conv: list[dict[str, str]], family: str) -> str:
    """Render mean normalized quality against the evaluation budget for one family.

    Args:
        conv (list[dict[str, str]]): Rows of `convergence.csv`.
        family (str): `tsp` or `kp`.

    Returns:
        str: A TikZ picture with one polyline per arm and a legend.
    """
    rows = [row for row in conv if row["family"] == family]
    budgets = sorted({int(row["budget"]) for row in rows})
    if not budgets:
        return ""
    xs = {
        budget: _scale(math.log10(budget), math.log10(budgets[0]), math.log10(budgets[-1]), 9.0)
        for budget in budgets
    }
    lines = [r"\begin{tikzpicture}[x=1cm,y=1cm]"]
    lines.extend(_convergence_axes(budgets, xs))
    for index, arm in enumerate(ARMS):
        lines.extend(_convergence_arm(rows, arm, budgets, xs, index))
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def _convergence_axes(budgets: list[int], xs: dict[int, float]) -> list[str]:
    """Return the TikZ axes and budget ticks of the convergence picture.

    Args:
        budgets (list[int]): Sorted budgets of the grid.
        xs (dict[int, float]): Horizontal coordinate of each budget.

    Returns:
        list[str]: TikZ drawing commands for the axes and ticks.
    """
    lines = [
        r"\draw[->] (0,0) -- (9.4,0) node[right] {evaluations (log scale)};",
        r"\draw[->] (0,0) -- (0,4.4) node[above] {mean normalized quality};",
    ]
    for budget in budgets:
        lines.append(rf"\draw ({xs[budget]:.3f},0) -- ++(0,-0.08) node[below] {{{budget}}};")
    return lines


def _convergence_arm(
    rows: list[dict[str, str]], arm: str, budgets: list[int], xs: dict[int, float], index: int
) -> list[str]:
    """Return the TikZ polyline and legend entry of one arm, or nothing if it has no rows.

    Args:
        rows (list[dict[str, str]]): Convergence rows of one family.
        arm (str): Arm to draw.
        budgets (list[int]): Sorted budgets of the grid.
        xs (dict[int, float]): Horizontal coordinate of each budget.
        index (int): Position of the arm, which sets the legend height.

    Returns:
        list[str]: TikZ commands for the arm; empty when it has no points.
    """
    points = []
    for budget in budgets:
        match = [row for row in rows if row["arm"] == arm and int(row["budget"]) == budget]
        if match:
            y = float(match[0]["mean_normalized"]) * 4.0
            points.append(f"({xs[budget]:.3f},{y:.3f})")
    if not points:
        return []
    colour = CONVERGENCE_COLOURS[arm]
    return [
        rf"\draw[{colour}, thick] plot coordinates {{{' '.join(points)}}};",
        rf"\node[{colour}, anchor=west] at (9.5,{3.9 - 0.4 * index:.2f}) "
        rf"{{{escape(PLOT_LABEL[arm])}}};",
    ]


CONVERGENCE_COLOURS = {
    "rko_main": "blue",
    "rko_v2_cpp": "teal",
    NATIVE_REFERENCE: "red",
    REPOSITORY_REFERENCE: "orange",
}


def paired_picture(
    raw: list[dict[str, object]], arm: str, reference: str, regime: str, budget: str, family: str
) -> str:
    """Render per-seed log quality ratios of one arm against the reference, one dot per pair.

    Args:
        raw (list[dict[str, object]]): Raw rows restored by `study.read_raw`.
        arm (str): Arm compared with the reference.
        reference (str): Reference arm of the comparison.
        regime (str): `fixed_work` or `equal_time`.
        budget (str): Budget as written in the raw rows (`""` for equal time).
        family (str): `tsp` or `kp`.

    Returns:
        str: A TikZ picture of log ratios; the zero line marks equal quality.
    """
    pairs = [
        item
        for item in pair_rows(raw, arm, reference, regime, budget)
        if _family(raw, item[0]) == family
    ]
    if not pairs:
        return ""
    logs = [math.log(ratio) for _, _, ratio in pairs]
    bound = max(0.05, max(abs(value) for value in logs))
    lines = [r"\begin{tikzpicture}[x=1cm,y=1cm]"]
    lines.append(r"\draw[gray] (0,2) -- (9,2);")
    lines.append(r"\draw[->] (0,0) -- (9.2,0) node[right] {pair index};")
    lines.append(r"\node[anchor=east] at (-0.1,2) {0};")
    lines.append(rf"\node[anchor=east] at (-0.1,3.7) {{$+{bound:.2f}$}};")
    lines.append(rf"\node[anchor=east] at (-0.1,0.3) {{$-{bound:.2f}$}};")
    for index, value in enumerate(logs):
        y = 2 + (value / bound) * 1.7
        x = 0.4 + index * (8.4 / max(1, len(logs) - 1))
        lines.append(rf"\fill[blue] ({x:.3f},{y:.3f}) circle (0.05);")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def _family(raw: list[dict[str, object]], instance: str) -> str:
    """Return the family of an instance found in the raw rows.

    Args:
        raw (list[dict[str, object]]): Raw rows.
        instance (str): Instance name.

    Returns:
        str: `tsp` or `kp`.

    Raises:
        ValueError: If the instance is absent.
    """
    for row in raw:
        if row["instance"] == instance:
            return str(row["family"])
    raise ValueError(f"instance not found: {instance}")


def admissibility_text(raw: list[dict[str, object]]) -> str:
    """Describe how many equal-time runs passed the host-load rule, from the raw rows.

    Args:
        raw (list[dict[str, object]]): Raw rows restored by `study.read_raw`.

    Returns:
        str: One LaTeX sentence giving the admissible count and the external-load range.
    """
    timed = [row for row in raw if row["regime"] == "equal_time"]
    if not timed:
        return "No equal-time runs were executed in this folder."
    clean = sum(1 for row in timed if row["clean"] is True)
    loads = [float(row["external_load"]) for row in timed]
    return (
        f"Equal-time runs admissible under the host-load rule: {clean} of {len(timed)}. "
        f"External load ranged from {min(loads):.3f} to {max(loads):.3f} of host capacity "
        f"(limit 0.25)."
    )


def render_document(results: Path) -> str:
    """Render the complete LaTeX report from a results folder.

    Args:
        results (Path): Study folder holding `raw.csv`, `summary.json`, `convergence.csv` and
            `manifest.json`.

    Returns:
        str: Full LaTeX source.
    """
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    with (results / "convergence.csv").open(encoding="utf-8", newline="") as handle:
        conv = list(csv.DictReader(handle))
    raw = read_raw(results / "raw.csv")
    fixed_budget = str(manifest["protocol"]["final_budget"])
    pictures = []
    for family in ("tsp", "kp"):
        pictures.append(rf"\subsection*{{{family.upper()}: convergence}}")
        pictures.append(convergence_picture(conv, family))
        for reference in (NATIVE_REFERENCE, REPOSITORY_REFERENCE):
            label = escape(ARM_LABEL[reference])
            pictures.append(
                rf"\subsection*{{{family.upper()}: repository (Rust) versus {label}, fixed work}}"
            )
            pictures.append(
                paired_picture(raw, "rko_main", reference, "fixed_work", fixed_budget, family)
            )
    body = [
        r"\section*{Protocol and provenance}",
        provenance_table(manifest),
        r"\section*{Decisions (preregistered rule)}",
        escape(admissibility_text(raw)),
        decision_table(summary),
        r"\section*{Throughput and peak memory (fixed work, largest budget)}",
        throughput_table(summary),
        r"\section*{Convergence and paired differences}",
        *pictures,
        r"\section*{Coverage gaps and limitations}",
        gaps_table(),
    ]
    preamble = "\n".join(
        [
            r"\documentclass[10pt,a4paper]{article}",
            r"\usepackage[margin=2cm]{geometry}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{graphicx}",
            r"\usepackage{tikz}",
            r"\usepackage{amsmath}",
            r"\usepackage{array}",
            r"\title{Qualification of the supplied RKO C++ 3.0 reference (issue 230)}",
            r"\author{}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
        ]
    )
    return preamble + "\n" + "\n\n".join(body) + "\n" + r"\end{document}" + "\n"


def write_report(results: Path, output: Path) -> Path:
    """Write the LaTeX report for a results folder.

    Args:
        results (Path): Results folder written by the study.
        output (Path): Destination `.tex` file; its folder must exist.

    Returns:
        Path: The written file.
    """
    output.write_text(render_document(results), encoding="utf-8")
    return output
