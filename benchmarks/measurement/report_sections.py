"""LaTeX fragments shared by the #279 component qualification reports.

Objective:
- Render the measuring-host line and the preregistered per-instance wins/ties/losses tables.

Technical approach:
- Read only the keys produced by `benchmarks.measurement.arms.host_provenance` and the
  `regime`, `contrast`, `instance` and `rel_gain` columns of raw paired rows.

Flow (pseudocode):
1. Format the host keys, or state that they were not recorded.
2. Count wins, ties and losses per `(regime, contrast, instance)` in first-appearance order.
3. Emit one tabular per regime with instances as rows and contrasts as columns.

Important criteria:
- Missing host data is never replaced by a guessed value.

Inputs/Outputs:
- Input: host provenance mapping and raw paired rows.
- Output: LaTeX source fragments.
"""

from __future__ import annotations

from typing import Any

TIE_TOLERANCE = 1e-12


def host_text(host: dict[str, Any]) -> str:
    """Describe the measuring host from the recorded provenance keys.

    Args:
        host (dict[str, Any]): Mapping returned by `host_provenance`, possibly empty.

    Returns:
        str: LaTeX-safe host description.
    """
    if not host.get("kernel"):
        return "not recorded in the committed data"
    text = f"{host.get('machine')}, {host.get('cpu_count')} CPUs, kernel {host.get('kernel')}"
    return text.replace("_", r"\_")


def instance_tables(raw_rows: list[dict[str, Any]]) -> str:
    """Render per-instance wins/ties/losses, one table per budget regime.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        str: LaTeX section with one tabular per regime.
    """
    counts: dict[tuple[str, str, str], list[int]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["instance"]))
        gain = float(row["rel_gain"])
        cell = counts.setdefault(key, [0, 0, 0])
        cell[0 if gain > TIE_TOLERANCE else 2 if gain < -TIE_TOLERANCE else 1] += 1
    regimes = list(dict.fromkeys(key[0] for key in counts))
    contrasts = list(dict.fromkeys(key[1] for key in counts))
    instances = list(dict.fromkeys(key[2] for key in counts))
    parts = ["\\section*{Per-instance wins/ties/losses}\n"]
    for regime in regimes:
        header = " & ".join(name.replace("_", r"\_") for name in contrasts)
        parts.append(
            f"\\noindent\\textbf{{{regime.replace('_', ' ')}}}\\par\\noindent\n"
            f"{{\\scriptsize\\begin{{tabular}}{{l{'r' * len(contrasts)}}}\n"
            f"\\hline\nInstance & {header} \\\\\n\\hline\n"
        )
        for instance in instances:
            cells = " & ".join(
                "/".join(str(value) for value in counts[(regime, name, instance)])
                if (regime, name, instance) in counts
                else "--"
                for name in contrasts
            )
            parts.append(f"{instance} & {cells} \\\\\n")
        parts.append("\\hline\n\\end{tabular}}\\par\\medskip\n")
    return "".join(parts)
