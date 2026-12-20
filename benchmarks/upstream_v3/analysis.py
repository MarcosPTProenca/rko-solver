"""Paired decisions, throughput and convergence of the upstream RKO C++ 3.0 study.

Objective:
- Turn the verified raw rows of a study into the preregistered decisions (non-inferior, superior,
  inferior or inconclusive), the exclusion counts, the throughput and the convergence table.

Technical approach:
- Each pair (instance, seed) gives one advantage ratio, oriented so that values above one favour the
  arm. The geometric mean and a 5000-resample bootstrap interval over pairs are computed with
  `benchmarks.measurement.paired`, and the exact two-sided sign test gives the win/loss p-value.
- Decisions use the lower bound against the non-inferiority margin, and superiority also needs the
  sign test. Only rows that exited cleanly, are feasible and are consistent enter a ratio.
- Raw CSV cells are restored to typed values before any aggregation, so a malformed cell fails
  loudly instead of being read as a number.

Flow (pseudocode):
1. Read `raw.csv` and restore integer, float and boolean fields.
2. For each comparison, regime and family, pair the arm with its reference per (instance, seed).
3. Decide each pooled family and each instance from the paired ratios; count exclusions.
4. Summarize throughput at the largest fixed budget and mean normalized convergence per budget.
5. Write `summary.json` and `convergence.csv`.

Important criteria:
- Non-inferiority: the bootstrap lower bound is at least 1 - margin.
- Superiority: the lower bound is above 1.0 and the sign-test p-value is below alpha.
- Inferiority: the upper bound is below 1 - margin; otherwise the decision is inconclusive.
- Equal-time rows are admissible only when their host load was within the preregistered limit.

Inputs/Outputs:
- Input: raw rows (list of dicts) or a results folder containing `raw.csv`, and a `Protocol`.
- Output: decision dictionaries, paired tuples, throughput and convergence rows, and written files.
"""

from __future__ import annotations

import benchmarks.measurement.paired as paired
import csv
import json
import math
import random
import statistics
from benchmarks.upstream_v3.protocol import ARMS
from benchmarks.upstream_v3.protocol import COMPARISONS
from benchmarks.upstream_v3.protocol import Protocol
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

FAMILIES = ("tsp", "kp")
INTEGER_FIELDS = ("size", "seed", "position", "exit_code", "max_rss_kib")
COUNT_FIELDS = ("evaluations", "refused", "budget")
FLOAT_FIELDS = (
    "wall_seconds",
    "user_seconds",
    "system_seconds",
    "host_busy",
    "external_load",
    "first_evaluation_seconds",
    "objective",
    "quality",
    "recomputed",
)
BOOLEAN_FIELDS = ("feasible", "consistent", "clean")


@dataclass(frozen=True, slots=True)
class Cell:
    """One comparison under one regime and budget.

    Attributes:
        arm (str): Arm under comparison.
        reference (str): Reference arm.
        regime (str): `fixed_work` or `equal_time`.
        budget (str): Budget as written in the raw rows; `""` for equal time.
    """

    arm: str
    reference: str
    regime: str
    budget: str

    @property
    def label(self) -> str:
        """Return the prefix of the summary keys of this cell.

        Returns:
            str: `arm|reference|regime`.
        """
        return f"{self.arm}|{self.reference}|{self.regime}"


def paired_quality_ratio(family: str, arm_quality: float, reference_quality: float) -> float:
    """Return the arm-over-reference quality ratio, where values above one favour the arm.

    Args:
        family (str): `tsp` (quality is tour length, lower is better) or `kp` (profit).
        arm_quality (float): Quality of the arm's solution.
        reference_quality (float): Quality of the reference solution on the same instance and seed.

    Returns:
        float: Positive ratio; above one when the arm is better.

    Raises:
        ValueError: If a quality is not positive, so the ratio is undefined.
    """
    if arm_quality <= 0 or reference_quality <= 0:
        raise ValueError("quality ratios need positive qualities")
    if family == "tsp":
        return reference_quality / arm_quality
    return arm_quality / reference_quality


def decide(ratios: list[float], protocol: Protocol) -> dict[str, object]:
    """Apply the preregistered decision rule to paired quality ratios.

    Args:
        ratios (list[float]): Paired ratios where values above one favour the arm.
        protocol (Protocol): Study parameters with the margin, alpha and bootstrap settings.

    Returns:
        dict[str, object]: Pair count, geometric-mean ratio, 95% bounds, sign-test wins and
            losses, p-value and the decision label.

    Raises:
        ValueError: If no ratio is given.
    """
    if not ratios:
        raise ValueError("no paired ratios to decide on")
    rng = random.Random(protocol.bootstrap_seed)
    centre, low, high = paired.bootstrap_ratio_ci(ratios, rng, protocol.bootstrap_samples)
    wins = sum(1 for value in ratios if value > 1.0)
    losses = sum(1 for value in ratios if value < 1.0)
    p_value = paired.sign_test_p(wins, losses)
    return {
        "pairs": len(ratios),
        "geomean_ratio": centre,
        "ci_low": low,
        "ci_high": high,
        "wins": wins,
        "losses": losses,
        "sign_p": p_value,
        "decision": _label(low, high, p_value, protocol),
    }


def _label(low: float, high: float, p_value: float, protocol: Protocol) -> str:
    """Return the decision label for one set of bounds and a sign-test p-value.

    Args:
        low (float): Lower 95% bound of the geometric-mean ratio.
        high (float): Upper 95% bound of the geometric-mean ratio.
        p_value (float): Two-sided exact sign-test p-value.
        protocol (Protocol): Study parameters with the margin and alpha.

    Returns:
        str: `superior`, `non-inferior`, `inferior` or `inconclusive`.
    """
    if low >= 1.0 and p_value < protocol.alpha:
        return "superior"
    if low >= 1.0 - protocol.margin:
        return "non-inferior"
    if high < 1.0 - protocol.margin:
        return "inferior"
    return "inconclusive"


def is_valid(row: dict[str, object]) -> bool:
    """Tell whether a raw row is a verified, consistent and feasible solution.

    Args:
        row (dict[str, object]): One raw row.

    Returns:
        bool: True when the run exited cleanly and its solution is feasible and consistent.
    """
    return (
        row["exit_code"] == 0
        and row["feasible"] is True
        and row["consistent"] is True
        and row["clean"] is True
    )


def pair_rows(
    rows: list[dict[str, object]], arm: str, reference: str, regime: str, budget: str
) -> list[tuple[str, int, float]]:
    """Pair an arm's verified rows with the reference rows of the same instance and seed.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm whose quality is compared with the reference.
        reference (str): Reference arm of the comparison.
        regime (str): Regime to select.
        budget (str): Budget to select, as written in the raw row (`""` for equal time).

    Returns:
        list[tuple[str, int, float]]: Per pair: instance, seed and the paired ratio.

    Raises:
        ValueError: If a pair is missing its reference row.
    """
    if not any(row["arm"] == reference for row in rows):
        return []
    index = _index(rows, regime, budget)
    pairs: list[tuple[str, int, float]] = []
    for (instance, seed, name), row in index.items():
        pair = _pair(index, row, instance, seed, reference) if name == arm else None
        if pair is not None:
            pairs.append(pair)
    return pairs


def _index(
    rows: list[dict[str, object]], regime: str, budget: str
) -> dict[tuple[object, object, object], dict[str, object]]:
    """Index the rows of one regime and budget by instance, seed and arm.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        regime (str): Regime to select.
        budget (str): Budget to select, as written in the raw row.

    Returns:
        dict[tuple[object, object, object], dict[str, object]]: Rows keyed by instance, seed, arm.
    """
    return {
        (row["instance"], row["seed"], row["arm"]): row
        for row in rows
        if row["regime"] == regime and str(row["budget"]) == budget
    }


def _pair(
    index: dict[tuple[object, object, object], dict[str, object]],
    row: dict[str, object],
    instance: object,
    seed: object,
    reference: str,
) -> tuple[str, int, float] | None:
    """Return the paired ratio of one arm row, or None when either side is invalid.

    Args:
        index (dict): Rows of the selected regime and budget keyed by instance, seed and arm.
        row (dict[str, object]): The arm's row of this pair.
        instance (object): Instance name of the pair.
        seed (object): Seed of the pair.
        reference (str): Reference arm of the comparison.

    Returns:
        tuple[str, int, float] | None: Instance, seed and ratio, or None if excluded.

    Raises:
        ValueError: If the reference row of the pair is missing.
    """
    baseline = index.get((instance, seed, reference))
    if baseline is None:
        raise ValueError(f"missing reference row for {instance} seed {seed}")
    if not (is_valid(row) and is_valid(baseline)):
        return None
    ratio = paired_quality_ratio(row["family"], float(row["quality"]), float(baseline["quality"]))
    return str(instance), int(seed), ratio


def summarize(rows: list[dict[str, object]], protocol: Protocol) -> dict[str, object]:
    """Summarize the study: decisions per family and instance, exclusions and throughput.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        protocol (Protocol): Study parameters.

    Returns:
        dict[str, object]: Keys `decisions`, `exclusions` and `throughput`.
    """
    families = {str(row["instance"]): str(row["family"]) for row in rows}
    decisions: dict[str, object] = {}
    exclusions: dict[str, int] = {}
    for cell in _cells(protocol):
        _add_family_cells(rows, cell, families, protocol, decisions, exclusions)
        _add_instance_cells(rows, cell, families, protocol, decisions)
    throughput = {arm: _throughput(rows, arm) for arm in ARMS}
    return {"decisions": decisions, "exclusions": exclusions, "throughput": throughput}


def _add_family_cells(
    rows: list[dict[str, object]],
    cell: Cell,
    families: dict[str, str],
    protocol: Protocol,
    decisions: dict[str, object],
    exclusions: dict[str, int],
) -> None:
    """Add the pooled decision and exclusion count of each family for one cell.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        cell (Cell): Comparison, regime and budget.
        families (dict[str, str]): Family of each instance name.
        protocol (Protocol): Study parameters.
        decisions (dict[str, object]): Decisions to extend in place.
        exclusions (dict[str, int]): Exclusion counts to extend in place.
    """
    for family in FAMILIES:
        pooled = _values(rows, cell, lambda name, fam=family: families[name] == fam)
        key = f"{cell.label}|{family}"
        if pooled:
            decisions[key] = decide(pooled, protocol)
        exclusions[key] = _exclusions(rows, cell, family)


def _add_instance_cells(
    rows: list[dict[str, object]],
    cell: Cell,
    families: dict[str, str],
    protocol: Protocol,
    decisions: dict[str, object],
) -> None:
    """Add the decision of each single instance for one cell.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        cell (Cell): Comparison, regime and budget.
        families (dict[str, str]): Instance names; only their keys are used.
        protocol (Protocol): Study parameters.
        decisions (dict[str, object]): Decisions to extend in place.
    """
    for instance in sorted(families):
        single = _values(rows, cell, lambda name, target=instance: name == target)
        if single:
            decisions[f"{cell.label}|instance:{instance}"] = decide(single, protocol)


def _cells(protocol: Protocol) -> list[Cell]:
    """Return every comparison under both regimes, at the decision budget for fixed work.

    Args:
        protocol (Protocol): Study parameters; the fixed-work budget is `final_budget`.

    Returns:
        list[Cell]: One cell per comparison and regime.
    """
    selectors = (("fixed_work", str(protocol.final_budget)), ("equal_time", ""))
    return [
        Cell(arm, reference, regime, budget)
        for arm, reference in COMPARISONS
        for regime, budget in selectors
    ]


def _values(rows: list[dict[str, object]], cell: Cell, keep: Callable[[str], bool]) -> list[float]:
    """Return the paired ratios of a cell whose instance passes a filter.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        cell (Cell): Comparison, regime and budget to select.
        keep: Callable taking an instance name and returning whether to keep its pairs.

    Returns:
        list[float]: Paired ratios of the kept instances.
    """
    pairs = pair_rows(rows, cell.arm, cell.reference, cell.regime, cell.budget)
    return [ratio for instance, _, ratio in pairs if keep(instance)]


def _exclusions(rows: list[dict[str, object]], cell: Cell, family: str) -> int:
    """Count raw rows excluded because they failed verification.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        cell (Cell): Comparison, regime and budget to select.
        family (str): Family to select.

    Returns:
        int: Number of invalid rows of the cell's arms and the family.
    """
    arms = (cell.arm, cell.reference)
    return sum(
        1
        for row in rows
        if row["arm"] in arms
        and row["regime"] == cell.regime
        and str(row["budget"]) == cell.budget
        and row["family"] == family
        and not is_valid(row)
    )


def _throughput(rows: list[dict[str, object]], arm: str) -> dict[str, float]:
    """Summarize evaluations per wall-clock second at the largest fixed budget for one arm.

    The largest budget keeps the process startup share of the wall time small.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm to summarize.

    Returns:
        dict[str, float]: Median evaluations per second and median peak memory in MiB; NaN when the
            arm has no fixed-work rows.
    """
    selected = _largest_budget_rows(rows, arm)
    if not selected:
        return {"median_evaluations_per_second": math.nan, "median_peak_mib": math.nan}
    rates = [float(row["evaluations"]) / float(row["wall_seconds"]) for row in selected]
    memory = [int(row["max_rss_kib"]) / 1024.0 for row in selected]
    return {
        "median_evaluations_per_second": statistics.median(rates),
        "median_peak_mib": statistics.median(memory),
    }


def _largest_budget_rows(rows: list[dict[str, object]], arm: str) -> list[dict[str, object]]:
    """Return the fixed-work rows of one arm at the largest budget present.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm to select.

    Returns:
        list[dict[str, object]]: Matching rows; empty when no fixed-work row exists.
    """
    selected = _fixed_rows(rows, arm)
    largest = max((int(row["budget"]) for row in selected), default=0)
    return [row for row in selected if int(row["budget"]) == largest]


def _fixed_rows(rows: list[dict[str, object]], arm: str) -> list[dict[str, object]]:
    """Return the fixed-work rows of one arm that report an evaluation count.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm to select.

    Returns:
        list[dict[str, object]]: Matching rows in file order.
    """
    return [
        row
        for row in rows
        if row["regime"] == "fixed_work" and row["evaluations"] != "" and row["arm"] == arm
    ]


def convergence(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return mean normalized quality per arm, family and budget for the convergence plot.

    Quality is normalized per instance by the best objective observed over all arms and budgets,
    so 1.0 marks the best solution seen; the mean is taken over seeds.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study, including the fixed-work grid.

    Returns:
        list[dict[str, object]]: Rows with family, arm, budget, mean normalized quality and count.
    """
    fixed = [row for row in rows if row["regime"] == "fixed_work" and is_valid(row)]
    best = _best_quality(fixed)
    groups: dict[tuple[str, str, int], list[float]] = {}
    for row in fixed:
        key = (str(row["family"]), str(row["arm"]), int(row["budget"]))
        groups.setdefault(key, []).append(_normalized(row, best))
    return [
        {
            "family": family,
            "arm": arm,
            "budget": budget,
            "mean_normalized": statistics.fmean(values),
            "n": len(values),
        }
        for (family, arm, budget), values in sorted(groups.items())
    ]


def _best_quality(rows: list[dict[str, object]]) -> dict[str, float]:
    """Return the best objective of each instance: lowest tour for TSP, highest profit for KP.

    Args:
        rows (list[dict[str, object]]): Valid fixed-work rows.

    Returns:
        dict[str, float]: Best quality keyed by instance name.
    """
    best: dict[str, float] = {}
    for row in rows:
        value = float(row["quality"])
        name = str(row["instance"])
        if row["family"] == "tsp":
            best[name] = min(best.get(name, math.inf), value)
        else:
            best[name] = max(best.get(name, -math.inf), value)
    return best


def _normalized(row: dict[str, object], best: dict[str, float]) -> float:
    """Return one row's quality divided by the instance's best, so that 1.0 is the best.

    Args:
        row (dict[str, object]): A valid fixed-work row.
        best (dict[str, float]): Best quality per instance.

    Returns:
        float: Normalized quality, at most one for TSP and KP alike.
    """
    value = float(row["quality"])
    if row["family"] == "tsp":
        return best[str(row["instance"])] / value
    return value / best[str(row["instance"])]


def read_raw(path: Path) -> list[dict[str, object]]:
    """Read `raw.csv` and restore the field types used by the analysis.

    Args:
        path (Path): Raw CSV written by `run_study`.

    Returns:
        list[dict[str, object]]: Rows with integers, floats and booleans restored; empty counts
            stay the empty string.

    Raises:
        ValueError: If a boolean cell holds an unexpected value.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return [_restore(raw) for raw in csv.DictReader(handle)]


def _restore(raw: dict[str, str]) -> dict[str, object]:
    """Restore the typed fields of one raw CSV row.

    Args:
        raw (dict[str, str]): One row as read by `csv.DictReader`.

    Returns:
        dict[str, object]: The row with typed values.

    Raises:
        ValueError: If a boolean cell is neither `True` nor `False`.
    """
    row: dict[str, object] = dict(raw)
    for name in INTEGER_FIELDS:
        row[name] = int(raw[name])
    for name in COUNT_FIELDS:
        row[name] = _optional(raw[name], int)
    for name in FLOAT_FIELDS:
        row[name] = _optional(raw[name], float)
    for name in BOOLEAN_FIELDS:
        if raw[name] not in ("True", "False"):
            raise ValueError(f"unexpected boolean in {name}: {raw[name]!r}")
        row[name] = raw[name] == "True"
    return row


def _optional(value: str, convert: Callable[[str], object]) -> object:
    """Convert a CSV cell, keeping an empty cell as the empty string.

    Args:
        value (str): Raw cell text.
        convert: Callable converting non-empty text to a number.

    Returns:
        object: The converted value, or `""` for an empty cell.
    """
    return convert(value) if value != "" else ""


def write_analysis(results: Path, protocol: Protocol) -> None:
    """Write `summary.json` and `convergence.csv` from the raw rows of a study folder.

    Args:
        results (Path): Folder containing `raw.csv`.
        protocol (Protocol): Study parameters used for the decisions.

    Raises:
        FileNotFoundError: If `raw.csv` is missing.
    """
    rows = read_raw(results / "raw.csv")
    summary = summarize(rows, protocol)
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    with (results / "convergence.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("family", "arm", "budget", "mean_normalized", "n"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(convergence(rows))
