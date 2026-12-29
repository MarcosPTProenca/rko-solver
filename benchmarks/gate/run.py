"""The canonical promotion gate: baseline against candidate over paired native runs (#115).

Objective:
- Run one command that compares two `rko-gate` builds, prints a per-family table and verdict,
  exits non-zero on failure and keeps every raw run with its provenance.

Technical approach:
- Pairs run back to back in the randomized, balanced AB/BA order of
  `benchmarks.measurement.paired.run_interleaved`, with one seed per pair and equal evaluations.
- Margins of generated families are frozen from baseline runs on the calibration cohort and
  written to the output before the first trial. Public `paper-*` families compare relative
  differences `(candidate - baseline) / |baseline|`, whose margin is the fraction itself.

Flow (pseudocode):
1. Resolve arms, families and instances; refuse fewer than 15 instances without `--smoke`.
2. Write the plan, then freeze and write every margin.
3. Run and check every pair, writing each as it finishes.
4. Collapse seeds per instance, apply the non-inferiority test and write the verdict.

Important criteria:
- Fail closed: an untrusted run or a pair with different fingerprints aborts with exit 2.
- A family with an infeasible incumbent on either side fails.
- A smoke run, or a run on the calibration cohort, is marked non-qualifying.
- The output file must not exist; results are never overwritten.

Inputs/Outputs:
- Input: see `--help`.
- Output: a JSONL file (plan, margins, pairs, verdict) and a table on standard output.
- Exit status: 0 pass, 1 non-inferiority not shown, 2 invalid run or arguments.

Usage:
    python3 -m benchmarks.gate.run --baseline origin/main --candidate HEAD \
        --cohort confirmation --evaluations 20000 --output /tmp/gate.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import tempfile
from benchmarks.gate import build
from benchmarks.gate import solvers
from benchmarks.gate.non_inferiority import MIN_INSTANCES
from benchmarks.gate.non_inferiority import PAPER_FAMILIES
from benchmarks.gate.non_inferiority import GateVerdict
from benchmarks.gate.non_inferiority import evaluate_non_inferiority
from benchmarks.gate.non_inferiority import freeze_margin
from benchmarks.gate.non_inferiority import resolve_families
from benchmarks.measurement.arms import CommandArm
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.paired import run_interleaved
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import TextIO

SCHEMA = "rko-gate-run-1"
MODES = ("brkga_ils", "default", "multistart")


class Campaign:
    """Run the trials of one gate invocation and write the evidence.

    Responsibilities:
    - Select the instances of every family.
    - Freeze margins, run and check pairs, and decide the verdict.

    Attributes:
        options (argparse.Namespace): Parsed command line.
        arms (dict[str, solvers.Arm]): Baseline as "A", candidate as "B".
        sink (TextIO): Open JSONL output.
    """

    def __init__(
        self, options: argparse.Namespace, arms: dict[str, solvers.Arm], sink: TextIO
    ) -> None:
        """Keep the run options.

        Args:
            options (argparse.Namespace): Parsed command line.
            arms (dict[str, solvers.Arm]): Arms "A" (baseline) and "B" (candidate).
            sink (TextIO): Open JSONL output.
        """
        self.options = options
        self.arms = arms
        self.sink = sink

    def write(self, kind: str, record: dict[str, Any]) -> None:
        """Append one row and flush it.

        Args:
            kind (str): Row type.
            record (dict[str, Any]): Row content.
        """
        self.sink.write(json.dumps({"type": kind} | record) + "\n")
        self.sink.flush()

    def instances(self, family: str) -> list[solvers.Instance]:
        """Select the instances of a family and enforce the sample rule.

        Args:
            family (str): Family name.

        Returns:
            list[solvers.Instance]: At most `--instances` instances.

        Raises:
            solvers.GateError: If a qualifying run would have too few instances.
        """
        count = self.options.instances
        if family in PAPER_FAMILIES:
            chosen = solvers.paper_instances(family, self.options.cohort, self.options.paper_cache)[
                :count
            ]
        else:
            chosen = solvers.generated_instances(family, self.options.cohort, count)
        if len(chosen) < MIN_INSTANCES and not self.options.smoke:
            raise solvers.GateError(
                f"{family} has {len(chosen)} instances; at least {MIN_INSTANCES} are required "
                "(--smoke runs a non-qualifying check)"
            )
        return chosen

    def margin(self, family: str) -> float:
        """Freeze the margin of a family before any of its trials.

        Args:
            family (str): Family name.

        Returns:
            float: Absolute cost margin, or the relative fraction for a public family.
        """
        fraction = self.options.margin
        if family in PAPER_FAMILIES:
            return fraction
        baseline = self.arms["A"]
        costs = [
            solvers.solve(
                baseline,
                baseline,
                instance,
                self.options.evaluations,
                self.options.seed_start + instance.index,
            )["cost"]
            for instance in solvers.generated_instances(
                family, "calibration", self.options.instances
            )
        ]
        return freeze_margin(costs, fraction, self.options.floors.get(family, self.options.floor))

    def trials(self, family: str, instances: list[solvers.Instance]) -> tuple[list[float], int]:
        """Run every pair of a family.

        Args:
            family (str): Family name.
            instances (list[solvers.Instance]): Instances of the family.

        Returns:
            tuple[list[float], int]: One difference per instance (mean over its seeds), and the
                number of infeasible incumbents on either side.

        Raises:
            solvers.GateError: If a run is untrusted or a pair does not share the instance.
        """
        count = len(instances)
        start = self.options.seed_start

        def runner(name: str, seed: int) -> dict[str, Any]:
            return solvers.solve(
                self.arms[name],
                self.arms["A"],
                instances[(seed - start) % count],
                self.options.evaluations,
                seed,
            ) | {"seed": seed}

        pairs = run_interleaved(runner, count * self.options.replicates, start, start)
        differences: list[list[float]] = [[] for _ in instances]
        infeasible = 0
        for position, pair in enumerate(pairs):
            instance = instances[position % count]
            base, cand = pair["a"], pair["b"]
            if base["fingerprint"] != cand["fingerprint"]:
                raise solvers.GateError(f"{instance.name}: the arms solved different instances")
            difference = cand["cost"] - base["cost"]
            if family in PAPER_FAMILIES:
                if base["cost"] == 0.0:
                    raise solvers.GateError(f"{instance.name}: zero baseline cost")
                difference /= abs(base["cost"])
            differences[position % count].append(difference)
            infeasible += (not base["feasible"]) + (not cand["feasible"])
            self.write(
                "pair",
                {"family": family, "instance": instance.name, "difference": difference}
                | {"order": pair["order"], "baseline": base, "candidate": cand},
            )
        return [statistics.fmean(values) for values in differences], infeasible

    def run(self, families: tuple[str, ...]) -> bool:
        """Run the whole gate.

        Args:
            families (tuple[str, ...]): Families to evaluate.

        Returns:
            bool: Whether every family passed.
        """
        selected = {family: self.instances(family) for family in families}
        margins = {family: self.margin(family) for family in families}
        self.write("margins", {"margins": margins})
        differences: dict[str, list[float]] = {}
        infeasible: dict[str, int] = {}
        for family in families:
            differences[family], infeasible[family] = self.trials(family, selected[family])
        verdict = evaluate_non_inferiority(differences, margins, self.options.alpha)
        passed = verdict.passed and not any(infeasible.values())
        qualifying = not self.options.smoke and self.options.cohort != "calibration"
        self.write(
            "verdict",
            {"passed": passed, "qualifying": qualifying, "infeasible": infeasible}
            | {"families": [dataclasses.asdict(item) for item in verdict.families]},
        )
        print(render(verdict, infeasible, passed, qualifying))
        return passed


def render(verdict: GateVerdict, infeasible: dict[str, int], passed: bool, qualifying: bool) -> str:
    """Format the per-family table and the verdict.

    Args:
        verdict (GateVerdict): Statistics of every family.
        infeasible (dict[str, int]): Infeasible incumbents per family.
        passed (bool): Overall result.
        qualifying (bool): Whether the run may count as promotion evidence.

    Returns:
        str: Printable table.
    """
    lines = [
        f"{'family':<12}{'n':>4}{'mean diff':>13}{'upper':>13}{'margin':>13}"
        f"{'p':>9}{'holm':>9}{'infeas':>7}  result"
    ]
    for item in verdict.families:
        ok = item.passed and not infeasible[item.family]
        lines.append(
            f"{item.family:<12}{item.pairs:>4}{item.mean_diff:>13.5g}{item.upper_bound:>13.5g}"
            f"{item.margin:>13.5g}{item.p_value:>9.4f}{item.holm_threshold:>9.4f}"
            f"{infeasible[item.family]:>7}  {'pass' if ok else 'FAIL'}"
        )
    label = "" if qualifying else " (NON-QUALIFYING run: not promotion evidence)"
    lines.append(f"verdict: {'PASS' if passed else 'FAIL'}{label}")
    return "\n".join(lines)


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse and validate the command line.

    Args:
        argv (Sequence[str] | None): Arguments; None reads the process arguments.

    Returns:
        argparse.Namespace: Options with `families` and `floors` resolved.
    """
    parser = argparse.ArgumentParser(description="Paired non-inferiority promotion gate.")
    parser.add_argument("--baseline", required=True, help="rko-gate path or git revision")
    parser.add_argument("--candidate", required=True, help="rko-gate path or git revision")
    parser.add_argument("--baseline-paper-set", type=Path, help="rko-paper-set of a path arm")
    parser.add_argument("--candidate-paper-set", type=Path, help="rko-paper-set of a path arm")
    parser.add_argument("--baseline-mode", choices=MODES, default="brkga_ils")
    parser.add_argument("--candidate-mode", choices=MODES, default="brkga_ils")
    parser.add_argument("--families", help="default knapsack,rastrigin; 'all'; or a list")
    parser.add_argument("--cohort", choices=("calibration", "test", "confirmation"), default="test")
    parser.add_argument("--instances", type=int, default=MIN_INSTANCES)
    parser.add_argument("--replicates", type=int, default=1, help="seeds per instance")
    parser.add_argument("--evaluations", type=int, required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--floor", type=float, default=0.05)
    parser.add_argument("--floors", default="", help="family=value,... overriding --floor")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--paper-cache", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--smoke", action="store_true", help="allow few instances; non-qualifying")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(argv)
    if min(options.instances, options.replicates, options.evaluations) < 1:
        parser.error("--instances, --replicates and --evaluations must be positive")
    if options.seed_start < 0:
        parser.error("--seed-start must not be negative")
    if not (options.margin > 0.0 and options.floor > 0.0 and 0.0 < options.alpha < 1.0):
        parser.error("--margin and --floor must be positive and --alpha in (0, 1)")
    try:
        options.families = resolve_families(options.families)
        options.floors = {
            name: float(value)
            for name, value in (part.split("=") for part in options.floors.split(",") if part)
        }
    except ValueError as error:
        parser.error(str(error))
    if not set(options.floors) <= set(options.families):
        parser.error("--floors names a family that is not selected")
    return options


def prepare(options: argparse.Namespace, scratch: Path) -> tuple[dict[str, solvers.Arm], dict]:
    """Build or locate both arms.

    Args:
        options (argparse.Namespace): Parsed command line.
        scratch (Path): Temporary build directory.

    Returns:
        tuple[dict[str, solvers.Arm], dict]: Arms "A" and "B", and their provenance.
    """
    need_paper = any(family in PAPER_FAMILIES for family in options.families)
    arms: dict[str, solvers.Arm] = {}
    provenance: dict[str, Any] = {}
    for name, side in (("A", "baseline"), ("B", "candidate")):
        built = build.resolve(
            getattr(options, side),
            getattr(options, f"{side}_paper_set"),
            scratch / side,
            need_paper,
        )
        mode = getattr(options, f"{side}_mode")
        arms[name] = solvers.Arm(built.gate, built.paper, mode)
        provenance[side] = {"spec": getattr(options, side), "commit": built.commit, "mode": mode}
        for label, binary in (("gate", built.gate), ("paper_set", built.paper)):
            if binary is not None:
                identity = CommandArm((str(binary),)).provenance()
                provenance[side][f"{label}_sha256"] = identity["executable_sha256"]
    return arms, provenance


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate from the command line.

    Args:
        argv (Sequence[str] | None): Arguments; None reads the process arguments.

    Returns:
        int: 0 pass, 1 non-inferiority not shown, 2 invalid run.
    """
    options = parse(argv)
    try:
        sink = options.output.open("x", encoding="utf-8")
    except OSError as error:
        print(f"gate: cannot create {options.output}: {error}", file=sys.stderr)
        return 2
    with sink, tempfile.TemporaryDirectory(prefix="rko-gate-") as scratch:
        campaign = Campaign(options, {}, sink)
        try:
            campaign.arms, provenance = prepare(options, Path(scratch))
            plan = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(options).items()
            }
            campaign.write(
                "plan",
                {"schema": SCHEMA, "options": plan, "arms": provenance}
                | {"host": host_provenance()},
            )
            return 0 if campaign.run(options.families) else 1
        except (OSError, RuntimeError, ValueError) as error:
            campaign.write("error", {"message": str(error)})
            print(f"gate: invalid run: {error}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
