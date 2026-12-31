"""One solve of one gate instance by one arm, with every per-run check (#115).

Objective:
- Give the gate runner one interface over the generated families of `rko-gate` and the public
  #178 instances of `rko-paper-set`, and refuse any result that cannot be trusted.

Technical approach:
- Generated families: run `rko-gate solve`, then have a referee binary (the baseline) rebuild the
  instance and re-score the reported keys with `rko-gate verify`, so a candidate does not certify
  itself.
- Public families: take the pinned cohorts of `benchmarks.gate.public_set`, run
  `rko-paper-set solve`, then have the baseline's binary re-score the reported keys with
  `rko-paper-set verify`.

Flow (pseudocode):
1. List the instances of a family.
2. Solve one of them with one arm and seed.
3. Check identity, work, finiteness and verification, and return one record.

Important criteria:
- Any failed command, wrong identity, work different from the budget, non-finite cost or failed
  verification raises `GateError`; nothing is skipped or recorded as zero.
- Costs are minimized; MDKP profit is negated.

Inputs/Outputs:
- Input: arm binaries and modes, evaluation budget, instance and seed.
- Output: a JSON-compatible run record.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from benchmarks.gate import public_set
from benchmarks.paper_set import catalog
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class GateError(RuntimeError):
    """Raised when a run or a pair cannot be trusted."""


@dataclass(frozen=True, slots=True)
class Arm:
    """One side of the comparison.

    Attributes:
        gate (Path): `rko-gate` executable.
        paper (Path | None): `rko-paper-set` executable, needed only for `paper-*` families.
        mode (str): `brkga_ils`, `default` or `multistart`.
    """

    gate: Path
    paper: Path | None
    mode: str

    def paper_mode(self) -> str:
        """Map the mode to the two `rko-paper-set` accepts.

        Returns:
            str: `multistart`, or `default` (its ten-algorithm portfolio) for any other mode.
        """
        return "multistart" if self.mode == "multistart" else "default"


@dataclass(frozen=True, slots=True)
class Instance:
    """One instance of a family.

    Attributes:
        family (str): Gate family name.
        cohort (str): `calibration`, `test` or `confirmation`.
        index (int): Index inside the cohort or inside a multi-instance file.
        name (str): Readable identifier.
        path (Path | None): Verified instance file of a public family.
        digest (str | None): Pinned SHA-256 of that file.
    """

    family: str
    cohort: str
    index: int
    name: str
    path: Path | None = None
    digest: str | None = None


def generated_instances(family: str, cohort: str, count: int) -> list[Instance]:
    """List instances of a generated family.

    Args:
        family (str): One of the seven `rko-gate` families.
        cohort (str): `calibration`, `test` or `confirmation`.
        count (int): Number of instances.

    Returns:
        list[Instance]: Instances 0 to `count - 1` of the cohort.
    """
    return [Instance(family, cohort, i, f"{family}:{cohort}:{i}") for i in range(count)]


def paper_instances(family: str, cohort: str, cache_dir: Path) -> list[Instance]:
    """List the public instances of one cohort, verifying each file's pinned digest.

    Args:
        family (str): `paper-tsp`, `paper-mdkp` or `paper-qap`.
        cohort (str): `calibration`, `test` or `confirmation`.
        cache_dir (Path): Cache of the pinned sources; missing files are downloaded.

    Returns:
        list[Instance]: Instances in cohort order.
    """
    instances: list[Instance] = []
    for name, source, index in public_set.members(family.removeprefix("paper-"), cohort):
        path = catalog.verify_or_fetch(source, cache_dir)
        label = f"{family}:{cohort}:{name}"
        instances.append(Instance(family, cohort, index, label, path, source.sha256))
    return instances


def solve(arm: Arm, referee: Arm, instance: Instance, evaluations: int, seed: int) -> dict:
    """Solve one instance with one arm and check the result.

    Args:
        arm (Arm): Binaries and mode of this side.
        referee (Arm): Trusted baseline whose binaries re-score the reported witnesses.
        instance (Instance): Instance to solve.
        evaluations (int): Total evaluation budget.
        seed (int): Solver seed, shared by both arms of a pair.

    Returns:
        dict: Cost, work, fingerprint, feasibility, time, load and the raw solver document.

    Raises:
        GateError: If the run fails or any check does not hold.
    """
    load_before = os.getloadavg()[0]
    start = time.perf_counter()
    try:
        if instance.path is None:
            record = _solve_generated(arm, referee.gate, instance, evaluations, seed)
        else:
            record = _solve_paper(arm, referee, instance, evaluations, seed)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        raise GateError(f"{instance.name} seed {seed} ({arm.mode}): {error}") from error
    if record["evaluations"] != evaluations:
        raise GateError(
            f"{instance.name} seed {seed}: {record['evaluations']} evaluations, "
            f"budget {evaluations}"
        )
    if not math.isfinite(record["cost"]):
        raise GateError(f"{instance.name} seed {seed}: non-finite cost")
    return record | {
        "elapsed": time.perf_counter() - start,
        "load_before": load_before,
        "load_after": os.getloadavg()[0],
    }


def _run_gate(binary: Path, command: str, flags: dict[str, object]) -> dict[str, Any]:
    """Run one `rko-gate` or `rko-paper-set` command and parse its document.

    Args:
        binary (Path): Executable.
        command (str): `solve` or `verify`.
        flags (dict[str, object]): Flag names without dashes and their values.

    Returns:
        dict[str, Any]: Parsed JSON output.

    Raises:
        GateError: If the command exits non-zero.
    """
    argv = [str(binary), command]
    for name, value in flags.items():
        argv += [f"--{name}", str(value)]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise GateError(f"{binary.name} {command} exited {done.returncode}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def _solve_generated(
    arm: Arm, referee: Path, instance: Instance, evaluations: int, seed: int
) -> dict[str, Any]:
    """Run `rko-gate solve` and the referee verification.

    Args:
        arm (Arm): Side to run.
        referee (Path): Trusted binary.
        instance (Instance): Generated instance.
        evaluations (int): Budget.
        seed (int): Solver seed.

    Returns:
        dict[str, Any]: Checked run record without timing.

    Raises:
        GateError: If identity, fingerprint or verification do not hold.
    """
    identity: dict[str, object] = {
        "family": instance.family,
        "cohort": instance.cohort,
        "index": instance.index,
    }
    document = _run_gate(
        arm.gate,
        "solve",
        identity | {"mode": arm.mode, "evaluations": evaluations, "seed": seed},
    )
    reported = (document["family"], document["cohort"].lower(), document["index"], document["mode"])
    if reported != (instance.family, instance.cohort, instance.index, arm.mode):
        raise GateError(f"solver answered for {reported}")
    check = _run_gate(
        referee,
        "verify",
        identity
        | {"keys": ",".join(map(repr, document["keys"])), "cost": repr(document["best_cost"])},
    )
    if check["fingerprint"] != document["fingerprint"]:
        raise GateError("instance fingerprint differs from the referee's")
    if not (document["verified"] is True and check["verified"] is True):
        raise GateError("independent verification failed")
    return {
        "cost": float(document["best_cost"]),
        "evaluations": document["evaluations"]["total"],
        "fingerprint": document["fingerprint"],
        "feasible": bool(check["feasible"]),
        "document": document,
    }


def _solve_paper(
    arm: Arm, referee: Arm, instance: Instance, evaluations: int, seed: int
) -> dict[str, Any]:
    """Run `rko-paper-set solve` through the #178 catalog and the referee verification.

    Args:
        arm (Arm): Side to run.
        referee (Arm): Trusted side.
        instance (Instance): Public instance.
        evaluations (int): Budget.
        seed (int): Solver seed.

    Returns:
        dict[str, Any]: Checked run record without timing.

    Raises:
        GateError: If a binary is missing or the referee disagrees with the solve.
    """
    if arm.paper is None or referee.paper is None or instance.path is None:
        raise GateError("paper families need an rko-paper-set binary for both arms")
    family = instance.family.removeprefix("paper-")
    document = catalog.run_native_solve(
        arm.paper, family, instance.path, arm.paper_mode(), evaluations, seed, instance.index
    )
    check = _run_gate(
        referee.paper,
        "verify",
        {"family": family, "instance": instance.path, "index": instance.index}
        | {"keys": ",".join(map(repr, document["keys"])), "cost": repr(document["best_cost"])},
    )
    if check["fingerprint"] != document["fingerprint"]:
        raise GateError("instance fingerprint differs from the referee's")
    if check["verified"] is not True or check["objective"] != document["best_objective"]:
        raise GateError("independent verification failed")
    sign = -1.0 if family == "mdkp" else 1.0
    return {
        "cost": sign * float(check["objective"]),
        "evaluations": document["evaluations"]["total"],
        "fingerprint": f"{instance.digest}:{instance.index}:{check['fingerprint']}",
        "feasible": bool(check["feasible"]),
        "document": document,
    }
