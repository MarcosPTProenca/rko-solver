"""Reproducible existing-backend baseline for #208 Slice 0.

Objective:
- Measure reference-fixture startup/compile overhead, direct evaluation cost, and
  fixed-work RKO solve behavior across existing supported evaluation paths.

Technical approach:
- Verify every active arm against `ReferenceAssignmentFixture` on pinned edge cases
  (including tied keys and infeasibility) and deterministic random key vectors.
- Delegate arm construction (`Callbacks`, `Numba`, C-ABI `NativeObjective`, and the
  explicitly non-equivalent built-in Rust problem record) to `BaselineArmFactory`.
- Record software, toolchain, git commit, fixture digest, and host load provenance.

Flow (pseudocode):
1. Construct and validate the canonical fixture and verify all pinned reference cases.
2. Prepare each available backend arm, recording cold startup/compilation seconds.
3. Verify exact score parity on pinned and deterministic random key vectors.
4. Time repeated direct evaluations, then run fixed-work `SA` solves across seeds.
5. Re-evaluate every returned incumbent on the independent Python oracle and report JSON/text.

Important criteria:
- No new public API or runtime solver code is introduced.
- Micro-evaluation timings and tiny-fixture solves are a reproducibility baseline, not
  evidence for backend promotion or general speedup claims.

Inputs/Outputs:
- Input: CLI options `--max-evaluations`, `--seeds`, `--eval-repeats`, `--output`.
- Output: Markdown summary on stdout and optional versioned JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import numpy as np
import os
import platform
import statistics
import subprocess
import time
from benchmarks.engines.declarative_decoder_arms import ArmBaselineResult
from benchmarks.engines.declarative_decoder_arms import BaselineArmFactory
from benchmarks.engines.declarative_decoder_arms import PreparedArm
from benchmarks.engines.declarative_decoder_arms import SeedRunRecord
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT
from benchmarks.engines.declarative_decoder_fixture import UNASSIGNED
from benchmarks.engines.declarative_decoder_fixture import AssignmentOutcome
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from benchmarks.engines.declarative_decoder_fixture import ReferenceCase
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path
from rko_solver import RKO
from typing import Any


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    """Configuration controlling the reproducible Slice 0 baseline run.

    Responsibilities:
    - Validate CLI budgets, seed sequence, and micro-benchmark repeat counts.

    Attributes:
        max_evaluations (int): Fixed evaluation limit per solver run.
        seeds (tuple[int, ...]): Deterministic seed sequence for solver runs.
        eval_repeats (int): Number of direct evaluations per arm timing pass.
        algorithm (str): Metaheuristic name shared across all active arms.
    """

    max_evaluations: int = 2000
    seeds: tuple[int, ...] = (0, 1, 2)
    eval_repeats: int = 5000
    algorithm: str = "SA"

    def validate(self) -> None:
        """Validate baseline budget and seed configuration.

        Raises:
            ValueError: If budgets, seed list, or repeat count are invalid.
        """
        if self.max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive.")
        if self.eval_repeats <= 0:
            raise ValueError("eval_repeats must be positive.")
        if not self.seeds:
            raise ValueError("seeds must contain at least one integer seed.")


class DeclarativeDecoderBaseline:
    """Run and verify the Slice 0 reference baseline across existing supported paths.

    Responsibilities:
    - Verify the reference fixture and pinned test vectors on both cost modes.
    - Measure active `Callbacks`, `Numba`, and `NativeObjective` arms via `BaselineArmFactory`.
    - Collect software/toolchain/git provenance and format reproducible output.

    Attributes:
        fixture (ReferenceAssignmentFixture): Validated immutable reference fixture.
        config (BaselineConfig): Budgets, seeds, and algorithm selection.
        factory (BaselineArmFactory): Adapter builder for candidate backend arms.
    """

    def __init__(
        self,
        fixture: ReferenceAssignmentFixture | None = None,
        config: BaselineConfig | None = None,
    ) -> None:
        """Initialize the baseline runner and validate inputs.

        Args:
            fixture (ReferenceAssignmentFixture | None): Optional fixture override.
            config (BaselineConfig | None): Optional baseline budget configuration.
        """
        self.fixture = fixture if fixture is not None else ReferenceAssignmentFixture.canonical()
        self.fixture.validate()
        self.config = config if config is not None else BaselineConfig()
        self.config.validate()
        self.factory = BaselineArmFactory(self.fixture)

    @staticmethod
    def _load_avg_1m() -> float | None:
        """Return one-minute system load average when supported by the OS.

        Returns:
            float | None: Load average over one minute, or None if unavailable.
        """
        if not hasattr(os, "getloadavg"):
            return None
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return None

    @staticmethod
    def _command_output(command: Sequence[str], cwd: Path | None = None) -> str | None:
        """Run a short diagnostic command and return its first stripped output line.

        Args:
            command (Sequence[str]): Executable and arguments to run.
            cwd (Path | None): Optional working directory.

        Returns:
            str | None: First output line on exit 0, or None on failure.
        """
        try:
            completed = subprocess.run(
                list(command), cwd=cwd, capture_output=True, text=True, check=False, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        lines = completed.stdout.strip().splitlines()
        return lines[0].strip() if lines else ""

    @staticmethod
    def _package_version(name: str) -> str | None:
        """Read installed package distribution metadata version safely.

        Args:
            name (str): Installed package name.

        Returns:
            str | None: Package version string or None when absent.
        """
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    def collect_provenance(self) -> dict[str, Any]:
        """Capture source revision, runtime versions, platform, and fixture identity.

        Returns:
            dict[str, Any]: Structured provenance dictionary for the baseline report.
        """
        root = Path(__file__).resolve().parents[2]
        native_ok, cpp_ok = self.factory.native_status()
        dirty = self._command_output(["git", "status", "--porcelain"], cwd=root)
        return {
            "git_commit": self._command_output(["git", "rev-parse", "HEAD"], cwd=root),
            "git_dirty": bool(dirty),
            "rko_solver_version": self._package_version("rko-solver"),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "numba_version": self._package_version("numba"),
            "native_available": native_ok,
            "cpp_available": cpp_ok,
            "rustc_version": self._command_output(["rustc", "--version"]),
            "cc_version": self._command_output(["cc", "--version"]),
            "fixture_digest": self.fixture.digest(),
            "fixture": {
                "entity_count": self.fixture.entity_count,
                "resource_count": self.fixture.resource_count,
                "demands": self.fixture.demands,
                "capacities": self.fixture.capacities,
                "eligibility_offsets": self.fixture.eligibility_offsets,
                "eligibility_targets": self.fixture.eligibility_targets,
                "resource_costs": self.fixture.resource_costs,
                "infeasibility_penalty": self.fixture.infeasibility_penalty,
            },
            "config": asdict(self.config),
        }

    def verify_reference_cases(self) -> tuple[ReferenceCase, ...]:
        """Verify all pinned reference vectors against both objective semantics.

        Returns:
            tuple[ReferenceCase, ...]: Verified pinned reference cases.

        Raises:
            RuntimeError: If any outcome disagrees with its pinned expectation.
        """
        cases = self.fixture.reference_cases()
        for case in cases:
            linear = self.fixture.evaluate(case.keys, cost_mode=COST_PER_ASSIGNMENT)
            fixed = self.fixture.evaluate(case.keys, cost_mode=COST_FIXED_ACTIVATION)
            self._assert_case_outcome(case, linear, is_linear=True)
            self._assert_case_outcome(case, fixed, is_linear=False)
        return cases

    @staticmethod
    def _assert_case_outcome(
        case: ReferenceCase,
        outcome: AssignmentOutcome,
        *,
        is_linear: bool,
    ) -> None:
        """Check one evaluated outcome against a pinned reference expectation.

        Args:
            case (ReferenceCase): Pinned expectation record.
            outcome (AssignmentOutcome): Evaluated outcome from the reference oracle.
            is_linear (bool): True for `per_assignment`, False for `fixed_activation`.

        Raises:
            RuntimeError: If any field deviates from the pinned expectation.
        """
        expected_obj = (
            case.expected_per_assignment_objective
            if is_linear
            else case.expected_fixed_activation_objective
        )
        expected_score = (
            case.expected_per_assignment_score
            if is_linear
            else case.expected_fixed_activation_score
        )
        expected_mode = COST_PER_ASSIGNMENT if is_linear else COST_FIXED_ACTIVATION
        expected_unassigned = sum(1 for item in case.expected_assignments if item == UNASSIGNED)
        observed = (
            outcome.cost_mode,
            outcome.order,
            outcome.assignments,
            outcome.remaining_capacity,
            outcome.unassigned_count,
            outcome.feasible,
            outcome.objective,
            outcome.score,
        )
        expected = (
            expected_mode,
            case.expected_order,
            case.expected_assignments,
            case.expected_remaining,
            expected_unassigned,
            case.expected_feasible,
            expected_obj,
            expected_score,
        )
        if observed != expected:
            raise RuntimeError(f"Pinned reference case {case.name!r} failed: {outcome}")

    def _verify_arm_parity(
        self,
        arm: PreparedArm,
        vectors: list[np.ndarray],
    ) -> tuple[int, float]:
        """Verify an active arm against the independent Python oracle across test vectors.

        Args:
            arm (PreparedArm): Prepared backend arm.
            vectors (list[np.ndarray]): Pinned and seeded random key vectors.

        Returns:
            tuple[int, float]: Vector count checked and maximum absolute score deviation.

        Raises:
            RuntimeError: If any vector score diverges beyond `1e-12`.
        """
        max_diff = 0.0
        for vector in vectors:
            expected = self.fixture.score(vector, cost_mode=COST_PER_ASSIGNMENT)
            observed = float(arm.direct_eval(vector))
            diff = abs(observed - expected)
            if not math.isfinite(observed) or diff > 1e-12:
                raise RuntimeError(
                    f"Parity failure on arm {arm.arm!r} for keys={vector.tolist()}: "
                    f"expected {expected}, got {observed}"
                )
            max_diff = max(max_diff, diff)
        return len(vectors), max_diff

    def _measure_direct_eval(self, arm: PreparedArm, vectors: list[np.ndarray]) -> float:
        """Measure average microseconds per direct evaluation over fixed deterministic calls.

        Args:
            arm (PreparedArm): Prepared backend arm.
            vectors (list[np.ndarray]): Contiguous key vectors to cycle over.

        Returns:
            float: Microseconds per evaluation call.
        """
        count = len(vectors)
        repeats = self.config.eval_repeats
        started = time.perf_counter()
        for idx in range(repeats):
            _ = arm.direct_eval(vectors[idx % count])
        elapsed = time.perf_counter() - started
        return (elapsed / float(repeats)) * 1e6

    def _run_solver_seeds(self, arm: PreparedArm) -> tuple[SeedRunRecord, ...]:
        """Run fixed-work RKO solves across configured seeds and verify incumbents.

        Args:
            arm (PreparedArm): Prepared backend arm.

        Returns:
            tuple[SeedRunRecord, ...]: Verified per-seed solve records.

        Raises:
            RuntimeError: If any returned incumbent fails independent oracle parity.
        """
        records: list[SeedRunRecord] = []
        n_jobs = 1 if arm.engine == "rust" else None
        for seed in self.config.seeds:
            load_before = self._load_avg_1m()
            started = time.perf_counter()
            result = RKO(
                arm.problem,
                engine=arm.engine,
                execution=arm.execution,
                algorithms=[self.config.algorithm],
                n_jobs=n_jobs,
                max_evaluations=self.config.max_evaluations,
                random_state=seed,
            ).solve(60.0)
            wall_seconds = time.perf_counter() - started
            load_after = self._load_avg_1m()
            outcome = self.fixture.evaluate(result.keys, cost_mode=COST_PER_ASSIGNMENT)
            reported_cost = float(result.cost)
            parity_ok = abs(reported_cost - outcome.score) <= 1e-12
            if not parity_ok:
                raise RuntimeError(
                    f"Solver parity failure on {arm.arm} seed={seed}: "
                    f"reported={reported_cost}, oracle={outcome.score}"
                )
            evals = int(result.searches[0].n_evaluations)
            records.append(
                SeedRunRecord(
                    seed=seed,
                    wall_seconds=wall_seconds,
                    n_evaluations=evals,
                    stop_reason=str(result.searches[0].stop_reason),
                    reported_cost=reported_cost,
                    oracle_cost=outcome.score,
                    oracle_objective=outcome.objective,
                    oracle_feasible=outcome.feasible,
                    parity_ok=parity_ok,
                    evals_per_second=(float(evals) / wall_seconds) if wall_seconds > 0 else 0.0,
                    load_before=load_before,
                    load_after=load_after,
                )
            )
        return tuple(records)

    def _measure_arm(
        self,
        candidate: PreparedArm | ArmBaselineResult,
        vectors: list[np.ndarray],
    ) -> ArmBaselineResult:
        """Verify parity, measure micro-evaluation latency, and run solver seeds for one arm.

        Args:
            candidate (PreparedArm | ArmBaselineResult): Prepared arm or skip record.
            vectors (list[np.ndarray]): Pinned and random test vectors.

        Returns:
            ArmBaselineResult: Complete arm baseline record.
        """
        if isinstance(candidate, ArmBaselineResult):
            return candidate
        try:
            checks, max_diff = self._verify_arm_parity(candidate, vectors)
            eval_us = self._measure_direct_eval(candidate, vectors)
            runs = self._run_solver_seeds(candidate)
            mean_wall = statistics.fmean(run.wall_seconds for run in runs)
            mean_rate = statistics.fmean(run.evals_per_second for run in runs)
            return ArmBaselineResult(
                arm=candidate.arm,
                engine=candidate.engine,
                execution=candidate.execution,
                status="ok",
                reason="supported",
                startup_seconds=candidate.startup_seconds,
                eval_us_per_call=eval_us,
                parity_checks=checks,
                max_parity_abs_diff=max_diff,
                mean_wall_seconds=mean_wall,
                mean_evals_per_second=mean_rate,
                all_solves_verified=all(run.parity_ok for run in runs),
                runs=runs,
            )
        finally:
            if candidate.cleanup is not None:
                candidate.cleanup()

    def _build_candidates(self) -> list[PreparedArm | ArmBaselineResult]:
        """Construct the ordered list of evaluated and explicitly excluded backend arms.

        Returns:
            list[PreparedArm | ArmBaselineResult]: Active and skipped arm descriptors.
        """
        native_ok, _ = self.factory.native_status()
        candidates: list[PreparedArm | ArmBaselineResult] = [self.factory.callbacks_arm("python")]
        if native_ok:
            candidates.extend(
                [
                    self.factory.callbacks_arm("rust"),
                    self.factory.numba_arm(),
                    self.factory.native_c_arm(),
                ]
            )
        else:
            candidates.extend(
                [
                    self.factory.skipped_arm(
                        "python_callbacks_rust", "rust", "_native extension missing"
                    ),
                    self.factory.skipped_arm("numba_rust", "rust", "_native extension missing"),
                    self.factory.skipped_arm(
                        "native_c_objective_rust", "rust", "_native extension missing"
                    ),
                ]
            )
        candidates.append(
            self.factory.skipped_arm(
                "builtin_rust_problem",
                "rust",
                "Built-in rko-core problems (Knapsack, Tsp, Rastrigin) do not model "
                "sparse CSR capacity-constrained assignment.",
                status="not_equivalent",
            )
        )
        return candidates

    def run(self) -> dict[str, Any]:
        """Execute the full Slice 0 baseline and return structured provenance and results.

        Returns:
            dict[str, Any]: Provenance, verified fixture summary, and per-arm baselines.
        """
        cases = self.verify_reference_cases()
        rng = np.random.default_rng(0)
        random_rows = rng.random((64, self.fixture.entity_count))
        vectors = [np.asarray(case.keys, dtype=np.float64) for case in cases] + [
            np.ascontiguousarray(row, dtype=np.float64) for row in random_rows
        ]
        arms = [
            self._measure_arm(candidate, vectors).to_dict()
            for candidate in self._build_candidates()
        ]
        return {
            "schema_version": 1,
            "provenance": self.collect_provenance(),
            "pinned_cases": [case.name for case in cases],
            "arms": arms,
        }

    @staticmethod
    def _format_arm_row(arm: dict[str, Any]) -> str:
        """Render one Markdown summary row for an arm measurement dictionary.

        Args:
            arm (dict[str, Any]): Serialized `ArmBaselineResult` dictionary.

        Returns:
            str: Formatted Markdown table row.
        """
        startup = f"{arm['startup_seconds']:.4f}" if arm["startup_seconds"] is not None else "-"
        eval_us = f"{arm['eval_us_per_call']:.2f}" if arm["eval_us_per_call"] is not None else "-"
        solve_s = f"{arm['mean_wall_seconds']:.4f}" if arm["mean_wall_seconds"] is not None else "-"
        rate = (
            f"{arm['mean_evals_per_second']:.1f}"
            if arm["mean_evals_per_second"] is not None
            else "-"
        )
        parity = (
            f"{arm['parity_checks']} vecs (diff={arm['max_parity_abs_diff']:.1e})"
            if arm["status"] == "ok"
            else arm["reason"]
        )
        return (
            f"| `{arm['arm']}` | `{arm['engine']}` | `{arm['status']}` | {startup} | "
            f"{eval_us} | {solve_s} | {rate} | {parity} |"
        )

    @classmethod
    def format_summary(cls, report: dict[str, Any]) -> str:
        """Render a concise Markdown summary table from a baseline report.

        Args:
            report (dict[str, Any]): Output produced by `run()`.

        Returns:
            str: Human-readable Markdown report.
        """
        prov = report["provenance"]
        lines = [
            "# Slice 0 Reference Baseline (#208)",
            "",
            f"- Git commit: `{prov['git_commit']}` (dirty={prov['git_dirty']})",
            f"- rko-solver: `{prov['rko_solver_version']}` | Python: `{prov['python_version']}` | "
            f"NumPy: `{prov['numpy_version']}` | Numba: `{prov['numba_version']}`",
            f"- Native extension: `{prov['native_available']}` (cpp={prov['cpp_available']}) | "
            f"rustc: `{prov['rustc_version']}` | cc: `{prov['cc_version']}`",
            f"- Fixture SHA-256: `{prov['fixture_digest']}`",
            "",
            "| Arm | Engine | Status | Startup (s) | Direct eval (us) | Mean solve (s) | "
            "Mean evals/s | Parity |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        lines.extend(cls._format_arm_row(arm) for arm in report["arms"])
        return "\n".join(lines) + "\n"


def _parse_seeds(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integer random seeds.

    Args:
        raw (str): Comma-separated seed string.

    Returns:
        tuple[int, ...]: Parsed non-empty tuple of seed integers.

    Raises:
        argparse.ArgumentTypeError: If the string is empty or contains non-integers.
    """
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Provide at least one integer seed.")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Invalid seed list {raw!r}: {error}") from error


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reproducible Slice 0 reference baseline CLI.

    Args:
        argv (Sequence[str] | None): Optional CLI argument vector.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-evaluations", type=int, default=2000)
    parser.add_argument("--seeds", type=_parse_seeds, default=(0, 1, 2))
    parser.add_argument("--eval-repeats", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    config = BaselineConfig(
        max_evaluations=args.max_evaluations,
        seeds=args.seeds,
        eval_repeats=args.eval_repeats,
    )
    baseline = DeclarativeDecoderBaseline(config=config)
    report = baseline.run()
    print(baseline.format_summary(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
