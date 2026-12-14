"""Runtime profiler and controlled scientific qualification suite for #208 Slice 3.

Objective:
- Measure declarative decoder preparation/compilation time, Python-to-Rust transfer
  overhead, evaluation throughput, allocation/memory behavior, CPU utilization, thread
  scaling, and equal-work / equal-wall-time optimization quality against matched
  `Callbacks`, `Numba`, and C-ABI `NativeObjective` baselines.

Technical approach:
- Reuse `benchmarks.measurement.paired` for interleaved paired execution and `/proc/stat`
  CPU busy fraction sampling on a shared host.
- Delegate telemetry, statistical aggregation, and Markdown formatting to
  `benchmarks.engines.declarative_decoder_qual_report`.
- Verify every returned incumbent independently on `ReferenceAssignmentFixture` and track
  feasibility, unpenalized objective, gap to planted witness, time to best, and phenotype
  diversity separately from raw evaluation throughput.

Flow (pseudocode):
1. Select deterministic `QualificationInstance` fixtures and capture full provenance.
2. Prepare matched backend arms (`python_callbacks_python`, `python_callbacks_rust`,
   `numba_rust`, `declarative_rust`, `native_c_objective_rust`, plus `cpp_reference`
   non-equivalence status) and verify exact oracle parity on deterministic random keys.
3. Run runtime profiling (startup breakdown, direct eval latency + CPU time, `tracemalloc`
   delta, RSS, and 1/2/4-worker scaling).
4. Run interleaved fixed-evaluations and fixed-wall-time matrices across paired seeds.
5. Emit structured JSON raw rows and a concise Markdown qualification summary.

Important criteria:
- Zero hidden backend selection changes; default `RKO` behavior remains untouched.
- Report negative, inconclusive, failed, and infeasible outcomes explicitly.

Inputs/Outputs:
- Input: CLI options `--instances`, `--seeds`, `--max-evaluations`, `--time-limit`,
  `--eval-repeats`, `--workers`, `--output`.
- Output: Markdown summary on stdout and optional versioned JSON report with provenance.
"""

from __future__ import annotations

import json
import math
import numpy as np
import time
import tracemalloc
from benchmarks.engines.declarative_decoder_instances import InstanceCatalog
from benchmarks.engines.declarative_decoder_instances import QualificationInstance
from benchmarks.engines.declarative_decoder_qual_arms import ArmStatusRecord
from benchmarks.engines.declarative_decoder_qual_arms import QualificationArm
from benchmarks.engines.declarative_decoder_qual_arms import QualificationArmFactory
from benchmarks.engines.declarative_decoder_qual_report import SolveBudget
from benchmarks.engines.declarative_decoder_qual_report import StudyConfig
from benchmarks.engines.declarative_decoder_qual_report import StudyReporter
from benchmarks.engines.declarative_decoder_qual_report import SystemProbe
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import interleaved_order
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from rko_solver import RKO
from rko_solver.result import RKOResult
from typing import Any

PARITY_TOLERANCE = 1e-9
SCALING_ALGORITHMS = ("SA", "ILS", "VNS", "BRKGA")


class DeclarativeDecoderStudy:
    """Execute profiling, paired equal-work, equal-time, and scaling qualification.

    Responsibilities:
    - Verify oracle parity across all active arms before any timing or search run.
    - Measure runtime overhead, allocations, throughput, scaling, and optimization quality.
    - Produce structured JSON provenance artifacts and Markdown summaries.

    Attributes:
        config (StudyConfig): Validated study parameters.
        instances (tuple[QualificationInstance, ...]): Selected benchmark instances.
    """

    def __init__(self, config: StudyConfig | None = None) -> None:
        """Initialize the study runner and resolve selected instances.

        Args:
            config (StudyConfig | None): Optional study configuration override.
        """
        self.config = config if config is not None else StudyConfig()
        self.config.validate()
        self.instances = InstanceCatalog.select(self.config.instances)

    def collect_provenance(self) -> dict[str, Any]:
        """Collect complete software, hardware, git, and instance provenance.

        Returns:
            dict[str, Any]: Versioned provenance dictionary.
        """
        root = Path(__file__).resolve().parents[2]
        return SystemProbe.collect_provenance(root, asdict(self.config), self.instances)

    def verify_arm_parity(
        self,
        instance: QualificationInstance,
        arm: QualificationArm,
        sample_count: int = 32,
    ) -> dict[str, Any]:
        """Verify an arm's direct evaluations against the independent Python oracle.

        Args:
            instance (QualificationInstance): Reference instance and oracle.
            arm (QualificationArm): Active arm to verify.
            sample_count (int): Number of deterministic random key vectors to test.

        Returns:
            dict[str, Any]: Parity check count and maximum observed absolute difference.

        Raises:
            RuntimeError: If any vector disagrees with the oracle beyond `PARITY_TOLERANCE`.
        """
        rng = np.random.default_rng(20800 + instance.fixture.entity_count)
        max_diff = 0.0
        for idx in range(sample_count):
            keys = rng.random(instance.fixture.entity_count, dtype=np.float64)
            if idx == 0:
                keys[:] = 0.5
            expected = instance.fixture.evaluate(keys, cost_mode=instance.cost_mode).score
            observed = float(arm.direct_eval(keys))
            diff = abs(observed - expected)
            max_diff = max(max_diff, diff)
            if not math.isfinite(observed) or diff > PARITY_TOLERANCE:
                raise RuntimeError(
                    f"Parity failure on {instance.name}/{arm.name}: "
                    f"expected={expected}, observed={observed}, diff={diff}"
                )
        return {"checks": sample_count, "max_abs_diff": max_diff}

    def measure_direct_eval(
        self,
        instance: QualificationInstance,
        arm: QualificationArm,
    ) -> dict[str, float]:
        """Measure direct evaluation latency, CPU time, throughput, and Python heap delta.

        Args:
            instance (QualificationInstance): Target instance.
            arm (QualificationArm): Active arm.

        Returns:
            dict[str, float]: Direct wall/CPU `us_per_eval`, `evals_per_second`, and heap bytes.

        Raises:
            RuntimeError: If the accumulated direct evaluation score is non-finite.
        """
        rng = np.random.default_rng(1001)
        pool = [
            np.ascontiguousarray(rng.random(instance.fixture.entity_count), dtype=np.float64)
            for _ in range(32)
        ]
        repeats = self.config.eval_repeats
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        cpu_start = time.process_time()
        t0 = time.perf_counter()
        acc = 0.0
        for idx in range(repeats):
            acc += arm.direct_eval(pool[idx & 31])
        elapsed = time.perf_counter() - t0
        cpu_elapsed = time.process_time() - cpu_start
        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()
        diff_stats = snap_after.compare_to(snap_before, "lineno")
        net_bytes = sum(max(0, stat.size_diff) for stat in diff_stats)
        if not math.isfinite(acc):
            raise RuntimeError(f"Non-finite direct evaluation sum in {arm.name}.")
        return {
            "us_per_eval": (elapsed / repeats) * 1e6,
            "cpu_us_per_eval": (cpu_elapsed / repeats) * 1e6,
            "evals_per_second": repeats / elapsed if elapsed > 0.0 else 0.0,
            "py_bytes_per_eval": net_bytes / repeats,
        }

    def _solver_kwargs(
        self,
        arm: QualificationArm,
        seed: int,
        budget: SolveBudget,
    ) -> dict[str, Any]:
        """Construct keyword arguments for `RKO(...)` matching the arm's engine contract.

        Args:
            arm (QualificationArm): Backend arm to execute.
            seed (int): Random seed for this trial.
            budget (SolveBudget): Evaluation/time limits, workers, and algorithms.

        Returns:
            dict[str, Any]: Keyword arguments accepted by `RKO.__init__`.
        """
        algo_list = (
            list(budget.algorithms) if budget.algorithms is not None else [self.config.algorithm]
        )
        kwargs: dict[str, Any] = {
            "engine": arm.engine,
            "algorithms": algo_list,
            "random_state": seed,
        }
        if arm.engine == "rust" or arm.execution == "process":
            kwargs["n_jobs"] = budget.n_jobs
        if arm.execution is not None:
            kwargs["execution"] = arm.execution
        if budget.max_evaluations is not None:
            kwargs["max_evaluations"] = budget.max_evaluations
        return kwargs

    @staticmethod
    def _host_busy(stat_before: str | None, stat_after: str | None) -> float:
        """Compute `/proc/stat` busy fraction when both snapshots are available.

        Args:
            stat_before (str | None): Snapshot before the trial.
            stat_after (str | None): Snapshot after the trial.

        Returns:
            float: Busy fraction in `[0, 1]` or NaN.
        """
        if stat_before is None or stat_after is None:
            return math.nan
        return busy_fraction(stat_before, stat_after)

    def _run_single_solve(
        self,
        instance: QualificationInstance,
        arm: QualificationArm,
        seed: int,
        budget: SolveBudget,
    ) -> dict[str, Any]:
        """Execute one `RKO.solve` trial and independently verify the returned incumbent.

        Args:
            instance (QualificationInstance): Target instance and independent oracle.
            arm (QualificationArm): Backend arm to execute.
            seed (int): Random seed for this trial.
            budget (SolveBudget): Evaluation/time limits, workers, and algorithms.

        Returns:
            dict[str, Any]: Trial timing, throughput, quality, oracle parity, and resource record.
        """
        load_before = SystemProbe.load_avg_1m()
        stat_before = SystemProbe.read_proc_stat()
        cpu_before = time.process_time()
        t0 = time.perf_counter()
        error_msg = ""
        result: RKOResult | None = None
        try:
            solver = RKO(arm.problem, **self._solver_kwargs(arm, seed, budget))
            result = solver.solve(budget.time_limit)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        wall = time.perf_counter() - t0
        cpu_used = time.process_time() - cpu_before
        telemetry = (
            wall,
            cpu_used,
            self._host_busy(stat_before, SystemProbe.read_proc_stat()),
            load_before,
            SystemProbe.load_avg_1m(),
        )
        if result is None:
            return {
                "seed": seed,
                "failed": True,
                "error": error_msg,
                "elapsed": wall,
                "evaluations": 0,
                "load_before": load_before,
                "load_after": telemetry[4],
                "host_busy": telemetry[2],
                "cpu_utilization": cpu_used / wall if wall > 0.0 else 0.0,
                "peak_rss_kb": SystemProbe.peak_rss_kb(),
            }
        return self._record_solve_success(instance, result, seed, telemetry)

    @staticmethod
    def _record_solve_success(
        instance: QualificationInstance,
        result: RKOResult,
        seed: int,
        telemetry: tuple[float, float, float, float | None, float | None],
    ) -> dict[str, Any]:
        """Verify an incumbent against the oracle and assemble a trial success record.

        Args:
            instance (QualificationInstance): Target instance with independent oracle.
            result (RKOResult): Completed `RKOResult`.
            seed (int): Random seed for this trial.
            telemetry (tuple[float, float, float, float | None, float | None]):
                `(wall, cpu_used, host_busy, load_before, load_after)`.

        Returns:
            dict[str, Any]: Verified trial record dictionary.
        """
        wall, cpu_used, host_busy, load_before, load_after = telemetry
        oracle = instance.fixture.evaluate(result.keys, cost_mode=instance.cost_mode)
        reported = float(result.cost)
        evals = int(result.n_evaluations)
        gap_pct = (
            ((oracle.objective - instance.planted_objective) / instance.planted_objective) * 100.0
            if oracle.feasible and instance.planted_objective > 0.0
            else None
        )
        return {
            "seed": seed,
            "failed": False,
            "stop_reason": str(result.stop_reason),
            "elapsed": wall,
            "evaluations": evals,
            "evals_per_second": evals / wall if wall > 0.0 else 0.0,
            "us_per_eval": (wall / evals) * 1e6 if evals > 0 else math.nan,
            "cpu_us_per_eval": (cpu_used / evals) * 1e6 if evals > 0 else math.nan,
            "reported_cost": reported,
            "oracle_score": oracle.score,
            "oracle_objective": oracle.objective,
            "feasible": oracle.feasible,
            "unassigned_count": oracle.unassigned_count,
            "assignments": list(oracle.assignments),
            "gap_to_planted_pct": gap_pct,
            "best_time_seconds": float(getattr(result, "best_time", wall)),
            "parity_ok": abs(reported - oracle.score) <= PARITY_TOLERANCE,
            "cpu_utilization": cpu_used / wall if wall > 0.0 else 0.0,
            "host_busy": host_busy,
            "load_before": load_before,
            "load_after": load_after,
            "peak_rss_kb": SystemProbe.peak_rss_kb(),
        }

    def _prepare_arms(
        self,
        instance: QualificationInstance,
    ) -> tuple[list[QualificationArm], list[ArmStatusRecord]]:
        """Prepare all matched active arms and non-equivalent/skipped status records.

        Args:
            instance (QualificationInstance): Target instance.

        Returns:
            tuple[list[QualificationArm], list[ArmStatusRecord]]: Active arms and status records.
        """
        factory = QualificationArmFactory(instance)
        active: list[QualificationArm] = []
        statuses: list[ArmStatusRecord] = [factory.cpp_reference_status()]
        if self.config.include_python_engine:
            active.append(factory.callbacks_arm("python"))
        active.append(factory.callbacks_arm("rust"))
        active.append(factory.declarative_rust_arm())
        for candidate in (factory.numba_arm(), factory.native_c_arm()):
            if isinstance(candidate, QualificationArm):
                active.append(candidate)
            else:
                statuses.append(candidate)
        return active, statuses

    @staticmethod
    def _paired_vs_declarative(
        arms: list[QualificationArm],
        per_arm: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Compute paired summaries of every non-declarative arm against `declarative_rust`.

        Args:
            arms (list[QualificationArm]): Active backend arms.
            per_arm (dict[str, list[dict[str, Any]]]): Per-arm raw trial records.

        Returns:
            dict[str, Any]: Mapping of comparison key to paired summary dictionary.
        """
        decl_runs = per_arm.get("declarative_rust")
        if decl_runs is None:
            return {}
        return {
            f"{arm.name}_vs_declarative_rust": StudyReporter.paired_summary(
                decl_runs,
                per_arm[arm.name],
                seed=3000 + idx,
            )
            for idx, arm in enumerate(arms)
            if arm.name != "declarative_rust"
        }

    def _run_interleaved_matrix(
        self,
        instance: QualificationInstance,
        arms: list[QualificationArm],
        budget: SolveBudget,
    ) -> dict[str, Any]:
        """Run all arms in round-robin interleaved order across all configured seeds.

        Args:
            instance (QualificationInstance): Target instance.
            arms (list[QualificationArm]): Active backend arms.
            budget (SolveBudget): Fixed-evaluation or fixed-wall-time solve budget.

        Returns:
            dict[str, Any]: Per-arm summaries and paired comparisons versus `declarative_rust`.
        """
        per_arm: dict[str, list[dict[str, Any]]] = {arm.name: [] for arm in arms}
        for seed in self.config.seeds:
            order = list(arms) if seed % 2 == 0 else list(reversed(arms))
            for arm in order:
                per_arm[arm.name].append(self._run_single_solve(instance, arm, seed, budget))
        summaries = {
            arm.name: StudyReporter.summarize_arm_runs(arm, per_arm[arm.name]) for arm in arms
        }
        return {
            "arms": summaries,
            "paired_vs_declarative": self._paired_vs_declarative(arms, per_arm),
        }

    def _run_worker_scaling(
        self,
        instance: QualificationInstance,
        decl_arm: QualificationArm,
    ) -> list[dict[str, Any]]:
        """Measure native multi-worker throughput and parity across `worker_counts`.

        Args:
            instance (QualificationInstance): Target instance.
            decl_arm (QualificationArm): Compiled declarative Rust arm.

        Returns:
            list[dict[str, Any]]: Scaling metrics per worker count.
        """
        results: list[dict[str, Any]] = []
        scaling_seeds = self.config.seeds[: min(5, len(self.config.seeds))]
        for workers in self.config.worker_counts:
            algos = tuple(
                SCALING_ALGORITHMS[idx % len(SCALING_ALGORITHMS)] for idx in range(workers)
            )
            budget = SolveBudget(
                max_evaluations=self.config.max_evaluations * workers,
                time_limit=30.0,
                n_jobs=workers,
                algorithms=algos,
            )
            runs = [
                self._run_single_solve(instance, decl_arm, seed, budget) for seed in scaling_seeds
            ]
            summary = StudyReporter.summarize_arm_runs(decl_arm, runs)
            results.append(
                {
                    "workers": workers,
                    "algorithms": list(algos),
                    "mean_solve_seconds": summary["mean_solve_seconds"],
                    "mean_evals_per_second": summary["mean_evals_per_second"],
                    "mean_cpu_utilization": summary["mean_cpu_utilization"],
                    "feasibility_rate": summary["feasibility_rate"],
                    "best_feasible_objective": summary["best_feasible_objective"],
                    "all_parity_ok": summary["all_parity_ok"],
                    "peak_rss_kb": summary["peak_rss_kb"],
                }
            )
        return results

    def _profile_arms(
        self,
        instance: QualificationInstance,
        arms: list[QualificationArm],
    ) -> dict[str, Any]:
        """Verify oracle parity and measure direct evaluation latency for every active arm.

        Args:
            instance (QualificationInstance): Target instance.
            arms (list[QualificationArm]): Active backend arms.

        Returns:
            dict[str, Any]: Mapping of arm name to startup, parity, and direct profile metrics.
        """
        return {
            arm.name: {
                "startup": asdict(arm.startup),
                "parity": self.verify_arm_parity(instance, arm),
                "direct": self.measure_direct_eval(instance, arm),
            }
            for arm in arms
        }

    @staticmethod
    def _cleanup_arms(arms: list[QualificationArm]) -> None:
        """Release any temporary native build artifacts owned by active arms.

        Args:
            arms (list[QualificationArm]): Prepared arms to clean up.
        """
        for arm in arms:
            if arm.cleanup is not None:
                arm.cleanup()

    def evaluate_instance(self, instance: QualificationInstance) -> dict[str, Any]:
        """Run full profiling, fixed-eval, fixed-time, and scaling study on one instance.

        Args:
            instance (QualificationInstance): Validated qualification instance.

        Returns:
            dict[str, Any]: Complete structured report for this instance.
        """
        arms, statuses = self._prepare_arms(instance)
        try:
            direct_profile = self._profile_arms(instance, arms)
            fixed_eval = self._run_interleaved_matrix(
                instance,
                arms,
                SolveBudget(max_evaluations=self.config.max_evaluations, time_limit=60.0),
            )
            fixed_time = self._run_interleaved_matrix(
                instance,
                arms,
                SolveBudget(max_evaluations=None, time_limit=self.config.time_limit),
            )
            decl_arm = next(arm for arm in arms if arm.name == "declarative_rust")
            scaling = self._run_worker_scaling(instance, decl_arm)
            return {
                "instance": instance.name,
                "family": instance.family,
                "cost_mode": instance.cost_mode,
                "entity_count": instance.fixture.entity_count,
                "resource_count": instance.fixture.resource_count,
                "planted_objective": instance.planted_objective,
                "digest": instance.digest,
                "statuses": [asdict(status) for status in statuses],
                "direct_profile": direct_profile,
                "fixed_evaluations": fixed_eval,
                "fixed_wall_time": fixed_time,
                "worker_scaling": scaling,
            }
        finally:
            self._cleanup_arms(arms)

    def run(self) -> dict[str, Any]:
        """Execute the full Slice 3 qualification study across all selected instances.

        Returns:
            dict[str, Any]: Complete versioned report with provenance and raw rows.
        """
        _ = interleaved_order(1)
        provenance = self.collect_provenance()
        instance_reports = [self.evaluate_instance(inst) for inst in self.instances]
        return {
            "schema_version": 1,
            "study": "declarative_decoder_slice3_qualification",
            "provenance": provenance,
            "results": instance_reports,
        }

    @staticmethod
    def format_markdown(report: dict[str, Any]) -> str:
        """Format a concise Markdown summary table from a completed study report.

        Args:
            report (dict[str, Any]): Structured report returned by `run()`.

        Returns:
            str: Human-readable Markdown summary with fixed-eval and fixed-time tables.
        """
        return StudyReporter.format_markdown(report)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Slice 3 qualification CLI, printing Markdown and optionally writing JSON.

    Args:
        argv (Sequence[str] | None): Optional CLI argument sequence.

    Returns:
        int: Zero on success.
    """
    config, output_path = StudyReporter.parse_cli_config(__doc__.splitlines()[0], argv)
    study = DeclarativeDecoderStudy(config)
    report = study.run()
    print(study.format_markdown(report))
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
