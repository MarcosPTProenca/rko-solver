"""Provenance, paired statistical aggregation, and Markdown reporting for #208 Slice 3.

Objective:
- Collect reproducible hardware/software provenance, aggregate per-seed qualification
  records, compute paired bootstrap confidence intervals and sign tests, and render
  concise Markdown tables for the declarative decoder qualification suite.

Technical approach:
- Reuse `benchmarks.measurement.paired` for geometric-mean bootstrap intervals and exact
  two-sided sign tests on paired execution times.
- Separate telemetry and report formatting from benchmark execution so each module stays
  cohesive and below repository complexity and line-count gates.

Flow (pseudocode):
1. Query host telemetry (load average, `/proc/stat`, peak RSS, tool versions, git HEAD).
2. Summarize per-arm runs into throughput, feasibility, objective quality, gap, and diversity.
3. Compute paired `other / declarative_rust` ratios with equal-work validation.
4. Render per-instance Markdown tables with explicit startup, direct, and solve columns.

Important criteria:
- Report negative, failed, infeasible, and inconclusive outcomes explicitly without hiding
  losses or dropping failing runs from failure rates.
- Preserve strict zero-comment and type-annotation standards.

Inputs/Outputs:
- Input: Raw trial dictionaries, active `QualificationArm` metadata, and provenance metadata.
- Output: Structured summary dictionaries and human-readable Markdown strings.
"""

from __future__ import annotations

import argparse
import importlib
import math
import numpy as np
import os
import platform
import random
import statistics
import subprocess
from benchmarks.engines.declarative_decoder_instances import QualificationInstance
from benchmarks.engines.declarative_decoder_qual_arms import QualificationArm
from benchmarks.measurement.paired import bootstrap_ratio_ci
from benchmarks.measurement.paired import sign_test_p
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SolveBudget:
    """Per-trial solve limits and execution parameters.

    Responsibilities:
    - Group evaluation limit, wall-clock limit, worker count, and algorithm list.

    Attributes:
        max_evaluations (int | None): Optional fixed evaluation limit.
        time_limit (float): Wall-clock limit in seconds.
        n_jobs (int): Worker count for native engines.
        algorithms (tuple[str, ...] | None): Optional metaheuristic list override.
    """

    max_evaluations: int | None
    time_limit: float
    n_jobs: int = 1
    algorithms: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class StudyConfig:
    """Configuration parameters for a reproducible Slice 3 qualification run.

    Responsibilities:
    - Validate instance selection, seed tuple, work/time budgets, and worker counts.

    Attributes:
        instances (tuple[str, ...]): Instance names selected from `InstanceCatalog`.
        seeds (tuple[int, ...]): Paired seed sequence shared across arms.
        max_evaluations (int): Fixed evaluation limit for equal-work comparisons.
        time_limit (float): Wall-clock limit in seconds for equal-wall-time runs.
        eval_repeats (int): Number of direct calls for micro-evaluation profiling.
        worker_counts (tuple[int, ...]): Worker counts tested for native thread scaling.
        algorithm (str): Primary single-worker metaheuristic for paired comparisons.
        include_python_engine (bool): Whether to include `python_callbacks_python`.
    """

    instances: tuple[str, ...] = (
        "tiny_canonical_3x2",
        "small_fixed_24x8",
        "medium_linear_80x20",
        "medium_fixed_80x20",
        "large_linear_250x50",
        "large_fixed_250x50",
    )
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    max_evaluations: int = 5000
    time_limit: float = 0.5
    eval_repeats: int = 2000
    worker_counts: tuple[int, ...] = (1, 2, 4)
    algorithm: str = "SA"
    include_python_engine: bool = True

    def validate(self) -> None:
        """Validate study budgets, seeds, and worker counts.

        Raises:
            ValueError: If any budget, seed list, or worker count is invalid.
        """
        if self.max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive.")
        if self.time_limit <= 0.0:
            raise ValueError("time_limit must be positive.")
        if self.eval_repeats <= 0:
            raise ValueError("eval_repeats must be positive.")
        if not self.seeds:
            raise ValueError("seeds must not be empty.")
        if any(workers <= 0 for workers in self.worker_counts):
            raise ValueError("worker_counts must contain positive integers.")


class SystemProbe:
    """Read host provenance, load averages, `/proc/stat`, and RSS safely.

    Responsibilities:
    - Provide OS-portable host telemetry with graceful fallbacks when unavailable.
    - Collect version and git commit provenance for reproducible qualification reports.
    """

    @staticmethod
    def load_avg_1m() -> float | None:
        """Return one-minute host load average or None when unsupported.

        Returns:
            float | None: Load average over one minute.
        """
        if not hasattr(os, "getloadavg"):
            return None
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return None

    @staticmethod
    def read_proc_stat() -> str | None:
        """Read `/proc/stat` text on Linux hosts, returning None elsewhere.

        Returns:
            str | None: Raw `/proc/stat` contents or None.
        """
        path = Path("/proc/stat")
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    @staticmethod
    def peak_rss_kb() -> int:
        """Return process peak resident set size in kibibytes, or 0 when unsupported.

        Returns:
            int: Peak RSS in KiB from `resource.getrusage`, or 0 on platforms without `resource`.
        """
        try:
            resource_mod = importlib.import_module("resource")
        except ImportError:
            return 0
        usage = int(resource_mod.getrusage(resource_mod.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            return usage // 1024
        return usage

    @staticmethod
    def command_output(command: Sequence[str], cwd: Path | None = None) -> str | None:
        """Run a short diagnostic command and return its first stripped output line.

        Args:
            command (Sequence[str]): Command and arguments to execute.
            cwd (Path | None): Optional working directory.

        Returns:
            str | None: First stripped output line on exit 0, or None.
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
    def package_version(name: str) -> str | None:
        """Return installed package metadata version or None when absent.

        Args:
            name (str): Distribution name.

        Returns:
            str | None: Version string or None.
        """
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    @classmethod
    def collect_provenance(
        cls,
        repo_root: Path,
        config_dict: dict[str, Any],
        instances: Sequence[QualificationInstance],
    ) -> dict[str, Any]:
        """Collect complete software, hardware, git, and instance provenance.

        Args:
            repo_root (Path): Repository root directory for git metadata.
            config_dict (dict[str, Any]): Serialized study configuration dictionary.
            instances (Sequence[QualificationInstance]): Selected benchmark instances.

        Returns:
            dict[str, Any]: Versioned provenance dictionary.
        """
        dirty = cls.command_output(["git", "status", "--porcelain"], cwd=repo_root)
        return {
            "git_commit": cls.command_output(["git", "rev-parse", "HEAD"], cwd=repo_root),
            "git_dirty": bool(dirty),
            "rko_solver_version": cls.package_version("rko-solver"),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "numba_version": cls.package_version("numba"),
            "rustc_version": cls.command_output(["rustc", "--version"]),
            "cc_version": cls.command_output(["cc", "--version"]),
            "load1_start": cls.load_avg_1m(),
            "config": config_dict,
            "instances": [
                {
                    "name": inst.name,
                    "family": inst.family,
                    "cost_mode": inst.cost_mode,
                    "entity_count": inst.fixture.entity_count,
                    "resource_count": inst.fixture.resource_count,
                    "nnz": len(inst.fixture.eligibility_targets),
                    "planted_objective": inst.planted_objective,
                    "digest": inst.digest,
                }
                for inst in instances
            ],
        }


class StudyReporter:
    """Aggregate qualification metrics, compute paired statistics, and format Markdown.

    Responsibilities:
    - Summarize per-seed solve records into throughput, quality, and resource metrics.
    - Compute paired geometric-mean ratio confidence intervals and sign-test p-values.
    - Render structured reports into readable Markdown tables.
    """

    @staticmethod
    def _mean_or_nan(runs: list[dict[str, Any]], key: str) -> float:
        """Return arithmetic mean of a numeric field across runs, or NaN when empty.

        Args:
            runs (list[dict[str, Any]]): Non-failed trial records.
            key (str): Dictionary field name to average.

        Returns:
            float: Mean value or NaN.
        """
        if not runs:
            return math.nan
        return statistics.fmean(run[key] for run in runs)

    @staticmethod
    def _opt_mean(values: list[float]) -> float | None:
        """Return arithmetic mean of `values` or None when empty.

        Args:
            values (list[float]): Numeric sample values.

        Returns:
            float | None: Mean value or None.
        """
        return statistics.fmean(values) if values else None

    @staticmethod
    def _busy_median(runs: list[dict[str, Any]]) -> float:
        """Return median finite host busy fraction across completed runs, or NaN.

        Args:
            runs (list[dict[str, Any]]): Completed non-failed trial records.

        Returns:
            float: Median host busy fraction or NaN.
        """
        values = [run["host_busy"] for run in runs if math.isfinite(run["host_busy"])]
        return statistics.median(values) if values else math.nan

    @classmethod
    def _quality_metrics(
        cls,
        ok_runs: list[dict[str, Any]],
        feasible_runs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute feasibility, best/mean objective, planted gap, and phenotype diversity.

        Args:
            ok_runs (list[dict[str, Any]]): Completed non-failed trial records.
            feasible_runs (list[dict[str, Any]]): Subset of feasible trial records.

        Returns:
            dict[str, Any]: Aggregated quality metrics dictionary.
        """
        unique_phenotypes = {tuple(run["assignments"]) for run in ok_runs}
        gaps = [gap for run in feasible_runs if (gap := run["gap_to_planted_pct"]) is not None]
        objectives = [run["oracle_objective"] for run in feasible_runs]
        return {
            "best_feasible_objective": min(objectives) if objectives else None,
            "mean_feasible_objective": cls._opt_mean(objectives),
            "mean_gap_to_planted_pct": cls._opt_mean(gaps),
            "phenotype_diversity": len(unique_phenotypes),
        }

    @staticmethod
    def _failure_and_parity_stats(
        runs: list[dict[str, Any]],
        ok_runs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute failure, timeout, parity, and peak RSS statistics across trials.

        Args:
            runs (list[dict[str, Any]]): All trial records including failures.
            ok_runs (list[dict[str, Any]]): Completed non-failed trial records.

        Returns:
            dict[str, Any]: Failure rate, timeout rate, parity flag, and peak RSS.
        """
        timeouts = sum(run["stop_reason"] == "time_limit" for run in ok_runs)
        return {
            "trials": len(runs),
            "failure_rate": (len(runs) - len(ok_runs)) / len(runs),
            "timeout_rate": timeouts / len(runs),
            "all_parity_ok": all(run["parity_ok"] for run in ok_runs),
            "peak_rss_kb": max((run["peak_rss_kb"] for run in runs), default=0),
        }

    @classmethod
    def summarize_arm_runs(
        cls,
        arm: QualificationArm,
        runs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate per-seed trial records into scientific quality and resource metrics.

        Args:
            arm (QualificationArm): Evaluated backend arm.
            runs (list[dict[str, Any]]): Raw per-seed run records.

        Returns:
            dict[str, Any]: Aggregated throughput, quality, diversity, and resource metrics.
        """
        ok_runs = [run for run in runs if not run["failed"]]
        feasible_runs = [run for run in ok_runs if run["feasible"]]
        mean_solve = cls._mean_or_nan(ok_runs, "elapsed")
        total_time = (
            arm.startup.total_seconds + mean_solve if math.isfinite(mean_solve) else math.nan
        )
        return {
            "arm": arm.name,
            "startup": asdict(arm.startup),
            **cls._failure_and_parity_stats(runs, ok_runs),
            "mean_solve_seconds": mean_solve,
            "mean_total_seconds": total_time,
            "mean_evaluations": cls._mean_or_nan(ok_runs, "evaluations"),
            "mean_evals_per_second": cls._mean_or_nan(ok_runs, "evals_per_second"),
            "mean_cpu_us_per_eval": cls._mean_or_nan(ok_runs, "cpu_us_per_eval"),
            "feasibility_rate": len(feasible_runs) / len(runs),
            **cls._quality_metrics(ok_runs, feasible_runs),
            "mean_best_time_seconds": cls._mean_or_nan(ok_runs, "best_time_seconds"),
            "mean_cpu_utilization": cls._mean_or_nan(ok_runs, "cpu_utilization"),
            "host_busy_median": cls._busy_median(ok_runs),
            "runs": runs,
        }

    @staticmethod
    def _is_valid_pair(d_run: dict[str, Any], o_run: dict[str, Any]) -> bool:
        """Return whether both paired runs succeeded with positive elapsed wall time.

        Args:
            d_run (dict[str, Any]): Declarative Rust trial record.
            o_run (dict[str, Any]): Baseline arm trial record.

        Returns:
            bool: True when both runs are valid for paired ratio estimation.
        """
        both_ok = (not d_run["failed"]) and (not o_run["failed"])
        return both_ok and d_run["elapsed"] > 0.0 and o_run["elapsed"] > 0.0

    @staticmethod
    def _pair_outcomes(
        valid_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    ) -> tuple[int, int, bool]:
        """Count declarative wins, baseline wins, and equal-work agreement across pairs.

        Args:
            valid_pairs (list[tuple[dict[str, Any], dict[str, Any]]]): Valid paired trials.

        Returns:
            tuple[int, int, bool]: `(wins, losses, equal_work)`.
        """
        wins = sum(d_run["elapsed"] < o_run["elapsed"] for d_run, o_run in valid_pairs)
        losses = sum(o_run["elapsed"] < d_run["elapsed"] for d_run, o_run in valid_pairs)
        equal_work = all(
            d_run["evaluations"] == o_run["evaluations"] for d_run, o_run in valid_pairs
        )
        return wins, losses, equal_work

    @classmethod
    def paired_summary(
        cls,
        decl_runs: list[dict[str, Any]],
        other_runs: list[dict[str, Any]],
        seed: int,
    ) -> dict[str, Any]:
        """Compute paired bootstrap ratio CI and exact sign-test p-value (`other / decl`).

        Args:
            decl_runs (list[dict[str, Any]]): Declarative Rust per-seed records.
            other_runs (list[dict[str, Any]]): Baseline arm per-seed records.
            seed (int): Deterministic bootstrap RNG seed.

        Returns:
            dict[str, Any]: Paired ratio summary (`> 1.0` means declarative is faster).
        """
        valid_pairs = [
            (d_run, o_run)
            for d_run, o_run in zip(decl_runs, other_runs, strict=True)
            if cls._is_valid_pair(d_run, o_run)
        ]
        if not valid_pairs:
            return {"pairs": 0, "equal_work": False}
        ratios = [o_run["elapsed"] / d_run["elapsed"] for d_run, o_run in valid_pairs]
        centre, low, high = bootstrap_ratio_ci(ratios, random.Random(seed))
        wins, losses, equal_work = cls._pair_outcomes(valid_pairs)
        return {
            "pairs": len(valid_pairs),
            "ratio_geometric_mean": centre,
            "ci95": [low, high],
            "covers_1": low <= 1.0 <= high,
            "sign_p": sign_test_p(wins, losses),
            "wins": wins,
            "losses": losses,
            "equal_work": equal_work,
        }

    @staticmethod
    def format_markdown(report: dict[str, Any]) -> str:
        """Format a concise Markdown summary table from a completed study report.

        Args:
            report (dict[str, Any]): Structured report returned by `DeclarativeDecoderStudy.run()`.

        Returns:
            str: Human-readable Markdown summary with fixed-eval and fixed-time tables.
        """
        prov = report["provenance"]
        lines = [
            "# Declarative Decoder Slice 3 Qualification Summary",
            "",
            f"- Commit: `{prov['git_commit']}` (dirty={prov['git_dirty']})",
            f"- Python: `{prov['python_version']}` | "
            f"NumPy: `{prov['numpy_version']}` | Numba: `{prov['numba_version']}`",
            "",
        ]
        for entry in report["results"]:
            lines.extend(StudyReporter._format_instance_section(entry))
        return "\n".join(lines)

    @staticmethod
    def _format_instance_section(entry: dict[str, Any]) -> list[str]:
        """Format one instance's qualification table as Markdown lines.

        Args:
            entry (dict[str, Any]): Single instance report dictionary.

        Returns:
            list[str]: Markdown lines for this instance section.
        """
        lines = [
            f"## {entry['instance']} ({entry['entity_count']}x{entry['resource_count']}, "
            f"{entry['cost_mode']}, planted={entry['planted_objective']:.2f})",
            "",
            "| Arm | Startup (s) | Direct CPU (us) | Fixed-eval solve (s) | Evals/s | "
            "Fixed-time best feas | Feas rate | Diversity |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm_name, fe_arm in entry["fixed_evaluations"]["arms"].items():
            ft_arm = entry["fixed_wall_time"]["arms"][arm_name]
            direct_cpu = entry["direct_profile"][arm_name]["direct"]["cpu_us_per_eval"]
            best_f = (
                f"{ft_arm['best_feasible_objective']:.2f}"
                if ft_arm["best_feasible_objective"] is not None
                else "infeasible"
            )
            lines.append(
                f"| `{arm_name}` | {fe_arm['startup']['total_seconds']:.4f} | "
                f"{direct_cpu:.2f} | {fe_arm['mean_solve_seconds']:.4f} | "
                f"{fe_arm['mean_evals_per_second']:.1f} | {best_f} | "
                f"{ft_arm['feasibility_rate']:.2f} | {ft_arm['phenotype_diversity']} |"
            )
        lines.append("")
        return lines

    @staticmethod
    def parse_cli_config(
        description: str,
        argv: Sequence[str] | None = None,
    ) -> tuple[StudyConfig, Path | None]:
        """Parse CLI arguments into a `StudyConfig` and optional JSON output path.

        Args:
            description (str): CLI help header string.
            argv (Sequence[str] | None): Optional CLI argument sequence.

        Returns:
            tuple[StudyConfig, Path | None]: Parsed study configuration and output path.
        """
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument(
            "--instances",
            default=",".join(StudyConfig().instances),
            help="Comma-separated instance names from InstanceCatalog.",
        )
        parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
        parser.add_argument("--max-evaluations", type=int, default=5000)
        parser.add_argument("--time-limit", type=float, default=0.5)
        parser.add_argument("--eval-repeats", type=int, default=2000)
        parser.add_argument("--workers", default="1,2,4")
        parser.add_argument("--algorithm", default="SA")
        parser.add_argument("--skip-python-engine", action="store_true")
        parser.add_argument("--output", type=Path, default=None)
        args = parser.parse_args(argv)
        config = StudyConfig(
            instances=tuple(item.strip() for item in args.instances.split(",") if item.strip()),
            seeds=tuple(int(item.strip()) for item in args.seeds.split(",") if item.strip()),
            max_evaluations=args.max_evaluations,
            time_limit=args.time_limit,
            eval_repeats=args.eval_repeats,
            worker_counts=tuple(
                int(item.strip()) for item in args.workers.split(",") if item.strip()
            ),
            algorithm=args.algorithm,
            include_python_engine=not args.skip_python_engine,
        )
        return config, args.output
