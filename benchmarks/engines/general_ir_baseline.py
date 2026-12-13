"""Reproducible multi-family baseline runner for Issue #208 PR 0.

Objective:
- Measure startup/compile latency, direct micro-evaluation cost, and fixed-work `SA` solve
  behavior across Python callbacks, Numba JIT, and Slice 1 native Rust execution over the four
  PR 0 golden problem families without adding solver runtime changes.

Technical approach:
- Reuse `BaselineConfig`, `PreparedArm`, `ArmBaselineResult`, `SeedRunRecord`, and formatting/
  provenance helpers from `declarative_decoder_arms` and `declarative_decoder_baseline`.
- Verify every active arm against the independent Python family oracle on pinned golden cases
  (including ties, signed zero, and infeasibility) and 16 deterministic random key vectors.
- Report unsupported families (`tsp`, `scheduling`, `continuous_numeric`) on
  `native_declarative_rust` explicitly as `not_yet_supported` pending PR 2 bounded IR.

Flow (pseudocode):
1. Validate all four family dual-IR specs and verify every pinned golden expectation.
2. Construct active `Callbacks`, `Numba`, and `native_declarative_rust` arms per family.
3. Verify score parity (`<= 1e-12`), time repeated direct evals, and run seeded `SA` solves.
4. Re-evaluate every returned incumbent independently and output provenance, matrix, and summary.

Important criteria:
- Uses `time.perf_counter()` and avoids temporary shared-library DLL locks.
- Measurements establish reproducible baselines only, never speedup or backend-promotion claims.

Inputs/Outputs:
- Input: CLI options `--families`, `--max-evaluations`, `--seeds`, `--eval-repeats`, `--output`.
- Output: Markdown summary on stdout and optional versioned JSON report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import numpy as np
import platform
import statistics
import time
from benchmarks.engines.declarative_decoder_arms import ArmBaselineResult
from benchmarks.engines.declarative_decoder_arms import BaselineArmFactory
from benchmarks.engines.declarative_decoder_arms import PreparedArm
from benchmarks.engines.declarative_decoder_arms import SeedRunRecord
from benchmarks.engines.declarative_decoder_baseline import BaselineConfig
from benchmarks.engines.declarative_decoder_baseline import DeclarativeDecoderBaseline
from benchmarks.engines.declarative_decoder_baseline import _parse_seeds
from benchmarks.engines.general_ir_fixtures import FacilityLocationFixture
from benchmarks.engines.general_ir_fixtures import GoldenCase
from benchmarks.engines.general_ir_numba_arms import build_numba_evaluator
from benchmarks.engines.general_ir_spec import COVERAGE_MATRIX
from benchmarks.engines.general_ir_spec import UNSUPPORTED_CONSTRUCTS
from benchmarks.engines.general_ir_validator import GeneralIRValidator
from benchmarks.engines.general_ir_workloads import GoldenFixture
from benchmarks.engines.general_ir_workloads import all_golden_fixtures
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import Numba
from typing import Any


class GeneralIRBaselineRunner:
    """Execute and report PR 0 dual-IR multi-family parity and timing baselines.

    Responsibilities:
    - Validate all selected golden family specs and pinned reference expectations.
    - Build `Callbacks`, `Numba`, and `native_declarative_rust` arms per family.
    - Measure parity, direct evaluation latency, seeded `SA` solves, and provenance.

    Attributes:
        fixtures (tuple[GoldenFixture, ...]): Selected validated family fixtures.
        config (BaselineConfig): Shared budget and seed configuration.
    """

    def __init__(
        self,
        fixtures: Sequence[GoldenFixture] | None = None,
        config: BaselineConfig | None = None,
    ) -> None:
        """Initialize the multi-family baseline runner.

        Args:
            fixtures (Sequence[GoldenFixture] | None): Optional fixture subset; defaults to all 4.
            config (BaselineConfig | None): Optional budget/seed configuration.

        Raises:
            ValueError: If `fixtures` is empty or `config` is invalid.
        """
        self.fixtures = tuple(fixtures) if fixtures is not None else all_golden_fixtures()
        if not self.fixtures:
            raise ValueError("Select at least one golden family fixture.")
        self.config = (
            config if config is not None else BaselineConfig(max_evaluations=500, eval_repeats=1000)
        )
        self.config.validate()

    @staticmethod
    def _assert_case(fixture: GoldenFixture, case: GoldenCase) -> None:
        """Verify one pinned golden expectation against its independent family oracle.

        Args:
            fixture (GoldenFixture): Family fixture instance.
            case (GoldenCase): Pinned expectation record.

        Raises:
            RuntimeError: If oracle phenotype, feasibility, objective, or score disagrees.
        """
        outcome = fixture.evaluate(case.keys)
        observed = (outcome.family, outcome.phenotype, outcome.feasible, not outcome.violations)
        expected = (
            fixture.family,
            case.expected_phenotype,
            case.expected_feasible,
            case.expected_feasible,
        )
        obj_err = abs(outcome.objective - case.expected_objective)
        score_err = abs(outcome.score - case.expected_score)
        if observed != expected or obj_err > 1e-12 or score_err > 1e-12:
            raise RuntimeError(
                f"Golden case {fixture.family}/{case.name} mismatch: {outcome.to_dict()}"
            )

    def verify_golden_contracts(self) -> dict[str, dict[str, str]]:
        """Validate dual-IR contracts, activation semantics, and pinned golden cases.

        Returns:
            dict[str, dict[str, str]]: Verified boundary ownership metadata per family.

        Raises:
            RuntimeError: If single-facility activation or any golden case fails.
        """
        fixed_obj, linear_obj = FacilityLocationFixture.single_open_check()
        if fixed_obj != 10.0 or linear_obj != 20.0:
            raise RuntimeError("Single-facility fixed activation invariant failed.")
        ownership: dict[str, dict[str, str]] = {}
        for fixture in self.fixtures:
            ownership[fixture.family] = GeneralIRValidator.validate_boundary(
                fixture.math_spec(), fixture.decoder_spec()
            )
            for case in fixture.golden_cases():
                self._assert_case(fixture, case)
        return ownership

    @staticmethod
    def _callbacks_arm(fixture: GoldenFixture, engine: str) -> PreparedArm:
        """Create a Python `Callbacks` arm for one family and engine.

        Args:
            fixture (GoldenFixture): Target family fixture.
            engine (str): `python` or `rust`.

        Returns:
            PreparedArm: Prepared callback arm.
        """
        started = time.perf_counter()
        problem = Callbacks(fixture.evaluate, lambda out: float(out.score), fixture.dimension)
        warmup = np.asarray(fixture.golden_cases()[0].keys, dtype=np.float64)
        _ = float(fixture.evaluate(warmup).score)
        elapsed = time.perf_counter() - started
        execution = "sequential" if engine == "python" else None
        return PreparedArm(
            arm=f"python_callbacks_{engine}",
            engine=engine,
            execution=execution,
            problem=problem,
            direct_eval=lambda keys: float(fixture.evaluate(keys).score),
            startup_seconds=elapsed,
        )

    @staticmethod
    def _numba_arm(fixture: GoldenFixture) -> PreparedArm | ArmBaselineResult:
        """Create a deterministic Numba JIT arm for one family when Numba is available.

        Args:
            fixture (GoldenFixture): Target family fixture.

        Returns:
            PreparedArm | ArmBaselineResult: Active Numba arm or explicit skip record.
        """
        if importlib.util.find_spec("numba") is None:
            return BaselineArmFactory.skipped_arm("numba_rust", "rust", "numba is not installed")
        started = time.perf_counter()
        compiled = build_numba_evaluator(fixture)
        problem = Numba(compiled, fixture.dimension)
        warmup = np.asarray(fixture.golden_cases()[0].keys, dtype=np.float64)
        _ = float(compiled(warmup))
        elapsed = time.perf_counter() - started
        return PreparedArm(
            arm="numba_rust",
            engine="rust",
            execution=None,
            problem=problem,
            direct_eval=lambda keys: float(compiled(keys)),
            startup_seconds=elapsed,
        )

    @staticmethod
    def _native_arm(fixture: GoldenFixture) -> PreparedArm | ArmBaselineResult:
        """Create the Slice 1 native declarative arm or emit an honest unsupported record.

        Args:
            fixture (GoldenFixture): Target family fixture.

        Returns:
            PreparedArm | ArmBaselineResult: Compiled `facility_location` arm or PR 2 skip record.
        """
        if not isinstance(fixture, FacilityLocationFixture):
            return BaselineArmFactory.skipped_arm(
                "native_declarative_rust",
                "rust",
                f"PR 0 spec only: {fixture.family} needs PR 2 bounded IR control flow",
                status="not_yet_supported",
            )
        ref = fixture.reference
        started = time.perf_counter()
        data = DecoderData.from_arrays(
            demands=ref.demands,
            capacities=ref.capacities,
            eligibility_offsets=ref.eligibility_offsets,
            eligibility_ids=ref.eligibility_targets,
            costs=ref.resource_costs,
        )
        decoder = Decoder.define(key_layout={"priority": ref.entity_count})
        order = decoder.sort("entities", by=decoder.keys("priority"))
        assigned = decoder.assign(order, candidates="eligibility", policy="first_feasible")
        decoder.minimize(
            decoder.assignment_cost(
                assigned,
                "costs",
                mode="fixed_activation",
                infeasibility_penalty=ref.infeasibility_penalty,
            )
        )
        program = decoder.compile(data, target="rust")
        warmup = np.asarray(fixture.golden_cases()[0].keys, dtype=np.float64)
        _ = float(program.evaluate(warmup))
        elapsed = time.perf_counter() - started
        return PreparedArm(
            arm="native_declarative_rust",
            engine="rust",
            execution=None,
            problem=program,
            direct_eval=lambda keys: float(program.evaluate(keys)),
            startup_seconds=elapsed,
        )

    def _build_family_arms(
        self, fixture: GoldenFixture, native_ok: bool
    ) -> list[PreparedArm | ArmBaselineResult]:
        """Construct ordered baseline arms for one problem family.

        Args:
            fixture (GoldenFixture): Family fixture to benchmark.
            native_ok (bool): Whether `rko_solver._native` is importable.

        Returns:
            list[PreparedArm | ArmBaselineResult]: Active and explicitly excluded arms.
        """
        arms: list[PreparedArm | ArmBaselineResult] = [self._callbacks_arm(fixture, "python")]
        if not native_ok:
            for name in ("python_callbacks_rust", "numba_rust", "native_declarative_rust"):
                arms.append(BaselineArmFactory.skipped_arm(name, "rust", "_native missing"))
            return arms
        arms.extend(
            [
                self._callbacks_arm(fixture, "rust"),
                self._numba_arm(fixture),
                self._native_arm(fixture),
            ]
        )
        return arms

    @staticmethod
    def _verify_vectors(
        fixture: GoldenFixture,
        candidate: PreparedArm,
        vectors: list[np.ndarray],
    ) -> float:
        """Verify direct evaluator parity across all golden and random test vectors.

        Args:
            fixture (GoldenFixture): Family oracle fixture.
            candidate (PreparedArm): Active prepared arm.
            vectors (list[np.ndarray]): Golden and random test vectors.

        Returns:
            float: Maximum absolute score discrepancy observed.

        Raises:
            RuntimeError: If any evaluated vector diverges from the independent oracle.
        """
        max_diff = 0.0
        for vector in vectors:
            expected = fixture.evaluate(vector).score
            observed = float(candidate.direct_eval(vector))
            diff = abs(observed - expected)
            if not math.isfinite(observed) or diff > 1e-12:
                raise RuntimeError(
                    f"Parity failure on {fixture.family}/{candidate.arm}: "
                    f"expected {expected}, got {observed}"
                )
            max_diff = max(max_diff, diff)
        return max_diff

    def _solve_one_seed(self, fixture: GoldenFixture, arm: PreparedArm, seed: int) -> SeedRunRecord:
        """Execute one fixed-work solve, check oracle parity, and return its record.

        Args:
            fixture (GoldenFixture): Family oracle fixture.
            arm (PreparedArm): Prepared backend arm.
            seed (int): Random seed.

        Returns:
            SeedRunRecord: Verified solve metrics and host load samples.

        Raises:
            RuntimeError: If reported best cost disagrees with the independent oracle.
        """
        load_before = DeclarativeDecoderBaseline._load_avg_1m()
        started = time.perf_counter()
        result = RKO(
            arm.problem,
            engine=arm.engine,
            execution=arm.execution,
            algorithms=[self.config.algorithm],
            n_jobs=1 if arm.engine == "rust" else None,
            max_evaluations=self.config.max_evaluations,
            random_state=seed,
        ).solve(60.0)
        wall = time.perf_counter() - started
        load_after = DeclarativeDecoderBaseline._load_avg_1m()
        outcome = fixture.evaluate(result.keys)
        reported = float(result.cost)
        if abs(reported - outcome.score) > 1e-12:
            raise RuntimeError(
                f"Parity mismatch on {fixture.family}/{arm.arm}: {reported} != {outcome.score}"
            )
        evals = int(result.searches[0].n_evaluations)
        rate = (float(evals) / wall) if wall > 0 else 0.0
        return SeedRunRecord(
            seed,
            wall,
            evals,
            str(result.searches[0].stop_reason),
            reported,
            outcome.score,
            outcome.objective,
            outcome.feasible,
            True,
            rate,
            load_before,
            load_after,
        )

    def _measure_family_arm(
        self,
        fixture: GoldenFixture,
        candidate: PreparedArm | ArmBaselineResult,
        vectors: list[np.ndarray],
    ) -> ArmBaselineResult:
        """Verify parity, measure direct evaluations, and run seeded solves for one arm.

        Args:
            fixture (GoldenFixture): Family oracle fixture.
            candidate (PreparedArm | ArmBaselineResult): Prepared or skipped arm.
            vectors (list[np.ndarray]): Golden and random parity vectors.

        Returns:
            ArmBaselineResult: Complete arm metrics and verified solve runs.
        """
        if isinstance(candidate, ArmBaselineResult):
            return candidate
        max_diff = self._verify_vectors(fixture, candidate, vectors)
        started = time.perf_counter()
        for idx in range(self.config.eval_repeats):
            _ = candidate.direct_eval(vectors[idx % len(vectors)])
        eval_us = ((time.perf_counter() - started) / float(self.config.eval_repeats)) * 1e6
        runs = tuple(self._solve_one_seed(fixture, candidate, seed) for seed in self.config.seeds)
        return ArmBaselineResult(
            arm=candidate.arm,
            engine=candidate.engine,
            execution=candidate.execution,
            status="ok",
            reason="supported",
            startup_seconds=candidate.startup_seconds,
            eval_us_per_call=eval_us,
            parity_checks=len(vectors),
            max_parity_abs_diff=max_diff,
            mean_wall_seconds=statistics.fmean(run.wall_seconds for run in runs),
            mean_evals_per_second=statistics.fmean(run.evals_per_second for run in runs),
            all_solves_verified=all(run.parity_ok for run in runs),
            runs=runs,
        )

    @staticmethod
    def collect_provenance(ownership: dict[str, dict[str, str]]) -> dict[str, Any]:
        """Capture git revision, environment versions, load, and PR 0 coverage metadata.

        Args:
            ownership (dict[str, dict[str, str]]): Verified boundary ownership per family.

        Returns:
            dict[str, Any]: Provenance dictionary for reproducible JSON reporting.
        """
        root = Path(__file__).resolve().parents[2]
        native_ok, cpp_ok = BaselineArmFactory.native_status()
        dirty = DeclarativeDecoderBaseline._command_output(
            ["git", "status", "--porcelain"], cwd=root
        )
        return {
            "git_commit": DeclarativeDecoderBaseline._command_output(
                ["git", "rev-parse", "HEAD"], cwd=root
            ),
            "git_dirty": bool(dirty),
            "rko_solver_version": DeclarativeDecoderBaseline._package_version("rko-solver"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "numba_version": DeclarativeDecoderBaseline._package_version("numba"),
            "native_available": native_ok,
            "cpp_available": cpp_ok,
            "rustc_version": DeclarativeDecoderBaseline._command_output(["rustc", "--version"]),
            "load_avg_1m": DeclarativeDecoderBaseline._load_avg_1m(),
            "ownership": ownership,
            "coverage_matrix": [entry.to_dict() for entry in COVERAGE_MATRIX],
            "unsupported_codes": dict(sorted(UNSUPPORTED_CONSTRUCTS.items())),
        }

    def run(self) -> dict[str, Any]:
        """Execute dual-IR validation and multi-family baseline benchmarks.

        Returns:
            dict[str, Any]: Versioned report containing provenance, specs, and family arm results.
        """
        ownership = self.verify_golden_contracts()
        native_ok, _ = BaselineArmFactory.native_status()
        rng = np.random.default_rng(208)
        families: list[dict[str, Any]] = []
        for fixture in self.fixtures:
            golden = [np.asarray(case.keys, dtype=np.float64) for case in fixture.golden_cases()]
            random_vecs = [
                np.ascontiguousarray(rng.random(fixture.dimension), dtype=np.float64)
                for _ in range(16)
            ]
            vectors = golden + random_vecs
            arms = [
                self._measure_family_arm(fixture, arm, vectors).to_dict()
                for arm in self._build_family_arms(fixture, native_ok)
            ]
            families.append(
                {
                    "family": fixture.family,
                    "dimension": fixture.dimension,
                    "digest": fixture.digest(),
                    "math_spec": fixture.math_spec().to_dict(),
                    "decoder_spec": fixture.decoder_spec().to_dict(),
                    "golden_cases": [case.to_dict() for case in fixture.golden_cases()],
                    "arms": arms,
                }
            )
        return {
            "schema_version": 1,
            "config": asdict(self.config),
            "provenance": self.collect_provenance(ownership),
            "families": families,
        }

    @staticmethod
    def format_summary(report: dict[str, Any]) -> str:
        """Render a Markdown summary table across all measured families and arms.

        Args:
            report (dict[str, Any]): Structured report returned by `run()`.

        Returns:
            str: Human-readable Markdown summary.
        """
        prov = report["provenance"]
        lines = [
            "# General IR PR 0 Multi-Family Baseline (#208)",
            "",
            f"- Git commit: `{prov['git_commit']}` (dirty={prov['git_dirty']}) | "
            f"Python: `{prov['python_version']}` | NumPy: `{prov['numpy_version']}` | "
            f"Numba: `{prov['numba_version']}` | Native: `{prov['native_available']}` "
            f"(cpp={prov['cpp_available']}) | load_1m: `{prov['load_avg_1m']}`",
            "",
            "| Family | Arm | Engine | Status | Startup (s) | Direct eval (us) | Mean solve (s) | "
            "Mean evals/s | Parity |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for fam in report["families"]:
            for arm in fam["arms"]:
                row = DeclarativeDecoderBaseline._format_arm_row(arm)
                lines.append(f"| `{fam['family']}` {row}")
        return "\n".join(lines) + "\n"


def _select_families(raw: str | None) -> tuple[GoldenFixture, ...]:
    """Resolve a comma-separated CLI family filter against the four golden fixtures.

    Args:
        raw (str | None): Optional comma-separated family names; None selects all.

    Returns:
        tuple[GoldenFixture, ...]: Selected golden fixtures.

    Raises:
        argparse.ArgumentTypeError: If any requested family name is unknown.
    """
    available = {fixture.family: fixture for fixture in all_golden_fixtures()}
    if not raw:
        return tuple(available.values())
    chosen = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = sorted(set(chosen) - set(available))
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown families: {unknown}")
    return tuple(available[name] for name in chosen)


def _emit_report(report: dict[str, Any], output_path: Path | None) -> int:
    """Print Markdown summary and optionally persist JSON report payload.

    Args:
        report (dict[str, Any]): Structured baseline report.
        output_path (Path | None): Optional JSON output file path.

    Returns:
        int: Zero exit status.
    """
    print(GeneralIRBaselineRunner.format_summary(report))
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2) + "\n"
        output_path.write_text(payload, encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PR 0 multi-family baseline CLI and print Markdown output.

    Args:
        argv (Sequence[str] | None): Optional CLI argument vector.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--families", type=str, default=None)
    parser.add_argument("--max-evaluations", type=int, default=500)
    parser.add_argument("--seeds", type=_parse_seeds, default=(0, 1, 2))
    parser.add_argument("--eval-repeats", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    config = BaselineConfig(
        max_evaluations=args.max_evaluations,
        seeds=args.seeds,
        eval_repeats=args.eval_repeats,
    )
    runner = GeneralIRBaselineRunner(fixtures=_select_families(args.families), config=config)
    return _emit_report(runner.run(), args.output)


if __name__ == "__main__":
    raise SystemExit(main())
