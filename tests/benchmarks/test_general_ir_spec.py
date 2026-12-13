"""Tests for Issue #208 PR 0 dual-IR spec, four-family golden oracles, and baseline runner.

Objective:
- Verify the Mathematical Model IR / Decoder Program IR validation contracts, explicit
  unsupported diagnostics, four independent family oracles, and reproducible multi-family
  baseline execution without altering solver runtime behavior.

Technical approach:
- Exercise valid dual-IR contracts and explicit `IRValidationError` codes across malformed
  schemas, variable domains, key layouts, static scratch, bounded loops, fuel limits,
  direct/mutual recursion, and non-Rust silent fallback attempts.
- Assert all pinned scenarios, signed-zero tie-breaking, fixed facility activation counting,
  scheduling overlap/precedence traps, and bounded continuous feasibility across all four families.
- Run the multi-family baseline CLI and verify `--help`, JSON output, and doc allowlist state.

Flow (pseudocode):
1. Check `COVERAGE_MATRIX` and `UNSUPPORTED_CONSTRUCTS` invariants.
2. Validate boundary specs on all four golden families, then test invalid/unsupported rejections.
3. Verify independent golden oracles, signed-zero ties, and randomized invariants.
4. Run multi-family baseline CLI with `--output` and `--help`.

Important criteria:
- Tests skip optional `numba` or `_native` arms only when missing in the environment.
- Every active arm's returned solver incumbent must match its independent family oracle.

Inputs/Outputs:
- Input: Spec fixtures, malformed spec mutations, pinned key vectors, and CLI temp output path.
- Output: Pytest assertions verifying schema validation, oracle parity, and baseline reporting.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import numpy as np
import pytest
import subprocess
import sys
from benchmarks.engines.declarative_decoder_baseline import BaselineConfig
from benchmarks.engines.general_ir_baseline import GeneralIRBaselineRunner
from benchmarks.engines.general_ir_baseline import main as general_baseline_main
from benchmarks.engines.general_ir_fixtures import FacilityLocationFixture
from benchmarks.engines.general_ir_fixtures import TspGoldenFixture
from benchmarks.engines.general_ir_spec import COVERAGE_MATRIX
from benchmarks.engines.general_ir_spec import UNSUPPORTED_CONSTRUCTS
from benchmarks.engines.general_ir_spec import ConstraintSpec
from benchmarks.engines.general_ir_spec import IRValidationError
from benchmarks.engines.general_ir_spec import KeySliceDecl
from benchmarks.engines.general_ir_spec import LinearTerm
from benchmarks.engines.general_ir_spec import PureFunctionDecl
from benchmarks.engines.general_ir_spec import QuadTerm
from benchmarks.engines.general_ir_spec import ScratchDecl
from benchmarks.engines.general_ir_spec import StmtDecl
from benchmarks.engines.general_ir_spec import VarSpec
from benchmarks.engines.general_ir_validator import GeneralIRValidator
from benchmarks.engines.general_ir_workloads import ContinuousNumericFixture
from benchmarks.engines.general_ir_workloads import SchedulingGoldenFixture
from benchmarks.engines.general_ir_workloads import all_golden_fixtures
from pathlib import Path
from tools import document_noise_gate

ROOT = Path(__file__).resolve().parents[2]


def _has_native() -> bool:
    """Return whether `rko_solver._native` is compiled and importable.

    Returns:
        bool: True when `_native` is installed.
    """
    return importlib.util.find_spec("rko_solver._native") is not None


def test_coverage_matrix_and_unsupported_mappings_are_explicit() -> None:
    """Coverage matrix spans both IR layers, escape hatch, and verifier with explicit codes."""
    layers = {entry.layer for entry in COVERAGE_MATRIX}
    assert layers == {"math_ir", "decoder_ir", "escape_hatch", "verification"}
    assert "unbounded_while" in UNSUPPORTED_CONSTRUCTS
    assert "recursive_call" in UNSUPPORTED_CONSTRUCTS
    assert "arbitrary_python_ast" in UNSUPPORTED_CONSTRUCTS
    assert "silent_fallback" in UNSUPPORTED_CONSTRUCTS
    assert all(entry.to_dict()["layer"] for entry in COVERAGE_MATRIX)


def test_all_four_family_specs_pass_boundary_validation_and_serialize() -> None:
    """All four distinct families pass dual-IR validation and serialize cleanly."""
    fixtures = all_golden_fixtures()
    assert len(fixtures) == 4
    assert len({fixture.family for fixture in fixtures}) == 4
    for fixture in fixtures:
        math_spec = fixture.math_spec()
        decoder_spec = fixture.decoder_spec()
        ownership = GeneralIRValidator.validate_boundary(math_spec, decoder_spec)
        assert ownership["family"] == fixture.family
        assert ownership["math_ir_owner"] == "rko_solver.modeling"
        assert ownership["decoder_ir_owner"] == "rko_solver.declarative"
        assert len(fixture.digest()) == 64
        assert math_spec.to_dict()["family"] == fixture.family
        assert decoder_spec.to_dict()["family"] == fixture.family


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"schema_version": 99}, "UNSUPPORTED_SCHEMA"),
        ({"objective_sense": "median"}, "INVALID_OBJECTIVE_SENSE"),
        ({"objective_constant": float("nan")}, "UNSUPPORTED_NON_FINITE"),
        ({"unsupported_features": ("general_minlp",)}, "UNSUPPORTED_GENERAL_MINLP"),
        ({"variables": ()}, "EMPTY_VARIABLES"),
        (
            {
                "variables": (
                    VarSpec("x", "binary", 0.0, 1.0),
                    VarSpec("x", "binary", 0.0, 1.0),
                )
            },
            "DUPLICATE_OR_EMPTY_VAR",
        ),
        ({"variables": (VarSpec("x", "tensor", 0.0, 1.0),)}, "UNSUPPORTED_VAR_KIND"),
        ({"variables": (VarSpec("x", "continuous", 0.0, float("inf")),)}, "UNSUPPORTED_NON_FINITE"),
        ({"variables": (VarSpec("x", "continuous", 2.0, 1.0),)}, "INVALID_BOUNDS"),
        ({"variables": (VarSpec("b", "binary", 0.0, 2.0),)}, "INVALID_BINARY_BOUNDS"),
        ({"variables": (VarSpec("k", "integer", 0.5, 2.0),)}, "INVALID_INTEGER_BOUNDS"),
        (
            {"objective_terms": (LinearTerm("missing_var", 1.0),)},
            "UNKNOWN_VARIABLE",
        ),
        (
            {"objective_quad_terms": (QuadTerm("open_0", "missing_var", 1.0),)},
            "UNKNOWN_VARIABLE",
        ),
        (
            {"constraints": (ConstraintSpec("bad_kind", "<=", (), 1.0, kind="trigonometric"),)},
            "UNSUPPORTED_CONSTRAINT",
        ),
        (
            {"constraints": (ConstraintSpec("bad_sense", "!=", (), 1.0),)},
            "INVALID_SENSE",
        ),
    ],
)
def test_math_model_validator_rejects_invalid_and_unsupported_constructs(
    overrides: dict[str, object], expected_code: str
) -> None:
    """MathModelSpec validator reports explicit codes for invalid domains, refs, and MINLP."""
    base = FacilityLocationFixture().math_spec()
    bad = dataclasses.replace(base, **overrides)
    with pytest.raises(IRValidationError) as exc_info:
        GeneralIRValidator.validate_math_model(bad)
    assert exc_info.value.code == expected_code


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"schema_version": 9}, "UNSUPPORTED_SCHEMA"),
        ({"target": "python"}, "UNSUPPORTED_TARGET"),
        ({"max_fuel": 0}, "INVALID_FUEL"),
        ({"key_slices": (KeySliceDecl("p", 0, 2),)}, "KEY_DIMENSION_MISMATCH"),
        (
            {"key_slices": (KeySliceDecl("a", 0, 2), KeySliceDecl("b", 1, 2))},
            "INVALID_KEY_SLICE",
        ),
        ({"scratch_buffers": (ScratchDecl("s", "f64", 0),)}, "INVALID_SCRATCH"),
        ({"scratch_buffers": (ScratchDecl("s", "python_obj", 4),)}, "INVALID_SCRATCH"),
        (
            {"functions": (PureFunctionDecl("rec", (("i", "u32"),), "f64", ("rec",), 2),)},
            "UNSUPPORTED_RECURSION",
        ),
        (
            {
                "functions": (
                    PureFunctionDecl("a", (), "f64", ("b",), 2),
                    PureFunctionDecl("b", (), "f64", ("a",), 2),
                )
            },
            "UNSUPPORTED_RECURSION",
        ),
        (
            {"functions": (PureFunctionDecl("bad", (("x", "py_list"),), "f64", (), 2),)},
            "INVALID_PARAM",
        ),
        ({"statements": (StmtDecl("let"),)}, "MISSING_RETURN"),
        (
            {"statements": (StmtDecl("while_unbounded"), StmtDecl("return_eval"))},
            "UNSUPPORTED_UNBOUNDED_LOOP",
        ),
        (
            {"statements": (StmtDecl("python_callback"), StmtDecl("return_eval"))},
            "UNSUPPORTED_PYTHON_CALLBACK",
        ),
        (
            {"statements": (StmtDecl("dynamic_alloc"), StmtDecl("return_eval"))},
            "UNSUPPORTED_DYNAMIC_ALLOCATION",
        ),
        (
            {"statements": (StmtDecl("rng_draw"), StmtDecl("return_eval"))},
            "UNSUPPORTED_STOCHASTIC_DECODER",
        ),
        (
            {"statements": (StmtDecl("for_bounded", max_steps=0), StmtDecl("return_eval"))},
            "INVALID_LOOP_BOUND",
        ),
        (
            {"statements": (StmtDecl("scratch_write", target="missing"), StmtDecl("return_eval"))},
            "UNKNOWN_SCRATCH",
        ),
        (
            {"statements": (StmtDecl("call_pure", callee="missing"), StmtDecl("return_eval"))},
            "UNKNOWN_CALLEE",
        ),
        (
            {"statements": (StmtDecl("reduce_cost", cost_mode="approx"), StmtDecl("return_eval"))},
            "INVALID_COST_MODE",
        ),
        (
            {
                "max_fuel": 4,
                "statements": (StmtDecl("for_bounded", max_steps=4), StmtDecl("return_eval")),
            },
            "FUEL_EXCEEDED",
        ),
    ],
)
def test_decoder_program_validator_rejects_invalid_and_unsupported_constructs(
    overrides: dict[str, object], expected_code: str
) -> None:
    """DecoderProgramSpec validator rejects recursion, unbounded loops, and silent fallbacks."""
    base = TspGoldenFixture().decoder_spec()
    bad = dataclasses.replace(base, **overrides)
    with pytest.raises(IRValidationError) as exc_info:
        GeneralIRValidator.validate_decoder_program(bad)
    assert exc_info.value.code == expected_code


def test_boundary_rejects_mismatched_families() -> None:
    """Combining specs from different families raises FAMILY_MISMATCH."""
    with pytest.raises(IRValidationError) as exc_info:
        GeneralIRValidator.validate_boundary(
            FacilityLocationFixture().math_spec(),
            TspGoldenFixture().decoder_spec(),
        )
    assert exc_info.value.code == "FAMILY_MISMATCH"


def test_golden_fixtures_verify_pinned_cases_ties_signed_zero_and_activation_cost() -> None:
    """Every family oracle passes all pinned cases and enforces key/activation invariants."""
    fixed_obj, linear_obj = FacilityLocationFixture.single_open_check()
    assert fixed_obj == 10.0
    assert linear_obj == 20.0
    for fixture in all_golden_fixtures():
        for case in fixture.golden_cases():
            outcome = fixture.evaluate(case.keys)
            assert outcome.phenotype == case.expected_phenotype
            assert outcome.feasible is case.expected_feasible
            assert outcome.objective == pytest.approx(case.expected_objective, abs=1e-12)
            assert outcome.score == pytest.approx(case.expected_score, abs=1e-12)
            assert bool(outcome.violations) is (not case.expected_feasible)
    with pytest.raises(ValueError, match="Boolean"):
        TspGoldenFixture().evaluate([True, 0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        ContinuousNumericFixture().evaluate([1.1, 0.5, 0.3])
    sched = SchedulingGoldenFixture()
    assert sched.evaluate((0.0, -0.0, 0.2, 0.3)).phenotype == (0, 2, 2, 0)
    rng = np.random.default_rng(208)
    for _ in range(8):
        keys = rng.random(sched.dimension)
        first = sched.evaluate(keys)
        assert first == sched.evaluate(keys)
        assert first.score >= first.objective


def test_multi_family_baseline_runner_and_cli_write_verified_json(tmp_path: Path) -> None:
    """Baseline runner verifies all arms across all four families and emits JSON output."""
    output_path = tmp_path / "pr0-baseline.json"
    exit_code = general_baseline_main(
        [
            "--max-evaluations",
            "40",
            "--seeds",
            "0",
            "--eval-repeats",
            "20",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    by_family = {entry["family"]: entry for entry in payload["families"]}
    assert set(by_family) == {"facility_location", "tsp", "scheduling", "continuous_numeric"}
    for family_name, entry in by_family.items():
        arms = {arm["arm"]: arm for arm in entry["arms"]}
        assert arms["python_callbacks_python"]["status"] == "ok"
        assert arms["python_callbacks_python"]["all_solves_verified"] is True
        if _has_native():
            assert arms["python_callbacks_rust"]["status"] == "ok"
            if importlib.util.find_spec("numba") is not None:
                assert arms["numba_rust"]["status"] == "ok"
                assert arms["numba_rust"]["all_solves_verified"] is True
            if family_name == "facility_location":
                assert arms["native_declarative_rust"]["status"] == "ok"
                assert arms["native_declarative_rust"]["all_solves_verified"] is True
            else:
                assert arms["native_declarative_rust"]["status"] == "not_yet_supported"


def test_general_ir_baseline_cli_help_and_runner_validation() -> None:
    """CLI help succeeds from repo root and invalid empty family sets raise cleanly."""
    completed = subprocess.run(
        [sys.executable, "-m", "benchmarks.engines.general_ir_baseline", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "usage:" in completed.stdout.lower()
    with pytest.raises(ValueError, match="at least one"):
        GeneralIRBaselineRunner(fixtures=(), config=BaselineConfig(max_evaluations=10))


def test_pr0_spec_doc_is_allowlisted_and_registered_in_mkdocs() -> None:
    """PR 0 specification doc passes document noise gate and is listed in mkdocs nav."""
    listing = "docs/declarative-ir-spec.md\ndocs/declarative-ir-scratch.md"
    assert document_noise_gate._noise_paths(listing) == ["docs/declarative-ir-scratch.md"]
    mkdocs_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "declarative-ir-spec.md" in mkdocs_text
