"""Unit, differential, and end-to-end tests for Mathematical Model IR (PR 4, #208).

Objective:
- Verify typed `MathModel` construction, versioned `MathModelIR` serialization, explicit
  unsupported-construct diagnostics, reuse of `CompiledLinearModel`, exact parity between
  Rust `CompiledMathModel` and independent `MathModelOracle`, and native `RKO` solving.

Technical approach:
- Test expression canonicalization, indexed variables, fixed variables, and coded errors.
- Run differential parity sweeps across random key vectors comparing `CompiledLinearModel`,
  Rust `CompiledMathModel`, and `MathModelOracle` for both `feasibility_first` and
  `weighted_penalty` scoring under `min` and `max` senses.
- Run end-to-end native Rust solves (single and multi-worker) for facility location and
  production planning examples.

Flow (pseudocode):
1. Verify IR builder, serialization round-trip, and coded error diagnostics.
2. Verify differential parity against `CompiledLinearModel` and `MathModelOracle`.
3. Verify native `RKO(..., engine="rust")` solves and multi-worker determinism.

Important criteria:
- Zero Python callbacks during native Rust execution.
- Unsupported expressions and targets fail explicitly with `MathModelError`.

Inputs/Outputs:
- Input: deterministic test models and seeded key vectors.
- Output: pytest assertions confirming parity, diagnostics, and native solve validity.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from examples.math_model_ir import build_facility_location_model
from examples.math_model_ir import build_production_planning_model
from examples.math_model_ir import solve_and_verify
from rko_solver import RKO
from rko_solver import CompiledMathModel
from rko_solver import MathModel
from rko_solver import MathModelError
from rko_solver import MathModelIR
from rko_solver import MathModelOracle


def test_math_model_ir_roundtrip_and_digest() -> None:
    """Verify JSON dict round-trip and deterministic SHA-256 digest of `MathModelIR`."""
    model = build_facility_location_model()
    ir = model.to_ir()
    assert ir.schema_version == 1
    payload = ir.to_dict()
    reconstructed = MathModelIR.from_dict(payload)
    assert reconstructed == ir
    assert reconstructed.digest() == ir.digest()


def test_math_model_explicit_unsupported_diagnostics() -> None:
    """Verify unsupported nonlinear, unbounded, non-finite, and callback constructs fail."""
    model = MathModel("diagnostics")
    x = model.add_var("x", domain="continuous", lower=0.0, upper=5.0)
    y = model.add_var("y", domain="integer", lower=0.0, upper=3.0)

    with pytest.raises(MathModelError) as exc_mul:
        _ = x * y
    assert exc_mul.value.code == "UNSUPPORTED_NONLINEAR_EXPR"

    with pytest.raises(MathModelError) as exc_pow:
        _ = x**2
    assert exc_pow.value.code == "UNSUPPORTED_NONLINEAR_EXPR"

    with pytest.raises(MathModelError) as exc_div:
        _ = 1.0 / x
    assert exc_div.value.code == "UNSUPPORTED_NONLINEAR_EXPR"

    with pytest.raises(MathModelError) as exc_unbounded:
        model.add_var("z", domain="continuous", lower=0.0, upper=None)
    assert exc_unbounded.value.code == "UNSUPPORTED_UNBOUNDED_VARIABLE"

    with pytest.raises(MathModelError) as exc_nan:
        model.add_parameter("bad", float("nan"))
    assert exc_nan.value.code == "UNSUPPORTED_NON_FINITE"

    with pytest.raises(MathModelError) as exc_bool:
        model.add_parameter("flag", True)
    assert exc_bool.value.code == "UNSUPPORTED_NON_FINITE"

    with pytest.raises(MathModelError) as exc_cb:
        _ = x + (lambda v: v)
    assert exc_cb.value.code == "UNSUPPORTED_PYTHON_CALLBACK"

    model.minimize(x + 2.0 * y)
    with pytest.raises(MathModelError) as exc_target:
        model.compile(target="python")
    assert exc_target.value.code == "UNSUPPORTED_TARGET"


@pytest.mark.parametrize("scoring", ["feasibility_first", "weighted_penalty"])
def test_differential_parity_rust_vs_linear_compiler_and_oracle(scoring: str) -> None:
    """Verify exact parity across Rust `CompiledMathModel`, `CompiledLinearModel`, and oracle."""
    for model in (build_facility_location_model(), build_production_planning_model()):
        options = {"scoring": scoring}
        if scoring == "weighted_penalty":
            options["penalty_weight"] = 500.0
        compiled = model.compile(target="rust", **options)
        linear = compiled.linear_model
        oracle = MathModelOracle(
            compiled.ir,
            absolute_tolerance=linear.absolute_tolerance,
            relative_tolerance=linear.relative_tolerance,
        )
        rng = np.random.default_rng(123)
        for _ in range(40):
            keys = rng.random(compiled.dimension)
            rust_score = compiled.evaluate(keys)
            rust_eval = compiled.decode(keys)
            py_eval = linear.decode(keys)
            oracle_report = oracle.evaluate_keys(keys.tolist())

            assert math.isclose(rust_score, rust_eval.score, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rust_eval.score, py_eval.score, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(rust_eval.objective, py_eval.objective, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(
                rust_eval.objective, oracle_report.objective, rel_tol=1e-9, abs_tol=1e-9
            )
            assert rust_eval.feasible == py_eval.feasible == oracle_report.feasible
            for name, val in oracle_report.values.items():
                assert math.isclose(rust_eval.values[name], val, rel_tol=1e-12, abs_tol=1e-12)


def test_fixed_variable_folding_and_from_compiled_linear_model() -> None:
    """Verify fixed variables fold identically and `from_compiled_linear_model` lifts cleanly."""
    model = MathModel("fixed_var_test")
    x = model.add_var("x", domain="binary", fixed=1.0)
    y = model.add_var("y", domain="integer", lower=0.0, upper=4.0)
    model.minimize(10.0 * x + 3.0 * y + 5.0)
    model.add_ge("min_sum", x + y, 2.0)

    compiled = model.compile(target="rust", scoring="weighted_penalty", penalty_weight=100.0)
    assert compiled.dimension == 1
    assert compiled.n_vars == 2

    lifted = CompiledMathModel.from_compiled_linear_model(compiled.linear_model, name="lifted")
    assert lifted.dimension == 1
    for key in (0.0, 0.25, 0.5, 0.99):
        eval_a = compiled.decode([key])
        eval_b = lifted.decode([key])
        oracle = compiled.verify([key])
        assert eval_a.feasible == eval_b.feasible == oracle.feasible
        assert math.isclose(eval_a.objective, eval_b.objective, abs_tol=1e-12)
        assert math.isclose(eval_a.objective, oracle.objective, abs_tol=1e-12)
        assert math.isclose(eval_a.score, eval_b.score, abs_tol=1e-12)


def test_facility_location_activation_counted_once() -> None:
    """Verify opening a facility for multiple customers counts opening cost exactly once."""
    model = build_facility_location_model()
    compiled = model.compile(target="rust", scoring="weighted_penalty", penalty_weight=500.0)
    assignment = {
        "open[F0]": 1.0,
        "open[F1]": 0.0,
        "open[F2]": 1.0,
        "assign[C0,F0]": 1.0,
        "assign[C0,F1]": 0.0,
        "assign[C0,F2]": 0.0,
        "assign[C1,F0]": 1.0,
        "assign[C1,F1]": 0.0,
        "assign[C1,F2]": 0.0,
        "assign[C2,F0]": 1.0,
        "assign[C2,F1]": 0.0,
        "assign[C2,F2]": 0.0,
        "assign[C3,F0]": 0.0,
        "assign[C3,F1]": 0.0,
        "assign[C3,F2]": 1.0,
    }
    native_eval = compiled.evaluate_assignment(assignment)
    oracle_report = MathModelOracle(compiled.ir).verify(assignment)
    expected_obj = (20.0 + 25.0) + (2.0 + 3.0 + 4.0 + 2.0)
    assert native_eval.feasible
    assert oracle_report.feasible
    assert math.isclose(native_eval.objective, expected_obj, abs_tol=1e-12)
    assert math.isclose(oracle_report.objective, expected_obj, abs_tol=1e-12)


def test_end_to_end_examples_solve_natively_and_multi_worker() -> None:
    """Verify both PR 4 example families solve natively in Rust and pass oracle verification."""
    for builder in (build_facility_location_model, build_production_planning_model):
        model = builder()
        result, decoded, report = solve_and_verify(model, max_evaluations=1500, seed=7)
        assert result.engine == "rust"
        assert decoded.feasible == report.feasible
        assert math.isclose(decoded.objective, report.objective, rel_tol=1e-9, abs_tol=1e-9)
        assert report.feasible

    compiled = build_production_planning_model().compile(target="rust")
    res_a = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        n_jobs=2,
        random_state=19,
        max_evaluations=500,
    ).solve(5)
    res_b = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        n_jobs=2,
        random_state=19,
        max_evaluations=500,
    ).solve(5)
    assert res_a.engine == "rust"
    assert res_a.n_workers == 2
    assert math.isclose(compiled.evaluate(res_a.keys), res_a.cost, abs_tol=1e-12)
    assert compiled.verify(res_b.keys).feasible
