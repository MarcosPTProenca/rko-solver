"""Tests for bounded quadratic objective terms in the general Mathematical Model IR.

Objective:
- Verify canonicalization, digest stability, the independent oracle, conservative endpoint
  bounds, and native Rust parity for `minimize_quadratic` and `maximize_quadratic`.

Technical approach:
- Build a small mixed model with a box-bounded quadratic objective and one affine constraint.
- Compare the native `CompiledMathModel` witness against `MathModelOracle` on random keys.
- Assert that the affine-only linear lowering refuses quadratic terms instead of dropping them.

Flow (pseudocode):
1. Canonicalize duplicate, reversed and zero-coefficient quadratic terms.
2. Check the oracle objective against a hand-computed value.
3. Check endpoint bounds with corner and square cases.
4. Compare native and oracle objectives on random keys and solve natively with verification.
5. Reject undeclared variables and quadratic lowering to the linear compiler.

Important criteria:
- Native and oracle objectives agree to 1e-9 on every sampled key.
- Quadratic terms are never silently dropped by the linear lowering.

Inputs/Outputs:
- Input: synthetic `MathModel` instances and seeded random-key vectors.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import numpy as np
import pytest
from examples.math_model_ir import build_quadratic_models
from rko_solver import MathModel
from rko_solver import solve_compiled
from rko_solver.modeling import MathModelError
from rko_solver.modeling import MathModelIR
from rko_solver.modeling import MathModelOracle
from rko_solver.modeling.math_ir import quad_endpoints


def _build_quadratic_model(*, maximize: bool = False) -> MathModel:
    """Build a bounded mixed model with a quadratic objective and one affine constraint.

    Args:
        maximize (bool): Whether to declare a maximization objective instead of minimization.

    Returns:
        MathModel: Declarative model with three variables and one row.
    """
    m = MathModel("quadratic_box")
    x = m.add_var("x", lower=-1.0, upper=2.0)
    y = m.add_var("y", lower=-1.0, upper=2.0)
    z = m.add_var("z", domain="integer", lower=0.0, upper=3.0)
    m.add_constraint("cap", x + y, upper=2.5)
    terms = [(x, x, 1.0), (x, y, 0.5), (y, y, 2.0), (z, z, 0.25)]
    if maximize:
        m.maximize_quadratic(-2.0 * y + z, [(a, b, -c) for a, b, c in terms])
    else:
        m.minimize_quadratic(-2.0 * x + z, terms)
    return m


def test_quadratic_terms_are_canonical_merged_and_digest_stable() -> None:
    """Verify reversed pairs merge, zeros drop, and affine digests stay unchanged."""
    m = MathModel("canon")
    x = m.add_var("x", lower=0.0, upper=1.0)
    y = m.add_var("y", lower=0.0, upper=1.0)
    m.minimize_quadratic(x, [(x, y, 1.0), (y, x, 2.0), (y, y, 0.0)])
    ir = m.to_ir()
    assert ir.objective.quad == (("x", "y", 3.0),)
    assert ir.to_dict()["objective"]["quad"] == [["x", "y", 3.0]]

    affine = MathModel("affine")
    a = affine.add_var("x", lower=0.0, upper=1.0)
    affine.minimize(a)
    assert "quad" not in affine.to_ir().to_dict()["objective"]
    restored = MathModelIR.from_dict(ir.to_dict())
    assert restored.to_dict() == ir.to_dict()
    assert restored.digest() == ir.digest()


def test_oracle_objective_matches_hand_computed_value() -> None:
    """Verify the oracle evaluates affine plus quadratic terms exactly."""
    ir = _build_quadratic_model().to_ir()
    report = MathModelOracle(ir).verify({"x": 0.5, "y": -1.0, "z": 2.0})
    expected = -2.0 * 0.5 + 2.0 + (0.5**2) + 0.5 * 0.5 * (-1.0) + 2.0 * (1.0) + 0.25 * 4.0
    assert report.objective == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ([], "Expected 3 keys"),
        ([-0.1, 0.0, 0.0], "index 0"),
        ([0.0, 1.1, 0.0], "index 1"),
        ([0.0, 0.0, float("nan")], "index 2"),
        ([0.0, float("inf"), 0.0], "index 1"),
    ],
)
def test_quadratic_oracle_rejects_invalid_candidate_keys(keys: list[float], message: str) -> None:
    """Reject malformed key vectors before evaluating the objective.

    Args:
        keys (list[float]): Invalid key count or coordinate.
        message (str): Expected indication of the dimension or offending index.
    """
    oracle = MathModelOracle(_build_quadratic_model().to_ir())
    with pytest.raises(ValueError, match=message):
        oracle.evaluate_keys(keys)


@pytest.mark.parametrize(
    ("assignment", "message"),
    [
        ({"x": 0.0, "z": 1.0}, "Missing variable 'y'"),
        ({"x": False, "y": 0.0, "z": 1.0}, "value for variable 'x'"),
        ({"x": 0.0, "y": float("inf"), "z": 1.0}, "value for variable 'y'"),
        ([0.0, 0.0], "Expected 3 variable values"),
        ([0.0, 0.0, True], "value for variable 'z'"),
        ([0.0, float("nan"), 1.0], "value for variable 'y'"),
    ],
)
def test_quadratic_oracle_rejects_malformed_assignments(
    assignment: dict[str, float] | list[float], message: str
) -> None:
    """Require named diagnostics for malformed mapping and positional witnesses.

    Args:
        assignment (dict[str, float] | list[float]): Incomplete or invalid witness values.
        message (str): Expected variable name or dimension diagnostic.
    """
    oracle = MathModelOracle(_build_quadratic_model().to_ir())
    with pytest.raises(ValueError, match=message):
        oracle.verify(assignment)


def test_quadratic_oracle_reports_independent_domain_and_row_violations() -> None:
    """Verify objective and violations from explicit values without native-engine parity.

    At (2, 3, 1.5), the objective is -4 + 1.5 + 4 + 3 + 18 + 0.5625.
    The row exceeds its cap by 2.5 before tolerance. The domain failures are
    an upper-bound violation for y and an integrality violation for z.
    """
    oracle = MathModelOracle(
        _build_quadratic_model().to_ir(), absolute_tolerance=0.125, relative_tolerance=0.0
    )
    report = oracle.verify([2.0, 3.0, 1.5])
    assert not report.feasible
    assert report.objective == 23.0625
    assert report.domain_violations == (
        "y=3.0 outside [-1.0, 2.0]",
        "z=1.5 violates integer integrality",
    )
    assert report.constraint_violations == (("cap", 2.375),)
    assert report.max_violation == report.total_violation == 2.375


def test_quadratic_endpoints_are_exact_for_corners_and_squares() -> None:
    """Verify endpoint bounds for bilinear terms and squares over boxes."""
    bounds = {"x": (-1.0, 2.0), "y": (-1.0, 2.0)}
    assert quad_endpoints((("x", "y", 1.0),), bounds) == pytest.approx((-2.0, 4.0))
    assert quad_endpoints((("x", "x", 1.0),), bounds) == pytest.approx((0.0, 4.0))
    assert quad_endpoints((("x", "x", -1.0),), {"x": (1.0, 2.0)}) == pytest.approx((-4.0, -1.0))


def test_quad_endpoints_rejects_unknown_and_invalid_bounds() -> None:
    """Verify missing, None, non-finite, or inverted bounds raise named MathModelError codes."""
    with pytest.raises(MathModelError) as exc_unknown:
        quad_endpoints((("x", "y", 1.0),), {"x": (0.0, 1.0)})
    assert exc_unknown.value.code == "UNKNOWN_VARIABLE"

    for bad_bound in [(None, 1.0), (0.0, None), (None, None), (float("-inf"), 1.0)]:
        with pytest.raises(MathModelError) as exc_unbounded:
            quad_endpoints((("x", "x", 1.0),), {"x": bad_bound})
        assert exc_unbounded.value.code == "UNSUPPORTED_UNBOUNDED_VARIABLE"

    with pytest.raises(MathModelError) as exc_empty:
        quad_endpoints((("x", "x", 1.0),), {"x": (2.0, 1.0)})
    assert exc_empty.value.code == "EMPTY_DOMAIN"


@pytest.mark.parametrize("lower,upper", [(None, None), (None, 1.0), (0.0, None)])
def test_quadratic_rejects_missing_bounds(lower: float | None, upper: float | None) -> None:
    """Verify unbounded continuous variables fail before native name indexing.

    Args:
        lower (float | None): Proposed lower endpoint.
        upper (float | None): Proposed upper endpoint.
    """
    model = MathModel("unbounded")
    with pytest.raises(MathModelError) as exc:
        model.add_var("x", lower=lower, upper=upper)
    assert exc.value.code == "UNSUPPORTED_UNBOUNDED_VARIABLE"


def test_quadratic_native_indexes_fixed_and_free_variables() -> None:
    """Verify quadratic and affine terms preserve canonical fixed and free names."""
    model = MathModel("mixed_bounds")
    z = model.add_var("z", lower=0.0, upper=4.0, fixed=3.0)
    a = model.add_var("a", lower=-2.0, upper=2.0)
    b = model.add_var("b", domain="binary")
    model.minimize_quadratic(2.0 * a + z, [(a, z, 4.0), (b, z, 5.0), (z, z, 1.0)])
    compiled = model.compile()
    assert compiled.dimension == 2
    decoded = compiled.decode([0.25, 0.75])
    assert decoded.values == {"a": -1.0, "b": 1.0, "z": 3.0}
    assert decoded.objective == pytest.approx(13.0)
    assert MathModelOracle(model.to_ir()).verify(decoded.values).objective == pytest.approx(13.0)


def test_quadratic_lowering_to_linear_compiler_is_refused() -> None:
    """Verify the affine linear compiler rejects quadratic terms instead of dropping them."""
    with pytest.raises(MathModelError) as exc:
        _build_quadratic_model().to_ir().to_compiled_linear_model()
    assert exc.value.code == "UNSUPPORTED_QUADRATIC_OBJECTIVE"


def test_undeclared_quadratic_variable_is_rejected() -> None:
    """Verify quadratic terms referencing undeclared handles fail explicitly."""
    m = MathModel("bad")
    x = m.add_var("x", lower=0.0, upper=1.0)
    other = MathModel("other").add_var("ghost", lower=0.0, upper=1.0)
    with pytest.raises(MathModelError) as exc:
        m.minimize_quadratic(x, [(x, other, 1.0)])
    assert exc.value.code == "UNKNOWN_VARIABLE"


@pytest.mark.parametrize("maximize", [False, True])
def test_native_matches_oracle_on_random_keys(maximize: bool) -> None:
    """Verify native Rust objectives and feasibility match the oracle on random keys."""
    model = _build_quadratic_model(maximize=maximize)
    compiled = model.compile()
    oracle = MathModelOracle(model.to_ir())
    rng = np.random.default_rng(208)
    for _ in range(40):
        keys = rng.random(compiled.dimension).tolist()
        witness = compiled.decode(keys)
        report = oracle.verify(witness.values)
        assert report.feasible == witness.feasible
        assert report.objective == pytest.approx(witness.objective, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("maximize", [False, True])
def test_native_solve_is_oracle_verified(maximize: bool) -> None:
    """Verify a native multi-worker solve passes independent oracle verification."""
    outcome = solve_compiled(
        _build_quadratic_model(maximize=maximize),
        time_limit=5.0,
        algorithms=("SA", "ILS"),
        n_jobs=2,
        random_state=17,
        max_evaluations=800,
        verify_oracle=True,
    )
    assert outcome.spec_kind == "math_model"
    assert outcome.result.engine == "rust"
    assert outcome.oracle_verified is True


def test_quadratic_examples_and_oracle_domain_branches() -> None:
    """Exercise quadratic maximization error guards, example builders, and domain checks."""
    for qmodel in build_quadratic_models():
        outcome = solve_compiled(qmodel, max_evaluations=600, random_state=19)
        assert outcome.spec_kind == "math_model"
        assert outcome.feasible is True
        assert outcome.oracle_verified is True

    foreign = MathModel().add_var("foreign", domain="binary")
    bad_model = MathModel()
    x = bad_model.add_var("x", domain="continuous", lower=0.0, upper=2.0)
    y = bad_model.add_var("y", domain="integer", lower=0.0, upper=2.0)
    b = bad_model.add_var("b", domain="binary")
    bad_model.add_ge("sum_xy", x + y + b, 1.0)
    with pytest.raises(MathModelError) as exc_info:
        bad_model.maximize_quadratic(x, [(x, foreign, 1.0)])
    assert exc_info.value.code == "UNKNOWN_VARIABLE"

    bad_model.maximize_quadratic(x + y + b, [(x, y, 2.0)])
    oracle = MathModelOracle(bad_model.to_ir())
    report = oracle.verify([2.5, 1.3, 0.4])
    assert not report.feasible
    assert any("outside [0.0, 2.0]" in msg for msg in report.domain_violations)
    assert any("violates integer integrality" in msg for msg in report.domain_violations)
    assert any("violates binary integrality" in msg for msg in report.domain_violations)
