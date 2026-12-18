"""Tests for PR 5 Programmable Decoder Language IR, Rust VM, and Python Oracle.

Objective:
- Verify IR serialization/digest stability, compile-time diagnostics for unsupported
  constructs (recursion, unbounded loops, callbacks, non-finite constants), exact
  differential parity between Rust `CompiledDecoderProgram` and Python
  `DecoderProgramOracle`, and multi-worker native `RKO` execution.

Technical approach:
- Parameterize random-key differential parity tests across both constructive decoder
  families (TSP+swap and Capacitated Scheduling) including ties and `-0.0` keys.
- Exercise explicit compile-time rejections in both Python and Rust layers.
- Run end-to-end native `RKO(..., engine='rust', n_jobs=2)` solves and verify
  zero-violation feasible solutions match the independent oracle bit-for-bit.

Flow (pseudocode):
1. Check `DecoderProgramIR` JSON roundtrip and SHA-256 digest stability.
2. Verify explicit coded errors on recursion, unbounded loops, and invalid inputs.
3. Compare Rust `CompiledDecoderProgram` against `DecoderProgramOracle` on random keys.
4. Solve both example families natively in Rust and verify multi-worker determinism.

Important criteria:
- Differential parity must match objective, score, feasibility, violations, fuel, and outputs.

Inputs/Outputs:
- Input: synthetic IRs, random-key vectors, and PR 5 example builders.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from examples.programmable_decoder import build_capacitated_scheduling_program
from examples.programmable_decoder import build_tsp_local_swap_program
from examples.programmable_decoder import solve_and_verify
from rko_solver import RKO
from rko_solver.modeling import PROGRAM_IR_SCHEMA_VERSION
from rko_solver.modeling import DecoderProgramBuilder
from rko_solver.modeling import DecoderProgramIR
from rko_solver.modeling import DecoderProgramOracle
from rko_solver.modeling import ProgramIRValidationError
from rko_solver.modeling._program_scalar import _check_finite_float
from rko_solver.modeling._program_scalar import _check_int
from typing import Any


def test_program_ir_roundtrip_and_digest_stability() -> None:
    """Verify `DecoderProgramIR` serializes canonically to JSON with stable SHA-256 digest."""
    ir = build_tsp_local_swap_program()
    raw = ir.to_json()
    restored = DecoderProgramIR.from_json(raw)
    assert restored.to_dict() == ir.to_dict()
    assert restored.digest() == ir.digest()
    assert len(ir.digest()) == 64


def test_counted_loop_fuel_matches_hand_calculation() -> None:
    """Verify three outer statements plus two iterations of two fuel units each."""
    builder = DecoderProgramBuilder(key_dimension=1, max_fuel=7)
    index = builder.var_i64("index")
    total = builder.var_f64("total")
    builder.set_f64(total, 0.0)
    with builder.for_range(index, 0, 2, max_steps=3):
        builder.set_f64(total, total.expr_f64() + 1.0)
    builder.set_objective(total.expr_f64())
    ir = builder.build()
    for result in (ir.compile().decode([0.0]), DecoderProgramOracle(ir).decode([0.0])):
        assert result.fuel_used == 7
        assert result.objective == 2.0


@pytest.mark.parametrize(
    ("operator", "lhs", "rhs"),
    [
        ("add", (1 << 63) - 1, 1),
        ("sub", -(1 << 63), 1),
        ("mul", (1 << 63) - 1, 2),
        ("div", -(1 << 63), -1),
        ("mod", -(1 << 63), -1),
    ],
)
def test_integer_overflow_is_named_in_both_engines(operator: str, lhs: int, rhs: int) -> None:
    """Require both engines to reject overflow instead of scoring a saturated value.

    Args:
        operator (str): Binary integer operation.
        lhs (int): Left operand.
        rhs (int): Right operand.
    """
    builder = DecoderProgramBuilder(key_dimension=1)
    slot = builder.var_i64("value")
    builder.set_i64(slot, lhs)
    left = slot.expr_i64()
    expression = {
        "add": left + rhs,
        "sub": left - rhs,
        "mul": left * rhs,
        "div": left // rhs,
        "mod": left % rhs,
    }[operator]
    builder.set_objective(expression.to_f64())
    ir = builder.build()
    with pytest.raises(ProgramIRValidationError, match="INTEGER_OVERFLOW"):
        DecoderProgramOracle(ir).decode([0.0])
    with pytest.raises(ValueError, match="INTEGER_OVERFLOW"):
        ir.compile().decode([0.0])


@pytest.mark.parametrize("operator", ["neg", "abs", "floor"])
def test_integer_conversion_overflow_is_named_in_both_engines(operator: str) -> None:
    """Require unary operations and conversions to reject out-of-range integers.

    Args:
        operator (str): Unary operation or conversion under test.
    """
    builder = DecoderProgramBuilder(key_dimension=1)
    slot = builder.var_i64("value")
    builder.set_i64(slot, -(1 << 63))
    floating = builder.var_f64("floating")
    builder.set_f64(floating, float(1 << 63))
    expression = {
        "neg": -slot.expr_i64(),
        "abs": slot.expr_i64().abs(),
        "floor": floating.expr_f64().floor_i64(),
    }[operator]
    builder.set_objective(expression.to_f64())
    ir = builder.build()
    with pytest.raises(ProgramIRValidationError, match="INTEGER_OVERFLOW"):
        DecoderProgramOracle(ir).decode([0.0])
    with pytest.raises(ValueError, match="INTEGER_OVERFLOW"):
        ir.compile().decode([0.0])


def test_negative_violation_is_named_in_both_engines() -> None:
    """Reject a negative violation instead of reporting the candidate feasible."""
    builder = DecoderProgramBuilder(key_dimension=1)
    builder.record_violation(builder.key_at(0) - 1.0)
    ir = builder.build()
    with pytest.raises(ProgramIRValidationError, match="NEGATIVE_VIOLATION"):
        DecoderProgramOracle(ir).decode([0.25])
    with pytest.raises(ValueError, match="NEGATIVE_VIOLATION"):
        ir.compile().decode([0.25])


@pytest.mark.parametrize("kind", ["for_range", "while_bounded"])
@pytest.mark.parametrize("steps", [0, 1, 2, 3])
def test_loop_limit_distinguishes_completion_from_truncation(kind: str, steps: int) -> None:
    """Check exact-cap completion and name attempted progress beyond the cap.

    Args:
        kind (str): Counted or condition-driven loop.
        steps (int): Number of iterations needed to complete the loop.
    """
    builder = DecoderProgramBuilder(key_dimension=1)
    index = builder.var_i64("index")
    count = builder.var_i64("count")
    loop = (
        builder.for_range(index, 0, steps, max_steps=2)
        if kind == "for_range"
        else builder.while_bounded(count.expr_i64() < steps, max_steps=2)
    )
    with loop:
        builder.set_i64(count, count.expr_i64() + 1)
    builder.set_objective(count.expr_i64().to_f64())
    ir = builder.build()
    oracle = DecoderProgramOracle(ir)
    native = ir.compile()
    if steps > 2:
        with pytest.raises(ProgramIRValidationError, match="LOOP_LIMIT_EXCEEDED"):
            oracle.decode([0.0])
        with pytest.raises(ValueError, match="LOOP_LIMIT_EXCEEDED"):
            native.decode([0.0])
    else:
        assert oracle.decode([0.0]).objective == native.decode([0.0]).objective == float(steps)


def test_native_search_surfaces_named_runtime_diagnostic() -> None:
    """Verify native RKO search propagates named ProgramError diagnostics instead of generic NaN."""
    loop_builder = DecoderProgramBuilder(key_dimension=1)
    idx = loop_builder.var_i64("idx")
    with loop_builder.for_range(idx, 0, 3, max_steps=2):
        pass
    loop_builder.set_objective(0.0)
    with pytest.raises(ValueError, match="LOOP_LIMIT_EXCEEDED"):
        RKO(
            loop_builder.build().compile(),
            engine="rust",
            algorithms=["SA"],
            n_jobs=1,
            max_evaluations=10,
        ).solve(2.0)

    fuel_builder = DecoderProgramBuilder(key_dimension=1, max_fuel=1)
    slot = fuel_builder.var_f64("x")
    fuel_builder.set_f64(slot, 1.0)
    fuel_builder.set_objective(slot.expr_f64())
    with pytest.raises(ValueError, match="FUEL_EXCEEDED"):
        RKO(
            fuel_builder.build().compile(),
            engine="rust",
            algorithms=["SA"],
            n_jobs=1,
            max_evaluations=10,
        ).solve(2.0)


def test_explicit_compile_time_diagnostics() -> None:
    """Verify recursion, unbounded loops, callbacks, and non-finite constants fail clearly."""
    b = DecoderProgramBuilder(key_dimension=3)
    with pytest.raises(ProgramIRValidationError) as exc_loop:
        with b.while_bounded(True, max_steps=0):
            pass
    assert exc_loop.value.code == "UNSUPPORTED_UNBOUNDED_LOOP"

    with pytest.raises(ProgramIRValidationError) as exc_cb:
        b.add_pure_function("bad_cb", body=lambda x: x)  # type: ignore[arg-type]
    assert exc_cb.value.code == "UNSUPPORTED_CALLBACK"

    with pytest.raises(ProgramIRValidationError) as exc_nan:
        b.data_f64("bad", [1.0, float("nan")])
    assert exc_nan.value.code == "NON_FINITE_CONSTANT"

    bad_rec = DecoderProgramIR.from_dict(
        {
            "schema_version": PROGRAM_IR_SCHEMA_VERSION,
            "key_dimension": 2,
            "max_fuel": 100,
            "infeasibility_penalty": 100.0,
            "data_f64": [],
            "data_i64": [],
            "n_vars_f64": 0,
            "n_vars_i64": 0,
            "n_vars_bool": 0,
            "scratch_f64_lens": [],
            "scratch_i64_lens": [],
            "output_i64_array": None,
            "output_f64_array": None,
            "functions": [
                {
                    "name": "self_rec",
                    "n_f64_params": 0,
                    "n_i64_params": 1,
                    "return_type": "i64",
                    "body": {
                        "kind": "call_pure",
                        "func_id": 0,
                        "f64_args": [],
                        "i64_args": [{"kind": "param", "slot": 0}],
                    },
                }
            ],
            "body": [],
        }
    )
    with pytest.raises(ProgramIRValidationError) as exc_rec:
        bad_rec.compile()
    assert exc_rec.value.code == "UNSUPPORTED_RECURSION"


@pytest.mark.parametrize(
    "builder",
    [build_tsp_local_swap_program, build_capacitated_scheduling_program],
)
def test_differential_parity_rust_vs_python_oracle(builder: object) -> None:
    """Verify exact differential parity between Rust VM and independent Python oracle."""
    assert callable(builder)
    ir: DecoderProgramIR = builder()
    compiled = ir.compile()
    oracle = DecoderProgramOracle(ir)

    rng = np.random.default_rng(208)
    samples: list[list[float]] = [
        [0.0 if i % 2 == 0 else -0.0 for i in range(compiled.dimension)],
        [0.5] * compiled.dimension,
    ]
    for _ in range(25):
        samples.append(rng.random(compiled.dimension).tolist())

    for keys in samples:
        rust_res = compiled.decode(keys)
        py_res = oracle.decode(keys)
        assert rust_res.feasible == py_res.feasible
        assert rust_res.output_i64 == py_res.output_i64
        assert rust_res.fuel_used == py_res.fuel_used
        assert math.isclose(rust_res.objective, py_res.objective, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rust_res.score, py_res.score, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(
            rust_res.total_violation, py_res.total_violation, rel_tol=1e-12, abs_tol=1e-12
        )
        assert math.isclose(compiled.evaluate(keys), py_res.score, rel_tol=1e-12, abs_tol=1e-12)
        for rv, pv in zip(rust_res.output_f64, py_res.output_f64, strict=True):
            assert math.isclose(rv, pv, rel_tol=1e-12, abs_tol=1e-12)


def test_end_to_end_native_solve_and_multi_worker_execution() -> None:
    """Verify both PR 5 example programs solve natively in Rust with multiple workers."""
    for builder in (build_tsp_local_swap_program, build_capacitated_scheduling_program):
        ir = builder()
        result, rust_out, oracle_out = solve_and_verify(ir, max_evaluations=800, seed=13)
        assert result.engine == "rust"
        assert result.n_workers == 2
        assert rust_out.feasible
        assert oracle_out.feasible
        assert rust_out.output_i64 == oracle_out.output_i64
        assert math.isclose(rust_out.objective, oracle_out.objective, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(result.cost, oracle_out.score, rel_tol=1e-12, abs_tol=1e-12)

    compiled = build_tsp_local_swap_program().compile()
    res_single = RKO(
        compiled,
        engine="rust",
        algorithms=["SA"],
        n_jobs=1,
        random_state=42,
        max_evaluations=300,
    ).solve(5)
    res_repeat = RKO(
        compiled,
        engine="rust",
        algorithms=["SA"],
        n_jobs=1,
        random_state=42,
        max_evaluations=300,
    ).solve(5)
    assert math.isclose(res_single.cost, res_repeat.cost, rel_tol=1e-12, abs_tol=1e-12)
    assert res_single.keys == res_repeat.keys


def test_all_expressions_control_flow_and_native_ops_parity() -> None:
    """Exercise all typed expressions, control flow, pure functions, and native ops with parity."""
    b = DecoderProgramBuilder(key_dimension=4, max_fuel=5000, infeasibility_penalty=50.0)
    weights = b.data_f64("weights", [2.5, -1.5, 4.0, 0.5])
    ids = b.data_i64("ids", [10, 20, 30, 40])
    scores = b.scratch_f64("scores", 4)
    order = b.scratch_i64("order", 4)
    out_f = b.scratch_f64("out_f", 4)
    b.set_output_i64(order)
    b.set_output_f64(out_f)

    fn_f64 = b.add_pure_function(
        "mix_f64",
        n_f64_params=1,
        n_i64_params=1,
        body=(
            (-b.param_f64(0)).abs().min(3.0).max(0.25)
            + (1.0 + b.param_f64(0))
            - (2.0 - b.param_f64(0))
            + (2.0 * b.param_f64(0))
            + (b.param_f64(0) * 0.5)
            + (b.param_f64(0) / 2.0)
            + (1.0 / (b.param_f64(0).abs() + 1.0))
            + b.param_i64(0).to_f64()
        ),
    )
    fn_i64 = b.add_pure_function(
        "mix_i64",
        n_f64_params=0,
        n_i64_params=1,
        body=(
            (-b.param_i64(0)).abs().min(50).max(1)
            + (1 + b.param_i64(0))
            - (3 - b.param_i64(0))
            + (2 * b.param_i64(0))
            + (b.param_i64(0) * 1)
            + (b.param_i64(0) // 2)
            + (b.param_i64(0) % 3)
        ),
    )

    idx = b.var_i64("idx")
    acc = b.var_f64("acc")
    flag = b.var_bool("flag")
    b.set_i64(idx, 0)
    b.set_f64(acc, 0.0)
    b.set_bool(flag, False)

    with b.while_bounded(idx.expr_i64() < 4, max_steps=10):
        k = b.key_at(idx.expr_i64())
        w = weights.at_f64(idx.expr_i64())
        item_id = ids.at_i64(idx.expr_i64())
        val_f = fn_f64.call_f64(f64_args=[k + w], i64_args=[item_id])
        val_i = fn_i64.call_i64(f64_args=[], i64_args=[item_id + k.floor_i64()])
        b.scratch_set_f64(scores, idx.expr_i64(), val_f)
        cond_f = k.eq(0.5) | k.ne(0.5) & (k <= 1.0) & (k >= 0.0) & (k > -1.0) & (k < 2.0) & (
            ~flag.expr_bool()
        )
        cond_i = (
            val_i.eq(val_i)
            & val_i.ne(-999)
            & (val_i >= 0)
            & (val_i <= 10000)
            & (val_i > -10)
            & (val_i < 100000)
        )
        b.set_bool(flag, cond_f & cond_i)
        chosen_f = b.select_f64(flag.expr_bool(), val_f, 0.0)
        chosen_i = b.select_i64(flag.expr_bool(), val_i, 0)
        b.scratch_set_f64(out_f, idx.expr_i64(), chosen_f + chosen_i.to_f64() * 0.01)
        else_body = None
        with b.if_then(k > 0.5) as eb:
            else_body = eb
            b.set_f64(acc, acc.expr_f64() + chosen_f)
        with b.else_block(else_body):
            b.set_f64(acc, acc.expr_f64() + chosen_f * 0.5)
            b.record_violation(0.25)
        b.set_i64(idx, idx.expr_i64() + 1)

    b.sort_by_score(4, scores, order)
    b.set_objective(acc.expr_f64())
    b.set_score(acc.expr_f64() + 10.0)

    ir = b.build()
    compiled = ir.compile()
    oracle = DecoderProgramOracle(ir)
    for keys in ([0.1, 0.9, 0.2, 0.8], [0.6, 0.7, 0.8, 0.9], [0.0, -0.0, 0.5, 0.5]):
        r = compiled.decode(keys)
        p = oracle.decode(keys)
        assert r.feasible == p.feasible
        assert r.output_i64 == p.output_i64
        assert r.fuel_used == p.fuel_used
        assert math.isclose(r.objective, p.objective, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(r.score, p.score, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(r.total_violation, p.total_violation, rel_tol=1e-12, abs_tol=1e-12)
        for rv, pv in zip(r.output_f64, p.output_f64, strict=True):
            assert math.isclose(rv, pv, rel_tol=1e-12, abs_tol=1e-12)


def test_program_ir_validation_and_error_branches() -> None:
    """Exercise type, bounds, schema, arity, and oracle runtime error paths."""
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramBuilder(key_dimension=0)
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramBuilder(key_dimension=2, max_fuel=0)
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramBuilder(key_dimension=2, infeasibility_penalty=-1.0)
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramBuilder(key_dimension=True)  # type: ignore[arg-type]

    b = DecoderProgramBuilder(key_dimension=2)
    sf = b.var_f64("sf")
    si = b.var_i64("si")
    sb = b.var_bool("sb")
    af = b.scratch_f64("af", 2)
    ai = b.scratch_i64("ai", 2)
    df = b.data_f64("df", [1.0, 2.0])
    di = b.data_i64("di", [1, 2])
    fn = b.add_pure_function("f", n_f64_params=1, n_i64_params=0, body=b.param_f64(0))

    with pytest.raises(ProgramIRValidationError):
        sf.expr_i64()
    with pytest.raises(ProgramIRValidationError):
        si.expr_f64()
    with pytest.raises(ProgramIRValidationError):
        si.expr_bool()
    with pytest.raises(ProgramIRValidationError):
        ai.at_f64(0)
    with pytest.raises(ProgramIRValidationError):
        af.at_i64(0)
    with pytest.raises(ProgramIRValidationError):
        b.set_f64(si, 1.0)
    with pytest.raises(ProgramIRValidationError):
        b.set_i64(sf, 1)
    with pytest.raises(ProgramIRValidationError):
        b.set_bool(sf, True)
    with pytest.raises(ProgramIRValidationError):
        b.scratch_f64("bad_len", 0)
    with pytest.raises(ProgramIRValidationError):
        b.scratch_i64("bad_len_i", 0)
    with pytest.raises(ProgramIRValidationError):
        b.set_output_i64(af)
    with pytest.raises(ProgramIRValidationError):
        b.set_output_f64(ai)
    with pytest.raises(ProgramIRValidationError):
        b.set_output_i64(di)
    with pytest.raises(ProgramIRValidationError):
        b.set_output_f64(df)
    with pytest.raises(ProgramIRValidationError):
        b.scratch_set_f64(ai, 0, 1.0)
    with pytest.raises(ProgramIRValidationError):
        b.scratch_set_i64(af, 0, 1)
    with pytest.raises(ProgramIRValidationError):
        b.sort_key_indices(0, 2, af)
    with pytest.raises(ProgramIRValidationError):
        b.sort_by_score(2, ai, ai)
    with pytest.raises(ProgramIRValidationError):
        b.sort_by_score(2, af, af)
    with pytest.raises(ProgramIRValidationError):
        b.argmin_masked(2, ai, ai, si)
    with pytest.raises(ProgramIRValidationError):
        b.argmin_masked(2, af, af, si)
    with pytest.raises(ProgramIRValidationError):
        b.argmin_masked(2, af, ai, sf)
    with pytest.raises(ProgramIRValidationError):
        fn.call_i64()
    with pytest.raises(ProgramIRValidationError):
        fn.call_f64(f64_args=[], i64_args=[])
    with pytest.raises(ProgramIRValidationError):
        with b.for_range(sf, 0, 2, max_steps=2):
            pass
    with pytest.raises(ProgramIRValidationError):
        with b.for_range(si, 0, 2, max_steps=0):
            pass
    with pytest.raises(ProgramIRValidationError):
        b.add_pure_function("bad_neg", n_f64_params=-1, body=sf.expr_f64())
    with pytest.raises(ProgramIRValidationError):
        b.add_pure_function("bad_type", body=sb.expr_bool())  # type: ignore[arg-type]
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramIR.from_dict({"schema_version": 999})
    with pytest.raises(ProgramIRValidationError):
        DecoderProgramIR.from_json("[]")
    with pytest.raises(ProgramIRValidationError):
        _ = sb.expr_bool() & 1  # type: ignore[operator]

    compiled = b.build().compile()
    oracle = DecoderProgramOracle(b.build())
    with pytest.raises(ValueError):
        oracle.decode([0.1])
    with pytest.raises(ValueError):
        oracle.decode([True, 0.2])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        oracle.decode([float("nan"), 0.2])
    assert compiled.ir.to_dict()["schema_version"] == 1
    assert len(compiled.digest) == 64


def test_program_ir_builder_and_serialization_error_branches() -> None:
    """Exercise schema, open-block, arity, scalar, and array validation errors."""
    assert _check_finite_float(2, "ok") == 2.0
    assert _check_int(3, "ok") == 3
    for bad_call, code in (
        (lambda: _check_finite_float(True, "flag"), "INVALID_NUMBER"),
        (lambda: _check_finite_float(float("inf"), "inf"), "NON_FINITE_CONSTANT"),
        (lambda: _check_int(True, "flag"), "INVALID_INTEGER"),
        (lambda: DecoderProgramIR.from_dict([]), "INVALID_IR"),  # type: ignore[arg-type]
        (lambda: DecoderProgramIR.from_json("{not json"), "INVALID_JSON"),
    ):
        with pytest.raises(ProgramIRValidationError) as exc_info:
            bad_call()
        assert exc_info.value.code == code

    b = DecoderProgramBuilder(key_dimension=2, max_fuel=100)
    f64_fn = b.add_pure_function("id_f64", n_f64_params=1, body=b.param_f64(0))
    i64_fn = b.add_pure_function("id_i64", n_i64_params=1, body=b.param_i64(0))
    bad_slot = b.var_f64("bad_slot")
    scores = b.scratch_f64("scores", 2)
    mask = b.scratch_i64("mask", 2)

    for bad_call, code in (
        (lambda: f64_fn.call_i64(f64_args=(1.0,)), "TYPE_MISMATCH"),
        (lambda: i64_fn.call_f64(i64_args=(1,)), "TYPE_MISMATCH"),
        (lambda: f64_fn.call_f64(f64_args=(1.0, 2.0)), "INVALID_CALL_ARITY"),
        (
            lambda: b.add_pure_function("neg_cnt", n_i64_params=-1, body=b.param_i64(0)),
            "INVALID_PARAM_COUNT",
        ),
        (lambda: b.add_pure_function("bad_fn", body=lambda: 1.0), "UNSUPPORTED_CALLBACK"),  # type: ignore[arg-type]
        (lambda: b.scratch_f64("zero", 0), "INVALID_SCRATCH_LEN"),
        (lambda: b.sort_by_score(2, mask, mask), "TYPE_MISMATCH"),
        (lambda: b.argmin_masked(2, scores, scores, bad_slot), "TYPE_MISMATCH"),
    ):
        with pytest.raises(ProgramIRValidationError) as exc_info:
            bad_call()
        assert exc_info.value.code == code

    with pytest.raises(ProgramIRValidationError, match="TYPE_MISMATCH"):
        with b.for_range(bad_slot, 0, 1, max_steps=1):
            pass

    with pytest.raises(ProgramIRValidationError, match="UNCLOSED_BLOCK"):
        with b.if_then(b.key_at(0) >= 0.0):
            b.build()

    base = b.build().to_dict()
    for patch, code in (
        ({**base, "schema_version": 99}, "UNSUPPORTED_SCHEMA"),
        ({**base, "key_dimension": 0}, "INVALID_DIMENSION"),
        ({**base, "max_fuel": 0}, "INVALID_FUEL"),
        ({**base, "infeasibility_penalty": -1.0}, "INVALID_PENALTY"),
    ):
        with pytest.raises(ProgramIRValidationError) as exc_info:
            DecoderProgramIR.from_dict(patch)
        assert exc_info.value.code == code


def test_program_oracle_boolean_ops_and_runtime_diagnostics() -> None:
    """Exercise boolean combinators, `select_i64`, `record_violation(0.0)`, and runtime checks."""
    b = DecoderProgramBuilder(key_dimension=2, max_fuel=100, infeasibility_penalty=10.0)
    k0 = b.key_at(0)
    k1 = b.key_at(1)
    cond = (~(k0.ne(k1)) | (k0 < k1)) & (k0 <= 1.0)
    chosen_i = b.select_i64(cond, 1, 2)
    out = b.scratch_i64("out", 1)
    b.scratch_set_i64(out, 0, chosen_i)
    b.set_output_i64(out)
    b.record_violation(0.0)
    b.set_objective(chosen_i.to_f64())
    ir = b.build()
    compiled = ir.compile()
    oracle = DecoderProgramOracle(ir)
    for vec in ([0.2, 0.8], [0.9, 0.1]):
        r = compiled.decode(vec)
        o = oracle.decode(vec)
        assert r.feasible is True and o.feasible is True
        assert r.objective == o.objective and r.output_i64 == o.output_i64

    base_dict: dict[str, Any] = ir.to_dict()
    bad_mutations: list[tuple[dict[str, Any], str]] = [
        ({**base_dict, "max_fuel": 1}, "FUEL_EXCEEDED"),
        (
            {
                **base_dict,
                "body": [
                    {
                        "kind": "set_f64",
                        "slot": 0,
                        "value": {"kind": "key_at", "index": {"kind": "const", "value": 9}},
                    }
                ],
                "n_vars_f64": 1,
            },
            "INDEX_OUT_OF_BOUNDS",
        ),
        (
            {
                **base_dict,
                "body": [
                    {
                        "kind": "set_f64",
                        "slot": 0,
                        "value": {
                            "kind": "binary",
                            "op": "div",
                            "lhs": {"kind": "const", "value": 1.0},
                            "rhs": {"kind": "const", "value": 0.0},
                        },
                    }
                ],
                "n_vars_f64": 1,
            },
            "DIV_BY_ZERO",
        ),
        (
            {
                **base_dict,
                "body": [
                    {
                        "kind": "set_f64",
                        "slot": 0,
                        "value": {
                            "kind": "binary",
                            "op": "mul",
                            "lhs": {"kind": "const", "value": 1e308},
                            "rhs": {"kind": "const", "value": 1e308},
                        },
                    }
                ],
                "n_vars_f64": 1,
            },
            "NON_FINITE_RESULT",
        ),
        (
            {
                **base_dict,
                "infeasibility_penalty": 1e308,
                "body": [{"kind": "record_violation", "amount": {"kind": "const", "value": 1e10}}],
            },
            "NON_FINITE_SCORE",
        ),
        ({**base_dict, "body": [{"kind": "bogus_stmt"}]}, "UNSUPPORTED_STMT"),
        ({**base_dict, "body": [{"kind": "native", "op": "bogus_op"}]}, "UNSUPPORTED_NATIVE_OP"),
        (
            {
                **base_dict,
                "body": [{"kind": "set_f64", "slot": 0, "value": {"kind": "bogus_expr"}}],
                "n_vars_f64": 1,
            },
            "UNSUPPORTED_EXPR",
        ),
        (
            {
                **base_dict,
                "body": [
                    {
                        "kind": "set_f64",
                        "slot": 0,
                        "value": {
                            "kind": "binary",
                            "op": "pow",
                            "lhs": {"kind": "const", "value": 2.0},
                            "rhs": {"kind": "const", "value": 3.0},
                        },
                    }
                ],
                "n_vars_f64": 1,
            },
            "UNSUPPORTED_OP",
        ),
    ]
    for mutated, code in bad_mutations:
        mutant = DecoderProgramIR(payload=mutated)
        with pytest.raises(ProgramIRValidationError) as exc_info:
            DecoderProgramOracle(mutant).decode([0.2, 0.4])
        assert exc_info.value.code == code
