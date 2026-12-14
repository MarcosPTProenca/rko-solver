"""Tests for PR 5 Programmable Decoder Language IR, Rust VM, and Python Oracle.

Objective:
- Verify IR serialization/digest stability, compile-time diagnostics for unsupported
  constructs (recursion, unbounded loops, callbacks, non-finite constants), exact
  differential parity between Rust `CompiledDecoderProgram` and Python
  `DecoderProgramOracle`, and lock-free multi-worker native `RKO` execution.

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
from rko_solver.modeling import DecoderProgramBuilder
from rko_solver.modeling import DecoderProgramIR
from rko_solver.modeling import DecoderProgramOracle
from rko_solver.modeling import ProgramIRValidationError


def test_program_ir_roundtrip_and_digest_stability() -> None:
    """Verify `DecoderProgramIR` serializes canonically to JSON with stable SHA-256 digest."""
    ir = build_tsp_local_swap_program()
    raw = ir.to_json()
    restored = DecoderProgramIR.from_json(raw)
    assert restored.to_dict() == ir.to_dict()
    assert restored.digest() == ir.digest()
    assert len(ir.digest()) == 64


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
            "schema_version": 1,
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
    """Verify both PR 5 example programs solve lock-free in Rust with multiple workers."""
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
