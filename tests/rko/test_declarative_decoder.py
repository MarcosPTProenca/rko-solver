"""End-to-end, differential, concurrency, and validation tests for declarative decoders.

Objective:
- Verify the Slice 1 vertical slice from Python `Decoder` / `DecoderData` through typed
  `DecoderIR` and PyO3 `CompiledDecoderProblem` to real `RKO(..., engine='rust')` solves.

Technical approach:
- Exercise builder ergonomics, data/IR domain rejection, PyO3 boundary guards, exact parity
  against the Slice 0 `ReferenceAssignmentFixture` oracle, thread-safe concurrent evaluation,
  real single- and multi-worker RKO solves, and the runnable CLI example.

Flow (pseudocode):
1. Verify lazy `_native` loading and rejection of invalid arrays, IR nodes, and handles.
2. Check pinned cases, `-0.0` ties, non-zero key offsets, and 100 random keys vs oracle.
3. Verify concurrent `ThreadPoolExecutor` evaluations and multi-worker `RKO` portfolios.
4. Run `examples/declarative_decoder.py` and document-noise allowlist checks.

Important criteria:
- Tests execute real Rust searches through `CompiledDecoderProblem` without Python callbacks.
- Unsupported operations and `engine='python'` fail explicitly with `ValueError`.

Inputs/Outputs:
- Input: Canonical Slice 0 fixture, synthetic multi-demand cases, and malformed IR inputs.
- Output: Assertions across Python, PyO3, and Rust execution contracts.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
import subprocess
import sys
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION as ORACLE_FIXED
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT as ORACLE_PER
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from rko_solver import RKO
from rko_solver import CompiledProgram
from rko_solver import DecodedAssignment
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import DecoderIR
from rko_solver.declarative import COST_FIXED_ACTIVATION
from rko_solver.declarative import COST_PER_ASSIGNMENT
from rko_solver.declarative import IR_SCHEMA_VERSION
from rko_solver.declarative import UNASSIGNED
from rko_solver.declarative import AssignFirstFeasibleOp
from rko_solver.declarative import KeySliceSpec
from rko_solver.declarative import ReduceCostOp
from rko_solver.declarative import SortEntitiesOp
from tools import document_noise_gate
from types import SimpleNamespace

native = pytest.importorskip("rko_solver._native")
ROOT = Path(__file__).resolve().parents[2]


def _canonical_data() -> DecoderData:
    """Build `DecoderData` matching the canonical 3-entity, 2-resource Slice 0 fixture.

    Returns:
        DecoderData: Immutable canonical assignment fixture buffers.
    """
    fixture = ReferenceAssignmentFixture.canonical()
    return DecoderData.from_arrays(
        demands=fixture.demands,
        capacities=fixture.capacities,
        eligibility_offsets=fixture.eligibility_offsets,
        eligibility_ids=fixture.eligibility_targets,
        costs=fixture.resource_costs,
    )


def _canonical_decoder(
    *,
    cost_mode: str = COST_PER_ASSIGNMENT,
    infeasibility_penalty: float = 1000.0,
    key_layout: dict[str, int] | None = None,
) -> Decoder:
    """Build the canonical Slice 1 declarative decoder pipeline.

    Args:
        cost_mode (str): Cost accumulation mode (`per_assignment` or `fixed_activation`).
        infeasibility_penalty (float): Penalty per unassigned entity.
        key_layout (dict[str, int] | None): Optional custom chromosome layout containing `priority`.

    Returns:
        Decoder: Minimized declarative decoder ready for IR validation or compilation.
    """
    decoder = Decoder.define(key_layout=key_layout or {"priority": 3})
    order = decoder.sort("entities", by=decoder.keys("priority"))
    assignments = decoder.assign(
        order,
        candidates="eligibility",
        policy="first_feasible",
        capacity="capacities",
        demand="demands",
    )
    decoder.minimize(
        decoder.assignment_cost(
            assignments,
            "costs",
            mode=cost_mode,
            infeasibility_penalty=infeasibility_penalty,
        )
    )
    return decoder


def test_declarative_imports_stay_lazy_until_compile() -> None:
    """Importing top-level `rko_solver.declarative` exports does not load `_native`."""
    code = (
        "import sys; "
        "from rko_solver import CompiledProgram, DecodedAssignment, Decoder; "
        "from rko_solver import DecoderData, DecoderIR; "
        "assert 'rko_solver._native' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_data_validation_rejects_malformed_and_mutable_inputs() -> None:
    """`DecoderData.from_arrays` freezes arrays and rejects booleans, floats, and bad CSR."""
    demands_src = [1, 1, 1]
    data = DecoderData.from_arrays(
        demands=demands_src,
        capacities=[2, 1],
        eligibility_offsets=[0, 2, 3, 4],
        eligibility_ids=[1, 0, 1, 0],
        costs=[10.0, 25.0],
    )
    demands_src[0] = 99
    assert data.demands.tolist() == [1, 1, 1]
    assert not data.demands.flags.writeable
    assert not data.costs.flags.writeable
    assert data.digest() == ReferenceAssignmentFixture.canonical().digest()

    bad_cases = [
        {"demands": [True, 1, 1]},
        {"demands": [1.5, 1, 1]},
        {"demands": [-1, 1, 1]},
        {"demands": []},
        {"capacities": np.array([[2, 1]])},
        {"costs": [10.0, float("nan")]},
        {"costs": [10.0, -1.0]},
        {"costs": [10.0]},
        {"eligibility_offsets": [1, 2, 3, 4]},
        {"eligibility_offsets": [0, 3, 2, 4]},
        {"eligibility_offsets": [0, 2, 3, 5]},
        {"eligibility_ids": [1, 2, 1, 0]},
    ]
    base = {
        "demands": [1, 1, 1],
        "capacities": [2, 1],
        "eligibility_offsets": [0, 2, 3, 4],
        "eligibility_ids": [1, 0, 1, 0],
        "costs": [10.0, 25.0],
    }
    for overrides in bad_cases:
        with pytest.raises(ValueError):
            DecoderData.from_arrays(**{**base, **overrides})


def test_builder_validation_rejects_unsupported_and_foreign_handles() -> None:
    """Builder and IR reject unsupported targets, policies, cross-handles, and bad states."""
    data = _canonical_data()
    with pytest.raises(ValueError, match="key_layout"):
        Decoder.define(key_layout={})
    with pytest.raises(ValueError, match="positive integer"):
        Decoder.define(key_layout={"priority": True})
    with pytest.raises(ValueError, match="Unsupported entity set"):
        Decoder.define(key_layout={"priority": 3}, entity_sets={"groups": 2})

    incomplete = Decoder.define(key_layout={"priority": 3})
    order = incomplete.sort("entities", by=incomplete.keys("priority"))
    assignments = incomplete.assign(order)
    with pytest.raises(ValueError, match="minimize"):
        incomplete.build_ir(data)

    other = Decoder.define(key_layout={"priority": 3})
    with pytest.raises(ValueError, match="KeySliceRef"):
        incomplete.sort("entities", by=other.keys("priority"))
    with pytest.raises(ValueError, match="OrderRef"):
        other.assign(order)
    with pytest.raises(ValueError, match="AssignmentRef"):
        other.assignment_cost(assignments)
    with pytest.raises(ValueError, match="Unsupported assignment policy"):
        incomplete.assign(order, policy="best_fit")
    with pytest.raises(ValueError, match="Unknown candidates"):
        incomplete.assign(order, candidates="dense_matrix")
    with pytest.raises(ValueError, match="Unsupported cost mode"):
        incomplete.assignment_cost(assignments, mode="quadratic")
    with pytest.raises(ValueError, match="infeasibility_penalty"):
        incomplete.assignment_cost(assignments, infeasibility_penalty=float("inf"))

    cost_ref = incomplete.assignment_cost(assignments)
    incomplete.minimize(cost_ref)
    with pytest.raises(ValueError, match="finalized"):
        incomplete.minimize(cost_ref)
    with pytest.raises(ValueError, match="Unsupported compile target"):
        incomplete.compile(data, target="python")


def test_ir_and_pyo3_boundary_reject_invalid_schemas_and_plans() -> None:
    """`DecoderIR` and `_native.CompiledDecoderProblem` validate version, DAG, and slots."""
    data = _canonical_data()
    ir = _canonical_decoder().build_ir(data)
    assert ir.schema_version == IR_SCHEMA_VERSION
    assert ir.to_dict()["result"] == ir.result_id

    bad_schema_ir = DecoderIR(
        schema_version=99,
        instance_digest=ir.instance_digest,
        entity_sets=ir.entity_sets,
        key_slices=ir.key_slices,
        operations=ir.operations,
        result_id=ir.result_id,
        key_dimension=ir.key_dimension,
    )
    with pytest.raises(ValueError, match="schema_version"):
        bad_schema_ir.validate(data)

    wrong_slice_ir = DecoderIR(
        schema_version=IR_SCHEMA_VERSION,
        instance_digest=ir.instance_digest,
        entity_sets=ir.entity_sets,
        key_slices=(KeySliceSpec("priority", 0, 2), KeySliceSpec("extra", 2, 1)),
        operations=ir.operations,
        result_id=ir.result_id,
        key_dimension=3,
    )
    with pytest.raises(ValueError, match="must equal entity count"):
        wrong_slice_ir.validate(data)

    bad_dag_ir = DecoderIR(
        schema_version=IR_SCHEMA_VERSION,
        instance_digest=ir.instance_digest,
        entity_sets=ir.entity_sets,
        key_slices=ir.key_slices,
        operations=(
            SortEntitiesOp("op_0", "entities", "priority"),
            ReduceCostOp("op_1", "op_0", "costs", COST_PER_ASSIGNMENT, 1000.0),
        ),
        result_id="op_1",
        key_dimension=3,
    )
    with pytest.raises(ValueError, match="active assignments"):
        bad_dag_ir.validate(data)

    plan = ir.to_native_plan(data)
    bad_plan = {**plan, "schema_version": 99}
    with pytest.raises(ValueError, match="schema version"):
        native.CompiledDecoderProblem(bad_plan)
    unknown_op_plan = {
        **plan,
        "operations": [{"op": "unknown_op", "output": 0}],
    }
    with pytest.raises(ValueError, match="unsupported decoder operation"):
        native.CompiledDecoderProblem(unknown_op_plan)
    bool_plan = {
        **plan,
        "data": {**plan["data"], "demands": [True, 1, 1]},
    }
    with pytest.raises(ValueError, match="boolean"):
        native.CompiledDecoderProblem(bool_plan)


@pytest.mark.parametrize(
    ("cost_mode", "oracle_mode"),
    [
        (COST_PER_ASSIGNMENT, ORACLE_PER),
        (COST_FIXED_ACTIVATION, ORACLE_FIXED),
    ],
)
def test_differential_parity_pinned_and_random_vectors(cost_mode: str, oracle_mode: str) -> None:
    """Rust `CompiledProgram` matches the independent Slice 0 oracle on all pinned/random keys."""
    oracle = ReferenceAssignmentFixture.canonical()
    data = _canonical_data()
    program = _canonical_decoder(cost_mode=cost_mode).compile(data, target="rust")
    assert isinstance(program, CompiledProgram)
    assert program.target == "rust"
    assert program.schema_version == 1
    assert program.instance_digest == oracle.digest()
    assert program.to_dict()["target"] == "rust"
    assert isinstance(program.native(), native.CompiledDecoderProblem)

    rng = np.random.default_rng(123)
    test_vectors = (
        [list(case.keys) for case in oracle.reference_cases()]
        + [[-0.0, 0.0, -0.0], [0.5, -0.0, 0.0]]
        + [rng.random(3).tolist() for _ in range(100)]
    )
    for vec in test_vectors:
        expected = oracle.evaluate(vec, cost_mode=oracle_mode)
        decoded = program.decode(vec)
        assert isinstance(decoded, DecodedAssignment)
        assert decoded.order == expected.order
        assert decoded.assignments == expected.assignments
        assert decoded.remaining_capacity == expected.remaining_capacity
        assert decoded.unassigned_count == expected.unassigned_count
        assert decoded.feasible == expected.feasible
        assert decoded.objective == expected.objective
        assert decoded.score == expected.score
        assert decoded.cost_mode == cost_mode
        assert program.evaluate(vec) == expected.score


def test_nonzero_key_offset_empty_csr_and_multidemand_assignment() -> None:
    """Non-zero key slices, empty CSR candidate rows, and multi-unit demands behave cleanly."""
    data = DecoderData.from_arrays(
        demands=[2, 2, 1],
        capacities=[3, 2],
        eligibility_offsets=[0, 2, 2, 3],
        eligibility_ids=[0, 1, 1],
        costs=[10.0, 25.0],
    )
    decoder = _canonical_decoder(
        cost_mode=COST_PER_ASSIGNMENT,
        infeasibility_penalty=500.0,
        key_layout={"unused": 2, "priority": 3},
    )
    program = decoder.compile(data, target="rust")
    assert program.dimension == 5
    decoded = program.decode([0.99, 0.01, 0.1, 0.2, 0.3])
    assert decoded.order == (0, 1, 2)
    assert decoded.assignments == (0, UNASSIGNED, 1)
    assert decoded.remaining_capacity == (1, 1)
    assert decoded.unassigned_count == 1
    assert decoded.feasible is False
    assert decoded.objective == 35.0
    assert decoded.score == 535.0

    with pytest.raises(ValueError):
        program.evaluate([0.1, 0.2])
    with pytest.raises(ValueError):
        program.evaluate([0.1, 0.2, 0.3, 0.4, float("nan")])
    with pytest.raises(ValueError):
        program.decode([True, 0.2, 0.3, 0.4, 0.5])


def test_repeated_and_concurrent_evaluations_are_deterministic() -> None:
    """Repeated and multi-threaded `evaluate`/`decode` calls are lock-free and identical."""
    oracle = ReferenceAssignmentFixture.canonical()
    data = _canonical_data()
    program = _canonical_decoder(cost_mode=COST_FIXED_ACTIVATION).compile(data, target="rust")
    rng = np.random.default_rng(7)
    vectors = [np.ascontiguousarray(rng.random(3), dtype=np.float64) for _ in range(120)]
    expected = [oracle.evaluate(vec, cost_mode=ORACLE_FIXED) for vec in vectors]

    for _ in range(4):
        for vec, ref in zip(vectors, expected, strict=True):
            assert program.evaluate(vec) == ref.score

    def check_one(index: int) -> tuple[int, DecodedAssignment]:
        return index, program.decode(vectors[index])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check_one, range(len(vectors))))
    for index, actual in results:
        ref = expected[index]
        assert actual.order == ref.order
        assert actual.assignments == ref.assignments
        assert actual.score == ref.score


def test_end_to_end_rko_solve_single_and_multi_worker_with_rust() -> None:
    """Real single- and multi-worker Rust `RKO` solves execute `CompiledDecoderProblem`."""
    oracle = ReferenceAssignmentFixture.canonical()
    data = _canonical_data()
    program = _canonical_decoder(cost_mode=COST_PER_ASSIGNMENT).compile(data, target="rust")

    with pytest.raises(ValueError, match="compiled engines"):
        RKO(program).solve(0.1)
    with pytest.raises(ValueError, match="compiled engines"):
        RKO(program, engine="python").solve(0.1)

    ils_result = RKO(
        program,
        engine="rust",
        algorithms=["ILS"],
        random_state=42,
        max_evaluations=500,
    ).solve(10)
    assert ils_result.engine == "rust"
    assert ils_result.execution is None
    assert len(ils_result.searches) == 1
    assert ils_result.searches[0].algorithm == "ILS"
    assert ils_result.searches[0].n_evaluations == 500
    assert ils_result.cost == pytest.approx(oracle.score(ils_result.keys, cost_mode=ORACLE_PER))
    decoded = program.decode(ils_result.keys)
    oracle_outcome = oracle.evaluate(ils_result.keys, cost_mode=ORACLE_PER)
    assert decoded.assignments == oracle_outcome.assignments
    assert decoded.feasible is True
    assert ils_result.cost == 45.0

    default_result = RKO(program, engine="rust", random_state=42).solve(0.1)
    assert default_result.engine == "rust"
    assert len(default_result.searches) >= 1
    assert all(report.n_evaluations > 0 for report in default_result.searches)
    assert default_result.cost == pytest.approx(
        oracle.score(default_result.keys, cost_mode=ORACLE_PER)
    )

    parallel_result = RKO(
        program,
        engine="rust",
        algorithms=["ILS", "SA", "BRKGA"],
        n_jobs=3,
        max_evaluations=200,
        random_state=42,
    ).solve(5.0)
    assert parallel_result.engine == "rust"
    assert parallel_result.n_workers == 3
    assert [report.algorithm for report in parallel_result.searches] == ["ILS", "SA", "BRKGA"]
    assert all(report.n_evaluations == 200 for report in parallel_result.searches)
    assert parallel_result.cost == pytest.approx(
        oracle.score(parallel_result.keys, cost_mode=ORACLE_PER)
    )


def test_example_script_and_document_noise_allowlist() -> None:
    """Example CLI executes natively and `docs/declarative-decoder.md` is allowlisted."""
    completed = subprocess.run(
        [
            sys.executable,
            "examples/declarative_decoder.py",
            "--max-evaluations",
            "150",
            "--time-limit",
            "2.0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["engine"] == "rust"
    assert payload["target"] == "rust"
    assert payload["evaluations"] == 150
    assert payload["decoded"]["feasible"] is True
    assert payload["cost"] == 45.0

    listing = "docs/declarative-decoder.md\ndocs/declarative-unknown.md"
    assert document_noise_gate._noise_paths(listing) == ["docs/declarative-unknown.md"]


def test_data_validation_covers_numpy_and_direct_validate_guards() -> None:
    """NumPy dtypes, non-iterables, and direct `DecoderData.validate()` guards fail cleanly."""
    ndarray_data = DecoderData.from_arrays(
        demands=np.array([1, 1, 1], dtype=np.int32),
        capacities=np.array([2, 1], dtype=np.int64),
        eligibility_offsets=np.array([0, 2, 3, 4], dtype=np.uint32),
        eligibility_ids=np.array([1, 0, 1, 0], dtype=np.uint32),
        costs=np.array([10, 25], dtype=np.int64),
    )
    assert ndarray_data.digest() == ReferenceAssignmentFixture.canonical().digest()

    bad_from_arrays: list[dict[str, object]] = [
        {"demands": "111"},
        {"demands": True},
        {"demands": 123},
        {"demands": np.array([True, False, True])},
        {"demands": np.array([1.0, 1.0, 1.0])},
        {"costs": np.array(["10.0", "25.0"])},
        {"costs": [True, 25.0]},
        {"costs": 123},
    ]
    valid_args: dict[str, object] = {
        "demands": [1, 1, 1],
        "capacities": [2, 1],
        "eligibility_offsets": [0, 2, 3, 4],
        "eligibility_ids": [1, 0, 1, 0],
        "costs": [10.0, 25.0],
    }
    for overrides in bad_from_arrays:
        with pytest.raises(ValueError):
            DecoderData.from_arrays(**{**valid_args, **overrides})

    manual = DecoderData(
        demands=np.array([1, 1, 1], dtype=np.int64),
        capacities=np.array([2, 1], dtype=np.int64),
        eligibility_offsets=np.array([0, 2, 3, 4], dtype=np.uint32),
        eligibility_ids=np.array([1, 0, 1, 0], dtype=np.uint32),
        costs=np.array([10.0, 25.0], dtype=np.float64),
    )
    assert manual.demands.flags.writeable
    manual.validate()
    assert not manual.demands.flags.writeable

    direct_invalid = [
        DecoderData(
            demands=np.array([], dtype=np.int64),
            capacities=manual.capacities,
            eligibility_offsets=manual.eligibility_offsets,
            eligibility_ids=manual.eligibility_ids,
            costs=manual.costs,
        ),
        DecoderData(
            demands=manual.demands,
            capacities=manual.capacities,
            eligibility_offsets=np.array([0, 2], dtype=np.uint32),
            eligibility_ids=manual.eligibility_ids,
            costs=manual.costs,
        ),
        DecoderData(
            demands=np.array([-1, 1, 1], dtype=np.int64),
            capacities=manual.capacities,
            eligibility_offsets=manual.eligibility_offsets,
            eligibility_ids=manual.eligibility_ids,
            costs=manual.costs,
        ),
        DecoderData(
            demands=manual.demands,
            capacities=np.array([2, -1], dtype=np.int64),
            eligibility_offsets=manual.eligibility_offsets,
            eligibility_ids=manual.eligibility_ids,
            costs=manual.costs,
        ),
        DecoderData(
            demands=manual.demands,
            capacities=manual.capacities,
            eligibility_offsets=manual.eligibility_offsets,
            eligibility_ids=manual.eligibility_ids,
            costs=np.array([10.0, -5.0], dtype=np.float64),
        ),
        DecoderData(
            demands=manual.demands,
            capacities=manual.capacities,
            eligibility_offsets=manual.eligibility_offsets,
            eligibility_ids=np.array([1, 0, 5, 0], dtype=np.uint32),
            costs=manual.costs,
        ),
    ]
    for bad_data in direct_invalid:
        with pytest.raises(ValueError):
            bad_data.validate()


def test_ir_builder_and_program_validation_edge_cases() -> None:
    """Cover remaining builder, IR validation, `CompiledProgram`, and `engine='auto'` guards."""
    data = _canonical_data()
    for bad_layout in ({"": 3}, {"priority": 0}):
        with pytest.raises(ValueError):
            Decoder.define(key_layout=bad_layout)
    for bad_sets in ({}, {"resources": 2}, {"entities": True}):
        with pytest.raises(ValueError):
            Decoder.define(key_layout={"priority": 3}, entity_sets=bad_sets)

    explicit = Decoder.define(
        key_layout={"priority": 3},
        entity_sets={"entities": 3, "resources": 2},
    )
    with pytest.raises(ValueError, match="Unknown key slice"):
        explicit.keys("missing")
    with pytest.raises(ValueError, match="Unsupported entity_set"):
        explicit.sort("resources", by=explicit.keys("priority"))
    order = explicit.sort("entities", by=explicit.keys("priority"))
    with pytest.raises(ValueError, match="demand='demands'"):
        explicit.assign(order, demand="bad")
    cap_dec = Decoder.define(key_layout={"priority": 3})
    cap_order = cap_dec.sort("entities", by=cap_dec.keys("priority"))
    cap_dec.minimize(cap_dec.assignment_cost(cap_dec.assign(cap_order, capacity="caps")))
    with pytest.raises(ValueError, match="Unknown capacity buffer"):
        cap_dec.build_ir(data)
    assignments = explicit.assign(order)
    with pytest.raises(ValueError, match="Unknown costs"):
        explicit.assignment_cost(assignments, costs="weights")
    cost_ref = explicit.assignment_cost(assignments)

    other = Decoder.define(key_layout={"priority": 3})
    with pytest.raises(ValueError, match="CostRef"):
        explicit.minimize(
            other.assignment_cost(other.assign(other.sort("entities", by=other.keys("priority"))))
        )
    explicit.sort("entities", by=explicit.keys("priority"))
    with pytest.raises(ValueError, match="active cost reduction"):
        explicit.minimize(cost_ref)
    with pytest.raises(ValueError, match="DecoderData"):
        explicit.build_ir("not_data")

    canonical_dec = _canonical_decoder()
    ir = canonical_dec.build_ir(data)
    with pytest.raises(ValueError, match="DecoderData"):
        ir.validate("not_data")

    bad_irs = [
        DecoderIR(
            1,
            ir.instance_digest,
            (("entities", 3), ("entities", 3)),
            ir.key_slices,
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(
            1, ir.instance_digest, (("entities", 4),), ir.key_slices, ir.operations, ir.result_id, 3
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            (("entities", 3), ("resources", 9)),
            ir.key_slices,
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            (("entities", 3), ("cohorts", 3)),
            ir.key_slices,
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(
            1, ir.instance_digest, ir.entity_sets, ir.key_slices, ir.operations, ir.result_id, 0
        ),
        DecoderIR(1, ir.instance_digest, ir.entity_sets, (), ir.operations, ir.result_id, 3),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            (KeySliceSpec("", 0, 3),),
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            (KeySliceSpec("priority", 1, 3),),
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            (KeySliceSpec("priority", 0, 2),),
            ir.operations,
            ir.result_id,
            3,
        ),
        DecoderIR(1, ir.instance_digest, ir.entity_sets, ir.key_slices, (), ir.result_id, 3),
        DecoderIR(1, ir.instance_digest, ir.entity_sets, ir.key_slices, ir.operations, "wrong", 3),
        DecoderIR(1, "deadbeef", ir.entity_sets, ir.key_slices, ir.operations, ir.result_id, 3),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                SortEntitiesOp("op_0", "entities", "priority"),
            ),
            "op_0",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (SimpleNamespace(id="op_0"),),
            "op_0",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (SortEntitiesOp("op_0", "resources", "priority"),),
            "op_0",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (SortEntitiesOp("op_0", "entities", "missing"),),
            "op_0",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "missing", "eligibility", "first_feasible", "capacities", "demands"
                ),
            ),
            "op_1",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "op_0", "eligibility", "best_fit", "capacities", "demands"
                ),
            ),
            "op_1",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "op_0", "dense", "first_feasible", "capacities", "demands"
                ),
            ),
            "op_1",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "op_0", "eligibility", "first_feasible", "caps", "demands"
                ),
            ),
            "op_1",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "op_0", "eligibility", "first_feasible", "capacities", "demands"
                ),
                ReduceCostOp("op_2", "op_1", "bad_costs", COST_PER_ASSIGNMENT, 1000.0),
            ),
            "op_2",
            3,
        ),
        DecoderIR(
            1,
            ir.instance_digest,
            ir.entity_sets,
            ir.key_slices,
            (
                SortEntitiesOp("op_0", "entities", "priority"),
                AssignFirstFeasibleOp(
                    "op_1", "op_0", "eligibility", "first_feasible", "capacities", "demands"
                ),
                ReduceCostOp("op_2", "op_1", "costs", "quadratic", 1000.0),
            ),
            "op_2",
            3,
        ),
    ]
    for bad_ir in bad_irs:
        with pytest.raises(ValueError):
            bad_ir.validate(data)

    program = canonical_dec.compile(data, target="rust")
    assert program.cost_mode == COST_PER_ASSIGNMENT
    decoded = program.decode([0.8, 0.2, 0.5])
    assert decoded.to_dict()["score"] == 45.0

    for bad_keys in (
        np.array([[0.1, 0.2, 0.3]]),
        np.array([True, False, True]),
        np.array(["0.1", "0.2", "0.3"]),
        123,
        "012",
    ):
        with pytest.raises(ValueError):
            program.evaluate(bad_keys)

    auto_result = RKO(
        program,
        engine="auto",
        algorithms=["ILS"],
        random_state=42,
        max_evaluations=100,
    ).solve(5.0)
    assert auto_result.engine == "rust"
    assert auto_result.cost == 45.0
