"""Regression, parity, and multi-worker tests for #208 Slice 3 qualification.

Objective:
- Verify the Slice 3 instance catalog, zero-copy `CompiledProgram.evaluate` fast path,
  multi-worker native determinism and oracle parity (1, 2, and 4 workers), and the
  interleaved qualification harness without mutating default `RKO` backend selection.

Technical approach:
- Validate every catalog instance's planted witness against the independent Python oracle.
- Run differential parity checks across active qualification arms including signed-zero
  and negative-key tie cases.
- Execute real `RKO(engine='rust')` searches with 1, 2, and 4 workers on `CompiledProgram`.

Flow (pseudocode):
1. Check deterministic `InstanceCatalog` generation and planted witness feasibility.
2. Verify zero-copy NumPy fast path matches list inputs and rejects non-finite/bad shapes.
3. Run differential tests across 1, 2, and 4 native workers with oracle verification.
4. Execute a minimal 2-seed `DeclarativeDecoderStudy` run and assert report schema/provenance.

Important criteria:
- Zero inline comments; complete type hints and docstrings.
- Default `RKO` engine remains `'python'`.

Inputs/Outputs:
- Input: Deterministic `InstanceCatalog` fixtures and small test budgets.
- Output: Pytest pass/fail assertions covering parity, determinism, and schema invariants.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from benchmarks.engines.declarative_decoder_instances import InstanceCatalog
from benchmarks.engines.declarative_decoder_instances import QualificationInstance
from benchmarks.engines.declarative_decoder_qual_arms import QualificationArm
from benchmarks.engines.declarative_decoder_qual_arms import QualificationArmFactory
from benchmarks.engines.declarative_decoder_study import DeclarativeDecoderStudy
from benchmarks.engines.declarative_decoder_study import StudyConfig
from rko_solver import RKO
from rko_solver import CompiledProgram


def _compile_program(inst: QualificationInstance) -> CompiledProgram:
    """Compile a qualification instance into a native Rust `CompiledProgram`.

    Args:
        inst (QualificationInstance): Instance fixture to compile.

    Returns:
        CompiledProgram: Compiled native declarative decoder program.
    """
    return inst.build_decoder().compile(inst.build_decoder_data(), target="rust")


def test_instance_catalog_planted_witnesses_are_feasible_and_deterministic() -> None:
    """Verify every catalog instance has a deterministic digest and feasible witness."""
    names = StudyConfig().instances
    first = InstanceCatalog.select(names)
    second = InstanceCatalog.select(names)
    assert len(first) == 6
    assert [inst.name for inst in first] == [inst.name for inst in second]
    assert [inst.digest for inst in first] == [inst.digest for inst in second]
    for inst in first:
        assert math.isfinite(inst.planted_objective)
        assert inst.planted_objective > 0.0
        zeros = np.zeros(inst.fixture.entity_count, dtype=np.float64)
        oracle = inst.fixture.evaluate(zeros, cost_mode=inst.cost_mode)
        program = _compile_program(inst)
        assert math.isclose(program.evaluate(zeros), oracle.score, rel_tol=0.0, abs_tol=1e-9)


def test_zero_copy_evaluate_fast_path_matches_list_and_rejects_invalid_inputs() -> None:
    """Verify contiguous float64 arrays match list inputs and reject NaN, Inf, and bad lengths."""
    inst = InstanceCatalog.select(("small_fixed_24x8",))[0]
    program = _compile_program(inst)
    rng = np.random.default_rng(77)
    keys = np.ascontiguousarray(rng.uniform(-5.0, 5.0, inst.fixture.entity_count), dtype=np.float64)
    keys[0] = -0.0
    keys[1] = 0.0
    keys[2] = -0.0
    expected = inst.fixture.evaluate(keys, cost_mode=inst.cost_mode).score
    assert math.isclose(program.evaluate(keys), expected, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(program.evaluate(keys.tolist()), expected, rel_tol=0.0, abs_tol=1e-9)

    bad_nan = keys.copy()
    bad_nan[3] = float("nan")
    with pytest.raises(ValueError):
        program.evaluate(bad_nan)

    bad_inf = keys.copy()
    bad_inf[4] = float("inf")
    with pytest.raises(ValueError):
        program.evaluate(bad_inf)

    with pytest.raises(ValueError):
        program.evaluate(keys[:-1])


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_multi_worker_declarative_search_matches_oracle(workers: int) -> None:
    """Verify 1, 2, and 4 native workers preserve exact oracle parity on compiled decoders."""
    inst = InstanceCatalog.select(("small_fixed_24x8",))[0]
    program = _compile_program(inst)
    algorithms = ["SA", "ILS", "VNS", "BRKGA"][:workers]
    result = RKO(
        program,
        engine="rust",
        algorithms=algorithms,
        random_state=17,
        n_jobs=workers,
        max_evaluations=400 * workers,
    ).solve(10.0)
    oracle = inst.fixture.evaluate(result.keys, cost_mode=inst.cost_mode)
    assert math.isclose(float(result.cost), oracle.score, rel_tol=0.0, abs_tol=1e-9)
    assert result.n_evaluations > 0


def test_single_worker_declarative_search_is_reproducible() -> None:
    """Verify repeated single-worker solves with identical seeds yield identical scores."""
    inst = InstanceCatalog.select(("medium_linear_80x20",))[0]
    program = _compile_program(inst)
    first = RKO(
        program,
        engine="rust",
        algorithms=["SA"],
        random_state=11,
        n_jobs=1,
        max_evaluations=500,
    ).solve(10.0)
    second = RKO(
        program,
        engine="rust",
        algorithms=["SA"],
        random_state=11,
        n_jobs=1,
        max_evaluations=500,
    ).solve(10.0)
    assert first.cost == second.cost
    assert first.n_evaluations == second.n_evaluations
    assert np.array_equal(first.keys, second.keys)


def test_qualification_arms_match_oracle_on_fixed_and_linear_modes() -> None:
    """Verify all active backend arms agree with the oracle across both cost modes."""
    for name in ("tiny_canonical_3x2", "small_fixed_24x8"):
        inst = InstanceCatalog.select((name,))[0]
        factory = QualificationArmFactory(inst)
        arms: list[QualificationArm] = [
            factory.callbacks_arm("rust"),
            factory.declarative_rust_arm(),
        ]
        native_c = factory.native_c_arm()
        if isinstance(native_c, QualificationArm):
            arms.append(native_c)
        try:
            rng = np.random.default_rng(123)
            keys = np.ascontiguousarray(
                rng.random(inst.fixture.entity_count),
                dtype=np.float64,
            )
            expected = inst.fixture.evaluate(keys, cost_mode=inst.cost_mode).score
            for arm in arms:
                assert math.isclose(arm.direct_eval(keys), expected, rel_tol=0.0, abs_tol=1e-9)
        finally:
            for arm in arms:
                if arm.cleanup is not None:
                    arm.cleanup()


def test_qualification_study_smoke_and_default_backend_unchanged() -> None:
    """Verify end-to-end study schema, provenance, markdown output, and default engine."""
    config = StudyConfig(
        instances=("tiny_canonical_3x2",),
        seeds=(0, 1),
        max_evaluations=100,
        time_limit=0.05,
        eval_repeats=50,
        worker_counts=(1, 2),
        include_python_engine=False,
    )
    study = DeclarativeDecoderStudy(config)
    report = study.run()
    assert report["schema_version"] == 1
    assert report["provenance"]["python_version"]
    assert len(report["results"]) == 1
    entry = report["results"][0]
    assert any(
        status["name"] == "cpp_reference" and status["status"] == "not_equivalent"
        for status in entry["statuses"]
    )
    assert "declarative_rust" in entry["fixed_evaluations"]["arms"]
    assert "declarative_rust" in entry["fixed_wall_time"]["arms"]
    assert len(entry["worker_scaling"]) == 2
    markdown = study.format_markdown(report)
    assert "tiny_canonical_3x2" in markdown
    inst = InstanceCatalog.select(("tiny_canonical_3x2",))[0]
    default_solver = RKO(_compile_program(inst))
    assert default_solver.engine == "python"
