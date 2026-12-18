"""Differential parity, predicate, grouping/splitting, and diagnostic tests for Slice 2.

Objective:
- Verify typed native predicates, filtered assignment, compatible grouping, capacity splitting,
  separated composite costs, academic example oracle parity, and explicit error diagnostics.

Technical approach:
- Exercise every PredicateAtom variant, hard/soft capacity policies, owner timeline modes, and
  independent Python reference oracles without relying on Python callbacks in Rust search.
- Validate explicit `ValueError` failures on unsupported constructs, thread safety, lazy native
  loading, and CLI execution of `examples/academic_planning_decoder.py`.

Flow (pseudocode):
1. Test candidate filtering predicates and hard/soft capacity assignment policies.
2. Test compatible grouping, attribute uniformity guards, max_groups, and time-conflict modes.
3. Verify split_by_capacity and composite cost accounting without shared-resource double-counting.
4. Run 150+ differential oracle checks on the academic fixture plus domain-neutral facility case.
5. Verify diagnostics, concurrency, RKO solve, lazy imports, and CLI example execution.

Important criteria:
- Zero Python callbacks execute inside native Rust decoding.
- All assertions check exact phenotype vectors, feasibility flags, and separated score terms.

Inputs/Outputs:
- Input: Synthetic v2 fixtures, `AcademicFixture`, and random-key vectors.
- Output: Passing pytest verification across Slice 2 correctness and diagnostics contracts.
"""

from __future__ import annotations

import concurrent.futures
import math
import numpy as np
import pytest
import subprocess
import sys
from dataclasses import replace
from examples.academic_planning_decoder import AcademicFixture
from examples.academic_planning_decoder import build_academic_decoder
from examples.academic_planning_decoder import compile_academic_example
from examples.academic_planning_decoder import reference_decode_academic
from pathlib import Path
from rko_solver import RKO
from rko_solver import CostSpec
from rko_solver import DecodedAssignment
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import GroupConfig
from rko_solver import IntervalTable
from rko_solver import RelationCsr
from rko_solver.declarative import AssignFirstFeasibleOp
from rko_solver.declarative import DecoderIR
from rko_solver.declarative import KeySliceSpec
from rko_solver.declarative import ReduceCostOp
from rko_solver.declarative import SortEntitiesOp
from typing import Any
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_facility_data() -> DecoderData:
    """Build a domain-neutral facility grouping + breakout sub-bin fixture.

    Returns:
        DecoderData: Immutable Slice 2 instance container.
    """
    base = DecoderData.from_arrays(
        demands=[3, 2, 3, 2],
        capacities=[6, 5],
        eligibility_offsets=[0, 2, 4, 6, 8],
        eligibility_ids=[0, 1, 0, 1, 0, 1, 0, 1],
        costs=[2.0, 3.0],
    )
    return (
        base.with_entity_attributes({"tier": [1, 1, 2, 2], "tag": [7, 7, 8, 8]})
        .with_resource_attributes({"zone": [1, 2], "active": [1, 1]})
        .with_resource_capacities({"sub_cap": [4, 3], "max_grp": [2, 1], "max_sub": [2, 2]})
        .with_resource_costs({"open_cost": [50.0, 40.0], "sub_cost": [10.0, 12.0]})
        .with_relations(
            {
                "res_compat": RelationCsr.from_pairs(
                    domain="entity_resource",
                    row_count=4,
                    pairs=[(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 1)],
                ),
                "conflict": RelationCsr.from_pairs(
                    domain="entity_entity",
                    row_count=4,
                    pairs=[(2, 3)],
                    symmetric=True,
                ),
            }
        )
        .with_resource_intervals({"windows": IntervalTable.from_arrays(starts=[0, 4], ends=[2, 6])})
    )


def test_filter_predicates_chain_and_soft_capacity_assign() -> None:
    """Verify chained `filter_candidates` and soft capacity assignment accounting."""
    data = (
        DecoderData.from_arrays(
            demands=[4, 4, 2],
            capacities=[5, 5],
            eligibility_offsets=[0, 2, 4, 6],
            eligibility_ids=[0, 1, 0, 1, 0, 1],
            costs=[10.0, 25.0],
        )
        .with_entity_attributes({"kind": [1, 1, 2]})
        .with_resource_attributes({"kind": [1, 2], "enabled": [1, 1]})
        .with_relations(
            {"ban": RelationCsr.from_pairs(domain="entity_resource", row_count=3, pairs=[(0, 1)])}
        )
    )
    dec = Decoder.define(key_layout={"p": 3})
    order = dec.sort("entities", by=dec.keys("p"))
    c1 = dec.filter_candidates(
        dec.all_of(dec.eq("resource", "enabled", 1), dec.compatible("ban", mode="forbid"))
    )
    c2 = dec.filter_candidates(
        dec.all_of(
            dec.in_set("entity", "kind", [1, 2]),
            dec.attr_eq("kind", "kind"),
        ),
        candidates=c1,
    )
    assigned = dec.assign(order, candidates=c2, policy="first_feasible_soft_capacity")
    dec.minimize(
        dec.assignment_cost(
            assigned,
            "costs",
            mode="per_assignment",
            infeasibility_penalty=1000.0,
            capacity_violation_penalty=500.0,
        )
    )
    program = dec.compile(data)
    assert program.schema_version == 2
    out = program.decode([0.1, 0.2, 0.3])
    assert out.assignments == (0, 0, 1)
    assert out.remaining_capacity == (-3, 3)
    assert out.capacity_violation == 3
    assert out.unassigned_count == 0
    assert not out.feasible
    assert out.per_assignment_cost == 45.0
    assert out.activation_cost == 0.0
    assert out.objective == 45.0
    assert out.score == 1545.0


def test_time_conflict_owner_modes_and_group_exemption() -> None:
    """Exercise global, entity-owner, and resource-owner time conflict timelines."""
    data = (
        DecoderData.from_arrays(
            demands=[1, 1, 1],
            capacities=[3, 3, 3],
            eligibility_offsets=[0, 3, 6, 9],
            eligibility_ids=[0, 1, 2, 0, 1, 2, 0, 1, 2],
            costs=[5.0, 5.0, 5.0],
        )
        .with_entity_attributes({"cohort": [0, 0, 1]})
        .with_resource_attributes({"room": [9, 9, 8]})
        .with_resource_intervals(
            {"slot": IntervalTable.from_arrays(starts=[0, 1, 1], ends=[2, 3, 3])}
        )
    )
    dec_global = Decoder.define(key_layout={"p": 3})
    o1 = dec_global.sort("entities", by=dec_global.keys("p"))
    a1 = dec_global.assign(
        o1,
        candidates=dec_global.filter_candidates(dec_global.no_time_conflict("slot")),
    )
    dec_global.minimize(dec_global.assignment_cost(a1, "costs"))
    out_global = dec_global.compile(data).decode([0.1, 0.2, 0.3])
    assert out_global.assignments == (0, -1, -1)
    assert out_global.unassigned_count == 2

    dec_host = Decoder.define(key_layout={"p": 3})
    o2 = dec_host.sort("entities", by=dec_host.keys("p"))
    g2 = dec_host.group_compatible(
        o2,
        predicate=dec_host.no_time_conflict("slot", owner="cohort", resource_owner="room"),
    )
    dec_host.minimize(dec_host.assignment_cost(g2, "costs", mode="fixed_activation"))
    out_host = dec_host.compile(data).decode([0.1, 0.2, 0.3])
    assert out_host.assignments == (0, -1, 0)
    assert out_host.group_assignments == (0, -1, 0)
    assert out_host.active_group_count == 1
    assert out_host.activation_cost == 5.0

    host_data2 = data.with_entity_attributes({"cohort": [0, 1, 2]}).with_relations(
        {
            "conflict_pair": RelationCsr.from_pairs(
                domain="entity_entity", row_count=3, pairs=[(0, 1)], symmetric=True
            )
        }
    )
    dec_host2 = Decoder.define(key_layout={"p": 3})
    o3 = dec_host2.sort("entities", by=dec_host2.keys("p"))
    g3 = dec_host2.group_compatible(
        o3,
        predicate=dec_host2.all_of(
            dec_host2.compatible("conflict_pair", mode="forbid"),
            dec_host2.no_time_conflict("slot", owner="cohort", resource_owner="room"),
        ),
    )
    dec_host2.minimize(dec_host2.assignment_cost(g3, "costs", mode="fixed_activation"))
    out_room = dec_host2.compile(host_data2).decode([0.1, 0.2, 0.3])
    assert out_room.assignments == (0, 2, 0)
    assert out_room.group_assignments == (0, 1, 0)
    assert out_room.active_group_count == 2
    assert out_room.activation_cost == 10.0


def test_group_split_composite_no_double_counting_and_max_groups_zero() -> None:
    """Confirm shared resources activate once per group/split and respect `max_groups` bounds."""
    data = _make_facility_data()
    dec = Decoder.define(key_layout={"p": 4})
    order = dec.sort("entities", by=dec.keys("p"))
    cand = dec.filter_candidates(
        dec.all_of(
            dec.compatible("res_compat", mode="allow"),
            dec.capacity_fits("capacities"),
        )
    )
    groups = dec.group_compatible(
        order,
        candidates=cand,
        predicate=dec.all_of(
            dec.compatible("conflict", mode="forbid"),
            dec.same_attribute("tag", when=dec.eq("resource", "zone", 1)),
            dec.capacity_fits("capacities"),
        ),
        config=GroupConfig(capacity="capacities", max_groups="max_grp"),
    )
    splits = dec.split_by_capacity(groups, sub_capacity="sub_cap", max_splits="max_sub")
    dec.minimize(
        dec.reduce_cost(
            splits,
            CostSpec(
                mode="composite",
                per_assignment="costs",
                activation="open_cost",
                split_activation="sub_cost",
                infeasibility_penalty=1000.0,
            ),
        )
    )
    prog = dec.compile(data)
    out = prog.decode([0.1, 0.2, 0.3, 0.4])
    assert out.assignments == (0, 0, 0, 1)
    assert out.group_assignments == (0, 0, 1, 2)
    assert out.group_resources == (0, 0, 1)
    assert out.split_assignments == (0, 1, 2, 3)
    assert out.active_group_count == 3
    assert out.active_split_count == 4
    assert out.per_assignment_cost == 9.0
    assert out.activation_cost == 182.0
    assert out.objective == 191.0
    assert out.score == 191.0
    assert out.feasible
    assert out.to_dict()["activation_cost"] == 182.0

    tight_grp = data.with_resource_capacities({"max_grp": [1, 1]})
    out_tight = dec.compile(tight_grp).decode([0.1, 0.2, 0.3, 0.4])
    assert out_tight.assignments == (0, 0, 1, -1)
    assert out_tight.group_resources == (0, 1)
    assert out_tight.active_group_count == 2
    assert out_tight.active_split_count == 3
    assert out_tight.per_assignment_cost == 7.0
    assert out_tight.activation_cost == 122.0
    assert out_tight.objective == 129.0
    assert out_tight.score == 1129.0
    assert not out_tight.feasible

    zero_cap_data = data.with_resource_capacities({"max_grp": [0, 1]})
    out_zero = dec.compile(zero_cap_data).decode([0.1, 0.2, 0.3, 0.4])
    assert out_zero.assignments == (-1, 1, 1, -1)


def test_split_unbounded_and_group_soft_overflow() -> None:
    """Verify unbounded splitting (`max_splits=None`) and two-pass group overflow."""
    data = (
        DecoderData.from_arrays(
            demands=[5, 4, 3],
            capacities=[6, 6],
            eligibility_offsets=[0, 2, 4, 6],
            eligibility_ids=[0, 1, 0, 1, 0, 1],
            costs=[1.0, 2.0],
        )
        .with_resource_capacities({"sub": [3, 3], "max_g": [1, 1]})
        .with_resource_costs({"open": [10.0, 20.0], "sub_c": [2.0, 4.0]})
    )
    dec = Decoder.define(key_layout={"p": 3})
    order = dec.sort("entities", by=dec.keys("p"))
    groups = dec.group_compatible(
        order,
        config=GroupConfig(capacity="capacities", max_groups="max_g", allow_capacity_overflow=True),
    )
    splits = dec.split_by_capacity(groups, sub_capacity="sub", max_splits=None)
    dec.minimize(
        dec.reduce_cost(
            splits,
            CostSpec(
                mode="composite",
                per_assignment="costs",
                activation="open",
                split_activation="sub_c",
                infeasibility_penalty=1000.0,
                capacity_violation_penalty=50.0,
            ),
        )
    )
    out = dec.compile(data).decode([0.1, 0.2, 0.3])
    assert out.assignments == (0, 1, 0)
    assert out.group_assignments == (0, 1, 0)
    assert out.active_group_count == 2
    assert out.active_split_count == 3
    assert out.capacity_violation == 5
    assert out.per_assignment_cost == 4.0
    assert out.activation_cost == 38.0
    assert out.objective == 42.0
    assert out.score == 292.0


def test_academic_fixture_differential_oracle_parity() -> None:
    """Verify bit-for-bit oracle parity over adversarial, tied, and 150 random vectors."""
    _, program = compile_academic_example()
    adversarial = [
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [0.9, 0.2, 0.3, 0.4, 0.1, 0.6],
        [0.4, 0.1, 0.0, 0.5, 0.2, 0.9],
        [-0.0, 0.0, -0.0, 0.0, 0.5, -0.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [0.8, 0.7, 0.1, 0.2, 0.05, 0.9],
    ]
    rng = np.random.default_rng(2026)
    random_vecs = [rng.random(6).tolist() for _ in range(150)]
    for vec in [*adversarial, *random_vecs]:
        assert program.decode(vec) == reference_decode_academic(vec)
        assert math.isclose(
            program.evaluate(vec), reference_decode_academic(vec).score, rel_tol=0.0
        )


def test_academic_fixture_rejects_excess_load_gracefully() -> None:
    """Confirm hard academic fixture leaves entity 4 unassigned when brand & max_groups collide."""
    tight_fixture = replace(AcademicFixture(), max_groups=(1, 1, 1, 1, 1, 1, 1))
    program = build_academic_decoder().compile(tight_fixture.to_decoder_data(), target="rust")
    out = program.decode([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert out.assignments[0] == 0
    assert out.assignments[4] == 2
    infeasible_fixture = replace(tight_fixture, open_status=(1, 1, 0, 1, 1, 1, 0))
    bad_prog = build_academic_decoder().compile(infeasible_fixture.to_decoder_data())
    out_inf = bad_prog.decode([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert out_inf.assignments[4] == -1
    assert out_inf.unassigned_count == 1
    assert not out_inf.feasible


def test_unsupported_features_and_diagnostics() -> None:
    """Verify explicit `ValueError` errors on callables, mismatches, and invalid inputs."""
    data = _make_facility_data()
    dec = Decoder.define(key_layout={"p": 4})
    order = dec.sort("entities", by=dec.keys("p"))
    with pytest.raises(ValueError, match="callbacks"):
        dec.filter_candidates(cast(Any, lambda e, r: True))
    with pytest.raises(ValueError, match="callbacks"):
        dec.group_compatible(order, predicate=cast(Any, lambda e, g: True))
    with pytest.raises(ValueError, match="domain"):
        bad_f = Decoder.define(key_layout={"p": 4})
        bo = bad_f.sort("entities", by=bad_f.keys("p"))
        bc = bad_f.filter_candidates(bad_f.compatible("conflict"))
        bad_f.minimize(bad_f.assignment_cost(bad_f.assign(bo, candidates=bc)))
        bad_f.build_ir(data)
    with pytest.raises(ValueError, match="Static"):
        bad_g = Decoder.define(key_layout={"p": 4})
        bo2 = bad_g.sort("entities", by=bad_g.keys("p"))
        bg = bad_g.group_compatible(bo2, predicate=bad_g.eq("entity", "tier", 1))
        bad_g.minimize(bad_g.assignment_cost(bg))
        bad_g.build_ir(data)
    with pytest.raises(ValueError, match="contradicts"):
        bad_ov = Decoder.define(key_layout={"p": 4})
        bo3 = bad_ov.sort("entities", by=bad_ov.keys("p"))
        bg2 = bad_ov.group_compatible(
            bo3,
            predicate=bad_ov.capacity_fits("capacities"),
            config=GroupConfig(allow_capacity_overflow=True),
        )
        bad_ov.minimize(bad_ov.assignment_cost(bg2))
        bad_ov.build_ir(data)
    with pytest.raises(ValueError, match="split_by_capacity"):
        bad_sp = Decoder.define(key_layout={"p": 4})
        bo4 = bad_sp.sort("entities", by=bad_sp.keys("p"))
        bg3 = bad_sp.group_compatible(bo4)
        bad_sp.minimize(
            bad_sp.reduce_cost(bg3, CostSpec(mode="composite", split_activation="sub_cost"))
        )
        bad_sp.build_ir(data)
    with pytest.raises(ValueError, match="composite"):
        bad_sc = Decoder.define(key_layout={"p": 4})
        bo5 = bad_sc.sort("entities", by=bad_sc.keys("p"))
        bad_sc.minimize(bad_sc.assignment_cost(bad_sc.assign(bo5), "open_cost"))
        bad_sc.build_ir(data)
    with pytest.raises(ValueError, match="target"):
        dec2 = Decoder.define(key_layout={"p": 4})
        o2 = dec2.sort("entities", by=dec2.keys("p"))
        dec2.minimize(dec2.assignment_cost(dec2.assign(o2)))
        dec2.compile(data, target="python")
    with pytest.raises(ValueError, match="schema_version 1"):
        v1_base = DecoderData.from_arrays(
            demands=[1],
            capacities=[1],
            eligibility_offsets=[0, 1],
            eligibility_ids=[0],
            costs=[1.0],
        )
        bad_ir = DecoderIR(
            schema_version=1,
            instance_digest=data.digest(1000.0),
            entity_sets=(("entities", 4),),
            key_slices=(KeySliceSpec("p", 0, 4),),
            operations=(
                SortEntitiesOp("o", "entities", "p"),
                AssignFirstFeasibleOp(
                    "a", "o", "eligibility", "first_feasible", "capacities", "demands"
                ),
                ReduceCostOp("r", "a", "costs", "per_assignment", 1000.0),
            ),
            result_id="r",
            key_dimension=4,
        )
        assert v1_base.entity_count == 1
        bad_ir.validate(data)
    with pytest.raises(ValueError, match="boolean"):
        RelationCsr.from_pairs(domain="entity_entity", row_count=2, pairs=cast(Any, [(True, 1)]))
    with pytest.raises(ValueError, match=">="):
        IntervalTable.from_arrays(starts=[3], ends=[1])
    with pytest.raises(ValueError, match=">="):
        zero_sp = data.with_resource_capacities({"max_sub": [1, 0]})
        d_sp = Decoder.define(key_layout={"p": 4})
        o_sp = d_sp.sort("entities", by=d_sp.keys("p"))
        g_sp = d_sp.group_compatible(o_sp)
        s_sp = d_sp.split_by_capacity(g_sp, sub_capacity="sub_cap", max_splits="max_sub")
        d_sp.minimize(d_sp.assignment_cost(s_sp))
        d_sp.build_ir(zero_sp)


def test_concurrency_rko_solve_lazy_native_and_cli_example() -> None:
    """Verify multi-thread determinism, native RKO solve, lazy native load, and CLI example."""
    _, program = compile_academic_example()
    probe_keys = [0.9, 0.2, 0.3, 0.4, 0.1, 0.6]
    expected = reference_decode_academic(probe_keys)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: program.decode(probe_keys), range(16)))
    assert all(item == expected for item in results)

    res = RKO(
        program,
        engine="rust",
        algorithms=["ILS", "SA"],
        random_state=7,
        max_evaluations=250,
    ).solve(2.0)
    assert res.engine == "rust"
    best = program.decode(res.keys)
    assert best == reference_decode_academic(res.keys)
    assert isinstance(best, DecodedAssignment)
    assert best.feasible

    lazy_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rko_solver, rko_solver.declarative; "
            "assert 'rko_solver._native' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert lazy_proc.returncode == 0

    cli_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "academic_planning_decoder.py"),
            "--max-evaluations",
            "150",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"feasible": true' in cli_proc.stdout


def test_digest_primary_sensitivity_entity_allow_and_numeric_rejections() -> None:
    """Verify digest includes primary arrays alongside v2 tables, allow-mode, and rejections."""
    ext_a = _make_facility_data()
    ext_b = DecoderData.from_arrays(
        demands=[3, 2, 3, 2],
        capacities=[6, 5],
        eligibility_offsets=[0, 2, 4, 6, 8],
        eligibility_ids=[0, 1, 0, 1, 0, 1, 0, 1],
        costs=[99.0, 3.0],
    ).with_resource_costs({"open_cost": [50.0, 40.0], "sub_cost": [10.0, 12.0]})
    ext_c = DecoderData.from_arrays(
        demands=[3, 2, 3, 2],
        capacities=[6, 5],
        eligibility_offsets=[0, 2, 4, 6, 8],
        eligibility_ids=[0, 1, 0, 1, 0, 1, 0, 1],
        costs=[2.0, 3.0],
    ).with_resource_costs({"open_cost": [50.0, 40.0], "sub_cost": [10.0, 12.0]})
    assert ext_b.digest(1000.0, 0.0) != ext_c.digest(1000.0, 0.0)
    assert ext_a.digest(1000.0, 0.0) != ext_c.digest(1000.0, 0.0)

    allow_data = DecoderData.from_arrays(
        demands=[1, 1, 1],
        capacities=[3],
        eligibility_offsets=[0, 1, 2, 3],
        eligibility_ids=[0, 0, 0],
        costs=[5.0],
    ).with_relations(
        {
            "allow_pair": RelationCsr.from_pairs(
                domain="entity_entity", row_count=3, pairs=[(0, 1)], symmetric=True
            )
        }
    )
    allow_dec = Decoder.define(key_layout={"p": 3})
    allow_ord = allow_dec.sort("entities", by=allow_dec.keys("p"))
    allow_grp = allow_dec.group_compatible(
        allow_ord, predicate=allow_dec.compatible("allow_pair", mode="allow")
    )
    allow_dec.minimize(allow_dec.assignment_cost(allow_grp, mode="fixed_activation"))
    allow_out = allow_dec.compile(allow_data).decode([0.1, 0.2, 0.3])
    assert allow_out.assignments == (0, 0, 0)
    assert allow_out.group_assignments == (0, 0, 1)

    for bad_costs in ([math.nan, 1.0], [math.inf, 1.0], [-1.0, 1.0]):
        with pytest.raises(ValueError):
            ext_a.with_resource_costs({"bad": bad_costs})
    with pytest.raises(ValueError):
        IntervalTable.from_arrays(starts=[-1], ends=[2])
    with pytest.raises(ValueError):
        RelationCsr.from_csr(domain="entity_entity", offsets=[0, 2, 2], targets=[0, 0])
    with pytest.raises(ValueError):
        bad_pen = Decoder.define(key_layout={"p": 3})
        bo = bad_pen.sort("entities", by=bad_pen.keys("p"))
        bg = bad_pen.group_compatible(bo)
        bad_pen.minimize(
            bad_pen.reduce_cost(
                bg, CostSpec(mode="fixed_activation", capacity_violation_penalty=math.nan)
            )
        )


def test_academic_support_matrix_agrees_with_period_horizon_scope() -> None:
    """Check the matrix reports the supported horizon and the still unsupported precedence."""
    from examples.academic_planning_decoder import NOTEBOOK_SUPPORT_MATRIX

    assert NOTEBOOK_SUPPORT_MATRIX["multi_period_horizon_and_windows"].startswith("supported")
    assert NOTEBOOK_SUPPORT_MATRIX["cross_period_content_precedence"].startswith("unsupported")
    unsupported = {key for key, note in NOTEBOOK_SUPPORT_MATRIX.items() if note.startswith("uns")}
    assert unsupported == {
        "cross_period_content_precedence",
        "dynamic_multipass_priority_resorting",
        "in_person_modality_ratio_rho",
        "minimum_cohort_hours_H",
    }
