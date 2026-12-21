"""Tests for the TSP, QAP and MDKP families of the A/B gate.

Objective:
- Check that the compiled objectives equal independent pure-Python evaluations, that every
  reference is a valid bound on brute-force optima, and that the gate builds deterministic
  instances for the new families.

Inputs/Outputs:
- Input: small random instances solvable by enumeration.
- Output: pass or fail assertions.
"""

from __future__ import annotations

import itertools
import numpy as np
import pytest
from benchmarks.engines import gate_instances as gate
from benchmarks.problems import combinatorial as cb
from pathlib import Path

MDKP_PENALTY = 100_000.0


# Independent pure-Python oracles: they verify the compiled objectives and are not production code.


def rank_decode(keys: np.ndarray) -> np.ndarray:
    """Turn key values into a permutation of their ranks.

    Args:
        keys (np.ndarray): Key vector.

    Returns:
        np.ndarray: Integer permutation whose entry `i` is the rank of key `i`.
    """
    return np.argsort(np.argsort(keys))


def qap_cost(flow: np.ndarray, dist: np.ndarray, perm: np.ndarray) -> float:
    """Return the QAP cost of an assignment of facilities to locations.

    Args:
        flow (np.ndarray): Flow between facilities.
        dist (np.ndarray): Distance between locations.
        perm (np.ndarray): `perm[i]` is the location of facility `i`.

    Returns:
        float: Sum over ordered pairs of flow times distance.
    """
    return float((flow * dist[np.ix_(perm, perm)]).sum())


def mdkp_value(
    profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray, selected: np.ndarray
) -> tuple[float, bool]:
    """Return the profit of a selection and whether every constraint holds.

    Args:
        profits (np.ndarray): Item profits.
        weights (np.ndarray): Constraint weights, one row per constraint.
        capacities (np.ndarray): Constraint capacities.
        selected (np.ndarray): Boolean selection vector.

    Returns:
        tuple[float, bool]: Total profit and feasibility.
    """
    chosen = selected.astype(float)
    return float(profits @ chosen), bool(np.all(weights @ chosen <= capacities))


def mdkp_cost(
    profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray, selected: np.ndarray
) -> float:
    """Return minus the profit plus the linear excess penalty of a selection.

    Args:
        profits (np.ndarray): Item profits.
        weights (np.ndarray): Constraint weights, one row per constraint.
        capacities (np.ndarray): Constraint capacities.
        selected (np.ndarray): Boolean selection vector.

    Returns:
        float: Penalized cost to minimize.
    """
    chosen = selected.astype(float)
    excess = np.maximum(weights @ chosen - capacities, 0.0).sum()
    return float(MDKP_PENALTY * excess - profits @ chosen)


def test_hungarian_matches_brute_force() -> None:
    """The assignment solver returns the enumerated minimum on random 5x5 matrices."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        cost = rng.integers(0, 20, (5, 5)).astype(float)
        best = min(
            sum(cost[i, perm[i]] for i in range(5)) for perm in itertools.permutations(range(5))
        )
        assert cb.hungarian(cost) == pytest.approx(best)


def test_qap_bound_is_below_every_permutation() -> None:
    """The Gilmore-Lawler bound never exceeds the enumerated QAP optimum."""
    flow, dist = cb.qap_matrices(6, seed=3)
    best = min(qap_cost(flow, dist, perm) for perm in itertools.permutations(range(6)))
    assert cb.qap_gilmore_lawler(flow, dist) <= best + 1e-9


def test_qap_objective_matches_reference_cost() -> None:
    """The compiled QAP objective equals the pure-Python cost of the rank-decoded assignment."""
    flow, dist = cb.qap_matrices(7, seed=4)
    objective = cb.qap_objective(flow, dist)
    keys = np.random.default_rng(5).random(7)
    assert objective(keys) == pytest.approx(qap_cost(flow, dist, rank_decode(keys)))


def test_tsp_objective_matches_reference_length() -> None:
    """The compiled TSP objective equals the pure-Python length of the sorted-key order."""
    coordinates = cb.tsp_coordinates(9, seed=6)
    objective = cb.tsp_objective(coordinates)
    keys = np.random.default_rng(7).random(9)
    order = np.argsort(keys, kind="stable")
    assert objective(keys) == pytest.approx(cb.tour_length(coordinates, order))


def test_tsp_bound_is_below_every_tour() -> None:
    """The 1-tree lower bound never exceeds the enumerated optimum of a 7-city instance."""
    coordinates = cb.tsp_coordinates(7, seed=8)
    best = min(
        cb.tour_length(coordinates, np.array((0,) + perm))
        for perm in itertools.permutations(range(1, 7))
    )
    assert cb.tsp_lower_bound(coordinates) <= best + 1e-9


def test_mdkp_objective_matches_reference_penalized_cost() -> None:
    """The compiled MDKP objective equals minus profit plus the excess penalty."""
    profits, weights, capacities = cb.mdkp_data(10, 2, seed=9)
    objective = cb.mdkp_objective(profits, weights, capacities)
    keys = np.random.default_rng(10).random(10)
    selected = keys > 0.5
    assert objective(keys) == pytest.approx(mdkp_cost(profits, weights, capacities, selected))


def test_mdkp_bound_is_above_every_feasible_selection() -> None:
    """The Lagrangian upper bound never falls below the enumerated optimum of 10 items."""
    profits, weights, capacities = cb.mdkp_data(10, 2, seed=11)
    best = 0.0
    for bits in itertools.product((False, True), repeat=10):
        selected = np.array(bits)
        value, feasible = mdkp_value(profits, weights, capacities, selected)
        if feasible:
            best = max(best, value)
    assert cb.mdkp_upper_bound(profits, weights, capacities) >= best - 1e-9


def test_gate_builds_deterministic_tsp_instances(tmp_path: Path) -> None:
    """Two builds of the same split and family produce identical digests and references."""
    first = list(gate.GateInstances(tmp_path, "test", 2).build("tsp-12"))
    second = list(gate.GateInstances(tmp_path, "test", 2).build("tsp-12"))
    assert [item.sha256 for item in first] == [item.sha256 for item in second]
    assert all(item.reference > 0 for item in first)
    assert all(item.family == "tsp-12" for item in first)


def test_gate_splits_produce_different_instances(tmp_path: Path) -> None:
    """The test and confirmation splits draw different QAP instances."""
    test_split = list(gate.GateInstances(tmp_path, "test", 1).build("qap-6"))
    confirmation = list(gate.GateInstances(tmp_path, "confirmation", 1).build("qap-6"))
    assert test_split[0].sha256 != confirmation[0].sha256


def test_gate_scores_are_nonnegative_gaps(tmp_path: Path) -> None:
    """Scores of random keys are gaps to valid bounds, so they never fall below zero."""
    rng = np.random.default_rng(12)
    for family in ("tsp-10", "qap-6"):
        instance = next(gate.GateInstances(tmp_path, "test", 1).build(family))
        for _ in range(5):
            assert instance.score(rng.random(instance.problem.n_variables)) >= -1e-9


def test_gate_rejects_unknown_combinatorial_family(tmp_path: Path) -> None:
    """A family without a size, or with an unknown kind, is refused explicitly."""
    with pytest.raises(ValueError):
        list(gate.GateInstances(tmp_path, "test", 1).build("tsp"))
    with pytest.raises(ValueError):
        list(gate.GateInstances(tmp_path, "test", 1).build("vrp-10"))


def test_expand_families_resolves_combinatorial_defaults() -> None:
    """Bare family names expand to their default size, and sized names pass through."""
    assert gate.expand_families(("tsp", "qap", "mdkp-40")) == ("tsp-100", "qap-20", "mdkp-40")
