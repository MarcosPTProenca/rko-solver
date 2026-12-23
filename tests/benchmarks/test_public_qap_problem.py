"""Contract tests for the QAP study adapter: native kernel, checker and reference choice.

Objective:
- Verify that the key-based QAP objective used by the public study agrees with an independent
  pairwise oracle, that the checker reports a zero gap at the optimum, and that the reference
  value follows the header rule.

Technical approach:
- Build small random instances from seeded generators and compare against brute force over all
  permutations, so no network or downloaded instance is needed.

Flow (pseudocode):
1. Build a 4-facility instance from a fixed seed and exhaustive permutations as the oracle.
2. Compare the compiled kernel and the Python cost with the direct pairwise sum on seeded keys.
3. Check that the checker gap is zero at the brute-force optimum and positive at the worst order.
4. Check that the reference is the optimum when known, else the best-known value.

Important criteria:
- The study scores only the decoded order, so every key vector maps to one permutation.
- A gap is reported against the header reference and is never negative for a feasible order.

Inputs/Outputs:
- Input: seeded matrices, key vectors and QAPLIB-format header text.
- Output: costs, gaps and references compared with the oracle.
"""

import itertools
import numpy as np
from benchmarks.public.problems import PublicProblem
from benchmarks.public.problems import QapStudyObjective
from benchmarks.public.qap import QapInstance
from benchmarks.public.qap import parse_qap


def _random_instance(size: int, seed: int) -> QapInstance:
    """Build a random QAP instance with symmetric integer matrices.

    Args:
        size (int): Number of facilities and locations.
        seed (int): Seed of the generator.

    Returns:
        QapInstance: Instance with no header reference values.
    """
    rng = np.random.default_rng(seed)
    flow = rng.integers(0, 10, size=(size, size)).astype(float)
    distance = rng.integers(1, 10, size=(size, size)).astype(float)
    return QapInstance(size, flow, distance, None, None)


def _direct_cost(instance: QapInstance, order: tuple[int, ...]) -> float:
    """Sum flow times distance over all location pairs for one assignment.

    Args:
        instance (QapInstance): Flow and distance matrices.
        order (tuple[int, ...]): Facility placed at each location.

    Returns:
        float: Pairwise assignment cost.
    """
    total = 0.0
    for row, col in itertools.product(range(instance.size), repeat=2):
        total += instance.flow[order[row], order[col]] * instance.distance[row, col]
    return total


def _keys_for(order: tuple[int, ...]) -> np.ndarray:
    """Return keys whose ascending sort yields the given facility order.

    Args:
        order (tuple[int, ...]): Facility placed at each location.

    Returns:
        np.ndarray: Key vector with `argsort(keys) == order`.
    """
    keys = np.empty(len(order), dtype=float)
    keys[list(order)] = np.arange(len(order), dtype=float)
    return keys


def test_compiled_kernel_matches_direct_cost_on_seeded_keys() -> None:
    """The native kernel and the Python cost equal the direct pairwise sum for every draw."""
    instance = _random_instance(4, seed=0)
    objective = QapStudyObjective(instance)
    kernel = objective.numba_function()
    rng = np.random.default_rng(1)
    for _ in range(20):
        keys = rng.random(4)
        order = tuple(int(v) for v in objective.decode(keys))
        expected = _direct_cost(instance, order)
        assert abs(kernel(keys) - expected) < 1e-9
        assert abs(objective.cost(keys) - expected) < 1e-9


def test_checker_gap_is_zero_at_the_brute_force_optimum() -> None:
    """The checker reports zero gap for the optimal order when the header holds its value."""
    base = _random_instance(4, seed=2)
    costs = {order: _direct_cost(base, order) for order in itertools.permutations(range(4))}
    best_order = min(costs, key=costs.get)
    instance = QapInstance(4, base.flow, base.distance, int(costs[best_order]), None)
    problem = PublicProblem.from_qap("qap/test.qap", instance)
    checked = problem.check(_keys_for(best_order))
    assert checked.feasible
    assert checked.objective == costs[best_order]
    assert checked.gap == 0.0


def test_checker_gap_is_positive_at_the_worst_order() -> None:
    """A worse assignment than the reference has a positive relative gap."""
    base = _random_instance(4, seed=3)
    costs = {order: _direct_cost(base, order) for order in itertools.permutations(range(4))}
    best = int(min(costs.values()))
    worst_order = max(costs, key=costs.get)
    instance = QapInstance(4, base.flow, base.distance, best, None)
    checked = PublicProblem.from_qap("qap/test.qap", instance).check(_keys_for(worst_order))
    assert checked.gap is not None and checked.gap > 0.0


def test_reference_is_the_optimum_when_known_else_the_best_known_value() -> None:
    """A proven optimum wins; a negative optimum (a bound) falls back to the best-known value."""
    known = parse_qap("2 3 5\n0 1\n1 0\n0 1\n1 0\n")
    bound = parse_qap("2 -3 5\n0 1\n1 0\n0 1\n1 0\n")
    assert PublicProblem.from_qap("a", known).reference == 3
    assert PublicProblem.from_qap("b", bound).reference == 5
