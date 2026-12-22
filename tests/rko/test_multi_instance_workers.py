"""Contract tests for opt-in independent instances of one metaheuristic.

Objective:
- Verify that `NAME:K` in the active list yields K independent searches of NAME with stable
  identities `NAME#1` ... `NAME#K`, while bare names keep the legacy one-search behavior.
- Verify that unsupported engines and invalid multiplicities are rejected explicitly before
  any search starts.

Technical approach:
- Parse configurations in memory and check the expanded dispatch order.
- Run the public solver on the compiled Rust engine with a small Knapsack and a bounded
  evaluation limit, so every instance stops at the same deterministic budget.

Flow (pseudocode):
1. Parse multiplicity syntax and reject malformed, duplicate or over-capacity entries.
2. Reject a positive multiplicity on the Python, C++ and automatic engines.
3. Run two instances of SA plus one ILS on Rust and check identities, seeds and budgets.
4. Repeat a single-worker run and compare it exactly; propagate a failing callback.

Important criteria:
- Per-instance evaluation caps are the contract; the time limit is the shared run deadline.
- Exact comparisons are made only for a fixed seed on a single worker.

Inputs/Outputs:
- Input: TOML-equivalent mappings, a fixed Knapsack and seeds.
- Output: parsed multiplicities, worker identities, search metadata or raised errors.
"""

import numpy as np
import pytest
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 150


def run_config(names: list[str]) -> dict[str, object]:
    """Build a minimal parsed-TOML mapping for the given active list.

    Args:
        names (list[str]): Active list entries, optionally carrying `:K` multiplicities.

    Returns:
        dict[str, object]: Mapping accepted by `parse_run_config`.
    """
    return {
        "run": {"adaptation": "fixed", "pool_size": 8},
        "active_metaheuristics": {"list": names},
    }


def knapsack_cost(keys: np.ndarray) -> float:
    """Score keys with the reference Knapsack objective used by the tests.

    Args:
        keys (np.ndarray): Random keys in [0, 1); the first `len(PROFITS)` are decoded.

    Returns:
        float: Penalized negative profit, matching the native Knapsack objective.
    """
    chosen = np.asarray(keys, dtype=float)[: len(PROFITS)] > 0.5
    profit = int(np.dot(chosen, PROFITS))
    weight = int(np.dot(chosen, WEIGHTS))
    return float(100000 * max(0, weight - CAPACITY) - profit)


def solve(names: list[str], n_jobs: int | None = None, seed: int = 11) -> object:
    """Run the public Rust solver on the Knapsack with a bounded evaluation budget.

    Args:
        names (list[str]): Algorithm selection, with optional `:K` multiplicities.
        n_jobs (int | None): Native worker threads; None lets the engine choose.
        seed (int): Base random seed.

    Returns:
        RKOResult: Result of the bounded solve.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return RKO(
        problem,
        engine="rust",
        algorithms=names,
        random_state=seed,
        max_evaluations=MAX_EVALUATIONS,
        n_jobs=n_jobs,
        history_limit=8,
    ).solve(30.0)


def test_bare_names_expand_to_one_worker_each() -> None:
    """Names without a multiplicity keep one search per algorithm with identity `NAME#1`."""
    config = parse_run_config(run_config(["GeneticAlgorithm", "ILS"]))
    assert config.active_metaheuristics == ("GA", "ILS")
    assert config.instance_multiplicities() == (1, 1)
    assert config.worker_identities() == (("GA", "GA#1"), ("ILS", "ILS#1"))


def test_multiplicity_expands_to_ordered_independent_workers() -> None:
    """`NAME:K` yields K workers named `NAME#1` through `NAME#K` in dispatch order."""
    config = parse_run_config(run_config(["SA:3", "ILS"]))
    assert config.active_metaheuristics == ("SA", "ILS")
    assert config.instance_multiplicities() == (3, 1)
    assert config.worker_identities() == (
        ("SA", "SA#1"),
        ("SA", "SA#2"),
        ("SA", "SA#3"),
        ("ILS", "ILS#1"),
    )


@pytest.mark.parametrize("entry", ["SA:0", "SA:9", "SA:-1", "SA:x", "SA:", "SA:1:2", "SA:2.0"])
def test_invalid_multiplicity_is_rejected(entry: str) -> None:
    """Malformed or out-of-range multiplicities fail with a multiplicity-specific message.

    Args:
        entry (str): Active list entry under test.
    """
    with pytest.raises(ValueError, match="multiplicity"):
        parse_run_config(run_config([entry]))


def test_duplicate_name_with_multiplicity_is_rejected() -> None:
    """A name listed both bare and with a multiplicity is a duplicate, not two workers."""
    with pytest.raises(ValueError, match="Duplicate"):
        parse_run_config(run_config(["SA", "SA:2"]))


def test_total_instance_count_is_capped() -> None:
    """Thirty-two instances are accepted and one more is rejected as a total cap."""
    accepted = parse_run_config(run_config(["SA:8", "ILS:8", "VNS:8", "LNS:8"]))
    assert sum(accepted.instance_multiplicities()) == 32
    with pytest.raises(ValueError, match="total"):
        parse_run_config(run_config(["SA:8", "ILS:8", "VNS:8", "LNS:8", "GRASP"]))


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_public_solver_refuses_multiplicity_outside_rust(engine: str) -> None:
    """Engines without independent-instance dispatch reject a multiplicity above one.

    Args:
        engine (str): Engine that must refuse the selection before any search.
    """

    def decode(keys: np.ndarray) -> np.ndarray:
        """Return the keys unchanged as the decoded solution.

        Args:
            keys (np.ndarray): Key vector supplied by the search.

        Returns:
            np.ndarray: The same key vector.
        """
        return keys

    def cost(solution: np.ndarray) -> float:
        """Return the sum of the decoded solution as the objective.

        Args:
            solution (np.ndarray): Decoded solution.

        Returns:
            float: Sum of its entries.
        """
        return float(np.sum(solution))

    solver = RKO(
        decode,
        cost,
        12,
        algorithms=["SA:2"],
        engine=engine,
        n_jobs=1 if engine == "rust" else None,
        max_evaluations=5,
        random_state=1,
    )
    with pytest.raises(ValueError, match="engine='rust'"):
        solver.solve(2.0)


def test_rust_instances_get_distinct_seeds_and_budgets() -> None:
    """Two SA instances and one ILS report distinct identities, seeds and capped budgets."""
    result = solve(["SA:2", "ILS"])
    assert result.algorithms == ("SA", "ILS")
    assert [search.worker for search in result.searches] == ["SA#1", "SA#2", "ILS#1"]
    seeds = [search.random_state for search in result.searches]
    assert len(set(seeds)) == len(seeds)
    for search in result.searches:
        assert search.stop_reason == "max_evaluations"
        assert search.n_evaluations <= MAX_EVALUATIONS
    keys = np.asarray(result.keys, dtype=float)
    assert knapsack_cost(keys) == pytest.approx(result.cost)
    for search in result.searches:
        assert search.history[-1].cost >= result.cost


def test_single_worker_multi_instance_run_is_reproducible() -> None:
    """A fixed seed on one worker reproduces keys, cost and per-instance work exactly."""
    first = solve(["SA:2", "ILS"], n_jobs=1)
    second = solve(["SA:2", "ILS"], n_jobs=1)
    assert first.keys == second.keys
    assert first.cost == second.cost
    assert [s.random_state for s in first.searches] == [s.random_state for s in second.searches]
    assert [s.n_evaluations for s in first.searches] == [s.n_evaluations for s in second.searches]


def test_failing_callback_in_one_instance_propagates() -> None:
    """A callback error raised inside a multi-instance run reaches the caller unchanged."""

    class Boom(RuntimeError):
        """Marker error raised by the failing objective."""

    def explode(solution: np.ndarray) -> float:
        """Raise the marker error on every evaluation.

        Args:
            solution (np.ndarray): Decoded solution.

        Returns:
            float: Never returns; always raises.

        Raises:
            Boom: Always.
        """
        raise Boom("callback failed")

    solver = RKO(lambda keys: keys, explode, 10, algorithms=["SA:2"], engine="rust")
    with pytest.raises(Boom, match="callback failed"):
        solver.solve(0.5)


def test_nonfinite_objective_fails_the_whole_multi_instance_run() -> None:
    """A non-finite cost in any instance fails the solve instead of entering the pool."""
    solver = RKO(
        lambda keys: keys, lambda value: float("nan"), 10, algorithms=["SA:2"], engine="rust"
    )
    with pytest.raises(ValueError, match="finite"):
        solver.solve(0.5)


def test_bare_name_keeps_one_search_and_its_legacy_identity() -> None:
    """A name without a multiplicity runs exactly one search, labelled `NAME#1`."""
    result = solve(["SA"])
    assert result.algorithms == ("SA",)
    assert [search.worker for search in result.searches] == ["SA#1"]
