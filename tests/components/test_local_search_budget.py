"""Cooperative budget checks for standalone local-search operators.

Objective:
- Verify budget polling stops a local-search sweep without discarding its best completed candidate.

Technical approach:
- Use deterministic key vectors and caller-owned stop predicates across local-search operators.

Flow (pseudocode):
1. Score the starting candidate.
2. Score one improving swap.
3. Request stopping before the next candidate.
4. Assert the returned incumbent is the completed improvement.

Important criteria:
- The initial candidate is always scored before polling the optional stop predicate.
- A stopped sweep returns only a candidate whose objective completed.

Inputs/Outputs:
- Input: deterministic keys, objective, and stop predicate.
- Output: assertions over incumbent retention and callback counts.
"""

import numpy as np
import pytest
import rko_solver.components.local_search.swap_ls as swap_module
from collections.abc import Callable
from rko_solver.components.local_search.farey_ls import farey_ls
from rko_solver.components.local_search.mirror_ls import mirror_ls
from rko_solver.components.local_search.nelder_mead_ls import nelder_mead_search
from rko_solver.components.local_search.rvnd import rvnd
from types import SimpleNamespace


def test_swap_search_returns_best_completed_candidate_when_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain an improving completed swap when the caller requests a stop.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replace the random stream with deterministic ordering.
    """

    def preserve_order(values: list[int]) -> None:
        """Keep the supplied gene order unchanged.

        Args:
            values (list[int]): Gene indices passed to the stream's shuffle operation.
        """

    def deterministic_rng() -> SimpleNamespace:
        """Return a stream that preserves the caller-provided order.

        Returns:
            SimpleNamespace: Object exposing the shuffle method required by the sweep.
        """
        return SimpleNamespace(shuffle=preserve_order)

    monkeypatch.setattr(swap_module.RandomStreams, "python_rng", deterministic_rng)
    keys = np.array([0.9, 0.1, 0.2])
    checks = 0
    evaluations: list[float] = []

    def cost(candidate: np.ndarray) -> float:
        """Score a candidate by its first coordinate.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            float: First coordinate of the candidate.
        """
        evaluations.append(float(candidate[0]))
        return float(candidate[0])

    def should_stop() -> bool:
        """Stop after one candidate has been examined.

        Returns:
            bool: Whether the next candidate should be skipped.
        """
        nonlocal checks
        checks += 1
        return checks > 1

    def decode(candidate: np.ndarray) -> np.ndarray:
        """Return the key vector unchanged.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            np.ndarray: The same candidate key vector.
        """
        return candidate

    result, value = swap_module.swap_ls(
        keys,
        decode,
        cost,
        rk_order=[0, 1, 2],
        should_stop=should_stop,
    )

    assert result[0] == 0.1
    assert value == 0.1
    assert evaluations == [0.9, 0.1]
    assert checks == 2


@pytest.mark.parametrize(
    "operator", [swap_module.swap_ls, mirror_ls, farey_ls, nelder_mead_search, rvnd]
)
def test_local_search_operators_stop_and_return_a_completed_candidate(
    operator: Callable[..., tuple[np.ndarray, float]],
) -> None:
    """Stop each operator after its documented initialization unit.

    Args:
        operator (Callable[..., tuple[np.ndarray, float]]): Local-search entry point.
    """
    keys = np.array([0.9, 0.1, 0.2])
    evaluations: list[np.ndarray] = []

    def decode(candidate: np.ndarray) -> np.ndarray:
        """Return candidate keys without changing their representation.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            np.ndarray: The candidate key vector.
        """
        return candidate

    def cost(candidate: np.ndarray) -> float:
        """Score and record one fully evaluated key vector.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            float: First coordinate of the candidate.
        """
        evaluations.append(candidate.copy())
        return float(candidate[0])

    def should_stop() -> bool:
        """Request cooperative stopping at the first polling point.

        Returns:
            bool: Always true for this stopping-boundary test.
        """
        return True

    result, value = operator(keys, decode, cost, should_stop=should_stop)

    assert evaluations
    assert value == min(float(candidate[0]) for candidate in evaluations)
    assert result[0] == value


def test_rvnd_forwards_stop_predicate_into_active_neighborhood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop the selected neighborhood and preserve its last completed incumbent.

    Args:
        monkeypatch (pytest.MonkeyPatch): Deterministic neighborhood selection.
    """

    def select_first(lower: int, upper: int) -> int:
        """Select the first available neighborhood.

        Args:
            lower (int): Inclusive lower index.
            upper (int): Inclusive upper index.

        Returns:
            int: First available index.
        """
        return lower

    def deterministic_rng() -> SimpleNamespace:
        """Select swap search and preserve its gene order.

        Returns:
            SimpleNamespace: Random-stream methods required by RVND and swap search.
        """
        return SimpleNamespace(randint=select_first, shuffle=preserve_order)

    def preserve_order(values: list[int]) -> None:
        """Keep swap indices in their original order.

        Args:
            values (list[int]): Gene indices to shuffle.
        """

    monkeypatch.setattr(swap_module.RandomStreams, "python_rng", deterministic_rng)
    keys = np.array([0.9, 0.1, 0.2])
    stop_checks = 0
    evaluations: list[float] = []

    def cost(candidate: np.ndarray) -> float:
        """Score a candidate by its first key coordinate.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            float: Candidate's first coordinate.
        """
        evaluations.append(float(candidate[0]))
        return float(candidate[0])

    def should_stop() -> bool:
        """Allow RVND dispatch, then stop before its first swap candidate.

        Returns:
            bool: Whether the active sweep should stop.
        """
        nonlocal stop_checks
        stop_checks += 1
        return stop_checks >= 2

    def decode(candidate: np.ndarray) -> np.ndarray:
        """Return the candidate keys unchanged.

        Args:
            candidate (np.ndarray): Candidate key vector.

        Returns:
            np.ndarray: The candidate key vector.
        """
        return candidate

    result, value = rvnd(keys, decode, cost, should_stop=should_stop)

    assert evaluations == [0.9, 0.9]
    assert result.tolist() == keys.tolist()
    assert value == 0.9
    assert stop_checks == 3
