"""Mirror-based local search.

Objective:
- Intensify a solution by applying complementary transformations to selected genes.

Technical approach:
- Evaluate mirrored candidates in randomized order using sequential or fixed-base acceptance.
- Poll an optional caller-owned cooperative stop predicate before each candidate.

Flow (pseudocode):
1. Define the order of indices to explore.
2. Generate candidates by mirroring each current gene.
3. Stop before a candidate when requested, retaining the best completed solution.
4. Update the best solution according to strategy.

Important criteria:
- Handle minimum threshold to avoid near-zero values.
- A stopped sweep returns only candidates whose objective completed.
- Reference: docs/references.md, section mirror-local-search

Inputs/Outputs:
- Input: key vector, decoder/cost callbacks, strategy, optional gene order and stop predicate.
- Output: best completed key vector and resulting cost.
"""

import numpy as np
from ..random_streams import RandomStreams
from collections.abc import Callable
from typing import Any


def mirror_ls(
    keys: np.ndarray,
    decoder: Callable[[np.ndarray], Any],
    cost: Callable[[Any], float],
    strategy: int = 2,
    rk_order: list[int] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, float]:
    """Search mirrored genes and retain the best completed candidate.

    Args:
        keys (np.ndarray): Key vector of the current solution.
        decoder (Callable[[np.ndarray], Any]): Solution decoding function.
        cost (Callable[[Any], float]): Objective function over the decoded solution.
        strategy (int): Sweep policy (1: sequential acceptance; 2: fixed-base best).
        rk_order (list[int] | None): Optional base indices, copied and shuffled for the sweep.
        should_stop (Callable[[], bool] | None): Optional cooperative stop predicate.

    Returns:
        tuple[np.ndarray, float]: Best completed key vector and corresponding cost.

    Raises:
        ValueError: When required by external domain validation.
        Exception: If the decoder, objective or stop predicate raises.
    """
    random = RandomStreams.python_rng()
    n = len(keys)
    if n == 0:
        return keys, cost(decoder(keys))

    order = list(range(n)) if rk_order is None else list(rk_order)
    random.shuffle(order)

    current = keys.copy()
    current_cost = cost(decoder(current))
    best = current.copy()
    best_cost = current_cost

    if strategy == 1:
        for i in range(n):
            if should_stop is not None and should_stop():
                return best, best_cost
            candidate = best.copy()
            idx = order[i]
            if candidate[idx] > 0.00001:
                candidate[idx] = 1.0 - candidate[idx]
            else:
                candidate[idx] = 0.99999

            candidate_cost = cost(decoder(candidate))
            if candidate_cost < best_cost:
                best = candidate
                best_cost = candidate_cost
        return best, best_cost

    improved = False
    for i in range(n):
        if should_stop is not None and should_stop():
            return best, best_cost
        candidate = current.copy()
        idx = order[i]
        if candidate[idx] > 0.00001:
            candidate[idx] = 1.0 - candidate[idx]
        else:
            candidate[idx] = 0.99999

        candidate_cost = cost(decoder(candidate))
        if candidate_cost < best_cost:
            best = candidate
            best_cost = candidate_cost
            improved = True

    if improved:
        return best, best_cost
    return current, current_cost
