"""Combinatorial benchmark problems (TSP, QAP, MDKP) with compiled objectives and valid bounds.

Objective:
- Provide seeded generators, Numba objectives for the native gate path, pure-Python costs for
  independent checks, and bounds that serve as gate references.

Technical approach:
- TSP: uniform cities in the unit square. The objective is the closed tour length of the order
  obtained by sorting the keys. The reference is the Held-Karp 1-tree lower bound.
- QAP: symmetric random flows and Manhattan distances on an integer grid. The keys are ranked
  into a facility-to-location assignment. The reference is the Gilmore-Lawler bound, whose
  assignment step is an O(n^3) Hungarian solver written here.
- MDKP: Chu-Beasley-style correlated profits and half-capacity constraints. Keys above 0.5
  select items. The objective is minus profit plus a linear capacity-excess penalty. The
  reference is the Lagrangian relaxation of the constraints, minimized by Polyak subgradient.

Flow (pseudocode):
1. Draw an instance from a seeded generator.
2. Compile an objective that closes over the instance arrays.
3. Compute a bound that every feasible or decoded solution respects.
4. The gate scores a key vector against the bound.

Important criteria:
- Every bound is valid: the TSP 1-tree never exceeds a tour, the Gilmore-Lawler bound never
  exceeds an assignment cost, and each Lagrangian value is an upper bound on feasible profit.
- Generators are deterministic functions of size and seed.

Inputs/Outputs:
- Input: sizes, seeds and instance arrays.
- Output: instance arrays, compiled objectives, pure-Python costs and bound values.
"""

from __future__ import annotations

import math
import numba
import numpy as np
from benchmarks.engines.tsp_problems import TspFamily
from benchmarks.engines.tsp_problems import TspInstance

MDKP_CONSTRAINTS = 5
MDKP_PENALTY = 100_000.0
MDKP_STEPS = 300
QAP_GRID = 10


def tsp_coordinates(n_cities: int, seed: int) -> np.ndarray:
    """Draw uniform city coordinates in the unit square.

    Args:
        n_cities (int): Number of cities, at least three.
        seed (int): Seed of the NumPy generator.

    Returns:
        np.ndarray: Array of shape `(n_cities, 2)`.

    Raises:
        ValueError: If there are fewer than three cities.
    """
    if n_cities < 3:
        raise ValueError("a tour needs at least three cities.")
    return np.random.default_rng(seed).random((n_cities, 2))


def tour_length(coordinates: np.ndarray, order: np.ndarray) -> float:
    """Return the closed Euclidean tour length of a visiting order.

    Args:
        coordinates (np.ndarray): City coordinates, one row per city.
        order (np.ndarray): Permutation of city indices.

    Returns:
        float: Sum of the edge lengths of the closed tour.
    """
    successor = np.roll(order, -1)
    steps = coordinates[order] - coordinates[successor]
    return float(np.sqrt((steps * steps).sum(axis=1)).sum())


def tsp_objective(coordinates: np.ndarray) -> object:
    """Compile the tour length of the order obtained by sorting the keys.

    Args:
        coordinates (np.ndarray): City coordinates, one row per city.

    Returns:
        object: Numba function mapping a key vector to the closed tour length.
    """
    xs = np.ascontiguousarray(coordinates[:, 0])
    ys = np.ascontiguousarray(coordinates[:, 1])

    @numba.njit
    def objective(keys: np.ndarray) -> float:
        n = keys.shape[0]
        order = np.argsort(keys)
        total = 0.0
        for rank in range(n):
            a = order[rank]
            b = order[(rank + 1) % n]
            total += math.hypot(xs[a] - xs[b], ys[a] - ys[b])
        return total

    return objective


def tsp_lower_bound(coordinates: np.ndarray) -> float:
    """Return the Held-Karp 1-tree lower bound of the instance.

    Args:
        coordinates (np.ndarray): City coordinates, one row per city.

    Returns:
        float: A value no greater than the optimal tour length.
    """
    return float(TspFamily.lower_bound(TspInstance("bound", coordinates)))


def rank_decode(keys: np.ndarray) -> np.ndarray:
    """Turn key values into a permutation of their ranks.

    Args:
        keys (np.ndarray): Key vector.

    Returns:
        np.ndarray: Integer permutation whose entry `i` is the rank of key `i`.
    """
    return np.argsort(np.argsort(keys))


def qap_matrices(n_facilities: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw a symmetric flow matrix and a Manhattan distance matrix.

    Args:
        n_facilities (int): Number of facilities and locations, at least two.
        seed (int): Seed of the NumPy generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: Flow and distance matrices, zero on the diagonal.

    Raises:
        ValueError: If there are fewer than two facilities.
    """
    if n_facilities < 2:
        raise ValueError("a QAP instance needs at least two facilities.")
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.integers(0, QAP_GRID, (n_facilities, n_facilities)), 1)
    flow = (upper + upper.T).astype(float)
    grid = rng.integers(0, QAP_GRID, (n_facilities, 2))
    spans = np.abs(grid[:, None, :] - grid[None, :, :]).sum(axis=2)
    return flow, spans.astype(float)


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


def qap_objective(flow: np.ndarray, dist: np.ndarray) -> object:
    """Compile the QAP cost of the assignment obtained by ranking the keys.

    Args:
        flow (np.ndarray): Flow between facilities.
        dist (np.ndarray): Distance between locations.

    Returns:
        object: Numba function mapping a key vector to the assignment cost.
    """
    flow_matrix = np.ascontiguousarray(flow)
    dist_matrix = np.ascontiguousarray(dist)

    @numba.njit
    def objective(keys: np.ndarray) -> float:
        n = keys.shape[0]
        order = np.argsort(keys)
        perm = np.empty(n, dtype=np.int64)
        for rank in range(n):
            perm[order[rank]] = rank
        total = 0.0
        for i in range(n):
            for j in range(n):
                total += flow_matrix[i, j] * dist_matrix[perm[i], perm[j]]
        return total

    return objective


class _Hungarian:
    """Hold the potentials and matching of the Jonker-Volgenant assignment solver.

    Responsibilities:
    - Track row and column potentials, the row owning each column, and the predecessor path.
    - Run one row augmentation: scan reduced costs, shift potentials, then flip the path.

    Attributes:
        cost (np.ndarray): Square cost matrix.
        row_pot (np.ndarray): One-based row potentials.
        col_pot (np.ndarray): One-based column potentials; `col_pot[0]` is minus the optimum.
        owner (np.ndarray): One-based row matched to each column, zero when free.
        way (np.ndarray): Predecessor column on the alternating path of each column.
    """

    def __init__(self, cost: np.ndarray) -> None:
        """Allocate zeroed potentials and an empty matching.

        Args:
            cost (np.ndarray): Square cost matrix.
        """
        size = cost.shape[0]
        self.cost = cost
        self.row_pot = np.zeros(size + 1)
        self.col_pot = np.zeros(size + 1)
        self.owner = np.zeros(size + 1, dtype=np.int64)
        self.way = np.zeros(size + 1, dtype=np.int64)

    def augment_row(self, row: int) -> None:
        """Match one more row by a shortest augmenting path from the free column zero.

        Args:
            row (int): One-based row to match.
        """
        size = self.cost.shape[0]
        self.owner[0] = row
        col = 0
        slack = np.full(size + 1, np.inf)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[col] = True
            delta, col = self._scan(int(self.owner[col]), col, used, slack)
            self._shift(delta, used, slack)
            if self.owner[col] == 0:
                break
        while col != 0:
            prev = self.way[col]
            self.owner[col] = self.owner[prev]
            col = prev

    def _scan(
        self, current: int, col: int, used: np.ndarray, slack: np.ndarray
    ) -> tuple[float, int]:
        """Relax the reduced costs of the matched row and pick the cheapest unused column.

        Args:
            current (int): One-based row matched to the last visited column.
            col (int): Last visited column.
            used (np.ndarray): Boolean mask of visited columns.
            slack (np.ndarray): Smallest reduced cost seen per column; updated in place.

        Returns:
            tuple[float, int]: Minimum slack over unused columns and the column attaining it.
        """
        delta = np.inf
        nxt = 0
        for other in range(1, self.cost.shape[0] + 1):
            if not used[other]:
                reduced = (
                    self.cost[current - 1, other - 1] - self.row_pot[current] - self.col_pot[other]
                )
                if reduced < slack[other]:
                    slack[other] = reduced
                    self.way[other] = col
                if slack[other] < delta:
                    delta = slack[other]
                    nxt = other
        return float(delta), nxt

    def _shift(self, delta: float, used: np.ndarray, slack: np.ndarray) -> None:
        """Apply one dual step: move potentials of visited columns and reduce the open slacks.

        Args:
            delta (float): Dual step size.
            used (np.ndarray): Boolean mask of visited columns.
            slack (np.ndarray): Open-column slacks, updated in place.
        """
        for other in range(used.shape[0]):
            if used[other]:
                self.row_pot[self.owner[other]] += delta
                self.col_pot[other] -= delta
            else:
                slack[other] -= delta


def hungarian(cost: np.ndarray) -> float:
    """Return the minimum cost of a perfect assignment (Jonker-Volgenant potentials).

    Args:
        cost (np.ndarray): Square cost matrix.

    Returns:
        float: Minimum total cost over all permutations.
    """
    solver = _Hungarian(cost)
    for row in range(1, cost.shape[0] + 1):
        solver.augment_row(row)
    return float(-solver.col_pot[0])


def qap_gilmore_lawler(flow: np.ndarray, dist: np.ndarray) -> float:
    """Return the Gilmore-Lawler lower bound of a QAP instance.

    Args:
        flow (np.ndarray): Flow between facilities.
        dist (np.ndarray): Distance between locations.

    Returns:
        float: Minimum assignment cost of the per-pair rearrangement costs, which never
            exceeds the optimal QAP cost.
    """
    size = flow.shape[0]
    costs = np.zeros((size, size))
    for i in range(size):
        row = np.sort(np.delete(flow[i], i))
        for j in range(size):
            column = np.sort(np.delete(dist[j], j))[::-1]
            costs[i, j] = float(row @ column)
    return hungarian(costs)


def mdkp_data(
    n_items: int, n_constraints: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw correlated profits, weights and half-sum capacities.

    Args:
        n_items (int): Number of items, at least two.
        n_constraints (int): Number of knapsack constraints, at least one.
        seed (int): Seed of the NumPy generator.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Profits `(n,)`, weights `(m, n)` and
            capacities `(m,)`.

    Raises:
        ValueError: If a size is too small.
    """
    if n_items < 2 or n_constraints < 1:
        raise ValueError("MDKP needs at least two items and one constraint.")
    rng = np.random.default_rng(seed)
    weights = rng.integers(1, 1001, (n_constraints, n_items)).astype(float)
    capacities = np.floor(weights.sum(axis=1) / 2.0)
    profits = np.floor(weights.sum(axis=0) / n_constraints + rng.uniform(0.0, 500.0, n_items))
    return profits, weights, capacities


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


def mdkp_objective(profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray) -> object:
    """Compile the penalized cost of the selection encoded by the keys (key above 0.5 selects).

    Args:
        profits (np.ndarray): Item profits.
        weights (np.ndarray): Constraint weights, one row per constraint.
        capacities (np.ndarray): Constraint capacities.

    Returns:
        object: Numba function mapping a key vector to the penalized cost.
    """
    profit_vector = np.ascontiguousarray(profits)
    weight_matrix = np.ascontiguousarray(weights)
    capacity_vector = np.ascontiguousarray(capacities)
    n_constraints = weight_matrix.shape[0]
    penalty = MDKP_PENALTY

    @numba.njit
    def objective(keys: np.ndarray) -> float:
        n = keys.shape[0]
        load = np.zeros(n_constraints)
        gained = 0.0
        for item in range(n):
            if keys[item] > 0.5:
                gained += profit_vector[item]
                for row in range(n_constraints):
                    load[row] += weight_matrix[row, item]
        excess = 0.0
        for row in range(n_constraints):
            if load[row] > capacity_vector[row]:
                excess += load[row] - capacity_vector[row]
        return penalty * excess - gained

    return objective


def mdkp_upper_bound(
    profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray, steps: int = MDKP_STEPS
) -> float:
    """Return the best Lagrangian upper bound found by Polyak subgradient steps.

    Args:
        profits (np.ndarray): Item profits.
        weights (np.ndarray): Constraint weights, one row per constraint.
        capacities (np.ndarray): Constraint capacities.
        steps (int): Subgradient iterations.

    Returns:
        float: Minimum over the iterates of the Lagrangian value, which upper-bounds the optimum
            for every nonnegative multiplier vector.
    """
    multipliers = np.zeros(weights.shape[0])
    target = _greedy_profit(profits, weights, capacities)
    scale = 2.0
    best = np.inf
    stalled = 0
    for _ in range(steps):
        reduced = profits - multipliers @ weights
        chosen = reduced > 0.0
        value = float(multipliers @ capacities + np.maximum(reduced, 0.0).sum())
        if value < best:
            best = value
            stalled = 0
        else:
            stalled += 1
            if stalled >= 10:
                scale *= 0.5
                stalled = 0
        gradient = capacities - weights @ chosen.astype(float)
        norm = float(gradient @ gradient)
        if norm == 0.0 or value <= target:
            break
        step = scale * (value - target) / norm
        multipliers = np.maximum(0.0, multipliers - step * gradient)
    return best


def _greedy_profit(profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray) -> float:
    """Return the profit of a feasible greedy selection by profit density.

    Args:
        profits (np.ndarray): Item profits.
        weights (np.ndarray): Constraint weights, one row per constraint.
        capacities (np.ndarray): Constraint capacities.

    Returns:
        float: Profit of the greedy feasible selection, a lower bound on the optimum.
    """
    density = profits / weights.sum(axis=0)
    load = np.zeros(weights.shape[0])
    total = 0.0
    for item in np.argsort(-density):
        trial = load + weights[:, item]
        if np.all(trial <= capacities):
            load = trial
            total += float(profits[item])
    return total
