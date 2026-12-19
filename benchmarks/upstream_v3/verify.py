"""Independent decoding and objective verification of returned random-key solutions.

Objective:
- Recompute the solution and the objective of every returned key vector in Python, without
  reusing any C++ or Rust code, so that reported objectives are checked rather than trusted.

Technical approach:
- TSP: rounded Euclidean distances (TSPLIB EUC_2D). The upstream decoder is reproduced as
  cheapest insertion over the three smallest keys, with strict improvement and first-index ties;
  the repository decoder is reproduced as the tour of keys sorted by value.
- KP: keys above 0.5 select items. The upstream objective adds a fixed penalty of profit sum plus
  one and the capacity excess when infeasible; the repository objective adds 100000 times the
  excess. Both return the negated profit for feasible selections.
- A verdict records feasibility, the recomputed quality, the reported objective and whether they
  agree within a tolerance.

Flow (pseudocode):
1. Parse the instance from the TSPLIB coordinates or the KP text format.
2. Decode the keys with the matching decoder.
3. Check that the TSP order is a permutation, or that the KP selection is feasible.
4. Recompute the objective and compare it with the reported value.

Important criteria:
- Upstream float32 insertion costs are not emulated: TSP distances are integers, so every
  insertion cost is exact in both precisions.
- Ties in the key sort are broken by index; upstream uses an unstable sort, so an exact key tie
  is the one case where an independent decode may pick a different but equal-keyed order.

Inputs/Outputs:
- Input: key vectors, reported objectives and instance data.
- Output: `Verdict` records with feasibility, recomputed value and consistency flags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KNAPSACK_PENALTY = 100_000.0
TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class KnapsackData:
    """A 0/1 knapsack instance in the repository and upstream text format.

    Attributes:
        profits (tuple[int, ...]): Profit of each item.
        weights (tuple[int, ...]): Weight of each item.
        capacity (int): Knapsack capacity.
    """

    profits: tuple[int, ...]
    weights: tuple[int, ...]
    capacity: int


@dataclass(frozen=True, slots=True)
class Verdict:
    """Outcome of verifying one returned solution.

    Attributes:
        feasible (bool): Whether the decoded solution satisfies every constraint.
        recomputed (float): Objective recomputed from the keys with the matching decoder.
        reported (float): Objective the engine reported.
        consistent (bool): Whether the recomputed and reported objectives agree.
        value (float): Problem quality: tour length for TSP, selected profit for KP.
    """

    feasible: bool
    recomputed: float
    reported: float
    consistent: bool
    value: float


def rounded_distance(first: tuple[float, float], second: tuple[float, float]) -> int:
    """Return the TSPLIB EUC_2D distance between two points.

    Args:
        first (tuple[float, float]): Coordinates of the first point.
        second (tuple[float, float]): Coordinates of the second point.

    Returns:
        int: Euclidean distance rounded to the nearest integer, halves upwards.
    """
    dx = first[0] - second[0]
    dy = first[1] - second[1]
    return math.floor(math.sqrt(dx * dx + dy * dy) + 0.5)


def distance_matrix(coordinates: list[tuple[float, float]]) -> list[list[int]]:
    """Return the full symmetric matrix of rounded distances.

    Args:
        coordinates (list[tuple[float, float]]): City coordinates in instance order.

    Returns:
        list[list[int]]: Square matrix with `matrix[i][j]` the rounded distance of cities i and j.
    """
    return [[rounded_distance(a, b) for b in coordinates] for a in coordinates]


def parse_tsplib_coordinates(text: str) -> list[tuple[float, float]]:
    """Read the coordinates of a TSPLIB file that uses `NODE_COORD_SECTION`.

    Args:
        text (str): Full text of the TSPLIB instance.

    Returns:
        list[tuple[float, float]]: Coordinates in file order.

    Raises:
        ValueError: If the section is missing or a coordinate line is malformed.
    """
    lines = text.splitlines()
    try:
        start = lines.index("NODE_COORD_SECTION") + 1
    except ValueError as missing:
        raise ValueError("TSPLIB file has no NODE_COORD_SECTION") from missing
    coordinates: list[tuple[float, float]] = []
    for line in lines[start:]:
        if line.strip() == "EOF":
            break
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"malformed coordinate line: {line!r}")
        coordinates.append((float(fields[1]), float(fields[2])))
    if not coordinates:
        raise ValueError("TSPLIB file has no coordinates")
    return coordinates


def tour_length(tour: list[int], matrix: list[list[int]]) -> int:
    """Return the length of a closed tour.

    Args:
        tour (list[int]): Visiting order of the cities.
        matrix (list[list[int]]): Rounded distance matrix.

    Returns:
        int: Sum of the rounded distances along the closed tour.
    """
    return sum(matrix[tour[index]][tour[(index + 1) % len(tour)]] for index in range(len(tour)))


def decode_key_order(keys: tuple[float, ...]) -> list[int]:
    """Decode keys with the repository TSP decoder: cities sorted by key, ties by index.

    Args:
        keys (tuple[float, ...]): Random keys, one per city.

    Returns:
        list[int]: Visiting order.
    """
    return sorted(range(len(keys)), key=lambda city: (keys[city], city))


def decode_cheapest_insertion(keys: tuple[float, ...], matrix: list[list[int]]) -> list[int]:
    """Decode keys with the upstream RKO C++ 3.0 TSP decoder: cheapest insertion.

    The three smallest keys start a partial tour; each following city, in key order, is inserted
    at the position of smallest cost increase, first position winning ties.

    Args:
        keys (tuple[float, ...]): Random keys, one per city; at least three.
        matrix (list[list[int]]): Rounded distance matrix.

    Returns:
        list[int]: Complete visiting order.

    Raises:
        ValueError: If fewer than three keys are given.
    """
    if len(keys) < 3:
        raise ValueError("cheapest insertion needs at least three cities")
    ordered = decode_key_order(keys)
    tour = ordered[:3]
    for city in ordered[3:]:
        best_position = 0
        best_cost = math.inf
        for position in range(len(tour)):
            successor = tour[(position + 1) % len(tour)]
            current = tour[position]
            increase = matrix[current][city] + matrix[city][successor] - matrix[current][successor]
            if increase < best_cost:
                best_cost = increase
                best_position = position
        tour.insert(best_position + 1, city)
    return tour


def _is_permutation(tour: list[int], size: int) -> bool:
    """Tell whether a tour visits every city exactly once.

    Args:
        tour (list[int]): Candidate visiting order.
        size (int): Number of cities.

    Returns:
        bool: True when the tour is a permutation of 0..size-1.
    """
    return sorted(tour) == list(range(size))


def _verdict(feasible: bool, recomputed: float, reported: float, value: float) -> Verdict:
    """Build a verdict, marking consistency within the shared tolerance.

    Args:
        feasible (bool): Feasibility of the decoded solution.
        recomputed (float): Objective recomputed in Python.
        reported (float): Objective reported by the engine.
        value (float): Problem quality of the decoded solution.

    Returns:
        Verdict: The verdict with consistency computed from the two objectives.
    """
    scale = max(1.0, abs(recomputed))
    consistent = abs(recomputed - reported) <= TOLERANCE * scale
    return Verdict(feasible, recomputed, reported, consistent, value)


def verify_tsp_cheapest_insertion(
    keys: tuple[float, ...], reported: float, matrix: list[list[int]]
) -> Verdict:
    """Verify a TSP solution returned by the upstream decoder.

    Args:
        keys (tuple[float, ...]): Best random keys reported by upstream.
        reported (float): Objective reported by upstream.
        matrix (list[list[int]]): Rounded distance matrix of the instance.

    Returns:
        Verdict: Feasibility (permutation), recomputed tour length and consistency.
    """
    tour = decode_cheapest_insertion(keys, matrix)
    feasible = _is_permutation(tour, len(matrix))
    length = float(tour_length(tour, matrix))
    return _verdict(feasible, length, reported, length)


def verify_tsp_key_order(
    keys: tuple[float, ...], reported: float, matrix: list[list[int]]
) -> Verdict:
    """Verify a TSP solution returned by the repository decoder (keys sorted into a tour).

    Args:
        keys (tuple[float, ...]): Best random keys returned by the engine.
        reported (float): Objective returned by the engine.
        matrix (list[list[int]]): Rounded distance matrix of the instance.

    Returns:
        Verdict: Feasibility (permutation), recomputed tour length and consistency.
    """
    tour = decode_key_order(keys)
    feasible = _is_permutation(tour, len(matrix))
    length = float(tour_length(tour, matrix))
    return _verdict(feasible, length, reported, length)


def parse_knapsack(text: str) -> KnapsackData:
    """Read a knapsack instance: item count, capacity, then profit and weight per item.

    Args:
        text (str): Full text of the instance.

    Returns:
        KnapsackData: Parsed profits, weights and capacity.

    Raises:
        ValueError: If the header or any item pair is missing or not an integer.
    """
    numbers = [int(token) for token in text.split()]
    if len(numbers) < 2:
        raise ValueError("knapsack header needs the item count and the capacity")
    count, capacity = numbers[0], numbers[1]
    if len(numbers) != 2 + 2 * count:
        raise ValueError(f"expected {2 + 2 * count} numbers, found {len(numbers)}")
    profits = tuple(numbers[2 + 2 * item] for item in range(count))
    weights = tuple(numbers[3 + 2 * item] for item in range(count))
    return KnapsackData(profits, weights, capacity)


def _selection(keys: tuple[float, ...]) -> list[bool]:
    """Return the item selection encoded by keys: a key above 0.5 selects its item.

    Args:
        keys (tuple[float, ...]): Random keys, one per item.

    Returns:
        list[bool]: Selection flags in item order.
    """
    return [key > 0.5 for key in keys]


def verify_kp_upstream(keys: tuple[float, ...], reported: float, data: KnapsackData) -> Verdict:
    """Verify a knapsack solution returned by the upstream decoder.

    Args:
        keys (tuple[float, ...]): Best random keys reported by upstream.
        reported (float): Objective reported by upstream (negated profit plus penalties).
        data (KnapsackData): Instance the keys were decoded against.

    Returns:
        Verdict: Feasibility, recomputed upstream objective, selected profit and consistency.
    """
    chosen = _selection(keys)
    profit = sum(p for p, flag in zip(data.profits, chosen, strict=True) if flag)
    weight = sum(w for w, flag in zip(data.weights, chosen, strict=True) if flag)
    feasible = weight <= data.capacity
    penalty = 0
    if not feasible:
        penalty = (sum(data.profits) + 1) + (weight - data.capacity)
    recomputed = float(-profit + penalty)
    return _verdict(feasible, recomputed, reported, float(profit))


def verify_kp_engine(keys: tuple[float, ...], reported: float, data: KnapsackData) -> Verdict:
    """Verify a knapsack solution returned by the repository engine.

    Args:
        keys (tuple[float, ...]): Best random keys returned by the engine.
        reported (float): Penalized objective returned by the engine.
        data (KnapsackData): Instance the keys were decoded against.

    Returns:
        Verdict: Feasibility, recomputed penalized objective, selected profit and consistency.
    """
    chosen = _selection(keys)
    profit = sum(p for p, flag in zip(data.profits, chosen, strict=True) if flag)
    weight = sum(w for w, flag in zip(data.weights, chosen, strict=True) if flag)
    feasible = weight <= data.capacity
    recomputed = KNAPSACK_PENALTY * max(0, weight - data.capacity) - profit
    return _verdict(feasible, float(recomputed), reported, float(profit))
