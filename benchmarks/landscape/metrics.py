"""Read-only random-key metrics and exact decoded phenotype distance oracles (#190).

Objective:
- Provide exact, deterministic key-space distance functions and domain-specific phenotype
  distance oracles for diagnostic evaluation and counterexample verification.

Technical approach:
- Keep all key vectors immutable; stable tie breaking uses `(key, index)` matching Rust
  `sort_by` semantics.
- Handle degenerate inputs (`n < 2`, zero norms, empty sets) explicitly with documented
  fallbacks rather than NaNs or exceptions.

Flow (pseudocode):
1. Compute candidate key-space distances (`norm_l2`, `manhattan`, `raw_cosine`, `kendall_rank`,
   `threshold_hamming`).
2. Decode phenotypes (`tsp`, `mdkp`, `qap`, `continuous`) and compute exact oracle distances.

Important criteria:
- Never mutate or normalize the search keys themselves.
- Symmetric TSP phenotype canonicalizes tour reversal and cyclic rotation via undirected edges.

Inputs/Outputs:
- Input: equal-length sequences of random keys in `[0, 1)` and problem-specific decoders.
- Output: finite distance values in `[0, 1]` (or `None` when raw cosine is undefined).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def norm_l2(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dimension-normalized Euclidean distance `sqrt(sum((a_i - b_i)^2) / n)`.

    Args:
        a (Sequence[float]): First random-key vector.
        b (Sequence[float]): Second random-key vector.

    Returns:
        float: Normalized L2 distance, or 0.0 when empty.
    """
    n = len(a)
    if n == 0:
        return 0.0
    sq = sum((x - y) * (x - y) for x, y in zip(a, b, strict=True))
    return math.sqrt(sq / n)


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dimension-normalized Manhattan distance `sum(|a_i - b_i|) / n`.

    Args:
        a (Sequence[float]): First random-key vector.
        b (Sequence[float]): Second random-key vector.

    Returns:
        float: Mean absolute difference, or 0.0 when empty.
    """
    n = len(a)
    if n == 0:
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / n


def raw_cosine_dissimilarity(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Compute raw cosine dissimilarity `1 - dot(a, b) / (||a|| ||b||)`.

    Args:
        a (Sequence[float]): First random-key vector.
        b (Sequence[float]): Second random-key vector.

    Returns:
        float | None: Dissimilarity in `[0, 2]`, or `None` when either vector has zero norm.
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return None
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


def stable_sort_order(keys: Sequence[float]) -> tuple[int, ...]:
    """Return the stable ascending sort-order permutation of `keys`.

    Args:
        keys (Sequence[float]): Random-key vector.

    Returns:
        tuple[int, ...]: Indices sorted by `(key, index)`.
    """
    return tuple(sorted(range(len(keys)), key=lambda idx: (keys[idx], idx)))


def _ranks_from_order(order: Sequence[int]) -> list[int]:
    """Invert a permutation into per-index rank positions.

    Args:
        order (Sequence[int]): Permutation of `0..n-1`.

    Returns:
        list[int]: `rank[item] = position`.
    """
    ranks = [0] * len(order)
    for pos, item in enumerate(order):
        ranks[item] = pos
    return ranks


def kendall_rank_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute normalized Kendall tau inversion distance between stable sort orders.

    Args:
        a (Sequence[float]): First random-key vector.
        b (Sequence[float]): Second random-key vector.

    Returns:
        float: Fraction of discordant pairs in `[0, 1]`, or `0.0` for `n < 2`.
    """
    n = len(a)
    if n < 2:
        return 0.0
    ra = _ranks_from_order(stable_sort_order(a))
    rb = _ranks_from_order(stable_sort_order(b))
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (ra[i] < ra[j]) != (rb[i] < rb[j]):
                inv += 1
    return inv / (n * (n - 1) / 2.0)


def threshold_signature(keys: Sequence[float], cutoff: float = 0.5) -> tuple[int, ...]:
    """Map random keys to a binary threshold signature `1 if k >= cutoff else 0`.

    Args:
        keys (Sequence[float]): Random-key vector.
        cutoff (float): Threshold value.

    Returns:
        tuple[int, ...]: Binary signature tuple.
    """
    return tuple(1 if value >= cutoff else 0 for value in keys)


def threshold_hamming(a: Sequence[float], b: Sequence[float], cutoff: float = 0.5) -> float:
    """Compute Hamming fraction between binary threshold signatures.

    Args:
        a (Sequence[float]): First random-key vector.
        b (Sequence[float]): Second random-key vector.
        cutoff (float): Threshold cutoff.

    Returns:
        float: Fraction of disagreeing bits in `[0, 1]`, or `0.0` when empty.
    """
    n = len(a)
    if n == 0:
        return 0.0
    sa = threshold_signature(a, cutoff)
    sb = threshold_signature(b, cutoff)
    return sum(1 for x, y in zip(sa, sb, strict=True) if x != y) / n


def binary_jaccard_distance(a: Sequence[int], b: Sequence[int]) -> float:
    """Compute Jaccard distance between two binary selection vectors.

    Args:
        a (Sequence[int]): First 0/1 selection vector.
        b (Sequence[int]): Second 0/1 selection vector.

    Returns:
        float: `1 - |A & B| / |A | B|`, with `0.0` when both sets are empty.
    """
    inter = sum(1 for x, y in zip(a, b, strict=True) if x and y)
    union = sum(1 for x, y in zip(a, b, strict=True) if x or y)
    return 0.0 if union == 0 else 1.0 - inter / union


def tsp_edge_set(tour: Sequence[int]) -> frozenset[tuple[int, int]]:
    """Canonicalize a symmetric TSP tour into its undirected cyclic edge set.

    Args:
        tour (Sequence[int]): Permutation of city indices.

    Returns:
        frozenset[tuple[int, int]]: Undirected `(min(u, v), max(u, v))` edges.
    """
    n = len(tour)
    if n < 2:
        return frozenset()
    edges: set[tuple[int, int]] = set()
    for i in range(n):
        u = tour[i]
        v = tour[(i + 1) % n]
        edges.add((u, v) if u < v else (v, u))
    return frozenset(edges)


def tsp_phenotype_distance(tour_a: Sequence[int], tour_b: Sequence[int]) -> float:
    """Compute symmetric cyclic edge-set Jaccard distance between two TSP tours.

    Args:
        tour_a (Sequence[int]): First tour permutation.
        tour_b (Sequence[int]): Second tour permutation.

    Returns:
        float: Edge-set Jaccard distance in `[0, 1]`, invariant to reversal and rotation.
    """
    ea = tsp_edge_set(tour_a)
    eb = tsp_edge_set(tour_b)
    union = len(ea | eb)
    return 0.0 if union == 0 else 1.0 - len(ea & eb) / union


def qap_phenotype_distance(perm_a: Sequence[int], perm_b: Sequence[int]) -> float:
    """Compute normalized assignment Hamming distance between two QAP permutations.

    Args:
        perm_a (Sequence[int]): First facility assignment permutation.
        perm_b (Sequence[int]): Second facility assignment permutation.

    Returns:
        float: Fraction of positions with differing facility assignments.
    """
    n = len(perm_a)
    if n == 0:
        return 0.0
    return sum(1 for x, y in zip(perm_a, perm_b, strict=True) if x != y) / n
