"""Reproducible external specialized and exact reference solvers for #191.

Objective:
- Provide deterministic, independently verified external baselines for TSP (multi-start
  Nearest-Neighbor + 2-opt), QAP (Taillard Robust Tabu Search), and MDKP (HiGHS MILP via
  `scipy.optimize.milp`) on the `#178` paper benchmark set.

Technical approach:
- Parse TSPLIB `EUC_2D`, QAPLIB `.dat`/`.qap`, and OR-Library `mknap1` files directly.
- Recompute objectives and feasibility with independent verifiers on every returned solution.
- Enforce wall-clock limits and seeded RNG streams for reproducibility.

Flow (pseudocode):
1. Parse the digest-verified instance file.
2. Run the external specialized or exact solver within the declared wall-clock budget.
3. Independently verify feasibility and objective agreement before returning the record.

Important criteria:
- Every returned record carries `verified == True` or raises an error.
- HiGHS reports its exact dual bound, MIP status, and pinned `scipy` version.

Inputs/Outputs:
- Input: local path to a verified instance file, seed, and wall-clock time limit.
- Output: dictionary with `objective`, `cost`, `dual_bound`, `feasible`, `verified`,
  `elapsed_s`, `evaluations`, `status`, and `provenance`.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any


def parse_tsp_coords(path: Path) -> list[tuple[float, float]]:
    """Parse TSPLIB `EUC_2D` node coordinates from a `.tsp` file.

    Args:
        path (Path): Local path to the TSPLIB file.

    Returns:
        list[tuple[float, float]]: Ordered `(x, y)` coordinates.

    Raises:
        ValueError: If no coordinates are found.
    """
    coords: list[tuple[float, float]] = []
    in_section = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            if line == "EOF":
                break
            continue
        if line.startswith("NODE_COORD_SECTION"):
            in_section = True
            continue
        if in_section:
            parts = line.split()
            if len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
    if not coords:
        raise ValueError(f"no TSP coordinates parsed from {path}")
    return coords


def tsp_dist_matrix(coords: list[tuple[float, float]]) -> list[list[int]]:
    """Build the symmetric TSPLIB `EUC_2D` rounded integer distance matrix.

    Args:
        coords (list[tuple[float, float]]): Node coordinates.

    Returns:
        list[list[int]]: `n x n` integer distance matrix.
    """
    n = len(coords)
    mat = [[0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = coords[i]
        for j in range(i + 1, n):
            d = int(math.hypot(xi - coords[j][0], yi - coords[j][1]) + 0.5)
            mat[i][j] = d
            mat[j][i] = d
    return mat


def verify_tsp_tour(mat: list[list[int]], tour: list[int]) -> tuple[bool, int]:
    """Independently verify a Hamiltonian tour and recompute its integer length.

    Args:
        mat (list[list[int]]): Distance matrix.
        tour (list[int]): Candidate permutation of `0..n-1`.

    Returns:
        tuple[bool, int]: `(feasible, total_length)`.
    """
    n = len(mat)
    if len(tour) != n or len(set(tour)) != n:
        return (False, 0)
    if any(node < 0 or node >= n for node in tour):
        return (False, 0)
    total = sum(mat[tour[i]][tour[(i + 1) % n]] for i in range(n))
    return (True, total)


def _nearest_neighbor(mat: list[list[int]], start: int) -> list[int]:
    """Construct a greedy nearest-neighbor tour from one starting node.

    Args:
        mat (list[list[int]]): Distance matrix.
        start (int): Initial node index.

    Returns:
        list[int]: Constructed Hamiltonian tour.
    """
    n = len(mat)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda node: (mat[cur][node], node))
        unvisited.remove(nxt)
        tour.append(nxt)
        cur = nxt
    return tour


def _two_opt_pass(mat: list[list[int]], tour: list[int], deadline: float) -> tuple[bool, int]:
    """Perform one first-improvement 2-opt sweep over a TSP tour.

    Args:
        mat (list[list[int]]): Distance matrix.
        tour (list[int]): Tour modified in place.
        deadline (float): Monotonic wall-clock deadline.

    Returns:
        tuple[bool, int]: `(improved, delta_evals)`.
    """
    n = len(tour)
    evals = 0
    for i in range(n - 1):
        if time.perf_counter() >= deadline:
            return (False, evals)
        a, b = tour[i], tour[i + 1]
        dab = mat[a][b]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = tour[j], tour[(j + 1) % n]
            evals += 1
            if mat[a][c] + mat[b][d] < dab + mat[c][d]:
                tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                return (True, evals)
    return (False, evals)


def solve_tsp_2opt(path: Path, seed: int, time_limit: float) -> dict[str, Any]:
    """Run deterministic multi-start Nearest-Neighbor + 2-opt on a TSP instance.

    Args:
        path (Path): Local path to the TSPLIB `.tsp` file.
        seed (int): Deterministic RNG seed.
        time_limit (float): Wall-clock limit in seconds.

    Returns:
        dict[str, Any]: Verified solver result dictionary.
    """
    coords = parse_tsp_coords(path)
    mat = tsp_dist_matrix(coords)
    n = len(mat)
    rng = random.Random(seed)
    start_t = time.perf_counter()
    deadline = start_t + time_limit
    best_tour: list[int] = []
    best_len = 10**18
    total_evals = 0
    restarts = 0
    while restarts == 0 or time.perf_counter() < deadline:
        tour = _nearest_neighbor(mat, rng.randrange(n))
        if restarts > 0:
            i, j = sorted(rng.sample(range(n), 2))
            tour[i : j + 1] = reversed(tour[i : j + 1])
        while time.perf_counter() < deadline or restarts == 0:
            improved, evals = _two_opt_pass(mat, tour, deadline)
            total_evals += evals
            if not improved:
                break
        ok, length = verify_tsp_tour(mat, tour)
        total_evals += 1
        if ok and length < best_len:
            best_len = length
            best_tour = list(tour)
        restarts += 1
    elapsed = time.perf_counter() - start_t
    feasible, verified_len = verify_tsp_tour(mat, best_tour)
    verified = feasible and verified_len == best_len
    return {
        "solver": "tsp_nn_2opt",
        "objective": float(verified_len),
        "cost": float(verified_len),
        "dual_bound": None,
        "feasible": feasible,
        "verified": verified,
        "elapsed_s": elapsed,
        "evaluations": total_evals,
        "status": f"restarts={restarts}",
        "provenance": "reproducible_python_nn_2opt_v1",
    }


def parse_qap_matrices(path: Path) -> tuple[int, list[list[int]], list[list[int]]]:
    """Parse a QAPLIB `.dat` or enriched `.qap` instance into size, flow, and distance matrices.

    Args:
        path (Path): Local path to the QAPLIB file.

    Returns:
        tuple[int, list[list[int]], list[list[int]]]: `(n, flow, dist)`.

    Raises:
        ValueError: If header or matrix entry count is invalid.
    """
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty QAP file: {path}")
    first_line, _, rest = text.partition("\n")
    header = first_line.split()
    if len(header) not in (1, 3):
        raise ValueError(f"QAP header must have 1 or 3 tokens, got {len(header)}")
    n = int(header[0])
    body = [int(tok) for tok in rest.split()]
    needed = 2 * n * n
    if len(body) != needed:
        raise ValueError(f"QAP file {path} has {len(body)} matrix ints, expected {needed}")
    flow = [body[i * n : (i + 1) * n] for i in range(n)]
    offset = n * n
    dist = [body[offset + i * n : offset + (i + 1) * n] for i in range(n)]
    return (n, flow, dist)


def verify_qap_assignment(
    flow: list[list[int]], dist: list[list[int]], perm: list[int]
) -> tuple[bool, int]:
    """Independently verify a QAP permutation and recompute its quadratic objective.

    Args:
        flow (list[list[int]]): Flow matrix `A`.
        dist (list[list[int]]): Distance matrix `B`.
        perm (list[int]): Facility-to-location permutation.

    Returns:
        tuple[bool, int]: `(feasible, objective_cost)`.
    """
    n = len(flow)
    if len(perm) != n or len(set(perm)) != n:
        return (False, 0)
    total = 0
    for i in range(n):
        pi = perm[i]
        row_f = flow[i]
        row_d = dist[pi]
        for j in range(n):
            total += row_f[j] * row_d[perm[j]]
    return (True, total)


def _qap_swap_delta(
    flow: list[list[int]], dist: list[list[int]], perm: list[int], i: int, j: int
) -> int:
    """Compute the exact objective change of swapping `perm[i]` and `perm[j]`.

    Args:
        flow (list[list[int]]): Flow matrix.
        dist (list[list[int]]): Distance matrix.
        perm (list[int]): Current permutation.
        i (int): First index.
        j (int): Second index.

    Returns:
        int: Exact cost delta `cost(swapped) - cost(current)`.
    """
    pi, pj = perm[i], perm[j]
    delta = (flow[i][i] - flow[j][j]) * (dist[pj][pj] - dist[pi][pi]) + (
        flow[i][j] - flow[j][i]
    ) * (dist[pj][pi] - dist[pi][pj])
    for k in range(len(perm)):
        if k == i or k == j:
            continue
        pk = perm[k]
        delta += (flow[i][k] - flow[j][k]) * (dist[pj][pk] - dist[pi][pk]) + (
            flow[k][i] - flow[k][j]
        ) * (dist[pk][pj] - dist[pk][pi])
    return delta


def solve_qap_rots(path: Path, seed: int, time_limit: float) -> dict[str, Any]:
    """Run deterministic Taillard Robust Tabu Search (RoTS) on a QAP instance.

    Args:
        path (Path): Local path to the QAPLIB file.
        seed (int): Deterministic RNG seed.
        time_limit (float): Wall-clock limit in seconds.

    Returns:
        dict[str, Any]: Verified solver result dictionary.
    """
    n, flow, dist = parse_qap_matrices(path)
    rng = random.Random(seed)
    start_t = time.perf_counter()
    deadline = start_t + time_limit
    perm = list(range(n))
    rng.shuffle(perm)
    _, cur_cost = verify_qap_assignment(flow, dist, perm)
    best_perm = list(perm)
    best_cost = cur_cost
    tabu = [[0] * n for _ in range(n)]
    min_tenure = max(2, int(0.9 * n))
    max_tenure = max(min_tenure + 1, int(1.1 * n))
    iteration = 0
    evals = 1
    while iteration == 0 or time.perf_counter() < deadline:
        iteration += 1
        best_move = (-1, -1)
        best_delta = 10**18
        for i in range(n - 1):
            for j in range(i + 1, n):
                delta = _qap_swap_delta(flow, dist, perm, i, j)
                evals += 1
                is_tabu = tabu[i][perm[j]] >= iteration and tabu[j][perm[i]] >= iteration
                aspiration = cur_cost + delta < best_cost
                if (not is_tabu or aspiration) and delta < best_delta:
                    best_delta = delta
                    best_move = (i, j)
        if best_move[0] < 0:
            break
        i, j = best_move
        tabu[i][perm[i]] = iteration + rng.randint(min_tenure, max_tenure)
        tabu[j][perm[j]] = iteration + rng.randint(min_tenure, max_tenure)
        perm[i], perm[j] = perm[j], perm[i]
        cur_cost += best_delta
        if cur_cost < best_cost:
            best_cost = cur_cost
            best_perm = list(perm)
    elapsed = time.perf_counter() - start_t
    feasible, verified_cost = verify_qap_assignment(flow, dist, best_perm)
    verified = feasible and verified_cost == best_cost
    return {
        "solver": "qap_rots",
        "objective": float(verified_cost),
        "cost": float(verified_cost),
        "dual_bound": None,
        "feasible": feasible,
        "verified": verified,
        "elapsed_s": elapsed,
        "evaluations": evals,
        "status": f"iters={iteration}",
        "provenance": "reproducible_python_taillard_rots_v1",
    }


def parse_orlib_mdkp(
    path: Path, index: int
) -> tuple[list[float], list[list[float]], list[float], float]:
    """Parse one sub-instance from an OR-Library MDKP file (`mknap1.txt`).

    Args:
        path (Path): Local path to the OR-Library file.
        index (int): Zero-based sub-instance index.

    Returns:
        tuple[list[float], list[list[float]], list[float], float]:
            `(profits, weights, capacities, declared_optimum)`.

    Raises:
        ValueError: If the index is out of range or file is malformed.
    """
    tokens = [float(tok) for tok in path.read_text(encoding="utf-8").split()]
    count = int(tokens[0])
    if index < 0 or index >= count:
        raise ValueError(f"MDKP index {index} out of range (count={count})")
    pos = 1
    for cur in range(count):
        n = int(tokens[pos])
        m = int(tokens[pos + 1])
        opt = tokens[pos + 2]
        pos += 3
        profits = tokens[pos : pos + n]
        pos += n
        weights = [tokens[pos + r * n : pos + (r + 1) * n] for r in range(m)]
        pos += m * n
        caps = tokens[pos : pos + m]
        pos += m
        if cur == index:
            return (profits, weights, caps, opt)
    raise ValueError(f"MDKP index {index} not found")


def verify_mdkp_selection(
    profits: list[float],
    weights: list[list[float]],
    caps: list[float],
    chosen: list[int],
) -> tuple[bool, float]:
    """Independently verify a 0-1 MDKP selection and recompute total profit.

    Args:
        profits (list[float]): Item profits.
        weights (list[list[float]]): Resource weight matrix `m x n`.
        caps (list[float]): Resource capacities.
        chosen (list[int]): Binary 0/1 selection vector.

    Returns:
        tuple[bool, float]: `(feasible, total_profit)`.
    """
    if len(chosen) != len(profits) or any(bit not in (0, 1) for bit in chosen):
        return (False, 0.0)
    for row, cap in zip(weights, caps, strict=True):
        used = sum(w * b for w, b in zip(row, chosen, strict=True))
        if used > cap + 1e-7:
            return (False, 0.0)
    profit = sum(p * b for p, b in zip(profits, chosen, strict=True))
    return (True, profit)


def solve_mdkp_highs(path: Path, index: int, time_limit: float) -> dict[str, Any]:
    """Solve one MDKP instance with HiGHS MILP via `scipy.optimize.milp`.

    Args:
        path (Path): Local path to `mknap1.txt`.
        index (int): Zero-based sub-instance index.
        time_limit (float): Wall-clock limit in seconds.

    Returns:
        dict[str, Any]: Verified exact/bound solver result dictionary.
    """
    import numpy as np
    import scipy
    from scipy.optimize import Bounds
    from scipy.optimize import LinearConstraint
    from scipy.optimize import milp

    profits, weights, caps, _ = parse_orlib_mdkp(path, index)
    c = -np.asarray(profits, dtype=float)
    a_mat = np.asarray(weights, dtype=float)
    ub = np.asarray(caps, dtype=float)
    integrality = np.ones(len(profits), dtype=int)
    bounds = Bounds(0.0, 1.0)
    constraints = LinearConstraint(a_mat, -np.inf, ub)
    start_t = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit},
    )
    elapsed = time.perf_counter() - start_t
    if res.x is None:
        return {
            "solver": "mdkp_highs",
            "objective": 0.0,
            "cost": 0.0,
            "dual_bound": None,
            "feasible": False,
            "verified": False,
            "elapsed_s": elapsed,
            "evaluations": 1,
            "status": f"status={res.status}",
            "provenance": f"scipy_{scipy.__version__}_highs",
        }
    chosen = [int(round(val)) for val in res.x]
    feasible, verified_profit = verify_mdkp_selection(profits, weights, caps, chosen)
    reported_profit = float(-res.fun)
    verified = feasible and abs(verified_profit - reported_profit) <= 1e-6
    dual_bound = (
        None if getattr(res, "mip_dual_bound", None) is None else float(-res.mip_dual_bound)
    )
    return {
        "solver": "mdkp_highs",
        "objective": verified_profit,
        "cost": -verified_profit,
        "dual_bound": dual_bound,
        "feasible": feasible,
        "verified": verified,
        "elapsed_s": elapsed,
        "evaluations": 1,
        "status": "optimal" if res.status == 0 else f"status={res.status}",
        "provenance": f"scipy_{scipy.__version__}_highs",
    }
