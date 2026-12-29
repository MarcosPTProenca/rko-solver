"""Executable diagnostic study for #190 random-key decoder landscape and redundancy.

Objective:
- Measure metric-to-phenotype agreement, distance concentration, nearest-better retrieval,
  neutral moves, and initialization coverage across TSP, MDKP, QAP, and continuous controls.

Technical approach:
- Load SHA-256 verified #178 instances via `benchmarks.paper_set.catalog` and evaluate exact
  phenotype oracles in pure Python without modifying `rko-core`.
- Use 10 paired seeds per instance with stratified uniform + local-perturbation samples.

Flow (pseudocode):
1. Load TSP, MDKP, QAP, and continuous instances.
2. For each instance and seed, sample 64 reference keys and 16 query keys, decode phenotypes
   and objectives, and score all candidate metrics against the exact phenotype oracle.
3. Measure neutral-move rates at `delta=0.05` and `delta=0.20` and 64-sample init coverage
   for uniform, Latin Hypercube (LHS), and opposition starts.
4. Aggregate by family and emit CSV, SVG, decision matrix, and LaTeX report.

Important criteria:
- No runtime changes in `rko-core`.
- Report all negative and NO-GO regimes transparently.

Inputs/Outputs:
- Input: cache directory, output directory, and protocol commit hash.
- Output: `summary.csv`, `init_neutrality.csv`, `decision_matrix.csv`,
  `metric_comparison.svg`, and `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import time
from benchmarks.landscape.metrics import binary_jaccard_distance
from benchmarks.landscape.metrics import kendall_rank_distance
from benchmarks.landscape.metrics import manhattan
from benchmarks.landscape.metrics import norm_l2
from benchmarks.landscape.metrics import qap_phenotype_distance
from benchmarks.landscape.metrics import raw_cosine_dissimilarity
from benchmarks.landscape.metrics import stable_sort_order
from benchmarks.landscape.metrics import threshold_hamming
from benchmarks.landscape.metrics import tsp_edge_set
from benchmarks.landscape.metrics import tsp_phenotype_distance
from benchmarks.landscape.report import write_outputs
from benchmarks.measurement.arms import host_provenance
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
REF_SIZE = 64
QUERY_SIZE = 16
TOP_K = 5


@dataclass(frozen=True, slots=True)
class DiagnosticProblem:
    """One diagnostic benchmark instance with exact decoder and phenotype oracle.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, `qap`, or `continuous`).
        label (str): Instance name.
        dim (int): Random-key dimension.
        decode_eval (Callable[[list[float]], tuple[Any, float]]): Maps keys to `(phenotype, cost)`.
        pheno_dist (Callable[[Any, Any], float]): Exact phenotype distance oracle.
        pheno_hash (Callable[[Any], Any]): Hashable canonical phenotype key for duplicate counting.
    """

    family: str
    label: str
    dim: int
    decode_eval: Callable[[list[float]], tuple[Any, float]]
    pheno_dist: Callable[[Any, Any], float]
    pheno_hash: Callable[[Any], Any]


def _parse_tsp_coords(path: Path) -> list[tuple[float, float]]:
    """Parse TSPLIB `NODE_COORD_SECTION` into `(x, y)` tuples.

    Args:
        path (Path): Local `.tsp` file path.

    Returns:
        list[tuple[float, float]]: Ordered city coordinates.
    """
    coords: list[tuple[float, float]] = []
    in_section = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "NODE_COORD_SECTION":
            in_section = True
            continue
        if stripped == "EOF":
            break
        if in_section and stripped:
            parts = stripped.split()
            coords.append((float(parts[1]), float(parts[2])))
    return coords


def _make_tsp(label: str, path: Path) -> DiagnosticProblem:
    """Build a TSP diagnostic instance with cyclic edge-set Jaccard oracle.

    Args:
        label (str): Instance name.
        path (Path): Verified TSPLIB file.

    Returns:
        DiagnosticProblem: TSP instance with exact tour decoder and verifier.
    """
    coords = _parse_tsp_coords(path)
    n = len(coords)

    def decode_eval(keys: list[float]) -> tuple[tuple[int, ...], float]:
        tour = stable_sort_order(keys)
        total = 0.0
        for i in range(n):
            x1, y1 = coords[tour[i]]
            x2, y2 = coords[tour[(i + 1) % n]]
            total += round(math.hypot(x1 - x2, y1 - y2))
        return tour, total

    return DiagnosticProblem("tsp", label, n, decode_eval, tsp_phenotype_distance, tsp_edge_set)


def _parse_mdkp(path: Path, index: int) -> tuple[list[float], list[list[float]], list[float]]:
    """Parse one OR-Library `mknap1` instance by 0-based index.

    Args:
        path (Path): Local `mknap1.txt` file path.
        index (int): 0-based instance index.

    Returns:
        tuple[list[float], list[list[float]], list[float]]: `(profits, weights, capacities)`.
    """
    tokens = path.read_text(encoding="utf-8").split()
    pos = 1
    for current in range(index + 1):
        n = int(tokens[pos])
        m = int(tokens[pos + 1])
        pos += 3
        profits = [float(tokens[pos + i]) for i in range(n)]
        pos += n
        weights = [[float(tokens[pos + r * n + c]) for c in range(n)] for r in range(m)]
        pos += m * n
        caps = [float(tokens[pos + r]) for r in range(m)]
        pos += m
        if current == index:
            return profits, weights, caps
    raise IndexError(f"MDKP index {index} out of range")


def _make_mdkp(label: str, path: Path, index: int) -> DiagnosticProblem:
    """Build an MDKP diagnostic instance with threshold + greedy feasibility repair.

    Args:
        label (str): Instance label.
        path (Path): Verified `mknap1.txt` path.
        index (int): Sub-instance index.

    Returns:
        DiagnosticProblem: MDKP instance with repaired binary selection oracle.
    """
    profits, weights, caps = _parse_mdkp(path, index)
    n = len(profits)
    m = len(caps)

    def decode_eval(keys: list[float]) -> tuple[tuple[int, ...], float]:
        order = sorted(range(n), key=lambda i: (-keys[i], i))
        used = [0.0] * m
        sel = [0] * n
        total_profit = 0.0
        for item in order:
            if keys[item] < 0.5:
                continue
            if all(used[r] + weights[r][item] <= caps[r] + 1e-9 for r in range(m)):
                sel[item] = 1
                total_profit += profits[item]
                for r in range(m):
                    used[r] += weights[r][item]
        return tuple(sel), -total_profit

    return DiagnosticProblem("mdkp", label, n, decode_eval, binary_jaccard_distance, lambda x: x)


def _parse_qap(path: Path) -> tuple[int, list[list[int]], list[list[int]]]:
    """Parse a QAPLIB `.qap` file into `(n, flow, dist)`.

    Args:
        path (Path): Verified QAPLIB file path.

    Returns:
        tuple[int, list[list[int]], list[list[int]]]: Size and flow/distance matrices.
    """
    tokens = path.read_text(encoding="utf-8").split()
    nums = [int(tok) for tok in tokens if tok.lstrip("-").isdigit()]
    n = nums[0]
    offset = 1
    flow = [[nums[offset + r * n + c] for c in range(n)] for r in range(n)]
    offset += n * n
    dist = [[nums[offset + r * n + c] for c in range(n)] for r in range(n)]
    return n, flow, dist


def _make_qap(label: str, path: Path) -> DiagnosticProblem:
    """Build a QAP diagnostic instance with assignment Hamming phenotype oracle.

    Args:
        label (str): Instance label.
        path (Path): Verified QAPLIB file path.

    Returns:
        DiagnosticProblem: QAP instance with exact assignment decoder and verifier.
    """
    n, flow, dist = _parse_qap(path)

    def decode_eval(keys: list[float]) -> tuple[tuple[int, ...], float]:
        perm = stable_sort_order(keys)
        cost = 0
        for i in range(n):
            pi = perm[i]
            for j in range(n):
                cost += flow[i][j] * dist[pi][perm[j]]
        return perm, float(cost)

    return DiagnosticProblem("qap", label, n, decode_eval, qap_phenotype_distance, lambda x: x)


def _make_continuous(label: str, dim: int, multimodal: bool) -> DiagnosticProblem:
    """Build a continuous Sphere or Rastrigin control problem.

    Args:
        label (str): Control name.
        dim (int): Dimension.
        multimodal (bool): `True` for Rastrigin, `False` for Sphere.

    Returns:
        DiagnosticProblem: Continuous control with coordinate normalized-L2 oracle.
    """

    def decode_eval(keys: list[float]) -> tuple[tuple[float, ...], float]:
        coords = tuple(round(x, 6) for x in keys)
        if multimodal:
            cost = 10.0 * dim + sum(
                (10.24 * x - 5.12) ** 2 - 10.0 * math.cos(2.0 * math.pi * (10.24 * x - 5.12))
                for x in keys
            )
        else:
            cost = sum((x - 0.5) ** 2 for x in keys)
        return coords, cost

    return DiagnosticProblem("continuous", label, dim, decode_eval, norm_l2, lambda x: x)


def build_problems(cache_dir: Path) -> list[DiagnosticProblem]:
    """Resolve and construct all #190 diagnostic instances.

    Args:
        cache_dir (Path): Local cache for SHA-256 verified downloads.

    Returns:
        list[DiagnosticProblem]: Ordered list of TSP, MDKP, QAP, and continuous instances.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    tsp_names = ("eil51", "berlin52", "st70")
    qap_names = ("nug12", "had12", "chr12a")
    mknap1 = verify_or_fetch(by_name["mknap1.txt"], cache_dir)
    problems: list[DiagnosticProblem] = []
    for name in tsp_names:
        problems.append(_make_tsp(name, verify_or_fetch(by_name[name], cache_dir)))
    for idx in range(3):
        problems.append(_make_mdkp(f"mknap1:{idx}", mknap1, idx))
    for name in qap_names:
        problems.append(_make_qap(name, verify_or_fetch(by_name[name], cache_dir)))
    problems.append(_make_continuous("sphere20", 20, False))
    problems.append(_make_continuous("rastrigin50", 50, True))
    return problems


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation with average-rank tie handling.

    Args:
        xs (list[float]): First distance list.
        ys (list[float]): Second distance list.

    Returns:
        float: Correlation in `[-1, 1]`, or `0.0` when variance is zero.
    """
    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return 0.0 if dx == 0.0 or dy == 0.0 else num / (dx * dy)


def _avg_ranks(values: list[float]) -> list[float]:
    """Assign average 1-based ranks to a sequence of floats.

    Args:
        values (list[float]): Input numeric values.

    Returns:
        list[float]: Average rank for each element.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _perturb(base: list[float], delta: float, rng: random.Random) -> list[float]:
    """Perturb each coordinate uniformly within `[-delta, +delta]`, clamped to `[0, 1)`.

    Args:
        base (list[float]): Source random-key vector.
        delta (float): Half-width perturbation magnitude.
        rng (random.Random): Deterministic RNG.

    Returns:
        list[float]: Perturbed random-key vector in `[0, 0.999999]`.
    """
    return [min(0.999999, max(0.0, v + rng.uniform(-delta, delta))) for v in base]


def _sample_keys(dim: int, rng: random.Random) -> tuple[list[list[float]], list[list[float]]]:
    """Generate stratified reference (32 uniform + 32 perturbed) and 16 query key vectors.

    Args:
        dim (int): Vector dimension.
        rng (random.Random): Seeded generator.

    Returns:
        tuple[list[list[float]], list[list[float]]]: `(references, queries)`.
    """
    anchor = [rng.random() for _ in range(dim)]
    refs = [[rng.random() for _ in range(dim)] for _ in range(REF_SIZE // 2)]
    for idx in range(REF_SIZE // 2):
        delta = 0.05 if idx < REF_SIZE // 4 else 0.20
        refs.append(_perturb(anchor, delta, rng))
    queries = [[rng.random() for _ in range(dim)] for _ in range(QUERY_SIZE // 2)]
    for _ in range(QUERY_SIZE // 2):
        queries.append(_perturb(anchor, 0.12, rng))
    return refs, queries


def _metric_fn(name: str) -> Callable[[list[float], list[float]], float]:
    """Return the distance callable for one named candidate metric.

    Args:
        name (str): Metric identifier.

    Returns:
        Callable[[list[float], list[float]], float]: Distance function.
    """
    if name == "norm_l2":
        return norm_l2
    if name == "manhattan":
        return manhattan
    if name == "raw_cosine":
        return lambda a, b: (
            1.0
            if raw_cosine_dissimilarity(a, b) is None
            else float(raw_cosine_dissimilarity(a, b) or 0.0)
        )
    if name == "kendall_rank":
        return kendall_rank_distance
    return threshold_hamming


def _evaluate_metric(
    name: str,
    refs: list[list[float]],
    queries: list[list[float]],
    ref_dec: list[tuple[Any, float]],
    q_dec: list[tuple[Any, float]],
    prob: DiagnosticProblem,
    rng: random.Random,
) -> dict[str, float]:
    """Score one candidate metric against the exact phenotype oracle on one seed.

    Args:
        name (str): Metric name or `"random"`.
        refs (list[list[float]]): Reference key vectors.
        queries (list[list[float]]): Query key vectors.
        ref_dec (list[tuple[Any, float]]): Decoded `(phenotype, cost)` for references.
        q_dec (list[tuple[Any, float]]): Decoded `(phenotype, cost)` for queries.
        prob (DiagnosticProblem): Problem instance with exact oracle.
        rng (random.Random): RNG for random baseline tie-breaking.

    Returns:
        dict[str, float]: Spearman, top-5 overlap, nearest-better ratio, IQR/median, and cost_us.
    """
    fn = None if name == "random" else _metric_fn(name)
    rhos: list[float] = []
    overlaps: list[float] = []
    nb_ratios: list[float] = []
    all_dists: list[float] = []
    metric_seconds = 0.0
    for q_keys, (q_pheno, q_cost) in zip(queries, q_dec, strict=True):
        oracle_d = [prob.pheno_dist(q_pheno, r_pheno) for r_pheno, _ in ref_dec]
        t0 = time.perf_counter()
        cand_d = (
            [rng.random() for _ in refs] if fn is None else [fn(q_keys, r_keys) for r_keys in refs]
        )
        metric_seconds += time.perf_counter() - t0
        all_dists.extend(cand_d)
        rhos.append(_spearman(cand_d, oracle_d))
        top_o = set(sorted(range(len(refs)), key=lambda i: (oracle_d[i], i))[:TOP_K])
        top_c = set(sorted(range(len(refs)), key=lambda i: (cand_d[i], i))[:TOP_K])
        overlaps.append(len(top_o & top_c) / TOP_K)
        better = [i for i, (_, r_cost) in enumerate(ref_dec) if r_cost < q_cost]
        if better:
            picked = min(better, key=lambda i: (cand_d[i], i))
            mean_better = statistics.fmean(oracle_d[i] for i in better)
            if mean_better > 1e-12:
                nb_ratios.append(oracle_d[picked] / mean_better)
    pair_count = max(len(queries) * len(refs), 1)
    elapsed_us = metric_seconds * 1e6 / pair_count
    sorted_d = sorted(all_dists)
    med = sorted_d[len(sorted_d) // 2]
    iqr = sorted_d[int(0.75 * len(sorted_d))] - sorted_d[int(0.25 * len(sorted_d))]
    return {
        "spearman_rho": statistics.fmean(rhos),
        "top5_overlap": statistics.fmean(overlaps),
        "nb_dist_ratio": statistics.fmean(nb_ratios) if nb_ratios else 1.0,
        "iqr_over_median": 0.0 if med <= 1e-12 else iqr / med,
        "query_us": elapsed_us,
    }


def _init_and_neutrality(prob: DiagnosticProblem, rng: random.Random) -> dict[str, float]:
    """Measure neutral-move rates, duplicate rates, init coverage, and uniform cosine.

    Args:
        prob (DiagnosticProblem): Diagnostic instance.
        rng (random.Random): Seeded generator.

    Returns:
        dict[str, float]: Per-seed neutrality, duplicate, coverage, and uniform cosine stats.
    """
    n_init = 64
    unif = [[rng.random() for _ in range(prob.dim)] for _ in range(n_init)]
    lhs = _lhs_sample(n_init, prob.dim, rng)
    half = [[rng.random() for _ in range(prob.dim)] for _ in range(n_init // 2)]
    opp = half + [[max(0.0, min(0.999999, 1.0 - v)) for v in row] for row in half]
    cov_u = len({prob.pheno_hash(prob.decode_eval(x)[0]) for x in unif}) / n_init
    cov_l = len({prob.pheno_hash(prob.decode_eval(x)[0]) for x in lhs}) / n_init
    cov_o = len({prob.pheno_hash(prob.decode_eval(x)[0]) for x in opp}) / n_init
    neut_05 = _neutral_rate(prob, unif[:32], 0.05, rng)
    neut_20 = _neutral_rate(prob, unif[:32], 0.20, rng)
    cos_vals = [
        1.0 - float(raw_cosine_dissimilarity(unif[i], unif[i + 1]) or 0.0)
        for i in range(0, n_init, 2)
    ]
    return {
        "neutral_005": neut_05,
        "neutral_020": neut_20,
        "dup_rate": 1.0 - cov_u,
        "cov_uniform": cov_u,
        "cov_lhs": cov_l,
        "cov_opp": cov_o,
        "mean_uniform_cosine": statistics.fmean(cos_vals),
    }


def _lhs_sample(count: int, dim: int, rng: random.Random) -> list[list[float]]:
    """Generate a Latin Hypercube sample of `count` vectors in `[0, 1)^dim`.

    Args:
        count (int): Number of sample points.
        dim (int): Dimension.
        rng (random.Random): Seeded generator.

    Returns:
        list[list[float]]: Stratified Latin Hypercube key vectors.
    """
    cols: list[list[float]] = []
    for _ in range(dim):
        strata = [(i + rng.random()) / count for i in range(count)]
        rng.shuffle(strata)
        cols.append(strata)
    return [[cols[d][i] for d in range(dim)] for i in range(count)]


def _neutral_rate(
    prob: DiagnosticProblem, bases: list[list[float]], delta: float, rng: random.Random
) -> float:
    """Measure fraction of perturbations that produce the exact same decoded phenotype.

    Args:
        prob (DiagnosticProblem): Problem instance.
        bases (list[list[float]]): Starting random-key vectors.
        delta (float): Perturbation radius.
        rng (random.Random): Seeded generator.

    Returns:
        float: Fraction of moves with phenotype distance `<= 1e-12`.
    """
    neutral = 0
    for base in bases:
        p0 = prob.decode_eval(base)[0]
        p1 = prob.decode_eval(_perturb(base, delta, rng))[0]
        if prob.pheno_dist(p0, p1) <= 1e-12:
            neutral += 1
    return neutral / max(len(bases), 1)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write uniform records to a CSV file.

    Args:
        path (Path): Destination CSV path.
        rows (list[dict[str, Any]]): Non-empty sequence of flat dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Run the #190 diagnostic suite and write all CSV, SVG, and LaTeX artifacts.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/landscape"))
    parser.add_argument("--protocol-commit", default="914fa59")
    args = parser.parse_args()

    problems = build_problems(args.cache_dir)
    metric_names = (
        "norm_l2",
        "manhattan",
        "raw_cosine",
        "kendall_rank",
        "threshold_hamming",
        "random",
    )
    per_metric: dict[tuple[str, str], list[dict[str, float]]] = {}
    per_init: dict[str, list[dict[str, float]]] = {}

    for p_idx, prob in enumerate(problems):
        for seed in SEEDS:
            rng = random.Random(19000 + p_idx * 100 + seed)
            refs, queries = _sample_keys(prob.dim, rng)
            ref_dec = [prob.decode_eval(x) for x in refs]
            q_dec = [prob.decode_eval(x) for x in queries]
            for metric in metric_names:
                res = _evaluate_metric(metric, refs, queries, ref_dec, q_dec, prob, rng)
                per_metric.setdefault((prob.family, metric), []).append(res)
            per_init.setdefault(prob.family, []).append(_init_and_neutrality(prob, rng))

    summaries: list[dict[str, Any]] = []
    for family in ("tsp", "mdkp", "qap", "continuous"):
        for metric in metric_names:
            bucket = per_metric[(family, metric)]
            summaries.append(
                {
                    "family": family,
                    "metric": metric,
                    "spearman_rho": statistics.fmean(r["spearman_rho"] for r in bucket),
                    "top5_overlap": statistics.fmean(r["top5_overlap"] for r in bucket),
                    "nb_dist_ratio": statistics.fmean(r["nb_dist_ratio"] for r in bucket),
                    "iqr_over_median": statistics.fmean(r["iqr_over_median"] for r in bucket),
                    "query_us": statistics.fmean(r["query_us"] for r in bucket),
                }
            )
    init_rows = [
        {
            "family": family,
            **{
                key: statistics.fmean(r[key] for r in per_init[family])
                for key in per_init[family][0]
            },
        }
        for family in ("tsp", "mdkp", "qap", "continuous")
    ]
    write_csv(args.out_dir / "summary.csv", summaries)
    write_csv(args.out_dir / "init_neutrality.csv", init_rows)
    write_outputs(args.out_dir, summaries, init_rows, host_provenance(), args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
