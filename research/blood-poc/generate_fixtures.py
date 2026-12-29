"""Deterministic binary fixture generator for the Blood vs Rust PoC.

Objective:
- Produce identical IEEE-754 f64 key vectors and TSPLIB EUC_2D distance matrices
  shared by every Rust and Blood benchmark arm.

Technical approach:
- Read in-repo exact TSP fixtures (`tiny.tsp`, `grid36.tsp`) and pinned TSPLIB
  instances verified through `benchmarks.public.sources.PublicSources`.
- Compute TSPLIB EUC_2D rounded integer distances matching `examples/native-tsp`.
- Generate deterministic random-key batches and explicit edge-case fixtures
  (zero vectors, constant vectors, antiparallel, non-finite, tie-breaking keys).

Flow (pseudocode):
1. Load `protocol.json` and resolve TSP instance files.
2. Write binary cosine edge-case and workload fixtures.
3. Write binary TSP workload fixtures and JSON coordinate metadata for verification.

Important criteria:
- Binary little-endian encoding removes text-parsing rounding differences across arms.
- Every public TSPLIB file is verified against its pinned SHA-256 digest.

Inputs/Outputs:
- Input: `--out-dir` and optional `--cache-dir` for public TSPLIB downloads.
- Output: binary `.bin` fixtures and `manifest.json` inside `--out-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TSPLIB_MIRROR = "https://raw.githubusercontent.com/mastqe/tsplib/master"
TSPLIB_DIGESTS = {
    "berlin52": "8496a5838133e3c3eb25a9fa8893b1ac302593fc8dc325350643a0cabd8abadc",
    "kroA100": "e103100c1cf31dfc06be95a9d04011b5a8753bb65a3339594ca34404e574bdf5",
    "a280": "3fb489af4be6d04f2e84e73ec8302c32c65e6d344187b2347685fb311416e7bf",
}


def parse_tsplib_euc2d(path: Path) -> tuple[str, list[tuple[float, float]]]:
    """Parse a TSPLIB EUC_2D instance into its name and ordered coordinates.

    Args:
        path (Path): Path to the `.tsp` file.

    Returns:
        tuple[str, list[tuple[float, float]]]: Instance name and 0-indexed coordinates.

    Raises:
        ValueError: If required headers or node coordinates are missing or invalid.
    """
    name = path.stem
    dimension = 0
    coords_by_id: dict[int, tuple[float, float]] = {}
    in_coords = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if line == "EOF":
            break
        if not in_coords:
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if key == "NAME":
                name = val
            elif key == "DIMENSION":
                dimension = int(val)
        else:
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"Malformed coordinate line in {path}: {line}")
            coords_by_id[int(parts[0])] = (float(parts[1]), float(parts[2]))
    if dimension <= 0 or len(coords_by_id) != dimension:
        raise ValueError(f"Coordinate count mismatch in {path}: {len(coords_by_id)} vs {dimension}")
    coords = [coords_by_id[idx] for idx in range(1, dimension + 1)]
    return name, coords


def euc2d_matrix(coords: list[tuple[float, float]]) -> list[int]:
    """Compute the row-major TSPLIB EUC_2D rounded distance matrix.

    Args:
        coords (list[tuple[float, float]]): Ordered city coordinates.

    Returns:
        list[int]: Flattened row-major `n * n` integer distance matrix.
    """
    matrix: list[int] = []
    for x1, y1 in coords:
        for x2, y2 in coords:
            dx = x1 - x2
            dy = y1 - y2
            matrix.append(int(math.sqrt(dx * dx + dy * dy) + 0.5))
    return matrix


def resolve_tsp_file(source: str, cache_dir: Path) -> Path:
    """Resolve an in-repo or pinned TSPLIB instance path with SHA-256 verification.

    Args:
        source (str): Relative repository path or `tsplib:<name>`.
        cache_dir (Path): Directory for cached verified downloads.

    Returns:
        Path: Local path to the `.tsp` file.

    Raises:
        ValueError: If a `tsplib:` name is unknown or its digest does not match.
    """
    if source.startswith("tsplib:"):
        target = source.split(":", 1)[1]
        expected = TSPLIB_DIGESTS.get(target)
        if expected is None:
            raise ValueError(f"Unknown TSPLIB source: {target}")
        dest = cache_dir / "tsplib" / f"{target}.tsp"
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{TSPLIB_MIRROR}/{target}.tsp"
        partial = dest.with_suffix(".tsp.part")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        actual = hashlib.sha256(partial.read_bytes()).hexdigest()
        if actual != expected:
            partial.unlink()
            raise ValueError(f"Digest mismatch for {url}: got {actual}, expected {expected}")
        partial.replace(dest)
        return dest
    return REPO_ROOT / source


def write_cosine_edge_fixture(out_dir: Path) -> Path:
    """Write deterministic cosine edge-case pairs covering RKO zero-norm/finite policy.

    Args:
        out_dir (Path): Output directory for fixture binaries.

    Returns:
        Path: Path to `cosine_edge.bin`.
    """
    dim = 8
    pairs: list[tuple[list[float], list[float], float]] = [
        ([0.0] * dim, [0.1 * (i + 1) for i in range(dim)], 0.0),
        ([0.1 * (i + 1) for i in range(dim)], [0.0] * dim, 0.0),
        ([0.0] * dim, [0.0] * dim, 0.0),
        ([0.5] * dim, [0.25] * dim, 1.0),
        ([0.5] * dim, [-0.25] * dim, -1.0),
        ([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 0.0),
        ([1e200] * dim, [1e200] * dim, 0.0),
        ([float("nan")] + [0.5] * (dim - 1), [0.5] * dim, 0.0),
        ([float("inf")] + [0.5] * (dim - 1), [0.5] * dim, 0.0),
        ([1e-200] * dim, [1e-200] * dim, 0.0),
        (
            [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
            [0.6, 0.4, 0.7, 0.3, 0.8, 0.2, 0.9, 0.1],
            8.0 / 13.0,
        ),
    ]
    path = out_dir / "cosine_edge.bin"
    with path.open("wb") as handle:
        handle.write(struct.pack("<QQ", len(pairs), dim))
        for vec_a, vec_b, _ in pairs:
            handle.write(struct.pack(f"<{dim}d", *vec_a))
            handle.write(struct.pack(f"<{dim}d", *vec_b))
    expected_path = out_dir / "cosine_edge_expected.json"
    expected_path.write_text(json.dumps([item[2] for item in pairs], indent=2), encoding="utf-8")
    return path


def write_cosine_workload(out_dir: Path, spec: dict[str, Any], seed: int) -> Path:
    """Write one binary cosine batch fixture.

    Args:
        out_dir (Path): Output directory.
        spec (dict[str, Any]): Workload specification from `protocol.json`.
        seed (int): Deterministic RNG seed.

    Returns:
        Path: Path to the written `.bin` file.
    """
    dim = int(spec["dim"])
    pool_size = int(spec["pool_size"])
    queries = int(spec["queries"])
    rng = random.Random(seed)
    pool = [rng.random() for _ in range(pool_size * dim)]
    query_vecs = [rng.random() for _ in range(queries * dim)]
    for idx in range(dim):
        pool[idx] = 0.0
    path = out_dir / f"cosine_{spec['name']}.bin"
    with path.open("wb") as handle:
        handle.write(struct.pack("<QQQ", dim, pool_size, queries))
        handle.write(struct.pack(f"<{len(pool)}d", *pool))
        handle.write(struct.pack(f"<{len(query_vecs)}d", *query_vecs))
    return path


def write_tsp_workload(
    out_dir: Path,
    spec: dict[str, Any],
    cache_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Write one binary TSP workload fixture with tie-breaking and random key sets.

    Args:
        out_dir (Path): Output directory.
        spec (dict[str, Any]): Workload specification from `protocol.json`.
        cache_dir (Path): Cache directory for verified TSPLIB downloads.
        seed (int): Deterministic RNG seed.

    Returns:
        dict[str, Any]: Metadata entry for `manifest.json`.
    """
    tsp_path = resolve_tsp_file(spec["source"], cache_dir)
    name, coords = parse_tsplib_euc2d(tsp_path)
    n_cities = len(coords)
    matrix = euc2d_matrix(coords)
    key_sets = int(spec["key_sets"])
    rng = random.Random(seed)
    keys: list[float] = []
    keys.extend([0.5] * n_cities)
    keys.extend([float(n_cities - 1 - idx) / float(n_cities) for idx in range(n_cities)])
    keys.extend([float(idx % 4) * 0.25 for idx in range(n_cities)])
    for _ in range(key_sets - 3):
        keys.extend(rng.random() for _ in range(n_cities))
    bin_path = out_dir / f"tsp_{spec['name']}.bin"
    with bin_path.open("wb") as handle:
        handle.write(struct.pack("<QQ", n_cities, key_sets))
        handle.write(struct.pack(f"<{len(matrix)}I", *matrix))
        handle.write(struct.pack(f"<{len(keys)}d", *keys))
    coords_path = out_dir / f"tsp_{spec['name']}_coords.json"
    coords_path.write_text(
        json.dumps(
            {"name": name, "cities": n_cities, "optimal": spec["optimal"], "coords": coords}
        ),
        encoding="utf-8",
    )
    return {
        "name": spec["name"],
        "cities": n_cities,
        "key_sets": key_sets,
        "optimal": spec["optimal"],
        "bin": bin_path.name,
        "coords": coords_path.name,
    }


def main() -> int:
    """Generate all binary fixtures declared in `protocol.json`.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(
        description="Generate shared binary fixtures for Blood vs Rust PoC."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-blood-poc-cache"))
    args = parser.parse_args()
    protocol = json.loads(
        (Path(__file__).resolve().parent / "protocol.json").read_text(encoding="utf-8")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_cosine_edge_fixture(args.out_dir)
    cosine_manifest = []
    for idx, spec in enumerate(protocol["workloads"]["cosine"]):
        path = write_cosine_workload(args.out_dir, spec, seed=1000 + idx)
        cosine_manifest.append({**spec, "bin": path.name})
    tsp_manifest = []
    for idx, spec in enumerate(protocol["workloads"]["tsp"]):
        tsp_manifest.append(write_tsp_workload(args.out_dir, spec, args.cache_dir, seed=2000 + idx))
    manifest = {"cosine": cosine_manifest, "tsp": tsp_manifest}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
