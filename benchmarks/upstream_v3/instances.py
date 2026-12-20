"""Instance catalog shared by the upstream reference and the repository engines.

Objective:
- Give every arm the same TSP and knapsack data: verified public TSPLIB and KPLIB files plus
  the bundled `kp50` fixture, each with the text format its engine reads.

Technical approach:
- TSP and KP files come from `benchmarks.public.sources`, which pins URLs and SHA-256 digests.
- The upstream TSP reader takes the TSPLIB file unchanged, because its six-line header matches
  the archive's expectation; the repository TSP reader takes a city count followed by `x y`.
- Knapsack files share one layout in both engines: item count, capacity, then profit and weight.

Flow (pseudocode):
1. Fetch or reuse each verified source file in the cache.
2. For TSP, extract the coordinates and write the repository text next to the TSPLIB file.
3. For KP, take the file as-is, because both engines read the same layout.
4. Return one `InstanceSpec` per instance with the paths each engine needs.

Important criteria:
- Instances are never generated randomly: every arm reads the same bytes, verified by digest.
- The bundled fixture is read in place from the repository and is not copied elsewhere.

Inputs/Outputs:
- Input: cache directory and the instance names to prepare.
- Output: `InstanceSpec` records with family, name, paths and size.
"""

from __future__ import annotations

from benchmarks.public.sources import PublicSources
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from dataclasses import dataclass
from pathlib import Path

TSP_NAMES = ("berlin52", "kroA100")
KPLIB_KEY = "00Uncorrelated/s041.kp"
BUNDLED_KP = Path(__file__).resolve().parents[2] / "examples" / "instances" / "kp50.txt"


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """One benchmark instance with the file each engine reads.

    Attributes:
        family (str): `tsp` or `kp`.
        name (str): Short instance name used in tables.
        upstream_path (Path): File read by the upstream RKO C++ 3.0 binary.
        engine_path (Path): File read by the repository benchmark binaries.
        size (int): Number of cities or items.
    """

    family: str
    name: str
    upstream_path: Path
    engine_path: Path
    size: int


def _engine_tsp_text(coordinates: list[tuple[float, float]]) -> str:
    """Render coordinates in the repository TSP text format.

    Args:
        coordinates (list[tuple[float, float]]): City coordinates in instance order.

    Returns:
        str: City count on the first line, then one `x y` line per city.
    """
    body = "\n".join(f"{x:g} {y:g}" for x, y in coordinates)
    return f"{len(coordinates)}\n{body}\n"


def prepare_tsp(name: str, cache: Path) -> InstanceSpec:
    """Fetch a verified TSPLIB instance and derive its repository text file.

    Args:
        name (str): TSPLIB instance name, one of `TSP_NAMES`.
        cache (Path): Root cache directory for the verified downloads.

    Returns:
        InstanceSpec: The TSP instance with both engine files.

    Raises:
        ValueError: If the name is not in the catalog.
        ValueError: If the TSPLIB file has no readable coordinates.
    """
    if name not in TSP_NAMES:
        raise ValueError(f"unknown TSP instance: {name}")
    source = next(item for item in PublicSources.tsplib() if item.relative == f"tsplib/{name}.tsp")
    upstream = PublicSources.fetch(source, cache)
    coordinates = parse_tsplib_coordinates(upstream.read_text(encoding="utf-8"))
    engine = upstream.with_suffix(".engine.txt")
    if not engine.exists():
        engine.write_text(_engine_tsp_text(coordinates), encoding="utf-8")
    return InstanceSpec("tsp", name, upstream, engine, len(coordinates))


def prepare_kp(cache: Path) -> tuple[InstanceSpec, ...]:
    """Return the knapsack instances: the bundled fixture and one pinned KPLIB file.

    Args:
        cache (Path): Root cache directory for the verified downloads.

    Returns:
        tuple[InstanceSpec, ...]: The bundled `kp50` and the pinned 500-item KPLIB instance.

    Raises:
        StopIteration: If the pinned KPLIB key is missing from the catalog.
    """
    kplib = next(item for item in PublicSources.kplib() if item.relative == f"kplib/{KPLIB_KEY}")
    kplib_path = PublicSources.fetch(kplib, cache)
    bundled = InstanceSpec("kp", "kp50", BUNDLED_KP, BUNDLED_KP, _item_count(BUNDLED_KP))
    pinned = InstanceSpec("kp", "kplib-s041", kplib_path, kplib_path, _item_count(kplib_path))
    return (bundled, pinned)


def _item_count(path: Path) -> int:
    """Return the item count declared in the first token of a knapsack file.

    Args:
        path (Path): Knapsack file in the shared text layout.

    Returns:
        int: Declared number of items.
    """
    return int(path.read_text(encoding="utf-8").split()[0])
