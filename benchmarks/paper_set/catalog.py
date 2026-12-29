"""Digest-verified public catalog and paired native runner for the #178 paper set.

Objective:
- Pin SHA-256 digests, URLs and provenance for TSPLIB (TSP), OR-Library (MDKP) and QAPLIB (QAP)
  without importing the retired Python `rko_solver` package or committing instance files.

Technical approach:
- Every file is downloaded on demand into a local cache directory, verified against its pinned
  SHA-256 digest before use, and deleted immediately on any mismatch.
- Provides `run_native_solve`, one verified invocation of the native Rust `rko-paper-set`
  executable; pairing, ordering and reporting belong to the callers.

Flow (pseudocode):
1. Resolve pinned `PaperSource` entries for the requested families.
2. Fetch or reuse cached copies after SHA-256 verification.
3. Callers execute `rko-paper-set` and compare objectives with `relative_gap`.

Important criteria:
- No instance data file is ever committed to Git.
- Reference values record their exact source (TSPLIB mirror `solutions`, OR-Library `mknap1`,
  `mkcbres.txt`, QAPLIB mirror `didoudiaz/QAP-instances`) and distinguish best-known from proven
  optima.
- The `mknapcb1` values are the best feasible solutions found by the Chu and Beasley (1998)
  genetic algorithm as published in OR-Library `mkcbres.txt`. They are not proven optima and
  later literature may report better ones.

Inputs/Outputs:
- Input: cache directory, family selection and optional native binary path.
- Output: verified local file paths and JSON summary records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TSPLIB_MIRROR = "https://raw.githubusercontent.com/mastqe/tsplib/master"
ORLIB_BASE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files"
QAP_MIRROR = "https://raw.githubusercontent.com/didoudiaz/QAP-instances/main/QAPLIB"

TSPLIB_DIGESTS: dict[str, str] = {
    "eil51": "66c05ad077ffd64d5778e358bbd16be049f8c8ae880cbd24f034487331d1ccce",
    "berlin52": "8496a5838133e3c3eb25a9fa8893b1ac302593fc8dc325350643a0cabd8abadc",
    "st70": "60c09e8886609bf22d6dc699fe7d7aa1924207d084578aad1a377ec65cf15b1b",
    "kroA100": "e103100c1cf31dfc06be95a9d04011b5a8753bb65a3339594ca34404e574bdf5",
    "kroB100": "283d8c912e3334deea76cc9fe95e915d09111979e7753d0affaf14d9aa21cdbe",
    "ch150": "05abd424f773269b13477d367e534797aac080fb536a28074a72a9c0ba8064f5",
    "tsp225": "3d356ab7c1a724cd1e05e0809cf2db11932c3bc8f54f6124e02c2b6c7f5fd901",
    "a280": "3fb489af4be6d04f2e84e73ec8302c32c65e6d344187b2347685fb311416e7bf",
    "pcb442": "0f58bc2f1aa0023764ebc14b3b0dcb6e765ffe173963fdc1cb8443d969842b51",
    "rat783": "b9535dc5e44549f613bf6e34ee8667eed6f7a13e6b74c0b0451de95a480cabde",
}
TSPLIB_SOLUTIONS_DIGEST = "d6fa81c754f9b559bfbf19121c577d06aa3da195142d16d5fc2a14569f9be47c"

ORLIB_DIGESTS: dict[str, str] = {
    "mknap1.txt": "727c5f90b6acafa0896ce4b5b5559e2995303b735ee083a07e9b724738fac283",
    "mknapcb1.txt": "53011406c49617c8fe0bd783cf4bd3f0552657a70d56529c926304f750d995c3",
    "mkcbres.txt": "b7965362550910ce93220f0522a0f5dbd7e6e3ea30640576ba1359a4ddfe9607",
}

QAP_DIGESTS: dict[str, str] = {
    "nug12": "ccae60f58f8bbea4d970b142b7cd760c7e923e2a06fd1863d93ca1ede1f3ab65",
    "nug14": "4e5c0bb65d490640c791586af82f443311bd3c5b38a89e2f11ae7f0540074150",
    "nug20": "858f0b261a659665ae0841a9b3f25c316e5d181feb5976951ce853f070061f08",
    "had12": "0970c6f537cadbdd59919c6625863a5ccea1223c142505c193d6b7a540df37dd",
    "chr12a": "88215cb3042dd1122b367b983f51f0f2024de55ced2057b61c28243faa299eeb",
    "tai12a": "b614c9b042c8fd38495af3abeb57d218039240cea24b3d11c7c9d76c86be6f34",
}

MKCBRES_SOURCE = "OR-Library mkcbres.txt (Chu-Beasley GA best found)"

REFERENCE_VALUES: dict[str, dict[str, dict[str, Any]]] = {
    "tsp": {
        "eil51": {"value": 426, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "berlin52": {"value": 7542, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "st70": {"value": 675, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "kroA100": {"value": 21282, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "kroB100": {"value": 22141, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "ch150": {"value": 6528, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "tsp225": {"value": 3916, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "a280": {"value": 2579, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "pcb442": {"value": 50778, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
        "rat783": {"value": 8806, "kind": "optimum", "source": "TSPLIB95 mirror solutions"},
    },
    "mdkp": {
        "mknap1:0": {"value": 3800, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:1": {"value": 8706.1, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:2": {"value": 4015, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:3": {"value": 6120, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:4": {"value": 12400, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:5": {"value": 10618, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknap1:6": {"value": 16537, "kind": "optimum", "source": "OR-Library mknap1.txt header"},
        "mknapcb1:0": {
            "value": 24381,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:1": {
            "value": 24274,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:2": {
            "value": 23551,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:3": {
            "value": 23534,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:4": {
            "value": 23991,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:5": {
            "value": 24613,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:6": {
            "value": 25591,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:7": {
            "value": 23410,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:8": {
            "value": 24216,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:9": {
            "value": 24411,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:10": {
            "value": 42757,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:11": {
            "value": 42545,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:12": {
            "value": 41968,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:13": {
            "value": 45090,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:14": {
            "value": 42218,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:15": {
            "value": 42927,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:16": {
            "value": 42009,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:17": {
            "value": 45020,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:18": {
            "value": 43441,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:19": {
            "value": 44554,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:20": {
            "value": 59822,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:21": {
            "value": 62081,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:22": {
            "value": 59802,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:23": {
            "value": 60479,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:24": {
            "value": 61091,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:25": {
            "value": 58959,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:26": {
            "value": 61538,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:27": {
            "value": 61520,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:28": {
            "value": 59453,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
        "mknapcb1:29": {
            "value": 59965,
            "kind": "best_known",
            "source": MKCBRES_SOURCE,
        },
    },
    "qap": {
        "nug12": {"value": 578, "kind": "best_known", "source": "didoudiaz/QAP-instances mirror"},
        "nug14": {"value": 1014, "kind": "best_known", "source": "didoudiaz/QAP-instances mirror"},
        "nug20": {"value": 2570, "kind": "best_known", "source": "didoudiaz/QAP-instances mirror"},
        "had12": {"value": 1652, "kind": "best_known", "source": "didoudiaz/QAP-instances mirror"},
        "chr12a": {"value": 9552, "kind": "best_known", "source": "didoudiaz/QAP-instances mirror"},
        "tai12a": {
            "value": 224416,
            "kind": "best_known",
            "source": "didoudiaz/QAP-instances mirror",
        },
    },
}


@dataclass(frozen=True, slots=True)
class PaperSource:
    """Describe one pinned downloadable file in the #178 paper benchmark set.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp` or `qap`).
        name (str): Short source identifier.
        relative (str): Relative cache path.
        url (str): Pinned download URL.
        sha256 (str): Expected lowercase hexadecimal SHA-256 digest.
    """

    family: str
    name: str
    relative: str
    url: str
    sha256: str


def all_sources(families: tuple[str, ...] = ("tsp", "mdkp", "qap")) -> tuple[PaperSource, ...]:
    """Build the ordered tuple of pinned sources for the requested families.

    Args:
        families (tuple[str, ...]): Subset of `("tsp", "mdkp", "qap")`.

    Returns:
        tuple[PaperSource, ...]: Pinned source records with URLs and SHA-256 digests.

    Raises:
        ValueError: If an unknown family name is requested.
    """
    sources: list[PaperSource] = []
    for family in families:
        if family == "tsp":
            sources.extend(
                PaperSource(
                    "tsp", name, f"tsplib/{name}.tsp", f"{TSPLIB_MIRROR}/{name}.tsp", digest
                )
                for name, digest in TSPLIB_DIGESTS.items()
            )
            sources.append(
                PaperSource(
                    "tsp",
                    "solutions",
                    "tsplib/solutions",
                    f"{TSPLIB_MIRROR}/solutions",
                    TSPLIB_SOLUTIONS_DIGEST,
                )
            )
        elif family == "mdkp":
            sources.extend(
                PaperSource("mdkp", name, f"orlib/{name}", f"{ORLIB_BASE}/{name}", digest)
                for name, digest in ORLIB_DIGESTS.items()
            )
        elif family == "qap":
            sources.extend(
                PaperSource("qap", name, f"qap/{name}.qap", f"{QAP_MIRROR}/{name}.qap", digest)
                for name, digest in QAP_DIGESTS.items()
            )
        else:
            raise ValueError(f"unknown paper-set family '{family}'")
    return tuple(sources)


def sha256_file(path: Path) -> str:
    """Compute the lowercase SHA-256 hexadecimal digest of `path`.

    Args:
        path (Path): Local file path.

    Returns:
        str: Lowercase 64-character SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_or_fetch(source: PaperSource, cache_dir: Path) -> Path:
    """Return a digest-verified local copy of `source`, downloading it if absent.

    Args:
        source (PaperSource): Pinned source record.
        cache_dir (Path): Root local cache directory.

    Returns:
        Path: Local file whose SHA-256 matches `source.sha256`.

    Raises:
        ValueError: If the cached or downloaded bytes fail SHA-256 verification.
    """
    dest = cache_dir / source.relative
    if dest.exists():
        if sha256_file(dest) == source.sha256:
            return dest
        dest.unlink()
        raise ValueError(f"Digest mismatch for cached {dest}; file removed.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(source.url, timeout=60) as response:
        partial.write_bytes(response.read())
    if sha256_file(partial) != source.sha256:
        partial.unlink()
        raise ValueError(f"Digest mismatch for {source.url}; file discarded.")
    partial.replace(dest)
    return dest


def run_native_solve(
    binary: Path,
    family: str,
    instance: Path,
    mode: str,
    total_evaluations: int,
    seed: int,
    index: int = 0,
) -> dict[str, Any]:
    """Execute `rko-paper-set solve` once and parse its verified JSON output.

    Args:
        binary (Path): Path to compiled `rko-paper-set` executable.
        family (str): `tsp`, `mdkp` or `qap`.
        instance (Path): Path to local instance file.
        mode (str): `default` or `multistart`.
        total_evaluations (int): Total evaluation budget across the portfolio.
        seed (int): Deterministic RNG seed.
        index (int): 0-based instance index for multi-instance OR-Library MDKP files.

    Returns:
        dict[str, Any]: Parsed JSON output document.

    Raises:
        RuntimeError: If the executable exits non-zero or verification fails.
    """
    cmd = [
        str(binary),
        "solve",
        "--family",
        family,
        "--instance",
        str(instance),
        "--index",
        str(index),
        "--mode",
        mode,
        "--total-evaluations",
        str(total_evaluations),
        "--seed",
        str(seed),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"rko-paper-set failed ({done.returncode}): {done.stderr.strip()}")
    payload: dict[str, Any] = json.loads(done.stdout)
    if not payload.get("verified", False):
        raise RuntimeError(f"rko-paper-set returned unverified result: {payload}")
    return payload


def relative_gap(family: str, objective: float, reference: float) -> float:
    """Compute the signed relative gap to a reference objective value.

    Args:
        family (str): `tsp` or `qap` (minimization) or `mdkp` (maximization).
        objective (float): Observed feasible objective value.
        reference (float): Reference optimum or best-known value.

    Returns:
        float: `(obj - ref) / ref` for minimization or `(ref - obj) / ref` for MDKP; negative
            when the objective is better than the reference.
    """
    if family == "mdkp":
        return (reference - objective) / reference
    return (objective - reference) / reference


def main() -> int:
    """Fetch pinned #178 sources into `--cache-dir` and print their verified manifest.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description="Fetch and verify #178 paper-set sources.")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--families", default="tsp,mdkp,qap")
    args = parser.parse_args()
    families = tuple(part.strip() for part in args.families.split(",") if part.strip())
    manifest = {}
    for src in all_sources(families):
        path = verify_or_fetch(src, args.cache_dir)
        manifest[f"{src.family}:{src.name}"] = {"path": str(path), "sha256": src.sha256}
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
