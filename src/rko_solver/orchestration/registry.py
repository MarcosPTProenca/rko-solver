"""Metaheuristic registry and active-list entry parsing.

Objective:
- Map canonical metaheuristic names to their constructor specifications and resolve aliases.
- Parse active-portfolio entries (`NAME` or `NAME:K`) with bounded instance multiplicities.

Technical approach:
- Keep one immutable `MH_SPECS` table mapping every registered algorithm name to its `MhSpec`.
- Canonicalize aliases before validating integer multiplicity suffixes against per-algorithm caps.

Flow (pseudocode):
1. `canonical_mh_name` strips whitespace and maps any alias in `MH_ALIASES`.
2. `parse_mh_entry` splits optional `:K` multiplicity and validates `1 <= K <= 8`.

Important criteria:
- Non-ASCII digits, zero or out-of-range multiplicities raise ValueError.
- Every registered algorithm in `MH_SPECS` has matching parameter files and validation rules.

Inputs/Outputs:
- Input: raw algorithm names or `NAME:K` entries.
- Output: canonical names, multiplicities, and the `MH_SPECS` registry.
"""

from __future__ import annotations

from ..metaheuristics.acor import ACOR
from ..metaheuristics.brkga import BRKGA
from ..metaheuristics.brkga_cs import BRKGA_CS
from ..metaheuristics.de import DE
from ..metaheuristics.eda import EDA
from ..metaheuristics.eils import EILS
from ..metaheuristics.ga import GeneticAlgorithm
from ..metaheuristics.grasp import GRASP
from ..metaheuristics.ils import ILS
from ..metaheuristics.ipr import IPR
from ..metaheuristics.lns import LNS
from ..metaheuristics.multi_start import MultiStart
from ..metaheuristics.pso import PSO
from ..metaheuristics.sa import SA
from ..metaheuristics.ts import TS
from ..metaheuristics.vns import VNS
from .types import MhSpec

MH_ALIASES: dict[str, str] = {
    "GeneticAlgorithm": "GA",
}

MAX_INSTANCES_PER_ALGORITHM = 8
MAX_TOTAL_INSTANCES = 32

MH_SPECS: dict[str, MhSpec] = {
    "SA": MhSpec(
        constructor=SA,
        int_params=("sa_max",),
        float_params=("t0", "alpha", "beta_min", "beta_max"),
        supports_control=True,
    ),
    "MultiStart": MhSpec(constructor=MultiStart),
    "ILS": MhSpec(
        constructor=ILS,
        float_params=("beta_min", "beta_max"),
        supports_control=True,
    ),
    "VNS": MhSpec(
        constructor=VNS,
        int_params=("k_max",),
        float_params=("beta_min",),
        supports_control=True,
    ),
    "LNS": MhSpec(
        constructor=LNS,
        float_params=("beta_min", "beta_max", "t0", "alpha_lns"),
        supports_control=True,
    ),
    "GRASP": MhSpec(
        constructor=GRASP,
        float_params=("hs", "he"),
        supports_control=True,
    ),
    "BRKGA": MhSpec(
        constructor=BRKGA,
        int_params=("p",),
        float_params=("pe", "pm", "rhoe"),
        supports_control=True,
    ),
    "GA": MhSpec(
        constructor=GeneticAlgorithm,
        int_params=("size_pop",),
        float_params=("prob_cros", "prob_mut"),
        supports_control=True,
    ),
    "PSO": MhSpec(
        constructor=PSO,
        int_params=("p_size",),
        float_params=("c1", "c2", "w"),
        supports_control=True,
    ),
    "BRKGA_CS": MhSpec(
        constructor=BRKGA_CS,
        int_params=("p",),
        float_params=("pe", "pm", "rhoe"),
        supports_control=True,
    ),
    "IPR": MhSpec(constructor=IPR),
    "DE": MhSpec(
        constructor=DE,
        int_params=("p",),
        float_params=("cr", "f"),
        supports_control=True,
    ),
    "EILS": MhSpec(
        constructor=EILS,
        float_params=("beta_min", "beta_max", "nmax"),
    ),
    "EDA": MhSpec(
        constructor=EDA,
        int_params=("p",),
        float_params=("cut", "alpha", "epsilon", "pool_injection"),
        supports_control=True,
    ),
    "TS": MhSpec(
        constructor=TS,
        int_params=("max_no_improvement", "tabu_tenure"),
        float_params=("neighborhood_size", "beta_min", "beta_max"),
        supports_control=True,
    ),
    "ACOR": MhSpec(
        constructor=ACOR,
        int_params=("k", "m"),
        float_params=("q", "xi"),
        supports_control=True,
    ),
}


def canonical_mh_name(name: str) -> str:
    """Return the canonical metaheuristic name, resolving aliases.

    Args:
        name (str): Raw algorithm name or alias.

    Returns:
        str: Canonical algorithm identifier.
    """
    normalized = name.strip()
    return MH_ALIASES.get(normalized, normalized)


def _multiplicity_message(entry: str) -> str:
    """Describe a rejected `NAME:K` entry with the accepted range.

    Args:
        entry (str): The entry that failed validation.

    Returns:
        str: Message naming the entry and the valid multiplicity range.
    """
    return (
        f"Invalid metaheuristic entry {entry!r}: instance multiplicity must be an integer "
        f"from 1 to {MAX_INSTANCES_PER_ALGORITHM}."
    )


def parse_mh_entry(entry: str) -> tuple[str, int]:
    """Split one active-list entry into its canonical name and instance multiplicity.

    Args:
        entry (str): `NAME`, or `NAME:K` for K independent instances with K from 1 to
            `MAX_INSTANCES_PER_ALGORITHM`.

    Returns:
        tuple[str, int]: Canonical algorithm name and its number of instances.

    Raises:
        ValueError: If the multiplicity is not a plain integer or is outside the per-algorithm cap.
    """
    name, separator, count_text = entry.partition(":")
    if not separator:
        return canonical_mh_name(name), 1
    if not (count_text.isascii() and count_text.isdigit()):
        raise ValueError(_multiplicity_message(entry))
    count = int(count_text)
    if not 1 <= count <= MAX_INSTANCES_PER_ALGORITHM:
        raise ValueError(_multiplicity_message(entry))
    return canonical_mh_name(name), count
