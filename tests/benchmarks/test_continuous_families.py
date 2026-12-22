"""Tests for the shifted Ackley and Rosenbrock families of the A/B gate.

Objective:
- Check that the compiled objectives equal the independent NumPy values, that the exact optimum
  scores zero, that hand-computed values match, that the gate builds deterministic and
  split-disjoint instances, and that malformed family names and inputs are refused.

Inputs/Outputs:
- Input: seeded random key vectors, shift vectors and small temporary instance caches.
- Output: pass or fail assertions.
"""

from __future__ import annotations

import hashlib
import math
import numpy as np
import pytest
from benchmarks.engines import gate_instances as gate
from benchmarks.engines.gate_support import GateReport
from benchmarks.problems.continuous import OPTIMUM
from benchmarks.problems.continuous import ContinuousLandscape
from pathlib import Path

KINDS = ("ackley", "rosenbrock")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dimension", [2, 7, 100])
def test_compiled_objective_matches_numpy_value(kind: str, dimension: int) -> None:
    """The Numba objective and the independent NumPy value agree on random keys.

    Args:
        kind (str): Landscape under test.
        dimension (int): Key count.
    """
    rng = np.random.default_rng(dimension)
    landscape = ContinuousLandscape(kind, rng.uniform(-1.0, 1.0, dimension))
    objective = landscape.compiled()
    for _ in range(5):
        keys = rng.random(dimension)
        assert objective(keys) == pytest.approx(landscape.value(keys), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_exact_optimum_scores_zero(kind: str) -> None:
    """Keys that map onto the shifts reach the reference value zero in both evaluations.

    Args:
        kind (str): Landscape under test.
    """
    shifts = np.random.default_rng(5).uniform(*gate.SHIFT_RANGES[kind], 30)
    landscape = ContinuousLandscape(kind, shifts)
    keys = (shifts - landscape.low) / landscape.width
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert OPTIMUM == 0.0
    assert landscape.value(keys) == pytest.approx(0.0, abs=1e-9)
    assert landscape.compiled()(keys) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_random_keys_never_score_below_the_optimum(kind: str) -> None:
    """Every random key vector scores at least the optimum, so gaps are nonnegative.

    Args:
        kind (str): Landscape under test.
    """
    rng = np.random.default_rng(11)
    landscape = ContinuousLandscape(kind, rng.uniform(-1.0, 1.0, 12))
    for _ in range(20):
        assert landscape.value(rng.random(12)) >= -1e-9


def test_hand_computed_values() -> None:
    """Match closed-form values of the two landscapes at chosen points."""
    rosenbrock = ContinuousLandscape("rosenbrock", [0.0, 0.0])
    point = (np.array([1.0, 0.0]) - rosenbrock.low) / rosenbrock.width
    assert rosenbrock.value(point) == pytest.approx(901.0, rel=1e-9)
    ackley = ContinuousLandscape("ackley", [0.0, 0.0])
    point = (np.array([1.0, 1.0]) - ackley.low) / ackley.width
    assert ackley.value(point) == pytest.approx(20.0 - 20.0 * math.exp(-0.2), rel=1e-9)
    assert ackley.compiled()(point) == pytest.approx(20.0 - 20.0 * math.exp(-0.2), rel=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_gate_builds_deterministic_instances(tmp_path: Path, kind: str) -> None:
    """Two builds of one split, in separate caches, produce identical digests and names.

    Args:
        tmp_path (Path): Isolated cache root.
        kind (str): Landscape under test.
    """
    family = f"{kind}-100"
    first = list(gate.GateInstances(tmp_path / "a", "test", 2).build(family))
    second = list(gate.GateInstances(tmp_path / "b", "test", 2).build(family))
    assert [item.sha256 for item in first] == [item.sha256 for item in second]
    assert [item.name for item in first] == [item.name for item in second]
    assert all(item.family == family and item.reference == 0.0 for item in first)


@pytest.mark.parametrize("kind", KINDS)
def test_gate_splits_are_disjoint(tmp_path: Path, kind: str) -> None:
    """Calibration, test and confirmation draw different shifts for the same index.

    Args:
        tmp_path (Path): Isolated cache root.
        kind (str): Landscape under test.
    """
    digests = {
        split: next(gate.GateInstances(tmp_path, split, 1).build(f"{kind}-100")).sha256
        for split in ("calibration", "test", "confirmation")
    }
    assert len(set(digests.values())) == 3


def test_landscape_shifts_are_independent_of_rastrigin(tmp_path: Path) -> None:
    """Ackley and Rastrigin of the same size and index do not share their shift vector.

    Args:
        tmp_path (Path): Isolated cache root.
    """
    ackley = next(gate.GateInstances(tmp_path, "test", 1).build("ackley-100"))
    rastrigin = next(gate.GateInstances(tmp_path, "test", 1).build("rastrigin-100"))
    assert ackley.sha256 != rastrigin.sha256


@pytest.mark.parametrize("kind", KINDS)
def test_built_instance_scores_zero_at_its_optimum(tmp_path: Path, kind: str) -> None:
    """The gate's independent scorer returns zero at the optimum of a built instance.

    Args:
        tmp_path (Path): Isolated cache root.
        kind (str): Landscape under test.
    """
    instance = next(gate.GateInstances(tmp_path, "test", 1).build(f"{kind}-100"))
    path = tmp_path / f"gate-{kind}" / f"{instance.name}.txt"
    landscape = ContinuousLandscape.from_file(kind, path)
    keys = (landscape.shifts - landscape.low) / landscape.width
    assert instance.score(keys) == pytest.approx(0.0, abs=1e-9)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == instance.sha256


def test_family_expansion_and_defaults() -> None:
    """Group names expand to their configured sizes and the default gate families are unchanged."""
    assert gate.expand_families(["ackley", "rosenbrock"]) == (
        "ackley-100",
        "ackley-300",
        "rosenbrock-100",
        "rosenbrock-300",
    )
    assert gate.expand_families(["knapsack", "rastrigin"]) == (
        "knapsack",
        "rastrigin-100",
        "rastrigin-300",
    )


@pytest.mark.parametrize(
    "family", ["ackley", "ackley-7", "ackley-0", "ackley-100x", "rosenbrock-1", "rosenbrock-200"]
)
def test_rejects_unknown_landscape_sizes(tmp_path: Path, family: str) -> None:
    """Unconfigured sizes and bare names are refused before any input is written.

    Args:
        tmp_path (Path): Isolated cache root.
        family (str): Malformed or unconfigured family name.
    """
    with pytest.raises(ValueError):
        list(gate.GateInstances(tmp_path, "test", 1).build(family))


def test_constructor_rejects_bad_landscapes() -> None:
    """Unknown kinds, single-coordinate or non-finite shifts, and wrong key counts are refused."""
    with pytest.raises(ValueError):
        ContinuousLandscape("sphere", [0.0, 0.0])
    with pytest.raises(ValueError):
        ContinuousLandscape("ackley", [0.0])
    with pytest.raises(ValueError):
        ContinuousLandscape("rosenbrock", [0.0, math.nan])
    with pytest.raises(ValueError):
        ContinuousLandscape("ackley", [0.0, 0.0]).value([0.5])


def test_from_file_rejects_count_mismatch(tmp_path: Path) -> None:
    """A file whose declared dimension differs from its shift count is refused.

    Args:
        tmp_path (Path): Directory for the malformed file.
    """
    path = tmp_path / "bad.txt"
    path.write_text("3\n0.1\n0.2\n")
    with pytest.raises(ValueError):
        ContinuousLandscape.from_file("ackley", path)


def test_floors_accept_the_new_families() -> None:
    """The new families parse as floor names and unknown names are still refused."""
    assert GateReport.parse_floors("ackley=0.1,rosenbrock=0.2") == {
        "ackley": 0.1,
        "rosenbrock": 0.2,
    }
    with pytest.raises(ValueError):
        GateReport.parse_floors("sphere=0.1")
