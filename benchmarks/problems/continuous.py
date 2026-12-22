"""Shifted Ackley and Rosenbrock landscapes for the non-inferiority gate.

Objective:
- Provide two continuous benchmark landscapes, structurally different from shifted Rastrigin,
  whose global minimum value is exactly zero, so the gate scores them as absolute gaps.

Technical approach:
- Each key in `[0, 1)` maps linearly onto the landscape's standard domain and the seeded shift of
  its coordinate is subtracted. Ackley uses `[-5, 5)` and is multimodal with a single funnel;
  Rosenbrock uses `[-2.048, 2.048)` and is unimodal but non-separable, with a narrow curved valley
  that couples neighbouring coordinates.
- `ContinuousLandscape` owns the shift vector, builds a Numba objective over one key vector and
  evaluates the same formula independently in NumPy with different reductions, so the two can be
  checked against each other.

Flow (pseudocode):
1. Read the dimension and the shift vector from an instance file, or take the shifts directly.
2. Map each key to a coordinate `x = low + width * key` and subtract its shift `z = x - shift`.
3. Ackley: `-20 exp(-0.2 sqrt(mean(z^2))) - exp(mean(cos(2 pi z))) + 20 + e`.
   Rosenbrock: with `y = z + 1`, sum `100 (y[i+1] - y[i]^2)^2 + (1 - y[i])^2` over `i`.
4. Return the value. The global minimum is zero at `z = 0` for Ackley and at `y = 1` for
   Rosenbrock, that is at the coordinates given by the shifts.

Important criteria:
- Every shift drawn by the gate lies inside the key domain, so the optimum is reachable.
- Compiled and NumPy values agree to floating-point tolerance; the test suite checks this.
- Dimension must be at least 2, because Rosenbrock couples neighbouring coordinates.
- The reference value is exactly zero for both landscapes and is never estimated.

Inputs/Outputs:
- Input: landscape kind (`ackley` or `rosenbrock`), an instance path or a shift vector.
- Output: a Numba objective `(keys) -> float`, a NumPy value `(keys) -> float` and the reference
  `OPTIMUM` (zero).
"""

from __future__ import annotations

import math
import numba
import numpy as np
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Self

OPTIMUM = 0.0
MINIMUM_DIMENSION = 2
DOMAINS: dict[str, tuple[float, float]] = {
    "ackley": (-5.0, 10.0),
    "rosenbrock": (-2.048, 4.096),
}
TAU = 2.0 * math.pi
ACKLEY_EXPONENT_SCALE = -0.2
ACKLEY_AMPLITUDE = 20.0


class ContinuousLandscape:
    """Shifted continuous landscape with a Numba objective and an independent NumPy scorer.

    Responsibilities:
    - Validate the landscape kind, the shift vector and the instance file format.
    - Build the compiled objective over one key vector.
    - Evaluate key vectors with an independent NumPy formula of the same landscape.

    Attributes:
        kind (str): `ackley` or `rosenbrock`.
        shifts (np.ndarray): Per-coordinate offsets of the optimum, one per dimension.
        dimension (int): Number of keys and of coordinates.
        low (float): Lower bound of the coordinate domain.
        width (float): Width of the coordinate domain, so keys map to `low + width * key`.
    """

    def __init__(self, kind: str, shifts: Sequence[float] | np.ndarray) -> None:
        """Validate the kind and the shifts and store the landscape parameters.

        Args:
            kind (str): `ackley` or `rosenbrock`.
            shifts (Sequence[float] | np.ndarray): Finite shifts, at least two of them.

        Raises:
            ValueError: If the kind is unknown, the shifts are not one-dimensional, fewer than
                two, or not finite.
        """
        if kind not in DOMAINS:
            raise ValueError(f"Unknown landscape {kind!r}; use {sorted(DOMAINS)}.")
        values = np.asarray(shifts, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] < MINIMUM_DIMENSION:
            raise ValueError(f"A {kind} landscape needs at least {MINIMUM_DIMENSION} shifts.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Shifts must be finite.")
        self.kind = kind
        self.shifts = values
        self.dimension = int(values.shape[0])
        self.low, self.width = DOMAINS[kind]

    @classmethod
    def from_file(cls, kind: str, path: Path) -> Self:
        """Read a landscape from a file holding its dimension followed by one shift per line.

        Args:
            kind (str): `ackley` or `rosenbrock`.
            path (Path): Instance file written by the gate.

        Returns:
            Self: Landscape with the shifts stored in the file.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the dimension is not an integer, the number of shifts differs from it,
                or the kind or the shifts are invalid.
        """
        tokens = path.read_text(encoding="utf-8").split()
        size = int(tokens[0])
        shifts = [float(token) for token in tokens[1:]]
        if len(shifts) != size:
            raise ValueError(f"{path} declares {size} shifts but holds {len(shifts)}.")
        return cls(kind, shifts)

    def compiled(self) -> Callable[[np.ndarray], float]:
        """Build the Numba objective over one key vector.

        Returns:
            Callable[[np.ndarray], float]: Compiled function returning the landscape value.
        """
        shifts = self.shifts
        low = self.low
        width = self.width
        ackley = self.kind == "ackley"

        @numba.njit
        def objective(keys: np.ndarray) -> float:
            """Score one key vector.

            Args:
                keys (np.ndarray): Random keys in `[0, 1)`.

            Returns:
                float: Ackley or Rosenbrock value of the mapped coordinates.
            """
            dimension = keys.shape[0]
            if ackley:
                square_sum = 0.0
                cosine_sum = 0.0
                for index in range(dimension):
                    z = low + width * keys[index] - shifts[index]
                    square_sum += z * z
                    cosine_sum += math.cos(TAU * z)
                return (
                    -ACKLEY_AMPLITUDE
                    * math.exp(ACKLEY_EXPONENT_SCALE * math.sqrt(square_sum / dimension))
                    - math.exp(cosine_sum / dimension)
                    + ACKLEY_AMPLITUDE
                    + math.e
                )
            total = 0.0
            for index in range(dimension - 1):
                previous = low + width * keys[index] - shifts[index] + 1.0
                following = low + width * keys[index + 1] - shifts[index + 1] + 1.0
                total += 100.0 * (following - previous * previous) ** 2 + (1.0 - previous) ** 2
            return total

        return objective

    def value(self, keys: Sequence[float]) -> float:
        """Evaluate the landscape with NumPy reductions, independently of the compiled objective.

        Args:
            keys (Sequence[float]): Random keys in `[0, 1)`, one per dimension.

        Returns:
            float: Ackley or Rosenbrock value; zero at the optimum.

        Raises:
            ValueError: If the number of keys differs from the dimension.
        """
        vector = np.asarray(keys, dtype=np.float64)
        if vector.shape != (self.dimension,):
            raise ValueError(f"Expected {self.dimension} keys, got shape {vector.shape}.")
        coordinates = self.low + self.width * vector - self.shifts
        if self.kind == "ackley":
            root_mean_square = math.sqrt(float(np.mean(coordinates * coordinates)))
            cosine_mean = float(np.mean(np.cos(TAU * coordinates)))
            return float(
                -ACKLEY_AMPLITUDE * math.exp(ACKLEY_EXPONENT_SCALE * root_mean_square)
                - math.exp(cosine_mean)
                + ACKLEY_AMPLITUDE
                + math.e
            )
        shifted = coordinates + 1.0
        curvature = 100.0 * (shifted[1:] - shifted[:-1] ** 2) ** 2
        return float(np.sum(curvature + (1.0 - shifted[:-1]) ** 2))
