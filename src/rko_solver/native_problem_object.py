"""Resolve the object a compiled or built-in problem hands to the native engine.

Objective:
- Give the solver one place that turns a stored problem definition into the native problem
  object, keeping the solver's public method short.

Technical approach:
- Compiled declarative programs and Numba problems expose `native()` and are unwrapped through
  it; any other object with a callable `native` attribute is called, and remaining objects
  are passed through unchanged.
- The function raises a runtime error for a missing problem, which the solver never reaches in
  normal use because callback problems use another path.

Flow (pseudocode):
1. Reject a missing problem with RuntimeError.
2. Unwrap `Numba` and `CompiledProgram` problems through `native()`.
3. Call a generic `native` factory when present, otherwise return the problem as it is.

Important criteria:
- Behaviour matches the former `RKO._native_object` method exactly.

Inputs/Outputs:
- Input: the stored problem definition or None.
- Output: the native problem object.
"""

from __future__ import annotations

from .declarative.program import CompiledProgram
from .orchestration.types import NativeProblem
from .problem import Numba
from typing import cast


def native_problem_object(problem: object | None) -> NativeProblem:
    """Return the native problem object for a stored problem definition.

    Args:
        problem (object | None): The solver's stored problem, or None when it has none.

    Returns:
        NativeProblem: The built-in or compiled problem passed to the native engine.

    Raises:
        RuntimeError: If the solver has no compiled problem object.
    """
    if problem is None:
        raise RuntimeError("The solver has no compiled problem object.")
    if isinstance(problem, (Numba, CompiledProgram)):
        return cast(NativeProblem, problem.native())
    native_factory = getattr(problem, "native", None)
    return cast(NativeProblem, native_factory() if callable(native_factory) else problem)
