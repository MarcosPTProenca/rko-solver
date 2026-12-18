"""Serializable decoder programs and native execution boundary.

Objective:
- Validate schema versions and expose compiled decoder evaluation.

Technical approach:
- Keep canonical payloads separate from the native runner.

Flow (pseudocode):
1. Validate the serialized payload.
2. Compile it through the native runner.
3. Decode a candidate into a structured result.

Important criteria:
- Preserve schema version, constants, and output diagnostics.

Inputs/Outputs:
- Input: Serialized program payloads and random-key vectors.
- Output: Canonical specifications or native evaluation results.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
from ._program_scalar import ProgramIRValidationError
from ._program_scalar import _check_finite_float
from ._program_scalar import _check_int
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PROGRAM_IR_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DecodedProgramResult:
    """Structured decode witness returned by `CompiledDecoderProgram` or `DecoderProgramOracle`.

    Responsibilities:
    - Report unpenalized objective, scalar minimization score, feasibility, violations,
      fuel consumed, and declared phenotype outputs.

    Attributes:
        objective (float): Unpenalized objective value set by the program.
        score (float): Scalar minimization score returned to RKO.
        feasible (bool): True iff zero positive violations were recorded.
        max_violation (float): Maximum recorded violation amount.
        total_violation (float): Sum of recorded violation amounts.
        fuel_used (int): Runtime fuel steps consumed.
        output_i64 (tuple[int, ...]): Integer phenotype output array (empty if undeclared).
        output_f64 (tuple[float, ...]): Float phenotype output array (empty if undeclared).
    """

    objective: float
    score: float
    feasible: bool
    max_violation: float
    total_violation: float
    fuel_used: int
    output_i64: tuple[int, ...]
    output_f64: tuple[float, ...]

    @classmethod
    def from_native(cls, raw: Mapping[str, Any]) -> DecodedProgramResult:
        """Construct a `DecodedProgramResult` from a native `_native` outcome dictionary.

        Args:
            raw (Mapping[str, Any]): Witness dictionary returned by Rust.

        Returns:
            DecodedProgramResult: Typed immutable decode witness.
        """
        out_i64 = tuple(int(v) for v in raw["output_i64"])
        out_f64 = tuple(float(v) for v in raw["output_f64"])
        return cls(
            output_i64=out_i64,
            output_f64=out_f64,
            fuel_used=int(raw["fuel_used"]),
            feasible=bool(raw["feasible"]),
            objective=float(raw["objective"]),
            score=float(raw["score"]),
            max_violation=float(raw["max_violation"]),
            total_violation=float(raw["total_violation"]),
        )


@dataclass(frozen=True)
class DecoderProgramIR:
    """Versioned, immutable, JSON-serializable programmable decoder IR.

    Responsibilities:
    - Hold the complete typed program specification independent of runtime execution.
    - Provide deterministic canonical JSON serialization and SHA-256 digesting.
    - Compile directly to a native Rust `CompiledDecoderProgram`.

    Attributes:
        payload (dict[str, Any]): Validated plain-dictionary IR payload.
    """

    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of the JSON-compatible IR dictionary.

        Returns:
            dict[str, Any]: Deep-copied IR dictionary.
        """
        return json.loads(self.to_json())

    def to_json(self) -> str:
        """Serialize the IR to canonical sorted-key JSON.

        Returns:
            str: Canonical JSON representation.
        """
        return json.dumps(self.payload, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def digest(self) -> str:
        """Compute the deterministic SHA-256 hex digest of this IR.

        Returns:
            str: 64-character lowercase hexadecimal SHA-256 digest.
        """
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecoderProgramIR:
        """Construct and validate a `DecoderProgramIR` from a dictionary.

        Args:
            data (dict[str, Any]): Candidate IR dictionary.

        Returns:
            DecoderProgramIR: Validated immutable IR.

        Raises:
            ProgramIRValidationError: If schema version or top-level fields are invalid.
        """
        if not isinstance(data, dict):
            raise ProgramIRValidationError("INVALID_IR", "DecoderProgramIR payload must be a dict.")
        schema = data.get("schema_version")
        if schema != PROGRAM_IR_SCHEMA_VERSION:
            raise ProgramIRValidationError(
                "UNSUPPORTED_SCHEMA",
                f"Expected schema_version {PROGRAM_IR_SCHEMA_VERSION}, got {schema!r}.",
            )
        key_dim = _check_int(data.get("key_dimension"), "key_dimension")
        if key_dim <= 0:
            raise ProgramIRValidationError("INVALID_DIMENSION", "key_dimension must be positive.")
        max_fuel = _check_int(data.get("max_fuel"), "max_fuel")
        if max_fuel <= 0:
            raise ProgramIRValidationError("INVALID_FUEL", "max_fuel must be positive.")
        penalty = _check_finite_float(data.get("infeasibility_penalty"), "infeasibility_penalty")
        if penalty < 0.0:
            raise ProgramIRValidationError(
                "INVALID_PENALTY", "infeasibility_penalty must be finite and non-negative."
            )
        canonical = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
        return cls(payload=canonical)

    @classmethod
    def from_json(cls, raw: str) -> DecoderProgramIR:
        """Deserialize and validate a `DecoderProgramIR` from a JSON string.

        Args:
            raw (str): JSON string produced by `to_json()`.

        Returns:
            DecoderProgramIR: Validated immutable IR.

        Raises:
            ProgramIRValidationError: If JSON or IR structure is invalid.
        """
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProgramIRValidationError("INVALID_JSON", f"Malformed IR JSON: {exc}") from exc
        return cls.from_dict(loaded)

    def compile(self) -> CompiledDecoderProgram:
        """Compile this IR into a Rust `CompiledDecoderProgram`.

        Returns:
            CompiledDecoderProgram: Compiled native problem ready for `RKO(..., engine='rust')`.

        Raises:
            ProgramIRValidationError: If Rust compile-time validation rejects the IR.
        """
        return CompiledDecoderProgram.from_ir(self)


class CompiledDecoderProgram:
    """Native Rust wrapper for a compiled `DecoderProgramIR`.

    Responsibilities:
    - Expose `dimension`, `evaluate`, `decode`, `native()`, and `to_ir()` for `RKO`.
    - Transfer the validated IR dictionary once to Rust `CompiledDecoderProgramProblem`.

    Attributes:
        ir (DecoderProgramIR): Frozen source IR.
        digest (str): Canonical SHA-256 IR digest.
        dimension (int): Expected random-key vector length.
    """

    def __init__(self, ir: DecoderProgramIR, native_problem: object) -> None:
        """Wrap an already-compiled native `CompiledDecoderProgramProblem`.

        Args:
            ir (DecoderProgramIR): Source IR.
            native_problem (object): Frozen PyO3 `CompiledDecoderProgramProblem`.
        """
        self.ir = ir
        native_ref: Any = native_problem
        self._native: Any = native_ref
        self.digest = ir.digest()
        self.dimension = int(native_ref.dimension)

    @classmethod
    def from_ir(cls, ir: DecoderProgramIR) -> CompiledDecoderProgram:
        """Compile a `DecoderProgramIR` into a native Rust problem object.

        Args:
            ir (DecoderProgramIR): Validated decoder program IR.

        Returns:
            CompiledDecoderProgram: Compiled native wrapper.

        Raises:
            ProgramIRValidationError: If Rust static validation rejects the IR.
        """
        from rko_solver.engines.rust.runner import NativeRunner

        native_mod = NativeRunner.module()
        payload = ir.to_dict()
        payload["program_digest"] = ir.digest()
        try:
            native_problem = native_mod.CompiledDecoderProgramProblem(payload)
        except ValueError as exc:
            message = str(exc)
            code = "RUST_VALIDATION_ERROR"
            if message.startswith("[") and "]" in message:
                code = message[1 : message.index("]")]
            raise ProgramIRValidationError(code, message) from exc
        return cls(ir=ir, native_problem=native_problem)

    def native(self) -> object:
        """Return the frozen PyO3 `CompiledDecoderProgramProblem` for native RKO search.

        Returns:
            object: Native `CompiledDecoderProgramProblem`.
        """
        return self._native

    def to_ir(self) -> DecoderProgramIR:
        """Return the immutable `DecoderProgramIR` that produced this compiled program.

        Returns:
            DecoderProgramIR: Frozen IR.
        """
        return self.ir

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> float:
        """Evaluate the scalar minimization score for a random-key vector in Rust.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `dimension`.

        Returns:
            float: Scalar minimization score.
        """
        return float(self._native.evaluate(keys))

    def decode(self, keys: Sequence[float] | np.ndarray) -> DecodedProgramResult:
        """Decode a random-key vector in Rust and return the full structured outcome witness.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `dimension`.

        Returns:
            DecodedProgramResult: Objective, score, feasibility, violations, fuel, and outputs.
        """
        raw = self._native.decode(keys)
        return DecodedProgramResult.from_native(raw)
