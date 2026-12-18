"""Unified compilation and verified native solving across RKO modeling and decoder IRs.

Objective:
- Provide a single coherent compilation boundary (`compile_problem`, `solve_compiled`)
  that lowers `MathModel`, `MathModelIR`, `CompiledLinearModel`, `DecoderProgramBuilder`,
  `DecoderProgramIR`, and declarative `Decoder`/`DecoderIR` into compiled Rust problems.

Technical approach:
- Dispatch strictly by typed IR/builder class without silent fallback to Python callbacks.
- Reuse `CompiledMathModel`, `CompiledDecoderProgram`, and `CompiledProgram` so every
  supported representation executes natively through `RKO(..., engine='rust')`.
- Optionally verify decoded incumbents against the corresponding independent Python oracle
  (`MathModelOracle` or `DecoderProgramOracle`) and return a unified `CompiledSolveOutcome`.

Flow (pseudocode):
1. Accept a supported modeling or decoder specification.
2. Compile once into its native Rust problem wrapper (`compile_problem`).
3. Run `RKO(compiled, engine='rust', ...)` and decode the incumbent (`solve_compiled`).
4. Cross-check objective and feasibility against the independent oracle when requested.

Important criteria:
- Arbitrary Python callables or unsupported objects raise `TypeError` explicitly.
- Zero changes to existing metaheuristic or engine semantics.

Inputs/Outputs:
- Input: typed model/decoder spec and RKO solve parameters.
- Output: compiled native problem wrapper or verified `CompiledSolveOutcome`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from rko_solver.declarative import CompiledProgram
from rko_solver.declarative import Decoder
from rko_solver.declarative import DecoderData
from rko_solver.modeling.linear import CompiledLinearModel
from rko_solver.modeling.math_ir import MathModel
from rko_solver.modeling.math_ir import MathModelIR
from rko_solver.modeling.math_oracle import MathModelOracle
from rko_solver.modeling.math_program import CompiledMathModel
from rko_solver.modeling.math_program import MathModelEvaluation
from rko_solver.modeling.program_ir import CompiledDecoderProgram
from rko_solver.modeling.program_ir import DecodedProgramResult
from rko_solver.modeling.program_ir import DecoderProgramBuilder
from rko_solver.modeling.program_ir import DecoderProgramIR
from rko_solver.modeling.program_oracle import DecoderProgramOracle
from typing import TYPE_CHECKING
from typing import Literal
from typing import TypedDict
from typing import Unpack

if TYPE_CHECKING:
    from rko_solver.solver import RKOResult

_SOLVE_OPTION_KEYS = frozenset(
    {
        "time_limit",
        "algorithms",
        "n_jobs",
        "random_state",
        "max_evaluations",
        "scoring",
        "penalty_weight",
        "verify_oracle",
    }
)


class CompiledSolveOptions(TypedDict, total=False):
    """Optional search and oracle-verification settings for `solve_compiled`.

    Responsibilities:
    - Preserve the typed keyword contract of `solve_compiled` with bounded parameter count.

    Attributes:
        time_limit (float): Positive wall-clock budget in seconds.
        algorithms (Sequence[str] | None): Metaheuristic portfolio names.
        n_jobs (int | None): Native Rust worker count.
        random_state (int | None): Deterministic RNG seed.
        max_evaluations (int | None): Per-algorithm evaluation cap.
        scoring (Literal["feasibility_first", "weighted_penalty"]): Math model scoring policy.
        penalty_weight (float | None): Weight when `scoring="weighted_penalty"`.
        verify_oracle (bool): Cross-check incumbent against the independent oracle.
    """

    time_limit: float
    algorithms: Sequence[str] | None
    n_jobs: int | None
    random_state: int | None
    max_evaluations: int | None
    scoring: Literal["feasibility_first", "weighted_penalty"]
    penalty_weight: float | None
    verify_oracle: bool


CompiledSpec = CompiledMathModel | CompiledDecoderProgram | CompiledProgram
CompilableInput = (
    MathModel
    | MathModelIR
    | CompiledLinearModel
    | DecoderProgramBuilder
    | DecoderProgramIR
    | Decoder
    | CompiledSpec
)
SpecKind = Literal["math_model", "decoder_program", "declarative_decoder"]


@dataclass(frozen=True)
class CompiledSolveOutcome:
    """Unified verified outcome returned by `solve_compiled`.

    Responsibilities:
    - Pair the native `RKOResult` with its decoded witness, IR digest, and oracle parity flag.

    Attributes:
        spec_kind (SpecKind): Compiled problem family identifier.
        digest (str): Canonical IR digest (empty string when lowered directly from raw linear data).
        result (RKOResult): Native Rust portfolio solve result.
        witness (MathModelEvaluation | DecodedProgramResult | object): Decoded incumbent witness.
        feasible (bool): Whether the decoded incumbent satisfies all constraints.
        objective (float): Unpenalized objective of the decoded incumbent.
        oracle_verified (bool): True when cross-checked against the independent Python oracle.
    """

    spec_kind: SpecKind
    digest: str
    result: RKOResult
    witness: MathModelEvaluation | DecodedProgramResult | object
    feasible: bool
    objective: float
    oracle_verified: bool


def compile_problem(
    spec: CompilableInput,
    *,
    scoring: Literal["feasibility_first", "weighted_penalty"] = "feasibility_first",
    penalty_weight: float | None = None,
    decoder_data: DecoderData | None = None,
) -> CompiledSpec:
    """Compile any supported RKO model or decoder specification into a native Rust problem.

    Args:
        spec (CompilableInput): `MathModel`, `MathModelIR`, `CompiledLinearModel`,
            `DecoderProgramBuilder`, `DecoderProgramIR`, `Decoder`, or an
            already-compiled native wrapper.
        scoring (Literal["feasibility_first", "weighted_penalty"]): Scoring policy when
            compiling a `MathModel` or `MathModelIR`.
        penalty_weight (float | None): Positive penalty weight when `scoring='weighted_penalty'`.
        decoder_data (DecoderData | None): Instance data required when compiling a `Decoder`.

    Returns:
        CompiledSpec: Compiled Rust wrapper (`CompiledMathModel`, `CompiledDecoderProgram`,
            or `CompiledProgram`).

    Raises:
        TypeError: If `spec` is an unsupported object or raw Python callback.
        ValueError: If a `Decoder` is passed without `decoder_data`.
    """
    if isinstance(spec, (CompiledMathModel, CompiledDecoderProgram, CompiledProgram)):
        return spec
    compiled = _compile_math_or_program(spec, scoring=scoring, penalty_weight=penalty_weight)
    if compiled is not None:
        return compiled
    if isinstance(spec, Decoder):
        if decoder_data is None:
            raise ValueError("Compiling a declarative Decoder requires 'decoder_data'.")
        return spec.compile(decoder_data)
    raise TypeError(
        f"Unsupported specification type {type(spec).__name__!r}; expected MathModel, "
        "MathModelIR, CompiledLinearModel, DecoderProgramBuilder, DecoderProgramIR, "
        "or Decoder (arbitrary Python callbacks are not silently wrapped)."
    )


def _compile_math_or_program(
    spec: object,
    *,
    scoring: Literal["feasibility_first", "weighted_penalty"],
    penalty_weight: float | None,
) -> CompiledMathModel | CompiledDecoderProgram | None:
    """Compile supported math-model or decoder-program specifications.

    Args:
        spec (object): Candidate model or decoder-program input.
        scoring (Literal["feasibility_first", "weighted_penalty"]): Math model scoring policy.
        penalty_weight (float | None): Weight when `scoring="weighted_penalty"`.

    Returns:
        CompiledMathModel | CompiledDecoderProgram | None: Compiled problem, or `None` when
            `spec` is not in these two IR families.
    """
    if isinstance(spec, MathModel):
        return spec.compile(target="rust", scoring=scoring, penalty_weight=penalty_weight)
    if isinstance(spec, MathModelIR):
        return CompiledMathModel.from_ir(spec, scoring=scoring, penalty_weight=penalty_weight)
    if isinstance(spec, CompiledLinearModel):
        return CompiledMathModel.from_compiled_linear_model(spec)
    if isinstance(spec, (DecoderProgramBuilder, DecoderProgramIR)):
        return spec.compile()
    return None


def solve_compiled(
    spec: CompilableInput,
    **options: Unpack[CompiledSolveOptions],
) -> CompiledSolveOutcome:
    """Compile a supported specification to Rust, solve natively, and optionally verify via oracle.

    Args:
        spec (CompilableInput): Supported model or decoder specification.
        options (CompiledSolveOptions): Optional `time_limit`, `algorithms`, `n_jobs`,
            `random_state`, `max_evaluations`, `scoring`, `penalty_weight`, and `verify_oracle`.

    Returns:
        CompiledSolveOutcome: Unified native solve result, witness, and verification status.

    Raises:
        TypeError: If an unknown keyword argument is passed.
        RuntimeError: If oracle verification detects a discrepancy against Rust decoding.
    """
    from rko_solver.solver import RKO

    unknown = set(options) - _SOLVE_OPTION_KEYS
    if unknown:
        bad = sorted(unknown)[0]
        raise TypeError(f"solve_compiled() got an unexpected keyword argument {bad!r}")
    algorithms = options.get("algorithms", ("SA", "ILS"))
    compiled = compile_problem(
        spec,
        scoring=options.get("scoring", "feasibility_first"),
        penalty_weight=options.get("penalty_weight"),
    )
    result = RKO(
        compiled,
        engine="rust",
        algorithms=list(algorithms) if algorithms is not None else None,
        n_jobs=options.get("n_jobs", 2),
        random_state=options.get("random_state", 7),
        max_evaluations=options.get("max_evaluations", 1000),
    ).solve(options.get("time_limit", 5.0))
    return _decode_and_verify(compiled, result, verify_oracle=options.get("verify_oracle", True))


def _decode_and_verify(
    compiled: CompiledSpec,
    result: RKOResult,
    *,
    verify_oracle: bool,
) -> CompiledSolveOutcome:
    """Decode the incumbent solution and cross-check with the independent Python oracle.

    Args:
        compiled (CompiledSpec): Compiled native problem wrapper.
        result (RKOResult): Completed native solve result.
        verify_oracle (bool): Whether to run independent oracle verification.

    Returns:
        CompiledSolveOutcome: Verified outcome record.
    """
    if isinstance(compiled, CompiledMathModel):
        return _verify_math_outcome(compiled, result, verify_oracle=verify_oracle)
    if isinstance(compiled, CompiledDecoderProgram):
        return _verify_program_outcome(compiled, result, verify_oracle=verify_oracle)
    dec_witness = compiled.decode(result.keys)
    return CompiledSolveOutcome(
        spec_kind="declarative_decoder",
        digest="",
        result=result,
        witness=dec_witness,
        feasible=dec_witness.feasible,
        objective=dec_witness.objective,
        oracle_verified=False,
    )


def _verify_math_outcome(
    compiled: CompiledMathModel,
    result: RKOResult,
    *,
    verify_oracle: bool,
) -> CompiledSolveOutcome:
    """Decode a compiled math model witness and verify it with `MathModelOracle`.

    Args:
        compiled (CompiledMathModel): Compiled native math model.
        result (RKOResult): Completed native solve result.
        verify_oracle (bool): Whether to run independent oracle verification.

    Returns:
        CompiledSolveOutcome: Verified math-model outcome record.

    Raises:
        RuntimeError: If Rust and oracle disagree beyond floating-point tolerance.
    """
    witness = compiled.decode(result.keys)
    verified = False
    if verify_oracle:
        report = MathModelOracle(compiled.ir).verify(witness.values)
        if report.feasible != witness.feasible or not math.isclose(
            report.objective, witness.objective, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise RuntimeError(
                f"MathModelOracle mismatch: rust=({witness.feasible}, {witness.objective}) "
                f"oracle=({report.feasible}, {report.objective})"
            )
        verified = True
    return CompiledSolveOutcome(
        spec_kind="math_model",
        digest=compiled.ir.digest(),
        result=result,
        witness=witness,
        feasible=witness.feasible,
        objective=witness.objective,
        oracle_verified=verified,
    )


def _verify_program_outcome(
    compiled: CompiledDecoderProgram,
    result: RKOResult,
    *,
    verify_oracle: bool,
) -> CompiledSolveOutcome:
    """Decode a compiled decoder program witness and verify it with `DecoderProgramOracle`.

    Args:
        compiled (CompiledDecoderProgram): Compiled native decoder program.
        result (RKOResult): Completed native solve result.
        verify_oracle (bool): Whether to run independent oracle verification.

    Returns:
        CompiledSolveOutcome: Verified decoder-program outcome record.

    Raises:
        RuntimeError: If Rust and oracle disagree beyond floating-point tolerance.
    """
    prog_witness = compiled.decode(result.keys)
    verified = False
    if verify_oracle:
        oracle_out = DecoderProgramOracle(compiled.ir).decode(result.keys)
        if (
            oracle_out.feasible != prog_witness.feasible
            or oracle_out.output_i64 != prog_witness.output_i64
            or not math.isclose(
                oracle_out.objective, prog_witness.objective, rel_tol=1e-9, abs_tol=1e-9
            )
        ):
            raise RuntimeError(
                f"DecoderProgramOracle mismatch: rust={prog_witness} oracle={oracle_out}"
            )
        verified = True
    return CompiledSolveOutcome(
        spec_kind="decoder_program",
        digest=compiled.ir.digest(),
        result=result,
        witness=prog_witness,
        feasible=prog_witness.feasible,
        objective=prog_witness.objective,
        oracle_verified=verified,
    )
