"""Automated tests for #208 Slice 0 reference fixture, parity, and baseline runner.

Objective:
- Verify reference fixture validation, deterministic semantics, cross-backend parity,
  and reproducible baseline CLI execution without introducing new public APIs.

Technical approach:
- Test malformed fixture/key rejection, all five pinned reference scenarios across both
  cost modes, tie-breaking sensitivity, and randomized structural invariants.
- Exercise `Callbacks`, `Numba`, and `NativeObjective` parity directly and inside `RKO`.
- Run a small baseline pass through `main()` and verify JSON output and noise allowlist.

Flow (pseudocode):
1. Validate canonical fixture acceptance and explicit rejection of malformed inputs.
2. Assert exact outcomes for all pinned cases, both cost modes, and tie-flip sensitivity.
3. Verify invariants and direct/solver parity across available Python, Numba, and C arms.
4. Run CLI end-to-end with `--output` and `--help`, plus document-noise allowlist checks.

Important criteria:
- Tests skip optional `numba` or `cc`/`_native` arms cleanly only when missing.
- Every returned solver solution is independently re-evaluated on the Python oracle.

Inputs/Outputs:
- Input: canonical and malformed fixtures, pinned vectors, and temporary CLI output path.
- Output: pytest assertions confirming exact semantics, parity, and baseline reporting.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import numpy as np
import pytest
import shutil
import subprocess
import sys
from benchmarks.engines.declarative_decoder_arms import PreparedArm
from benchmarks.engines.declarative_decoder_baseline import BaselineConfig
from benchmarks.engines.declarative_decoder_baseline import DeclarativeDecoderBaseline
from benchmarks.engines.declarative_decoder_baseline import main as baseline_main
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT
from benchmarks.engines.declarative_decoder_fixture import UNASSIGNED
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from pathlib import Path
from rko_solver import RKO
from tools import document_noise_gate

ROOT = Path(__file__).resolve().parents[2]


def _has_native() -> bool:
    """Return whether the compiled `rko_solver._native` extension is importable.

    Returns:
        bool: True when `_native` is installed.
    """
    return importlib.util.find_spec("rko_solver._native") is not None


def test_canonical_fixture_validates_and_has_stable_digest() -> None:
    """Canonical fixture passes validation and produces a deterministic 64-char SHA-256."""
    fixture = ReferenceAssignmentFixture.canonical()
    fixture.validate()
    digest = fixture.digest()
    assert len(digest) == 64
    assert digest == ReferenceAssignmentFixture.canonical().digest()
    arrays = fixture.as_arrays()
    assert all(not array.flags.writeable for array in arrays.values())


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"entity_count": 0}, "positive"),
        ({"resource_count": 0}, "positive"),
        ({"demands": (1, 1)}, "demands length"),
        ({"capacities": (2,)}, "capacities length"),
        ({"resource_costs": (10.0,)}, "resource_costs length"),
        ({"demands": (1, -1, 1)}, "non-negative"),
        ({"capacities": (2, -1)}, "non-negative"),
        ({"resource_costs": (10.0, -1.0)}, "non-negative"),
        ({"resource_costs": (10.0, float("nan"))}, "finite"),
        ({"infeasibility_penalty": float("inf")}, "finite"),
        ({"infeasibility_penalty": -5.0}, "non-negative"),
        ({"eligibility_offsets": (0, 2, 3)}, "eligibility_offsets length"),
        ({"eligibility_offsets": (1, 2, 3, 4)}, "offsets\\[0\\]"),
        ({"eligibility_offsets": (0, 2, 3, 3)}, "offsets\\[-1\\]"),
        ({"eligibility_offsets": (0, 3, 2, 4)}, "non-decreasing"),
        ({"eligibility_targets": (1, 0, 2, 0)}, "index valid resources"),
        ({"eligibility_targets": (1, -1, 1, 0)}, "index valid resources"),
    ],
)
def test_malformed_fixtures_are_rejected(overrides: dict[str, object], match: str) -> None:
    """Malformed counts, CSR offsets, bounds, capacities, or costs raise ValueError.

    Args:
        overrides (dict[str, object]): Fields to mutate on the canonical fixture.
        match (str): Expected substring regex in the raised ValueError message.
    """
    bad = dataclasses.replace(ReferenceAssignmentFixture.canonical(), **overrides)
    with pytest.raises(ValueError, match=match):
        bad.validate()


@pytest.mark.parametrize(
    ("keys", "cost_mode", "match"),
    [
        ((0.1, 0.2), COST_PER_ASSIGNMENT, "Expected 3 keys"),
        ((0.1, 0.2, 0.3, 0.4), COST_PER_ASSIGNMENT, "Expected 3 keys"),
        ((0.1, float("nan"), 0.3), COST_PER_ASSIGNMENT, "finite"),
        ((0.1, float("inf"), 0.3), COST_PER_ASSIGNMENT, "finite"),
        ((0.1, 0.2, 0.3), "unknown_mode", "cost_mode"),
    ],
)
def test_invalid_evaluation_inputs_are_rejected(
    keys: tuple[float, ...], cost_mode: str, match: str
) -> None:
    """Invalid key vectors or unknown cost modes raise ValueError before evaluation.

    Args:
        keys (tuple[float, ...]): Input key vector.
        cost_mode (str): Cost mode argument.
        match (str): Expected substring regex in the raised ValueError message.
    """
    fixture = ReferenceAssignmentFixture.canonical()
    with pytest.raises(ValueError, match=match):
        fixture.evaluate(keys, cost_mode=cost_mode)


def test_pinned_reference_cases_match_exact_outcomes_and_cost_modes() -> None:
    """All five pinned vectors match exact assignments, remaining capacity, and scores."""
    fixture = ReferenceAssignmentFixture.canonical()
    cases = fixture.reference_cases()
    assert len(cases) == 5
    for case in cases:
        linear = fixture.evaluate(case.keys, cost_mode=COST_PER_ASSIGNMENT)
        fixed = fixture.evaluate(case.keys, cost_mode=COST_FIXED_ACTIVATION)
        assert linear.order == case.expected_order
        assert linear.assignments == case.expected_assignments
        assert linear.remaining_capacity == case.expected_remaining
        assert linear.feasible == case.expected_feasible
        assert linear.objective == case.expected_per_assignment_objective
        assert linear.score == case.expected_per_assignment_score
        assert fixed.order == case.expected_order
        assert fixed.assignments == case.expected_assignments
        assert fixed.remaining_capacity == case.expected_remaining
        assert fixed.feasible == case.expected_feasible
        assert fixed.objective == case.expected_fixed_activation_objective
        assert fixed.score == case.expected_fixed_activation_score
    feasible_case = cases[0]
    assert feasible_case.expected_per_assignment_score == 45.0
    assert feasible_case.expected_fixed_activation_score == 35.0
    assert fixture.score(feasible_case.keys, cost_mode=COST_PER_ASSIGNMENT) == 45.0
    assert fixture.score(feasible_case.keys, cost_mode=COST_FIXED_ACTIVATION) == 35.0


def test_tie_breaking_boundary_flips_feasibility_deterministically() -> None:
    """Stable ID tie-breaking selects (0 before 1) at equal keys and flips when key[1] < key[0]."""
    fixture = ReferenceAssignmentFixture.canonical()
    tied = fixture.evaluate((0.5, 0.5, 0.1))
    assert tied.order == (2, 0, 1)
    assert tied.assignments == (1, UNASSIGNED, 0)
    assert tied.feasible is False
    assert tied.score == 1035.0
    flipped = fixture.evaluate((0.5, 0.499999, 0.1))
    assert flipped.order == (2, 1, 0)
    assert flipped.assignments == (0, 1, 0)
    assert flipped.feasible is True
    assert flipped.score == 45.0


def test_random_and_boundary_vectors_preserve_capacity_and_csr_invariants() -> None:
    """Capacity conservation, eligibility membership, and score composition always hold."""
    fixture = ReferenceAssignmentFixture.canonical()
    rng = np.random.default_rng(123)
    samples = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.9999, 0.9999, 0.0]),
        *[rng.random(fixture.entity_count) for _ in range(50)],
    ]
    for sample in samples:
        first = fixture.evaluate(sample, cost_mode=COST_PER_ASSIGNMENT)
        second = fixture.evaluate(sample, cost_mode=COST_PER_ASSIGNMENT)
        assert first == second
        assert sorted(first.order) == [0, 1, 2]
        used = [0, 0]
        for entity, resource in enumerate(first.assignments):
            if resource != UNASSIGNED:
                start = fixture.eligibility_offsets[entity]
                stop = fixture.eligibility_offsets[entity + 1]
                assert resource in fixture.eligibility_targets[start:stop]
                used[resource] += fixture.demands[entity]
        assert tuple(cap - u for cap, u in zip(fixture.capacities, used, strict=True)) == (
            first.remaining_capacity
        )
        assert all(rem >= 0 for rem in first.remaining_capacity)
        assert first.feasible == (first.unassigned_count == 0)
        expected_score = first.objective + fixture.infeasibility_penalty * first.unassigned_count
        assert first.score == expected_score


def test_cross_backend_parity_and_solver_execution() -> None:
    """All available existing backend paths match the reference oracle on pinned/random keys."""
    baseline = DeclarativeDecoderBaseline(
        config=BaselineConfig(max_evaluations=60, seeds=(0,), eval_repeats=20)
    )
    cases = baseline.verify_reference_cases()
    rng = np.random.default_rng(7)
    vectors = [np.asarray(case.keys, dtype=np.float64) for case in cases] + [
        np.ascontiguousarray(rng.random(3), dtype=np.float64) for _ in range(32)
    ]
    arms = [baseline.factory.callbacks_arm("python")]
    if _has_native():
        arms.append(baseline.factory.callbacks_arm("rust"))
        if importlib.util.find_spec("numba") is not None:
            numba_arm = baseline.factory.numba_arm()
            assert isinstance(numba_arm, PreparedArm)
            arms.append(numba_arm)
        if shutil.which("cc") is not None:
            c_arm = baseline.factory.native_c_arm()
            assert isinstance(c_arm, PreparedArm)
            arms.append(c_arm)
    for arm in arms:
        assert hasattr(arm, "direct_eval")
        try:
            checks, max_diff = baseline._verify_arm_parity(arm, vectors)
            assert checks == len(vectors)
            assert max_diff == 0.0
            result = RKO(
                arm.problem,
                engine=arm.engine,
                execution=arm.execution,
                algorithms=["SA"],
                n_jobs=1 if arm.engine == "rust" else None,
                max_evaluations=60,
                random_state=0,
            ).solve(20.0)
            oracle_score = baseline.fixture.score(result.keys, cost_mode=COST_PER_ASSIGNMENT)
            assert result.cost == pytest.approx(oracle_score, abs=1e-12)
        finally:
            if arm.cleanup is not None:
                arm.cleanup()


def test_baseline_runner_and_cli_produce_verified_report(tmp_path: Path) -> None:
    """Baseline CLI runs end-to-end, verifies provenance, and writes valid JSON output."""
    output_path = tmp_path / "slice0-baseline.json"
    exit_code = baseline_main(
        [
            "--max-evaluations",
            "50",
            "--seeds",
            "0",
            "--eval-repeats",
            "20",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    expected_digest = ReferenceAssignmentFixture.canonical().digest()
    assert payload["provenance"]["fixture_digest"] == expected_digest
    by_arm = {entry["arm"]: entry for entry in payload["arms"]}
    assert by_arm["python_callbacks_python"]["status"] == "ok"
    assert by_arm["python_callbacks_python"]["all_solves_verified"] is True
    assert by_arm["builtin_rust_problem"]["status"] == "not_equivalent"
    if _has_native():
        assert by_arm["python_callbacks_rust"]["status"] == "ok"
        if importlib.util.find_spec("numba") is not None:
            assert by_arm["numba_rust"]["status"] == "ok"
            assert by_arm["numba_rust"]["all_solves_verified"] is True
        if shutil.which("cc") is not None:
            assert by_arm["native_c_objective_rust"]["status"] == "ok"
            assert by_arm["native_c_objective_rust"]["all_solves_verified"] is True


def test_baseline_module_help_exits_cleanly() -> None:
    """Reproducible baseline module prints CLI usage from the repository root."""
    completed = subprocess.run(
        [sys.executable, "-m", "benchmarks.engines.declarative_decoder_baseline", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "usage:" in completed.stdout.lower()


def test_document_noise_gate_allows_slice0_adr_only() -> None:
    """Slice 0 ADR is allowlisted while lookalike docs remain rejected."""
    listing = "docs/declarative-decoder-adr.md\ndocs/declarative-decoder-notes.md"
    assert document_noise_gate._noise_paths(listing) == ["docs/declarative-decoder-notes.md"]
