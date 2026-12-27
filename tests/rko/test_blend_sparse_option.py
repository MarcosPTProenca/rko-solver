"""Contract tests for the opt-in sparse blending kernel and mutation rate.

Objective:
- Verify that `blend_kernel` defaults to the legacy dense kernel and `blend_mutation_rate` to
  0.02, accept `dense`/`sparse` and rates within `[0, 1]`, and reject any other value before a
  search starts.
- Verify that the native `run` entry point receives the two new flags, that the default flags
  reproduce the legacy run, and that the public solver refuses the options outside the Rust
  engine.

Technical approach:
- Call the compiled `run` on a small Knapsack with one LNS search, which uses the cooperative
  Nelder-Mead blending path, varying only the two flags.
- Parse TOML settings with the orchestration parser and run the public solver with the Python
  engine to exercise the refusal path.

Flow (pseudocode):
1. Check the packaged defaults and the parsed `RunConfig` values.
2. Reject unknown kernel names and invalid rates at the native boundary.
3. Run LNS with the default and sparse flags under the same seed and evaluation cap.
4. Refuse the options in the public solver outside the Rust engine.

Important criteria:
- Tests check contracts and budgets only; they make no solution-quality or speed claim.
- The option stays experimental and opt-in; the default flags keep the legacy dense kernel.

Inputs/Outputs:
- Input: fixed Knapsack and LNS specifications, flag values and TOML settings.
- Output: native result dictionaries, parsed settings or configuration errors.
"""

from __future__ import annotations

import numpy as np
import pytest
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.orchestration.types import RunConfig

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 60
LNS_OFFLINE = [0.1, 0.3, 1.0, 0.95]
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"


def run_lns(kernel: str = "dense", rate: float = 0.02, seed: int = 5) -> dict:
    """Runs one LNS search on the Knapsack with the given blending flags.

    Args:
        kernel (str): Value of the tenth element of the native `flags` tuple.
        rate (float): Value of the eleventh element of the native `flags` tuple.
        seed (int): Base seed for the single-worker run.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the kernel name or the rate.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("LNS", LNS_OFFLINE, [], False)],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        (False, False, "current", "keep", False, "classic", 0, False, "exhaustive", kernel, rate),
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )


def parsed_run_config(**overrides: object) -> RunConfig:
    """Parses the packaged defaults with selected blending values substituted.

    Args:
        **overrides (object): Values written to `run` keys such as `blend_kernel`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects a value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"].update(overrides)
    return parse_run_config(cfg)


def test_packaged_defaults_are_dense_two_percent() -> None:
    """The packaged configuration keeps the legacy dense kernel at a 2% mutation rate."""
    run = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["run"]
    assert run["blend_kernel"] == "dense"
    assert run["blend_mutation_rate"] == 0.02


def test_parsed_defaults_when_keys_are_absent() -> None:
    """Missing blending keys parse to the dense kernel at 0.02."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    del cfg["run"]["blend_kernel"]
    del cfg["run"]["blend_mutation_rate"]
    parsed = parse_run_config(cfg)
    assert parsed.blend_kernel == "dense"
    assert parsed.blend_mutation_rate == 0.02


@pytest.mark.parametrize("rate", [0, 0.0, 0.01, 1, 1.0])
def test_valid_kernel_and_rate_are_accepted(rate: float) -> None:
    """Sparse kernel with rates from 0 to 1 parses unchanged.

    Args:
        rate (float): Mutation rate written to the settings.
    """
    parsed = parsed_run_config(blend_kernel="sparse", blend_mutation_rate=rate)
    assert parsed.blend_kernel == "sparse"
    assert parsed.blend_mutation_rate == float(rate)


@pytest.mark.parametrize("kernel", ["fallback", "Sparse", "", 3])
def test_unknown_kernel_is_rejected_by_the_parser(kernel: object) -> None:
    """Kernel names other than `dense` and `sparse` raise ValueError.

    Args:
        kernel (object): Rejected value for `run.blend_kernel`.
    """
    with pytest.raises(ValueError, match="blend_kernel"):
        parsed_run_config(blend_kernel=kernel)


@pytest.mark.parametrize("rate", [-0.1, 1.5, True, "0.02", float("nan")])
def test_invalid_rate_is_rejected_by_the_parser(rate: object) -> None:
    """Rates that are not finite numbers within `[0, 1]` raise ValueError.

    Args:
        rate (object): Rejected value for `run.blend_mutation_rate`.
    """
    with pytest.raises(ValueError, match="blend_mutation_rate"):
        parsed_run_config(blend_mutation_rate=rate)


def test_default_flags_reproduce_the_legacy_run() -> None:
    """Explicit dense 0.02 flags give the same result as the legacy seven-element flags."""
    legacy_problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    legacy = native.run(
        legacy_problem,
        [("LNS", LNS_OFFLINE, [], False)],
        30.0,
        5,
        8,
        1,
        0,
        1,
        (False, False, "current", "keep", False, "classic", 0),
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )
    explicit = run_lns("dense", 0.02, seed=5)
    assert explicit["cost"] == legacy["cost"]
    assert np.array_equal(explicit["keys"], legacy["keys"])


@pytest.mark.parametrize("kernel", ["dense", "sparse"])
def test_both_kernels_run_to_the_evaluation_budget(kernel: str) -> None:
    """Each kernel completes the bounded LNS run and never exceeds the evaluation cap.

    Args:
        kernel (str): Blending kernel under test.
    """
    result = run_lns(kernel, 0.01, seed=9)
    for report in result["reports"]:
        assert report["evaluations"] <= MAX_EVALUATIONS
    assert np.isfinite(result["cost"])


def test_native_layer_rejects_an_unknown_kernel_before_any_search() -> None:
    """The native boundary raises ValueError for a kernel name it does not know."""
    with pytest.raises(ValueError, match="blend kernel"):
        run_lns("fallback", 0.02)


@pytest.mark.parametrize("rate", [-0.5, 1.5, float("nan")])
def test_native_layer_rejects_an_invalid_rate(rate: float) -> None:
    """The native boundary raises ValueError for a rate outside `[0, 1]`.

    Args:
        rate (float): Rejected mutation probability.
    """
    with pytest.raises(ValueError, match="blend mutation rate"):
        run_lns("sparse", rate)


def test_public_solver_refuses_sparse_blending_outside_rust(tmp_path: Path) -> None:
    """The public solver rejects `blend_kernel = "sparse"` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nblend_kernel = "sparse"\n'
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )

    def decode(point: np.ndarray) -> list[int]:
        """Decodes two keys into a permutation placeholder.

        Args:
            point (np.ndarray): Random keys in `[0, 1)`.

        Returns:
            list[int]: Index order of the keys.
        """
        return list(np.argsort(point))

    def objective(point: list[int]) -> float:
        """Scores a two-element permutation.

        Args:
            point (list[int]): Decoded permutation.

        Returns:
            float: Objective value.
        """
        return float(point[0] + 2 * point[1])

    with pytest.raises(ValueError, match="blend_kernel.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine="python",
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)


@pytest.mark.parametrize(
    ("kernel", "rate"),
    [("dense", 0.01), ("sparse", 0.01), ("dense", 0.02), ("sparse", 0.02)],
)
def test_rate_and_kernel_are_selected_independently(kernel: str, rate: float) -> None:
    """Every kernel accepts the 1% and 2% rates, so the rate is independent of the kernel.

    Args:
        kernel (str): Blending kernel written to `run.blend_kernel`.
        rate (float): Mutation rate written to `run.blend_mutation_rate`.
    """
    parsed = parsed_run_config(blend_kernel=kernel, blend_mutation_rate=rate)
    assert parsed.blend_kernel == kernel
    assert parsed.blend_mutation_rate == rate
    result = run_lns(kernel, rate, seed=9)
    assert np.isfinite(result["cost"])


@pytest.mark.parametrize("kernel", ["dense", "sparse"])
@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_probability_bounds_run_through_the_native_boundary(kernel: str, rate: float) -> None:
    """Rates 0 and 1 complete the bounded run within the evaluation cap for both kernels.

    Args:
        kernel (str): Blending kernel under test.
        rate (float): Boundary mutation probability.
    """
    result = run_lns(kernel, rate, seed=4)
    for report in result["reports"]:
        assert report["evaluations"] <= MAX_EVALUATIONS
    assert np.isfinite(result["cost"])


def deterministic_fields(report: dict) -> dict:
    """Drops the wall-clock fields of a native per-search report.

    Args:
        report (dict): Native per-search report.

    Returns:
        dict: Report without the `elapsed` and `budget` timing entries.
    """
    return {key: value for key, value in report.items() if key not in ("elapsed", "budget")}


@pytest.mark.parametrize("kernel", ["dense", "sparse"])
def test_seeded_single_worker_run_is_reproducible(kernel: str) -> None:
    """The same seed, kernel and rate give identical keys, cost and per-search reports.

    Args:
        kernel (str): Blending kernel under test.
    """
    first = run_lns(kernel, 0.01, seed=12)
    second = run_lns(kernel, 0.01, seed=12)
    assert first["cost"] == second["cost"]
    assert np.array_equal(first["keys"], second["keys"])
    assert [deterministic_fields(report) for report in first["reports"]] == [
        deterministic_fields(report) for report in second["reports"]
    ]


@pytest.mark.parametrize("kernel", ["dense", "sparse"])
def test_returned_cost_is_independently_verified(kernel: str) -> None:
    """The reported cost equals the independent native objective evaluated on the returned keys.

    Args:
        kernel (str): Blending kernel under test.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    result = run_lns(kernel, 0.01, seed=15)
    assert problem.evaluate(result["keys"]) == pytest.approx(result["cost"])
