"""Tests for the opt-in binary epoch reward of the Python Q-learning controller.

Objective:
- Verify that the Python binary reward matches `QLearning::binary_epoch_reward` of the Rust
  engine on the same sample of incumbents and candidates, including ties and negative or zero
  objectives.
- Verify that the flag takes precedence over the progress schedule and that the default
  remains the magnitude reward.

Technical approach:
- Call the static rule `QLearningController.binary_reward` on a table pinned to the Rust unit
  test values, then drive `reward` through the instance flag.
- Compare against `relative_reward` and `progress_reward` to prove the flag changes the result.

Flow (pseudocode):
1. Check the pinned sample against the static binary rule.
2. Enable the flag on a controller and check `reward` for improvement, tie and worsening.
3. Check that the default controller and the default mode are unchanged.

Important criteria:
- The reward is 1 only for a strict improvement, 0 otherwise, and depends only on the sign of
  the difference.
- Non-finite objectives raise ValueError, as in the other Python rewards.

Inputs/Outputs:
- Input: incumbent and candidate objective pairs and a controller with the flags set.
- Output: reward floats and ValueError for non-finite objectives.
"""

import pytest
from rko_solver.components.adaptive_control.q_learning import QLearningController

RUST_SAMPLE = [
    (10.0, 9.0, 1.0),
    (10.0, 10.0, 0.0),
    (10.0, 11.0, 0.0),
    (10.0, 1000.0, 0.0),
    (-3.0, -5.0, 1.0),
    (-5.0, -3.0, 0.0),
    (0.0, -1.0, 1.0),
    (0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1e-300, 0.0, 1.0),
]


@pytest.mark.parametrize(("previous_best", "candidate", "expected"), RUST_SAMPLE)
def test_binary_rule_matches_the_rust_engine_sample(
    previous_best: float, candidate: float, expected: float
) -> None:
    """The static binary rule returns the same value as the Rust unit-tested sample.

    Args:
        previous_best (float): Incumbent objective before the transition.
        candidate (float): Objective produced by the transition.
        expected (float): Value the Rust engine returns for the same pair.
    """
    assert QLearningController.binary_reward(previous_best, candidate) == expected


@pytest.mark.parametrize(("previous_best", "candidate", "expected"), RUST_SAMPLE)
def test_flagged_controller_reward_matches_the_rust_engine_sample(
    previous_best: float, candidate: float, expected: float
) -> None:
    """A controller with the binary flag returns the Rust value for every sampled pair.

    Args:
        previous_best (float): Incumbent objective before the transition.
        candidate (float): Objective produced by the transition.
        expected (float): Value the Rust engine returns for the same pair.
    """
    controller = QLearningController([[0.0, 1.0]])
    controller.binary_epoch_reward = True
    assert controller.reward(previous_best, candidate) == expected


def test_binary_flag_overrides_the_progress_schedule() -> None:
    """With both flags set, the binary rule replaces the scale-free penalty."""
    controller = QLearningController([[0.0, 1.0]])
    controller.binary_epoch_reward = True
    controller.progress_schedule = True
    assert controller.reward(10.0, 11.0) == 0.0
    assert QLearningController.progress_reward(10.0, 11.0) != 0.0


def test_default_controller_keeps_the_magnitude_reward() -> None:
    """Without the flag the relative penalty is unchanged and the flag defaults to false."""
    controller = QLearningController([[0.0, 1.0]])
    assert controller.binary_epoch_reward is False
    assert controller.reward(10.0, 11.0) == QLearningController.relative_reward(10.0, 11.0)
    assert controller.reward(10.0, 11.0) != 0.0


@pytest.mark.parametrize(("previous_best", "candidate"), [(float("nan"), 1.0), (1.0, float("inf"))])
def test_binary_reward_rejects_non_finite_objectives(
    previous_best: float, candidate: float
) -> None:
    """Non-finite objectives raise ValueError, as the other Python rewards do.

    Args:
        previous_best (float): Incumbent objective, possibly non-finite.
        candidate (float): Candidate objective, possibly non-finite.
    """
    controller = QLearningController([[0.0, 1.0]])
    controller.binary_epoch_reward = True
    with pytest.raises(ValueError, match="finite"):
        controller.reward(previous_best, candidate)
