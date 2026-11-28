"""Verify the fixed maze's movement, rewards, and episode boundaries."""

import pytest

from maze_rl.environment import Action, MazeEnvironment, StepResult


def test_moves_one_cell_in_xy_coordinates() -> None:
    env = MazeEnvironment()

    assert env.step(Action.RIGHT) == StepResult((1, 0), -1, False, False)
    assert env.step(Action.LEFT) == StepResult((0, 0), -1, False, False)
    assert env.step(Action.DOWN) == StepResult((0, 1), -1, False, False)
    assert env.step(Action.UP) == StepResult((0, 0), -1, False, False)
    assert env.steps == 4


@pytest.mark.parametrize("action", [Action.UP, Action.LEFT])
def test_map_boundary_keeps_position_and_counts_attempt(action: Action) -> None:
    env = MazeEnvironment()

    assert env.step(action) == StepResult((0, 0), -5, False, False)
    assert env.steps == 1


def test_wall_keeps_position_and_counts_attempt() -> None:
    env = MazeEnvironment()
    env.step(Action.RIGHT)

    assert env.step(Action.DOWN) == StepResult((1, 0), -5, False, False)
    assert env.steps == 2


@pytest.mark.parametrize("max_steps", [8, 100])
def test_reaching_goal_ends_episode_successfully(max_steps: int) -> None:
    env = MazeEnvironment(max_steps=max_steps)

    for action in [Action.RIGHT] * 4 + [Action.DOWN] * 3:
        result = env.step(action)
        assert not result.terminated and not result.truncated

    assert env.step(Action.DOWN) == StepResult((4, 4), 100, True, False)
    assert env.steps == 8
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Action.UP)


def test_default_step_limit_ends_episode_and_reset_allows_play_again() -> None:
    env = MazeEnvironment()

    for _ in range(99):
        assert env.step(Action.UP) == StepResult((0, 0), -5, False, False)

    assert env.step(Action.UP) == StepResult((0, 0), -5, False, True)
    assert env.steps == 100
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Action.RIGHT)

    assert env.reset() == (0, 0)
    assert env.steps == 0
    assert env.step(Action.RIGHT) == StepResult((1, 0), -1, False, False)


def test_reset_restores_position_and_step_count() -> None:
    env = MazeEnvironment(max_steps=1)
    assert env.step(Action.RIGHT) == StepResult((1, 0), -1, False, True)

    assert env.reset() == (0, 0)
    assert env.state == (0, 0)
    assert env.steps == 0


def test_step_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        MazeEnvironment(max_steps=0)
