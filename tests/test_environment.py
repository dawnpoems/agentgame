"""Verify the fixed maze's movement, rewards, and episode boundaries."""

from random import Random

import pytest

from maze_rl.environment import (
    GOAL,
    MAX_STEPS,
    Action,
    MazeEnvironment,
    StepResult,
    random_maze,
    shortest_path_steps,
)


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


@pytest.mark.parametrize("at_limit", [True, False])
def test_reaching_goal_ends_episode_successfully(
    at_limit: bool, default_goal_actions: tuple[Action, ...]
) -> None:
    max_steps = len(default_goal_actions) if at_limit else MAX_STEPS
    env = MazeEnvironment(max_steps=max_steps)

    for action in default_goal_actions[:-1]:
        result = env.step(action)
        assert not result.terminated and not result.truncated

    assert env.step(default_goal_actions[-1]) == StepResult(GOAL, 100, True, False)
    assert env.steps == len(default_goal_actions)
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


@pytest.mark.parametrize(("width", "height"), [(2, 2), (2, 30), (30, 2), (8, 5), (30, 30)])
def test_random_maze_preserves_dimensions_and_has_a_route(width: int, height: int) -> None:
    for seed in range(5):
        maze = random_maze(width, height, rng=Random(seed))

        assert (maze.width, maze.height) == (width, height)
        assert maze.walls
        assert maze.start not in maze.walls and maze.goal not in maze.walls
        assert shortest_path_steps(maze) is not None


def test_random_maze_can_produce_different_wall_layouts() -> None:
    first = random_maze(8, 5, rng=Random(42))
    second = random_maze(8, 5, rng=Random(43))

    assert first.walls != second.walls
    assert first == random_maze(8, 5, rng=Random(42))
