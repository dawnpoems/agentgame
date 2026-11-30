"""Shared routes for exercising the default maze."""

import pytest

from maze_rl.environment import Action


@pytest.fixture
def default_goal_actions() -> tuple[Action, ...]:
    segments = (
        (Action.DOWN, 10), (Action.RIGHT, 2), (Action.UP, 2), (Action.RIGHT, 4),
        (Action.UP, 2), (Action.RIGHT, 2), (Action.UP, 2), (Action.RIGHT, 2),
        (Action.UP, 2), (Action.RIGHT, 4), (Action.DOWN, 12),
    )
    return tuple(action for action, count in segments for _ in range(count))
