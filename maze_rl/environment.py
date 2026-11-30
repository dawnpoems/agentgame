"""Maze rules, state transitions, and rewards."""

from dataclasses import dataclass
from enum import IntEnum

State = tuple[int, int]

_LAYOUT = (
    "..............#",
    ".##..##..######",
    ".#...#...#.....",
    "...###.###.###.",
    "...#...#...#...",
    ".###.###.###.#.",
    ".....#...#...#.",
    ".#####.###.###.",
    ".#.....#...#...",
    ".#.#####.###.#.",
    "...#.....#...#.",
    ".###.#####.###.",
    ".....#.....#...",
    "..####.#####.#.",
    "##.............",
)
SIZE = len(_LAYOUT)
START: State = (0, 0)
GOAL: State = (SIZE - 1, SIZE - 1)
WALLS = frozenset((x, y) for y, row in enumerate(_LAYOUT) for x, tile in enumerate(row) if tile == "#")
MAX_STEPS = 100


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


# Coordinates are (x, y), with x increasing rightward and y downward.
_ACTION_DELTAS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


def next_position(state: State, action: Action) -> State:
    """Return the position after one move, staying put on collision."""
    x, y = state
    dx, dy = _ACTION_DELTAS[action]
    next_x, next_y = x + dx, y + dy
    candidate = (next_x, next_y)
    if 0 <= next_x < SIZE and 0 <= next_y < SIZE and candidate not in WALLS:
        return candidate
    return state


@dataclass(frozen=True)
class StepResult:
    state: State
    reward: int
    terminated: bool
    truncated: bool


class MazeEnvironment:
    """Track one episode in the fixed maze."""

    def __init__(self, max_steps: int = MAX_STEPS) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> State:
        """Start a new episode and return the initial position."""
        self.state = START
        self.steps = 0
        return self.state

    def step(self, action: Action) -> StepResult:
        """Apply one action and return the resulting state, reward, and end flags."""
        if self.state == GOAL or self.steps >= self.max_steps:
            raise RuntimeError("Episode ended. Call reset() before taking another step.")

        next_state = next_position(self.state, action)
        self.steps += 1

        if next_state == self.state:
            reward = -5
        else:
            self.state = next_state
            reward = 100 if self.state == GOAL else -1

        terminated = self.state == GOAL
        # Reaching the goal on the last allowed step still counts as success.
        truncated = self.steps >= self.max_steps and not terminated
        return StepResult(self.state, reward, terminated, truncated)
