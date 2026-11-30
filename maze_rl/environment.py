"""Maze rules, state transitions, and rewards."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from random import Random

State = tuple[int, int]
MIN_MAZE_SIDE = 2
MAX_MAZE_SIDE = 30
MAX_STEPS = 100


@dataclass(frozen=True)
class MazeMap:
    """Wall layout with the start and goal at opposite corners."""

    width: int
    height: int
    walls: frozenset[State] = frozenset()

    def __post_init__(self) -> None:
        if not all(MIN_MAZE_SIDE <= side <= MAX_MAZE_SIDE for side in (self.width, self.height)):
            raise ValueError(f"Maze dimensions must be between {MIN_MAZE_SIDE} and {MAX_MAZE_SIDE}")
        if self.start in self.walls or self.goal in self.walls:
            raise ValueError("Start and goal must remain open")
        if any(not self.contains(wall) for wall in self.walls):
            raise ValueError("Walls must be inside the maze")

    @property
    def start(self) -> State:
        return (0, 0)

    @property
    def goal(self) -> State:
        return (self.width - 1, self.height - 1)

    def contains(self, state: State) -> bool:
        x, y = state
        return 0 <= x < self.width and 0 <= y < self.height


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
DEFAULT_MAZE = MazeMap(
    width=len(_LAYOUT[0]),
    height=len(_LAYOUT),
    walls=frozenset((x, y) for y, row in enumerate(_LAYOUT) for x, tile in enumerate(row) if tile == "#"),
)
SIZE = DEFAULT_MAZE.width
START = DEFAULT_MAZE.start
GOAL = DEFAULT_MAZE.goal
WALLS = DEFAULT_MAZE.walls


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


def next_position(state: State, action: Action, maze: MazeMap = DEFAULT_MAZE) -> State:
    """Return the position after one move, staying put on collision."""
    x, y = state
    dx, dy = _ACTION_DELTAS[action]
    candidate = (x + dx, y + dy)
    if maze.contains(candidate) and candidate not in maze.walls:
        return candidate
    return state


def shortest_path_steps(maze: MazeMap = DEFAULT_MAZE) -> int | None:
    """Return the fewest moves to the goal using breadth-first search."""
    frontier = deque([(maze.start, 0)])
    visited = {maze.start}
    while frontier:
        state, steps = frontier.popleft()
        if state == maze.goal:
            return steps
        for action in Action:
            neighbor = next_position(state, action, maze)
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append((neighbor, steps + 1))
    return None


def random_maze(width: int, height: int, *, rng: Random | None = None) -> MazeMap:
    """Sample walls at roughly 30% density and always leave a route to the goal."""
    empty = MazeMap(width, height)
    if rng is None:
        rng = Random()
    cells = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if (x, y) not in (empty.start, empty.goal)
    ]
    wall_count = max(1, len(cells) * 3 // 10)

    for _ in range(12):
        candidate = MazeMap(width, height, frozenset(rng.sample(cells, wall_count)))
        if shortest_path_steps(candidate) is not None:
            return candidate

    # Narrow maps can disconnect easily. Reserve a shuffled route before
    # placing walls so a random draft is guaranteed without unbounded retries.
    actions = [Action.RIGHT] * (width - 1) + [Action.DOWN] * (height - 1)
    rng.shuffle(actions)
    state = empty.start
    route = {state}
    for action in actions:
        state = next_position(state, action, empty)
        route.add(state)
    wall_cells = [cell for cell in cells if cell not in route]
    walls = rng.sample(wall_cells, min(wall_count, len(wall_cells)))
    return MazeMap(width, height, frozenset(walls))


@dataclass(frozen=True)
class StepResult:
    state: State
    reward: int
    terminated: bool
    truncated: bool


class MazeEnvironment:
    """Track one episode on a maze layout."""

    def __init__(self, max_steps: int | None = None, *, maze: MazeMap = DEFAULT_MAZE) -> None:
        if max_steps is None:
            # Keep the default limit and leave room for exploration on longer maps.
            max_steps = max(MAX_STEPS, 2 * (shortest_path_steps(maze) or 0))
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.maze = maze
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> State:
        """Start a new episode and return the initial position."""
        self.state = self.maze.start
        self.steps = 0
        return self.state

    def step(self, action: Action) -> StepResult:
        """Apply one action and return the resulting state, reward, and end flags."""
        if self.state == self.maze.goal or self.steps >= self.max_steps:
            raise RuntimeError("Episode ended. Call reset() before taking another step.")

        next_state = next_position(self.state, action, self.maze)
        self.steps += 1

        if next_state == self.state:
            reward = -5
        else:
            self.state = next_state
            reward = 100 if self.state == self.maze.goal else -1

        terminated = self.state == self.maze.goal
        # Reaching the goal on the last allowed step still counts as success.
        truncated = self.steps >= self.max_steps and not terminated
        return StepResult(self.state, reward, terminated, truncated)
