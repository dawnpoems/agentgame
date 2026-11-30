"""Tabular Q-learning agent."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from .environment import DEFAULT_MAZE, MAX_MAZE_SIDE, MIN_MAZE_SIDE, Action, MazeMap, State, StepResult


class QLearningAgent:
    """Learn an expected return for each maze position and action."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        gamma: float = 0.95,
        *,
        seed: int | None = None,
        maze: MazeMap = DEFAULT_MAZE,
    ) -> None:
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")

        self.learning_rate = learning_rate
        self.gamma = gamma
        self.maze = maze
        # States use (x, y), while the table is indexed by [row, column, action].
        self.q_table: NDArray[np.float64] = np.zeros(
            (maze.height, maze.width, len(Action)), dtype=np.float64
        )
        self._rng = np.random.default_rng(seed)

    def select_action(self, state: State, epsilon: float) -> Action:
        """Explore with probability epsilon, otherwise choose the highest Q-value."""
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if epsilon > 0 and self._rng.random() < epsilon:
            return Action(self._rng.integers(len(Action)))

        x, y = state
        # The first maximum wins a tie, so greedy evaluation is deterministic.
        return Action(np.argmax(self.q_table[y, x]))

    def update(self, state: State, action: Action, result: StepResult) -> None:
        """Move the selected Q-value toward the one-step Q-learning target."""
        x, y = state
        current_value = self.q_table[y, x, action]
        next_x, next_y = result.state

        # Only reaching the goal removes future rewards. A step limit merely
        # cuts the episode short, so its final position still has a value.
        target = float(result.reward)
        if not result.terminated:
            target += self.gamma * float(self.q_table[next_y, next_x].max())

        self.q_table[y, x, action] += self.learning_rate * (target - current_value)

    def save_q_table(self, path: Path) -> None:
        """Write learned values, replacing an existing file only after a complete save."""
        walls = np.zeros((self.maze.height, self.maze.width), dtype=np.bool_)
        for x, y in self.maze.walls:
            walls[y, x] = True
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)
            try:
                np.savez_compressed(file, q_table=self.q_table, maze_walls=walls)
                file.close()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)

    def load_q_table(self, path: Path) -> None:
        """Restore numeric values and their maze, including legacy default-maze files."""
        try:
            archive = np.load(path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("Expected a Q-table .npz archive")
            with archive:
                if "q_table" not in archive.files:
                    raise ValueError("Archive is missing the q_table array")
                values = archive["q_table"]
                maze = _maze_from_mask(archive["maze_walls"]) if "maze_walls" in archive.files else DEFAULT_MAZE
        except (BadZipFile, EOFError) as exc:
            raise ValueError("Could not read the Q-table archive") from exc

        expected_shape = (maze.height, maze.width, len(Action))
        if values.shape != expected_shape or values.dtype.kind not in "fiu":
            raise ValueError(f"Q-table must contain real numbers with shape {expected_shape}")
        with np.errstate(over="ignore"):
            values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("Q-table values must be finite")

        if self.q_table.shape == expected_shape:
            self.q_table[...] = values
        else:
            self.q_table = values
        self.maze = maze


def _maze_from_mask(mask: NDArray[np.bool_]) -> MazeMap:
    if (
        mask.ndim != 2
        or mask.dtype.kind != "b"
        or not all(MIN_MAZE_SIDE <= side <= MAX_MAZE_SIDE for side in mask.shape)
    ):
        raise ValueError("Invalid wall layout in the Q-table archive")
    height, width = mask.shape
    walls = frozenset((int(x), int(y)) for y, x in np.argwhere(mask))
    return MazeMap(width, height, walls)
