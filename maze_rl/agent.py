"""Tabular Q-learning agent."""

import numpy as np
from numpy.typing import NDArray

from .environment import SIZE, Action, State, StepResult


class QLearningAgent:
    """Learn an expected return for each maze position and action."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        gamma: float = 0.95,
        *,
        seed: int | None = None,
    ) -> None:
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")

        self.learning_rate = learning_rate
        self.gamma = gamma
        # States use (x, y), while the table is indexed by [row, column, action].
        self.q_table: NDArray[np.float64] = np.zeros(
            (SIZE, SIZE, len(Action)), dtype=np.float64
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
