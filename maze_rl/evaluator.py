"""Learned-policy evaluation and path generation."""

from dataclasses import dataclass

from .agent import QLearningAgent
from .environment import Action, MazeEnvironment, State
from .environment import shortest_path_steps as shortest_path_steps


@dataclass(frozen=True)
class EvaluationResult:
    path: tuple[State, ...]
    actions: tuple[Action, ...]
    total_reward: int
    success: bool

    @property
    def steps(self) -> int:
        return len(self.actions)


def evaluate_policy(agent: QLearningAgent, *, max_steps: int | None = None) -> EvaluationResult:
    """Replay the greedy policy in its own environment without changing Q-values."""
    environment = MazeEnvironment(max_steps=max_steps, maze=agent.maze)
    state = environment.reset()
    path = [state]
    actions = []
    total_reward = 0

    while True:
        action = agent.select_action(state, epsilon=0.0)
        result = environment.step(action)
        state = result.state
        path.append(state)
        actions.append(action)
        total_reward += result.reward

        if result.terminated or result.truncated:
            return EvaluationResult(tuple(path), tuple(actions), total_reward, result.terminated)
