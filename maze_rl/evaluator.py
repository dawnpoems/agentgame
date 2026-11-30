"""Learned-policy evaluation and path generation."""

from collections import deque
from dataclasses import dataclass

from .agent import QLearningAgent
from .environment import GOAL, MAX_STEPS, START, Action, MazeEnvironment, State, next_position


@dataclass(frozen=True)
class EvaluationResult:
    path: tuple[State, ...]
    actions: tuple[Action, ...]
    total_reward: int
    success: bool

    @property
    def steps(self) -> int:
        return len(self.actions)


def evaluate_policy(agent: QLearningAgent, *, max_steps: int = MAX_STEPS) -> EvaluationResult:
    """Replay the greedy policy in its own environment without changing Q-values."""
    environment = MazeEnvironment(max_steps=max_steps)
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


def shortest_path_steps() -> int | None:
    """Return the fewest moves to the goal using breadth-first search."""
    frontier = deque([(START, 0)])
    visited = {START}
    while frontier:
        state, steps = frontier.popleft()
        if state == GOAL:
            return steps
        for action in Action:
            neighbor = next_position(state, action)
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append((neighbor, steps + 1))
    return None
