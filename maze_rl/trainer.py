"""Training loop and progress control."""

from collections.abc import Iterator
from dataclasses import dataclass

from .agent import QLearningAgent
from .environment import DEFAULT_MAZE, MazeEnvironment, MazeMap, State
from .metrics import EpisodeMetrics


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 5000
    max_steps: int | None = None
    learning_rate: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.episodes < 1:
            raise ValueError("episodes must be positive")
        if not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= epsilon_min <= epsilon_start <= 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")


class Trainer:
    """Train one agent, recording the outcome of each completed episode."""

    def __init__(self, config: TrainingConfig = TrainingConfig(), *, maze: MazeMap = DEFAULT_MAZE) -> None:
        self.config = config
        self.environment = MazeEnvironment(max_steps=config.max_steps, maze=maze)
        self.agent = QLearningAgent(config.learning_rate, config.gamma, seed=config.seed, maze=maze)
        self.epsilon = config.epsilon_start
        self.history: list[EpisodeMetrics] = []
        self.last_path: tuple[State, ...] = (maze.start,)

    @property
    def is_complete(self) -> bool:
        return len(self.history) >= self.config.episodes

    def train_episode(self) -> EpisodeMetrics:
        """Run one full episode using a single exploration probability."""
        if self.is_complete:
            raise RuntimeError("Training has already completed")

        state = self.environment.reset()
        path = [state]
        total_reward = 0
        while True:
            action = self.agent.select_action(state, self.epsilon)
            result = self.environment.step(action)
            self.agent.update(state, action, result)
            total_reward += result.reward
            state = result.state
            path.append(state)
            if result.terminated or result.truncated:
                break

        episode = EpisodeMetrics(
            episode=len(self.history) + 1,
            epsilon=self.epsilon,
            success=result.terminated,
            total_reward=total_reward,
            steps=self.environment.steps,
        )
        self.history.append(episode)
        self.last_path = tuple(path)
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
        return episode

    def train(self) -> Iterator[EpisodeMetrics]:
        """Yield each remaining result so callers can report progress as it happens."""
        while not self.is_complete:
            yield self.train_episode()
