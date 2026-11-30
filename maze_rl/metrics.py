"""Training metrics and experiment results."""

from collections.abc import Sequence
from dataclasses import dataclass

RECENT_WINDOW = 100


@dataclass(frozen=True)
class EpisodeMetrics:
    episode: int
    epsilon: float
    success: bool
    total_reward: int
    steps: int


@dataclass(frozen=True)
class TrainingSummary:
    episodes: int
    success_rate: float
    average_reward: float
    average_steps: float


def summarize_recent(history: Sequence[EpisodeMetrics]) -> TrainingSummary:
    """Summarize the latest 100 completed training episodes, or fewer at first."""
    recent = history[-RECENT_WINDOW:]
    count = len(recent)
    if count == 0:
        return TrainingSummary(0, 0.0, 0.0, 0.0)

    return TrainingSummary(
        episodes=count,
        success_rate=sum(item.success for item in recent) / count,
        average_reward=sum(item.total_reward for item in recent) / count,
        average_steps=sum(item.steps for item in recent) / count,
    )
