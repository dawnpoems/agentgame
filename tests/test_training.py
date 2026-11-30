"""Verify how the agent, environment, and metrics work together during training."""

import numpy as np
import pytest

from main import main
from maze_rl.environment import GOAL, START, Action, next_position
from maze_rl.metrics import EpisodeMetrics, TrainingSummary, summarize_recent
from maze_rl.trainer import Trainer, TrainingConfig


def test_epsilon_starts_at_configured_value_and_stops_decaying_at_floor() -> None:
    trainer = Trainer(
        TrainingConfig(episodes=4, max_steps=1, epsilon_min=0.3, epsilon_decay=0.5, seed=42)
    )

    history = list(trainer.train())

    assert [item.episode for item in history] == [1, 2, 3, 4]
    assert [item.epsilon for item in history] == [1.0, 0.5, 0.3, 0.3]
    assert trainer.epsilon == 0.3
    assert trainer.is_complete
    assert list(trainer.train()) == []
    with pytest.raises(RuntimeError, match="completed"):
        trainer.train_episode()


def test_trainer_records_rewards_for_success_and_step_limit_failure(
    default_goal_actions: tuple[Action, ...],
) -> None:
    timeout = Trainer(TrainingConfig(episodes=1, max_steps=1, epsilon_start=0, epsilon_min=0))
    assert timeout.train_episode() == EpisodeMetrics(1, 0, False, -5, 1)
    assert timeout.agent.q_table[0, 0, Action.UP] == pytest.approx(-0.5)

    steps = len(default_goal_actions)
    success = Trainer(TrainingConfig(episodes=1, max_steps=steps, epsilon_start=0, epsilon_min=0))
    state = START
    for action in default_goal_actions:
        x, y = state
        success.agent.q_table[y, x, action] = 1
        state = next_position(state, action)

    assert state == GOAL
    assert success.train_episode() == EpisodeMetrics(1, 0, True, 101 - steps, steps)
    assert success.agent.q_table[y, x, default_goal_actions[-1]] == pytest.approx(10.9)


def test_same_seed_reproduces_history_and_q_table_across_training_batches() -> None:
    config = TrainingConfig(episodes=120, seed=42)
    continuous = Trainer(config)
    batched = Trainer(config)

    expected = list(continuous.train())
    first = batched.train_episode()
    remaining = list(batched.train())

    assert [first, *remaining] == expected
    assert batched.history == expected
    np.testing.assert_array_equal(continuous.agent.q_table, batched.agent.q_table)


def test_recent_metrics_use_only_latest_hundred_and_handle_short_history() -> None:
    first = EpisodeMetrics(1, 1.0, False, -100, 100)
    successes = [EpisodeMetrics(number, 0.1, True, 93, 8) for number in range(2, 52)]
    failures = [EpisodeMetrics(number, 0.1, False, -100, 100) for number in range(52, 102)]

    assert summarize_recent([]) == TrainingSummary(0, 0, 0, 0)
    assert summarize_recent([first, successes[0]]) == TrainingSummary(2, 0.5, -3.5, 54)
    assert summarize_recent([first, *successes, *failures]) == TrainingSummary(100, 0.5, -3.5, 54)


def test_headless_command_reports_first_and_final_episode(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--headless", "--episodes", "3", "--seed", "42"]) == 0

    output = capsys.readouterr().out
    assert "Episode    1/3" in output
    assert "Episode    3/3" in output
    assert "last   3 training" in output
    assert "avg reward" in output
