"""Verify read-only replay, shortest paths, and saved Q-table behavior."""

from pathlib import Path

import numpy as np
import pytest

from main import main
from maze_rl.agent import QLearningAgent
from maze_rl.environment import DEFAULT_MAZE, GOAL, START, Action, MazeEnvironment, MazeMap
from maze_rl.evaluator import evaluate_policy, shortest_path_steps
from maze_rl.trainer import Trainer, TrainingConfig


def test_untrained_policy_records_every_blocked_attempt_until_step_limit() -> None:
    result = evaluate_policy(QLearningAgent(), max_steps=3)

    assert not result.success
    assert result.steps == 3
    assert result.total_reward == -15
    assert result.path == (START,) * 4
    assert result.actions == (Action.UP,) * 3


def test_evaluation_leaves_training_state_and_future_training_unchanged() -> None:
    config = TrainingConfig(episodes=10, seed=42)
    trainer = Trainer(config)
    reference = Trainer(config)
    trainer.train_episode()
    reference.train_episode()
    table_before = trainer.agent.q_table.copy()
    environment_before = (trainer.environment.state, trainer.environment.steps)
    epsilon_before = trainer.epsilon

    result = evaluate_policy(trainer.agent)

    assert evaluate_policy(trainer.agent) == result
    np.testing.assert_array_equal(trainer.agent.q_table, table_before)
    assert (trainer.environment.state, trainer.environment.steps) == environment_before
    assert trainer.epsilon == epsilon_before
    assert trainer.history == reference.history
    assert list(trainer.train()) == list(reference.train())
    np.testing.assert_array_equal(trainer.agent.q_table, reference.agent.q_table)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_default_training_finds_the_bfs_shortest_path(seed: int) -> None:
    trainer = Trainer(TrainingConfig(seed=seed))
    for _ in trainer.train():
        pass

    result = evaluate_policy(trainer.agent)

    assert result.success
    assert result.path[0] == START
    assert result.path[-1] == GOAL
    assert result.steps == shortest_path_steps() == 44
    assert result.total_reward == 57


def test_saved_q_table_restores_same_values_and_policy(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(episodes=100, seed=42))
    for _ in trainer.train():
        pass
    path = tmp_path / "q_table.npz"
    trainer.agent.save_q_table(path)

    restored = QLearningAgent()
    restored.load_q_table(path)

    np.testing.assert_array_equal(restored.q_table, trainer.agent.q_table)
    assert evaluate_policy(restored) == evaluate_policy(trainer.agent)


def test_invalid_archive_leaves_existing_q_table_unchanged(tmp_path: Path) -> None:
    agent = QLearningAgent()
    agent.q_table[0, 0, Action.RIGHT] = 1
    original = agent.q_table.copy()
    path = tmp_path / "invalid.npz"

    np.savez(path, q_table=np.zeros((5, 5, len(Action))))
    with pytest.raises(ValueError, match="shape"):
        agent.load_q_table(path)

    np.savez(path, q_table=np.full(original.shape, np.nan))
    with pytest.raises(ValueError, match="finite"):
        agent.load_q_table(path)

    np.testing.assert_array_equal(agent.q_table, original)


def test_headless_command_shows_same_route_after_loading_saved_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(tmp_path / "q_table.npz")
    assert main(["--headless", "--episodes", "1000", "--seed", "42", "--save-qtable", path]) == 0
    trained_output = capsys.readouterr().out

    assert main(["--headless", "--load-qtable", path]) == 0
    loaded_output = capsys.readouterr().out

    assert "Episode " in trained_output and "Episode " not in loaded_output
    assert "BFS shortest path: 44 steps | extra steps 0" in loaded_output
    assert "S↓" in loaded_output
    assert "Route:" in loaded_output
    assert "Final position: (14, 14)" in loaded_output
    assert trained_output.split("Greedy evaluation")[1] == loaded_output.split("Greedy evaluation")[1]


def test_headless_route_marks_final_position_and_groups_blocked_attempts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--headless", "--episodes", "1", "--seed", "42"]) == 0

    output = capsys.readouterr().out
    assert "S→  X  .  .  ." in output
    assert "Route: right ×1 → up ×99 (blocked)" in output
    assert "Final position: (1, 0)" in output


def test_rectangular_policy_keeps_its_map_and_shortest_route_after_reload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    maze = MazeMap(8, 5, frozenset({(2, 1), (2, 2), (2, 3), (4, 3)}))
    trainer = Trainer(TrainingConfig(episodes=500, seed=42), maze=maze)
    for _ in trainer.train():
        pass
    original = evaluate_policy(trainer.agent)
    assert original.success and original.steps == shortest_path_steps(maze) == 11

    path = tmp_path / "custom.npz"
    trainer.agent.save_q_table(path)
    restored = QLearningAgent()
    restored.load_q_table(path)
    assert restored.maze == maze
    assert evaluate_policy(restored) == original

    assert main(["--headless", "--load-qtable", str(path)]) == 0
    output = capsys.readouterr().out
    assert "BFS shortest path: 11 steps | extra steps 0" in output
    assert "Final position: (7, 4)" in output


def test_legacy_policy_without_wall_data_loads_the_default_maze(tmp_path: Path) -> None:
    path = tmp_path / "legacy.npz"
    np.savez(path, q_table=np.zeros((15, 15, len(Action))))
    agent = QLearningAgent(maze=MazeMap(3, 2))

    agent.load_q_table(path)

    assert agent.maze == DEFAULT_MAZE
    assert agent.q_table.shape == (15, 15, len(Action))


def test_longer_maze_leaves_room_for_exploration() -> None:
    maze = MazeMap(30, 30)

    assert shortest_path_steps(maze) == 58
    assert MazeEnvironment(maze=maze).max_steps == 116
