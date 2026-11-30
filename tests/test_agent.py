"""Verify action selection and the tabular Q-learning update."""

import numpy as np
import pytest

from maze_rl.agent import QLearningAgent
from maze_rl.environment import GOAL, Action, MazeEnvironment, StepResult


def test_q_table_starts_with_zero_values_for_all_positions_and_actions() -> None:
    agent = QLearningAgent()

    assert agent.q_table.shape == (15, 15, 4)
    assert np.count_nonzero(agent.q_table) == 0


def test_greedy_action_uses_xy_coordinates_and_breaks_ties_consistently() -> None:
    agent = QLearningAgent()
    agent.q_table[2, 1] = [0, 5, 5, 1]
    agent.q_table[1, 2, Action.RIGHT] = 10

    assert agent.select_action((1, 2), epsilon=0) == Action.DOWN
    assert agent.select_action((2, 1), epsilon=0) == Action.RIGHT


def test_full_exploration_can_choose_every_action_and_is_seeded() -> None:
    agent = QLearningAgent(seed=42)
    other = QLearningAgent(seed=42)
    agent.q_table[0, 0, Action.RIGHT] = 100

    actions = [agent.select_action((0, 0), epsilon=1) for _ in range(32)]

    assert set(actions) == set(Action)
    assert actions == [other.select_action((0, 0), epsilon=1) for _ in actions]


def test_greedy_selection_does_not_consume_exploration_randomness() -> None:
    agent = QLearningAgent(seed=42)
    other = QLearningAgent(seed=42)

    for _ in range(16):
        agent.select_action((0, 0), epsilon=0)
        assert agent.select_action((0, 0), epsilon=0.5) == other.select_action(
            (0, 0), epsilon=0.5
        )


def test_nonterminal_update_uses_best_next_action_and_changes_one_entry() -> None:
    agent = QLearningAgent(learning_rate=0.1, gamma=0.95)
    agent.q_table[0, 0, Action.RIGHT] = 2
    agent.q_table[0, 1] = [1, 4, 2, 3]
    expected = agent.q_table.copy()
    expected[0, 0, Action.RIGHT] = 2.08  # 2 + 0.1 * ((-1 + 0.95 * 4) - 2)

    agent.update((0, 0), Action.RIGHT, StepResult((1, 0), -1, False, False))

    np.testing.assert_allclose(agent.q_table, expected)


def test_goal_update_uses_only_the_immediate_reward() -> None:
    agent = QLearningAgent()
    goal_x, goal_y = GOAL
    agent.q_table[goal_y - 1, goal_x, Action.DOWN] = 10
    agent.q_table[goal_y, goal_x, Action.UP] = 50

    agent.update((goal_x, goal_y - 1), Action.DOWN, StepResult(GOAL, 100, True, False))

    assert agent.q_table[goal_y - 1, goal_x, Action.DOWN] == pytest.approx(19)


def test_step_limit_update_keeps_future_value() -> None:
    agent = QLearningAgent()
    env = MazeEnvironment(max_steps=1)
    agent.q_table[0, 1, Action.RIGHT] = 4

    agent.update((0, 0), Action.RIGHT, env.step(Action.RIGHT))

    assert agent.q_table[0, 0, Action.RIGHT] == pytest.approx(0.28)


@pytest.mark.parametrize("epsilon", [-0.1, 1.1])
def test_epsilon_must_be_a_probability(epsilon: float) -> None:
    with pytest.raises(ValueError, match="epsilon"):
        QLearningAgent().select_action((0, 0), epsilon)
