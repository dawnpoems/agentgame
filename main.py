"""Command-line entry point for Maze RL Trainer."""

import argparse
from itertools import groupby
from pathlib import Path
from textwrap import fill

from maze_rl import __version__
from maze_rl.agent import QLearningAgent
from maze_rl.environment import Action, MazeMap
from maze_rl.evaluator import EvaluationResult, evaluate_policy, shortest_path_steps
from maze_rl.metrics import RECENT_WINDOW, summarize_recent
from maze_rl.trainer import Trainer, TrainingConfig

_ARROWS = {Action.UP: "↑", Action.DOWN: "↓", Action.LEFT: "←", Action.RIGHT: "→"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Maze RL Trainer")
    parser.add_argument("--headless", action="store_true", help="train and evaluate in the terminal")
    parser.add_argument("--episodes", type=int, help="training episodes (default: 5000)")
    parser.add_argument("--seed", type=int, help="random seed for training")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save-qtable", type=Path, metavar="PATH", help="save learned Q-values")
    files.add_argument("--load-qtable", type=Path, metavar="PATH", help="evaluate saved Q-values")
    args = parser.parse_args(argv)

    if args.load_qtable is not None and (args.episodes is not None or args.seed is not None):
        parser.error("--load-qtable evaluates an existing policy and cannot use --episodes or --seed")

    print(f"Maze RL Trainer {__version__}")
    try:
        if args.load_qtable is not None:
            agent = QLearningAgent()
            agent.load_q_table(args.load_qtable)
            print(f"Loaded Q-table from {args.load_qtable}")
        else:
            config = (
                TrainingConfig(seed=args.seed)
                if args.episodes is None
                else TrainingConfig(episodes=args.episodes, seed=args.seed)
            )
            trainer = Trainer(config)
            if not args.headless:
                from maze_rl.renderer import train_in_window

                train_in_window(trainer, save_path=args.save_qtable)
                return 0
            _train_headless(trainer)
            agent = trainer.agent
            if args.save_qtable is not None:
                agent.save_q_table(args.save_qtable)
                print(f"Saved Q-table to {args.save_qtable}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    result = evaluate_policy(agent)
    if args.headless:
        _print_evaluation(result, agent.maze)
    else:
        from maze_rl.renderer import play_route

        play_route(result, maze=agent.maze)
    return 0


def _train_headless(trainer: Trainer) -> None:
    report_episodes = {1, RECENT_WINDOW, trainer.config.episodes}
    for episode in trainer.train():
        if episode.episode in report_episodes or episode.episode % 500 == 0:
            summary = summarize_recent(trainer.history)
            print(
                f"Episode {episode.episode:>4}/{trainer.config.episodes} | "
                f"epsilon {episode.epsilon:.3f} | "
                f"last {summary.episodes:>3} training | "
                f"success {summary.success_rate:>6.1%} | "
                f"avg reward {summary.average_reward:>7.1f} | "
                f"avg steps {summary.average_steps:>5.1f}",
                flush=True,
            )


def _print_evaluation(result: EvaluationResult, maze: MazeMap) -> None:
    status = "success" if result.success else "step limit reached"
    print(f"\nGreedy evaluation (epsilon 0) | {status} | steps {result.steps} | reward {result.total_reward}")
    shortest = shortest_path_steps(maze)
    if shortest is not None:
        difference = f" | extra steps {result.steps - shortest}" if result.success else ""
        print(f"BFS shortest path: {shortest} steps{difference}")

    labels = {state: "##" for state in maze.walls}
    labels.update({maze.start: "S", maze.goal: "G"})
    attempts = []
    for start, end, action in zip(result.path[:-1], result.path[1:], result.actions, strict=True):
        blocked = start == end
        attempts.append((action, blocked))
        if not blocked:
            arrow = _ARROWS[action]
            labels[start] = f"S{arrow}" if start == maze.start else arrow

    final_position = result.path[-1]
    if not result.success:
        labels[final_position] = "SX" if final_position == maze.start else "X"

    for y in range(maze.height):
        print(" ".join(f"{labels.get((x, y), '.'):>2}" for x in range(maze.width)))

    print("S = start, G = goal, ## = wall, X = final position on failure")
    moves = []
    for (action, blocked), group in groupby(attempts):
        count = sum(1 for _ in group)
        suffix = " (blocked)" if blocked else ""
        moves.append(f"{action.name.lower()} ×{count}{suffix}")
    print(fill(f"Route: {' → '.join(moves)}", subsequent_indent="  "))
    print(f"Final position: {final_position}")


if __name__ == "__main__":
    raise SystemExit(main())
