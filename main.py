"""Command-line entry point for Maze RL Trainer."""

import argparse

from maze_rl import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Maze RL Trainer")
    parser.add_argument("--headless", action="store_true", help="train in the terminal")
    parser.add_argument("--episodes", type=int, help="headless training episodes (default: 5000)")
    parser.add_argument("--seed", type=int, help="random seed for headless training")
    args = parser.parse_args(argv)

    if not args.headless:
        if args.episodes is not None or args.seed is not None:
            parser.error("--episodes and --seed require --headless")
        print(f"Maze RL Trainer {__version__}")
        print("Run with --headless to train in the terminal.")
        return 0

    from maze_rl.metrics import RECENT_WINDOW, summarize_recent
    from maze_rl.trainer import Trainer, TrainingConfig

    default_config = TrainingConfig()
    try:
        trainer = Trainer(
            TrainingConfig(
                episodes=default_config.episodes if args.episodes is None else args.episodes,
                seed=args.seed,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Maze RL Trainer {__version__}")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
