"""Command-line entry point for Maze RL Trainer."""

from maze_rl import __version__


def main() -> int:
    """Start the application once its feature modules are implemented."""
    print(f"Maze RL Trainer {__version__}")
    print("Project setup is ready. The training core will be added next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
