# Maze RL Trainer

Maze RL Trainer is a small educational application that visualizes a tabular
Q-learning agent improving its route through a fixed 5×5 maze.

## Requirements

- Python 3.11 or newer
- Pygame
- NumPy
- Matplotlib

## Development setup

Create and activate a Python 3.11+ virtual environment, then install the
project with its development dependencies. This project currently uses
Python 3.13 locally:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Train for 5,000 episodes in the terminal using a reproducible seed:

```bash
python main.py --headless --seed 42
```

The terminal reports epsilon and the training success rate, average reward,
and average steps over up to 100 recent episodes. Training results include
random exploration. Use `--episodes 500` for a shorter run.

Run the automated tests:

```bash
python -m pytest
```
