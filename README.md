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

Run the current application entry point:

```bash
python main.py
```

Run the automated tests:

```bash
python -m pytest
```

The reinforcement-learning core and visual interface will be implemented in
the following development units.
