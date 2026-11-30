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

## Watch a trained agent

Train for a chosen number of episodes and open the Pygame replay window:

```bash
python main.py --episodes 100 --seed 42
```

The blue dot is the agent and the blue line traces its route. An orange arrow
shows the direction of a blocked attempt while the agent stays in place.
With seed `42`, `--episodes 1` gets stuck near the start and `--episodes 100`
reaches the goal in eight steps. The run trains first and then opens the replay.

- `Space` or **Play / Pause** pauses or resumes playback.
- `R` or **Restart** replays the same route from the start.
- `[` / `]` or **− / +** changes how many steps play per second.
- `Esc` or the window close button exits.

Use `python main.py --load-qtable artifacts/q_table.npz` to watch a policy saved
using the terminal command below.

## Train in the terminal

Train for 5,000 episodes in the terminal using a reproducible seed:

```bash
python main.py --headless --seed 42
```

The terminal reports epsilon and the training success rate, average reward,
and average steps over up to 100 recent episodes. Training results include
random exploration. After training, the terminal runs a separate greedy
evaluation with epsilon `0`, reports the shortest path for comparison, and
prints a maze map with arrows showing which way the agent moved from each
cell. `S` is the start, `G` is the goal, and `X` marks where the agent stopped
when it did not reach the goal. The `Route` line groups consecutive attempts
in order and labels blocked moves, for example `right ×1 → up ×99 (blocked)`.

Try short runs with the same seed to see how the route changes:

```bash
python main.py --headless --episodes 1 --seed 42
python main.py --headless --episodes 100 --seed 42
```

Save a trained Q-table and evaluate it later without training again:

```bash
python main.py --headless --episodes 100 --seed 42 --save-qtable artifacts/q_table.npz
python main.py --headless --load-qtable artifacts/q_table.npz
```

Run the automated tests:

```bash
python -m pytest
```
