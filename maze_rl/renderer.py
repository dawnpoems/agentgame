"""Pygame rendering and user controls."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from secrets import randbits
from typing import Literal

import pygame

from .environment import (
    DEFAULT_MAZE,
    MAX_MAZE_SIDE,
    MIN_MAZE_SIDE,
    Action,
    MazeMap,
    State,
    random_maze,
)
from .evaluator import EvaluationResult, evaluate_policy, shortest_path_steps
from .metrics import RECENT_WINDOW, summarize_recent
from .trainer import Trainer

_WINDOW_SIZE = (856, 610)
_GRID_ORIGIN = (36, 134)
_GRID_SIDE = 420
_CELL_GAP = 2
_PANEL = pygame.Rect(478, 134, 342, 415)
_SPEEDS = (1, 2, 4, 8, 16, 32)
_TRAINING_RATES = (2, 10, 30, 60, 240, 960)
_MAX_EPISODES_PER_FRAME = 16
_DIRECTIONS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}

_BACKGROUND = "#0d1522"
_PANEL_COLOR = "#141f30"
_BORDER = "#2b3b51"
_TEXT = "#f2f6ff"
_MUTED = "#a8b9cc"
_BLUE = "#62b6ff"
_GREEN = "#9ce882"
_CORAL = "#ff9b89"

_PLAY_BUTTON = pygame.Rect(500, 428, 140, 40)
_RESTART_BUTTON = pygame.Rect(650, 428, 148, 40)
_SLOW_BUTTON = pygame.Rect(500, 486, 47, 40)
_FAST_BUTTON = pygame.Rect(751, 486, 47, 40)
_HOLD_BUTTON = pygame.Rect(500, 407, 138, 34)
_TRAIN_SLOW = pygame.Rect(650, 407, 28, 34)
_TRAIN_FAST = pygame.Rect(770, 407, 28, 34)
_PREVIEW_BUTTON = pygame.Rect(500, 453, 138, 34)
_PREVIEW_SLOW = pygame.Rect(650, 453, 28, 34)
_PREVIEW_FAST = pygame.Rect(770, 453, 28, 34)
_RESET_TRAINING = pygame.Rect(500, 499, 138, 34)
_NEW_RUN_BUTTON = pygame.Rect(650, 499, 148, 34)
_EDIT_MAP_BUTTON = pygame.Rect(650, 44, 170, 35)
_WIDTH_FIELD = pygame.Rect(500, 207, 140, 40)
_HEIGHT_FIELD = pygame.Rect(658, 207, 140, 40)
_BLANK_MAP_BUTTON = pygame.Rect(500, 263, 140, 40)
_RANDOM_MAP_BUTTON = pygame.Rect(658, 263, 140, 40)
_CANCEL_MAP_BUTTON = pygame.Rect(500, 486, 140, 40)
_APPLY_MAP_BUTTON = pygame.Rect(658, 486, 140, 40)


class _Grid:
    """Map screen coordinates to cells and keep rectangular boards centered."""

    def __init__(self, maze: MazeMap) -> None:
        self.maze = maze
        self.cell = _GRID_SIDE // max(maze.width, maze.height)
        self.left = _GRID_ORIGIN[0] + (_GRID_SIDE - self.cell * maze.width) // 2
        self.top = _GRID_ORIGIN[1] + (_GRID_SIDE - self.cell * maze.height) // 2

    def rect(self, state: State) -> pygame.Rect:
        x, y = state
        side = self.cell - _CELL_GAP
        return pygame.Rect(self.left + x * self.cell, self.top + y * self.cell, side, side)

    def center(self, state: State) -> pygame.Vector2:
        return pygame.Vector2(self.rect(state).center)

    def cell_at(self, position: tuple[int, int]) -> State | None:
        x, y = position
        state = ((x - self.left) // self.cell, (y - self.top) // self.cell)
        if self.maze.contains(state) and self.rect(state).collidepoint(position):
            return state
        return None


@dataclass
class Replay:
    """Keep playback time and progress for one evaluated route."""

    result: EvaluationResult
    step: int = 0
    fraction: float = 0.0
    playing: bool = True
    speed_index: int = 2

    @property
    def finished(self) -> bool:
        return self.step == self.result.steps

    @property
    def speed(self) -> int:
        return _SPEEDS[self.speed_index]

    def advance(self, seconds: float) -> None:
        if not self.playing or self.finished:
            return
        self.fraction += seconds * self.speed
        whole_steps = int(self.fraction)
        self.step = min(self.step + whole_steps, self.result.steps)
        self.fraction -= whole_steps
        if self.finished:
            self.fraction = 0.0
            self.playing = False

    def toggle(self) -> None:
        if self.finished:
            self.restart()
        else:
            self.playing = not self.playing

    def restart(self) -> None:
        self.step = 0
        self.fraction = 0.0
        self.playing = True

    def change_speed(self, direction: int) -> None:
        self.speed_index = max(0, min(self.speed_index + direction, len(_SPEEDS) - 1))


def play_route(
    result: EvaluationResult, *, episodes_trained: int | None = None, maze: MazeMap = DEFAULT_MAZE
) -> None:
    """Open a standalone replay window for an evaluated route."""
    _run_window(lambda: _ReplayView(Replay(result), episodes_trained, maze))


def train_in_window(trainer: Trainer, *, save_path: Path | None = None) -> None:
    """Open the interactive training window with a fresh trainer."""
    _run_window(lambda: _TrainingView(trainer, save_path))


def _run_window(make_view: Callable[[], "_ReplayView | _TrainingView"]) -> None:
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode(_WINDOW_SIZE)
        pygame.display.set_caption("Maze RL Trainer")
        clock = pygame.time.Clock()
        view = make_view()
        while True:
            seconds = clock.tick(60) / 1000
            for event in pygame.event.get():
                if view.handle_event(event):
                    return
            view.advance(seconds)
            view.draw(screen)
            pygame.display.flip()
    finally:
        pygame.font.quit()
        pygame.display.quit()


class _MazeView:
    def __init__(self) -> None:
        self.heading = pygame.font.Font(None, 58)
        self.label = pygame.font.Font(None, 25)
        self.small = pygame.font.Font(None, 21)
        self.cell_label = pygame.font.Font(None, 17)
        self.number = pygame.font.Font(None, 48)

    def _draw_frame(self, screen: pygame.Surface, subtitle: str) -> None:
        screen.fill(_BACKGROUND)
        self._text(screen, "Maze RL Trainer", (36, 31), self.heading)
        self._text(screen, subtitle, (39, 88), self.label, _MUTED)

    def _draw_replay_maze(self, screen: pygame.Surface, grid: _Grid, replay: Replay) -> Action | None:
        path = replay.result.path
        blocked = None
        target = None
        if not replay.finished:
            target = path[replay.step + 1]
            if path[replay.step] == target:
                blocked = replay.result.actions[replay.step]
        self._draw_maze(
            screen, grid, path[: replay.step + 1], target=target, fraction=replay.fraction, blocked=blocked
        )
        return blocked

    def _draw_grid(self, screen: pygame.Surface, grid: _Grid, hover: State | None = None) -> None:
        maze = grid.maze
        corner = min(7, grid.cell // 5)
        for y in range(maze.height):
            for x in range(maze.width):
                position = (x, y)
                rect = grid.rect(position)
                color = _PANEL_COLOR
                if position in maze.walls:
                    color = "#344053"
                elif position == maze.start:
                    color = "#153c57"
                elif position == maze.goal:
                    color = "#214332"
                pygame.draw.rect(screen, color, rect, border_radius=corner)
                border = _BLUE if hover == position else _BORDER
                pygame.draw.rect(screen, border, rect, width=1, border_radius=corner)
                if position == maze.start or position == maze.goal:
                    label, color = ("S", _BLUE) if position == maze.start else ("G", _GREEN)
                    self._text(screen, label, (rect.x + 3, rect.y + 2), self.cell_label, color)

    def _draw_maze(
        self,
        screen: pygame.Surface,
        grid: _Grid,
        path: tuple[State, ...],
        *,
        target: State | None = None,
        fraction: float = 0,
        blocked: Action | None = None,
    ) -> None:
        self._draw_grid(screen, grid)
        radius = max(3, min(12, grid.cell // 5))
        visited = [grid.center(state) for state in path]
        center = visited[-1]
        if target is not None:
            center = center.lerp(grid.center(target), min(1.0, fraction / 0.8))
        if len(visited) > 1 or center != visited[-1]:
            pygame.draw.lines(screen, "#347faf", False, [*visited, center], width=max(2, radius // 2))
        for point in visited:
            pygame.draw.circle(screen, _BLUE, point, 2)

        if blocked is not None:
            direction = pygame.Vector2(_DIRECTIONS[blocked])
            tip = center + direction * (2 * radius + 3)
            pygame.draw.line(screen, _CORAL, center + direction * radius, tip, width=2)
            pygame.draw.polygon(
                screen, _CORAL, [tip, tip - direction.rotate(30) * 5, tip - direction.rotate(-30) * 5]
            )
            pygame.draw.circle(screen, _CORAL, center, radius + 3, width=1)
        color = _GREEN if path[-1] == grid.maze.goal else _BLUE
        pygame.draw.circle(screen, _BACKGROUND, center, radius + 1)
        pygame.draw.circle(screen, color, center, radius)
        pygame.draw.circle(screen, "#e2f2ff", center, radius, width=1)

    def _draw_progress(
        self,
        screen: pygame.Surface,
        heading: str,
        count: str,
        unit: str,
        fraction: float,
    ) -> None:
        pygame.draw.rect(screen, _PANEL_COLOR, _PANEL, border_radius=15)
        pygame.draw.rect(screen, _BORDER, _PANEL, width=1, border_radius=15)
        self._text(screen, heading, (500, 155), self.small, _MUTED)
        count_surface = self.number.render(count, True, _TEXT)
        if count_surface.get_width() > 298:
            count_surface = self.label.render(count, True, _TEXT)
        screen.blit(count_surface, (500, 180))
        self._text(screen, unit, (500, 224), self.small, _MUTED)
        track = pygame.Rect(500, 251, 298, 5)
        pygame.draw.rect(screen, _BORDER, track, border_radius=3)
        progress = track.copy()
        progress.width = round(track.width * fraction)
        if progress.width:
            pygame.draw.rect(screen, _BLUE, progress, border_radius=3)

    def _button(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        label: str,
        *,
        primary: bool = False,
        enabled: bool = True,
    ) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        if not enabled:
            fill, color = _PANEL_COLOR, _MUTED
        elif primary:
            fill, color = ("#8cccff" if hovered else _BLUE), _BACKGROUND
        else:
            fill, color = ("#304963" if hovered else "#23364c"), _TEXT
        pygame.draw.rect(screen, fill, rect, border_radius=8)
        if not enabled:
            pygame.draw.rect(screen, _BORDER, rect, width=1, border_radius=8)
        text = self.label.render(label, True, color)
        screen.blit(text, text.get_rect(center=rect.center))

    @staticmethod
    def _text(
        screen: pygame.Surface,
        text: str,
        position: tuple[int, int],
        font: pygame.font.Font,
        color: str = _TEXT,
    ) -> None:
        screen.blit(font.render(text, True, color), position)


class _ReplayView(_MazeView):
    def __init__(self, replay: Replay, episodes_trained: int | None, maze: MazeMap = DEFAULT_MAZE) -> None:
        super().__init__()
        self.replay = replay
        self.grid = _Grid(maze)
        if episodes_trained is None:
            self.source = "Saved policy"
        else:
            unit = "episode" if episodes_trained == 1 else "episodes"
            self.source = f"After {episodes_trained:,} training {unit}"
        self.shortest = shortest_path_steps(maze)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if _is_close(event):
            return True
        if _pressed(event, pygame.K_SPACE, _PLAY_BUTTON):
            self.replay.toggle()
        elif _pressed(event, pygame.K_r, _RESTART_BUTTON):
            self.replay.restart()
        elif _pressed(event, pygame.K_LEFTBRACKET, _SLOW_BUTTON):
            self.replay.change_speed(-1)
        elif _pressed(event, pygame.K_RIGHTBRACKET, _FAST_BUTTON):
            self.replay.change_speed(1)
        return False

    def advance(self, seconds: float) -> None:
        self.replay.advance(seconds)

    def draw(self, screen: pygame.Surface) -> None:
        self._draw_frame(screen, f"{self.source}  /  Greedy replay")
        self._text(
            screen,
            "Space  Play / pause     R  Restart     [ / ]  Speed     Esc  Close",
            (37, 575),
            self.small,
            _MUTED,
        )
        self._draw_panel(screen, self._draw_replay_maze(screen, self.grid, self.replay))

    def _draw_panel(self, screen: pygame.Surface, blocked: Action | None) -> None:
        replay = self.replay
        self._draw_progress(
            screen,
            "REPLAY PROGRESS",
            f"{replay.step} / {replay.result.steps}",
            "steps",
            (replay.step + replay.fraction) / max(1, replay.result.steps),
        )
        if replay.finished:
            status, color = ("Goal reached", _GREEN) if replay.result.success else ("Step limit reached", _CORAL)
        elif not replay.playing:
            status, color = "Paused", _MUTED
        elif blocked is not None:
            status, color = f"Blocked moving {blocked.name.lower()}", _CORAL
        else:
            status, color = "Following learned policy", _BLUE
        self._text(screen, status, (500, 277), self.label, color)

        path = replay.result.path
        collisions = sum(
            before == after for before, after in zip(path[:replay.step], path[1 : replay.step + 1])
        )
        self._text(screen, f"Blocked attempts  {collisions}", (500, 316), self.small, _MUTED)
        if self.shortest is not None:
            self._text(screen, f"Shortest route  {self.shortest} steps", (500, 342), self.small, _MUTED)
        pygame.draw.line(screen, _BORDER, (500, 403), (798, 403))

        play_label = "Play" if replay.finished or not replay.playing else "Pause"
        self._button(screen, _PLAY_BUTTON, play_label, primary=True)
        self._button(screen, _RESTART_BUTTON, "Restart")
        self._button(screen, _SLOW_BUTTON, "-")
        self._button(screen, _FAST_BUTTON, "+")
        speed = self.label.render(f"{replay.speed} steps / sec", True, _TEXT)
        screen.blit(speed, speed.get_rect(center=(649, _SLOW_BUTTON.centery)))


class _TrainingView(_MazeView):
    def __init__(self, trainer: Trainer, save_path: Path | None) -> None:
        super().__init__()
        self.trainer = trainer
        self.save_path = save_path
        self.held_inputs: set[str] = set()
        self.training_rate_index = 3
        self.training_credit = 0.0
        self.replay: Replay | None = None
        self.replay_episode = 0
        self.save_notice: tuple[str, str] | None = None
        self.editor: _MapEditor | None = None

    @property
    def running(self) -> bool:
        return bool(self.held_inputs)

    @property
    def training_rate(self) -> int:
        return _TRAINING_RATES[self.training_rate_index]

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.QUIT:
            return True
        if self.editor is not None:
            outcome = self.editor.handle_event(event)
            if outcome == "apply" and self.editor.draft != self.trainer.environment.maze:
                self._reset(maze=self.editor.draft)
            if outcome is not None:
                self.editor = None
            return False
        if _is_close(event):
            return True
        if _pressed(event, pygame.K_e, _EDIT_MAP_BUTTON):
            self._stop_training()
            if self.replay is not None:
                self.replay.playing = False
            self.editor = _MapEditor(self.trainer.environment.maze)
        elif event.type == pygame.WINDOWFOCUSLOST:
            self._stop_training()
        elif event.type == pygame.KEYUP and event.key == pygame.K_RETURN:
            self._release_training("keyboard")
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._release_training("mouse")
        elif _pressed(event, pygame.K_RETURN, _HOLD_BUTTON):
            if event.type != pygame.KEYDOWN or not getattr(event, "repeat", False):
                self._hold_training("keyboard" if event.type == pygame.KEYDOWN else "mouse")
        elif _pressed(event, pygame.K_r, _RESET_TRAINING):
            self._reset()
        elif _pressed(event, pygame.K_n, _NEW_RUN_BUTTON):
            self._reset(new_seed=True)
        elif _pressed(event, pygame.K_MINUS, _TRAIN_SLOW):
            self.training_rate_index = max(0, self.training_rate_index - 1)
        elif _pressed(event, pygame.K_EQUALS, _TRAIN_FAST):
            self.training_rate_index = min(len(_TRAINING_RATES) - 1, self.training_rate_index + 1)
        elif self.replay is not None and not self.running:
            if _pressed(event, pygame.K_SPACE, _PREVIEW_BUTTON):
                self.replay.toggle()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.replay.restart()
            elif _pressed(event, pygame.K_LEFTBRACKET, _PREVIEW_SLOW):
                self.replay.change_speed(-1)
            elif _pressed(event, pygame.K_RIGHTBRACKET, _PREVIEW_FAST):
                self.replay.change_speed(1)
        return False

    def _hold_training(self, source: str) -> None:
        if self.trainer.is_complete:
            return
        if not self.running:
            self.training_credit = 1.0
            if self.replay is not None:
                self.replay.playing = False
        self.held_inputs.add(source)

    def _release_training(self, source: str) -> None:
        if source in self.held_inputs:
            self.held_inputs.remove(source)
            if not self.running:
                self._stop_training()

    def _stop_training(self) -> None:
        self.held_inputs.clear()
        self.training_credit = 0.0
        completed = len(self.trainer.history)
        if completed > self.replay_episode:
            speed_index = self.replay.speed_index if self.replay is not None else 2
            result = evaluate_policy(self.trainer.agent, max_steps=self.trainer.environment.max_steps)
            self.replay = Replay(result, playing=False, speed_index=speed_index)
            self.replay_episode = completed

    def advance(self, seconds: float) -> None:
        if self.editor is not None:
            return
        if not self.running:
            if self.replay is not None:
                self.replay.advance(seconds)
            return
        self.training_credit += seconds * self.training_rate
        available = int(self.training_credit)
        self.training_credit -= available
        remaining = self.trainer.config.episodes - len(self.trainer.history)
        # Limit work between event polls so the window can always react to input.
        for _ in range(min(available, _MAX_EPISODES_PER_FRAME, remaining)):
            self.trainer.train_episode()
        if self.trainer.is_complete:
            self._stop_training()
            if self.save_path is not None:
                self._save_policy(self.save_path)

    def _reset(self, *, new_seed: bool = False, maze: MazeMap | None = None) -> None:
        config = self.trainer.config
        if new_seed:
            config = replace(config, seed=randbits(32))
        self.trainer = Trainer(config, maze=self.trainer.environment.maze if maze is None else maze)
        self.held_inputs.clear()
        self.training_credit = 0.0
        self.replay = None
        self.replay_episode = 0
        self.save_notice = None

    def _save_policy(self, path: Path) -> None:
        try:
            self.trainer.agent.save_q_table(path)
        except OSError as exc:
            self.save_notice = ("Could not save Q-table. See terminal.", _CORAL)
            print(f"Could not save Q-table to {path}: {exc}", file=sys.stderr)
        else:
            self.save_notice = ("Q-table saved", _GREEN)
            print(f"Saved Q-table to {path}")

    def draw(self, screen: pygame.Surface) -> None:
        if self.editor is not None:
            self.editor.draw(screen)
            return
        trainer = self.trainer
        completed = len(trainer.history)
        maze = trainer.environment.maze
        grid = _Grid(maze)
        scene = "Training path" if self.running else "Policy replay" if self.replay is not None else "Training"
        subtitle = f"{scene}  /  {maze.width} x {maze.height}  /  {completed:,} episodes completed"
        if trainer.config.seed is not None:
            subtitle += f"  /  Seed {trainer.config.seed}"
        self._draw_frame(screen, subtitle)
        self._button(screen, _EDIT_MAP_BUTTON, "Edit map [E]")
        if self.running or self.replay is None:
            self._draw_maze(screen, grid, trainer.last_path)
            hint = "Release to prepare the policy replay." if self.running else "Hold Enter or the button to train."
            self._text(screen, hint, (37, 556), self.small, _MUTED)
        else:
            blocked = self._draw_replay_maze(screen, grid, self.replay)
            self._draw_replay_status(screen, self.replay, blocked)
        self._text(
            screen,
            "Enter  Hold to train    - / =  Train speed    Space  Play / pause    [ / ]  Replay speed    P  Restart replay",
            (37, 585),
            self.small,
            _MUTED,
        )
        self._draw_training_panel(screen)

    def _draw_replay_status(self, screen: pygame.Surface, replay: Replay, blocked: Action | None) -> None:
        if replay.finished:
            status, color = ("Goal reached", _GREEN) if replay.result.success else ("Step limit reached", _CORAL)
        elif not replay.playing:
            status = "Ready to play" if replay.step == 0 and replay.fraction == 0 else "Paused"
            color = _MUTED
        elif blocked is not None:
            status, color = f"Blocked moving {blocked.name.lower()}", _CORAL
        else:
            status, color = "Playing", _BLUE
        self._text(screen, f"Replay  {replay.step} / {replay.result.steps} steps", (37, 556), self.small, _TEXT)
        self._text(screen, status, (224, 556), self.small, color)

    def _draw_training_panel(self, screen: pygame.Surface) -> None:
        trainer = self.trainer
        completed = len(trainer.history)
        total = trainer.config.episodes
        fraction = completed / total
        self._draw_progress(
            screen, "TRAINING PROGRESS", f"{completed:,} / {total:,}", f"episodes  /  {fraction:.1%}", fraction
        )

        if trainer.is_complete:
            status, color = "Training complete", _GREEN
        elif self.running:
            status, color = "Training", _BLUE
        elif completed:
            status, color = "Training paused", _MUTED
        else:
            status, color = "Ready to train", _MUTED
        self._text(screen, status, (500, 273), self.label, color)
        self._text(screen, f"Exploration (epsilon)  {trainer.epsilon:.1%}", (500, 303), self.small, _MUTED)

        if completed:
            summary = summarize_recent(trainer.history)
            unit = "episode" if summary.episodes == 1 else "episodes"
            self._text(screen, f"Last {summary.episodes} training {unit}", (500, 328), self.small, _MUTED)
            self._text(screen, f"Success  {summary.success_rate:.1%}", (500, 350), self.small)
            self._text(screen, f"Avg steps  {summary.average_steps:.1f}", (658, 350), self.small)
            self._text(screen, f"Avg reward  {summary.average_reward:.1f}", (500, 372), self.small)
            self._text(screen, f"Last reward  {trainer.history[-1].total_reward}", (658, 372), self.small)
        else:
            self._text(screen, f"Training stats use up to {RECENT_WINDOW} episodes.", (500, 328), self.small, _MUTED)
        if self.save_notice is not None:
            notice, notice_color = self.save_notice
            self._text(screen, notice, (500, 391), self.small, notice_color)

        hold_label = "Training..." if self.running else "Hold to train"
        self._button(screen, _HOLD_BUTTON, hold_label, primary=True, enabled=not trainer.is_complete)
        self._draw_speed(screen, _TRAIN_SLOW, _TRAIN_FAST, f"{self.training_rate} eps/s")
        replay = self.replay
        replay_enabled = replay is not None and not self.running
        replay_label = "Pause replay" if replay_enabled and replay.playing else "Play policy"
        self._button(screen, _PREVIEW_BUTTON, replay_label, enabled=replay_enabled)
        speed = replay.speed if replay is not None else _SPEEDS[2]
        self._draw_speed(screen, _PREVIEW_SLOW, _PREVIEW_FAST, f"{speed} steps/s", enabled=replay_enabled)
        self._button(screen, _RESET_TRAINING, "Reset")
        self._button(screen, _NEW_RUN_BUTTON, "New seed")

    def _draw_speed(
        self, screen: pygame.Surface, slower: pygame.Rect, faster: pygame.Rect, label: str, *, enabled: bool = True
    ) -> None:
        self._button(screen, slower, "-", enabled=enabled)
        self._button(screen, faster, "+", enabled=enabled)
        surface = self.small.render(label, True, _TEXT if enabled else _MUTED)
        screen.blit(surface, surface.get_rect(center=((slower.centerx + faster.centerx) // 2, slower.centery)))


class _MapEditor(_MazeView):
    """Keep edits in a draft until the player applies the layout."""

    def __init__(self, maze: MazeMap) -> None:
        super().__init__()
        self.draft = maze
        self.grid = _Grid(maze)
        self.dimensions = [str(maze.width), str(maze.height)]
        self.active_field: int | None = None
        self.replace_input = False
        self.shortest = shortest_path_steps(maze)
        self.error: str | None = None

    @property
    def size_pending(self) -> bool:
        return self.dimensions != [str(self.draft.width), str(self.draft.height)]

    @property
    def can_apply(self) -> bool:
        return not self.size_pending and self.shortest is not None

    def handle_event(self, event: pygame.event.Event) -> Literal["apply", "cancel"] | None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return "cancel"
            if event.key == pygame.K_TAB:
                self._focus(1 if self.active_field == 0 else 0)
            elif self.active_field is not None:
                self._handle_field_key(event, self.active_field)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            point = event.pos
            if _WIDTH_FIELD.collidepoint(point):
                self._focus(0)
            elif _HEIGHT_FIELD.collidepoint(point):
                self._focus(1)
            elif _CANCEL_MAP_BUTTON.collidepoint(point):
                return "cancel"
            elif _APPLY_MAP_BUTTON.collidepoint(point) and self.can_apply:
                return "apply"
            elif _BLANK_MAP_BUTTON.collidepoint(point):
                self._generate_draft()
            elif _RANDOM_MAP_BUTTON.collidepoint(point):
                self._generate_draft(randomize=True)
            else:
                self.active_field = None
                cell = self.grid.cell_at(point)
                if cell is not None and cell not in (self.draft.start, self.draft.goal):
                    self._set_draft(replace(self.draft, walls=self.draft.walls ^ {cell}))
        return None

    def _focus(self, index: int) -> None:
        self.active_field = index
        self.replace_input = True

    def _handle_field_key(self, event: pygame.event.Event, index: int) -> None:
        if event.key == pygame.K_RETURN:
            self._generate_draft()
            return
        current = "" if self.replace_input else self.dimensions[index]
        character = getattr(event, "unicode", "")
        if event.key == pygame.K_BACKSPACE:
            self.dimensions[index] = current[:-1]
        elif character.isascii() and character.isdecimal() and len(current) < 5:
            self.dimensions[index] = current + character
        else:
            return
        self.replace_input = False
        self.error = None

    def _generate_draft(self, *, randomize: bool = False) -> None:
        try:
            width, height = (int(value) for value in self.dimensions)
            maze = random_maze(width, height) if randomize else MazeMap(width, height)
        except ValueError:
            self.error = f"Enter a width and height from {MIN_MAZE_SIDE} to {MAX_MAZE_SIDE}."
            return
        self.dimensions = [str(width), str(height)]
        self.active_field = None
        self.error = None
        self._set_draft(maze)

    def _set_draft(self, maze: MazeMap) -> None:
        self.draft = maze
        self.grid = _Grid(maze)
        self.shortest = shortest_path_steps(maze)

    def draw(self, screen: pygame.Surface) -> None:
        self._draw_frame(screen, f"Map editor  /  {self.draft.width} x {self.draft.height} draft")
        hover = self.grid.cell_at(pygame.mouse.get_pos())
        if hover in (self.draft.start, self.draft.goal):
            hover = None
        self._draw_grid(screen, self.grid, hover)
        self._text(screen, "Click a cell to add or remove a wall.  S = start  /  G = goal", (37, 568), self.small)

        pygame.draw.rect(screen, _PANEL_COLOR, _PANEL, border_radius=15)
        pygame.draw.rect(screen, _BORDER, _PANEL, width=1, border_radius=15)
        self._text(screen, "MAP SIZE", (500, 155), self.small, _MUTED)
        fields = ((_WIDTH_FIELD, "Width"), (_HEIGHT_FIELD, "Height"))
        for index, (rect, label) in enumerate(fields):
            self._text(screen, label, (rect.x, 183), self.small, _MUTED)
            focused = index == self.active_field
            pygame.draw.rect(screen, _BACKGROUND, rect, border_radius=8)
            pygame.draw.rect(screen, _BLUE if focused else _BORDER, rect, width=1, border_radius=8)
            value = self.dimensions[index]
            if focused and self.replace_input and value:
                width = self.label.size(value)[0]
                pygame.draw.rect(screen, "#304963", (rect.x + 8, rect.y + 8, width + 6, 24), border_radius=3)
            self._text(screen, value, (rect.x + 11, rect.y + 11), self.label)
        self._button(screen, _BLANK_MAP_BUTTON, "New blank map")
        self._button(screen, _RANDOM_MAP_BUTTON, "Random")

        self._text(screen, f"{len(self.draft.walls)} walls", (500, 324), self.small, _MUTED)
        if self.shortest is None:
            self._text(screen, "No route from start to goal", (500, 349), self.label, _CORAL)
        else:
            self._text(screen, f"Shortest route  {self.shortest} steps", (500, 349), self.label, _GREEN)
        if self.error is not None:
            self._text(screen, self.error, (500, 391), self.small, _CORAL)
        elif self.size_pending:
            self._text(screen, "Use New blank map or Random.", (500, 391), self.small, _MUTED)
        self._text(screen, "Applying changes starts a fresh run.", (500, 450), self.small, _MUTED)
        self._button(screen, _CANCEL_MAP_BUTTON, "Cancel")
        self._button(screen, _APPLY_MAP_BUTTON, "Use map", primary=True, enabled=self.can_apply)


def _is_close(event: pygame.event.Event) -> bool:
    return event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)


def _pressed(event: pygame.event.Event, key: int, rect: pygame.Rect) -> bool:
    if event.type == pygame.KEYDOWN:
        return event.key == key
    return event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and rect.collidepoint(event.pos)
