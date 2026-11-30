"""Pygame rendering and user controls."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from secrets import randbits

import pygame

from .environment import GOAL, SIZE, START, WALLS, Action, State
from .evaluator import EvaluationResult, evaluate_policy, shortest_path_steps
from .metrics import RECENT_WINDOW, summarize_recent
from .trainer import Trainer

_WINDOW_SIZE = (856, 610)
_GRID_ORIGIN = (36, 134)
_CELL = 420 // SIZE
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


def play_route(result: EvaluationResult, *, episodes_trained: int | None = None) -> None:
    """Open a standalone replay window for an evaluated route."""
    _run_window(lambda: _ReplayView(Replay(result), episodes_trained))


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

    def _draw_replay_maze(self, screen: pygame.Surface, replay: Replay) -> Action | None:
        path = replay.result.path
        blocked = None
        target = None
        if not replay.finished:
            target = path[replay.step + 1]
            if path[replay.step] == target:
                blocked = replay.result.actions[replay.step]
        self._draw_maze(screen, path[: replay.step + 1], target=target, fraction=replay.fraction, blocked=blocked)
        return blocked

    def _draw_maze(
        self,
        screen: pygame.Surface,
        path: tuple[State, ...],
        *,
        target: State | None = None,
        fraction: float = 0,
        blocked: Action | None = None,
    ) -> None:
        origin_x, origin_y = _GRID_ORIGIN
        for y in range(SIZE):
            for x in range(SIZE):
                position = (x, y)
                rect = pygame.Rect(
                    origin_x + x * _CELL, origin_y + y * _CELL, _CELL - _CELL_GAP, _CELL - _CELL_GAP
                )
                color = _PANEL_COLOR
                if position in WALLS:
                    color = "#344053"
                elif position == START:
                    color = "#153c57"
                elif position == GOAL:
                    color = "#214332"
                pygame.draw.rect(screen, color, rect, border_radius=4)
                pygame.draw.rect(screen, _BORDER, rect, width=1, border_radius=4)
                if position == START:
                    self._text(screen, "S", (rect.x + 4, rect.y + 3), self.cell_label, _BLUE)
                elif position == GOAL:
                    self._text(screen, "G", (rect.x + 4, rect.y + 3), self.cell_label, _GREEN)

        visited = [_cell_center(state) for state in path]
        center = visited[-1]
        if target is not None:
            center = center.lerp(_cell_center(target), min(1.0, fraction / 0.8))
        if len(visited) > 1 or center != visited[-1]:
            pygame.draw.lines(screen, "#347faf", False, [*visited, center], width=3)
        for point in visited:
            pygame.draw.circle(screen, _BLUE, point, 2)

        if blocked is not None:
            direction = pygame.Vector2(_DIRECTIONS[blocked])
            tip = center + direction * 13
            pygame.draw.line(screen, _CORAL, center + direction * 5, tip, width=2)
            pygame.draw.polygon(
                screen, _CORAL, [tip, tip - direction.rotate(30) * 5, tip - direction.rotate(-30) * 5]
            )
            pygame.draw.circle(screen, _CORAL, center, 8, width=1)
        color = _GREEN if path[-1] == GOAL else _BLUE
        pygame.draw.circle(screen, _BACKGROUND, center, 7)
        pygame.draw.circle(screen, color, center, 5)
        pygame.draw.circle(screen, "#e2f2ff", center, 5, width=1)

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
    def __init__(self, replay: Replay, episodes_trained: int | None) -> None:
        super().__init__()
        self.replay = replay
        if episodes_trained is None:
            self.source = "Saved policy"
        else:
            unit = "episode" if episodes_trained == 1 else "episodes"
            self.source = f"After {episodes_trained:,} training {unit}"
        self.shortest = shortest_path_steps()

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
        self._draw_panel(screen, self._draw_replay_maze(screen, self.replay))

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

    @property
    def running(self) -> bool:
        return bool(self.held_inputs)

    @property
    def training_rate(self) -> int:
        return _TRAINING_RATES[self.training_rate_index]

    def handle_event(self, event: pygame.event.Event) -> bool:
        if _is_close(event):
            return True
        if event.type == pygame.WINDOWFOCUSLOST:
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
            result = evaluate_policy(self.trainer.agent, max_steps=self.trainer.config.max_steps)
            self.replay = Replay(result, playing=False, speed_index=speed_index)
            self.replay_episode = completed

    def advance(self, seconds: float) -> None:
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

    def _reset(self, *, new_seed: bool = False) -> None:
        config = self.trainer.config
        if new_seed:
            config = replace(config, seed=randbits(32))
        self.trainer = Trainer(config)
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
        trainer = self.trainer
        completed = len(trainer.history)
        scene = "Training path" if self.running else "Policy replay" if self.replay is not None else "Training"
        subtitle = f"{scene}  /  {completed:,} episodes completed"
        if trainer.config.seed is not None:
            subtitle += f"  /  Seed {trainer.config.seed}"
        self._draw_frame(screen, subtitle)
        if self.running or self.replay is None:
            self._draw_maze(screen, trainer.last_path)
            hint = "Release to prepare the policy replay." if self.running else "Hold Enter or the button to train."
            self._text(screen, hint, (37, 556), self.small, _MUTED)
        else:
            blocked = self._draw_replay_maze(screen, self.replay)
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


def _is_close(event: pygame.event.Event) -> bool:
    return event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)


def _pressed(event: pygame.event.Event, key: int, rect: pygame.Rect) -> bool:
    if event.type == pygame.KEYDOWN:
        return event.key == key
    return event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and rect.collidepoint(event.pos)


def _cell_center(state: State) -> pygame.Vector2:
    x, y = state
    origin_x, origin_y = _GRID_ORIGIN
    half_cell = (_CELL - _CELL_GAP) // 2
    return pygame.Vector2(origin_x + x * _CELL + half_cell, origin_y + y * _CELL + half_cell)
