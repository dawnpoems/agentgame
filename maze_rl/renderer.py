"""Pygame rendering and user controls."""

from dataclasses import dataclass

import pygame

from .environment import GOAL, SIZE, START, WALLS, Action, State
from .evaluator import EvaluationResult, shortest_path_steps

_WINDOW_SIZE = (856, 610)
_GRID_ORIGIN = (36, 134)
_CELL = 83
_PANEL = pygame.Rect(478, 134, 342, 415)
_SPEEDS = (1, 2, 4, 8, 16, 32)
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
    """Open the replay window and handle input until it is closed."""
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode(_WINDOW_SIZE)
        pygame.display.set_caption("Maze RL Trainer")
        clock = pygame.time.Clock()
        view = _ReplayView(Replay(result), episodes_trained)

        while True:
            view.replay.advance(clock.tick(60) / 1000)
            for event in pygame.event.get():
                if view.handle_event(event):
                    return
            view.draw(screen)
            pygame.display.flip()
    finally:
        pygame.font.quit()
        pygame.display.quit()


class _ReplayView:
    def __init__(self, replay: Replay, episodes_trained: int | None) -> None:
        self.replay = replay
        if episodes_trained is None:
            self.source = "Saved policy"
        else:
            unit = "episode" if episodes_trained == 1 else "episodes"
            self.source = f"After {episodes_trained:,} training {unit}"
        self.shortest = shortest_path_steps()
        self.heading = pygame.font.Font(None, 58)
        self.label = pygame.font.Font(None, 25)
        self.small = pygame.font.Font(None, 21)
        self.number = pygame.font.Font(None, 48)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Apply one input event and indicate whether the window should close."""
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            if event.key == pygame.K_SPACE:
                self.replay.toggle()
            elif event.key == pygame.K_r:
                self.replay.restart()
            elif event.key == pygame.K_LEFTBRACKET:
                self.replay.change_speed(-1)
            elif event.key == pygame.K_RIGHTBRACKET:
                self.replay.change_speed(1)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if _PLAY_BUTTON.collidepoint(event.pos):
                self.replay.toggle()
            elif _RESTART_BUTTON.collidepoint(event.pos):
                self.replay.restart()
            elif _SLOW_BUTTON.collidepoint(event.pos):
                self.replay.change_speed(-1)
            elif _FAST_BUTTON.collidepoint(event.pos):
                self.replay.change_speed(1)
        return False

    def draw(self, screen: pygame.Surface) -> None:
        screen.fill(_BACKGROUND)
        self._text(screen, "Maze RL Trainer", (36, 31), self.heading)
        self._text(screen, f"{self.source}  /  Greedy replay", (39, 88), self.label, _MUTED)
        self._draw_maze(screen)
        self._draw_panel(screen)
        self._text(
            screen,
            "Space  Play / pause     R  Restart     [ / ]  Speed     Esc  Close",
            (37, 575),
            self.small,
            _MUTED,
        )

    def _draw_maze(self, screen: pygame.Surface) -> None:
        origin_x, origin_y = _GRID_ORIGIN
        for y in range(SIZE):
            for x in range(SIZE):
                position = (x, y)
                rect = pygame.Rect(origin_x + x * _CELL, origin_y + y * _CELL, _CELL - 3, _CELL - 3)
                color = _PANEL_COLOR
                if position in WALLS:
                    color = "#344053"
                elif position == START:
                    color = "#153c57"
                elif position == GOAL:
                    color = "#214332"
                pygame.draw.rect(screen, color, rect, border_radius=10)
                pygame.draw.rect(screen, _BORDER, rect, width=1, border_radius=10)
                if position == START:
                    self._text(screen, "START", (rect.x + 9, rect.y + 8), self.small, _BLUE)
                elif position == GOAL:
                    self._text(screen, "GOAL", (rect.x + 9, rect.y + 8), self.small, _GREEN)

        replay = self.replay
        visited = [_cell_center(state) for state in replay.result.path[: replay.step + 1]]
        center = visited[-1]
        if not replay.finished:
            target = _cell_center(replay.result.path[replay.step + 1])
            center = center.lerp(target, min(1.0, replay.fraction / 0.8))
        if replay.step or center != visited[-1]:
            pygame.draw.lines(screen, "#347faf", False, [*visited, center], width=6)
        for point in visited:
            pygame.draw.circle(screen, _BLUE, point, 4)

        blocked = self._blocked_action()
        if blocked is not None:
            direction = pygame.Vector2(_DIRECTIONS[blocked])
            tip = center + direction * 29
            pygame.draw.line(screen, _CORAL, center + direction * 13, tip, width=4)
            pygame.draw.polygon(
                screen, _CORAL, [tip, tip - direction.rotate(30) * 10, tip - direction.rotate(-30) * 10]
            )
            pygame.draw.circle(screen, _CORAL, center, 19, width=2)
        color = _GREEN if replay.finished and replay.result.success else _BLUE
        pygame.draw.circle(screen, _BACKGROUND, center, 15)
        pygame.draw.circle(screen, color, center, 12)
        pygame.draw.circle(screen, "#e2f2ff", center, 12, width=2)

    def _draw_panel(self, screen: pygame.Surface) -> None:
        replay = self.replay
        pygame.draw.rect(screen, _PANEL_COLOR, _PANEL, border_radius=15)
        pygame.draw.rect(screen, _BORDER, _PANEL, width=1, border_radius=15)
        self._text(screen, "REPLAY PROGRESS", (500, 155), self.small, _MUTED)
        self._text(screen, f"{replay.step} / {replay.result.steps}", (500, 180), self.number)
        self._text(screen, "steps", (500, 224), self.small, _MUTED)
        track = pygame.Rect(500, 251, 298, 5)
        pygame.draw.rect(screen, _BORDER, track, border_radius=3)
        progress = track.copy()
        progress.width = round(track.width * (replay.step + replay.fraction) / max(1, replay.result.steps))
        if progress.width:
            pygame.draw.rect(screen, _BLUE, progress, border_radius=3)

        blocked = self._blocked_action()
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

    def _blocked_action(self) -> Action | None:
        replay = self.replay
        if replay.finished:
            return None
        current, following = replay.result.path[replay.step : replay.step + 2]
        return replay.result.actions[replay.step] if current == following else None

    def _button(self, screen: pygame.Surface, rect: pygame.Rect, label: str, *, primary: bool = False) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        if primary:
            fill = "#8cccff" if hovered else _BLUE
        else:
            fill = "#304963" if hovered else "#23364c"
        pygame.draw.rect(screen, fill, rect, border_radius=8)
        text = self.label.render(label, True, _BACKGROUND if primary else _TEXT)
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


def _cell_center(state: State) -> pygame.Vector2:
    x, y = state
    origin_x, origin_y = _GRID_ORIGIN
    return pygame.Vector2(origin_x + x * _CELL + 40, origin_y + y * _CELL + 44)
