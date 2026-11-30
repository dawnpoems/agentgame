"""Verify replay timing and the graphical command path."""

import pygame
import pytest

from main import main
from maze_rl import renderer
from maze_rl.agent import QLearningAgent
from maze_rl.evaluator import evaluate_policy


def test_replay_pauses_at_its_current_position_and_restarts_from_the_start() -> None:
    replay = renderer.Replay(evaluate_policy(QLearningAgent(), max_steps=3))

    replay.advance(0.375)
    assert (replay.step, replay.fraction) == (1, 0.5)
    replay.toggle()
    replay.advance(1)
    assert (replay.step, replay.fraction) == (1, 0.5)

    replay.change_speed(1)
    assert replay.speed == 8
    replay.toggle()
    replay.advance(1)
    assert replay.finished and not replay.playing
    assert (replay.step, replay.fraction) == (3, 0.0)

    replay.toggle()
    assert replay.playing and not replay.finished
    assert (replay.step, replay.fraction, replay.speed) == (0, 0.0, 8)


def test_graphical_cli_uses_the_greedy_route_after_the_requested_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def record_replay(result, *, episodes_trained):
        calls.append((result.success, result.steps, episodes_trained))

    monkeypatch.setattr(renderer, "play_route", record_replay)

    assert main(["--episodes", "100", "--seed", "42"]) == 0
    assert calls == [(True, 8, 100)]


def test_replay_window_draws_and_responds_to_mouse_and_keyboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    replay = renderer.Replay(evaluate_policy(QLearningAgent(), max_steps=3))
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((856, 610))
        view = renderer._ReplayView(replay, 1)
        view.draw(screen)
        assert not view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        assert not replay.playing
        assert not view.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(773, 502))
        )
        assert replay.speed == 8
        assert not view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert replay.playing
        replay.advance(0.5)
        view.draw(screen)
        assert replay.finished
        assert view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    finally:
        pygame.font.quit()
        pygame.display.quit()
