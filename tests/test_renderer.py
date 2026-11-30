"""Verify replay timing and the graphical training and playback controls."""

from pathlib import Path

import pygame
import pytest

from main import main
from maze_rl import renderer
from maze_rl.agent import QLearningAgent
from maze_rl.environment import START
from maze_rl.evaluator import evaluate_policy
from maze_rl.trainer import Trainer, TrainingConfig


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


def test_graphical_cli_opens_training_with_the_requested_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def record_training(trainer: Trainer, *, save_path: Path | None) -> None:
        calls.append((trainer.config.episodes, trainer.config.seed, trainer.history, save_path))

    monkeypatch.setattr(renderer, "train_in_window", record_training)

    assert main(["--episodes", "100", "--seed", "42"]) == 0
    assert calls == [(100, 42, [], None)]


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


def test_window_holds_training_and_replays_on_the_same_screen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    trainer = Trainer(TrainingConfig(episodes=20, seed=42))
    path = tmp_path / "policy.npz"
    frames = iter([
        (0, []),
        (0, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)]),
        (7, []),
        (13, [pygame.event.Event(pygame.KEYUP, key=pygame.K_RETURN)]),
        (13, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHTBRACKET),
              pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]),
        (13, []),
        (13, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]),
        (13, []),
        (13, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)]),
        (20, [pygame.event.Event(pygame.QUIT)]),
    ])
    previews = []

    class FixedClock:
        def tick(self, _fps: int) -> int:
            return 100

    draw_training = renderer._TrainingView.draw

    def record_preview(view: renderer._TrainingView, screen: pygame.Surface) -> None:
        replay = view.replay
        if replay is not None:
            previews.append((view.replay_episode, replay.step, replay.playing, replay.speed))
        draw_training(view, screen)

    def scripted_events() -> list[pygame.event.Event]:
        expected_count, events = next(frames)
        assert len(trainer.history) == expected_count
        return events

    monkeypatch.setattr(pygame.event, "get", scripted_events)
    monkeypatch.setattr(pygame.time, "Clock", FixedClock)
    monkeypatch.setattr(renderer._TrainingView, "draw", record_preview)

    renderer.train_in_window(trainer, save_path=path)

    assert previews == [
        (13, 0, False, 4),
        (13, 0, True, 8),
        (13, 1, True, 8),
        (13, 1, False, 8),
        (13, 1, False, 8),
        (20, 0, False, 8),
    ]
    restored = QLearningAgent()
    restored.load_q_table(path)
    assert evaluate_policy(restored) == evaluate_policy(trainer.agent)
    assert trainer.last_path[0] == START
    assert len(trainer.last_path) == trainer.history[-1].steps + 1


def test_reset_and_new_seed_clear_the_previous_run_and_wait_for_a_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(renderer, "randbits", lambda _: 23)
    pygame.font.init()
    try:
        trainer = Trainer(TrainingConfig(episodes=20, seed=42))
        trainer.train_episode()
        view = renderer._TrainingView(trainer, None)

        view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert not view.running
        assert view.trainer.config.seed == 42
        assert view.trainer.history == []
        assert view.trainer.last_path == (START,)

        view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
        assert not view.running
        assert view.trainer.config.seed == 23
        view.advance(0.1)
        assert not view.trainer.history
        view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        view.advance(0.1)
        assert view.trainer.history
    finally:
        pygame.font.quit()


def test_mouse_release_outside_button_and_focus_loss_stop_training() -> None:
    pygame.font.init()
    try:
        trainer = Trainer(TrainingConfig(episodes=50, seed=42))
        view = renderer._TrainingView(trainer, None)
        view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS))
        assert view.training_rate == 30

        view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(570, 420)))
        view.advance(0.1)
        assert len(trainer.history) == 4
        view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(12, 12)))
        view.advance(1)
        assert not view.running and len(trainer.history) == 4

        view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        view.advance(0.1)
        assert len(trainer.history) == 8
        view.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        view.advance(1)
        assert not view.running and len(trainer.history) == 8
        assert view.replay_episode == 8
    finally:
        pygame.font.quit()
