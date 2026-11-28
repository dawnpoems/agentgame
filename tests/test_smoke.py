"""Basic checks for the initial project structure."""

from maze_rl import __version__


def test_package_can_be_imported() -> None:
    assert __version__ == "0.1.0"
