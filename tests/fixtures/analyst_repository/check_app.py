"""Readiness check for the fixture application."""

from app import main


def test_main_returns_ready() -> None:
    """Check the entry point's return value."""
    assert main() == "ready"
