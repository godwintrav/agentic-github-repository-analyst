"""Check the entry point's readiness response."""

from app import main


def test_main_returns_ready() -> None:
    """Verify that the entry point returns the service response."""
    assert main() == "ready"
