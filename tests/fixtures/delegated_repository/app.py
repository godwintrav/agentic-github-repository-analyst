"""Expose the readiness service through the application's entry point."""

from service import readiness


def main() -> str:
    """Return the readiness service's response."""
    return readiness()
