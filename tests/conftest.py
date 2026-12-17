from pathlib import Path
import subprocess

import pytest


def git(root: Path, *args: str) -> str:
    """Run Git with a test identity and return its stripped standard output."""
    return subprocess.check_output(
        ["git", "-c", "user.name=Repository Tests", "-c", "user.email=tests@example.com", *args],
        cwd=root,
        text=True,
    ).strip()


@pytest.fixture
def git_repo(tmp_path):
    """Create a temporary Git repository with different contents on main and feature."""
    root = tmp_path / "project"
    root.mkdir()
    git(root, "init", "--initial-branch=main")
    (root / "source.py").write_text("message = 'main'\n", encoding="utf-8")
    git(root, "add", "source.py")
    git(root, "commit", "-m", "Main version")
    git(root, "switch", "-c", "feature")
    (root / "source.py").write_text("message = 'feature'\n", encoding="utf-8")
    git(root, "commit", "-am", "Feature version")
    git(root, "switch", "main")
    return root
