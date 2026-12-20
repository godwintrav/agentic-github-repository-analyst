from pathlib import Path
import subprocess

import pytest

from repo_analyst.settings import get_settings


@pytest.fixture(autouse=True)
def disable_hosted_tracing(monkeypatch):
    """Keep tests offline even when the project's .env enables LangSmith."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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
