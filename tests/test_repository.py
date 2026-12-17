from pathlib import Path
import subprocess

import pytest

from repo_analyst import repository
from repo_analyst.repository import RepositoryError, open_repository


def test_local_working_tree_metadata_and_edits(git_repo):
    """Verify that local inspection reports HEAD metadata and preserves working-tree edits."""
    (git_repo / "source.py").write_text("working tree edit\n", encoding="utf-8")
    with open_repository(git_repo) as repo:
        assert repo.root == git_repo.resolve()
        assert repo.branch == "main"
        assert repo.commit == subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=git_repo, text=True
        ).strip()
        assert repo.snapshot == "working-tree"
        assert (repo.root / "source.py").read_text() == "working tree edit\n"
    assert (git_repo / "source.py").read_text() == "working tree edit\n"


def test_branch_checkout_is_temporary_even_on_error(git_repo):
    """Verify that a branch checkout is removed after an error and the original stays intact."""
    with pytest.raises(RuntimeError, match="analysis failed"):
        with open_repository(git_repo, branch="feature") as repo:
            checkout = repo.root
            assert repo.branch == "feature"
            assert repo.snapshot == "checkout"
            assert (checkout / "source.py").read_text() == "message = 'feature'\n"
            raise RuntimeError("analysis failed")
    assert not checkout.parent.exists()
    with open_repository(git_repo) as repo:
        assert repo.branch == "main"
        assert (repo.root / "source.py").read_text() == "message = 'main'\n"


def test_branch_selection_rejects_tags(git_repo):
    """Verify that a tag cannot satisfy a request for a branch."""
    subprocess.run(["git", "tag", "release"], cwd=git_repo, check=True)
    with pytest.raises(RepositoryError, match="Branch not found"):
        with open_repository(git_repo, branch="release"):
            pytest.fail("A tag was accepted as a branch")


def test_plain_source_directory(tmp_path):
    """Verify that a plain directory opens and that branch selection requires Git metadata."""
    with open_repository(tmp_path) as repo:
        assert repo.branch is None and repo.commit is None
    with pytest.raises(RepositoryError, match="requires a local Git repository"):
        with open_repository(tmp_path, branch="feature"):
            pytest.fail("Expected branch selection to fail")


@pytest.mark.parametrize("url", [
    "https://github.com.example/owner/project",
    "https://someone@github.com/owner/project",
    "https://github.com/owner/project/tree/main",
    "https://github.com/owner/..",
    "git@github.com:owner/project.git",
])
def test_rejects_unsupported_remote_sources(url):
    """Verify that unsupported remote URL formats raise a repository error."""
    with pytest.raises(RepositoryError, match="GitHub"):
        with open_repository(url):
            pytest.fail("Expected URL validation to fail")


def test_remote_url_and_checkout_lifecycle(monkeypatch, git_repo):
    """Verify GitHub clone arguments and cleanup using a local checkout."""
    run_git = repository._git

    def git_stub(*args, cwd):
        """Check the GitHub clone arguments and substitute a local Git clone."""
        if "clone" in args:
            assert args[-2] == "https://github.com/example/sample.git"
            assert "--depth=1" in args
            assert "--branch=feature" in args
            assert "--no-recurse-submodules" in args
            # Exercise the checkout using local Git without a network dependency.
            return run_git(
                "clone", "--depth=1", "--branch=feature", "--",
                git_repo.as_uri(), args[-1], cwd=cwd,
            )
        return run_git(*args, cwd=cwd)

    monkeypatch.setattr(repository, "_git", git_stub)
    with open_repository("https://github.com/example/sample/", branch="feature") as repo:
        assert repo.name == "sample"
        assert repo.branch == "feature" and repo.commit
        checkout = repo.root
        assert (checkout / "source.py").is_file()
    assert not checkout.parent.exists()


def test_failed_clone_cleans_up_partial_checkout(monkeypatch):
    """Verify that a failed clone removes the partial checkout."""
    attempted_checkouts = []

    def failed_clone(*args, cwd):
        """Create a partial checkout and return a failed Git process result."""
        checkout = Path(args[-1])
        checkout.mkdir()
        (checkout / "partial").touch()
        attempted_checkouts.append(checkout)
        return subprocess.CompletedProcess(args, 128, "", "clone failed")

    monkeypatch.setattr(repository, "_git", failed_clone)
    with pytest.raises(RepositoryError, match="clone failed"):
        with open_repository("https://github.com/example/sample"):
            pytest.fail("Expected cloning to fail")
    assert len(attempted_checkouts) == 1
    assert not attempted_checkouts[0].parent.exists()
