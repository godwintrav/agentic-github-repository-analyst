"""Open a local source tree or a temporary Git checkout for analysis."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Literal


_GITHUB_URL = re.compile(
    r"https://github\.com/([a-z0-9-]+)/([a-z0-9_.-]+)/?", re.IGNORECASE | re.ASCII
)


class RepositoryError(ValueError):
    """The requested repository could not be opened."""


class RepositoryCloneError(RepositoryError):
    """Git could not clone the requested repository and branch."""


@dataclass(frozen=True)
class Repository:
    root: Path
    source: str
    name: str
    branch: str | None
    commit: str | None
    snapshot: Literal["working-tree", "checkout"]


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run Git with a filtered environment and return its captured output."""
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("GIT_") and key != "SSH_ASKPASS"
    }
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
    )
    try:
        return subprocess.run(
            ["git", "-c", f"core.hooksPath={os.devnull}", *args],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
    except FileNotFoundError as exc:
        raise RepositoryError("Git is required to inspect Git repositories. Install Git and make it available on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RepositoryError("Git operation timed out after 120 seconds. Check your connection and try again.") from exc


def _local_metadata(root: Path) -> tuple[str | None, str | None]:
    """Return the branch and HEAD commit, using None when either is unavailable."""
    if not (root / ".git").exists():
        return None, None
    commit = _git("rev-parse", "--verify", "HEAD", cwd=root)
    branch = _git("symbolic-ref", "--quiet", "--short", "HEAD", cwd=root)
    return (
        branch.stdout.strip() if branch.returncode == 0 else None,
        commit.stdout.strip() if commit.returncode == 0 else None,
    )


def parse_github_source(source: str) -> tuple[str, str]:
    """Validate the GitHub URL format and return the normalized clone URL and name."""
    match = _GITHUB_URL.fullmatch(source)
    if not match:
        raise RepositoryError("Use a public HTTPS GitHub repository URL.")
    owner, slug = match.groups()
    name = slug.removesuffix(".git")
    if name in {"", ".", ".."}:
        raise RepositoryError("The GitHub URL must include a repository name.")
    return f"https://github.com/{owner}/{name}.git", name


def validate_branch_name(branch: str, *, cwd: Path | None = None) -> None:
    """Check branch syntax without fetching or opening a repository."""
    if "\0" in branch or _git(
        "check-ref-format", f"refs/heads/{branch}", cwd=cwd or Path.cwd()
    ).returncode != 0:
        raise RepositoryError(f"Invalid branch name: {branch!r}")


@contextmanager
def open_repository(source: str | Path, *, branch: str | None = None) -> Iterator[Repository]:
    """Keep local trees in place and clean up cloned trees on context exit.

    Local Git metadata describes HEAD even when the working tree has edits.
    Selecting a branch analyzes a separate checkout of that branch.
    """
    remote = isinstance(source, str) and ("://" in source or source.startswith("git@"))
    if remote:
        clone_source, name = parse_github_source(str(source))
    else:
        try:
            root = Path(source).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RepositoryError(f"Cannot open local repository: {source}") from exc
        if not root.is_dir():
            raise RepositoryError(f"Local repository is not a directory: {source}")
        clone_source, name = str(root), root.name
        if branch is None:
            current_branch, commit = _local_metadata(root)
            yield Repository(root, clone_source, name, current_branch, commit, "working-tree")
            return
        if not (root / ".git").exists():
            raise RepositoryError("Branch selection requires a local Git repository root.")

    with TemporaryDirectory(prefix="repo-analyst-") as temp_dir:
        parent = Path(temp_dir)
        root = parent / "checkout"
        args = ["clone", "--template=", "--single-branch", "--no-recurse-submodules"]
        if branch is not None:
            validate_branch_name(branch, cwd=parent)
            args.append(f"--branch={branch}")
        args.extend(["--depth=1"] if remote else ["--local", "--no-hardlinks"])
        protocol = "https" if remote else "file"
        result = _git(
            "-c", "protocol.allow=never",
            "-c", f"protocol.{protocol}.allow=always",
            "-c", "http.followRedirects=false",
            *args, "--", clone_source, str(root), cwd=parent,
        )
        if result.returncode != 0:
            raise RepositoryCloneError(f"Git clone failed: {result.stderr.strip()}")
        current_branch, commit = _local_metadata(root)
        if branch is not None and current_branch != branch:
            raise RepositoryError(f"Branch not found: {branch!r}")
        if commit is None:
            raise RepositoryError("The cloned repository has no commit to analyze.")
        yield Repository(root, clone_source, name, current_branch, commit, "checkout")
