import os

import pytest

from repo_analyst.exploration import ExplorationError, RepositoryExplorer
from repo_analyst.repository import open_repository


@pytest.fixture
def project(tmp_path):
    """Build a sample tree with source files, manifests, config, and ignored entries."""
    root = tmp_path / "project"
    root.mkdir()
    files = {
        "README.md": b"# Demo\n",
        "app/main.py": b"# demo\r\nimport fastapi\r\nprint('HELLO')\r\n",
        "app/secondary.py": b"print('hello')\nprint('hello again')\n",
        "app/empty.py": b"",
        "package.json": b'{"dependencies": {"react": "^19"}}\n',
        "requirements.txt": b"fastapi\n",
        ".github/workflows/ci.yml": b"name: CI\n",
        "node_modules/ignore.js": b"hello\n",
        "asset.bin": b"\0hello",
    }
    for name, contents in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    return root


@pytest.fixture
def explorer(project):
    """Provide an explorer for the sample tree during a test."""
    with open_repository(project) as repo:
        yield RepositoryExplorer(repo)


def test_inventory_and_dependency_previews(explorer):
    """Check repository metadata, framework hints, and paginated manifest previews."""
    info = explorer.get_repository_info()
    assert info["file_count"] == 8
    assert info["languages"] == {"Python": 3}
    assert info["framework_candidates"] == {"React": "package.json", "FastAPI": "requirements.txt"}
    assert ".github/workflows/ci.yml" in info["config_files"]
    assert explorer.get_file_info("app/main.py")["language"] == "Python"
    dependencies = explorer.get_dependencies(limit=1)
    assert dependencies["total"] == 2
    assert dependencies["manifests"][0]["path"] == "package.json"
    assert explorer.get_dependencies(offset=dependencies["next_offset"])["manifests"][0]["lines"] == [
        {"number": 1, "text": "fastapi"}
    ]


def test_list_and_tree_with_scope_and_limits(explorer):
    """Check directory scope, tree depth, and listing limits."""
    assert explorer.list_files("app", "*.py", limit=1) == {
        "files": ["app/empty.py"], "total": 3, "next_offset": 1,
    }
    tree = explorer.get_directory_tree(depth=1)
    assert {entry["path"] for entry in tree["entries"]} == {
        ".github", "README.md", "app", "asset.bin", "package.json", "requirements.txt",
    }
    assert explorer.get_directory_tree("app", limit=2)["truncated"]


def test_read_file_and_search(explorer):
    """Check line numbers, literal search, case sensitivity, and truncated results."""
    excerpt = explorer.read_file("app/main.py", 2, 3)
    assert excerpt["lines"] == [
        {"number": 2, "text": "import fastapi"}, {"number": 3, "text": "print('HELLO')"},
    ]
    assert explorer.read_file("app/empty.py")["total_lines"] == 0
    assert explorer.search_code("hello", pattern="*.py", case_sensitive=True)["matches"] == [
        {"path": "app/secondary.py", "line": 1, "text": "print('hello')"},
        {"path": "app/secondary.py", "line": 2, "text": "print('hello again')"},
    ]
    partial = explorer.search_code("hello", directory="app", limit=2)
    assert partial["truncated"] and partial["partial_file"] == "app/secondary.py"
    assert partial["matches"][0]["path"] == "app/main.py"
    assert explorer.search_code("hello", pattern="*.bin")["files_skipped"] == 1


def test_invalid_source_ranges_and_oversize_source(project):
    """Verify that invalid line ranges, oversized files, and binary input are rejected."""
    (project / "large.txt").write_bytes(b"a" * (128 * 1024 + 1))
    with open_repository(project) as repo:
        explorer = RepositoryExplorer(repo)
        with pytest.raises(ExplorationError, match="exceeds"):
            explorer.read_file("large.txt")
        with pytest.raises(ExplorationError, match="binary"):
            explorer.read_file("asset.bin")
        with pytest.raises(ExplorationError, match="inclusive range"):
            explorer.read_file("app/main.py", 0)
        with pytest.raises(ExplorationError, match="beyond the end"):
            explorer.read_file("app/main.py", 1, 4)


def test_path_and_symlink_boundaries(project, tmp_path):
    """Verify that traversal, symlinks, and special files cannot be read."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source.py").write_text("external contents\n", encoding="utf-8")
    (project / "linked.py").symlink_to(outside / "source.py")
    (project / "linked").symlink_to(outside, target_is_directory=True)
    os.mkfifo(project / "pipe")
    with open_repository(project) as repo:
        explorer = RepositoryExplorer(repo)
        for path in ("../outside/source.py", str(outside / "source.py"), "linked.py", "linked/source.py", "pipe"):
            with pytest.raises(ExplorationError):
                explorer.read_file(path)
        (project / "app/main.py").unlink()
        (project / "app/main.py").symlink_to(outside / "source.py")
        with pytest.raises(ExplorationError, match="Cannot safely open"):
            explorer.read_file("app/main.py")
        (project / "app").rename(project / "old-app")
        (project / "app").symlink_to(outside, target_is_directory=True)
        with pytest.raises(ExplorationError, match="Cannot safely open"):
            explorer.read_file("app/secondary.py")
