from repo_analyst.repository_tools import deep_repository_tools, open_repository_run
from repo_analyst.exploration import ExplorationError
from repo_analyst.request import AnalysisRequest
import pytest


def test_tool_registration_and_recoverable_errors(git_repo):
    """Check tool schemas, recoverable errors, and checkout lifetime during validation."""
    with open_repository_run(AnalysisRequest(repo=git_repo, branch="feature")) as run:
        root = run.explorer.repository.root
        tools = {tool.name: tool for tool in run.tools}
        assert set(tools) == {
            "list_files", "get_directory_tree", "read_file", "search_code",
            "get_file_info", "get_repository_info", "get_dependencies",
        }
        read = tools["read_file"]
        assert set(read.args) == {"path", "start_line", "end_line"}
        assert "error" in read.invoke({"path": "../source.py"})
        assert "total lines: 1" in read.invoke({"path": "source.py", "start_line": 99})["error"]
        assert run.coverage()["files"] == {}

        result = read.invoke({"path": "source.py", "end_line": 99})
        assert result["lines"][0]["text"] == "message = 'feature'"
        assert run.explorer.read_file("source.py") == result
        assert run.coverage()["files"]["source.py"]["full_read"]
        assert root.exists()
    assert not root.exists()


def test_repository_reader_identifies_directory_paths(tmp_path):
    """Give the Deep Agent a recovery hint when it passes a directory to the reader."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.py").write_text("enabled = True\n", encoding="utf-8")
    with open_repository_run(AnalysisRequest(repo=tmp_path)) as run:
        tools = {tool.name: tool for tool in deep_repository_tools(run)}
        read = tools["read_repository_file"]
        error = read.invoke({"path": "config"})["error"]
        assert "'config' is a directory" in error
        assert "search_code with the directory argument" in error
        assert run.coverage()["file_count"] == 0
        assert tools["list_files"].invoke({"directory": "config"})["files"] == ["config/settings.py"]
        assert read.invoke({"path": "config/settings.py"})["lines"][0]["text"] == "enabled = True"


def test_tool_paginates_oversized_line_ranges(tmp_path):
    """Page long requests without weakening strict citation reads."""
    (tmp_path / "app.py").write_text("pass\n" * 250, encoding="utf-8")
    with open_repository_run(AnalysisRequest(repo=tmp_path)) as run:
        read = next(tool for tool in run.tools if tool.name == "read_file")
        first = read.invoke({"path": "app.py", "start_line": 11, "end_line": 250})
        assert len(first["lines"]) == 200
        assert first["lines"][-1]["number"] == 210
        assert first["next_line"] == 211
        second = read.invoke({"path": "app.py", "start_line": first["next_line"], "end_line": 999})
        assert len(second["lines"]) == 40
        assert second["next_line"] is None
        assert "error" in read.invoke({"path": "app.py", "start_line": 20, "end_line": 10})
        with pytest.raises(ExplorationError, match="up to 200"):
            run.explorer.read_file("app.py", 11, 250)


def test_coverage_counts_only_returned_source(tmp_path):
    """Keep metadata out of coverage and distinguish full reads from previews."""
    (tmp_path / "main.py").write_text("first\nsecond\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    with open_repository_run(AnalysisRequest(repo=tmp_path)) as run:
        tools = {tool.name: tool for tool in run.tools}
        tools["list_files"].invoke({})
        tools["get_directory_tree"].invoke({})
        tools["get_file_info"].invoke({"path": "main.py"})
        tools["get_repository_info"].invoke({})
        tools["search_code"].invoke({"query": "missing"})
        assert run.coverage() == {"file_count": 0, "files": {}}

        tools["read_file"].invoke({"path": "main.py", "end_line": 1})
        tools["search_code"].invoke({"query": "second"})
        tools["get_dependencies"].invoke({})
        assert run.coverage() == {
            "file_count": 2,
            "files": {
                "main.py": {"full_read": False, "lines_by_tool": {"read_file": [1], "search_code": [2]}},
                "requirements.txt": {"full_read": False, "lines_by_tool": {"get_dependencies": [1]}},
            },
        }


def test_source_is_redacted_before_any_tool_exposes_it(tmp_path):
    """Check that reads, truncated searches, and previews share redaction and line numbers."""
    secret = "fixture-secret-value"
    (tmp_path / "requirements.txt").write_text(
        f'fastapi\napi_key = "{secret}"\n'
        "-----BEGIN PRIVATE KEY-----\nfixture-key-data\n-----END PRIVATE KEY-----\n"
        "requests\n",
        encoding="utf-8",
    )
    with open_repository_run(AnalysisRequest(repo=tmp_path)) as run:
        tools = {tool.name: tool for tool in run.tools}
        read = tools["read_file"].invoke({"path": "requirements.txt"})
        preview = tools["get_dependencies"].invoke({})["manifests"][0]
        matches = tools["search_code"].invoke({"query": "[REDACTED]"})["matches"]
        assert read == preview == run.explorer.read_file("requirements.txt")
        assert secret not in str(read)
        assert "fixture-key-data" not in str(read)
        assert [match["line"] for match in matches] == [2, 3, 4, 5]
        assert read["lines"][-1] == {"number": 6, "text": "requests"}
        assert tools["search_code"].invoke({"query": secret})["matches"] == []
