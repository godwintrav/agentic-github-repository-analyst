"""Bind read-only LangChain tools and source coverage to one repository run."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock

from langchain.tools import BaseTool, tool

from .exploration import ExplorationError, RepositoryExplorer
from .redaction import redact_source
from .repository import open_repository
from .request import AnalysisRequest


class RepositoryRun:
    """Hold the explorer, tools, and source coverage for an open checkout."""

    def __init__(self, explorer: RepositoryExplorer):
        """Create the allowlisted tools and initialize per-run coverage."""
        self.explorer = explorer
        self._lines: dict[str, dict[str, set[int]]] = {}
        self._full_reads: set[str] = set()
        self._lock = Lock()
        self.tools = self._build_tools()

    def coverage(self) -> dict:
        """Return a snapshot of paths and line numbers exposed to the model by each tool."""
        with self._lock:
            return {
                "file_count": len(self._lines),
                "files": {
                    path: {
                        "full_read": path in self._full_reads,
                        "lines_by_tool": {
                            name: sorted(numbers) for name, numbers in sorted(tools.items())
                        },
                    }
                    for path, tools in sorted(self._lines.items())
                },
            }

    def _record(self, path: str, tool_name: str, numbers: set[int], total: int | None = None) -> None:
        """Track exposed source lines and whether one read returned the entire file."""
        if numbers:
            with self._lock:
                self._lines.setdefault(path, {}).setdefault(tool_name, set()).update(numbers)
                if len(numbers) == total:
                    self._full_reads.add(path)

    @staticmethod
    def _call(method: Callable[..., dict], *args, **kwargs) -> dict:
        """Turn expected exploration failures into recoverable tool results."""
        try:
            return method(*args, **kwargs)
        except ExplorationError as exc:
            return {"error": redact_source(str(exc))}

    def _build_tools(self) -> list[BaseTool]:
        """Expose typed wrappers around the seven read-only explorer operations."""
        explorer = self.explorer

        @tool
        def list_files(
            directory: str = ".", pattern: str = "*", offset: int = 0, limit: int = 100
        ) -> dict:
            """List indexed paths under a relative directory with glob filtering and pagination."""
            return self._call(explorer.list_files, directory, pattern, offset, limit)

        @tool
        def get_directory_tree(directory: str = ".", depth: int = 3, limit: int = 100) -> dict:
            """Show files and directories under a relative path up to the specified depth."""
            return self._call(explorer.get_directory_tree, directory, depth, limit)

        @tool
        def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> dict:
            """Read inclusive one-based source lines from a relative path. Omit end_line to read a page up to EOF."""
            result = self._call(explorer.read_file, path, start_line, end_line)
            if "lines" in result:
                self._record(
                    path, "read_file", {line["number"] for line in result["lines"]}, result["total_lines"]
                )
            return result

        @tool
        def search_code(
            query: str,
            directory: str = ".",
            pattern: str = "*",
            case_sensitive: bool = False,
            limit: int = 30,
            offset: int = 0,
        ) -> dict:
            """Search for a literal string and return line-numbered previews from matching paths."""
            result = self._call(explorer.search_code, query, directory, pattern, case_sensitive, limit, offset)
            for match in result.get("matches", ()):
                self._record(match["path"], "search_code", {match["line"]})
            return result

        @tool
        def get_file_info(path: str) -> dict:
            """Get file size, language, and manifest and configuration flags for a relative path."""
            return self._call(explorer.get_file_info, path)

        @tool
        def get_repository_info() -> dict:
            """Get repository provenance, languages, and candidate framework evidence."""
            return self._call(explorer.get_repository_info)

        @tool
        def get_dependencies(directory: str = ".", offset: int = 0, limit: int = 10) -> dict:
            """List dependency manifests and return line-numbered source previews."""
            result = self._call(explorer.get_dependencies, directory, offset, limit)
            for preview in result.get("manifests", ()):
                self._record(
                    preview["path"], "get_dependencies", {line["number"] for line in preview.get("lines", ())}
                )
            return result

        return [
            list_files, get_directory_tree, read_file, search_code,
            get_file_info, get_repository_info, get_dependencies,
        ]


def deep_repository_tools(run: RepositoryRun) -> list[BaseTool]:
    """Give the repository reader a distinct name beside the in-memory reader."""
    return [
        tool.model_copy(update={"name": "read_repository_file"}) if tool.name == "read_file" else tool
        for tool in run.tools
    ]


@contextmanager
def open_repository_run(request: AnalysisRequest) -> Iterator[RepositoryRun]:
    """Keep the checkout open while callers invoke tools and validate cited excerpts."""
    with open_repository(request.repo, branch=request.branch) as repository:
        explorer = RepositoryExplorer(repository, source_filter=redact_source)
        yield RepositoryRun(explorer)
