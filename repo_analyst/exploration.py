"""Bounded source inspection shared by the agent variants."""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from fnmatch import fnmatchcase
import os
from pathlib import PurePosixPath
import re
import stat
from typing import BinaryIO

from .repository import Repository


_IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist", "target",
    ".next", "coverage", "vendor",
}
_LANGUAGES = {
    ".c": "C", ".h": "C/C++", ".cpp": "C++", ".cs": "C#", ".go": "Go",
    ".java": "Java", ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".kt": "Kotlin", ".php": "PHP", ".py": "Python", ".rb": "Ruby", ".rs": "Rust",
    ".sh": "Shell", ".sql": "SQL", ".swift": "Swift", ".ts": "TypeScript",
    ".tsx": "TypeScript", ".vue": "Vue",
}
_MANIFESTS = {
    "pyproject.toml", "Pipfile", "setup.py", "setup.cfg", "package.json", "go.mod",
    "Cargo.toml", "Gemfile", "pom.xml", "build.gradle", "build.gradle.kts",
    "composer.json", "Package.swift", "pubspec.yaml",
}
_FRAMEWORKS = {
    "django": "Django", "fastapi": "FastAPI", "flask": "Flask", "react": "React",
    "next": "Next.js", "vue": "Vue", "express": "Express", "spring-boot": "Spring Boot",
    "rails": "Rails", "gin-gonic/gin": "Gin", "actix-web": "Actix Web",
}
_MAX_FILE_BYTES = 128 * 1024
_MAX_READ_LINES = 200
_MAX_LIST_ENTRIES = 500
_MAX_SEARCH_FILES = 500


class ExplorationError(ValueError):
    """The requested path or tool input cannot be inspected."""


class _UnreadableText(ExplorationError):
    """A file is binary, undecodable, or too large for source inspection."""


def _is_manifest(path: str) -> bool:
    """Check whether the file name matches a supported dependency manifest."""
    name = PurePosixPath(path).name
    return (
        name in _MANIFESTS
        or fnmatchcase(name, "requirements*.txt")
        or name.endswith(".csproj")
    )


def _is_config(path: str) -> bool:
    """Check whether the path matches a recognized configuration file."""
    name = PurePosixPath(path).name
    return (
        path.startswith(".github/workflows/")
        or name in {"Dockerfile", "Makefile", ".gitignore", ".editorconfig"}
        or PurePosixPath(name).suffix in {".ini", ".toml", ".yaml", ".yml", ".cfg", ".json"}
    )


def _path_parts(path: str) -> list[str]:
    """Validate a repository-relative POSIX path and return its components."""
    parts = path.split("/")
    if (
        any(part in {"", ".", ".."} or part in _IGNORED_DIRS for part in parts)
        or any(character in path for character in ("\\", "\0", ":"))
    ):
        raise ExplorationError(f"Use a safe repository-relative path: {path!r}")
    return parts


class RepositoryExplorer:
    """Index one repository and expose read-only tools using relative POSIX paths."""

    def __init__(self, repository: Repository, *, source_filter: Callable[[str], str] | None = None):
        """Index the repository and optionally filter source text before returning excerpts."""
        self.repository = repository
        self._source_filter = source_filter
        self._files, self._directories = self._index()
        self._file_set = set(self._files)
        self._directory_set = set(self._directories)
        self._manifests = [path for path in self._files if _is_manifest(path)]

    def _index(self) -> tuple[list[str], list[str]]:
        """Return sorted relative paths for regular files and directories without following symlinks."""
        root = self.repository.root
        files: list[str] = []
        directories: list[str] = []
        for base, dirs, names, directory_fd in os.fwalk(root, follow_symlinks=False):
            relative = PurePosixPath(base).relative_to(root)
            dirs[:] = [
                name for name in dirs
                if name not in _IGNORED_DIRS and self._has_type(directory_fd, name, stat.S_ISDIR)
            ]
            directories.extend((relative / name).as_posix() for name in dirs)
            files.extend(
                (relative / name).as_posix() for name in names
                if name not in _IGNORED_DIRS and self._has_type(directory_fd, name, stat.S_ISREG)
            )
        return sorted(files), sorted(directories)

    @staticmethod
    def _has_type(directory_fd: int, name: str, type_check: Callable[[int], bool]) -> bool:
        # Paths incompatible with the tool interface are omitted from the index.
        """Check an entry's filesystem type without following symlinks."""
        if "\\" in name or ":" in name:
            return False
        try:
            return type_check(os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_mode)
        except OSError:
            return False

    @contextmanager
    def _open_file(self, path: str) -> Iterator[tuple[BinaryIO, os.stat_result]]:
        """Open an indexed regular file without following symlinks and close it on exit."""
        if path == "." or path in self._directory_set:
            raise ExplorationError(
                f"{path!r} is a directory. Use list_files or get_directory_tree, "
                "or search_code with the directory argument, then read a file path."
            )
        parts = _path_parts(path)
        if path not in self._file_set:
            raise ExplorationError(f"File is outside the source index: {path!r}")
        with ExitStack() as stack:
            # Walk by descriptor so replacing a path with a symlink cannot redirect a read.
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                directory_fd = os.open(self.repository.root, directory_flags)
                stack.callback(os.close, directory_fd)
                for part in parts[:-1]:
                    directory_fd = os.open(part, directory_flags, dir_fd=directory_fd)
                    stack.callback(os.close, directory_fd)
                file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                fd = os.open(parts[-1], file_flags, dir_fd=directory_fd)
                stack.callback(os.close, fd)
                info = os.fstat(fd)
            except OSError as exc:
                raise ExplorationError(f"Cannot safely open repository file: {path!r}") from exc
            if not stat.S_ISREG(info.st_mode):
                raise ExplorationError(f"Path is not a regular file: {path!r}")
            handle = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
            yield handle, info

    def _text(self, path: str) -> list[str]:
        """Read a size-limited UTF-8 file and return its lines with normalized line endings."""
        with self._open_file(path) as (handle, info):
            if info.st_size > _MAX_FILE_BYTES:
                raise _UnreadableText(f"File exceeds {_MAX_FILE_BYTES} bytes: {path!r}")
            try:
                data = handle.read(_MAX_FILE_BYTES + 1)
            except OSError as exc:
                raise ExplorationError(f"Cannot read repository file: {path!r}") from exc
        if len(data) > _MAX_FILE_BYTES or b"\0" in data:
            raise _UnreadableText(f"File is binary or exceeds the read limit: {path!r}")
        try:
            # Use conventional source line endings while preserving other Unicode characters.
            source = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            raise _UnreadableText(f"File is not UTF-8 text: {path!r}") from exc
        if self._source_filter is not None:
            source = self._source_filter(source)
        return source.removesuffix("\n").split("\n") if source else []

    def _directory_prefix(self, directory: str) -> str:
        """Validate a directory and return the prefix used to select its descendants."""
        if directory == ".":
            return ""
        _path_parts(directory)
        if directory not in self._directory_set:
            raise ExplorationError(f"Directory is outside the source index: {directory!r}")
        return directory + "/"

    def list_files(
        self, directory: str = ".", pattern: str = "*", offset: int = 0, limit: int = 100
    ) -> dict:
        """List relative file paths in a directory subtree with glob filtering and pagination."""
        if offset < 0 or not 1 <= limit <= _MAX_LIST_ENTRIES:
            raise ExplorationError(f"Use offset >= 0 and a limit from 1 to {_MAX_LIST_ENTRIES}.")
        prefix = self._directory_prefix(directory)
        matched = [
            path for path in self._files
            if path.startswith(prefix) and fnmatchcase(path[len(prefix):], pattern)
        ]
        return {
            "files": matched[offset:offset + limit],
            "total": len(matched),
            "next_offset": offset + limit if offset + limit < len(matched) else None,
        }

    def get_directory_tree(self, directory: str = ".", depth: int = 3, limit: int = 100) -> dict:
        """Return a bounded tree as repository-relative path and type entries."""
        if depth < 1 or not 1 <= limit <= _MAX_LIST_ENTRIES:
            raise ExplorationError(f"Use depth >= 1 and a limit from 1 to {_MAX_LIST_ENTRIES}.")
        prefix = self._directory_prefix(directory)
        entries = sorted(
            (path, entry_type)
            for paths, entry_type in [(self._directories, "directory"), (self._files, "file")]
            for path in paths
            if path.startswith(prefix) and path[len(prefix):].count("/") < depth
        )
        return {
            "directory": directory,
            "depth": depth,
            "entries": [{"path": path, "type": kind} for path, kind in entries[:limit]],
            "truncated": len(entries) > limit,
        }

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None, *, clamp_end: bool = False
    ) -> dict:
        """Read an inclusive range, optionally clipping it to one page and the file's end."""
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ExplorationError("Use an inclusive range with 1 <= start_line <= end_line.")
        last_allowed = start_line + _MAX_READ_LINES - 1
        if not clamp_end and end_line is not None and end_line > last_allowed:
            raise ExplorationError(f"Use a valid inclusive range of up to {_MAX_READ_LINES} lines.")
        lines = self._text(path)
        end = min(len(lines), last_allowed, end_line if end_line is not None else start_line + 119)
        if (start_line > max(1, len(lines))) or (
            not clamp_end and end_line is not None and end_line > len(lines)
        ):
            raise ExplorationError(f"Line range is beyond the end of {path!r} (total lines: {len(lines)}).")
        return {
            "path": path,
            "total_lines": len(lines),
            "lines": [
                {"number": number, "text": lines[number - 1]}
                for number in range(start_line, end + 1)
            ],
            "next_line": end + 1 if end < len(lines) else None,
        }

    def search_code(
        self,
        query: str,
        directory: str = ".",
        pattern: str = "*",
        case_sensitive: bool = False,
        limit: int = 30,
        offset: int = 0,
    ) -> dict:
        """Search for a literal string in source lines, with a path glob and file offset."""
        if not query or "\n" in query or "\r" in query or not 1 <= limit <= 100:
            raise ExplorationError("Use a single-line search query and a match limit from 1 to 100.")
        page = self.list_files(directory, pattern, offset, _MAX_SEARCH_FILES)
        needle = query if case_sensitive else query.casefold()
        matches = []
        skipped = 0
        files_scanned = 0
        for index, path in enumerate(page["files"], start=offset):
            try:
                lines = self._text(path)
            except ExplorationError:
                skipped += 1
                continue
            files_scanned += 1
            for line_number, line in enumerate(lines, start=1):
                if needle in (line if case_sensitive else line.casefold()):
                    if len(matches) == limit:
                        return {
                            "matches": matches,
                            "files_scanned": files_scanned,
                            "files_skipped": skipped,
                            "truncated": True,
                            "next_offset": index + 1 if index + 1 < page["total"] else None,
                            "partial_file": path,
                        }
                    matches.append({"path": path, "line": line_number, "text": line[:300]})
        return {
            "matches": matches,
            "files_scanned": files_scanned,
            "files_skipped": skipped,
            "truncated": page["next_offset"] is not None,
            "next_offset": page["next_offset"],
            "partial_file": None,
        }

    def get_file_info(self, path: str) -> dict:
        """Get file size, language indicator, and manifest/configuration flags."""
        with self._open_file(path) as (_, info):
            return {
                "path": path,
                "size_bytes": info.st_size,
                "language": _LANGUAGES.get(PurePosixPath(path).suffix.lower()),
                "is_manifest": _is_manifest(path),
                "is_config": _is_config(path),
            }

    def get_dependencies(self, directory: str = ".", offset: int = 0, limit: int = 10) -> dict:
        """Locate dependency declarations and return source previews for matching manifests."""
        if offset < 0 or not 1 <= limit <= 20:
            raise ExplorationError("Use offset >= 0 and a manifest limit from 1 to 20.")
        prefix = self._directory_prefix(directory)
        paths = [path for path in self._manifests if path.startswith(prefix)]
        manifests = []
        for path in paths[offset:offset + limit]:
            try:
                preview = self.read_file(path)
            except ExplorationError as exc:
                preview = {"path": path, "error": str(exc)}
            manifests.append(preview)
        return {
            "manifests": manifests,
            "total": len(paths),
            "next_offset": offset + limit if offset + limit < len(paths) else None,
        }

    def get_repository_info(self) -> dict:
        """Summarize provenance, indexed languages, and candidate framework evidence."""
        repo = self.repository
        languages = Counter()
        for path in self._files:
            if language := _LANGUAGES.get(PurePosixPath(path).suffix.lower()):
                languages[language] += 1
        frameworks = {}
        for path in self._manifests[:_MAX_SEARCH_FILES]:
            try:
                manifest = "\n".join(self._text(path)).lower()
            except ExplorationError:
                continue
            for dependency, framework in _FRAMEWORKS.items():
                if re.search(rf"(?<![\w.-]){re.escape(dependency)}(?![\w.-])", manifest):
                    frameworks.setdefault(framework, path)
        config_files = [path for path in self._files if _is_config(path)]
        return {
            "name": repo.name,
            "source": repo.source,
            "branch": repo.branch,
            "commit": repo.commit,
            "snapshot": repo.snapshot,
            "file_count": len(self._files),
            "languages": dict(languages.most_common()),
            "framework_candidates": frameworks,
            "framework_manifest_limit": _MAX_SEARCH_FILES,
            "manifests": self._manifests[:100],
            "manifest_count": len(self._manifests),
            "config_files": config_files[:100],
            "config_file_count": len(config_files),
        }
