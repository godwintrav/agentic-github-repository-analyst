"""Validate analysis inputs and resolve the scope of an investigation."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, field_validator, model_validator

from .models import ModelConfig
from .repository import parse_github_source, validate_branch_name


AnalysisCategory = Literal["architecture", "security", "quality", "testing"]
AnalysisMode = Literal["full", "architecture", "security", "quality", "testing", "custom"]
_FULL_SCOPE: tuple[AnalysisCategory, ...] = ("architecture", "security", "quality", "testing")


class AnalysisRequest(BaseModel):
    """Identify a repository, an analysis scope, and optional provider settings."""

    repo: str | Path
    branch: str | None = None
    mode: AnalysisMode = "full"
    task: str | None = None
    model: ModelConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def infer_mode(cls, data: Any) -> Any:
        """Select custom for a task-only request and full when neither input is supplied."""
        if isinstance(data, dict) and data.get("mode") is None:
            task = data.get("task")
            mode = "custom" if isinstance(task, str) and task.strip() else "full"
            return {**data, "mode": mode}
        return data

    @field_validator("repo", "branch")
    @classmethod
    def reject_blank_source(cls, value: str | Path | None) -> str | Path | None:
        """Reject blank repository or branch strings while preserving local path spelling."""
        if isinstance(value, str) and not value.strip():
            raise ValueError("Value must not be blank.")
        return value

    @field_validator("task")
    @classmethod
    def normalize_task(cls, value: str | None) -> str | None:
        """Trim task text and treat whitespace-only input as absent."""
        return (value.strip() or None) if value is not None else None

    @model_validator(mode="after")
    def require_custom_task(self) -> Self:
        """Require instructions when the user selects custom analysis."""
        if self.mode == "custom" and self.task is None:
            raise ValueError("Custom analysis requires a nonblank task.")
        return self

    @property
    def categories(self) -> tuple[AnalysisCategory, ...]:
        """Return the fixed categories, leaving custom scope to the task text."""
        if self.mode == "full":
            return _FULL_SCOPE
        if self.mode == "custom":
            return ()
        return (self.mode,)


def build_github_request(
    repo: str,
    *,
    branch: str | None = None,
    mode: AnalysisMode | None = None,
    task: str | None = None,
    model: ModelConfig | None = None,
) -> AnalysisRequest:
    """Validate a GitHub form submission before planning or cloning."""
    clone_url, _ = parse_github_source(repo.strip())
    request = AnalysisRequest(
        repo=clone_url,
        branch=(branch or "").strip() or None,
        mode="full" if mode is None else mode,
        task=task,
        model=model,
    )
    if request.branch is not None:
        validate_branch_name(request.branch)
    return request
