"""Validate analysis inputs and resolve the scope of an investigation."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, field_validator, model_validator

from .models import ModelConfig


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
