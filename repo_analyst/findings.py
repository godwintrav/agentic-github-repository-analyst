"""Structured observations proposed by the repository analyst."""

from typing import Literal

from pydantic import BaseModel, Field

from .request import AnalysisCategory


class SourceCitation(BaseModel):
    """Identify an exact source excerpt for later validation."""

    file_path: str = Field(description="Repository-relative path from a tool result.")
    start_line: int = Field(ge=1, description="First cited line, inclusive.")
    end_line: int = Field(ge=1, description="Last cited line, inclusive.")
    evidence: str = Field(description="Exact source excerpt from within the cited range.")


class Finding(SourceCitation):
    """An observation or inference with a source citation for later validation."""

    category: AnalysisCategory
    title: str
    severity: Literal["critical", "high", "medium", "low", "informational"]
    confidence: Literal["high", "medium", "low"]
    description: str = Field(description="Observed behavior and any inference drawn from it.")
    impact: str
    recommendation: str


class AnalysisDraft(BaseModel):
    """Agent response with a summary, proposed findings, and investigation limitations."""

    summary: str
    findings: list[Finding]
    limitations: list[str]
