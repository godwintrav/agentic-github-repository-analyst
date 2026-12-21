"""Structured observations proposed by the repository analyst."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from .request import AnalysisCategory


class SourceRange(BaseModel):
    """Identify a repository file and inclusive range of source lines."""

    file_path: str = Field(description="Repository-relative path from a tool result.")
    start_line: int = Field(ge=1, description="First cited line, inclusive.")
    end_line: int = Field(ge=1, description="Last cited line, inclusive.")


class SourceCitation(SourceRange):
    """Identify an exact source excerpt for later validation."""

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


@dataclass(frozen=True)
class ArchitectureCoverageResult:
    """Record the validation outcome for one architecture coverage requirement."""

    topic: str
    status: Literal["covered", "not_applicable", "missing"]
    detail: str
    references: tuple[SourceRange, ...] = ()


@dataclass(frozen=True)
class DelegationResult:
    """Record the outcome of one specialist call and retain its draft when available."""

    specialist: str
    draft: AnalysisDraft | None = None
    error: str | None = None
    architecture_coverage: tuple[ArchitectureCoverageResult, ...] = ()
    gaps: tuple[str, ...] = ()
