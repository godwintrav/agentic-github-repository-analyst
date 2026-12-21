"""Run repository analysis and export verified reports for application entry points."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
import json
from pathlib import Path
from typing import Literal

from langsmith import trace

from .analyst import build_analyst, run_analysis
from .deep_analyst import build_deep_analyst
from .diagrams import Flowchart, SequenceDiagram, render_flowchart_png, render_sequence_png
from .metrics import MeasurePhase
from .multi_analyst import run_multi_analysis
from .observability import trace_analysis
from .redaction import redact_source
from .report import ReportArtifact, ReportData, collect_report_data, render_report_data
from .report_writer import ReportNarrative, write_report
from .repository import Repository
from .repository_tools import open_repository_run
from .request import AnalysisRequest


class AgentVariant(StrEnum):
    """Select the agent implementation independently of the analysis mode."""

    BASELINE = "baseline"
    DEEP = "deep"
    MULTI = "multi"


@dataclass(frozen=True)
class ReportProgress:
    """Carry a pipeline phase and its current to-do list to an interactive caller."""

    phase: Literal["analysis", "report_writing"]
    plan: tuple[dict[str, str], ...]


_AGENT_BUILDERS = {
    AgentVariant.BASELINE: build_analyst,
    AgentVariant.DEEP: build_deep_analyst,
}


def _validate_output(output: Path, repository: Repository) -> None:
    """Reject existing paths or paths inside the target before running the model."""
    output = output.expanduser().resolve()
    source = Path(repository.source)
    if output.is_relative_to(repository.root) or (source.is_absolute() and output.is_relative_to(source)):
        raise ValueError("Choose an output path outside the target repository.")
    if output.exists():
        raise ValueError("Choose a new output file.")


def generate_report(
    request: AnalysisRequest,
    *,
    agent: AgentVariant = AgentVariant.MULTI,
    output: Path | None = None,
    approved_steps: tuple[str, ...] | None = None,
    on_progress: Callable[[ReportProgress], None] | None = None,
) -> tuple[ReportData, ReportNarrative | None]:
    """Investigate and verify evidence in the checkout, returning data ready to render after cleanup."""
    if approved_steps is not None and agent is not AgentVariant.MULTI:
        raise ValueError("Use the multi-agent runner for an approved plan.")

    def plan_updated(plan: tuple[dict[str, str], ...]) -> None:
        """Publish to-do updates as analysis progress."""
        if on_progress is not None:
            on_progress(ReportProgress("analysis", plan))

    on_plan_update = plan_updated if on_progress is not None else None
    plan_updated(tuple({"content": step, "status": "pending"} for step in approved_steps or ()))
    with open_repository_run(request) as run:
        if output is not None:
            _validate_output(output, run.explorer.repository)
        with trace_analysis(agent.value, request.mode), trace("Repository analysis", run_type="chain") as root:
            if agent is AgentVariant.MULTI:
                result = run_multi_analysis(
                    request, run, approved_steps=approved_steps, on_plan_update=on_plan_update,
                )
            else:
                result = run_analysis(
                    request, run, agent_builder=_AGENT_BUILDERS[agent], on_plan_update=on_plan_update,
                )
            with trace("Validate report", run_type="chain") as validation:
                data = collect_report_data(request, result, run.explorer, agent_name=agent.value)
                validation.end(outputs={
                    "diagram_available": data.diagrams.flowchart is not None,
                    "sequence_available": data.diagrams.sequence is not None,
                    "diagram_exclusions": data.diagrams.exclusions,
                    "status": data.status,
                })
            narrative = None
            if agent is not AgentVariant.BASELINE:
                if on_progress is not None:
                    on_progress(ReportProgress("report_writing", data.plan))
                with trace("Write report narrative", run_type="chain") as writing:
                    writer_metrics = MeasurePhase()
                    narrative = write_report(data, request.model, metrics=writer_metrics)
                    data = replace(data, report_writer_metrics=writer_metrics.snapshot())
                    writing.end(outputs={"narrative_available": narrative is not None})
            root.end(outputs={"status": data.status})
    return data, narrative


def _save_diagram(
    output: Path, kind: str, diagram: Flowchart | SequenceDiagram | None, *, include_png: bool,
) -> tuple[ReportArtifact, ...]:
    """Save the Mermaid source and optionally render a companion PNG."""
    mermaid_path = output.with_name(f"{output.stem}.{kind}.mmd")
    mermaid_label = f"{kind.capitalize()} Mermaid"
    unavailable = "No validated diagram was available."
    if diagram is None:
        mermaid_artifact = ReportArtifact(mermaid_label, mermaid_path.name, "unavailable", unavailable)
    else:
        try:
            with mermaid_path.open("x", encoding="utf-8") as handle:
                handle.write(diagram.mermaid)
        except OSError as exc:
            mermaid_artifact = ReportArtifact(mermaid_label, mermaid_path.name, "failed", redact_source(str(exc)))
        else:
            mermaid_artifact = ReportArtifact(mermaid_label, mermaid_path.name, "saved")
    if not include_png:
        return (mermaid_artifact,)

    png_path = mermaid_path.with_suffix(".png")
    png_label = f"{kind.capitalize()} PNG"
    if diagram is None:
        return mermaid_artifact, ReportArtifact(png_label, png_path.name, "unavailable", unavailable)
    if mermaid_artifact.status == "failed":
        return mermaid_artifact, ReportArtifact(png_label, png_path.name, "unavailable", "Mermaid source export failed.")
    try:
        png = render_sequence_png(diagram) if isinstance(diagram, SequenceDiagram) else render_flowchart_png(diagram)
        with png_path.open("xb") as handle:
            handle.write(png)
    except (OSError, RuntimeError) as exc:
        return mermaid_artifact, ReportArtifact(png_label, png_path.name, "failed", redact_source(str(exc)))
    return mermaid_artifact, ReportArtifact(png_label, png_path.name, "saved")


def save_report(
    output: Path, data: ReportData, narrative: ReportNarrative | None, *, include_png: bool = True,
) -> tuple[ReportArtifact, ...]:
    """Write a new report and return companion file outcomes to the caller."""
    json_path = output.with_suffix(".json")
    if json_path == output:
        json_path = output.with_name(f"{output.name}.json")
    artifacts = []
    with output.open("x", encoding="utf-8") as markdown:
        if data.agent == AgentVariant.MULTI and (
            "architecture" in data.categories or any(item.name == "architecture" for item in data.specialists)
        ):
            artifacts.extend(_save_diagram(output, "architecture", data.diagrams.flowchart, include_png=include_png))
            artifacts.extend(_save_diagram(output, "sequence", data.diagrams.sequence, include_png=include_png))
        json_artifact = ReportArtifact("JSON report", json_path.name, "saved")
        payload = data.to_dict()
        payload["narrative"] = narrative.model_dump(mode="json") if narrative is not None else None
        payload["artifacts"] = [asdict(item) for item in (*artifacts, json_artifact)]
        try:
            with json_path.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError as exc:
            json_artifact = ReportArtifact("JSON report", json_path.name, "failed", redact_source(str(exc)))
        artifacts.append(json_artifact)
        outcomes = tuple(artifacts)
        markdown.write(render_report_data(data, narrative=narrative, artifacts=outcomes))
    return outcomes
