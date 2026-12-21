"""Run the repository analyst from the command line."""

from dataclasses import asdict, replace
from enum import StrEnum
import json
from pathlib import Path
from typing import Annotated

import typer
from langsmith import trace

from .analyst import build_analyst, run_analysis
from .deep_analyst import build_deep_analyst
from .diagrams import Flowchart, SequenceDiagram, render_flowchart_png, render_sequence_png
from .metrics import MeasurePhase
from .models import ModelConfig
from .multi_analyst import run_multi_analysis
from .observability import trace_analysis
from .redaction import redact_source
from .report import ReportArtifact, ReportData, collect_report_data, render_report_data
from .report_writer import ReportNarrative, write_report
from .repository_tools import open_repository_run
from .request import AnalysisRequest


class AgentVariant(StrEnum):
    """Select the agent implementation independently of the analysis mode."""

    BASELINE = "baseline"
    DEEP = "deep"
    MULTI = "multi"


_AGENT_BUILDERS = {
    AgentVariant.BASELINE: build_analyst,
    AgentVariant.DEEP: build_deep_analyst,
}


def _save_diagram(
    output: Path, kind: str, diagram: Flowchart | SequenceDiagram | None,
) -> tuple[ReportArtifact, ReportArtifact]:
    """Save available diagram files and record outcomes for both report formats."""
    mermaid_path = output.with_name(f"{output.stem}.{kind}.mmd")
    png_path = mermaid_path.with_suffix(".png")
    mermaid_label = f"{kind.capitalize()} Mermaid"
    png_label = f"{kind.capitalize()} PNG"
    if diagram is None:
        reason = "No validated diagram was available."
        return (
            ReportArtifact(mermaid_label, mermaid_path.name, "unavailable", reason),
            ReportArtifact(png_label, png_path.name, "unavailable", reason),
        )
    try:
        with mermaid_path.open("x", encoding="utf-8") as handle:
            handle.write(diagram.mermaid)
    except OSError as exc:
        reason = redact_source(str(exc))
        typer.echo(f"{mermaid_label} export failed: {reason}", err=True)
        return (
            ReportArtifact(mermaid_label, mermaid_path.name, "failed", reason),
            ReportArtifact(png_label, png_path.name, "unavailable", "Mermaid source export failed."),
        )
    typer.echo(f"{mermaid_label} written to {mermaid_path}")
    mermaid_artifact = ReportArtifact(mermaid_label, mermaid_path.name, "saved")
    try:
        png = render_sequence_png(diagram) if isinstance(diagram, SequenceDiagram) else render_flowchart_png(diagram)
        with png_path.open("xb") as handle:
            handle.write(png)
    except (OSError, RuntimeError) as exc:
        reason = redact_source(str(exc))
        typer.echo(f"{png_label} export failed: {reason}", err=True)
        return mermaid_artifact, ReportArtifact(png_label, png_path.name, "failed", reason)
    typer.echo(f"{png_label} written to {png_path}")
    return mermaid_artifact, ReportArtifact(png_label, png_path.name, "saved")


def _save_report(output: Path, data: ReportData, narrative: ReportNarrative | None) -> None:
    """Write Markdown and JSON with consistent companion file outcomes."""
    json_path = output.with_suffix(".json")
    if json_path == output:
        json_path = output.with_name(f"{output.name}.json")
    artifacts = []
    with output.open("x", encoding="utf-8") as markdown:
        if data.agent == "multi" and (
            "architecture" in data.categories or any(item.name == "architecture" for item in data.specialists)
        ):
            artifacts.extend(_save_diagram(output, "architecture", data.diagrams.flowchart))
            artifacts.extend(_save_diagram(output, "sequence", data.diagrams.sequence))
        json_artifact = ReportArtifact("JSON report", json_path.name, "saved")
        payload = data.to_dict()
        payload["narrative"] = narrative.model_dump(mode="json") if narrative is not None else None
        payload["artifacts"] = [asdict(item) for item in (*artifacts, json_artifact)]
        try:
            with json_path.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except OSError as exc:
            reason = redact_source(str(exc))
            json_artifact = ReportArtifact("JSON report", json_path.name, "failed", reason)
            typer.echo(f"JSON report export failed: {reason}", err=True)
        else:
            typer.echo(f"JSON report written to {json_path}")
        markdown.write(render_report_data(data, narrative=narrative, artifacts=(*artifacts, json_artifact)))
    typer.echo(f"Report written to {output}")


def analyze(
    repo: Annotated[str, typer.Option(help="Local directory or public HTTPS GitHub URL.")],
    provider: Annotated[str, typer.Option(help="Model provider, openai or ollama.")],
    model: Annotated[str, typer.Option(help="Provider model name.")],
    branch: Annotated[str | None, typer.Option(help="Branch to check out.")] = None,
    mode: Annotated[str | None, typer.Option(help="full, architecture, security, quality, testing, or custom.")] = None,
    task: Annotated[str | None, typer.Option(help="Custom task or focus within a named mode.")] = None,
    output: Annotated[Path | None, typer.Option(help="New Markdown file outside the target. Defaults to stdout.")] = None,
    agent: Annotated[AgentVariant, typer.Option(help="Agent implementation.")] = AgentVariant.BASELINE,
) -> None:
    """Analyze a repository and generate a Markdown report with verified citations."""
    try:
        request = AnalysisRequest(
            repo=repo, branch=branch, mode=mode, task=task,
            model=ModelConfig(provider=provider, name=model),
        )
        with open_repository_run(request) as run:
            if output is not None:
                output = output.expanduser().resolve()
                repository = run.explorer.repository
                local_source = Path(repository.source) if Path(repository.source).is_absolute() else None
                if output.is_relative_to(repository.root) or (
                    local_source is not None and output.is_relative_to(local_source)
                ):
                    raise ValueError("Choose an output path outside the target repository.")
                if output.exists():
                    raise ValueError("Choose a new output file.")
            with trace_analysis(agent.value, request.mode), trace("Repository analysis", run_type="chain") as root:
                if agent is AgentVariant.MULTI:
                    result = run_multi_analysis(request, run)
                else:
                    result = run_analysis(request, run, agent_builder=_AGENT_BUILDERS[agent])
                with trace("Validate report", run_type="chain") as validation:
                    data = collect_report_data(request, result, run.explorer, agent_name=agent.value)
                    validation.end(outputs={
                        "diagram_available": data.diagrams.flowchart is not None,
                        "sequence_available": data.diagrams.sequence is not None,
                        "diagram_exclusions": data.diagrams.exclusions,
                        "status": result.status,
                    })
                narrative = None
                if agent is not AgentVariant.BASELINE:
                    with trace("Write report narrative", run_type="chain") as writing:
                        writer_metrics = MeasurePhase()
                        narrative = write_report(data, request.model, metrics=writer_metrics)
                        data = replace(data, report_writer_metrics=writer_metrics.snapshot())
                        writing.end(outputs={"narrative_available": narrative is not None})
                root.end(outputs={"status": result.status})
        if output is None:
            typer.echo(render_report_data(data, narrative=narrative), nl=False)
        else:
            _save_report(output, data, narrative)
    except (OSError, ValueError) as exc:
        typer.echo(f"Analysis failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    if result.status == "incomplete":
        typer.echo(f"Analysis incomplete: {result.reason}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(analyze)
