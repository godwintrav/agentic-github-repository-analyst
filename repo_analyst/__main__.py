"""Run the repository analyst from the command line."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from langsmith import trace

from .analyst import build_analyst, run_analysis
from .deep_analyst import build_deep_analyst
from .diagrams import Flowchart, SequenceDiagram, render_flowchart_png, render_sequence_png
from .models import ModelConfig
from .multi_analyst import run_multi_analysis
from .observability import trace_analysis
from .report import prepare_report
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


def _save_diagram(output: Path, diagram: Flowchart | SequenceDiagram) -> None:
    """Save companion Mermaid and PNG files without overwriting existing artifacts."""
    suffix = "sequence" if isinstance(diagram, SequenceDiagram) else "architecture"
    mermaid_path = output.with_name(f"{output.stem}.{suffix}.mmd")
    png_path = mermaid_path.with_suffix(".png")
    try:
        with mermaid_path.open("x", encoding="utf-8") as handle:
            handle.write(diagram.mermaid)
        typer.echo(f"Architecture diagram source written to {mermaid_path}")
        png = render_sequence_png(diagram) if isinstance(diagram, SequenceDiagram) else render_flowchart_png(diagram)
        with png_path.open("xb") as handle:
            handle.write(png)
        typer.echo(f"Architecture diagram written to {png_path}")
    except (OSError, RuntimeError) as exc:
        typer.echo(f"Architecture diagram export incomplete: {exc}", err=True)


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
                    report = prepare_report(request, result, run.explorer, agent_name=agent.value)
                    validation.end(outputs={
                        "diagram_available": report.diagram is not None,
                        "sequence_available": report.sequence is not None,
                        "diagram_exclusions": report.diagram_exclusions,
                        "status": result.status,
                    })
                root.end(outputs={"status": result.status})
        if output is None:
            typer.echo(report.markdown, nl=False)
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(report.markdown)
            typer.echo(f"Report written to {output}")
            if report.diagram is not None:
                _save_diagram(output, report.diagram)
                if report.sequence is not None:
                    _save_diagram(output, report.sequence)
            elif agent is AgentVariant.MULTI and (
                "architecture" in request.categories
                or any(item.specialist == "architecture" for item in result.delegations)
            ):
                typer.echo("No architecture image exported. See the report's limitations for details.", err=True)
    except (OSError, ValueError) as exc:
        typer.echo(f"Analysis failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    if result.status == "incomplete":
        typer.echo(f"Analysis incomplete: {result.reason}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(analyze)
