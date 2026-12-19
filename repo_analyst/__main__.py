"""Run the repository analyst from the command line."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from .analyst import build_analyst, run_analysis
from .deep_analyst import build_deep_analyst
from .models import ModelConfig
from .report import render_report
from .repository_tools import open_repository_run
from .request import AnalysisRequest


class AgentVariant(StrEnum):
    """Select the agent implementation independently of the analysis mode."""

    BASELINE = "baseline"
    DEEP = "deep"


_AGENT_BUILDERS = {
    AgentVariant.BASELINE: build_analyst,
    AgentVariant.DEEP: build_deep_analyst,
}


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
            result = run_analysis(request, run, agent_builder=_AGENT_BUILDERS[agent])
            report = render_report(request, result, run.explorer, agent_name=agent.value)
        if output is None:
            typer.echo(report, nl=False)
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(report)
            typer.echo(f"Report written to {output}")
    except (OSError, ValueError) as exc:
        typer.echo(f"Analysis failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    if result.status == "incomplete":
        typer.echo(f"Analysis incomplete: {result.reason}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(analyze)
