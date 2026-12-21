"""Run the repository analyst from the command line."""

from pathlib import Path
from typing import Annotated

import typer

from .models import ModelConfig
from .pipeline import AgentVariant, generate_report, save_report
from .report import render_report_data
from .request import AnalysisRequest


def analyze(
    repo: Annotated[str, typer.Option(help="Local directory or public HTTPS GitHub URL.")],
    provider: Annotated[str, typer.Option(help="Model provider, openai or ollama.")],
    model: Annotated[str | None, typer.Option(help="Provider model name. OpenAI defaults to gpt-6-luna.")] = None,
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
        if output is not None:
            output = output.expanduser().resolve()
        data, narrative = generate_report(request, agent=agent, output=output)
        if output is None:
            typer.echo(render_report_data(data, narrative=narrative), nl=False)
        else:
            artifacts = save_report(output, data, narrative)
            for artifact in artifacts:
                if artifact.status == "saved":
                    typer.echo(f"{artifact.label} written to {output.with_name(artifact.filename)}")
                elif artifact.status == "failed":
                    typer.echo(f"{artifact.label} export failed: {artifact.reason}", err=True)
            typer.echo(f"Report written to {output}")
    except (OSError, ValueError) as exc:
        typer.echo(f"Analysis failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    if data.status == "incomplete":
        typer.echo(f"Analysis incomplete: {data.reason}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(analyze)
