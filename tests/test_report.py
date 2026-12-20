import json

import pytest
import typer
from typer.testing import CliRunner

from repo_analyst import __main__ as cli
from repo_analyst.analyst import AnalysisResult
from repo_analyst.diagrams import build_flowchart
from repo_analyst.findings import AnalysisDraft, DelegationResult, Finding
from repo_analyst.report import render_report, validate_findings
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest
from repo_analyst.specialists import ArchitectureDiagram, ArchitectureDraft


def test_validate_citations_and_render_report(tmp_path):
    """Render verified redacted evidence and omit unsupported excerpts and the draft summary."""
    (tmp_path / "app.py").write_text("start()\napi_key = 'fixture-value'\nfinish()\n")
    finding = Finding(
        category="architecture", title="App starts", severity="informational", confidence="high",
        file_path="app.py", start_line=1, end_line=2,
        evidence=json.dumps("start()\r\napi_key = [REDACTED]"),
        description="This calls start.", impact="Entry point is visible.", recommendation="Document it.",
    )
    bad = finding.model_copy(update={"evidence": "start()\n...\nfinish()"})
    escape = finding.model_copy(update={"file_path": "../app.py"})
    out_of_range = finding.model_copy(update={"end_line": 99})
    request = AnalysisRequest(repo=tmp_path, mode="architecture")
    with open_repository_run(request) as run:
        accepted, rejected = validate_findings([finding, bad, escape, out_of_range], run.explorer)
        assert [item.evidence for item in accepted] == ["start()\napi_key = [REDACTED]"]
        assert sum(rejected.values()) == 3
        read = next(tool for tool in run.tools if tool.name == "read_file")
        read.invoke({"path": "app.py"})
        result = AnalysisResult(
            "completed", None, AnalysisDraft(summary=bad.evidence, findings=[finding, bad], limitations=[]),
            [{"content": "Read the app", "status": "completed"}], run.coverage(),
        )
        markdown = render_report(request, result, run.explorer)
    assert "Findings with verified citations: 1. Excluded: 1." in markdown
    assert bad.evidence not in markdown
    assert "fixture-value" not in markdown
    assert "api_key = [REDACTED]" in markdown
    assert "Source returned from 1 files." in markdown
    assert "completed — Read the app" in markdown


@pytest.mark.parametrize(
    ("agent_args", "variant", "builder"),
    [([], "baseline", cli.build_analyst), (["--agent", "deep"], "deep", cli.build_deep_analyst)],
)
def test_cli_writes_incomplete_report_outside_checkout(tmp_path, monkeypatch, agent_args, variant, builder):
    """Route both CLI variants and label partial reports saved outside the target."""
    repo = tmp_path / "repo"
    repo.mkdir()
    app = typer.Typer()
    app.command()(cli.analyze)

    def stop_early(request, run, *, agent_builder):
        """Return the partial result that a bounded agent run would produce."""
        assert agent_builder is builder
        assert request.mode == "architecture"
        return AnalysisResult("incomplete", "Model call limit.", None, [], run.coverage())

    monkeypatch.setattr(cli, "run_analysis", stop_early)
    args = ["--repo", str(repo), "--provider", "ollama", "--model", "test", "--mode", "architecture", *agent_args]
    inside = repo / "report.md"
    assert CliRunner().invoke(app, [*args, "--output", str(inside)]).exit_code == 2
    assert not inside.exists()
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, [*args, "--output", str(output)])
    assert result.exit_code == 1
    assert "Status — incomplete" in output.read_text()
    assert f"Agent — {variant}" in output.read_text()
    assert "Findings with verified citations: 0" in output.read_text()


def test_multi_cli_preserves_partial_findings_and_exports_diagram(tmp_path, monkeypatch):
    """Keep verified specialist findings and Mermaid when PNG rendering is unavailable."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("from service import run\nrun()\n")
    citation = {
        "file_path": "app.py", "start_line": 1, "end_line": 1, "evidence": "from service import run",
    }
    finding = Finding(
        **citation, category="architecture", title="Application invokes the service",
        severity="informational", confidence="high", description="The app imports the service.",
        impact="The entry point delegates to the service.", recommendation="Document this connection.",
    )
    draft = ArchitectureDraft(
        summary="The app imports the service and calls its entry point.",
        findings=[finding], limitations=[],
        diagram={
            "nodes": [{"id": "App", "label": "Application"}, {"id": "Service", "label": "Service"}],
            "edges": [{"source": "App", "target": "Service", "label": None}],
            "citations": [
                {"file_path": "app.py", "start_line": 1, "end_line": 1, "element": element}
                for element in ("App", "Service", "App --> Service")
            ],
        },
    )
    unsupported = finding.model_copy(update={"title": "Unsupported claim", "evidence": "fake()"})
    app = typer.Typer()
    app.command()(cli.analyze)

    def partial_result(request, run):
        """Return a valid architecture result next to a failed specialist and invalid synthesis."""
        read = next(tool for tool in run.tools if tool.name == "read_file")
        read.invoke({"path": "app.py", "end_line": 1})
        return AnalysisResult(
            "incomplete", "Testing specialist failed.",
            AnalysisDraft(summary="Unsupported overview.", findings=[unsupported], limitations=[]),
            [], run.coverage(),
            (DelegationResult("architecture", draft), DelegationResult("project-quality", error="Limit reached.")),
        )

    def missing_renderer(diagram):
        """Simulate an installation without the local renderer."""
        assert ("App", "Service", None) in diagram.edges
        raise RuntimeError("Graphviz is unavailable.")

    monkeypatch.setattr(cli, "run_multi_analysis", partial_result)
    monkeypatch.setattr(cli, "render_flowchart_png", missing_renderer)
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, [
        "--repo", str(repo), "--provider", "ollama", "--model", "test",
        "--agent", "multi", "--output", str(output),
    ])
    assert result.exit_code == 1
    assert "Graphviz is unavailable" in result.output
    markdown = output.read_text()
    assert "Agent — multi" in markdown
    assert "Findings with verified citations: 1. Excluded: 1." in markdown
    assert "Unsupported claim" not in markdown
    assert "project-quality — failed" in markdown
    mermaid = build_flowchart(draft.diagram).mermaid
    assert mermaid in markdown
    assert output.with_suffix(".architecture.mmd").read_text() == mermaid
    assert not output.with_suffix(".architecture.png").exists()

    unread = draft.diagram.citations[0]
    unread.start_line = unread.end_line = 2
    with open_repository_run(AnalysisRequest(repo=repo)) as run:
        markdown = render_report(AnalysisRequest(repo=repo), partial_result(None, run), run.explorer)
    assert "The cited lines need a repository read with source content" in markdown
    assert mermaid not in markdown

    unread.start_line = unread.end_line = 1
    draft.diagram.citations.pop()
    with open_repository_run(AnalysisRequest(repo=repo)) as run:
        markdown = render_report(AnalysisRequest(repo=repo), partial_result(None, run), run.explorer)
    assert "Architecture diagram is partial" in markdown
    assert "node_1[\"Application\"]" in markdown
    assert "node_2[\"Service\"]" in markdown
    assert "node_1 --> node_2" not in markdown
    assert mermaid not in markdown


def test_flowchart_escapes_labels_and_rejects_unknown_nodes():
    """Serialize punctuation as Mermaid text and validate graph connections."""
    diagram = ArchitectureDiagram(
        nodes=[{"id": "end", "label": 'Service "app" [v2] & API'}],
        edges=[],
        citations=[{"element": "end", "file_path": "app.py", "start_line": 1, "end_line": 1}],
    )
    assert 'node_1["Service #34;app#34; #91;v2#93; #38; API"]' in build_flowchart(diagram).mermaid
    invalid = {**diagram.model_dump(), "edges": [{"source": "end", "target": "unknown", "label": None}]}
    with pytest.raises(ValueError, match="unknown component"):
        build_flowchart(ArchitectureDiagram.model_validate(invalid))
