import json

import pytest
import typer
from typer.testing import CliRunner

from repo_analyst import __main__ as cli
from repo_analyst.analyst import AnalysisResult
from repo_analyst.findings import AnalysisDraft, Finding
from repo_analyst.report import render_report, validate_findings
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest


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
