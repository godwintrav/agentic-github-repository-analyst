import json
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from repo_analyst import __main__ as cli
from repo_analyst import pipeline, repository
from repo_analyst.analyst import AnalysisResult
from repo_analyst.diagrams import build_flowchart
from repo_analyst.findings import AnalysisDraft, DelegationResult, Finding
from repo_analyst.report import (
    collect_report_data, render_report, render_report_data, validate_findings, verify_architecture_coverage,
)
from repo_analyst.report_writer import ReportNarrative, write_report
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest, build_github_request
from repo_analyst.specialists import ArchitectureDiagram, ArchitectureDraft, ArchitectureReviewDraft, SequenceStep


def test_architecture_audit_requires_cited_end_to_end_hops(tmp_path):
    """Require the implementation hop in both diagrams before accepting a traced workflow."""
    modules = {"ui": "controller()", "controller": "planner()", "planner": "runner()", "runner": "return result"}
    refs = {name: {"file_path": f"{name}.py", "start_line": 1, "end_line": 1} for name in modules}
    for name, text in modules.items():
        (tmp_path / f"{name}.py").write_text(text + "\n", encoding="utf-8")
    hops = [("ui", "controller"), ("controller", "planner"), ("planner", "runner")]
    draft = ArchitectureReviewDraft(
        summary="An ordered workflow.", findings=[], limitations=[],
        diagram={
            "nodes": [{"id": name, "label": name, "source_reference": refs[name]} for name in modules],
            "edges": [
                {"source": start, "target": end, "label": None, "source_reference": refs[start]}
                for start, end in hops[:-1]
            ],
            "sequence": [
                {**refs[start], "source": start, "target": end, "label": f"Call {end}", "is_return": False}
                for start, end in hops
            ],
        },
        coverage={
            topic: {
                "status": "not_applicable" if topic == "boundaries" else "observed",
                "detail": "Reviewed this scope in the fixture.", "references": list(refs.values()),
            }
            for topic in ("entry_points", "components", "execution_path", "boundaries")
        },
    )
    with open_repository_run(AnalysisRequest(repo=tmp_path)) as run:
        read = next(tool for tool in run.tools if tool.name == "read_file")
        for name in modules:
            read.invoke({"path": f"{name}.py"})
        _, gaps = verify_architecture_coverage(draft, run.coverage(), run.explorer)
        assert "Diagrams — cite the overview connection planner → runner." in gaps

        patched = draft.diagram.model_dump()
        patched["edges"].append({
            "source": "planner", "target": "runner", "label": None, "source_reference": refs["planner"],
        })
        fixed = draft.model_copy(update={"diagram": ArchitectureDiagram.model_validate(patched)})
        coverage, gaps = verify_architecture_coverage(fixed, run.coverage(), run.explorer)
        assert not gaps
        assert [item.status for item in coverage] == ["covered", "covered", "covered", "not_applicable"]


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


def test_report_data_merges_equivalent_claims_and_preserves_contributors(git_repo):
    """Render after checkout cleanup while retaining provenance and distinct claims."""
    request = AnalysisRequest(repo=git_repo, branch="feature", mode="architecture")
    finding = Finding(
        category="architecture", title="Module message", severity="informational", confidence="high",
        file_path="source.py", start_line=1, end_line=1, evidence="message = 'feature'",
        description="The module defines a message.", impact="The module owns the value.",
        recommendation="Document the value.",
    )
    duplicate = finding.model_copy(update={
        "title": "Message definition", "description": " the module defines   a message. ",
        "evidence": json.dumps(finding.evidence),
    })
    distinct = finding.model_copy(update={
        "title": "Fixed readiness value", "description": "The message is a fixed literal.",
    })
    unsupported = finding.model_copy(update={"evidence": "message = 'unsupported'"})
    with open_repository_run(request) as run:
        checkout = run.explorer.repository.root
        result = AnalysisResult(
            "incomplete", "Project quality hit its limit.",
            AnalysisDraft(summary="A module-level message.", findings=[finding], limitations=[]),
            [{"content": "Trace the entry module", "status": "completed"}], run.coverage(),
            (
                DelegationResult("architecture", AnalysisDraft(
                    summary="", findings=[duplicate, distinct, unsupported], limitations=["Only one file was reviewed."],
                )),
                DelegationResult("project-quality", error="Tool limit reached."),
            ),
        )
        data = collect_report_data(request, result, run.explorer, agent_name="multi")
    assert not checkout.exists()
    payload = json.loads(json.dumps(data.to_dict()))
    assert payload["branch"] == "feature" and payload["commit"]
    assert payload["status"] == "incomplete"
    assert payload["categories"] == ["architecture"]
    assert [item["id"] for item in payload["findings"]] == ["F001", "F002"]
    assert payload["findings"][0]["contributors"] == ["architecture", "coordinator"]
    assert payload["findings"][1]["contributors"] == ["architecture"]
    assert payload["rejected"] == {"Excerpt did not match the cited source": 1}
    assert payload["specialists"][1]["status"] == "failed"
    assert "unsupported" not in json.dumps(payload)
    markdown = render_report_data(data)
    assert "Findings with verified citations: 2. Excluded: 1." in markdown
    assert "Fixed readiness value" in markdown


def test_report_writer_uses_verified_context_and_falls_back(tmp_path):
    """Write a readable overview from verified data and reject unsupported references."""
    (tmp_path / "app.py").write_text("start()\n", encoding="utf-8")
    request = AnalysisRequest(repo=tmp_path, mode="architecture")
    finding = Finding(
        category="architecture", title="Application entry point", severity="informational", confidence="high",
        file_path="app.py", start_line=1, end_line=1, evidence="start()",
        description="The module calls start.", impact="This starts the app.", recommendation="Document startup.",
    )
    invalid = finding.model_copy(update={"evidence": "invented_call()"})
    with open_repository_run(request) as run:
        result = AnalysisResult(
            "completed", None, AnalysisDraft(summary="Unverified draft", findings=[finding, invalid], limitations=[]),
            [], run.coverage(),
        )
        data = collect_report_data(request, result, run.explorer, agent_name="deep")

    model = Mock()
    invoke = model.with_structured_output.return_value.invoke
    invoke.return_value = ReportNarrative(
        overview=["The application starts from app.py."],
        sections=[{
            "heading": "How the application starts",
            "paragraphs": ["The entry module calls start()."],
            "finding_ids": ["F001"], "diagram_ids": [],
        }],
    )
    narrative = write_report(data, None, model=model)
    assert narrative is not None
    model.with_structured_output.assert_called_once_with(ReportNarrative, method="json_schema")
    messages = invoke.call_args.args[0]
    assert "never seen this code" in messages[0].content
    assert "Allowed finding_ids: F001." in messages[0].content
    assert "Set diagram_ids to [] in every section." in messages[0].content
    payload = json.loads(messages[1].content)
    assert "summary" not in payload
    assert "invented_call" not in messages[1].content
    assert payload["findings"][0]["id"] == "F001"
    markdown = render_report_data(data, narrative=narrative)
    assert "## Overview" in markdown and "## How the application starts" in markdown
    assert "[F001](#finding-f001)" in markdown and '<a id="finding-f001"></a>' in markdown

    invoke.return_value.sections[0].finding_ids = ["F999"]
    assert write_report(data, None, model=model) is None
    invoke.return_value.sections[0].finding_ids = ["F001"]
    invoke.return_value.sections[0].diagram_ids = ["architecture"]
    assert write_report(data, None, model=model) is None
    invoke.side_effect = TimeoutError
    assert write_report(data, None, model=model) is None
    assert "Findings with verified citations: 1." in render_report_data(data)


def test_shared_pipeline_renders_github_report_after_checkout_cleanup(git_repo, tmp_path, monkeypatch):
    """Verify the default multi-agent route, checkout lifetime, and caller-independent export."""
    actual_git = repository._git
    clone_requests = []

    def clone_fixture(*args, cwd):
        """Cover the public URL path with a local fixture checkout and no network request."""
        if "clone" not in args:
            return actual_git(*args, cwd=cwd)
        clone_requests.append(args[-2])
        return actual_git("clone", "--branch=feature", "--", git_repo.as_uri(), args[-1], cwd=cwd)

    monkeypatch.setattr(repository, "_git", clone_fixture)
    request = build_github_request("https://github.com/example/fixture", branch="feature", mode="architecture")
    assert clone_requests == []
    checkouts = []

    def analyze_fixture(request, run, *, approved_steps=None, on_plan_update=None):
        """Supply a cited finding while the checked-out fixture is available."""
        checkouts.append(run.explorer.repository.root)
        read = next(tool for tool in run.tools if tool.name == "read_file")
        read.invoke({"path": "source.py"})
        finding = Finding(
            category="architecture", title="Feature message", severity="informational", confidence="high",
            file_path="source.py", start_line=1, end_line=1, evidence="message = 'feature'",
            description="The module sets the message.", impact="The value is fixed.",
            recommendation="Document the fixture value.",
        )
        return AnalysisResult(
            "completed", None, AnalysisDraft(summary="A feature fixture.", findings=[finding], limitations=[]),
            [], run.coverage(),
        )

    analyze_multi = Mock(side_effect=analyze_fixture)
    monkeypatch.setattr(pipeline, "run_multi_analysis", analyze_multi)
    writer = Mock(return_value=ReportNarrative(
        overview=["The fixture defines a feature message."],
        sections=[{
            "heading": "Module", "paragraphs": ["The module sets the fixture value."],
            "finding_ids": ["F001"], "diagram_ids": [],
        }],
    ))
    monkeypatch.setattr(pipeline, "write_report", writer)

    data, narrative = pipeline.generate_report(request)
    analyze_multi.assert_called_once()
    writer.assert_called_once()
    assert clone_requests == ["https://github.com/example/fixture.git"]
    assert not checkouts[0].exists()
    assert data.agent == "multi" and data.branch == "feature" and data.commit
    assert [item.finding.evidence for item in data.findings] == ["message = 'feature'"]

    output = tmp_path / "shared-report.md"
    artifacts = pipeline.save_report(output, data, narrative)
    assert artifacts[-1].status == "saved" and artifacts[-1].filename == "shared-report.json"
    markdown = output.read_text(encoding="utf-8")
    assert "The fixture defines a feature message." in markdown
    assert "message = 'feature'" in markdown


@pytest.mark.parametrize("writer_outcome", ["success", "invalid_reference", "provider_error", "empty"])
def test_deep_cli_keeps_markdown_and_json_in_sync(tmp_path, monkeypatch, writer_outcome):
    """Exercise the real writer and saved reports for completed, partial, and empty investigations."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text('def readiness():\n    return "ready"\n', encoding="utf-8")
    finding = Finding(
        category="architecture", title="Ready response", severity="informational", confidence="high",
        file_path="app.py", start_line=2, end_line=2, evidence='return "ready"',
        description="The source returns the ready string.", impact="The response is fixed.",
        recommendation="Document the response.",
    )
    rejected = finding.model_copy(update={"title": "Unsupported response", "evidence": 'return "unsupported"'})
    status = "incomplete" if writer_outcome == "provider_error" else "completed"
    empty = writer_outcome == "empty"

    def run_scripted(request, run, *, agent_builder, on_plan_update=None):
        """Supply a repository read and a controlled draft to the actual report pipeline."""
        assert agent_builder is pipeline.build_deep_analyst
        read = next(tool for tool in run.tools if tool.name == "read_file")
        read.invoke({"path": "app.py"})
        return AnalysisResult(
            status, "Stopped after one successful read." if status == "incomplete" else None,
            AnalysisDraft(summary="Reviewed the fixture.", findings=[] if empty else [finding, rejected],
                          limitations=["Static inspection only."]),
            [{"content": "Read the response", "status": "completed"}], run.coverage(),
        )

    model = Mock()
    invoke = model.with_structured_output.return_value.invoke
    invoke.return_value = ReportNarrative(
        overview=["The fixture returns a fixed readiness response."],
        sections=[{
            "heading": "Readiness response", "paragraphs": ["The source in app.py returns ready."],
            "finding_ids": ["F999" if writer_outcome == "invalid_reference" else "F001"], "diagram_ids": [],
        }],
    )
    if writer_outcome == "provider_error":
        invoke.side_effect = TimeoutError
    create_writer = Mock(return_value=model)
    monkeypatch.setattr(pipeline, "run_analysis", run_scripted)
    monkeypatch.setattr("repo_analyst.report_writer.create_chat_model", create_writer)

    app = typer.Typer()
    app.command()(cli.analyze)
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, [
        "--repo", str(repo), "--agent", "deep", "--mode", "architecture",
        "--provider", "openai", "--model", "fixture", "--output", str(output),
    ])
    assert result.exit_code == int(status == "incomplete"), result.output
    assert invoke.call_count == create_writer.call_count == int(not empty)
    markdown = output.read_text(encoding="utf-8")
    payload = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["status"] == status and f"Status — {status}" in markdown
    assert payload["mode"] == "architecture" and "Mode — architecture" in markdown
    assert payload["coverage"]["files"]["app.py"]["lines_by_tool"] == {"read_file": [1, 2]}
    assert "Source returned from 1 files." in markdown
    assert "Static inspection only." in payload["limitations"] and "Static inspection only." in markdown
    assert (payload["narrative"] is not None) == (writer_outcome == "success") == ("## Overview" in markdown)
    assert "F999" not in markdown and "Unsupported response" not in markdown
    if empty:
        assert payload["findings"] == [] and payload["rejected"] == {}
        assert "Findings with verified citations: 0. Excluded: 0." in markdown
    else:
        assert [item["finding"]["title"] for item in payload["findings"]] == ["Ready response"]
        assert payload["rejected"] == {"Excerpt did not match the cited source": 1}
        assert "Findings with verified citations: 1. Excluded: 1." in markdown
        assert 'return "ready"' in markdown


@pytest.mark.parametrize(
    ("agent_args", "variant", "builder"),
    [([], "baseline", pipeline.build_analyst), (["--agent", "deep"], "deep", pipeline.build_deep_analyst)],
)
def test_cli_writes_incomplete_report_outside_checkout(tmp_path, monkeypatch, agent_args, variant, builder):
    """Route both CLI variants and label partial reports saved outside the target."""
    repo = tmp_path / "repo"
    repo.mkdir()
    app = typer.Typer()
    app.command()(cli.analyze)

    def stop_early(request, run, *, agent_builder, on_plan_update=None):
        """Return the partial result that a bounded agent run would produce."""
        assert agent_builder is builder
        assert request.mode == "architecture"
        return AnalysisResult("incomplete", "Model call limit.", None, [], run.coverage())

    run_analysis = Mock(side_effect=stop_early)
    monkeypatch.setattr(pipeline, "run_analysis", run_analysis)
    writer = Mock(return_value=None)
    monkeypatch.setattr(pipeline, "write_report", writer)
    args = ["--repo", str(repo), "--provider", "ollama", "--model", "test", "--mode", "architecture", *agent_args]
    inside = repo / "report.md"
    assert CliRunner().invoke(app, [*args, "--output", str(inside)]).exit_code == 2
    assert not inside.exists()
    existing_output = tmp_path / "previous.md"
    existing_output.write_text("Previous report", encoding="utf-8")
    assert CliRunner().invoke(app, [*args, "--output", str(existing_output)]).exit_code == 2
    assert existing_output.read_text(encoding="utf-8") == "Previous report"
    run_analysis.assert_not_called()
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, [*args, "--output", str(output)])
    assert result.exit_code == 1
    assert "Status — incomplete" in output.read_text()
    assert f"Agent — {variant}" in output.read_text()
    assert writer.call_count == int(variant == "deep")
    assert "Findings with verified citations: 0" in output.read_text()
    payload = json.loads(output.with_suffix(".json").read_text())
    assert payload["status"] == "incomplete"
    assert payload["findings"] == []
    assert payload["agent"] == variant
    if variant == "baseline":
        existing = tmp_path / "existing.json"
        existing.write_text('{"previous":true}')
        retained = CliRunner().invoke(app, [*args, "--output", str(existing.with_suffix(".md"))])
        assert retained.exit_code == 1
        assert existing.read_text() == '{"previous":true}'
        assert "existing.json (failed)" in existing.with_suffix(".md").read_text()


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
    reference = {"file_path": "app.py", "start_line": 1, "end_line": 1}
    draft = ArchitectureDraft(
        summary="The app imports the service and calls its entry point.",
        findings=[finding], limitations=[],
        diagram={
            "nodes": [
                {"id": "App", "label": "Application", "source_reference": reference},
                {"id": "Service", "label": "Service", "source_reference": reference},
            ],
            "edges": [{"source": "App", "target": "Service", "label": None, "source_reference": reference}],
            "sequence": [],
        },
    )
    unsupported = finding.model_copy(update={"title": "Unsupported claim", "evidence": "fake()"})
    app = typer.Typer()
    app.command()(cli.analyze)

    def partial_result(request, run, *, approved_steps=None, on_plan_update=None):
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

    monkeypatch.setattr(pipeline, "run_multi_analysis", partial_result)
    writer = Mock(return_value=None)
    monkeypatch.setattr(pipeline, "write_report", writer)
    monkeypatch.setattr(pipeline, "render_flowchart_png", missing_renderer)
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, [
        "--repo", str(repo), "--provider", "ollama", "--model", "test",
        "--agent", "multi", "--output", str(output),
    ])
    assert result.exit_code == 1
    assert writer.call_count == 1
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
    assert "![Architecture diagram]" not in markdown
    assert "<summary>Mermaid diagram</summary>" not in markdown
    payload = json.loads(output.with_suffix(".json").read_text())
    artifacts = {item["filename"]: item for item in payload["artifacts"]}
    assert payload["status"] == "incomplete" and payload["narrative"] is None
    assert artifacts["report.architecture.mmd"]["status"] == "saved"
    assert artifacts["report.architecture.png"]["status"] == "failed"
    assert artifacts["report.sequence.mmd"]["status"] == "unavailable"
    assert "report.architecture.png (failed)" in markdown
    assert "report.sequence.mmd (unavailable)" in markdown

    unread = draft.diagram.nodes[0].source_reference
    unread.start_line = unread.end_line = 2
    with open_repository_run(AnalysisRequest(repo=repo)) as run:
        markdown = render_report(AnalysisRequest(repo=repo), partial_result(None, run), run.explorer)
    assert "The cited lines need a repository read with source content" in markdown
    assert mermaid not in markdown

    unread.start_line = unread.end_line = 1
    unread_edge = draft.diagram.edges[0].source_reference
    unread_edge.start_line = unread_edge.end_line = 2
    draft.diagram.sequence = [SequenceStep(
        source="App", target="Service", label="Import the service", is_return=False,
        file_path="app.py", start_line=1, end_line=1,
    )]
    with open_repository_run(AnalysisRequest(repo=repo)) as run:
        data = collect_report_data(AnalysisRequest(repo=repo), partial_result(None, run), run.explorer)
        markdown = render_report_data(data)
    assert "no connections had usable source citations" in markdown
    assert data.diagrams.flowchart is None
    assert data.diagrams.sequence is not None
    assert "sequenceDiagram" in markdown
    assert "node_1 --> node_2" not in markdown
    assert mermaid not in markdown


def test_flowchart_escapes_labels_and_rejects_unknown_nodes():
    """Serialize punctuation as Mermaid text and validate graph connections."""
    reference = {"file_path": "app.py", "start_line": 1, "end_line": 1}
    diagram = ArchitectureDiagram(
        nodes=[{"id": "end", "label": 'Service "app" [v2] & API', "source_reference": reference}],
        edges=[], sequence=[],
    )
    assert 'node_1["Service #34;app#34; #91;v2#93; #38; API"]' in build_flowchart(diagram).mermaid
    invalid = {
        **diagram.model_dump(),
        "edges": [{"source": "end", "target": "unknown", "label": None, "source_reference": reference}],
    }
    with pytest.raises(ValueError, match="unknown component"):
        build_flowchart(ArchitectureDiagram.model_validate(invalid))
