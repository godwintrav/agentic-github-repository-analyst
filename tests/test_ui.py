import asyncio
import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

from fastapi.testclient import TestClient
import gradio as gr
import httpx
from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from openai import AuthenticationError
import pytest

from repo_analyst import approval, pipeline, repository
from repo_analyst.diagrams import Flowchart, SequenceDiagram
from repo_analyst.findings import Finding
from repo_analyst.models import ModelConfig
from repo_analyst.pipeline import ReportProgress
from repo_analyst.report import ReportData, VerifiedDiagrams, VerifiedFinding
from repo_analyst.report_writer import ReportNarrative
from repo_analyst.ui import build_ui


class ScriptedModel(FakeMessagesListChatModel):
    """Provide scripted messages through installed LangChain and Deep Agents tools."""

    def bind_tools(self, tools, **kwargs):
        """Accept tool bindings without creating a provider client."""
        return self


def _planner(*steps):
    """Script a fresh approval interrupt for each plan revision."""
    responses = []
    for index, step in enumerate(steps):
        responses.extend([
            _tool_call("write_todos", f"todos-{index}", {"todos": [{"content": step, "status": "pending"}]}),
            _tool_call("submit_analysis_plan", f"submit-{index}", {"steps": [step]}),
        ])
    return ScriptedModel(responses=responses)


def _tool_call(name, call_id, arguments):
    """Send a scripted model tool call through the real agent runtime."""
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": arguments}])


class Page:
    """Drive Gradio's event processor with the state and identifier of one page load."""

    def __init__(self, app, session, *, headers=None):
        """Create an independent Gradio session for the test page."""
        self.app = app
        self.state = app.state_holder[session]
        self.request = gr.Request(session_hash=session, headers=headers or {})

    async def event(self, name, *inputs):
        """Collect output frames from a wired event, including generator updates."""
        fn = next(fn for fn in self.app.fns.values() if fn.api_name == name)
        args = iter(inputs)
        data = [None if component.stateful else next(args) for component in fn.inputs]
        frames = []
        iterator = None
        while True:
            result = await self.app.process_api(
                fn, data, state=self.state, request=self.request, iterator=iterator,
            )
            if result["is_generating"] or iterator is None:
                frames.append({
                    component.elem_id: value for component, value in zip(fn.outputs, result["data"], strict=True)
                    if getattr(component, "elem_id", None)
                })
            if not result["is_generating"]:
                return frames
            iterator = result["iterator"]


@pytest.fixture
def github_clone(monkeypatch, git_repo):
    """Redirect clone requests to a local Git repository while keeping checkout cleanup real."""
    git = repository._git

    def clone_fixture(*args, cwd):
        """Clone the fixture's selected branch into the application's temporary directory."""
        branch = next((arg for arg in args if arg.startswith("--branch=")), "--branch=main")
        return git("clone", branch, "--", git_repo.as_uri(), args[-1], cwd=cwd)

    clone = Mock(side_effect=clone_fixture)

    def route_git(*args, cwd):
        """Record clone calls and perform regular Git metadata checks."""
        return clone(*args, cwd=cwd) if "clone" in args else git(*args, cwd=cwd)

    monkeypatch.setattr(repository, "_git", route_git)
    return clone


def _fixture_report(request, plan, complete):
    """Return verified fixture data with a narrative on the completed path."""
    finding = Finding(
        category="architecture", title="Entry point", severity="informational", confidence="high",
        file_path="app.py", start_line=2, end_line=2, evidence="return readiness()",
        description="The entry point calls readiness.", impact="The service owns the response.",
        recommendation="Document the entry point.",
    )
    chart = Flowchart('flowchart LR\n    App["Entry point"]\n', "LR", {"App": "Entry point"}, [])
    sequence = SequenceDiagram(
        "sequenceDiagram\n    App->>Service: Request readiness\n",
        {"App": "App", "Service": "Service"}, [("App", "Service", "Request readiness", False)],
    )
    data = ReportData(
        name="fixture", source=str(request.repo), snapshot="checkout", branch="main", commit="123abc",
        mode=request.mode, task=request.task, categories=request.categories, agent="multi",
        status="completed" if complete else "incomplete",
        reason=None if complete else "A plan step remains.", summary="The fixture exposes a readiness check.",
        findings=(VerifiedFinding("F001", finding, ("architecture",)),), rejected={}, specialists=(), plan=plan,
        coverage={"file_count": 1, "files": {"app.py": {"full_read": True, "lines_by_tool": {"read_file": [2]}}}},
        limitations=("Static source inspection only.",),
        diagrams=VerifiedDiagrams(flowchart=chart, sequence=sequence if complete else None),
    )
    narrative = ReportNarrative(
        overview=["The writer explains the readiness workflow."],
        sections=[{
            "heading": "How it starts", "paragraphs": ["The application delegates to readiness."],
            "finding_ids": ["F001"], "diagram_ids": ["architecture", "sequence"],
        }],
    ) if complete else None
    return data, narrative


@pytest.mark.parametrize("complete", [True, False], ids=["completed", "partial"])
def test_gradio_review_events_and_reports_are_session_scoped(monkeypatch, tmp_path, complete):
    """Exercise review, progress, and report viewing and downloads across page sessions."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "downloads"))
    create_planner = Mock(side_effect=[
        _planner("Trace the entry point", "Read configuration"), _planner("Review testing"),
        _planner("Trace a different component"),
    ])
    monkeypatch.setattr("repo_analyst.planning.create_chat_model", create_planner)

    def analyze_fixture(request, *, approved_steps, on_progress):
        """Report phase and status changes through the same callback the live runner uses."""
        in_progress = tuple({"content": step, "status": "in_progress"} for step in approved_steps)
        done = tuple({"content": step, "status": "completed" if complete else "in_progress"} for step in approved_steps)
        on_progress(ReportProgress("analysis", in_progress))
        on_progress(ReportProgress("report_writing", done))
        return _fixture_report(request, done, complete)

    generate_report = Mock(side_effect=analyze_fixture)
    monkeypatch.setattr(approval, "generate_report", generate_report)
    app = build_ui(ModelConfig(provider="openai", name="fixture"))

    async def scenario():
        """Keep each review tied to its page, scope, and exact revision."""
        first = Page(app, "first-tab")
        second = Page(app, "second-tab")
        architecture = ("https://github.com/example/first", "", "architecture", "")
        testing = ("https://github.com/example/second", "", "testing", "")
        invalid, = await first.event("propose_plan", architecture[0], "", "custom", "")
        assert "requires a nonblank task" in invalid["input-error"]
        create_planner.assert_not_called()

        proposal = await first.event("propose_plan", *architecture)
        assert proposal[0]["run-status"] == "Planning analysis…"
        assert proposal[-1]["run-status"] == "Awaiting approval"
        assert "Trace the entry point" in proposal[-1]["investigation-plan"]
        first_revision = proposal[-1]["plan-revision"]
        second_proposal = (await second.event("propose_plan", *testing))[-1]
        second_revision = second_proposal["plan-revision"]
        assert second_proposal["report-downloads"]["visible"] is False
        stale, = await first.event("approve_plan", second_revision, *architecture)
        assert "out of date" in stale["review-error"]

        changed = await first.event("revise_plan", first_revision, *architecture, "Include configuration.")
        assert changed[-1]["run-status"] == "Awaiting approval"
        assert "Read configuration" in changed[-1]["investigation-plan"]
        revised_key = changed[-1]["plan-revision"]
        assert revised_key != first_revision
        generate_report.assert_not_called()

        await second.event("close_session")
        refreshed = Page(app, "refreshed-tab")
        stale, = await refreshed.event("approve_plan", second_revision, *testing)
        assert "out of date" in stale["review-error"]

        await first.event("change_scope")
        updated_form = (*architecture[:3], "Review a different component.")
        replacement = await first.event("propose_plan", *updated_form)
        stale, = await first.event("approve_plan", revised_key, *updated_form)
        assert "out of date" in stale["review-error"]
        generate_report.assert_not_called()

        final_revision = replacement[-1]["plan-revision"]
        frames = await first.event("approve_plan", final_revision, *updated_form)
        assert [frame["run-status"] for frame in frames] == [
            "Analyzing repository…", "Writing report…",
            "Analysis completed." if complete else "Analysis incomplete. A plan step remains.",
        ]
        assert "In progress" in frames[0]["investigation-plan"]
        assert frames[0]["analysis-report"]["visible"] is False
        assert frames[0]["report-downloads"]["visible"] is False
        viewer = frames[-1]["analysis-report"]
        assert viewer["visible"] is True
        markdown = viewer["value"]
        assert "# Repository analysis" in markdown and "Commit — 123abc" in markdown
        assert "### Entry point" in markdown and "return readiness()" in markdown
        assert "## Source coverage" in markdown and "Static source inspection only." in markdown
        assert '```mermaid\nflowchart LR\n    App["Entry point"]\n```' in markdown
        assert ("```mermaid\nsequenceDiagram\n    App->>Service: Request readiness\n```" in markdown) == complete
        assert ("## Overview" if complete else "## Analyst summary") in markdown
        downloads = frames[-1]["report-downloads"]
        assert downloads["visible"] is True
        files = {item["orig_name"]: item["url"] for item in downloads["value"]}
        assert set(files) == {"report.md", "report.json", "report.architecture.mmd"} | (
            {"report.sequence.mmd"} if complete else set()
        )
        with TestClient(app.app) as client:
            exported = {name: client.get(url) for name, url in files.items()}
        assert all(response.status_code == 200 for response in exported.values())
        assert exported["report.md"].text.split("\n\n## Report files\n", 1)[0] == markdown
        payload = exported["report.json"].json()
        assert (payload["source"], payload["branch"], payload["commit"], payload["mode"], payload["task"]) == (
            f"{updated_form[0]}.git", "main", "123abc", "architecture", updated_form[3],
        )
        assert payload["status"] == ("completed" if complete else "incomplete")
        assert payload["findings"][0]["finding"]["evidence"] == "return readiness()"
        assert payload["coverage"]["file_count"] == 1
        assert payload["limitations"] == ["Static source inspection only."]
        assert (payload["narrative"] is not None) == complete
        for name, key in [("architecture", "flowchart"), ("sequence", "sequence")]:
            filename = f"report.{name}.mmd"
            if filename in exported:
                source = exported[filename].text
                assert source == payload["diagrams"][key]["mermaid"]
                assert f"```mermaid\n{source.rstrip()}\n```" in markdown
            else:
                assert payload["diagrams"][key] is None
        stale, = await first.event("approve_plan", final_revision, *updated_form)
        assert "out of date" in stale["review-error"]
        generate_report.assert_called_once()
        assert generate_report.call_args.args[0].task == updated_form[3]
        assert generate_report.call_args.kwargs["approved_steps"] == ("Trace a different component",)
        reset, = await first.event("change_scope")
        assert reset["analysis-report"]["visible"] is False and reset["analysis-report"]["value"] == ""
        assert reset["report-downloads"]["visible"] is False and reset["report-downloads"]["value"] is None
        assert not any(Path(item["path"]).exists() for item in downloads["value"])

    asyncio.run(scenario())


@pytest.mark.parametrize(("mode", "specialist"), [("architecture", "architecture"), ("custom", "project-quality")])
def test_gradio_runs_reviewed_scope_through_multi_agent_pipeline(monkeypatch, tmp_path, github_clone, mode, specialist):
    """Run a reviewed named or custom scope through real delegation, checkout, and export."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "downloads"))
    step = "Review the feature branch message"
    focus = "Explain what the checks cover for the feature message." if mode == "custom" else ""
    form = ("https://github.com/example/fixture", "feature", mode, focus)
    monkeypatch.setattr("repo_analyst.planning.create_chat_model", Mock(return_value=_planner(step)))
    reference = {"file_path": "source.py", "start_line": 1, "end_line": 1}
    finding = {
        **reference, "category": "architecture" if mode == "architecture" else "testing",
        "title": "Feature branch message", "severity": "informational", "confidence": "high",
        "evidence": "message = 'feature'", "description": "The source defines a module-level message.",
        "impact": "The message is set at import time.", "recommendation": "Document the expected message.",
    }
    draft = {"summary": "Reviewed the feature message.", "findings": [finding], "limitations": ["Static review."]}
    child = draft
    if mode == "architecture":
        child = {**draft, "diagram": None, "coverage": {
            topic: {
                "status": "observed" if topic == "components" else "not_applicable",
                "detail": "The module contains only a literal assignment.",
                "references": [reference],
            }
            for topic in ("entry_points", "components", "execution_path", "boundaries")
        }}
    model = ScriptedModel(responses=[
        _tool_call("task", "delegate", {"subagent_type": specialist, "description": step}),
        _tool_call("read_repository_file", "read", {"path": "source.py"}),
        AIMessage(content=json.dumps(child)),
        _tool_call("update_approved_plan", "done", {"statuses": ["completed"]}),
        AIMessage(content=json.dumps(draft)),
    ], profile={"structured_output": True})
    monkeypatch.setattr("repo_analyst.analyst.create_chat_model", Mock(return_value=model))
    writer = Mock()
    writer.with_structured_output.return_value.invoke.return_value = ReportNarrative(
        overview=["The feature branch defines a module-level message."],
        sections=[{
            "heading": "Feature behavior", "paragraphs": ["The message is set when the module loads."],
            "finding_ids": ["F001"], "diagram_ids": [],
        }],
    )
    monkeypatch.setattr("repo_analyst.report_writer.create_chat_model", Mock(return_value=writer))
    runner = Mock(wraps=pipeline.run_multi_analysis)
    monkeypatch.setattr(pipeline, "run_multi_analysis", runner)
    app = build_ui(ModelConfig(provider="openai", name="fixture"))

    async def scenario():
        """Approve the displayed scope and reopen the report generated by the multi-agent runner."""
        page = Page(app, "reviewed-scope")
        proposal = (await page.event("propose_plan", *form))[-1]
        assert proposal["run-status"] == "Awaiting approval"
        assert f"**Mode** {mode}" in proposal["investigation-plan"]
        assert "**Branch** feature" in proposal["investigation-plan"]
        assert f"{step} — Pending" in proposal["investigation-plan"]
        if focus:
            assert focus in proposal["investigation-plan"]
        github_clone.assert_not_called()
        runner.assert_not_called()

        frames = await page.event("approve_plan", proposal["plan-revision"], *form)
        assert frames[0]["run-status"] == "Analyzing repository…"
        assert any(frame["run-status"] == "Writing report…" for frame in frames)
        final = frames[-1]
        assert final["run-status"] == "Analysis completed."
        assert f"{step} — Completed" in final["investigation-plan"]
        runner.assert_called_once()
        assert runner.call_args.args[0].mode == mode
        assert runner.call_args.kwargs["approved_steps"] == (step,)
        github_clone.assert_called_once()
        assert not Path(github_clone.call_args.args[-1]).parent.exists()
        markdown = final["analysis-report"]["value"]
        assert "Feature behavior" in markdown and "message = 'feature'" in markdown
        files = {item["orig_name"]: item["url"] for item in final["report-downloads"]["value"]}
        with TestClient(app.app) as client:
            assert client.get(files["report.md"]).text.startswith(markdown)
            report = client.get(files["report.json"]).json()
        assert report["status"] == "completed" and report["branch"] == "feature"
        assert [item["name"] for item in report["specialists"]] == [specialist]
        assert report["findings"][0]["finding"]["evidence"] == "message = 'feature'"

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["clone", "provider", "tool_limit"])
def test_gradio_analysis_failures_and_partial_results(monkeypatch, tmp_path, github_clone, failure):
    """Surface recovery actions while releasing the checkout and preserving any partial coverage."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "downloads"))
    monkeypatch.setattr("repo_analyst.planning.create_chat_model", Mock(return_value=_planner("Read the message")))
    if failure == "clone":
        github_clone.side_effect = None
        github_clone.return_value = CompletedProcess([], 128, "", "private clone diagnostics")
    if failure == "provider":
        response = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        error = AuthenticationError("private provider diagnostics", response=response, body=None)
        monkeypatch.setattr("repo_analyst.analyst.create_chat_model", Mock(side_effect=error))
    if failure == "tool_limit":
        model = ScriptedModel(responses=[
            _tool_call("read_repository_file", "read", {"path": "source.py"}),
            _tool_call("read_repository_file", "repeat", {"path": "source.py"}),
        ], profile={"structured_output": True})
        monkeypatch.setattr("repo_analyst.analyst.create_chat_model", Mock(return_value=model))
        run_multi = pipeline.run_multi_analysis

        def run_with_low_limit(request, run, **kwargs):
            """Exercise the real tool-call limit after one successful source read."""
            return run_multi(request, run, tool_call_limit=1, **kwargs)

        monkeypatch.setattr(pipeline, "run_multi_analysis", run_with_low_limit)
    app = build_ui(ModelConfig(provider="openai", name="fixture"))

    async def scenario():
        """Approve once and inspect the status, report, and checkout after the run stops."""
        page = Page(app, "failed-analysis")
        form = ("https://github.com/example/fixture", "", "custom", "Read source.py.")
        pending = (await page.event("propose_plan", *form))[-1]
        final = (await page.event("approve_plan", pending["plan-revision"], *form))[-1]
        github_clone.assert_called_once()
        assert not Path(github_clone.call_args.args[-1]).parent.exists()
        if failure == "tool_limit":
            assert "repository tool-call budget was exhausted" in final["run-status"]
            assert final["analysis-report"]["visible"] is True
            assert "source.py" in final["analysis-report"]["value"]
            assert final["report-downloads"]["visible"] is True
        else:
            assert final["run-status"] == "Analysis failed."
            action = "Check the URL, public access, branch name" if failure == "clone" else "Check your API key"
            assert action in final["review-error"]
            assert "private" not in final["review-error"]
            assert final["analysis-report"]["visible"] is False
            assert final["report-downloads"]["visible"] is False

    asyncio.run(scenario())


def test_gradio_cancels_and_expires_sessions_without_removing_other_downloads(monkeypatch, tmp_path):
    """Release canceled and expired reviews and delete only the expired report's files."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "downloads"))

    def plan_fixture(config, *, model=None):
        """Return a fresh scripted planner for every proposed plan."""
        return _planner("Read source")

    monkeypatch.setattr("repo_analyst.planning.create_chat_model", plan_fixture)

    def analyze_fixture(request, *, approved_steps, on_progress):
        """Return matching Mermaid files for two independent approved investigations."""
        plan = tuple({"content": step, "status": "completed"} for step in approved_steps)
        return _fixture_report(request, plan, True)

    generate_report = Mock(side_effect=analyze_fixture)
    monkeypatch.setattr(approval, "generate_report", generate_report)
    workflow = approval.AnalysisApproval()
    app = build_ui(ModelConfig(provider="openai", name="fixture"), workflow=workflow)

    def expire(page):
        """Run Gradio's expiry sweep on the closed test session."""
        page.state.is_closed = True
        page.state.STATE_TTL_WHEN_CLOSED = -1
        app.state_holder.delete_all_expired_state()

    async def scenario():
        """Cancel or expire exact reviews and check that each download has a different lifetime."""
        form = ("https://github.com/example/fixture", "", "architecture", "")
        canceled = Page(app, "canceled")
        proposal = (await canceled.event("propose_plan", *form))[-1]
        assert proposal["run-status"] == "Awaiting approval"
        revision = proposal["plan-revision"]
        final, = await canceled.event("cancel_plan", revision, *form)
        assert final["run-status"] == "Plan canceled."
        stale, = await canceled.event("approve_plan", revision, *form)
        assert "out of date" in stale["review-error"]

        expired = Page(app, "expired-review")
        await expired.event("propose_plan", *form)
        review = next(value.review for value in expired.state.state_data.values() if hasattr(value, "review"))
        expire(expired)
        with pytest.raises(approval.StalePlanError):
            workflow.approve("expired-review", thread_id=review.thread_id, interrupt_id=review.interrupt_id)
        generate_report.assert_not_called()

        reports = []
        for session in ("old-report", "active-report"):
            page = Page(app, session)
            revision = (await page.event("propose_plan", *form))[-1]["plan-revision"]
            report = (await page.event("approve_plan", revision, *form))[-1]
            reports.append((page, report["report-downloads"]["value"]))
        old, old_files = reports[0]
        _, active_files = reports[1]
        with TestClient(app.app) as client:
            assert all(client.get(item["url"]).status_code == 200 for item in (*old_files, *active_files))
            assert {item["path"] for item in old_files}.isdisjoint(item["path"] for item in active_files)
            expire(old)
            assert all(not Path(item["path"]).parent.exists() for item in old_files)
            assert all(client.get(item["url"]).status_code == 403 for item in old_files)
            assert all(client.get(item["url"]).status_code == 200 for item in active_files)

    asyncio.run(scenario())


def test_public_ui_limits_each_ip_across_sessions_before_model_work(monkeypatch, tmp_path):
    """Share limits across tabs and keep a review usable when a request is denied."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "downloads"))
    monkeypatch.setenv("REPO_ANALYST_DAILY_ANALYSES", "1")
    monkeypatch.setenv("REPO_ANALYST_DAILY_PLAN_REQUESTS", "3")
    create_planner = Mock(side_effect=[
        _planner("Read source", "Read configuration too"), _planner("Check tests"), _planner("Read the other repo"),
    ])
    monkeypatch.setattr("repo_analyst.planning.create_chat_model", create_planner)

    def analyze_fixture(request, *, approved_steps, on_progress):
        """Return a report only after the analysis quota permits the approval."""
        plan = tuple({"content": step, "status": "completed"} for step in approved_steps)
        return _fixture_report(request, plan, True)

    analyze = Mock(side_effect=analyze_fixture)
    monkeypatch.setattr(approval, "generate_report", analyze)
    app = build_ui(ModelConfig(provider="openai", name="fixture"), render_public=True)

    async def scenario():
        """Enforce the quotas for each trusted Render IP despite changes to session and headers."""
        form = ("https://github.com/example/fixture", "", "architecture", "")
        render_headers = {"cf-connecting-ip": "192.0.2.1"}
        missing_ip = Page(app, "missing-ip", headers={"x-forwarded-for": "192.0.2.1"})
        denied, = await missing_ip.event("propose_plan", *form)
        assert "Could not identify this visitor" in denied["input-error"]
        create_planner.assert_not_called()

        first = Page(app, "first", headers=render_headers)
        second = Page(app, "second", headers=render_headers)
        first_revision = (await first.event("propose_plan", *form))[-1]["plan-revision"]
        second_revision = (await second.event("propose_plan", *form))[-1]["plan-revision"]
        revised = (await first.event("revise_plan", first_revision, *form, "Include configuration."))[-1]
        assert "Read configuration too" in revised["investigation-plan"]

        denied = (await second.event("revise_plan", second_revision, *form, "Include setup."))[-1]
        assert "limit of 3 plan requests" in denied["review-error"]
        assert denied["plan-revision"] == second_revision

        another_tab = Page(app, "fresh-tab", headers={**render_headers, "x-forwarded-for": "192.0.2.114"})
        denied, = await another_tab.event("propose_plan", *form)
        assert "limit of 3 plan requests" in denied["input-error"]
        assert create_planner.call_count == 2

        completed, = await first.event("approve_plan", revised["plan-revision"], *form)
        assert completed["run-status"] == "Analysis completed."
        denied, = await second.event("approve_plan", second_revision, *form)
        assert "limit of 1 analysis starts" in denied["review-error"]
        analyze.assert_called_once()
        canceled, = await second.event("cancel_plan", second_revision, *form)
        assert canceled["run-status"] == "Plan canceled."

        other = Page(app, "different-ip", headers={"cf-connecting-ip": "192.0.2.2"})
        other_revision = (await other.event("propose_plan", *form))[-1]["plan-revision"]
        completed, = await other.event("approve_plan", other_revision, *form)
        assert completed["run-status"] == "Analysis completed."
        assert analyze.call_count == 2

    asyncio.run(scenario())
