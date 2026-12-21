import asyncio
from unittest.mock import Mock

import gradio as gr
from gradio.state_holder import SessionState
from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
import pytest

from repo_analyst import approval
from repo_analyst.diagrams import Flowchart, SequenceDiagram
from repo_analyst.findings import Finding
from repo_analyst.models import ModelConfig
from repo_analyst.pipeline import ReportProgress
from repo_analyst.report import ReportData, VerifiedDiagrams, VerifiedFinding
from repo_analyst.report_writer import ReportNarrative
from repo_analyst.ui import build_ui


class ScriptedPlanner(FakeMessagesListChatModel):
    """Provide deterministic plans through the installed LangChain approval middleware."""

    def bind_tools(self, tools, **kwargs):
        """Accept tool bindings without creating a provider client."""
        return self


def _planner(*steps):
    """Script a fresh approval interrupt for each plan revision."""
    responses = []
    for index, step in enumerate(steps):
        responses.extend([
            AIMessage(content="", tool_calls=[{
                "name": "write_todos", "id": f"todos-{index}",
                "args": {"todos": [{"content": step, "status": "pending"}]},
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "submit_analysis_plan", "id": f"submit-{index}", "args": {"steps": [step]},
            }]),
        ])
    return ScriptedPlanner(responses=responses)


class Page:
    """Drive Gradio's event processor with the state and identifier of one page load."""

    def __init__(self, app, session):
        """Create an independent Gradio session for the test page."""
        self.app = app
        self.state = SessionState(app)
        self.request = gr.Request(session_hash=session)

    async def event(self, name, *inputs):
        """Collect output frames from a wired event, including generator updates."""
        fn = next(fn for fn in self.app.fns.values() if fn.api_name == name)
        frames = []
        iterator = None
        while True:
            result = await self.app.process_api(
                fn, list(inputs), state=self.state, request=self.request, iterator=iterator,
            )
            if result["is_generating"] or iterator is None:
                frames.append({
                    component.elem_id: value for component, value in zip(fn.outputs, result["data"], strict=True)
                    if getattr(component, "elem_id", None)
                })
            if not result["is_generating"]:
                return frames
            iterator = result["iterator"]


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
        limitations=("Static source inspection only.",), diagrams=VerifiedDiagrams(flowchart=chart, sequence=sequence),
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
def test_gradio_review_events_and_reports_are_session_scoped(monkeypatch, complete):
    """Exercise review, progress, and Markdown rendering across independent page sessions."""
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
        second_revision = (await second.event("propose_plan", *testing))[-1]["plan-revision"]
        stale, = await first.event("approve_plan", None, second_revision, *architecture)
        assert "out of date" in stale["review-error"]

        changed = await first.event("revise_plan", None, first_revision, *architecture, "Include configuration.")
        assert changed[-1]["run-status"] == "Awaiting approval"
        assert "Read configuration" in changed[-1]["investigation-plan"]
        revised_key = changed[-1]["plan-revision"]
        assert revised_key != first_revision
        generate_report.assert_not_called()

        await second.event("close_session")
        refreshed = Page(app, "refreshed-tab")
        stale, = await refreshed.event("approve_plan", None, second_revision, *testing)
        assert "out of date" in stale["review-error"]

        await first.event("change_scope")
        updated_form = (*architecture[:3], "Review a different component.")
        replacement = await first.event("propose_plan", *updated_form)
        stale, = await first.event("approve_plan", None, revised_key, *updated_form)
        assert "out of date" in stale["review-error"]
        generate_report.assert_not_called()

        final_revision = replacement[-1]["plan-revision"]
        frames = await first.event("approve_plan", None, final_revision, *updated_form)
        assert [frame["run-status"] for frame in frames] == [
            "Analyzing repository…", "Writing report…",
            "Analysis completed." if complete else "Analysis incomplete. A plan step remains.",
        ]
        assert "In progress" in frames[0]["investigation-plan"]
        assert frames[0]["analysis-report"]["visible"] is False
        viewer = frames[-1]["analysis-report"]
        assert viewer["visible"] is True
        markdown = viewer["value"]
        assert "# Repository analysis" in markdown and "Commit — 123abc" in markdown
        assert "### Entry point" in markdown and "return readiness()" in markdown
        assert "## Source coverage" in markdown and "Static source inspection only." in markdown
        assert '```mermaid\nflowchart LR\n    App["Entry point"]\n```' in markdown
        assert "```mermaid\nsequenceDiagram\n    App->>Service: Request readiness\n```" in markdown
        assert ("## Overview" if complete else "## Analyst summary") in markdown
        stale, = await first.event("approve_plan", None, final_revision, *updated_form)
        assert "out of date" in stale["review-error"]
        generate_report.assert_called_once()
        assert generate_report.call_args.args[0].task == updated_form[3]
        assert generate_report.call_args.kwargs["approved_steps"] == ("Trace a different component",)
        reset, = await first.event("change_scope")
        assert reset["analysis-report"]["visible"] is False and reset["analysis-report"]["value"] == ""

    asyncio.run(scenario())
