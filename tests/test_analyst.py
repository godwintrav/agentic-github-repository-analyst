import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner
from deepagents import create_deep_agent
from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from repo_analyst import __main__ as cli
from repo_analyst import approval, pipeline, repository
from repo_analyst.analyst import build_analyst, run_analysis
from repo_analyst.approval import AnalysisApproval, StalePlanError
from repo_analyst.deep_analyst import build_deep_analyst
from repo_analyst.models import ModelConfig, create_chat_model
from repo_analyst.multi_analyst import run_multi_analysis
from repo_analyst.planning import PendingAnalysisPlan, propose_analysis_plan
from repo_analyst.report import render_report
from repo_analyst.report_writer import ReportNarrative
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest, build_github_request
from repo_analyst.specialists import ArchitectureDraft, ArchitectureReviewDraft, build_specialists


class ScriptedAnalyst(FakeMessagesListChatModel):
    """Provide deterministic LangChain chat messages without a provider."""

    tool_history: tuple[ToolMessage, ...] = ()
    tool_choices: tuple[object, ...] = ()

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept LangChain's tool and response-schema bindings for scripted messages."""
        self.tool_choices += (tool_choice,)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """Capture actual tool results received before returning the next scripted message."""
        self.tool_history = tuple(message for message in messages if isinstance(message, ToolMessage))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _tool_call(name, call_id, args):
    """Build a model message asking LangChain to invoke a fixture tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


def _analysis_turns(reader="read_file"):
    """Yield a plan, source read, and plan completion for the fixture."""
    yield _tool_call("write_todos", "plan", {"todos": [{"content": "Read source", "status": "in_progress"}]})
    yield _tool_call(reader, "read", {"path": "source.py"})
    yield _tool_call("write_todos", "done", {"todos": [{"content": "Read source", "status": "completed"}]})


def test_planner_pauses_with_the_actual_plan_and_scope(monkeypatch):
    """Check that two planning runs pause with independent checkpoints and no repository access."""

    class PlanningModel(ScriptedAnalyst):
        """Verify that the planner only binds its two planning tools."""

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            """Assert that neither source inspection nor delegation is exposed."""
            assert {item.name for item in tools} == {"write_todos", "submit_analysis_plan"}
            return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    clone = Mock(side_effect=AssertionError("Planning opened a Git checkout."))
    investigate = Mock(side_effect=AssertionError("Planning started an investigation."))
    monkeypatch.setattr("repo_analyst.repository._git", clone)
    monkeypatch.setattr(pipeline, "run_multi_analysis", investigate)
    request = build_github_request(
        "https://github.com/example/fixture", mode="architecture", task="Trace the application entry point.",
    )
    steps = ["Locate the entry point", "Trace its dependencies"]
    model = PlanningModel(responses=[
        _tool_call("write_todos", "draft-plan", {"todos": [{"content": step, "status": "pending"} for step in steps]}),
        _tool_call("submit_analysis_plan", "submit-plan", {"steps": steps}),
    ])

    first = propose_analysis_plan(request, model=model)
    second = propose_analysis_plan(request, model=model)

    assert first.request == request and first.request is not request
    assert first.thread_id != second.thread_id
    for pending in (first, second):
        assert pending.steps == tuple(steps)
        snapshot = pending.agent.get_state({"configurable": {"thread_id": pending.thread_id}})
        scope = json.loads(snapshot.values["messages"][0].content)
        assert scope["repo"] == request.repo and scope["mode"] == request.mode and scope["task"] == request.task
        interrupt, = snapshot.interrupts
        assert interrupt.id == pending.interrupt_id
        action, = interrupt.value["action_requests"]
        assert action["name"] == "submit_analysis_plan" and action["args"] == {"steps": steps}
        assert interrupt.value["review_configs"][0]["allowed_decisions"] == ["approve", "reject"]
        assert not any(isinstance(message, ToolMessage) and message.name == "submit_analysis_plan"
                       for message in snapshot.values["messages"])
    clone.assert_not_called()
    investigate.assert_not_called()


@pytest.mark.parametrize(
    ("steps", "reason"), [([], "nonblank"), (["  "], "nonblank"), (["A different step"], "ordered to-do list")],
)
def test_planner_rejects_invalid_submissions(steps, reason):
    """Return no reviewable plan for an empty, blank, or mismatched submission."""
    model = ScriptedAnalyst(responses=[
        _tool_call("write_todos", "draft-plan", {"todos": [{"content": "Read the source", "status": "pending"}]}),
        _tool_call("submit_analysis_plan", "submit-plan", {"steps": steps}),
    ])
    request = build_github_request("https://github.com/example/fixture")
    with pytest.raises(ValueError, match=reason):
        propose_analysis_plan(request, model=model)


def test_planner_rejects_plan_submission_with_a_parallel_edit():
    """Keep the to-do list stable while the proposed plan is waiting for review."""
    original = _tool_call("write_todos", "draft", {"todos": [{"content": "Read source", "status": "pending"}]})
    submission = _tool_call("submit_analysis_plan", "submit", {"steps": ["Read source"]})
    edit = _tool_call("write_todos", "change", {"todos": [{"content": "Read tests", "status": "pending"}]})
    model = ScriptedAnalyst(responses=[original, AIMessage(content="", tool_calls=submission.tool_calls + edit.tool_calls)])
    with pytest.raises(ValueError, match="submit one plan"):
        propose_analysis_plan(build_github_request("https://github.com/example/fixture"), model=model)


def _plan_turns(step, prefix):
    """Script the two planning calls that end at the approval interrupt."""
    return [
        _tool_call("write_todos", f"{prefix}-todos", {"todos": [{"content": step, "status": "pending"}]}),
        _tool_call("submit_analysis_plan", f"{prefix}-submit", {"steps": [step]}),
    ]


def test_approved_plan_runs_multi_agent_once_and_preserves_steps(git_repo, monkeypatch):
    """Approve a real interrupt, open one fixture checkout, and preserve the reviewed to-do list."""
    git = repository._git
    checkouts = []

    def clone_fixture(*args, cwd):
        """Use a local fixture for the approved GitHub clone."""
        if "clone" in args:
            checkouts.append(Path(args[-1]))
            assert args[-2] == "https://github.com/example/fixture.git"
            return git("clone", "--branch=main", "--", git_repo.as_uri(), args[-1], cwd=cwd)
        return git(*args, cwd=cwd)

    monkeypatch.setattr(repository, "_git", clone_fixture)
    workflow = AnalysisApproval()
    request = build_github_request("https://github.com/example/fixture", mode="testing")
    step = "Review the project checks"
    review = workflow.propose("session", request, model=ScriptedAnalyst(responses=_plan_turns(step, "plan")))
    assert checkouts == []
    review.request.mode = "security"
    draft = AIMessage(content='{"summary":"Checks reviewed.","findings":[],"limitations":[]}')
    analyst = ScriptedAnalyst(responses=[
        _tool_call("task", "delegate", {"subagent_type": "project-quality", "description": "Read source.py."}),
        _tool_call("read_repository_file", "read", {"path": "source.py"}),
        draft,
        _tool_call("write_todos", "rewrite", {"todos": [{"content": "Different step", "status": "completed"}]}),
        _tool_call("update_approved_plan", "done", {"statuses": ["completed"]}),
        draft.model_copy(),
    ], profile={"structured_output": True})
    monkeypatch.setattr("repo_analyst.analyst.create_chat_model", Mock(return_value=analyst))
    progress = []
    data, narrative = workflow.approve(
        "session", thread_id=review.thread_id, interrupt_id=review.interrupt_id, on_progress=progress.append,
    )
    assert len(checkouts) == 1 and not checkouts[0].exists()
    assert data.agent == "multi" and data.mode == "testing" and data.status == "completed"
    assert data.plan == ({"content": step, "status": "completed"},)
    assert progress[0].phase == "analysis" and progress[0].plan == ({"content": step, "status": "pending"},)
    assert any(event.phase == "analysis" and event.plan == data.plan for event in progress)
    assert progress[-1].phase == "report_writing" and progress[-1].plan == data.plan
    assert data.specialists[0].name == "project-quality" and narrative is None
    assert any(message.status == "error" and "Use update_approved_plan" in message.content
               for message in analyst.tool_history)
    with pytest.raises(StalePlanError):
        workflow.approve("session", thread_id=review.thread_id, interrupt_id=review.interrupt_id)
    assert len(checkouts) == 1


def test_approved_run_keeps_draft_after_repeated_status_updates(git_repo):
    """End the status-update loop and keep verified investigation output and unresolved steps."""
    request = AnalysisRequest(repo=git_repo, mode="testing")
    step = "Review the project checks"
    response = '{"summary":"Checks inspected.","findings":[],"limitations":["The plan has an unresolved step."]}'
    model = ScriptedAnalyst(responses=[
        _tool_call("task", "delegate", {"subagent_type": "project-quality", "description": "Read source.py."}),
        _tool_call("read_repository_file", "read", {"path": "source.py"}),
        AIMessage(content=response),
        _tool_call("update_approved_plan", "wrong-count", {"statuses": []}),
        _tool_call("update_approved_plan", "still-in-progress", {"statuses": ["in_progress"]}),
        AIMessage(content=response),
    ], profile={"structured_output": True})
    with open_repository_run(request) as run:
        result = run_multi_analysis(request, run, model=model, approved_steps=(step,))

    assert result.status == "incomplete" and "unfinished plan" in result.reason
    assert result.draft.summary == "Checks inspected."
    assert result.delegations[0].draft is not None and result.coverage["file_count"] == 1
    assert result.plan == [{"content": step, "status": "in_progress"}]
    assert model.tool_choices.count("update_approved_plan") == 2


def test_review_revisions_cancellation_and_scope_changes_block_stale_decisions(monkeypatch):
    """Reject stale decisions across revisions, sessions, and scope changes before analysis."""
    generate_report = Mock(side_effect=AssertionError("An unapproved request started analysis."))
    monkeypatch.setattr(approval, "generate_report", generate_report)
    workflow = AnalysisApproval()
    request = build_github_request("https://github.com/example/fixture", mode="architecture")
    model = ScriptedAnalyst(responses=[
        *_plan_turns("Review source", "original"), *_plan_turns("Trace the entry point", "revision"),
    ])
    original = workflow.propose("session", request, model=model)
    with pytest.raises(StalePlanError):
        workflow.approve("different-session", thread_id=original.thread_id, interrupt_id=original.interrupt_id)
    revised = workflow.request_changes(
        "session", thread_id=original.thread_id, interrupt_id=original.interrupt_id, feedback="Focus on the entry point.",
    )
    assert revised.steps == ("Trace the entry point",)
    assert revised.thread_id == original.thread_id and revised.interrupt_id != original.interrupt_id
    assert any("Focus on the entry point." in message.content for message in model.tool_history)
    with pytest.raises(StalePlanError):
        workflow.approve("session", thread_id=original.thread_id, interrupt_id=original.interrupt_id)
    workflow.cancel("session", thread_id=revised.thread_id, interrupt_id=revised.interrupt_id)
    with pytest.raises(StalePlanError):
        workflow.approve("session", thread_id=revised.thread_id, interrupt_id=revised.interrupt_id)

    custom = build_github_request(request.repo, mode="custom", task="Explain the entry point.")
    next_review = workflow.propose(
        "session", custom, model=ScriptedAnalyst(responses=_plan_turns("Follow startup", "custom")),
    )
    workflow.invalidate("session")
    with pytest.raises(StalePlanError):
        workflow.approve("session", thread_id=next_review.thread_id, interrupt_id=next_review.interrupt_id)
    generate_report.assert_not_called()


def test_duplicate_approval_and_scope_change_during_resume(monkeypatch):
    """Block duplicate clicks and invalidate the run if the form changes before admission."""
    workflow = AnalysisApproval()
    request = build_github_request("https://github.com/example/fixture")
    review = workflow.propose("session", request, model=ScriptedAnalyst(responses=_plan_turns("Read source", "plan")))
    generate_report = Mock()
    monkeypatch.setattr(approval, "generate_report", generate_report)
    resume = PendingAnalysisPlan.approve

    def resume_with_scope_change(pending):
        """Simulate a second approval and then a scope change during the first resume."""
        with pytest.raises(StalePlanError):
            workflow.approve("session", thread_id=review.thread_id, interrupt_id=review.interrupt_id)
        workflow.invalidate("session")
        resume(pending)

    monkeypatch.setattr(PendingAnalysisPlan, "approve", resume_with_scope_change)
    with pytest.raises(StalePlanError):
        workflow.approve("session", thread_id=review.thread_id, interrupt_id=review.interrupt_id)
    generate_report.assert_not_called()


@pytest.mark.parametrize(
    ("builder", "reader"),
    [(build_analyst, "read_file"), (build_deep_analyst, "read_repository_file")],
)
def test_agent_returns_plan_and_structured_draft(git_repo, builder, reader):
    """Exercise both agent graphs through planning, source coverage, and a verified report."""
    response = AIMessage(content="""{
        "summary": "The entry module sets a message.",
        "findings": [{
            "category": "architecture", "title": "Entry module", "severity": "informational",
            "confidence": "high", "file_path": "source.py", "start_line": 1, "end_line": 1,
            "evidence": "message = 'main'", "description": "The module defines a message.",
            "impact": "No runtime impact established.", "recommendation": "Document the entry point."
        }],
        "limitations": []
    }""")
    model = ScriptedAnalyst(responses=[*_analysis_turns(reader), response], profile={"structured_output": True})
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    response.usage_metadata = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}

    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model, agent_builder=builder)
        markdown = render_report(request, result, run.explorer)

    assert result.status == "completed", result.reason
    assert result.draft.findings[0].evidence == "message = 'main'"
    assert result.plan == [{"content": "Read source", "status": "completed"}]
    assert result.coverage["files"]["source.py"]["lines_by_tool"] == {"read_file": [1]}
    metrics = result.investigation_metrics
    assert metrics.model_calls == 4 and metrics.tool_calls == 3
    assert metrics.model_calls_with_token_usage == 1
    assert metrics.token_usage == {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
    assert "Usage reported for 1 of 4 model calls" in markdown
    assert "Findings with verified citations: 1. Excluded: 0." in markdown
    assert "message = 'main'" in markdown


def test_metrics_count_model_failure(git_repo, monkeypatch):
    """Retain invocation and failure counts when the provider stops the investigation."""

    def timeout(self, messages, **kwargs):
        """Raise a provider error before the first response."""
        raise TimeoutError

    monkeypatch.setattr(ScriptedAnalyst, "_generate", timeout)
    request = AnalysisRequest(repo=git_repo)
    model = ScriptedAnalyst(responses=[])
    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model)

    assert result.status == "incomplete"
    assert result.reason == (
        "Agent execution stopped (TimeoutError). The model request timed out. Retry, or narrow the task if it keeps timing out."
    )
    assert result.investigation_metrics.model_calls == 1
    assert result.investigation_metrics.failed_model_calls == 1
    assert result.investigation_metrics.tool_calls == 0
    assert result.investigation_metrics.token_usage is None


def test_deep_agents_task_returns_cited_architecture_draft(git_repo):
    """Verify Deep Agents forwards the specialist's findings and diagram as structured JSON."""
    citation = {"file_path": "source.py", "start_line": 1, "end_line": 1, "evidence": "message = 'main'"}
    finding = {
        **citation, "category": "architecture", "title": "Module message",
        "severity": "informational", "confidence": "high", "description": "The module defines a message.",
        "impact": "The module owns this value.", "recommendation": "Document the module responsibility.",
    }
    reference = {key: value for key, value in citation.items() if key != "evidence"}
    diagram = {
        "nodes": [
            {"id": "Source", "label": "Source", "source_reference": reference},
            {"id": "Message", "label": "Message", "source_reference": reference},
        ],
        "edges": [{
            "source": "Source", "target": "Message", "label": None,
            "source_reference": reference,
        }],
        "sequence": [],
    }
    model = ScriptedAnalyst(
        responses=[
            _tool_call("task", "delegate", {"subagent_type": "architecture", "description": "Review source.py."}),
            _tool_call("read_repository_file", "source", {"path": "source.py"}),
            AIMessage(content=json.dumps({
                "summary": "The module defines a message.",
                "findings": [finding], "limitations": [], "diagram": diagram,
            })),
            AIMessage(content="Investigation received."),
        ],
        profile={"structured_output": True},
    )
    with open_repository_run(AnalysisRequest(repo=git_repo)) as run:
        specialists = build_specialists(run)
        assert {mode: spec["name"] for mode, spec in specialists.items()} == {
            "architecture": "architecture", "security": "security",
            "quality": "code-quality", "testing": "project-quality",
        }
        for spec in specialists.values():
            assert spec["mode"] == "isolated"
            assert all(tool.name in {
                "read_repository_file", "list_files", "get_directory_tree", "get_dependencies",
                "search_code", "get_file_info",
            } for tool in spec["tools"])
        coordinator = create_deep_agent(model=model, subagents=[specialists["architecture"]])
        state = coordinator.invoke({"messages": [{"role": "user", "content": "Delegate an architecture review."}]})
        assert run.coverage()["files"]["source.py"]["lines_by_tool"] == {"read_file": [1]}

    task_result = next(message for message in state["messages"] if isinstance(message, ToolMessage))
    assert task_result.name == "task"
    received = ArchitectureDraft.model_validate_json(task_result.content)
    assert received.findings[0].model_dump() == finding
    assert received.diagram.model_dump() == diagram


def test_openai_architecture_schema_requires_checklist_and_attached_evidence(git_repo, monkeypatch):
    """Verify Luna sends repository tools and the strict architecture schema through Responses."""
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    model = create_chat_model(ModelConfig(provider="openai"))
    with open_repository_run(request) as run:
        specialist = build_specialists(run, architecture_schema=ArchitectureReviewDraft)["architecture"]
        response_format = specialist["response_format"].to_model_kwargs()
        bound = model.bind_tools(specialist["tools"], **response_format)

    payload = model._get_request_payload("Review the fixture.", **bound.kwargs)
    assert payload["model"] == "gpt-6-luna"
    assert payload["reasoning"] == {"effort": "none"}
    assert payload["store"] is False
    assert any(tool["name"] == "read_repository_file" for tool in payload["tools"])
    contract = payload["text"]["format"]
    assert contract["strict"] is True
    schema = contract["schema"]
    pending = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if "$ref" in node:
                assert set(node) == {"$ref"}, node
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)

    assert "coverage" in schema["required"]
    checklist = schema["$defs"]["ArchitectureChecklist"]
    assert set(checklist["required"]) == {"entry_points", "components", "execution_path", "boundaries"}
    diagram = schema["$defs"]["ArchitectureDiagram"]
    assert "citations" not in diagram["properties"]
    for collection in ("nodes", "edges"):
        definition = diagram["properties"][collection]["items"]["$ref"].rsplit("/", 1)[-1]
        assert "source_reference" in schema["$defs"][definition]["required"]


@pytest.mark.parametrize(
    ("mode", "names"),
    [
        ("full", ("architecture", "security", "code-quality", "project-quality")),
        ("architecture", ("architecture",)),
        ("security", ("security",)),
        ("quality", ("code-quality",)),
        ("testing", ("project-quality",)),
        ("custom", ("project-quality", "architecture")),
    ],
)
def test_multi_agent_routes_by_mode(git_repo, mode, names):
    """Exercise real delegated calls and record successful specialist drafts by mode."""
    first, _, finished = _analysis_turns()
    response = {"summary": "Source reviewed.", "findings": [], "limitations": []}
    turns = [first]
    for name in names:
        child = {**response, "diagram": None} if name == "architecture" else response
        if mode == "architecture":
            child["coverage"] = {
                topic: {
                    "status": "observed" if topic == "components" else "not_applicable",
                    "detail": "The fixture consists of a module-level literal and has no cross-component runtime.",
                    "references": [{"file_path": "source.py", "start_line": 1, "end_line": 1}],
                }
                for topic in ("entry_points", "components", "execution_path", "boundaries")
            }
        turns.extend([
            _tool_call("task", name, {"subagent_type": name, "description": "Read the fixture."}),
            _tool_call("read_repository_file", f"read-{name}", {"path": "source.py"}),
            AIMessage(content=json.dumps(child)),
        ])
    turns.extend([finished, AIMessage(content=json.dumps(response))])
    model = ScriptedAnalyst(responses=turns, profile={"structured_output": True})
    request = AnalysisRequest(repo=git_repo, mode=mode, task="Review the fixture.")
    with open_repository_run(request) as run:
        result = run_multi_analysis(request, run, model=model)
    assert result.status == "completed", result.reason
    assert tuple(outcome.specialist for outcome in result.delegations) == names
    assert all(outcome.draft is not None for outcome in result.delegations)
    assert result.coverage["file_count"] == 1
    assert result.investigation_metrics.model_calls == 3 + 3 * len(names)
    assert result.investigation_metrics.tool_calls == 2 + 2 * len(names)
    assert result.investigation_metrics.token_usage is None
    if mode == "custom":
        assert "task" not in model.tool_choices
        assert "write_todos" not in model.tool_choices
    else:
        assert "task" in model.tool_choices
        assert "write_todos" in model.tool_choices


def test_multi_agent_retains_progress_after_specialist_limit(git_repo):
    """Preserve partial results and remove the checkout after a specialist exceeds its budget."""
    first, _, finished = _analysis_turns()
    response = {"summary": "Source reviewed.", "findings": [], "limitations": []}
    model = ScriptedAnalyst(
        responses=[
            first,
            _tool_call("task", "arch", {"subagent_type": "architecture", "description": "Read the fixture."}),
            _tool_call("read_repository_file", "read-arch", {"path": "source.py"}),
            AIMessage(content=json.dumps({**response, "diagram": None})),
            _tool_call("task", "sec", {"subagent_type": "security", "description": "Read the fixture."}),
            _tool_call("read_repository_file", "read-sec", {"path": "source.py"}),
            _tool_call("read_repository_file", "reread-sec", {"path": "source.py"}),
            finished,
            AIMessage(content="Stopped."),
        ],
        profile={"structured_output": True},
    )
    request = AnalysisRequest(repo=git_repo, branch="feature")
    with open_repository_run(request) as run:
        checkout = run.explorer.repository.root
        result = run_multi_analysis(
            request, run, model=model, specialist_model_call_limit=2,
        )
    assert not checkout.exists()
    assert result.status == "incomplete"
    assert "code-quality, project-quality, security" in result.reason
    assert result.delegations[0].draft is not None
    assert "ModelCallLimitExceededError" in result.delegations[1].error
    assert result.plan and result.coverage["file_count"] == 1


def test_delegated_cli_saves_cited_architecture_artifacts(tmp_path, monkeypatch):
    """Run the real coordinator and save a verified report, Mermaid source, and local image."""
    fixture = Path(__file__).parent / "fixtures" / "delegated_repository"
    original = {path.name: path.read_bytes() for path in fixture.iterdir() if path.is_file()}
    call = {"file_path": "app.py", "start_line": 8, "end_line": 8, "evidence": "return readiness()"}
    finding = {
        **call, "category": "architecture", "title": "Entry point calls the readiness service",
        "severity": "informational", "confidence": "high",
        "description": "app.py delegates to service.readiness().",
        "impact": "The entry point and readiness logic are separate.",
        "recommendation": "Keep the service contract explicit.",
    }
    mermaid = (
        '---\nconfig:\n  htmlLabels: false\n---\n'
        'flowchart LR\n    node_1["Entry point"]\n    node_2["Readiness service"]\n'
        '    node_1 -->|"Call readiness()"| node_2'
    )
    draft = {"summary": "app.py calls the readiness service in service.py.", "findings": [finding], "limitations": []}
    coverage = {
        topic: {
            "status": "not_applicable" if topic == "boundaries" else "observed",
            "detail": detail,
            "references": [{"file_path": path, "start_line": line, "end_line": line}],
        }
        for topic, detail, path, line in [
            ("entry_points", "main() is the module entry point.", "app.py", 6),
            ("components", "The service module defines readiness().", "service.py", 4),
            ("execution_path", "The app invokes readiness().", "app.py", 8),
            ("boundaries", "The service returns a literal and performs no I/O.", "service.py", 6),
        ]
    }
    first, _, finished = _analysis_turns()
    model = ScriptedAnalyst(
        responses=[
            first,
            _tool_call("task", "architecture", {"subagent_type": "architecture", "description": "Trace the call."}),
            _tool_call("read_repository_file", "entry", {"path": "app.py"}),
            AIMessage(content=json.dumps({**draft, "diagram": None, "coverage": coverage})),
            _tool_call("task", "follow-up", {"subagent_type": "architecture", "description": "Fill the coverage gaps."}),
            _tool_call("read_repository_file", "service", {"path": "service.py"}),
            AIMessage(content=json.dumps({**draft, "diagram": {
                "nodes": [
                    {"id": "App", "label": "Entry point", "source_reference": coverage["entry_points"]["references"][0]},
                    {"id": "Service", "label": "Readiness service", "source_reference": coverage["components"]["references"][0]},
                ],
                "edges": [{
                    "source": "App", "target": "Service", "label": "Call readiness()",
                    "source_reference": {"file_path": "app.py", "start_line": 8, "end_line": 8},
                }],
                "sequence": [
                    {
                        "source": "App", "target": "Service", "label": "Call readiness()", "is_return": False,
                        "file_path": "app.py", "start_line": 8, "end_line": 8,
                    },
                    {
                        "source": "Service", "target": "App", "label": "Return ready", "is_return": True,
                        "file_path": "service.py", "start_line": 6, "end_line": 6,
                    },
                ],
            }, "coverage": coverage})),
            finished,
            AIMessage(content=json.dumps({
                **draft, "findings": [finding, {**finding, "title": "Unsupported path", "evidence": "return False"}],
            })),
        ],
        profile={"structured_output": True},
    )

    def run_scripted(request, run, *, approved_steps=None, on_plan_update=None):
        """Inject the scripted model into the normal multi-agent CLI route."""
        return run_multi_analysis(request, run, model=model, approved_steps=approved_steps, on_plan_update=on_plan_update)

    monkeypatch.setattr(pipeline, "run_multi_analysis", run_scripted)
    writer = Mock()
    invoke_writer = writer.with_structured_output.return_value.invoke
    invoke_writer.return_value = ReportNarrative(
        overview=["The application calls a readiness service."],
        sections=[
            {
                "heading": "System components", "paragraphs": ["app.py calls the readiness service in service.py."],
                "finding_ids": ["F001"], "diagram_ids": ["architecture"],
            },
            {
                "heading": "How readiness works", "paragraphs": ["The service returns the readiness message."],
                "finding_ids": ["F001"], "diagram_ids": ["sequence", "architecture"],
            },
        ],
    )
    monkeypatch.setattr("repo_analyst.report_writer.create_chat_model", Mock(return_value=writer))
    app = typer.Typer()
    app.command()(cli.analyze)
    output = tmp_path / "report (overview).md"
    result = CliRunner().invoke(app, [
        "--repo", str(fixture), "--mode", "architecture", "--agent", "multi",
        "--provider", "openai", "--model", "test", "--output", str(output),
    ])
    assert result.exit_code == 0, result.output
    invoke_writer.assert_called_once()
    instructions, evidence = invoke_writer.call_args.args[0]
    assert "Allowed diagram_ids: architecture, sequence." in instructions.content
    writer_input = json.loads(evidence.content)
    assert {item["id"] for item in writer_input["findings"]} == {"F001"}
    assert writer_input["diagrams"]["flowchart"]["id"] == "architecture"
    assert writer_input["diagrams"]["sequence"]["id"] == "sequence"
    markdown = output.read_text()
    assert "## Architecture coverage" in markdown
    assert "Cross-component execution path (covered)" in markdown
    assert any(
        "Follow up on these coverage gaps" in message.content and "service.py" in message.content
        for message in model.tool_history
    )
    assert "Findings with verified citations: 1. Excluded: 1." in markdown
    assert "Entry point calls the readiness service" in markdown
    assert "Unsupported path" not in markdown
    assert "app.py calls the readiness service in service.py." in markdown
    flowchart = output.with_suffix(".architecture.mmd").read_text()
    assert flowchart.startswith(mermaid + "\n")
    assert f"\n```mermaid\n{flowchart}```\n" in markdown
    assert "classDef component" in markdown
    sequence = output.with_suffix(".sequence.mmd").read_text()
    assert sequence.startswith("sequenceDiagram\n")
    assert "participant_1->>participant_2: Call readiness()" in sequence
    assert "participant_2-->>participant_1: Return ready" in sequence
    assert f"\n```mermaid\n{sequence}```\n" in markdown
    assert markdown.count(chr(96) * 3 + "mermaid") == 2
    assert "![Architecture diagram]" not in markdown
    assert "![Execution sequence]" not in markdown
    assert "<details>" not in markdown
    assert markdown.index("## System components") < markdown.index("### Architecture diagram")
    assert markdown.index("### Architecture diagram") < markdown.index("## How readiness works")
    assert markdown.index("## How readiness works") < markdown.index("### Execution sequence")
    assert markdown.index("### Execution sequence") < markdown.index("## Findings")
    payload = json.loads(output.with_suffix(".json").read_text())
    assert payload["status"] == "completed"
    assert payload["provider"] == "openai" and payload["model"] == "test"
    assert payload["investigation_metrics"]["model_calls"] > 0
    assert payload["report_writer_metrics"]["tool_calls"] == 0
    assert payload["findings"][0]["finding"]["title"] == "Entry point calls the readiness service"
    assert payload["rejected"] == {"Excerpt did not match the cited source": 1}
    assert set(payload["coverage"]["files"]) == {"app.py", "service.py"}
    assert {item["element"] for item in payload["diagrams"]["flowchart_citations"]} == {
        "App", "Service", "App --> Service",
    }
    assert payload["diagrams"]["sequence"]["mermaid"] == sequence
    assert payload["narrative"]["sections"][1]["diagram_ids"] == ["sequence", "architecture"]
    if shutil.which("dot"):
        assert output.with_suffix(".architecture.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert output.with_suffix(".sequence.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {path.name: path.read_bytes() for path in fixture.iterdir() if path.is_file()} == original


def test_multi_agent_stops_retrying_an_exhausted_specialist(git_repo):
    """Cap repeated specialist budget failures and preserve the partial report."""
    first, _, finished = _analysis_turns()
    turns = [first]
    for attempt in (1, 2):
        turns.extend([
            _tool_call("task", f"attempt-{attempt}", {"subagent_type": "architecture", "description": "Read source."}),
            _tool_call("read_repository_file", f"read-{attempt}", {"path": "source.py"}),
            _tool_call("read_repository_file", f"over-limit-{attempt}", {"path": "source.py"}),
        ])
    turns.extend([
        _tool_call("task", "blocked", {"subagent_type": "architecture", "description": "Try again."}),
        finished,
        AIMessage(content='{"summary":"Partial review.","findings":[],"limitations":["Architecture incomplete."]}'),
    ])
    model = ScriptedAnalyst(responses=turns, profile={"structured_output": True})
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    with open_repository_run(request) as run:
        result = run_multi_analysis(request, run, model=model, specialist_tool_call_limit=1)

    assert result.status == "incomplete"
    assert "Attempt limit reached for: architecture" in result.reason
    assert len(result.delegations) == 2
    assert all("ToolCallLimitExceededError" in item.error for item in result.delegations)
    assert all("Retry with a task focused on a smaller part" in item.error for item in result.delegations)
    assert any("reached its attempt limit" in message.content for message in model.tool_history)
    assert result.coverage["file_count"] == 1
    assert result.draft is not None


def test_architecture_stays_incomplete_when_follow_up_has_no_trace(git_repo):
    """Retain inspected source and identify gaps after both architecture attempts."""
    first, _, finished = _analysis_turns()
    child = {
        "summary": "A partial review.", "findings": [], "limitations": [], "diagram": None,
        "coverage": {
            topic: {"status": "unresolved", "detail": "The source did not establish this topic.", "references": []}
            for topic in ("entry_points", "components", "execution_path", "boundaries")
        },
    }
    child["coverage"]["components"] = {
        "status": "observed", "detail": "The module defines a message.",
        "references": [{"file_path": "source.py", "start_line": 1, "end_line": 1}],
    }
    turns = [first]
    for attempt in (1, 2):
        turns.extend([
            _tool_call("task", f"attempt-{attempt}", {"subagent_type": "architecture", "description": "Review source."}),
            _tool_call("read_repository_file", f"read-{attempt}", {"path": "source.py"}),
            AIMessage(content=json.dumps(child)),
        ])
    turns.extend([
        finished, AIMessage(content='{"summary":"Partial review.","findings":[],"limitations":["Trace incomplete."]}'),
    ])
    model = ScriptedAnalyst(responses=turns, profile={"structured_output": True})
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    with open_repository_run(request) as run:
        result = run_multi_analysis(request, run, model=model)
        markdown = render_report(request, result, run.explorer)

    assert result.status == "incomplete"
    assert "Unresolved architecture coverage" in result.reason
    assert "Cross-component execution path" in result.reason
    assert len(result.delegations) == 2
    assert all(outcome.draft is not None for outcome in result.delegations)
    assert "Main components (covered)" in markdown
    assert "Cross-component execution path (missing)" in markdown


def test_targeted_multi_agent_rejects_another_specialist(git_repo):
    """Keep a targeted run incomplete when the model tries to delegate outside its mode."""
    first, _, _ = _analysis_turns()
    model = ScriptedAnalyst(responses=[
        first,
        _tool_call("task", "wrong", {"subagent_type": "security", "description": "Read the fixture."}),
        AIMessage(content="Stopped."),
    ])
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    with open_repository_run(request) as run:
        result = run_multi_analysis(request, run, model=model)

    assert "Choose an available specialist." in model.tool_history[-1].content
    assert not result.delegations
    assert result.status == "incomplete"
    assert "specialists: architecture" in result.reason


def test_agent_rejects_draft_without_investigation(git_repo):
    """Reject a schema-shaped answer produced before planning or reading source."""
    model = ScriptedAnalyst(
        responses=[AIMessage(content='{"summary":"Generic description","findings":[],"limitations":[]}')],
        profile={"structured_output": True},
    )
    request = AnalysisRequest(repo=git_repo, mode="architecture")
    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model)
    assert result.status == "incomplete"
    assert "before creating" in result.reason
    assert result.draft is None
    assert result.coverage["file_count"] == 0


def test_deep_agent_keeps_scratch_separate_from_repository(tmp_path):
    """Verify the solo tool set, scratch isolation, and the source-coverage requirement."""
    source = tmp_path / "source.py"
    original = "message = 'repository source'\n"
    source.write_text(original, encoding="utf-8")
    request = AnalysisRequest(repo=tmp_path, mode="architecture")
    first, _, finished = _analysis_turns()
    draft = AIMessage(content='{"summary":"Scratch notes only.","findings":[],"limitations":[]}')
    model = ScriptedAnalyst(
        responses=[
            first,
            _tool_call("write_file", "write", {"file_path": "/source.py", "content": "scratch note"}),
            _tool_call("read_file", "scratch", {"file_path": "/source.py"}),
            finished,
            draft,
        ],
        profile={"structured_output": True},
    )
    with open_repository_run(request) as run:
        agent = build_deep_analyst(run, model)
        compiled_tools = agent.get_graph().nodes["tools"].metadata["__tools"]
        expected_tools = (set(tool.name for tool in run.tools) - {"read_file"}) | {
            "read_repository_file", "read_file", "write_file", "write_todos",
        }
        assert len(compiled_tools) == len(expected_tools)
        assert set(compiled_tools) == expected_tools

        result = run_analysis(request, run, model=model, agent_builder=build_deep_analyst)

    assert "scratch note" in model.tool_history[2].content
    assert result.status == "incomplete"
    assert result.reason == "The agent stopped before inspecting repository source."
    assert result.coverage["file_count"] == 0
    assert result.draft is None
    assert source.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.py"]

    second_model = ScriptedAnalyst(
        responses=[first, _tool_call("read_file", "scratch", {"file_path": "/source.py"}), draft],
    )
    with open_repository_run(request) as run:
        run_analysis(request, run, model=second_model, agent_builder=build_deep_analyst)

    missing_note = second_model.tool_history[1].content
    assert "not found" in missing_note.lower()
    assert "scratch note" not in missing_note


@pytest.mark.parametrize(
    ("limits", "reason"),
    [({"model_call_limit": 2}, "model"), ({"tool_call_limit": 2}, "tool")],
)
@pytest.mark.parametrize(
    ("builder", "reader"),
    [(build_analyst, "read_file"), (build_deep_analyst, "read_repository_file")],
)
def test_agent_keeps_progress_on_budget_exhaustion(git_repo, limits, reason, builder, reader):
    """Keep the latest completed tool outputs and pending plan after a call-limit stop."""
    model = ScriptedAnalyst(responses=list(_analysis_turns(reader)))
    request = AnalysisRequest(repo=git_repo, task="Read the entry point.")

    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model, agent_builder=builder, **limits)
        markdown = render_report(request, result, run.explorer)
        commit = run.explorer.repository.commit

    assert result.status == "incomplete"
    assert reason in result.reason.lower()
    assert result.draft is None
    assert result.plan == [{"content": "Read source", "status": "in_progress"}]
    assert result.coverage["file_count"] == 1
    assert "Status — incomplete" in markdown
    assert "Branch — main" in markdown
    assert commit and commit in markdown
    assert "Read source" in markdown


def test_full_analysis_renders_only_supported_fixture_findings():
    """Trace planning, a recoverable read error, coverage, and citation validation end to end."""
    fixture = Path(__file__).parent / "fixtures" / "analyst_repository"
    observation = {
        "category": "architecture", "title": "Application entry point",
        "severity": "informational", "confidence": "high", "file_path": "app.py",
        "start_line": 6, "end_line": 6, "evidence": 'return "ready"',
        "description": "The entry point returns a readiness message.",
        "impact": "The result can be checked directly.", "recommendation": "Document the entry point.",
    }
    testing = {
        **observation, "category": "testing", "title": "Readiness assertion",
        "file_path": "check_app.py", "start_line": 8, "end_line": 8,
        "evidence": 'assert main() == "ready"', "description": "The test checks the readiness message.",
    }
    unsupported = {**observation, "title": "Unsupported claim", "evidence": 'return "unsupported"'}
    first, _, finished = _analysis_turns()
    model = ScriptedAnalyst(
        responses=[
            first,
            _tool_call("read_file", "invalid", {"path": "app.py", "start_line": 99}),
            _tool_call("read_file", "app", {"path": "app.py"}),
            _tool_call("read_file", "check", {"path": "check_app.py"}),
            finished,
            AIMessage(content=json.dumps({
                "summary": "The fixture has a readiness check.",
                "findings": [observation, testing, unsupported], "limitations": [],
            })),
        ],
        profile={"structured_output": True},
    )
    request = AnalysisRequest(repo=fixture)
    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model)
        markdown = render_report(request, result, run.explorer)

    assert result.status == "completed", result.reason
    assert [message.name for message in model.tool_history] == [
        "write_todos", "read_file", "read_file", "read_file", "write_todos",
    ]
    assert "beyond the end" in model.tool_history[1].content
    assert result.investigation_metrics.tool_calls == 5
    assert result.investigation_metrics.failed_tool_calls == 1
    assert result.plan[0]["status"] == "completed"
    assert set(result.coverage["files"]) == {"app.py", "check_app.py"}
    assert "Findings with verified citations: 2. Excluded: 1." in markdown
    assert 'assert main() == "ready"' in markdown
    assert "Unsupported claim" not in markdown


def test_custom_run_can_complete_with_no_findings(git_repo):
    """Render zero verified findings with provenance after a completed custom investigation."""
    model = ScriptedAnalyst(
        responses=[*_analysis_turns(), AIMessage(content='{"summary":"Reviewed.","findings":[],"limitations":[]}')],
        profile={"structured_output": True},
    )
    request = AnalysisRequest(repo=git_repo, branch="feature", task="Review the message definition.")
    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model)
        markdown = render_report(request, result, run.explorer)
        commit = run.explorer.repository.commit
    assert result.status == "completed", result.reason
    assert "Mode — custom" in markdown
    assert "Branch — feature" in markdown
    assert commit and commit in markdown
    assert "Findings with verified citations: 0. Excluded: 0." in markdown


def test_incomplete_analysis_releases_branch_checkout(git_repo):
    """Remove a temporary checkout when the agent stops before investigating."""
    request = AnalysisRequest(repo=git_repo, branch="feature", mode="testing")
    model = ScriptedAnalyst(responses=[AIMessage(content="Stopped.")])
    with open_repository_run(request) as run:
        checkout = run.explorer.repository.root
        result = run_analysis(request, run, model=model)
        assert result.status == "incomplete"
        assert checkout.exists()
    assert not checkout.exists()
