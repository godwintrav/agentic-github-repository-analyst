import json
from pathlib import Path

import pytest
from deepagents import create_deep_agent
from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from repo_analyst.analyst import build_analyst, run_analysis
from repo_analyst.deep_analyst import build_deep_analyst
from repo_analyst.report import render_report
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest
from repo_analyst.specialists import ArchitectureDraft, build_specialists


class ScriptedAnalyst(FakeMessagesListChatModel):
    """Provide deterministic LangChain chat messages without a provider."""

    tool_history: tuple[ToolMessage, ...] = ()

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept LangChain's tool and response-schema bindings for scripted messages."""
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

    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model, agent_builder=builder)
        markdown = render_report(request, result, run.explorer)

    assert result.status == "completed", result.reason
    assert result.draft.findings[0].evidence == "message = 'main'"
    assert result.plan == [{"content": "Read source", "status": "completed"}]
    assert result.coverage["files"]["source.py"]["lines_by_tool"] == {"read_file": [1]}
    assert "Findings with verified citations: 1. Excluded: 0." in markdown
    assert "message = 'main'" in markdown


def test_deep_agents_task_returns_cited_architecture_draft(git_repo):
    """Verify Deep Agents forwards the specialist's findings and diagram as structured JSON."""
    citation = {"file_path": "source.py", "start_line": 1, "end_line": 1, "evidence": "message = 'main'"}
    finding = {
        **citation, "category": "architecture", "title": "Module message",
        "severity": "informational", "confidence": "high", "description": "The module defines a message.",
        "impact": "The module owns this value.", "recommendation": "Document the module responsibility.",
    }
    diagram = {
        "mermaid": "flowchart TD\n    Source --> Message",
        "citations": [{**citation, "element": "Source --> Message"}],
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
            _tool_call("read_file", "invalid", {"path": "app.py", "end_line": 99}),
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
