import pytest
from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from repo_analyst.analyst import run_analysis
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest


class ScriptedAnalyst(FakeMessagesListChatModel):
    """Provide deterministic LangChain chat messages without a provider."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept LangChain's tool and response-schema bindings for scripted messages."""
        return self


def _tool_call(name, call_id, args):
    """Build a model message asking LangChain to invoke a fixture tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


def _analysis_turns():
    """Yield a plan, source read, and plan completion for the fixture."""
    yield _tool_call("write_todos", "plan", {"todos": [{"content": "Read source", "status": "in_progress"}]})
    yield _tool_call("read_file", "read", {"path": "source.py"})
    yield _tool_call("write_todos", "done", {"todos": [{"content": "Read source", "status": "completed"}]})


def test_agent_returns_plan_and_structured_draft(git_repo):
    """Exercise the real agent graph with todo updates, source coverage, and a typed finding."""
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
    model = ScriptedAnalyst(responses=[*_analysis_turns(), response], profile={"structured_output": True})
    request = AnalysisRequest(repo=git_repo, mode="architecture")

    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model)

    assert result.status == "completed", result.reason
    assert result.draft.findings[0].evidence == "message = 'main'"
    assert result.plan == [{"content": "Read source", "status": "completed"}]
    assert result.coverage["files"]["source.py"]["lines_by_tool"] == {"read_file": [1]}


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


@pytest.mark.parametrize(
    ("limits", "reason"),
    [({"model_call_limit": 2}, "model"), ({"tool_call_limit": 2}, "tool")],
)
def test_agent_keeps_progress_on_budget_exhaustion(git_repo, limits, reason):
    """Keep the latest completed tool outputs and pending plan after a call-limit stop."""
    model = ScriptedAnalyst(responses=list(_analysis_turns()))
    request = AnalysisRequest(repo=git_repo, task="Read the entry point.")

    with open_repository_run(request) as run:
        result = run_analysis(request, run, model=model, **limits)

    assert result.status == "incomplete"
    assert reason in result.reason.lower()
    assert result.draft is None
    assert result.plan == [{"content": "Read source", "status": "in_progress"}]
    assert result.coverage["file_count"] == 1
