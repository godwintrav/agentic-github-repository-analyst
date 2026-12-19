"""Build the solo Deep Agent for repository analysis."""

from deepagents import (
    FilesystemMiddleware,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import StateBackend
from langchain.agents.structured_output import ProviderStrategy
from langchain.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from .analyst import _ANALYST_PROMPT, _analysis_middleware
from .findings import AnalysisDraft
from .repository_tools import RepositoryRun


def build_deep_analyst(
    run: RepositoryRun,
    model: BaseChatModel,
    *,
    model_call_limit: int = 50,
    tool_call_limit: int = 100,
) -> CompiledStateGraph:
    """Build the solo Deep Agent with the shared prompt, limits, and response schema."""
    middleware = _analysis_middleware(
        run, model_call_limit=model_call_limit, tool_call_limit=tool_call_limit,
    )
    provider = model._get_ls_params().get("ls_provider")
    if not provider:
        raise ValueError("The Deep Agent requires a chat model that reports a provider name.")
    identifier = getattr(model, "model_name", None) or getattr(model, "model", None)
    profile_key = f"{provider}:{identifier}" if isinstance(identifier, str) and identifier else provider
    register_harness_profile(
        profile_key,
        HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
    )
    tools = [
        tool.model_copy(update={"name": "read_repository_file"}) if tool.name == "read_file" else tool
        for tool in run.tools
    ]
    backend = StateBackend()
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=(
            _ANALYST_PROMPT.replace("Use read_file", "Use read_repository_file")
            + "\nUse read_repository_file for repository source and citations. "
            "Use write_file and read_file for temporary notes in the in-memory workspace."
        ),
        response_format=ProviderStrategy(AnalysisDraft),
        middleware=[
            FilesystemMiddleware(backend=backend, tools=["read_file", "write_file"]),
            *middleware,
        ],
        subagents=[],
        backend=backend,
    )
