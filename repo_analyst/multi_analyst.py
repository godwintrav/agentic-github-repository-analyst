"""Coordinate isolated specialist investigations for a single repository run."""

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
import json
from threading import Lock

from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
    after_agent,
    wrap_tool_call,
)
from langchain.chat_models import BaseChatModel
from langchain.messages import ToolMessage
from langgraph.types import Command

from .analyst import AnalysisResult, _analysis_middleware, run_analysis
from .deep_analyst import _build_deep_agent
from .findings import AnalysisDraft, DelegationResult
from .repository_tools import RepositoryRun
from .request import AnalysisRequest
from .specialists import ArchitectureDraft, build_specialists


@after_agent
def _require_specialist_result(state, runtime) -> None:
    """Require a typed draft and source returned to this specialist before it finishes."""
    if not isinstance(state.get("structured_response"), AnalysisDraft):
        raise ValueError("The specialist returned no structured draft.")
    for message in state["messages"]:
        if not isinstance(message, ToolMessage) or message.name != "read_repository_file":
            continue
        if not isinstance(message.content, str):
            continue
        try:
            source = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if isinstance(source, dict) and source.get("lines"):
            return
    raise ValueError("The specialist returned no repository source.")


def run_multi_analysis(
    request: AnalysisRequest,
    run: RepositoryRun,
    *,
    model: BaseChatModel | None = None,
    model_call_limit: int = 250,
    tool_call_limit: int = 500,
    specialist_model_call_limit: int = 62,
    specialist_tool_call_limit: int = 125,
    specialist_attempt_limit: int = 2,
) -> AnalysisResult:
    """Delegate by mode and retain successful specialist drafts if the run is interrupted."""
    if min(specialist_model_call_limit, specialist_tool_call_limit, specialist_attempt_limit) < 1:
        raise ValueError("Specialist call and attempt limits must be positive.")

    specialists = build_specialists(run)
    required = {specialists[category]["name"] for category in request.categories}
    selected = [spec for spec in specialists.values() if not required or spec["name"] in required]
    schemas = {
        spec["name"]: ArchitectureDraft if spec["name"] == "architecture" else AnalysisDraft
        for spec in selected
    }
    for spec in selected:
        spec["middleware"] = [
            *spec["middleware"],
            ModelCallLimitMiddleware(run_limit=specialist_model_call_limit, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=specialist_tool_call_limit, exit_behavior="error"),
            _require_specialist_result,
        ]
        spec["system_prompt"] += (
            "\nThe coordinator manages the plan. Start with read_repository_file on any files "
            "named in the delegated task. Supply the path alone for short files. "
            "Once the requested evidence is available, return the structured draft immediately."
        )

    outcomes: list[DelegationResult] = []
    attempts: Counter[str] = Counter()
    lock = Lock()

    def incomplete_delegation(*, include_exhausted: bool = False) -> str | None:
        """Describe outstanding work, omitting exhausted retries during model calls."""
        with lock:
            successful = {outcome.specialist for outcome in outcomes if outcome.draft is not None}
            attempted = set(attempts)
            exhausted = {name for name, count in attempts.items() if count >= specialist_attempt_limit}
        missing = (required or attempted) - successful
        failed = missing & exhausted
        if not include_exhausted:
            missing -= exhausted
        elif failed:
            return (
                "Specialist investigations incomplete: " + ", ".join(sorted(missing))
                + ". Attempt limit reached for: " + ", ".join(sorted(failed)) + "."
            )
        if missing:
            outstanding = "Finish investigations with these specialists: " + ", ".join(sorted(missing)) + "."
            untried = missing - attempted
            if untried:
                outstanding += " Prioritize specialists that have yet to run: " + ", ".join(sorted(untried)) + "."
            return outstanding
        return None

    @wrap_tool_call
    def track_delegation(
        tool_request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """Record the SDK task result or return a safe failure message for recovery."""
        call = tool_request.tool_call
        if call["name"] != "task":
            return handler(tool_request)
        name = call["args"].get("subagent_type")
        if not isinstance(name, str) or name not in schemas:
            return ToolMessage("Choose an available specialist.", tool_call_id=call["id"])
        plan = tool_request.runtime.state.get("todos", [])
        if not plan or any(not item["content"].strip() for item in plan):
            return ToolMessage("Create a usable investigation plan first.", tool_call_id=call["id"])
        with lock:
            if attempts[name] >= specialist_attempt_limit:
                return ToolMessage(
                    f"{name} reached its attempt limit. Report the coverage gap and continue.",
                    tool_call_id=call["id"], status="error",
                )
            attempts[name] += 1
        try:
            response = handler(tool_request)
            if isinstance(response, Command):
                message = next(
                    item for item in response.update["messages"]
                    if isinstance(item, ToolMessage) and item.tool_call_id == call["id"]
                )
            else:
                message = response
            if message.status == "error":
                raise ValueError("The delegation failed.")
            draft = schemas[name].model_validate_json(message.content)
        except Exception as exc:
            error = f"{name} investigation failed ({type(exc).__name__})."
            with lock:
                outcomes.append(DelegationResult(specialist=name, error=error))
            return ToolMessage(error, tool_call_id=call["id"], status="error")
        with lock:
            outcomes.append(DelegationResult(specialist=name, draft=draft))
        return response

    def build_coordinator(run: RepositoryRun, model: BaseChatModel, *, model_call_limit: int, tool_call_limit: int):
        """Build the coordinator with the specialists allowed for the current mode."""
        routing = (
            f"Complete an investigation with each required specialist: {', '.join(sorted(required))}."
            if required else "Choose which specialists to call based on the custom task."
        )
        return _build_deep_agent(
            run, model,
            middleware=[
                *_analysis_middleware(
                    run,
                    model_call_limit=model_call_limit,
                    tool_call_limit=tool_call_limit,
                    incomplete_delegation=incomplete_delegation,
                    require_delegation=bool(required),
                ),
                track_delegation,
            ],
            subagents=selected,
            guidance=(
                "\nYou coordinate specialist investigations. Plan the work, call task with a clear scope, "
                f"and synthesize returned evidence. {routing} Give each specialist one bounded question "
                "and any known source paths. Preserve citations and report any gaps."
            ),
        )

    result = run_analysis(
        request, run, model=model, model_call_limit=model_call_limit, tool_call_limit=tool_call_limit,
        agent_builder=build_coordinator,
    )
    missing = incomplete_delegation(include_exhausted=True)
    if missing:
        reason = f"{result.reason} {missing}" if result.reason else missing
        return replace(result, status="incomplete", reason=reason, delegations=tuple(outcomes))
    return replace(result, delegations=tuple(outcomes))
