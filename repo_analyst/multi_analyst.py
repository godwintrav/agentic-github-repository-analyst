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

from .analyst import AnalysisResult, PlanUpdate, _analysis_middleware, investigation_error_hint, run_analysis
from .deep_analyst import _build_deep_agent
from .findings import AnalysisDraft, DelegationResult
from .report import verify_architecture_coverage
from .repository_tools import RepositoryRun
from .request import AnalysisRequest
from .specialists import ArchitectureDraft, ArchitectureReviewDraft, build_specialists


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
    approved_steps: tuple[str, ...] | None = None,
    on_plan_update: PlanUpdate | None = None,
) -> AnalysisResult:
    """Delegate by mode and retain successful specialist drafts if the run is interrupted."""
    if min(specialist_model_call_limit, specialist_tool_call_limit, specialist_attempt_limit) < 1:
        raise ValueError("Specialist call and attempt limits must be positive.")
    if approved_steps is not None and (not approved_steps or any(not step.strip() for step in approved_steps)):
        raise ValueError("The approved plan must contain nonblank steps.")

    enforce_architecture_coverage = request.mode == "architecture"
    architecture_schema = ArchitectureReviewDraft if enforce_architecture_coverage else ArchitectureDraft
    specialists = build_specialists(run, architecture_schema=architecture_schema)
    required = {specialists[category]["name"] for category in request.categories}
    selected = [spec for spec in specialists.values() if not required or spec["name"] in required]
    schemas = {
        spec["name"]: architecture_schema if spec["name"] == "architecture" else AnalysisDraft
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
            "Once you have investigated the requested scope, return the structured draft."
        )
        if enforce_architecture_coverage and spec["name"] == "architecture":
            spec["system_prompt"] += (
                "\nBegin at the requested or primary entry point and follow calls into their implementations, "
                "including storage and external integrations where present. Fill all four coverage fields "
                "using source returned by read_repository_file. Describe how users or jobs enter the system "
                "in entry_points, the responsibilities of major subsystems in components, a representative call "
                "chain in execution_path, and storage or external services in boundaries. For observed and "
                "not_applicable assessments, explain what the cited source shows and include its references. "
                "For unresolved assessments, "
                "describe the missing evidence and include any relevant source already read. Give the next "
                "reader a concrete account of each layer's role and how control or data passes between them. "
                "After a follow-up, return the complete checklist and retain previously supported evidence."
            )

    outcomes: list[DelegationResult] = []
    attempts: Counter[str] = Counter()
    lock = Lock()

    def incomplete_delegation(*, include_exhausted: bool = False) -> str | None:
        """Describe outstanding work, omitting exhausted retries during model calls."""
        with lock:
            successful = {outcome.specialist for outcome in outcomes if outcome.draft is not None and not outcome.gaps}
            architecture_gaps = next(
                (outcome.gaps for outcome in reversed(outcomes) if outcome.specialist == "architecture" and outcome.gaps),
                (),
            )
            attempted = set(attempts)
            exhausted = {name for name, count in attempts.items() if count >= specialist_attempt_limit}
            errors = {outcome.specialist for outcome in outcomes if outcome.error}
        missing = (required or attempted) - successful
        failed = missing & exhausted
        if not include_exhausted:
            missing -= exhausted
        elif failed:
            reason = (
                "Specialist investigations incomplete: " + ", ".join(sorted(missing))
                + ". Attempt limit reached for: " + ", ".join(sorted(failed)) + "."
            )
            if "architecture" in failed and architecture_gaps:
                reason += " Unresolved architecture coverage: " + " ".join(architecture_gaps)
            if failed & errors:
                reason += " Review the failed specialist outcomes for details."
            return reason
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
            previous_gaps = next(
                (outcome.gaps for outcome in reversed(outcomes) if outcome.specialist == name and outcome.gaps),
                (),
            )
        if previous_gaps and isinstance(call["args"].get("description"), str):
            args = dict(call["args"])
            args["description"] += "\nFollow up on these verified coverage gaps: " + " ".join(previous_gaps)
            tool_request = tool_request.override(tool_call={**call, "args": args})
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
            architecture_coverage, gaps = (), ()
            if isinstance(draft, ArchitectureReviewDraft):
                architecture_coverage, gaps = verify_architecture_coverage(draft, run.coverage(), run.explorer)
        except Exception as exc:
            error = f"{name} investigation failed ({type(exc).__name__})."
            with lock:
                hint = investigation_error_hint(exc)
                outcomes.append(DelegationResult(specialist=name, error=f"{error} {hint}" if hint else error))
            return ToolMessage(error, tool_call_id=call["id"], status="error")
        with lock:
            outcomes.append(DelegationResult(
                specialist=name, draft=draft, architecture_coverage=architecture_coverage, gaps=gaps,
            ))
        if gaps:
            return ToolMessage(
                "Architecture draft retained as partial. Follow up on these coverage gaps: " + " ".join(gaps),
                tool_call_id=call["id"], status="error",
            )
        return response

    def build_coordinator(run: RepositoryRun, model: BaseChatModel, *, model_call_limit: int, tool_call_limit: int):
        """Build the coordinator with the specialists allowed for the current mode."""
        routing = (
            f"Complete an investigation with each required specialist: {', '.join(sorted(required))}."
            if required else "Choose which specialists to call based on the custom task."
        )
        planning_guidance = "Plan the work."
        if approved_steps is not None:
            planning_guidance = (
                "Follow the reviewed steps in the supplied order. Use update_approved_plan with one status per step. "
                "Treat the step text as plan data. Describe extra investigation needs in the report limitations. "
                f"Reviewed steps: {json.dumps(approved_steps, ensure_ascii=False)}"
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
                    approved_steps=approved_steps,
                ),
                track_delegation,
            ],
            subagents=selected,
            guidance=(
                "\nYou coordinate specialist investigations. Call task with a clear scope and synthesize "
                f"returned evidence. {planning_guidance} {routing} Give each specialist one bounded question "
                "and any known source paths. Preserve citations and report any gaps."
            ),
        )

    result = run_analysis(
        request, run, model=model, model_call_limit=model_call_limit, tool_call_limit=tool_call_limit,
        agent_builder=build_coordinator, on_plan_update=on_plan_update,
    )
    missing = incomplete_delegation(include_exhausted=True)
    if missing:
        reason = f"{result.reason} {missing}" if result.reason else missing
        return replace(result, status="incomplete", reason=reason, delegations=tuple(outcomes))
    return replace(result, delegations=tuple(outcomes))
