"""Manage plan review decisions before starting the multi-agent investigation."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from uuid import UUID, uuid4

from langchain.chat_models import BaseChatModel

from .pipeline import ReportProgress, generate_report
from .planning import PendingAnalysisPlan, propose_analysis_plan
from .report import ReportData
from .report_writer import ReportNarrative
from .request import AnalysisRequest


class StalePlanError(ValueError):
    """Indicate that the requested plan revision is no longer awaiting review."""


@dataclass(frozen=True)
class PlanReview:
    """Provide the plan scope, steps, and decision identifiers for the UI."""

    request: AnalysisRequest
    steps: tuple[str, ...]
    thread_id: str
    interrupt_id: str


class AnalysisApproval:
    """Keep one review per session and claim its decisions before resuming the planner."""

    def __init__(self) -> None:
        """Store pending plans and identify planning or review operations in progress."""
        self._reviews: dict[str, PendingAnalysisPlan | UUID] = {}
        self._lock = Lock()

    def propose(
        self, session_id: str, request: AnalysisRequest, *, model: BaseChatModel | None = None,
    ) -> PlanReview:
        """Replace the session's previous review with a plan for the submitted request."""
        operation = uuid4()
        with self._lock:
            previous = self._reviews.get(session_id)
            self._reviews[session_id] = operation
        try:
            if isinstance(previous, PendingAnalysisPlan):
                previous.discard()
            pending = propose_analysis_plan(request, model=model)
            return self._show_plan(session_id, operation, pending)
        finally:
            self._clear_operation(session_id, operation)

    def approve(
        self, session_id: str, *, thread_id: str, interrupt_id: str,
        on_progress: Callable[[ReportProgress], None] | None = None,
        before_start: Callable[[], None] | None = None,
    ) -> tuple[ReportData, ReportNarrative | None]:
        """Confirm the exact plan revision and run the shared multi-agent pipeline once."""
        operation = uuid4()
        pending = self._claim(session_id, thread_id, interrupt_id, operation, before_start=before_start)
        try:
            pending.approve()
        finally:
            current = self._clear_operation(session_id, operation)
            pending.discard()
        if not current:
            raise StalePlanError("This plan revision is no longer awaiting review.")
        return generate_report(pending.request, approved_steps=pending.steps, on_progress=on_progress)

    def request_changes(
        self, session_id: str, *, thread_id: str, interrupt_id: str, feedback: str,
        before_start: Callable[[], None] | None = None,
    ) -> PlanReview:
        """Reject the exact revision with feedback and pause again on the revised plan."""
        feedback = feedback.strip()
        if not feedback:
            raise ValueError("Describe what should change in the plan.")
        operation = uuid4()
        pending = self._claim(session_id, thread_id, interrupt_id, operation, before_start=before_start)
        try:
            revised = pending.revise(feedback)
            return self._show_plan(session_id, operation, revised)
        except Exception:
            pending.discard()
            raise
        finally:
            self._clear_operation(session_id, operation)

    def cancel(self, session_id: str, *, thread_id: str, interrupt_id: str) -> None:
        """Cancel the matching pending revision and release its planning checkpoint."""
        self._claim(session_id, thread_id, interrupt_id).discard()

    def invalidate(self, session_id: str) -> None:
        """Clear the current review when the form's repository, branch, mode, or task changes."""
        with self._lock:
            pending = self._reviews.pop(session_id, None)
        if isinstance(pending, PendingAnalysisPlan):
            pending.discard()

    def _claim(
        self, session_id: str, thread_id: str, interrupt_id: str, operation: UUID | None = None,
        *, before_start: Callable[[], None] | None = None,
    ) -> PendingAnalysisPlan:
        """Validate a decision and run its admission check before consuming the review."""
        with self._lock:
            pending = self._reviews.get(session_id)
            if (
                not isinstance(pending, PendingAnalysisPlan)
                or pending.thread_id != thread_id or pending.interrupt_id != interrupt_id
            ):
                raise StalePlanError("This plan revision is no longer awaiting review.")
            if before_start is not None:
                before_start()
            if operation is None:
                del self._reviews[session_id]
            else:
                self._reviews[session_id] = operation
        return pending

    def _show_plan(self, session_id: str, operation: UUID, pending: PendingAnalysisPlan) -> PlanReview:
        """Publish the plan only if the session still expects this operation's result."""
        with self._lock:
            if self._reviews.get(session_id) == operation:
                self._reviews[session_id] = pending
                return PlanReview(
                    pending.request.model_copy(deep=True), pending.steps, pending.thread_id, pending.interrupt_id,
                )
        pending.discard()
        raise StalePlanError("This plan revision is no longer awaiting review.")

    def _clear_operation(self, session_id: str, operation: UUID) -> bool:
        """Consume an operation only if a scope change has not replaced it."""
        with self._lock:
            if self._reviews.get(session_id) != operation:
                return False
            del self._reviews[session_id]
            return True
