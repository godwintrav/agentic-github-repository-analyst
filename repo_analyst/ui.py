"""Run a local Gradio workflow for planning and approving multi-agent analysis."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Annotated

import gradio as gr
from pydantic import ValidationError
import typer

from .approval import AnalysisApproval, PlanReview, StalePlanError
from .analyst import investigation_error_hint
from .models import ModelConfig
from .pipeline import ReportProgress, save_report
from .report import _text, render_report_data
from .repository import RepositoryCloneError
from .request import AnalysisMode, build_github_request
from .settings import get_settings
from .usage_limits import Action, PublicUsageLimiter, UsageLimitError


_MODES = [
    ("Full", "full"), ("Architecture", "architecture"), ("Security", "security"),
    ("Code quality", "quality"), ("Testing", "testing"), ("Custom", "custom"),
]
_STEP_STATUS = {"pending": "Pending", "in_progress": "In progress", "completed": "Completed"}
Form = tuple[str, str, AnalysisMode, str]


@dataclass(frozen=True)
class _ReviewState:
    """Store the server-side review and the form values that produced it."""

    review: PlanReview
    form: Form
    session: str


def _session_id(request: gr.Request) -> str:
    """Use Gradio's session identifier for the current page load."""
    if not request.session_hash:
        raise ValueError("Reload the app to start a new session.")
    return request.session_hash


def _check_review(state: _ReviewState | None, revision: str, form: Form) -> _ReviewState:
    """Match the browser's click snapshot against the server's current plan and scope."""
    if state is None or state.review.interrupt_id != revision or state.form != form:
        raise StalePlanError("This plan is out of date. Review the current plan or propose a new one.")
    return state


def _plan_markdown(review: PlanReview, plan: tuple[dict[str, str], ...] | None) -> str:
    """Show the approved scope and ordered steps with their current status."""
    request = review.request
    lines = [
        f"**Repository** {_text(str(request.repo))}",
        f"**Branch** {_text(request.branch or 'Default branch')}",
        f"**Mode** {_text(request.mode)}",
    ]
    if request.task:
        lines.append(f"**Task** {_text(request.task)}")
    statuses = [item["status"] for item in plan] if plan else ["pending"] * len(review.steps)
    steps = [
        f"{index}. {_text(step)} — {_STEP_STATUS[status]}"
        for index, (step, status) in enumerate(zip(review.steps, statuses, strict=True), start=1)
    ]
    return "\n\n".join(lines) + "\n\n" + "\n".join(steps)


def _error_text(error: Exception) -> str:
    """Show useful validation messages without exposing provider response payloads."""
    if isinstance(error, RepositoryCloneError):
        return "Could not clone the GitHub repository. Check the URL, public access, branch name, and connection."
    if hint := investigation_error_hint(error):
        return hint
    if isinstance(error, ValidationError):
        return _text(error.errors(include_input=False)[0]["msg"].removeprefix("Value error, "))
    if isinstance(error, ValueError):
        return _text(str(error))
    return f"The request stopped ({type(error).__name__})."


def _remove_downloads(directory: TemporaryDirectory | None) -> None:
    """Remove the files owned by one report without touching another session's downloads."""
    if directory is not None:
        directory.cleanup()


def build_ui(
    model: ModelConfig, *, workflow: AnalysisApproval | None = None, render_public: bool = False,
) -> gr.Blocks:
    """Build the repository form and connect its review controls to the approval workflow."""
    workflow = workflow if workflow is not None else AnalysisApproval()
    limiter = None
    if render_public:
        settings = get_settings()
        limiter = PublicUsageLimiter(
            analysis_limit=settings.repo_analyst_daily_analyses,
            planning_limit=settings.repo_analyst_daily_plan_requests,
        )

    def charge_request(request: gr.Request, action: Action) -> None:
        """Apply the quota using the visitor address supplied by Render's public edge."""
        if limiter is not None:
            headers = dict(getattr(request, "headers", {}))
            limiter.check(headers.get("cf-connecting-ip", ""), action)

    def clear_run(session: str, previous_report: TemporaryDirectory | None) -> None:
        """Release the pending plan and downloaded files for a superseded run."""
        workflow.invalidate(session)
        _remove_downloads(previous_report)

    def discard_expired_review(state: _ReviewState | None) -> None:
        """Release the planning checkpoint if the exact review has expired."""
        if state is not None:
            try:
                workflow.cancel(state.session, thread_id=state.review.thread_id, interrupt_id=state.review.interrupt_id)
            except StalePlanError:
                pass

    with gr.Blocks(title="Repository Analyst", analytics_enabled=False) as app:
        review_state = gr.State(delete_callback=discard_expired_review)
        report_state = gr.State(delete_callback=_remove_downloads)
        revision_key = gr.Textbox(visible=False, elem_id="plan-revision")

        gr.Markdown("# Repository Analyst")
        with gr.Row():
            with gr.Column(scale=1, min_width=360):
                repo = gr.Textbox(label="GitHub repository", placeholder="https://github.com/owner/repository")
                with gr.Row():
                    branch = gr.Textbox(label="Branch", placeholder="Default branch")
                    mode = gr.Dropdown(_MODES, label="Analysis mode", value="full")
                task = gr.Textbox(label="Task", placeholder="Optional focus. Required for Custom.", lines=3)
                submit = gr.Button("Propose plan", variant="primary")
                if limiter is not None:
                    gr.Markdown(
                        f"Each IP address has {limiter.analysis_limit} analysis starts and "
                        f"{limiter.planning_limit} plan requests per 24 hours. Revisions count as plan requests."
                    )
                input_error = gr.Markdown(elem_id="input-error")

            with gr.Column(scale=2, min_width=360):
                gr.Markdown("## Investigation plan")
                status = gr.Markdown("Submit a GitHub repository to propose a plan.", elem_id="run-status")
                plan = gr.Markdown(elem_id="investigation-plan")
                feedback = gr.Textbox(label="Revision feedback", lines=2, interactive=False)
                with gr.Row():
                    approve = gr.Button("Approve", variant="primary", interactive=False)
                    revise = gr.Button("Request changes", interactive=False)
                    cancel = gr.Button("Cancel", interactive=False)
                review_error = gr.Markdown(elem_id="review-error")

        report_viewer = gr.Markdown(
            visible=False, elem_id="analysis-report", container=True, padding=True, buttons=["copy"],
            latex_delimiters=[],
        )
        downloads = gr.File(label="Report downloads", file_count="multiple", interactive=False,
                            visible=False, elem_id="report-downloads")
        download_cache = Path(downloads.GRADIO_CACHE)
        download_error = gr.Markdown(elem_id="download-error")
        form_inputs = [repo, branch, mode, task]
        decision_inputs = [review_state, revision_key, *form_inputs]
        outputs = [*form_inputs, submit, plan, status, input_error, feedback, approve, revise, cancel,
                   review_error, review_state, report_state, revision_key, report_viewer, downloads, download_error]

        def show(
            message: str, *, state: _ReviewState | None = None, busy: bool = False, reviewable: bool = False,
            steps: tuple[dict[str, str], ...] | None = None,
        ) -> dict:
            """Render the current phase and enable actions only for an available review."""
            updates = {component: gr.update(interactive=not busy) for component in [*form_inputs, submit]}
            updates.update({component: gr.update(interactive=reviewable) for component in [approve, revise, cancel]})
            updates.update({
                status: message,
                plan: _plan_markdown(state.review, steps) if state else "",
                feedback: gr.update(value="", interactive=reviewable),
                input_error: "", review_error: "", report_state: None,
                review_state: state if reviewable else None,
                revision_key: state.review.interrupt_id if reviewable and state else "",
                report_viewer: gr.update(value="", visible=False),
                downloads: gr.update(value=None, visible=False), download_error: "",
            })
            return updates

        def propose(
            repository_url: str, branch_name: str, analysis_mode: AnalysisMode, focus: str,
            previous_report: TemporaryDirectory | None, request: gr.Request,
        ):
            """Validate the submitted form, then show the resulting plan at its approval pause."""
            session = _session_id(request)
            form = (repository_url, branch_name, analysis_mode, focus)
            try:
                analysis_request = build_github_request(
                    repository_url or "", branch=branch_name, mode=analysis_mode, task=focus, model=model,
                )
            except (ValueError, OSError) as error:
                clear_run(session, previous_report)
                yield {**show("Review the repository and scope."), input_error: _error_text(error)}
                return
            try:
                charge_request(request, "planning")
            except UsageLimitError as error:
                yield {input_error: _error_text(error)}
                return
            clear_run(session, previous_report)
            yield show("Planning analysis…", busy=True)
            try:
                pending = workflow.propose(session, analysis_request)
            except StalePlanError:
                return
            except Exception as error:
                yield {**show("Planning stopped."), input_error: _error_text(error)}
            else:
                yield show("Awaiting approval", state=_ReviewState(pending, form, session), reviewable=True)

        def change_plan(
            state: _ReviewState | None, revision: str, repository_url: str, branch_name: str,
            analysis_mode: AnalysisMode, focus: str, notes: str, request: gr.Request,
        ):
            """Request a revised plan on the pending thread and display its new approval pause."""
            form = (repository_url, branch_name, analysis_mode, focus)
            try:
                current = _check_review(state, revision, form)
                if not notes or not notes.strip():
                    raise ValueError("Describe what should change in the plan.")
            except ValueError as error:
                yield {review_error: _error_text(error)}
                return
            yield show("Revising plan…", state=current, busy=True)
            try:
                updated = workflow.request_changes(
                    _session_id(request), thread_id=current.review.thread_id, interrupt_id=revision, feedback=notes,
                    before_start=partial(charge_request, request, "planning"),
                )
            except StalePlanError:
                return
            except UsageLimitError as error:
                yield {
                    **show("Awaiting approval", state=current, reviewable=True),
                    feedback: gr.update(value=notes, interactive=True),
                    review_error: _error_text(error),
                }
            except Exception as error:
                yield {**show("Planning stopped."), review_error: _error_text(error)}
            else:
                yield show("Awaiting approval", state=_ReviewState(updated, form, current.session), reviewable=True)

        def approve_plan(
            state: _ReviewState | None, revision: str, repository_url: str, branch_name: str,
            analysis_mode: AnalysisMode, focus: str, request: gr.Request,
        ):
            """Run the approved investigation and yield its progress while it is working."""
            try:
                current = _check_review(state, revision, (repository_url, branch_name, analysis_mode, focus))
            except StalePlanError as error:
                yield {review_error: _error_text(error)}
                return
            session = _session_id(request)
            events = SimpleQueue()

            def run_approved() -> None:
                """Forward progress and the final outcome from the synchronous analysis runner."""
                try:
                    result = workflow.approve(
                        session, thread_id=current.review.thread_id, interrupt_id=revision, on_progress=events.put,
                        before_start=partial(charge_request, request, "analysis"),
                    )
                except Exception as error:
                    events.put(error)
                else:
                    events.put(result)

            Thread(target=run_approved, daemon=True).start()
            last_steps = None
            while isinstance(event := events.get(), ReportProgress):
                last_steps = event.plan
                phase = "Analyzing repository…" if event.phase == "analysis" else "Writing report…"
                yield show(phase, state=current, steps=last_steps, busy=True)
            if isinstance(event, (StalePlanError, UsageLimitError)):
                yield {review_error: _error_text(event)}
            elif isinstance(event, Exception):
                yield {**show("Analysis failed.", state=current, steps=last_steps), review_error: _error_text(event)}
            else:
                data, narrative = event
                message = "Analysis completed." if data.status == "completed" else "Analysis incomplete."
                if data.reason:
                    message += f" {_text(data.reason)}"
                result = {
                    **show(message, state=current, steps=data.plan),
                    report_viewer: gr.update(value=render_report_data(data, narrative=narrative), visible=True),
                }
                directory = None
                try:
                    download_cache.mkdir(parents=True, exist_ok=True)
                    # Export directly into Gradio's cache so identical diagrams from two runs use separate files.
                    directory = TemporaryDirectory(dir=download_cache, prefix="repo-analyst-report-")
                    output = Path(directory.name) / "report.md"
                    artifacts = save_report(output, data, narrative, include_png=False)
                except OSError:
                    _remove_downloads(directory)
                    yield {**result, download_error: "Could not save report downloads."}
                else:
                    saved = [output.with_name(item.filename) for item in artifacts if item.status == "saved"]
                    failed = [item.label for item in artifacts if item.status == "failed"]
                    yield {
                        **result,
                        report_state: directory,
                        downloads: gr.update(value=[str(path) for path in (output, *saved)], visible=True),
                        download_error: f"Could not save {', '.join(failed)}." if failed else "",
                    }

        def cancel_plan(
            state: _ReviewState | None, revision: str, repository_url: str, branch_name: str,
            analysis_mode: AnalysisMode, focus: str, request: gr.Request,
        ) -> dict:
            """Cancel the plan only if the current session and form still match the click."""
            try:
                current = _check_review(state, revision, (repository_url, branch_name, analysis_mode, focus))
                workflow.cancel(_session_id(request), thread_id=current.review.thread_id, interrupt_id=revision)
            except StalePlanError as error:
                return {review_error: _error_text(error)}
            return show("Plan canceled.")

        def invalidate_plan(previous_report: TemporaryDirectory | None, request: gr.Request) -> dict:
            """Clear pending approval and previous results when the user changes the scope."""
            clear_run(_session_id(request), previous_report)
            return show("Propose a plan for the updated scope.")

        def close_session(request: gr.Request) -> None:
            """Discard an unapproved plan when its page closes or refreshes."""
            if request.session_hash:
                workflow.invalidate(request.session_hash)

        submit.click(propose, [*form_inputs, report_state], outputs, api_name="propose_plan", show_progress="hidden")
        approve.click(approve_plan, decision_inputs, outputs, api_name="approve_plan", show_progress="hidden")
        revise.click(change_plan, [*decision_inputs, feedback], outputs, api_name="revise_plan", show_progress="hidden")
        cancel.click(cancel_plan, decision_inputs, outputs, api_name="cancel_plan", queue=False)
        gr.on([component.input for component in form_inputs], invalidate_plan, inputs=report_state, outputs=outputs,
              api_name="change_scope", queue=False, show_progress="hidden")
        app.unload(close_session)
    return app.queue()


def main(
    provider: Annotated[str, typer.Option(help="Model provider, openai or ollama.")],
    model: Annotated[str | None, typer.Option(help="Provider model name. OpenAI defaults to gpt-6-luna.")] = None,
    port: Annotated[int | None, typer.Option(help="Local port for the Gradio app.")] = None,
) -> None:
    """Launch the multi-agent approval app on the local loopback address."""
    config = ModelConfig(provider=provider, name=model)
    build_ui(config).launch(server_name="127.0.0.1", server_port=port, share=False)


if __name__ == "__main__":
    typer.run(main)
