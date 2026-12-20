"""Configure optional LangSmith tracing for one analysis."""

from collections.abc import Iterator
from contextlib import contextmanager

from langsmith import Client, tracing_context

from .settings import get_settings


@contextmanager
def trace_analysis(agent: str, mode: str) -> Iterator[None]:
    """Apply the configured tracing and payload visibility to this analysis only."""
    settings = get_settings()
    if not settings.langsmith_tracing:
        with tracing_context(enabled=False):
            yield
        return
    key = settings.langsmith_api_key
    if key is None or not key.get_secret_value().strip():
        raise ValueError("Set LANGSMITH_API_KEY in .env or the environment to enable tracing.")
    client = Client(
        api_key=key.get_secret_value(),
        api_url=settings.langsmith_endpoint,
        hide_inputs=settings.langsmith_hide_inputs,
        hide_outputs=settings.langsmith_hide_outputs,
    )
    try:
        with tracing_context(
            enabled=True, client=client, project_name=settings.langsmith_project,
            metadata={"agent_variant": agent, "analysis_mode": mode},
        ):
            yield
    finally:
        client.flush(timeout=5)
