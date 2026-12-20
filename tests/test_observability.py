from contextlib import contextmanager

import pytest

from repo_analyst import observability
from repo_analyst.settings import Settings


@pytest.mark.parametrize("tracing", [False, True])
def test_cli_tracing_configuration(monkeypatch, tracing):
    """Verify tracing opt-in, payload controls, and flushing without sending traces."""
    settings = Settings(
        _env_file=None,
        langsmith_tracing=tracing,
        langsmith_api_key="fixture-key",
        langsmith_project="fixture-project",
        langsmith_hide_inputs=True,
        langsmith_hide_outputs=True,
    )
    calls = {}

    class FakeClient:
        """Record the trace client configuration without using the network."""

        def __init__(self, **kwargs):
            """Capture constructor arguments."""
            calls["client"] = kwargs

        def flush(self, timeout):
            """Record when the pending trace queue is flushed."""
            calls["flush"] = timeout

    @contextmanager
    def fake_context(**kwargs):
        """Record trace context options for the analysis."""
        calls["context"] = kwargs
        yield

    monkeypatch.setattr(observability, "Client", FakeClient)
    monkeypatch.setattr(observability, "tracing_context", fake_context)

    def settings_for_test():
        """Return isolated settings for the test."""
        return settings

    monkeypatch.setattr(observability, "get_settings", settings_for_test)
    with observability.trace_analysis("multi", "architecture"):
        assert calls["context"]["enabled"] is tracing
    if tracing:
        assert calls["client"]["hide_inputs"] and calls["client"]["hide_outputs"]
        assert calls["context"]["project_name"] == "fixture-project"
        assert calls["context"]["metadata"]["agent_variant"] == "multi"
        assert calls["flush"] == 5
    else:
        assert "client" not in calls
