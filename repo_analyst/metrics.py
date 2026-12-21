"""Count local model and tool activity for one phase of a repository analysis."""

from dataclasses import dataclass
import json
from threading import Lock
from time import perf_counter

from langchain.messages import ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.outputs import ChatGeneration, LLMResult


@dataclass(frozen=True)
class PhaseMetrics:
    """Describe elapsed time, actual invocations, and available provider token counts."""

    elapsed_seconds: float
    model_calls: int
    failed_model_calls: int
    tool_calls: int
    failed_tool_calls: int
    model_calls_with_token_usage: int
    token_usage: UsageMetadata | None


class MeasurePhase(BaseCallbackHandler):
    """Collect counts across parallel tools and nested agents without storing their payloads."""

    def __init__(self) -> None:
        """Start the phase clock and initialize its thread-safe counters."""
        super().__init__()
        self._start = perf_counter()
        self._lock = Lock()
        self._model_calls = self._failed_model_calls = 0
        self._tool_calls = self._failed_tool_calls = 0
        self._usage_calls = 0
        self._usage: UsageMetadata | None = None

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        """Count each chat model invocation, including ones that subsequently fail."""
        with self._lock:
            self._model_calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """Accumulate provider usage when it is present on the model response."""
        for generations in response.generations:
            if not generations or not isinstance(generations[0], ChatGeneration):
                continue
            usage = getattr(generations[0].message, "usage_metadata", None)
            if usage is not None:
                with self._lock:
                    self._usage_calls += 1
                    self._usage = add_usage(self._usage, usage)

    def on_llm_error(self, error, **kwargs) -> None:
        """Count a model invocation that ended with an exception."""
        with self._lock:
            self._failed_model_calls += 1

    def on_tool_start(self, serialized, input_str, **kwargs) -> None:
        """Count an invoked LangChain tool, including a delegation or in-memory tool."""
        with self._lock:
            self._tool_calls += 1

    def on_tool_end(self, output, **kwargs) -> None:
        """Count handled errors returned as tool messages or repository error objects."""
        if isinstance(output, ToolMessage):
            if output.status == "error":
                self.on_tool_error(None)
                return
            output = output.content
            if isinstance(output, str) and output.startswith("{"):
                try:
                    output = json.loads(output)
                except json.JSONDecodeError:
                    return
        if isinstance(output, dict) and "error" in output:
            self.on_tool_error(None)

    def on_tool_error(self, error, **kwargs) -> None:
        """Count a tool invocation that failed."""
        with self._lock:
            self._failed_tool_calls += 1

    def snapshot(self) -> PhaseMetrics:
        """Return the elapsed time and counters for this phase."""
        with self._lock:
            return PhaseMetrics(
                round(perf_counter() - self._start, 3),
                self._model_calls, self._failed_model_calls,
                self._tool_calls, self._failed_tool_calls,
                self._usage_calls, self._usage,
            )
