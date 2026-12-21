"""Provider configuration and chat model construction for analysis runs."""

from typing import Annotated, Any, Literal

from httpx import RequestError, TimeoutException
from langchain.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from ollama import ResponseError
from openai import APIConnectionError, APIError, APITimeoutError
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .settings import get_settings


DEFAULT_OPENAI_MODEL = "gpt-6-luna"


class ModelConfig(BaseModel):
    """Select a provider, model name, and per-request timeout in seconds."""

    provider: Literal["openai", "ollama"]
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def default_openai_model(cls, values: Any) -> Any:
        """Select GPT-6 Luna when an OpenAI request omits the model name."""
        if isinstance(values, dict) and values.get("provider") == "openai" and values.get("name") is None:
            return {**values, "name": DEFAULT_OPENAI_MODEL}
        return values


def provider_error_hint(error: Exception) -> str | None:
    """Describe how to recover from a provider error without including its response body."""
    if isinstance(error, (APITimeoutError, TimeoutException, TimeoutError)):
        return "The model request timed out. Retry, or narrow the task if it keeps timing out."
    if isinstance(error, (APIConnectionError, RequestError, ConnectionError)):
        return "Could not reach the model provider. Check your connection or that Ollama is running."
    if isinstance(error, (APIError, ResponseError)):
        status = getattr(error, "status_code", None)
        if status in (401, 403):
            return "The model provider denied access. Check your API key and access to the selected model."
        if status == 404:
            return "The model was not found. Check its name and availability with the selected provider."
        if status == 429:
            return "The model provider limited requests. Check your quota or retry in a few minutes."
        return "The model provider rejected the request. Check the model and provider configuration, then retry."
    return None


def create_chat_model(
    config: ModelConfig | None = None,
    *,
    model: BaseChatModel | None = None,
    max_output_tokens: int | None = None,
) -> BaseChatModel:
    """Use an injected model or construct the configured provider client."""
    if model is not None:
        return model
    if config is None:
        raise ValueError("Choose a provider and model name, or supply a chat model.")
    if config.provider == "openai":
        api_key = get_settings().openai_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError("Set OPENAI_API_KEY in .env or the environment to use the OpenAI provider.")
        options = {}
        if config.name == DEFAULT_OPENAI_MODEL:
            # Use the Responses API for Luna's repository tools and keep reasoning token usage low.
            options = {"use_responses_api": True, "reasoning": {"effort": "none"}, "store": False}
        return ChatOpenAI(
            model=config.name, timeout=config.timeout, api_key=api_key, max_tokens=max_output_tokens, **options,
        )
    return ChatOllama(
        model=config.name, client_kwargs={"timeout": config.timeout}, num_predict=max_output_tokens,
    )
