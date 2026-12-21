"""Provider configuration and chat model construction for analysis runs."""

from typing import Annotated, Literal

from langchain.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, StringConstraints

from .settings import get_settings


class ModelConfig(BaseModel):
    """Select a provider, model name, and per-request timeout in seconds."""

    provider: Literal["openai", "ollama"]
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)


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
        return ChatOpenAI(
            model=config.name, timeout=config.timeout, api_key=api_key, max_tokens=max_output_tokens,
        )
    return ChatOllama(
        model=config.name, client_kwargs={"timeout": config.timeout}, num_predict=max_output_tokens,
    )
