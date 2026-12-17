"""Provider configuration and chat model construction for analysis runs."""

import os
from typing import Annotated, Literal

from langchain.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, StringConstraints


class ModelConfig(BaseModel):
    """Select a provider, model name, and per-request timeout in seconds."""

    provider: Literal["openai", "ollama"]
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)


def create_chat_model(
    config: ModelConfig | None = None, *, model: BaseChatModel | None = None
) -> BaseChatModel:
    """Use an injected model or construct the configured provider client."""
    if model is not None:
        return model
    if config is None:
        raise ValueError("Choose a provider and model name, or supply a chat model.")
    if config.provider == "openai":
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise ValueError("Set OPENAI_API_KEY to use the OpenAI provider.")
        return ChatOpenAI(model=config.name, timeout=config.timeout)
    return ChatOllama(model=config.name, client_kwargs={"timeout": config.timeout})
