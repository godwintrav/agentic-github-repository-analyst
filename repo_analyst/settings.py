"""Load application settings from the environment and local .env file."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Hold application credentials, keeping OpenAI optional for local models."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    openai_api_key: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "repo-analyst"
    langsmith_endpoint: str | None = None
    langsmith_hide_inputs: bool = False
    langsmith_hide_outputs: bool = False
    repo_analyst_daily_analyses: int = Field(default=3, ge=1)
    repo_analyst_daily_plan_requests: int = Field(default=12, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Load and cache the application settings for the current process."""
    return Settings()
