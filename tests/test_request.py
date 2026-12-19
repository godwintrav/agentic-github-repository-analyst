import pytest
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from repo_analyst.models import ModelConfig, create_chat_model
from repo_analyst.request import AnalysisRequest
from repo_analyst.settings import get_settings


def test_default_scope_and_task_only_requests(tmp_path):
    """Verify the default scope and preserve a local path supplied as a Path."""
    full = AnalysisRequest(repo=tmp_path, mode=None, task="  ")
    assert full.repo == tmp_path
    assert full.mode == "full"
    assert full.categories == ("architecture", "security", "quality", "testing")

    custom = AnalysisRequest(repo="https://github.com/example/repo", task="  Review logging.  ")
    assert custom.mode == "custom"
    assert custom.task == "Review logging."
    assert custom.categories == ()


@pytest.mark.parametrize("mode", ["architecture", "security", "quality", "testing"])
def test_named_mode_preserves_scope_with_task(mode):
    """Keep the named analysis category when a task supplies extra focus."""
    request = AnalysisRequest(repo="example", branch="main", mode=mode, task="Focus on src.")
    assert request.mode == mode
    assert request.categories == (mode,)
    assert request.task == "Focus on src."


@pytest.mark.parametrize("task", [None, "", "  "])
def test_custom_requires_task(task):
    """Reject custom requests without substantive instructions."""
    with pytest.raises(ValidationError, match="Custom analysis requires a nonblank task"):
        AnalysisRequest(repo="example", mode="custom", task=task)


def test_openai_factory_reads_settings(monkeypatch, tmp_path, request):
    """Check missing, dotenv, and environment keys without making an API request."""
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    request.addfinalizer(get_settings.cache_clear)
    config = ModelConfig(provider="openai", name="test-model", timeout=15)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_chat_model(config)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=dotenv-test-key\nOTHER_SETTING=ignored\n")
    get_settings.cache_clear()
    assert create_chat_model(config).openai_api_key.get_secret_value() == "dotenv-test-key"
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_settings.cache_clear()
    model = create_chat_model(config)
    assert model.openai_api_key.get_secret_value() == "test-key"
    assert model.model_name == "test-model"
    assert model.request_timeout == 15


def test_factory_accepts_injected_model():
    """Configure an Ollama client offline and reuse it without provider settings."""
    model = create_chat_model(ModelConfig(provider="ollama", name="test-model"))
    assert isinstance(model, ChatOllama)
    assert model.model == "test-model"
    assert create_chat_model(model=model) is model
    with pytest.raises(ValueError, match="Choose a provider and model name"):
        create_chat_model()
