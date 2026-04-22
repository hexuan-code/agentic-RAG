from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.llm import LLMClient


def test_ollama_model_name_is_prefixed():
    config = AppConfig.model_validate(
        {
            "llm": {"provider": "ollama", "model": "qwen2.5:7b"},
        }
    )
    client = LLMClient(config)
    assert client._resolve_model_name() == "ollama/qwen2.5:7b"


def test_zhipu_model_name_uses_openai_compat_prefix():
    config = AppConfig.model_validate(
        {
            "llm": {"provider": "zhipu", "model": "glm-4-flash"},
        }
    )
    client = LLMClient(config)
    assert client._resolve_model_name() == "openai/glm-4-flash"
    assert client._resolve_api_base() == "https://open.bigmodel.cn/api/paas/v4/"
