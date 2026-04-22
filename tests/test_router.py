from hybrid_rag_agent.agent.router import QueryRouter
from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.llm import LLMClient
from hybrid_rag_agent.models.contracts import RouteMode


class BrokenLLM(LLMClient):
    def __init__(self):
        pass

    def complete_json(self, system_prompt, user_prompt, schema):
        raise RuntimeError("force heuristics")


def test_router_prefers_web_for_fresh_query():
    router = QueryRouter(AppConfig(), BrokenLLM())
    result = router.decide("今天 Firecrawl MCP 最新怎么配置？", has_local_knowledge=True)
    assert result.mode == RouteMode.BOTH


def test_router_prefers_rag_for_local_query():
    router = QueryRouter(AppConfig(), BrokenLLM())
    result = router.decide("请总结知识库里的内部文档", has_local_knowledge=True)
    assert result.mode == RouteMode.RAG
