from __future__ import annotations

from pydantic import BaseModel

from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.llm import LLMClient
from hybrid_rag_agent.models.contracts import RouteDecision, RouteMode


class _RouterSchema(BaseModel):
    mode: RouteMode
    reason: str
    web_query: str | None = None


class QueryRouter:
    def __init__(self, config: AppConfig, llm: LLMClient):
        self.config = config
        self.llm = llm

    def decide(self, question: str, has_local_knowledge: bool) -> RouteDecision:
        try:
            return self._decide_with_llm(question, has_local_knowledge)
        except Exception:
            return self._decide_with_heuristics(question, has_local_knowledge)

    def _decide_with_llm(self, question: str, has_local_knowledge: bool) -> RouteDecision:
        system_prompt = (
            "You are a routing planner for a hybrid RAG agent. "
            "Choose one mode: rag, web, or both. "
            "Use rag for private or local stable knowledge. "
            "Use web for freshness-sensitive or open-web questions. "
            "Use both when local context and fresh web context are both needed."
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Has local knowledge index: {has_local_knowledge}\n"
            "Return a concise reason and a useful web_query when web or both is chosen."
        )
        result = self.llm.complete_json(system_prompt, user_prompt, _RouterSchema)
        return RouteDecision.model_validate(result.model_dump())

    def _decide_with_heuristics(self, question: str, has_local_knowledge: bool) -> RouteDecision:
        lowered = question.lower()
        freshness_terms = ["latest", "today", "current", "recent", "news", "现在", "最新", "今天"]
        local_terms = ["知识库", "本地", "文档", "内部", "项目", "repo", "代码库", "上传"]

        has_freshness = any(term in lowered for term in freshness_terms)
        looks_local = any(term in lowered for term in local_terms)

        if has_freshness and has_local_knowledge:
            return RouteDecision(mode=RouteMode.BOTH, reason="Question needs fresh web data plus local context.", web_query=question)
        if has_freshness:
            return RouteDecision(mode=RouteMode.WEB, reason="Question is freshness-sensitive.", web_query=question)
        if looks_local and has_local_knowledge:
            return RouteDecision(mode=RouteMode.RAG, reason="Question appears focused on local knowledge.")
        if has_local_knowledge:
            return RouteDecision(mode=RouteMode.BOTH, reason="Using both sources to improve answer coverage.", web_query=question)
        return RouteDecision(mode=RouteMode.WEB, reason="No local knowledge is available.", web_query=question)
