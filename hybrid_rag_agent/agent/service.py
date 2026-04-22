from __future__ import annotations

from pathlib import Path
from typing import Awaitable, Callable

from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.llm import LLMClient
from hybrid_rag_agent.mcp.manager import MCPManager
from hybrid_rag_agent.models.contracts import AgentAnswer
from hybrid_rag_agent.agent.history import ConversationHistoryStore
from hybrid_rag_agent.rag.knowledge_base import KnowledgeBase
from hybrid_rag_agent.skills.loader import SkillsLoader
from hybrid_rag_agent.skills.ontology_adapter import OntologyAdapter
from hybrid_rag_agent.web.retriever import FirecrawlRetriever
from hybrid_rag_agent.agent.workflow import AgentWorkflow

ProgressCallback = Callable[[str], None | Awaitable[None]]


class HybridAgentService:
    def __init__(self, config: AppConfig):
        self.config = config
        self.llm = LLMClient(config)
        self.kb = KnowledgeBase(config)
        builtin_skills_dir = Path(__file__).resolve().parent.parent / "skills" / "builtin"
        workspace_skills_dir = Path(config.workspace.skills_dir)
        self.skills = SkillsLoader(builtin_dir=builtin_skills_dir, workspace_dir=workspace_skills_dir)
        self.mcp = MCPManager(config.tools.mcp_servers)
        self.web = FirecrawlRetriever(config, self.mcp, self.llm)
        self.ontology = OntologyAdapter(Path(config.workspace.root_dir), workspace_skills_dir, self.llm)
        self.history = ConversationHistoryStore(Path(config.workspace.history_dir))
        self.workflow = AgentWorkflow(
            llm=self.llm,
            kb=self.kb,
            web=self.web,
            skills=self.skills,
            ontology=self.ontology,
        )

    def ingest(self) -> int:
        return self.kb.build_index()

    async def close(self) -> None:
        await self.mcp.close()

    async def answer(
        self,
        question: str,
        enabled_skills: list[str] | None = None,
        progress_callback: ProgressCallback | None = None,
        history: list[dict[str, str]] | None = None,
        session_id: str = "default",
    ) -> AgentAnswer:
        conversation_history = history if history is not None else self.history.load(session_id)
        conversation_history = self._sanitize_history(conversation_history, question)
        await self.mcp.connect()
        result = await self.workflow.run(
            question=question,
            history=conversation_history,
            enabled_skills=enabled_skills or [],
            progress_callback=progress_callback,
        )
        self.history.append_turn(session_id, question, result.answer)
        return result

    @staticmethod
    def _sanitize_history(history: list[dict[str, str]], question: str) -> list[dict[str, str]]:
        if not history:
            return []

        sanitized: list[dict[str, str]] = []
        normalized_question = question.strip()
        skip_next_assistant = False
        for item in history:
            role = item.get("role", "")
            content = item.get("content", "")
            if role == "user" and content.strip() == normalized_question:
                skip_next_assistant = True
                continue
            if skip_next_assistant and role == "assistant":
                skip_next_assistant = False
                continue
            skip_next_assistant = False
            sanitized.append(item)
        return sanitized[-8:]
