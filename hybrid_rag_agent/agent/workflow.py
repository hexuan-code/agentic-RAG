from __future__ import annotations

import asyncio
import inspect
from typing import Any, Awaitable, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableConfig

from hybrid_rag_agent.agent.schemas import QueryPlan, RetrievalAssessment
from hybrid_rag_agent.llm import LLMClient
from hybrid_rag_agent.models.contracts import AgentAnswer, Evidence, RouteDecision, RouteMode, SourceReference
from pydantic import BaseModel, Field
from hybrid_rag_agent.rag.knowledge_base import KnowledgeBase
from hybrid_rag_agent.skills.ontology_adapter import OntologyAdapter
from hybrid_rag_agent.skills.loader import SkillsLoader
from hybrid_rag_agent.web.retriever import FirecrawlRetriever, WebSearchResult

ProgressCallback = Callable[[str], None | Awaitable[None]]


class SkillSelection(BaseModel):
    skill_names: list[str] = Field(default_factory=list)
    reason: str = ""


class WorkflowState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    enabled_skills: list[str]
    conversation_summary: str
    query_plan: dict[str, Any]
    needs_clarification: bool
    local_answers: list[dict[str, Any]]
    final_answer: str
    evidence: list[dict[str, Any]]
    sources: list[dict[str, Any]]


class SubAgentState(TypedDict, total=False):
    sub_question: str
    enabled_skills: list[str]
    child_evidence: list[dict[str, Any]]
    parent_evidence: list[dict[str, Any]]
    web_evidence: list[dict[str, Any]]
    compressed_context: str
    assessment: dict[str, Any]
    ontology_summary: str
    local_answer: str
    evidence: list[dict[str, Any]]
    sources: list[dict[str, Any]]


class AgentWorkflow:
    def __init__(
        self,
        llm: LLMClient,
        kb: KnowledgeBase,
        web: FirecrawlRetriever,
        skills: SkillsLoader,
        ontology: OntologyAdapter | None = None,
    ) -> None:
        self.llm = llm
        self.kb = kb
        self.web = web
        self.skills = skills
        self.ontology = ontology
        self.graph = self._build_main_graph()
        self.subgraph = self._build_subgraph()

    async def run(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        enabled_skills: list[str] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> AgentAnswer:
        enabled_skills, skill_reason = self._resolve_skills(question, enabled_skills)
        if progress_callback is not None:
            if enabled_skills:
                await self._emit(
                    {"configurable": {"progress_callback": progress_callback}},
                    f"Skill 已启用: {', '.join(enabled_skills)} | 原因: {skill_reason}",
                )
            else:
                await self._emit(
                    {"configurable": {"progress_callback": progress_callback}},
                    "Skill 未启用: 当前问题不需要额外 Skill",
                )
        state: WorkflowState = {
            "question": question,
            "history": history or [],
            "enabled_skills": enabled_skills or [],
            "local_answers": [],
            "evidence": [],
        }
        result = await self.graph.ainvoke(
            state,
            config={"configurable": {"progress_callback": progress_callback}},
        )
        evidence = [Evidence.model_validate(item) for item in result.get("evidence", [])]
        sources = [SourceReference.model_validate(item) for item in result.get("sources", [])]
        route = self._derive_route(evidence, result)
        return AgentAnswer(
            answer=result.get("final_answer", ""),
            route=route,
            evidence=evidence,
            applied_skills=result.get("enabled_skills", []),
            sources=sources,
        )

    def _build_main_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("summarize_history", self._summarize_history)
        graph.add_node("plan_query", self._plan_query)
        graph.add_node("run_subagents", self._run_subagents)
        graph.add_node("aggregate_answers", self._aggregate_answers)

        graph.add_edge(START, "summarize_history")
        graph.add_edge("summarize_history", "plan_query")
        graph.add_edge("plan_query", "run_subagents")
        graph.add_edge("run_subagents", "aggregate_answers")
        graph.add_edge("aggregate_answers", END)
        return graph.compile()

    def _build_subgraph(self):
        graph = StateGraph(SubAgentState)
        graph.add_node("retrieve_child", self._retrieve_child)
        graph.add_node("assess_child", self._assess_child)
        graph.add_node("retrieve_parent", self._retrieve_parent)
        graph.add_node("assess_parent", self._assess_parent)
        graph.add_node("web_search", self._web_search)
        graph.add_node("build_ontology_graph", self._build_ontology_graph)
        graph.add_node("compress_context", self._compress_context)
        graph.add_node("synthesize_local_answer", self._synthesize_local_answer)

        graph.add_edge(START, "retrieve_child")
        graph.add_edge("retrieve_child", "assess_child")
        graph.add_conditional_edges(
            "assess_child",
            self._route_after_child_assessment,
            {
                "synthesize_local_answer": "synthesize_local_answer",
                "retrieve_parent": "retrieve_parent",
                "web_search": "web_search",
            },
        )
        graph.add_edge("retrieve_parent", "assess_parent")
        graph.add_conditional_edges(
            "assess_parent",
            self._route_after_parent_assessment,
            {
                "synthesize_local_answer": "synthesize_local_answer",
                "web_search": "web_search",
            },
        )
        graph.add_conditional_edges(
            "web_search",
            self._route_after_web_search,
            {
                "build_ontology_graph": "build_ontology_graph",
                "compress_context": "compress_context",
            },
        )
        graph.add_edge("build_ontology_graph", "compress_context")
        graph.add_edge("compress_context", "synthesize_local_answer")
        graph.add_edge("synthesize_local_answer", END)
        return graph.compile()

    async def _summarize_history(self, state: WorkflowState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        history = state.get("history", [])
        if not history:
            return {"conversation_summary": ""}

        await self._emit(config, "总结历史对话并提取上下文...")
        relevant_history = [
            item for item in history[-8:]
            if item.get("role") == "user"
        ]
        if not relevant_history:
            return {"conversation_summary": ""}
        history_text = "\n".join(f"{item['role']}: {item['content']}" for item in relevant_history)
        summary = self.llm.complete(
            "Summarize prior user-provided context that is useful for answering the next user query. "
            "Do not treat prior assistant answers as evidence.",
            f"Conversation history:\n{history_text}",
        )
        return {"conversation_summary": summary}

    async def _plan_query(self, state: WorkflowState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "判断问题是否清晰，并改写检索表达...")
        summary = state.get("conversation_summary", "")
        result = self.llm.complete_json(
            system_prompt=(
                "You are a query planner for a hybrid RAG system. "
                "Judge whether the question is clear, rewrite it for retrieval, "
                "and split it into sub-questions when it contains multiple information needs. "
                "A request like 'summarize the knowledge base' or 'summarize current local documents and add latest public updates' "
                "is clear enough and should not require clarification."
            ),
            user_prompt=(
                f"Conversation summary:\n{summary}\n\n"
                f"User question:\n{state['question']}\n\n"
                "Return is_clear, clarification_needed, rewritten_question, sub_questions."
            ),
            schema=QueryPlan,
        )
        lowered = state["question"].lower()
        broad_summary_request = any(token in lowered for token in ["总结知识库", "总结当前知识库", "summarize the knowledge base", "summarize knowledge base"])
        wants_latest = any(token in lowered for token in ["最新", "today", "latest", "当前", "recent"])
        if not result.is_clear and (broad_summary_request or ("知识库" in state["question"] and wants_latest)):
            result.is_clear = True
            result.clarification_needed = ""
            if not result.rewritten_question.strip():
                result.rewritten_question = "总结当前知识库的主要内容，并补充与其主题相关的最新公开信息"
        if not result.sub_questions:
            result.sub_questions = [result.rewritten_question]
        return {"query_plan": result.model_dump()}

    async def _run_subagents(self, state: WorkflowState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        plan = QueryPlan.model_validate(state["query_plan"])
        if not plan.is_clear:
            clarification = plan.clarification_needed or "请补充更多信息后我再继续。"
            return {
                "final_answer": clarification,
                "local_answers": [],
                "evidence": [],
                "needs_clarification": True,
            }

        async def _run_single(index: int, sub_question: str) -> dict[str, Any]:
            await self._emit(config, f"子 Agent {index}/{len(plan.sub_questions)} 启动: {sub_question}")
            sub_state: SubAgentState = {
                "sub_question": sub_question,
                "enabled_skills": state.get("enabled_skills", []),
            }
            result = await self.subgraph.ainvoke(sub_state, config=config)
            return {
                "index": index,
                "question": sub_question,
                "answer": result.get("local_answer", ""),
                "route": {
                    "mode": "rag/web",
                    "reason": result.get("assessment", {}).get("reason", ""),
                },
                "evidence": result.get("evidence", []),
                "sources": result.get("sources", []),
            }

        task_results = await asyncio.gather(
            *[_run_single(index, sub_question) for index, sub_question in enumerate(plan.sub_questions, start=1)]
        )

        answers: list[dict[str, Any]] = []
        merged_evidence: list[dict[str, Any]] = []
        merged_sources: list[dict[str, Any]] = []
        for result in sorted(task_results, key=lambda item: item["index"]):
            answers.append(
                {
                    "index": result["index"],
                    "question": result["question"],
                    "answer": result["answer"],
                    "route": result["route"],
                }
            )
            merged_evidence.extend(result.get("evidence", []))
            merged_sources.extend(result.get("sources", []))

        return {"local_answers": answers, "evidence": merged_evidence, "sources": merged_sources}

    async def _aggregate_answers(self, state: WorkflowState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        if state.get("final_answer"):
            return {"final_answer": state["final_answer"]}

        await self._emit(config, "汇总多个局部答案并生成最终答案...")
        answers = state.get("local_answers", [])
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        sources = [SourceReference.model_validate(item) for item in state.get("sources", [])]
        if not self._has_actionable_evidence(evidence):
            return {
                "final_answer": self._unknown_answer(state["question"]),
                "sources": [],
            }

        if len(answers) == 1:
            final_answer = answers[0]["answer"]
            return {"final_answer": final_answer, "sources": [item.model_dump() for item in sources]}

        answers_text = "\n\n".join(
            f"Sub-question: {item['question']}\nLocal answer: {item['answer']}" for item in answers
        )
        final_answer = self.llm.complete(
            (
                "You are the final aggregator of a hybrid RAG agent. "
                "Merge partial answers into one coherent answer. "
                "Use only the provided partial answers and cited evidence. "
                "Do not add background knowledge, common sense completions, or unsupported facts. "
                "If the evidence is insufficient for any part, say that it is unknown for that part."
            ),
            (
                f"Original question:\n{state['question']}\n\n"
                f"Partial answers:\n{answers_text}\n\n"
                f"Structured sources:\n{self._format_sources(sources)}"
            ),
        )
        return {"final_answer": final_answer, "sources": [item.model_dump() for item in sources]}

    @staticmethod
    def _derive_route(evidence: list[Evidence], result: dict[str, Any]) -> RouteDecision:
        if result.get("needs_clarification"):
            return RouteDecision(mode=RouteMode.CLARIFY, reason="The query planner determined that clarification was needed.")
        has_rag = any(item.source_type.startswith("rag") for item in evidence)
        has_web = any(item.source_type == "web" for item in evidence)
        if has_rag and has_web:
            return RouteDecision(mode=RouteMode.BOTH, reason="Used both hierarchical RAG and web search.")
        if has_web:
            return RouteDecision(mode=RouteMode.WEB, reason="Used web search only.")
        if not evidence:
            return RouteDecision(mode=RouteMode.BOTH, reason="No evidence was retrieved.")
        return RouteDecision(mode=RouteMode.RAG, reason="Used hierarchical RAG only.")

    async def _retrieve_child(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, f"子问题开始检索子块: {state['sub_question']}")
        child = self.kb.search_child_chunks(state["sub_question"])
        return {"child_evidence": [item.model_dump() for item in child]}

    async def _assess_child(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "评估子块是否已足够回答...")
        child = [Evidence.model_validate(item) for item in state.get("child_evidence", [])]
        assessment = self._assess_retrieval(state["sub_question"], child, state.get("enabled_skills", []))
        return {"assessment": assessment.model_dump(), "evidence": [item.model_dump() for item in child]}

    async def _retrieve_parent(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "子块不足，回溯父块上下文...")
        child = [Evidence.model_validate(item) for item in state.get("child_evidence", [])]
        parents = self.kb.retrieve_parent_chunks(child)
        combined = child + parents
        return {
            "parent_evidence": [item.model_dump() for item in parents],
            "evidence": [item.model_dump() for item in combined],
        }

    async def _assess_parent(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "评估父块上下文是否足够...")
        child = [Evidence.model_validate(item) for item in state.get("child_evidence", [])]
        parents = [Evidence.model_validate(item) for item in state.get("parent_evidence", [])]
        assessment = self._assess_retrieval(state["sub_question"], child + parents, state.get("enabled_skills", []))
        return {"assessment": assessment.model_dump()}

    async def _web_search(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "本地上下文仍不足，启动网页搜索...")
        web_result = await self.web.search_with_debug(state["sub_question"])
        web = web_result.evidence
        await self._emit(config, self._format_web_hits(web_result))
        combined = (
            [Evidence.model_validate(item) for item in state.get("child_evidence", [])]
            + [Evidence.model_validate(item) for item in state.get("parent_evidence", [])]
            + web
        )
        assessment = self._assess_retrieval(state["sub_question"], combined, state.get("enabled_skills", []))
        return {
            "web_evidence": [item.model_dump() for item in web],
            "evidence": [item.model_dump() for item in combined],
            "assessment": assessment.model_dump(),
        }

    async def _compress_context(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        raw_text = "\n\n".join(f"{item.title}\n{item.content}" for item in evidence)
        ontology_summary = state.get("ontology_summary", "")
        if ontology_summary:
            raw_text = raw_text + "\n\n" + ontology_summary
        if len(raw_text) <= self.kb.config.rag.context_compress_threshold_chars:
            return {"compressed_context": raw_text}

        await self._emit(config, "检索上下文过大，先压缩已有信息...")
        compressed = self.llm.complete(
            "Compress the evidence into a concise retrieval summary while preserving facts and sources.",
            raw_text,
        )
        return {"compressed_context": compressed}

    async def _synthesize_local_answer(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        await self._emit(config, "基于检索结果生成局部答案...")
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        if not evidence:
            evidence = [Evidence.model_validate(item) for item in state.get("child_evidence", [])]
        if not evidence:
            evidence = [Evidence.model_validate(item) for item in state.get("parent_evidence", [])]
        if not evidence:
            evidence = [Evidence.model_validate(item) for item in state.get("web_evidence", [])]

        assessment = RetrievalAssessment.model_validate(state.get("assessment", {}))
        sources = self._build_sources(evidence)
        if not self._has_actionable_evidence(evidence) or not assessment.can_answer:
            return {
                "local_answer": self._unknown_answer(state["sub_question"]),
                "sources": [],
                "evidence": [],
            }

        context = state.get("compressed_context") or self._format_evidence(evidence)
        ontology_summary = state.get("ontology_summary", "")
        if ontology_summary and ontology_summary not in context:
            context = context + "\n\n" + ontology_summary
        skill_context = self.skills.build_context(state.get("enabled_skills", []))
        skill_block = f"Skills:\n{skill_context}\n\n" if skill_context else ""
        answer = self.llm.complete(
            (
                "You are a sub-agent in a hierarchical RAG workflow. "
                "Answer the sub-question using only the retrieved child chunks, parent chunks, and web evidence. "
                "If an ontology graph summary is available, use it as an evidence organization layer, not as independent evidence. "
                "Do not use outside knowledge. "
                "If the evidence does not support a claim, say it is unknown."
            ),
            f"Sub-question:\n{state['sub_question']}\n\n{skill_block}Evidence:\n{context}",
        )
        return {"local_answer": answer, "sources": [item.model_dump() for item in sources]}

    def _route_after_child_assessment(self, state: SubAgentState) -> str:
        assessment = RetrievalAssessment.model_validate(state.get("assessment", {}))
        if assessment.can_answer:
            return "synthesize_local_answer"
        if assessment.need_parent:
            return "retrieve_parent"
        return "web_search"

    def _route_after_parent_assessment(self, state: SubAgentState) -> str:
        assessment = RetrievalAssessment.model_validate(state.get("assessment", {}))
        if assessment.can_answer and not assessment.need_web:
            return "synthesize_local_answer"
        return "web_search"

    def _route_after_web_search(self, state: SubAgentState) -> str:
        if self._should_use_ontology(state):
            return "build_ontology_graph"
        return "compress_context"

    async def _build_ontology_graph(self, state: SubAgentState, config: Optional[RunnableConfig] = None) -> dict[str, Any]:
        if not self._should_use_ontology(state):
            return {"ontology_summary": ""}

        await self._emit(config, "检测到 ontology skill，基于已检索证据构图并做图摘要...")
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        result = self.ontology.build_graph(state["sub_question"], evidence)
        if result.summary:
            await self._emit(
                config,
                f"Ontology 图谱已生成: entities={result.entity_count} relations={result.relation_count}"
            )
        return {"ontology_summary": result.summary}

    def _assess_retrieval(
        self,
        question: str,
        evidence: list[Evidence],
        enabled_skills: list[str],
    ) -> RetrievalAssessment:
        skill_context = self.skills.build_context(enabled_skills)
        evidence_text = self._format_evidence(evidence) if evidence else "No evidence."
        skill_block = f"Skills:\n{skill_context}\n\n" if skill_context else ""
        return self.llm.complete_json(
            system_prompt=(
                "You assess whether the current retrieval context is sufficient to answer a sub-question. "
                "If child chunks are partial, request parent context. "
                "If parent context is still insufficient or freshness is required, request web search. "
                "Return numeric scores from 0 to 1 for confidence, completeness, relevance, freshness_need."
            ),
            user_prompt=(
                f"Question:\n{question}\n\n"
                f"{skill_block}"
                f"Evidence:\n{evidence_text}\n\n"
                "Return can_answer, need_parent, need_web, reason, confidence, completeness, relevance, freshness_need."
            ),
            schema=RetrievalAssessment,
        )

    def _resolve_skills(self, question: str, enabled_skills: list[str] | None) -> tuple[list[str], str]:
        if enabled_skills:
            return enabled_skills, "手动指定"

        auto = self._discover_skills(question)
        return (auto, "模型自动发现") if auto else ([], "未命中")

    def _discover_skills(self, question: str) -> list[str]:
        available_skills = self.skills.list_skills()
        if not available_skills:
            return []

        try:
            summary = "\n".join(
                f"- {item['name']}: {item.get('description', '')}"
                for item in available_skills
            )
            result = self.llm.complete_json(
                system_prompt=(
                    "You choose helpful skills for a hybrid RAG agent. "
                    "Only select skills that materially improve the current task."
                ),
                user_prompt=(
                    f"Question: {question}\n"
                    f"Available skills:\n{summary}\n"
                    "Return zero or more skill names from the available list."
                ),
                schema=SkillSelection,
            )
            valid_names = {item["name"] for item in available_skills}
            return [name for name in result.skill_names if name in valid_names]
        except Exception:
            lowered = question.lower()
            return [
                item["name"]
                for item in available_skills
                if item["name"] == "self-improving-agent"
                and any(token in lowered for token in ["improve", "改进", "优化", "agent", "分析"])
            ]

    @staticmethod
    def _format_evidence(evidence: list[Evidence]) -> str:
        if not evidence:
            return "No evidence."
        return "\n\n".join(
            [
                f"type={item.source_type}\ntitle={item.title}\nurl={item.url or 'n/a'}\ncontent={item.content[:3000]}"
                for item in evidence
            ]
        )

    @staticmethod
    def _build_sources(evidence: list[Evidence]) -> list[SourceReference]:
        seen: set[tuple[str, str, str]] = set()
        sources: list[SourceReference] = []
        for item in evidence:
            key = (item.source_type, item.title, item.url or "")
            if key in seen:
                continue
            seen.add(key)
            note = item.metadata.get("file_name") or item.metadata.get("parent_id") or ""
            sources.append(
                SourceReference(
                    source_type=item.source_type,
                    title=item.title,
                    url=item.url,
                    note=str(note),
                    evidence_score=item.score,
                )
            )
        return sources

    def _should_use_ontology(self, state: SubAgentState) -> bool:
        enabled = set(state.get("enabled_skills", []))
        return "ontology" in enabled and self.ontology is not None and self.ontology.is_available()

    @staticmethod
    def _format_sources(sources: list[SourceReference]) -> str:
        if not sources:
            return "No sources."
        rows: list[str] = []
        for index, item in enumerate(sources, start=1):
            rows.append(
                f"[S{index}] type={item.source_type}; title={item.title}; url={item.url or 'n/a'}; note={item.note or 'n/a'}"
            )
        return "\n".join(rows)

    @staticmethod
    def _has_actionable_evidence(evidence: list[Evidence]) -> bool:
        if not evidence:
            return False
        strong_hits = 0
        for item in evidence:
            if len(item.content.strip()) < 80:
                continue
            score = item.score if item.score is not None else 0.0
            if item.source_type == "web":
                if score >= 2.0:
                    strong_hits += 1
            else:
                strong_hits += 1
        return strong_hits > 0

    @staticmethod
    def _unknown_answer(question: str) -> str:
        return f"根据当前检索到的证据，无法确定“{question}”的答案。我不知道。"

    @staticmethod
    def _format_web_hits(result: WebSearchResult) -> str:
        rows: list[str] = [
            "网页搜索诊断:"
            f" queries={len(result.queries)}"
            f" raw={len(result.raw_results)}"
            f" scraped={len(result.scraped_results)}"
            f" reranked={len(result.reranked_results)}"
            f" kept={len(result.evidence)}"
        ]
        rows.append(
            "mcp tools: "
            + (", ".join(result.connected_tools) if result.connected_tools else "(none)")
        )
        rows.append(
            f"selected tools: search={result.search_tool or '(none)'} | scrape={result.scrape_tool or '(none)'}"
        )
        if result.queries:
            rows.append("queries: " + " || ".join(result.queries[:6]))
        if result.entity_variants:
            rows.append("entities: " + " || ".join(result.entity_variants[:6]))
        if result.search_raw_preview:
            rows.append("firecrawl_search raw preview:")
            rows.extend(result.search_raw_preview[:2])
        if result.scrape_raw_preview:
            rows.append("firecrawl_scrape raw preview:")
            rows.extend(result.scrape_raw_preview[:2])

        if not result.evidence:
            rows.append("保留结果: 0 条")
            if result.raw_results:
                rows.append("原始候选 Top:")
                for index, item in enumerate(result.raw_results[:5], start=1):
                    rows.append(f"{index}. {item.title} | {item.url or 'n/a'}")
            else:
                rows.append("Firecrawl 原始搜索结果也为 0 条。")
            return "\n".join(rows)

        rows.append(f"保留结果: {len(result.evidence)} 条")
        for index, item in enumerate(result.evidence[:5], start=1):
            score = "" if item.score is None else f" | score={item.score:.2f}"
            search_query = item.metadata.get("search_query")
            query_text = f" | query={search_query}" if search_query else ""
            rows.append(f"{index}. {item.title} | {item.url or 'n/a'}{score}{query_text}")
        return "\n".join(rows)

    @staticmethod
    async def _emit(config: Optional[RunnableConfig], message: str) -> None:
        progress_callback = ((config or {}).get("configurable") or {}).get("progress_callback")
        if progress_callback is None:
            return
        result = progress_callback(message)
        if inspect.isawaitable(result):
            await result
