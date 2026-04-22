from __future__ import annotations

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    is_clear: bool = True
    clarification_needed: str = ""
    rewritten_question: str
    sub_questions: list[str] = Field(default_factory=list)


class RetrievalAssessment(BaseModel):
    can_answer: bool = False
    need_parent: bool = False
    need_web: bool = False
    reason: str = ""
    confidence: float = 0.0
    completeness: float = 0.0
    relevance: float = 0.0
    freshness_need: float = 0.0
