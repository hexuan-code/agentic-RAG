from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RouteMode(str, Enum):
    RAG = "rag"
    WEB = "web"
    BOTH = "both"
    CLARIFY = "clarify"


class Evidence(BaseModel):
    source_type: str
    title: str
    content: str
    url: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceReference(BaseModel):
    source_type: str
    title: str
    url: str | None = None
    note: str = ""
    evidence_score: float | None = None


class RouteDecision(BaseModel):
    mode: RouteMode
    reason: str
    web_query: str | None = None


class AgentAnswer(BaseModel):
    answer: str
    route: RouteDecision
    evidence: list[Evidence] = Field(default_factory=list)
    applied_skills: list[str] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
