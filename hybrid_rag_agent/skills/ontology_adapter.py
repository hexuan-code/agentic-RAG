from __future__ import annotations

import importlib.util
import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hybrid_rag_agent.llm import LLMClient
from hybrid_rag_agent.models.contracts import Evidence


class OntologyEntity(BaseModel):
    name: str
    type: str = "Note"
    summary: str = ""


class OntologyRelation(BaseModel):
    from_entity: str
    relation_type: str
    to_entity: str
    evidence_title: str = ""


class OntologyExtraction(BaseModel):
    entities: list[OntologyEntity] = Field(default_factory=list)
    relations: list[OntologyRelation] = Field(default_factory=list)


class OntologyGraphResult(BaseModel):
    summary: str = ""
    graph_path: str = ""
    entity_count: int = 0
    relation_count: int = 0


class OntologyAdapter:
    def __init__(self, workspace_root: Path, skills_dir: Path, llm: LLMClient) -> None:
        self.workspace_root = workspace_root
        self.skills_dir = skills_dir
        self.llm = llm
        self.runtime_dir = workspace_root / "ontology_runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.skill_dir = skills_dir / "ontology"
        self.script_path = self.skill_dir / "scripts" / "ontology.py"
        self._module = None

    def is_available(self) -> bool:
        return self.script_path.exists()

    def build_graph(self, question: str, evidence: list[Evidence]) -> OntologyGraphResult:
        if not self.is_available() or not evidence:
            return OntologyGraphResult()

        module = self._load_module()
        graph_path = self.runtime_dir / f"{uuid.uuid4().hex}.jsonl"
        extraction = self._extract_graph(question, evidence)
        if not extraction.entities and not extraction.relations:
            return OntologyGraphResult(graph_path=str(graph_path))

        entity_ids: dict[str, str] = {}
        evidence_doc_ids: dict[str, str] = {}

        for item in evidence:
            doc = module.create_entity(
                "Document",
                {
                    "title": item.title,
                    "url": item.url,
                    "summary": item.content[:400],
                },
                str(graph_path),
            )
            evidence_doc_ids[item.title] = doc["id"]

        for entity in extraction.entities:
            name = entity.name.strip()
            if not name or name in entity_ids:
                continue
            record = module.create_entity(
                entity.type or "Note",
                {
                    "name": name,
                    "summary": entity.summary[:300],
                },
                str(graph_path),
            )
            entity_ids[name] = record["id"]

        for relation in extraction.relations:
            source_id = entity_ids.get(relation.from_entity.strip())
            target_id = entity_ids.get(relation.to_entity.strip())
            if not source_id or not target_id:
                continue
            module.create_relation(source_id, relation.relation_type, target_id, {}, str(graph_path))
            evidence_doc_id = evidence_doc_ids.get(relation.evidence_title.strip())
            if evidence_doc_id:
                module.create_relation(source_id, "supported_by", evidence_doc_id, {}, str(graph_path))
                module.create_relation(target_id, "supported_by", evidence_doc_id, {}, str(graph_path))

        entities, relations = module.load_graph(str(graph_path))
        summary = self._summarize_graph(question, entities, relations)
        return OntologyGraphResult(
            summary=summary,
            graph_path=str(graph_path),
            entity_count=len(entities),
            relation_count=len(relations),
        )

    def _extract_graph(self, question: str, evidence: list[Evidence]) -> OntologyExtraction:
        evidence_text = "\n\n".join(
            f"Title: {item.title}\nContent: {item.content[:800]}"
            for item in evidence[:3]
        )
        return self.llm.complete_json(
            system_prompt=(
                "Extract a compact ontology graph from the evidence. "
                "Return entities and relations only when directly supported by the evidence. "
                "Keep relation_type short and typed, such as performed_by, includes_song, alias_of, released, supported_by."
            ),
            user_prompt=(
                f"Question:\n{question}\n\n"
                f"Evidence:\n{evidence_text}\n\n"
                "Return a small graph that is useful for answering the question."
            ),
            schema=OntologyExtraction,
        )

    def _summarize_graph(self, question: str, entities: dict[str, Any], relations: list[dict[str, Any]]) -> str:
        question_terms = self._tokenize(question)
        relevant_entities: list[dict[str, Any]] = []
        for entity in entities.values():
            name = str(entity.get("properties", {}).get("name", "")).lower()
            if any(term in name for term in question_terms):
                relevant_entities.append(entity)
        if not relevant_entities:
            relevant_entities = list(entities.values())[:6]

        relevant_ids = {entity["id"] for entity in relevant_entities}
        summarized_relations = [
            rel for rel in relations
            if rel.get("from") in relevant_ids or rel.get("to") in relevant_ids
        ][:10]

        rows = ["Ontology Graph Summary:"]
        rows.append("Entities:")
        for entity in relevant_entities[:6]:
            rows.append(
                f"- {entity.get('type', 'Entity')}: {entity.get('properties', {}).get('name', entity['id'])}"
            )
        rows.append("Relations:")
        for rel in summarized_relations:
            from_name = entities.get(rel["from"], {}).get("properties", {}).get("name", rel["from"])
            to_name = entities.get(rel["to"], {}).get("properties", {}).get("name", rel["to"])
            rows.append(f"- {from_name} --{rel['rel']}--> {to_name}")
        return "\n".join(rows)

    def _load_module(self):
        if self._module is not None:
            return self._module
        spec = importlib.util.spec_from_file_location("ontology_skill_script", self.script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load ontology script: {self.script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._module = module
        return module

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {
            token.lower()
            for token in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", text)
            if len(token.strip()) >= 2
        }
