from __future__ import annotations

import json
from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes, get_root_nodes
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.core.schema import NodeRelationship

from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.models.contracts import Evidence
from hybrid_rag_agent.rag.ollama_embedding import OllamaEmbedding


class KnowledgeBase:
    def __init__(self, config: AppConfig):
        self.config = config
        self.data_dir = Path(config.workspace.data_dir)
        self.index_dir = Path(config.workspace.index_dir)
        self.parent_store_path = self.index_dir / "parent_store.json"
        self.child_parent_map_path = self.index_dir / "child_parent_map.json"
        self._configure_settings()

    def _configure_settings(self) -> None:
        if self.config.embeddings.provider == "huggingface":
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            Settings.embed_model = HuggingFaceEmbedding(model_name=self.config.embeddings.model)
        elif self.config.embeddings.provider == "ollama":
            Settings.embed_model = OllamaEmbedding(
                model_name=self.config.embeddings.model,
                base_url=self.config.embeddings.api_base or "http://localhost:11434",
                timeout=self.config.embeddings.timeout,
                extra_headers=self.config.embeddings.extra_headers,
            )
        else:
            from llama_index.embeddings.openai import OpenAIEmbedding

            api_base = self.config.embeddings.api_base
            api_key = self.config.embeddings.api_key or None
            if self.config.embeddings.provider == "zhipu" and not api_base:
                api_base = "https://open.bigmodel.cn/api/paas/v4/"

            Settings.embed_model = OpenAIEmbedding(
                model=self.config.embeddings.model,
                api_key=api_key,
                api_base=api_base or None,
                timeout=self.config.embeddings.timeout,
                default_headers=self.config.embeddings.extra_headers or None,
            )

    def build_index(self) -> int:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        documents = SimpleDirectoryReader(input_dir=str(self.data_dir), recursive=True).load_data()
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[
                self.config.rag.parent_chunk_size,
                self.config.rag.child_chunk_size,
            ],
            chunk_overlap=self.config.rag.chunk_overlap,
        )
        all_nodes = parser.get_nodes_from_documents(documents)
        leaf_nodes = get_leaf_nodes(all_nodes)
        parent_nodes = get_root_nodes(all_nodes)

        self._persist_parent_store(parent_nodes)
        self._persist_child_parent_map(leaf_nodes)

        index = VectorStoreIndex(nodes=leaf_nodes, show_progress=False)
        index.storage_context.persist(persist_dir=str(self.index_dir))
        return len(documents)

    def has_index(self) -> bool:
        return self.index_dir.exists() and any(self.index_dir.iterdir())

    def search(self, query: str) -> list[Evidence]:
        return self.search_child_chunks(query)

    def search_child_chunks(self, query: str) -> list[Evidence]:
        if not self.has_index():
            return []

        storage_context = StorageContext.from_defaults(persist_dir=str(self.index_dir))
        index = load_index_from_storage(storage_context)
        retriever = index.as_retriever(similarity_top_k=self.config.rag.top_k)
        nodes = retriever.retrieve(query)

        evidence: list[Evidence] = []
        for node in nodes or []:
            metadata = dict(getattr(node.node, "metadata", {}) or {})
            metadata["node_id"] = node.node.node_id
            parent_id = self._extract_parent_id(node.node)
            if parent_id:
                metadata["parent_id"] = parent_id
            evidence.append(
                Evidence(
                    source_type="rag_child",
                    title=metadata.get("file_name", metadata.get("file_path", "local_child_chunk")),
                    content=node.node.text,
                    score=float(node.score) if node.score is not None else None,
                    metadata=metadata,
                )
            )
        return evidence

    def retrieve_parent_chunks(self, child_evidence: list[Evidence]) -> list[Evidence]:
        if not self.parent_store_path.exists():
            return []

        child_parent_map = self._load_json(self.child_parent_map_path)
        parent_store = self._load_json(self.parent_store_path)
        parent_ids: list[str] = []
        for item in child_evidence:
            child_id = item.metadata.get("node_id")
            parent_id = item.metadata.get("parent_id") or child_parent_map.get(child_id)
            if parent_id and parent_id not in parent_ids:
                parent_ids.append(parent_id)

        parents: list[Evidence] = []
        for parent_id in parent_ids:
            payload = parent_store.get(parent_id)
            if not payload:
                continue
            parents.append(
                Evidence(
                    source_type="rag_parent",
                    title=payload["metadata"].get("file_name", payload["metadata"].get("file_path", "local_parent_chunk")),
                    content=payload["content"],
                    metadata=payload["metadata"],
                )
            )
        return parents

    def _persist_parent_store(self, parent_nodes) -> None:
        payload: dict[str, dict] = {}
        for node in parent_nodes:
            metadata = dict(node.metadata or {})
            metadata["node_id"] = node.node_id
            payload[node.node_id] = {
                "content": node.text,
                "metadata": metadata,
            }
        self.parent_store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _persist_child_parent_map(self, leaf_nodes) -> None:
        payload: dict[str, str] = {}
        for node in leaf_nodes:
            parent_id = self._extract_parent_id(node)
            if parent_id:
                payload[node.node_id] = parent_id
        self.child_parent_map_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _extract_parent_id(node) -> str | None:
        relationships = getattr(node, "relationships", {}) or {}
        parent_info = relationships.get(NodeRelationship.PARENT)
        return getattr(parent_info, "node_id", None)

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))
