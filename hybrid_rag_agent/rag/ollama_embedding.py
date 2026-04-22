from __future__ import annotations

from typing import Any

import httpx
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import Field, PrivateAttr


class OllamaEmbedding(BaseEmbedding):
    base_url: str = Field(default="http://localhost:11434")
    model_name: str = Field(default="nomic-embed-text")
    timeout: float = Field(default=60.0)
    extra_headers: dict[str, str] = Field(default_factory=dict)

    _client: httpx.Client = PrivateAttr()

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self._client = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            timeout=self.timeout,
            headers=self.extra_headers or None,
        )

    @classmethod
    def class_name(cls) -> str:
        return "OllamaEmbedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._request_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._request_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._request_embedding(text)

    def _request_embedding(self, prompt: str) -> list[float]:
        response = self._client.post(
            "/api/embeddings",
            json={"model": self.model_name, "prompt": prompt},
        )
        response.raise_for_status()
        payload = response.json()
        embedding = payload.get("embedding")
        if not isinstance(embedding, list):
            raise ValueError("Invalid Ollama embedding response.")
        return embedding
