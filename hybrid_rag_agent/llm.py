from __future__ import annotations

import json
from typing import Any, TypeVar

import httpx
from litellm import completion
from pydantic import BaseModel

from hybrid_rag_agent.config.schema import AppConfig

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self, config: AppConfig):
        self.config = config

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if self.config.llm.provider == "ollama":
            return self._complete_with_ollama(system_prompt, user_prompt)

        response = completion(
            **self._build_completion_kwargs(),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
        prompt = (
            f"{user_prompt}\n\n"
            "Return JSON only. Do not wrap it in markdown. "
            f"Follow this schema shape exactly: {json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )
        raw = self.complete(system_prompt, prompt)
        try:
            return schema.model_validate_json(raw)
        except Exception:
            return schema.model_validate(json.loads(self._extract_json(raw)))

    @staticmethod
    def _extract_json(text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found in model response.")
        return text[start : end + 1]

    def _complete_with_ollama(self, system_prompt: str, user_prompt: str) -> str:
        llm = self.config.llm
        base_url = (self._resolve_api_base() or "http://localhost:11434").rstrip("/")
        payload: dict[str, Any] = {
            "model": llm.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": llm.temperature,
            },
        }
        if llm.max_tokens is not None:
            payload["options"]["num_predict"] = llm.max_tokens

        with httpx.Client(timeout=llm.timeout, headers=llm.extra_headers or None) as client:
            response = client.post(f"{base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("message", {})
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("Invalid Ollama chat response: missing message.content")
        return content

    def _build_completion_kwargs(self) -> dict[str, Any]:
        llm = self.config.llm
        kwargs: dict[str, Any] = {
            "model": self._resolve_model_name(),
            "temperature": llm.temperature,
            "timeout": llm.timeout,
        }
        if llm.max_tokens is not None:
            kwargs["max_tokens"] = llm.max_tokens
        if llm.api_key:
            kwargs["api_key"] = llm.api_key
        if self._resolve_api_base():
            kwargs["api_base"] = self._resolve_api_base()
        if llm.extra_headers:
            kwargs["extra_headers"] = llm.extra_headers
        return kwargs

    def _resolve_model_name(self) -> str:
        llm = self.config.llm
        if llm.provider == "ollama":
            return llm.model if llm.model.startswith("ollama/") else f"ollama/{llm.model}"
        if llm.provider in {"zhipu", "custom_openai"}:
            return llm.model if llm.model.startswith("openai/") else f"openai/{llm.model}"
        return llm.model

    def _resolve_api_base(self) -> str | None:
        llm = self.config.llm
        if llm.api_base:
            return llm.api_base
        if llm.provider == "zhipu":
            return "https://open.bigmodel.cn/api/paas/v4/"
        if llm.provider == "ollama":
            return "http://localhost:11434"
        return None
