from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class AppBaseModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


class LLMConfig(AppBaseModel):
    provider: Literal["openai", "zhipu", "ollama", "custom_openai"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    api_key: str = Field(default="", alias="apiKey")
    api_base: str = Field(default="", alias="apiBase")
    max_tokens: int | None = Field(default=None, alias="maxTokens")
    timeout: float = 60.0
    extra_headers: dict[str, str] = Field(default_factory=dict, alias="extraHeaders")


class EmbeddingsConfig(AppBaseModel):
    provider: Literal["openai", "zhipu", "huggingface", "ollama"] = "openai"
    model: str = "text-embedding-3-small"
    api_key: str = Field(default="", alias="apiKey")
    api_base: str = Field(default="", alias="apiBase")
    timeout: float = 60.0
    extra_headers: dict[str, str] = Field(default_factory=dict, alias="extraHeaders")


class WorkspaceConfig(AppBaseModel):
    root_dir: str = "workspace"
    data_dir: str = "workspace/data"
    index_dir: str = "workspace/knowledge/index"
    skills_dir: str = "workspace/skills"
    history_dir: str = "workspace/history"


class RagConfig(AppBaseModel):
    top_k: int = 5
    chunk_size: int = 700
    chunk_overlap: int = 80
    parent_chunk_size: int = 1400
    child_chunk_size: int = 350
    context_compress_threshold_chars: int = 12000


class AgentConfig(AppBaseModel):
    max_web_results: int = 5
    prefer_web_for_freshness: bool = True
    always_enabled_skills: list[str] = Field(default_factory=list)


class MCPServerConfig(AppBaseModel):
    type: Literal["stdio", "sse", "streamableHttp"] | None = None
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    enabled_tools: list[str] = Field(default_factory=lambda: ["*"], alias="enabledTools")
    tool_timeout: int = Field(default=30, alias="toolTimeout")


class ToolsConfig(AppBaseModel):
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict, alias="mcpServers")


class AppConfig(AppBaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        cls._load_dotenv_files(path)
        config_path = Path(path or os.environ.get("HYBRID_RAG_AGENT_CONFIG", "agent.yaml")).expanduser().resolve()
        raw = {}
        if config_path.exists():
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        config = cls.model_validate(raw)
        config.normalize_paths(config_path.parent)
        config.apply_env_overrides()
        return config

    def normalize_paths(self, base_dir: Path) -> None:
        for field_name in ("root_dir", "data_dir", "index_dir", "skills_dir", "history_dir"):
            raw = getattr(self.workspace, field_name)
            raw_path = Path(raw).expanduser()
            if not raw_path.is_absolute():
                setattr(self.workspace, field_name, str((base_dir / raw_path).resolve()))
            else:
                setattr(self.workspace, field_name, str(raw_path.resolve()))

    def apply_env_overrides(self) -> None:
        self.llm.api_key = self._coalesce_env(
            self.llm.api_key,
            ["HYBRID_RAG_AGENT_API_KEY", "OPENAI_API_KEY", "ZHIPUAI_API_KEY"],
        )
        self.llm.api_base = self._coalesce_env(
            self._expand_env_text(self.llm.api_base),
            ["HYBRID_RAG_AGENT_API_BASE", "OPENAI_API_BASE", "OLLAMA_API_BASE", "ZHIPUAI_API_BASE"],
        )
        self.llm.extra_headers = {key: self._expand_env_text(value) for key, value in self.llm.extra_headers.items()}

        self.embeddings.api_key = self._coalesce_env(
            self.embeddings.api_key,
            ["HYBRID_RAG_AGENT_EMBEDDINGS_API_KEY", "OPENAI_API_KEY", "ZHIPUAI_API_KEY"],
        )
        self.embeddings.api_base = self._coalesce_env(
            self._expand_env_text(self.embeddings.api_base),
            ["HYBRID_RAG_AGENT_EMBEDDINGS_API_BASE", "OPENAI_API_BASE", "OLLAMA_API_BASE", "ZHIPUAI_API_BASE"],
        )
        self.embeddings.extra_headers = {
            key: self._expand_env_text(value) for key, value in self.embeddings.extra_headers.items()
        }

        for server in self.tools.mcp_servers.values():
            server.command = self._expand_env_text(server.command)
            server.args = [self._expand_env_text(arg) for arg in server.args]
            server.url = self._expand_env_text(server.url)
            server.headers = {key: self._expand_env_text(value) for key, value in server.headers.items()}
            server.env = {key: self._expand_env_text(value) for key, value in server.env.items()}
            if "{FIRECRAWL_API_KEY}" in server.url:
                api_key = os.environ.get("FIRECRAWL_API_KEY", "")
                server.url = server.url.replace("{FIRECRAWL_API_KEY}", api_key)
            firecrawl_api_url = os.environ.get("FIRECRAWL_API_URL")
            if firecrawl_api_url:
                server.env.setdefault("FIRECRAWL_API_URL", firecrawl_api_url)

    def resolve_path(self, raw_path: str) -> Path:
        return Path(raw_path).expanduser().resolve()

    @staticmethod
    def _expand_env_text(value: str) -> str:
        pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
        return pattern.sub(lambda match: os.environ.get(match.group(1), ""), value)

    @staticmethod
    def _coalesce_env(current_value: str, env_names: list[str]) -> str:
        if current_value:
            return current_value
        for env_name in env_names:
            value = os.environ.get(env_name)
            if value:
                return value
        return current_value

    @staticmethod
    def _load_dotenv_files(path: str | Path | None) -> None:
        candidates: list[Path] = []
        if path is not None:
            candidates.append(Path(path).expanduser().resolve().parent / ".env")

        cwd = Path.cwd().resolve()
        candidates.append(cwd / ".env")
        candidates.append(Path(__file__).resolve().parents[2] / ".env")

        seen: set[Path] = set()
        for dotenv_path in candidates:
            if dotenv_path in seen:
                continue
            seen.add(dotenv_path)
            if dotenv_path.exists():
                load_dotenv(dotenv_path=dotenv_path, override=False)
