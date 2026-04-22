# Hybrid RAG Agent

`hybrid-rag-agent` is a standalone project built in this repository to combine:

- `agentic-rag-for-dummies-main` style retrieval reasoning
- `nanobot-main` style extensibility for MCP and Skills
- `LlamaIndex` as the RAG engine
- `Firecrawl MCP` as the live web retrieval tool

## What It Does

The agent answers a question by deciding whether to use:

- `RAG`: local indexed knowledge only
- `WEB`: live web search only
- `BOTH`: local knowledge plus live web evidence

Then it merges all retrieved evidence and asks the model to produce one final answer with a short sources section.

The current RAG pipeline is built as:

- `LangGraph` main workflow
- `LlamaIndex` hierarchical parent/child retrieval
- `Firecrawl MCP` live web search fallback
- `Skill` auto discovery and prompt injection

## Project Layout

```text
hybrid-rag-agent/
  agent.yaml
  .env.example
  .deps/
  hybrid_rag_agent/
  workspace/
    data/
    knowledge/
    skills/
```

## Already Prepared

This project already includes:

- persisted project-local dependency folder support through `.deps`
- `.deps` is opt-in only; set `HYBRID_RAG_AGENT_USE_LOCAL_DEPS=1` if you explicitly want to use it
- Firecrawl MCP configuration in `agent.yaml`
- built-in skill loading
- downloaded open-source skill: `workspace/skills/self-improving-agent`
- GitHub skill installer for future external skills

## Quick Start

1. Fill in environment variables in `.env.example`.
2. Put your local documents into `workspace/data`.
3. Build the local index:

```bash
python -m hybrid_rag_agent.cli.main ingest
```

If you changed the chunking or retrieval logic, run `ingest` again so the hierarchical parent/child index is rebuilt.

4. Ask a question:

```bash
python -m hybrid_rag_agent.cli.main ask "总结知识库内容，并补充今天网上最新的相关信息" --skill self-improving-agent
```

## Model Providers

The project now supports these LLM providers:

- `openai`
- `zhipu`
- `ollama`
- `custom_openai`

And these embedding providers:

- `openai`
- `zhipu`
- `huggingface`
- `ollama`

### Zhipu Example

```yaml
llm:
  provider: zhipu
  model: glm-4-flash
  temperature: 0.1

embeddings:
  provider: zhipu
  model: embedding-3
```

Set:

```bash
set ZHIPUAI_API_KEY=your_key
```

### Ollama Example

```yaml
llm:
  provider: ollama
  model: qwen2.5:7b
  apiBase: http://localhost:11434

embeddings:
  provider: ollama
  model: nomic-embed-text
  apiBase: http://localhost:11434
```

If you prefer, you can also use Ollama for the chat model and `huggingface` for embeddings.

## Firecrawl MCP

The default config now uses the `npx firecrawl-mcp` stdio style:

```yaml
tools:
  mcpServers:
    firecrawl-mcp:
      command: npx
      args: ["-y", "firecrawl-mcp"]
      env:
        FIRECRAWL_API_KEY: ${FIRECRAWL_API_KEY}
```

这和你贴的 JSON 配置是同一种加载方式。设置好 `FIRECRAWL_API_KEY` 后，可以验证 MCP 连接：

```bash
python -m hybrid_rag_agent.cli.main list-mcp-tools
```

## Install More Skills

Install a GitHub-hosted skill into `workspace/skills`:

```bash
python -m hybrid_rag_agent.cli.main install-skill-github --repo zhaono1/agent-playbook --path skills/self-improving-agent
```

Install a manually downloaded skill folder:

```bash
python -m hybrid_rag_agent.cli.main install-skill path\to\skill-folder
```
# agentic-RAG
