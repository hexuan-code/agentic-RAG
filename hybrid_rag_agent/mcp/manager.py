from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from typing import Any

import httpx

from hybrid_rag_agent.config.schema import MCPServerConfig


class MCPManager:
    def __init__(self, servers: dict[str, MCPServerConfig]):
        self.servers = servers
        self.stack: AsyncExitStack | None = None
        self.sessions: dict[str, Any] = {}
        self.tools: dict[str, tuple[str, str]] = {}

    async def connect(self) -> None:
        if self.stack is not None:
            return

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamable_http_client

        self.stack = AsyncExitStack()
        await self.stack.__aenter__()

        for name, cfg in self.servers.items():
            transport = cfg.type or ("stdio" if cfg.command else "streamableHttp")
            if transport == "stdio":
                params = StdioServerParameters(command=cfg.command, args=cfg.args, env=cfg.env or None)
                read, write = await self.stack.enter_async_context(stdio_client(params))
            elif transport == "sse":
                read, write = await self.stack.enter_async_context(sse_client(cfg.url))
            else:
                http_client = await self.stack.enter_async_context(
                    httpx.AsyncClient(headers=cfg.headers or None, timeout=None, follow_redirects=True)
                )
                read, write, _ = await self.stack.enter_async_context(
                    streamable_http_client(cfg.url, http_client=http_client)
                )

            session = await self.stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.sessions[name] = session

            tool_defs = await session.list_tools()
            enabled = set(cfg.enabled_tools)
            allow_all = "*" in enabled
            for tool in tool_defs.tools:
                if allow_all or tool.name in enabled:
                    self.tools[f"{name}.{tool.name}"] = (name, tool.name)

    async def close(self) -> None:
        if self.stack is not None:
            await self.stack.aclose()
            self.stack = None
            self.sessions.clear()
            self.tools.clear()

    async def call_tool(self, dotted_name: str, arguments: dict[str, Any]) -> str:
        from mcp import types

        if dotted_name not in self.tools:
            raise KeyError(f"MCP tool not found: {dotted_name}")
        server_name, tool_name = self.tools[dotted_name]
        session = self.sessions[server_name]
        result = await session.call_tool(tool_name, arguments=arguments)
        parts: list[str] = []
        for block in result.content:
            if isinstance(block, types.TextContent):
                parts.append(block.text)
            else:
                parts.append(str(block))
        return "\n".join(parts).strip()

    def list_tools(self) -> list[str]:
        return sorted(self.tools.keys())

    def find_tool(self, server_name: str, suffixes: list[str]) -> str | None:
        candidates = [name for name in self.tools if name.startswith(f"{server_name}.")]
        for suffix in suffixes:
            for name in candidates:
                if name.endswith(f".{suffix}"):
                    return name
        return None

    def call_tool_sync(self, dotted_name: str, arguments: dict[str, Any]) -> str:
        return asyncio.run(self.call_tool(dotted_name, arguments))
