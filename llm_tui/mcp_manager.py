"""MCP (Model Context Protocol) client manager.

Spawns one stdio subprocess per server declared in ``mcp.json`` and exposes
their tools as a single flat list in OpenAI ``tools`` schema. Tool names are
prefixed with ``<server>__`` so we can route calls back to the right server.

If ``mcp.json`` is missing, malformed, or the ``mcp`` package isn't installed,
the manager simply stays empty and the rest of the app keeps working.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(value: str) -> str:
    return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


def _resolve_command(cmd: str) -> str:
    """Resolve `npx`, `uvx` etc. to their full path. On Windows this picks up
    the `.cmd` shim so asyncio.create_subprocess_exec works."""
    found = shutil.which(cmd)
    return found or cmd


class MCPManager:
    def __init__(self, config_path: str = "mcp.json") -> None:
        self.config_path = Path(config_path)
        self.tools: List[dict] = []  # OpenAI-format function tools
        self.errors: List[str] = []
        self._sessions: Dict[str, Any] = {}  # server name -> ClientSession
        self._routes: Dict[str, Tuple[str, str]] = {}  # oai_name -> (server, tool_name)
        self._stack: Optional[AsyncExitStack] = None

    @property
    def enabled(self) -> bool:
        return bool(self._sessions)

    @property
    def server_count(self) -> int:
        return len(self._sessions)

    async def start(self) -> None:
        if not self.config_path.exists():
            return
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            self.errors.append("mcp package not installed; run: pip install mcp")
            return

        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as e:
            self.errors.append(f"failed to parse {self.config_path}: {e}")
            return

        servers = cfg.get("mcpServers", {}) or {}
        if not servers:
            return

        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        for name, spec in servers.items():
            if not isinstance(spec, dict) or spec.get("disabled"):
                continue
            if "url" in spec:
                self.errors.append(f"{name}: HTTP/SSE transport not supported yet")
                continue
            command = spec.get("command")
            if not command:
                self.errors.append(f"{name}: missing 'command'")
                continue
            args = [_expand(str(a)) for a in spec.get("args", [])]
            env_overrides = {k: _expand(str(v)) for k, v in (spec.get("env") or {}).items()}
            env = {**os.environ, **env_overrides}

            try:
                params = StdioServerParameters(
                    command=_resolve_command(command),
                    args=args,
                    env=env,
                )
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                tools_resp = await session.list_tools()
            except Exception as e:
                self.errors.append(f"{name}: {type(e).__name__}: {e}")
                continue

            self._sessions[name] = session
            for t in tools_resp.tools:
                oai_name = f"{name}__{t.name}"[:64]
                # Sanitize for OpenAI tool-name regex ^[a-zA-Z0-9_-]+$
                oai_name = re.sub(r"[^a-zA-Z0-9_-]", "_", oai_name)
                self._routes[oai_name] = (name, t.name)
                schema = t.inputSchema or {"type": "object", "properties": {}}
                self.tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": oai_name,
                            "description": (t.description or "")[:1024],
                            "parameters": schema,
                        },
                    }
                )

    async def call(self, oai_name: str, args: Dict[str, Any]) -> str:
        if oai_name not in self._routes:
            return f"[error] unknown tool: {oai_name}"
        server, tool = self._routes[oai_name]
        session = self._sessions[server]
        try:
            result = await session.call_tool(tool, args)
        except Exception as e:
            return f"[tool error] {type(e).__name__}: {e}"

        parts: List[str] = []
        for c in getattr(result, "content", []) or []:
            text = getattr(c, "text", None)
            if text:
                parts.append(text)
            else:
                # ImageContent / EmbeddedResource — show a placeholder
                parts.append(f"[{type(c).__name__}]")
        out = "\n".join(parts).strip() or "[no content]"
        if getattr(result, "isError", False):
            out = f"[tool reported error] {out}"
        # Truncate to avoid blowing the context window.
        if len(out) > 8000:
            out = out[:8000] + "\n…[truncated]"
        return out

    def describe_route(self, oai_name: str) -> str:
        if oai_name in self._routes:
            server, tool = self._routes[oai_name]
            return f"{server}.{tool}"
        return oai_name

    async def stop(self) -> None:
        if self._stack is not None:
            try:
                await self._stack.__aexit__(None, None, None)
            except Exception as e:
                print(f"[mcp] shutdown error: {e}", file=sys.stderr)
            self._stack = None
        self._sessions.clear()
        self._routes.clear()
        self.tools.clear()
