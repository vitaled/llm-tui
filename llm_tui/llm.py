"""Async streaming wrapper around an OpenAI-compatible chat completions API.

Supports three backends, selected by env vars:

1. Azure OpenAI / Azure AI Foundry (Azure OpenAI deployment):
   set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT,
   and optionally AZURE_OPENAI_API_VERSION (defaults to 2024-10-21).

2. Azure AI Foundry serverless / other OpenAI-compatible providers
   (Ollama, LM Studio, vLLM, OpenAI itself):
   set OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL.

3. Plain OpenAI: just set OPENAI_API_KEY (and optionally OPENAI_MODEL).

``stream_reply`` yields typed events to support an MCP-style tool-calling loop:

    {"type": "text", "delta": "..."}
    {"type": "tool_call_start", "id": "...", "name": "...", "arguments": "..."}
    {"type": "tool_call_end",   "id": "...", "result": "..."}
"""
from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Union

from openai import AsyncAzureOpenAI, AsyncOpenAI

from .storage import Message


def _is_azure() -> bool:
    return bool(os.getenv("AZURE_OPENAI_ENDPOINT"))


def get_client() -> Union[AsyncOpenAI, AsyncAzureOpenAI]:
    if _is_azure():
        return AsyncAzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "missing"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
    return AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY", "missing"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )


def get_model() -> str:
    if _is_azure():
        # For AzureOpenAI, "model" is the deployment name.
        return os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


ToolFn = Callable[[str, Dict[str, Any]], Awaitable[str]]

MAX_TOOL_ROUNDS = 6


async def stream_reply(
    messages: List[Message],
    tools: Optional[List[dict]] = None,
    call_tool: Optional[ToolFn] = None,
) -> AsyncIterator[dict]:
    """Stream the model reply, transparently handling tool calls.

    Yields event dicts (see module docstring). If ``tools`` is empty or
    ``call_tool`` is None, behaves like a plain streaming call.
    """
    client = get_client()
    payload: List[dict] = [{"role": m.role, "content": m.content} for m in messages]
    use_tools = bool(tools) and call_tool is not None
    extra: dict = {"tools": tools, "tool_choice": "auto"} if use_tools else {}

    for _round in range(MAX_TOOL_ROUNDS):
        stream = await client.chat.completions.create(
            model=get_model(),
            messages=payload,
            stream=True,
            **extra,
        )

        text_full = ""
        # index -> partial tool call accumulator
        tcalls: Dict[int, Dict[str, str]] = {}
        finish: Optional[str] = None

        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta

            content = getattr(delta, "content", None)
            if content:
                text_full += content
                yield {"type": "text", "delta": content}

            dtcs = getattr(delta, "tool_calls", None)
            if dtcs:
                for tc in dtcs:
                    cur = tcalls.setdefault(
                        tc.index, {"id": "", "name": "", "arguments": ""}
                    )
                    if getattr(tc, "id", None):
                        cur["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            cur["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            cur["arguments"] += fn.arguments

            if choice.finish_reason:
                finish = choice.finish_reason

        if finish != "tool_calls" or not tcalls or not use_tools:
            return

        # Record the assistant message that requested the tools.
        assistant_msg: dict = {
            "role": "assistant",
            "content": text_full or None,
            "tool_calls": [
                {
                    "id": tc["id"] or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"] or "{}",
                    },
                }
                for i, tc in sorted(tcalls.items())
            ],
        }
        payload.append(assistant_msg)

        # Execute each tool call, yield UI events, append tool result message.
        for tc_msg in assistant_msg["tool_calls"]:
            cid = tc_msg["id"]
            name = tc_msg["function"]["name"]
            raw_args = tc_msg["function"]["arguments"]
            yield {
                "type": "tool_call_start",
                "id": cid,
                "name": name,
                "arguments": raw_args,
            }
            try:
                args = json.loads(raw_args or "{}")
            except json.JSONDecodeError as e:
                result = f"[arguments JSON error] {e}"
            else:
                assert call_tool is not None
                try:
                    result = await call_tool(name, args)
                except Exception as e:  # noqa: BLE001
                    result = f"[tool error] {type(e).__name__}: {e}"

            yield {"type": "tool_call_end", "id": cid, "result": result}
            payload.append(
                {"role": "tool", "tool_call_id": cid, "content": result}
            )
        # loop to let the model continue with the tool results

    yield {"type": "text", "delta": "\n[stopped: max tool rounds reached]"}


async def generate_title(user_msg: str, assistant_msg: str) -> str:
    """Ask the model for a short title summarising the conversation so far."""
    client = get_client()
    prompt = (
        "Summarise the following chat in a short title of at most 6 words. "
        "Reply with the title only, no quotes, no punctuation at the end, "
        "in the same language as the user's message.\n\n"
        f"User: {user_msg}\nAssistant: {assistant_msg}"
    )
    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "user", "content": prompt}],
        max_tokens=20,
        temperature=0.3,
    )
    title = (resp.choices[0].message.content or "").strip().strip('"').strip("'")
    title = title.splitlines()[0] if title else ""
    return title[:60] or "New chat"
