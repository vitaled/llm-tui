"""LLM Chat TUI built with Textual."""
from __future__ import annotations

import json
from typing import Dict, Optional

from dotenv import load_dotenv
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
)

from .llm import generate_title, get_model, stream_reply
from .mcp_manager import MCPManager
from .storage import Chat, Message, delete_chat, list_chats, load_chat, save_chat


class ChatListItem(ListItem):
    def __init__(self, chat: Chat) -> None:
        super().__init__(Label(chat.title))
        self.chat_id = chat.id
        self.chat_title = chat.title


class MessageView(Static):
    """A single chat message bubble (header + body)."""

    def __init__(self, role: str, content: str = "") -> None:
        super().__init__()
        self.role = role
        self._content = content

    def compose(self) -> ComposeResult:
        label = "You" if self.role == "user" else "Assistant"
        css = "msg-user" if self.role == "user" else "msg-assistant"
        yield Label(label, classes=css)
        self.body = Static(self._content or " ", classes="msg-body")
        yield self.body

    def append_text(self, text: str) -> None:
        self._content += text
        self.body.update(self._content or " ")

    @property
    def content(self) -> str:
        return self._content


class ToolView(Static):
    """A tool-call bubble showing name, args and (live) result."""

    def __init__(self, name: str, raw_args: str) -> None:
        super().__init__()
        self.tool_name = name
        self.raw_args = raw_args

    def compose(self) -> ComposeResult:
        yield Label(f"🔧 {self.tool_name}", classes="tool-head")
        # Pretty-print args if JSON
        pretty = self.raw_args
        try:
            pretty = json.dumps(json.loads(self.raw_args or "{}"), ensure_ascii=False)
        except Exception:
            pass
        if len(pretty) > 200:
            pretty = pretty[:200] + "…"
        yield Static(f"args: {pretty}", classes="tool-args")
        self.result_widget = Static("[dim]running…[/]", classes="tool-result")
        yield self.result_widget

    def set_result(self, text: str) -> None:
        preview = text.strip()
        if len(preview) > 600:
            preview = preview[:600] + "\n…[truncated]"
        # Escape Textual markup brackets to avoid render errors.
        preview = preview.replace("[", r"\[")
        self.result_widget.update(preview or "[dim](empty)[/]")


class LLMChatApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "LLM TUI"

    BINDINGS = [
        Binding("ctrl+n", "new_chat", "New chat"),
        Binding("ctrl+d", "delete_chat", "Delete chat"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.current: Optional[Chat] = None
        self._streaming = False
        self.mcp = MCPManager()

    # ---------- layout ----------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="sidebar"):
                yield Label("Chats", id="sidebar-title")
                yield Button("+ New chat", id="new-chat-btn", variant="primary")
                yield ListView(id="chat-list")
            with Vertical(id="main"):
                yield VerticalScroll(id="messages")
                with Vertical(id="input-area"):
                    yield Input(placeholder="Type a message and press Enter…", id="prompt")
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = f"model: {get_model()} | mcp: starting…"
        self.refresh_chat_list(select_first=True)
        self.query_one("#prompt", Input).focus()
        self._init_mcp()

    @work(exclusive=True)
    async def _init_mcp(self) -> None:
        await self.mcp.start()
        n_tools = len(self.mcp.tools)
        if self.mcp.enabled:
            status = f"mcp: {self.mcp.server_count} server(s), {n_tools} tool(s)"
        elif self.mcp.errors:
            status = f"mcp: off ({self.mcp.errors[0]})"
        else:
            status = "mcp: off"
        self.sub_title = f"model: {get_model()} | {status}"
        for err in self.mcp.errors[:3]:
            self.notify(f"MCP: {err}", severity="warning", timeout=8)

    async def on_unmount(self) -> None:
        await self.mcp.stop()

    # ---------- chat list ----------
    def refresh_chat_list(self, select_first: bool = False) -> None:
        lv = self.query_one("#chat-list", ListView)
        lv.clear()
        chats = list_chats()
        for c in chats:
            lv.append(ChatListItem(c))
        if select_first and chats:
            lv.index = 0
            self.load_chat_by_id(chats[0].id)
        elif not chats:
            self.current = None
            self.render_messages()

    def load_chat_by_id(self, chat_id: str) -> None:
        self.current = load_chat(chat_id)
        self.render_messages()

    @on(ListView.Selected, "#chat-list")
    def _on_chat_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, ChatListItem):
            self.load_chat_by_id(item.chat_id)

    # ---------- buttons / actions ----------
    @on(Button.Pressed, "#new-chat-btn")
    def _on_new_chat_btn(self) -> None:
        self.action_new_chat()

    def action_new_chat(self) -> None:
        chat = Chat.new(title="New chat")
        save_chat(chat)
        self.current = chat
        self.refresh_chat_list()
        self._reselect_current()
        self.render_messages()
        self.query_one("#prompt", Input).focus()

    def action_delete_chat(self) -> None:
        if not self.current:
            return
        delete_chat(self.current.id)
        self.current = None
        self.refresh_chat_list(select_first=True)

    def _reselect_current(self) -> None:
        if not self.current:
            return
        lv = self.query_one("#chat-list", ListView)
        for i, child in enumerate(lv.children):
            if isinstance(child, ChatListItem) and child.chat_id == self.current.id:
                lv.index = i
                break

    # ---------- rendering ----------
    def render_messages(self) -> None:
        container = self.query_one("#messages", VerticalScroll)
        container.remove_children()
        if not self.current:
            container.mount(Static("[dim]No chat selected. Press Ctrl+N for a new chat.[/]"))
            return
        if not self.current.messages:
            container.mount(Static("[dim]Empty chat. Type a message below to begin.[/]"))
            return
        for m in self.current.messages:
            if m.role == "system":
                continue
            container.mount(MessageView(m.role, m.content))
        container.scroll_end(animate=False)

    # ---------- sending ----------
    @on(Input.Submitted, "#prompt")
    def _on_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text or self._streaming:
            return
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""

        if self.current is None:
            self.current = Chat.new(title=text[:40])
        elif self.current.title == "New chat":
            self.current.title = text[:40]

        self.current.messages.append(Message(role="user", content=text))
        save_chat(self.current)

        container = self.query_one("#messages", VerticalScroll)
        if len(self.current.messages) == 1:
            container.remove_children()
        container.mount(MessageView("user", text))
        container.scroll_end(animate=False)

        self.refresh_chat_list()
        self._reselect_current()

        self.stream_response()

    @work(exclusive=True)
    async def stream_response(self) -> None:
        assert self.current is not None
        self._streaming = True
        container = self.query_one("#messages", VerticalScroll)

        current_view: Optional[MessageView] = None
        tool_views: Dict[str, ToolView] = {}
        full_text = ""

        tools = self.mcp.tools if self.mcp.enabled else None
        call_tool = self.mcp.call if self.mcp.enabled else None

        try:
            async for ev in stream_reply(self.current.messages, tools=tools, call_tool=call_tool):
                kind = ev["type"]
                if kind == "text":
                    if current_view is None:
                        current_view = MessageView("assistant", "")
                        container.mount(current_view)
                    current_view.append_text(ev["delta"])
                    full_text += ev["delta"]
                elif kind == "tool_call_start":
                    # Next text delta will create a fresh assistant bubble.
                    current_view = None
                    pretty_name = self.mcp.describe_route(ev["name"])
                    tv = ToolView(pretty_name, ev["arguments"])
                    container.mount(tv)
                    tool_views[ev["id"]] = tv
                elif kind == "tool_call_end":
                    tv = tool_views.get(ev["id"])
                    if tv is not None:
                        tv.set_result(ev["result"])
                container.scroll_end(animate=False)
        except Exception as exc:  # surface errors in the chat itself
            err = f"\n\n[red][error] {exc}[/]"
            if current_view is None:
                current_view = MessageView("assistant", "")
                container.mount(current_view)
            current_view.append_text(err)
            full_text += err
        finally:
            self.current.messages.append(Message(role="assistant", content=full_text))
            save_chat(self.current)
            self._streaming = False
            if (
                self.current is not None
                and not self.current.title_generated
                and len([m for m in self.current.messages if m.role == "user"]) >= 1
                and full_text.strip()
            ):
                self.generate_chat_title(self.current.id)

    @work(exclusive=False)
    async def generate_chat_title(self, chat_id: str) -> None:
        chat = self.current if self.current and self.current.id == chat_id else load_chat(chat_id)
        user_msg = next((m.content for m in chat.messages if m.role == "user"), "")
        assistant_msg = next(
            (m.content for m in reversed(chat.messages) if m.role == "assistant"), ""
        )
        if not user_msg:
            return
        try:
            title = await generate_title(user_msg, assistant_msg)
        except Exception:
            return
        if not title:
            return
        chat.title = title
        chat.title_generated = True
        save_chat(chat)
        if self.current and self.current.id == chat.id:
            self.current.title = title
            self.current.title_generated = True
        self.refresh_chat_list()
        self._reselect_current()


def main() -> None:
    load_dotenv()
    LLMChatApp().run()


if __name__ == "__main__":
    main()
