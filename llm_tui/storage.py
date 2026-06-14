"""Chat history persistence: each chat is a JSON file under ./chats/."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List

CHATS_DIR = Path("chats")


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str


@dataclass
class Chat:
    id: str
    title: str
    created_at: float
    updated_at: float
    messages: List[Message] = field(default_factory=list)
    title_generated: bool = False

    @staticmethod
    def new(title: str = "New chat") -> "Chat":
        now = time.time()
        return Chat(id=uuid.uuid4().hex[:12], title=title, created_at=now, updated_at=now)

    def path(self) -> Path:
        return CHATS_DIR / f"{self.id}.json"

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Chat":
        msgs = [Message(**m) for m in d.get("messages", [])]
        return Chat(
            id=d["id"],
            title=d.get("title", "Untitled"),
            created_at=d.get("created_at", time.time()),
            updated_at=d.get("updated_at", time.time()),
            messages=msgs,
            title_generated=d.get("title_generated", False),
        )


def ensure_dir() -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)


def save_chat(chat: Chat) -> None:
    ensure_dir()
    chat.updated_at = time.time()
    chat.path().write_text(json.dumps(chat.to_dict(), indent=2), encoding="utf-8")


def load_chat(chat_id: str) -> Chat:
    path = CHATS_DIR / f"{chat_id}.json"
    return Chat.from_dict(json.loads(path.read_text(encoding="utf-8")))


def list_chats() -> List[Chat]:
    ensure_dir()
    chats: List[Chat] = []
    for p in CHATS_DIR.glob("*.json"):
        try:
            chats.append(Chat.from_dict(json.loads(p.read_text(encoding="utf-8"))))
        except Exception:
            continue
    chats.sort(key=lambda c: c.updated_at, reverse=True)
    return chats


def delete_chat(chat_id: str) -> None:
    path = CHATS_DIR / f"{chat_id}.json"
    if path.exists():
        path.unlink()
