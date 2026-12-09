"""Saving and loading conversations.

Each conversation is one JSON file in data/conversations/<id>.json, so chats
survive a restart and can be reopened from the sidebar. Every conversation
has its own message list, which is what keeps conversations separate: a new
chat starts with an empty list and never sees another chat's messages.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ID_PATTERN = re.compile(r"^[a-f0-9]{12}$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Conversation:
    id: str
    model: str
    system_prompt: str
    settings: dict
    title: str = "New chat"
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    messages: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "model": self.model,
            "updated_at": self.updated_at,
            "message_count": len(self.messages),
        }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Conversation":
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


class ConversationStore:
    """Thread-safe store backed by one JSON file per conversation."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict = {}
        self._load_all()

    # ---- helpers -----------------------------------------------------
    @staticmethod
    def is_valid_id(conversation_id: str) -> bool:
        # Only accept our own id format. This also blocks path tricks such as "../x".
        return bool(ID_PATTERN.match(conversation_id or ""))

    def _path(self, conversation_id: str) -> Path:
        return self.directory / f"{conversation_id}.json"

    def _load_all(self) -> None:
        for path in self.directory.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                conversation = Conversation.from_dict(data)
                if self.is_valid_id(conversation.id):
                    self._cache[conversation.id] = conversation
            except (OSError, ValueError, TypeError):
                # A damaged file is skipped instead of crashing the app.
                continue

    # ---- public API --------------------------------------------------
    def create(self, model: str, system_prompt: str, settings: dict) -> Conversation:
        conversation = Conversation(
            id=uuid.uuid4().hex[:12],
            model=model,
            system_prompt=system_prompt,
            settings=dict(settings),
        )
        self.save(conversation)
        return conversation

    def get(self, conversation_id: str):
        if not self.is_valid_id(conversation_id):
            return None
        with self._lock:
            return self._cache.get(conversation_id)

    def list(self) -> list:
        with self._lock:
            items = [c.summary() for c in self._cache.values()]
        return sorted(items, key=lambda item: item["updated_at"], reverse=True)

    def save(self, conversation: Conversation) -> None:
        conversation.updated_at = now_iso()
        if conversation.title == "New chat":
            first_user = next((m for m in conversation.messages if m["role"] == "user"), None)
            if first_user:
                text = " ".join(first_user["content"].split())
                conversation.title = text[:40] + ("…" if len(text) > 40 else "")
        with self._lock:
            self._cache[conversation.id] = conversation
            # Write to a temporary file first, then rename: a crash during the
            # write can never leave a half-written conversation file behind.
            path = self._path(conversation.id)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(conversation.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)

    def delete(self, conversation_id: str) -> bool:
        if not self.is_valid_id(conversation_id):
            return False
        with self._lock:
            existed = self._cache.pop(conversation_id, None) is not None
            try:
                self._path(conversation_id).unlink()
            except FileNotFoundError:
                pass
        return existed
