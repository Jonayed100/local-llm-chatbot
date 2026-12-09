"""The chat logic, kept separate from the web layer so it is easy to test.

One user turn works like this:

    1. validate the message (not empty, not too long)
    2. add it to the conversation's history
    3. build the context window (memory.build_context)
    4. stream the model's reply from Ollama, token by token
    5. save the reply together with its performance metrics

If generation fails before any text is produced, the conversation is rolled
back to how it was, so a failed turn never pollutes the chat memory.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import Settings
from .llm_client import LLMError, OllamaClient
from .memory import ContextWindow, MessageTooLongError, build_context
from .metrics import response_metrics
from .storage import Conversation, ConversationStore, now_iso

# A turn that was prepared but never started streaming is treated as
# abandoned after this many seconds, so a conversation can't stay "busy".
ABANDONED_AFTER_S = 15.0


class ChatError(Exception):
    """A problem with the request itself; `status` is the HTTP status to return."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class ActiveTurn:
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)
    started: bool = False


@dataclass
class PreparedTurn:
    conversation: Conversation
    context: ContextWindow
    snapshot: list      # the messages before this turn, used to roll back
    active: ActiveTurn


class ChatService:
    def __init__(self, store: ConversationStore, client: OllamaClient, settings: Settings):
        self.store = store
        self.client = client
        self.settings = settings
        self._active: dict = {}           # conversation id -> ActiveTurn
        self._active_lock = threading.Lock()

    # ---- steps 1-3: validate and prepare ---------------------------------
    def prepare_turn(self, conversation_id: str, content, regenerate: bool = False) -> PreparedTurn:
        conversation = self.store.get(conversation_id)
        if conversation is None:
            raise ChatError("Conversation not found.", 404)

        with self._active_lock:
            current = self._active.get(conversation_id)
            if current is not None and (current.started or time.monotonic() - current.created < ABANDONED_AFTER_S):
                raise ChatError("A reply is already being generated in this conversation.", 409)
            active = ActiveTurn()
            self._active[conversation_id] = active

        try:
            snapshot = [dict(m) for m in conversation.messages]
            if regenerate:
                # Remove the last answer and answer the same question again.
                if conversation.messages and conversation.messages[-1]["role"] == "assistant":
                    conversation.messages.pop()
                if not conversation.messages or conversation.messages[-1]["role"] != "user":
                    conversation.messages = snapshot
                    raise ChatError("There is no message to regenerate.", 400)
            else:
                text = content if isinstance(content, str) else ""
                if not text.strip():
                    raise ChatError("Message cannot be empty.", 400)
                if len(text) > self.settings.max_message_chars:
                    raise ChatError(
                        f"Message is too long ({len(text):,} characters). "
                        f"The limit is {self.settings.max_message_chars:,} characters.", 413
                    )
                conversation.messages.append(
                    {"role": "user", "content": text.strip(), "created_at": now_iso()}
                )

            gen = conversation.settings
            try:
                context = build_context(
                    conversation.messages,
                    conversation.system_prompt,
                    num_ctx=int(gen["num_ctx"]),
                    max_tokens=int(gen["max_tokens"]),
                )
            except MessageTooLongError as exc:
                conversation.messages = snapshot
                raise ChatError(str(exc), 413) from exc
        except ChatError:
            self._release(conversation_id, active)
            raise

        return PreparedTurn(conversation, context, snapshot, active)

    # ---- steps 4-5: stream and save ---------------------------------------
    def stream_reply(self, turn: PreparedTurn) -> Iterator[dict]:
        """Yield events for the browser: start, thinking, token, done or error."""
        conversation, context, active = turn.conversation, turn.context, turn.active
        active.started = True
        gen = conversation.settings
        options = {
            "temperature": gen["temperature"],
            "top_p": gen["top_p"],
            "num_ctx": int(gen["num_ctx"]),
            "num_predict": int(gen["max_tokens"]),
        }
        parts: list = []
        thinking_parts: list = []
        stats = None
        error_event = None
        started = time.perf_counter()
        first_token_at = None

        try:
            yield {
                "type": "start",
                "model": conversation.model,
                "context_messages": len(context.messages),
                "dropped_messages": context.dropped,
                "estimated_prompt_tokens": context.estimated_tokens,
            }
            try:
                for chunk in self.client.chat_stream(
                    conversation.model,
                    context.messages,
                    options=options,
                    think=bool(gen.get("think", False)),
                    keep_alive=self.settings.keep_alive,
                    cancel_event=active.cancel,
                ):
                    if chunk.thinking:
                        thinking_parts.append(chunk.thinking)
                        yield {"type": "thinking", "content": chunk.thinking}
                    if chunk.content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter() - started
                        parts.append(chunk.content)
                        yield {"type": "token", "content": chunk.content}
                    if chunk.done:
                        stats = chunk.stats
            except LLMError as exc:
                error_event = {"type": "error", "message": str(exc), "error_type": type(exc).__name__}
        finally:
            # Runs even if the browser disconnects in the middle of the stream.
            self._release(conversation.id, active)
            message = self._finish_turn(turn, parts, thinking_parts, stats, error_event,
                                        time.perf_counter() - started, first_token_at)

        stopped = active.cancel.is_set()
        if error_event is not None:
            error_event["partial"] = message is not None
            yield error_event
            if message is None:
                return
        yield {
            "type": "done",
            "message": message,
            "metrics": message["metrics"] if message else None,
            "stopped": stopped,
            "notice": None if message else "The model returned an empty response, so nothing was saved.",
        }

    def _finish_turn(self, turn, parts, thinking_parts, stats, error_event, wall_time, first_token_at):
        """Save the reply, or roll the conversation back if nothing was generated."""
        conversation = turn.conversation
        text = "".join(parts).strip()
        if not text:
            conversation.messages = turn.snapshot
            self.store.save(conversation)
            return None
        message = {
            "role": "assistant",
            "content": text,
            "created_at": now_iso(),
            "model": conversation.model,
            "metrics": response_metrics(stats, wall_time, first_token_at, len(text)),
            "context": {
                "messages_sent": len(turn.context.messages),
                "messages_dropped": turn.context.dropped,
            },
        }
        if thinking_parts:
            message["thinking"] = "".join(thinking_parts).strip()
        if turn.active.cancel.is_set():
            message["stopped"] = True
        elif error_event is not None or stats is None:
            message["incomplete"] = True
        conversation.messages.append(message)
        self.store.save(conversation)
        return message

    # ---- stop / busy ------------------------------------------------------
    def _release(self, conversation_id: str, active: ActiveTurn) -> None:
        with self._active_lock:
            if self._active.get(conversation_id) is active:
                del self._active[conversation_id]

    def is_busy(self, conversation_id: str) -> bool:
        with self._active_lock:
            return conversation_id in self._active

    def stop(self, conversation_id: str) -> bool:
        with self._active_lock:
            active = self._active.get(conversation_id)
        if active is None:
            return False
        active.cancel.set()
        return True
