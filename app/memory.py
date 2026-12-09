"""Conversation memory: deciding which messages are sent to the model.

An LLM has no memory of its own. To answer a follow-up question it must be
sent the earlier messages again on every request. The model's context window
(num_ctx) is limited, though, and Ollama silently cuts off the *start* of a
prompt that is too long, which could remove the system prompt.

Strategy used here (a token-budget sliding window):

1. Reserve part of the context window for the answer (max_tokens).
2. Always keep the system prompt and the newest user message.
3. Add older messages from newest to oldest while they fit in the budget.
4. Never start the history with an assistant reply whose question was dropped.

If the newest message alone does not fit, MessageTooLongError is raised so
the user gets a clear error instead of a silently truncated prompt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Rough rule of thumb for English text: 1 token is about 4 characters.
CHARS_PER_TOKEN = 4
# Extra tokens per message for the role markers the chat template adds.
MESSAGE_OVERHEAD_TOKENS = 4
# Small safety margin because the estimate is not exact.
SAFETY_MARGIN_TOKENS = 64


class MessageTooLongError(ValueError):
    """The newest message (plus system prompt) does not fit the context window."""

    def __init__(self, needed: int, budget: int):
        self.needed = needed
        self.budget = budget
        super().__init__(
            f"Your message is too long for the model's context window "
            f"(about {needed} tokens needed, {budget} available). "
            f"Shorten the message or increase the context window in settings."
        )


def estimate_tokens(text: str) -> int:
    """Approximate number of tokens in `text` (no tokenizer needed)."""
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def message_tokens(message: dict) -> int:
    return estimate_tokens(message.get("content", "")) + MESSAGE_OVERHEAD_TOKENS


def input_budget(num_ctx: int, max_tokens: int) -> int:
    """Tokens available for the prompt after reserving room for the answer."""
    reserve_for_answer = min(max_tokens, num_ctx // 2)
    return max(0, num_ctx - reserve_for_answer - SAFETY_MARGIN_TOKENS)


@dataclass
class ContextWindow:
    messages: list          # exactly what will be sent to the model
    dropped: int            # how many older messages were left out
    estimated_tokens: int   # estimated prompt size
    budget: int             # prompt budget that was used


def build_context(history: list, system_prompt: str, num_ctx: int, max_tokens: int) -> ContextWindow:
    """Build the list of messages to send to the model.

    `history` is the conversation from oldest to newest; its last item must be
    the user message being answered.
    """
    if not history or history[-1].get("role") != "user":
        raise ValueError("History must end with a user message.")

    budget = input_budget(num_ctx, max_tokens)

    system_messages = []
    if system_prompt and system_prompt.strip():
        system_messages = [{"role": "system", "content": system_prompt.strip()}]

    # Only role and content go to the model (timestamps, metrics etc. stay local).
    clean = [{"role": m["role"], "content": m["content"]} for m in history]

    used = sum(message_tokens(m) for m in system_messages) + message_tokens(clean[-1])
    if used > budget:
        raise MessageTooLongError(needed=used, budget=budget)

    selected = [clean[-1]]
    for message in reversed(clean[:-1]):
        cost = message_tokens(message)
        if used + cost > budget:
            break
        selected.insert(0, message)
        used += cost

    # Don't begin with an answer whose question was dropped.
    while len(selected) > 1 and selected[0]["role"] == "assistant":
        used -= message_tokens(selected.pop(0))

    dropped = len(clean) - len(selected)
    return ContextWindow(
        messages=system_messages + selected,
        dropped=dropped,
        estimated_tokens=used,
        budget=budget,
    )
